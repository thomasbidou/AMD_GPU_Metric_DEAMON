#!/usr/bin/env python3
"""amd_gpu stats daemon — multi-GPU AMD (dGPU RX 9070 XT + iGPU, APU 8060S, ...).

Polls `rocm-smi` (+ `amd-smi` for unified-memory VRAM GiB on APUs), the
per-card `amdgpu` hwmon / sysfs nodes, and /proc system metrics (CPU %,
CPU temp, RAM), then serves a small JSON document over HTTP so a remote
Home Assistant instance can poll it without needing the AMD stack.

Stdlib only. No third-party deps.

Endpoints:
  GET /            -> JSON snapshot (latest poll)
  GET /health      -> {"status": "ok"}

Response shape (v2 with a "gpus" list; v1 first-GPU fields also at top
level for backward compat with the existing `nvidia_gpu` integration):
  {
    "gpus": [ {
      "name", "uuid", "driver_version",
      "gpu_utilization_pct", "memory_used_pct",
      "memory_used_gib", "memory_total_gib",
      "memory_controller_util_pct",
      "power_draw_w", "power_limit_w", "power_usage_pct",
      "temperature_c", "fan_speed_pct"
    } ],
    # v1 compat: first GPU's fields promoted to top level (incl. "name")
    "box": "<hostname>",
    "cpu": { "name", "usage_pct", "temperature_c",
             "ram_used_gib", "ram_total_gib", "ram_used_pct" },
    "poll_interval_s": 3.0,
    "collected_at": <unix ts>
  }

Multi-GPU notes (values that are genuinely unavailable are null, never 0):
  * rocm-smi card indices do NOT match sysfs cardN order (observed: rocm
    card0 = the dGPU, sysfs card0 = the iGPU). Per-card sysfs data is
    therefore mapped by PCI Device ID + Subsystem ID, with an ordered
    fallback when ids are missing.
  * fan_speed_pct -> null only when the card exposes no fan (passive
    iGPU/APU). A discrete card with fan1_max > 0 reports a real % (0 =
    fan genuinely stopped, distinct from null).
  * power_limit_w -> from hwmon power1_cap when present (e.g. 330 W on a
    9070 XT); null on APUs with no fixed TDP cap.
  * memory_used_gib / memory_total_gib -> `amd-smi` when available
    (authoritative for APU unified memory), else sysfs
    mem_info_vram_used/total (discrete VRAM), else rocm-smi VRAM % only.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

HOST = "0.0.0.0"
PORT = int(os.environ.get("AMD_GPU_STATS_PORT", "8791"))
POLL_INTERVAL_S = float(os.environ.get("AMD_GPU_STATS_POLL", "3"))

# CPU usage: sample /proc/stat over this window (seconds).
CPU_SAMPLE_S = 0.5
# CPU temp: prefer k10temp (Tctl), the standard AMD SoC control temp.
CPU_TEMP_CHIP = "k10temp"

# Timeout for each rocm-smi / amd-smi subprocess (seconds).
SUBPROC_TIMEOUT_S = 10

# rocm-smi flags we combine into a single --json call (one subprocess, one
# parse -> most reliable + cheapest way to read the AMD metrics).
ROCM_FLAGS = [
    "--showuse",      # GPU use (%)
    "--showmemuse",   # GPU Memory Allocated (VRAM%), Memory Activity
    "--showpower",    # Graphics Package Power (W)
    "--showtemp",     # Temperature (Sensor edge) (C)
    "--showid",       # Device Name, Device ID, GUID, Subsystem ID
    "--json",
]

# rocm-smi exposes the power draw under different key names depending on
# the part: discrete dGPUs use "Average Graphics Package Power (W)",
# APUs/iGPUs use "Current Socket Graphics Package Power (W)".
POWER_KEYS = (
    "Average Graphics Package Power (W)",
    "Current Socket Graphics Package Power (W)",
)

# Where rocm-smi / amd-smi live when they are NOT on $PATH (systemd's
# default PATH does not include /opt/rocm/bin — the #1 cause of the daemon
# silently falling back to a single hwmon card).
ROCM_CANDIDATE_DIRS = (
    "/opt/rocm/bin",
    "/usr/lib/rocm/bin",
    "/usr/local/bin",
)
AMD_SMI_CANDIDATE_DIRS = (
    "/opt/rocm/bin",
    "/usr/lib/rocm/bin",
    "/usr/bin",
    "/usr/local/bin",
)

log = logging.getLogger("amd_gpu_stats")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _to_float(s: Optional[str]) -> Optional[float]:
    """Parse a numeric token out of an AMD/rocm-smi field.

    Handles the N/A variants and returns None when the value is genuinely
    unavailable (never invents 0).
    """
    if s is None:
        return None
    s = str(s).strip()
    if not s or s.upper() in (
        "N/A", "NA", "[N/A]", "[Not Supported]", "NOT SUPPORTED",
        "N/A [Not Supported]", "NOT AVAILABLE", "UNKNOWN",
    ):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    return float(m.group(0))


def _to_int(s: Optional[str]) -> Optional[int]:
    f = _to_float(s)
    return None if f is None else int(f)


def _read_int(path: str) -> Optional[int]:
    try:
        with open(path) as fh:
            return int(fh.read().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: str) -> Optional[str]:
    try:
        with open(path) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def _run(cmd: list[str], timeout: int = SUBPROC_TIMEOUT_S) -> Optional[str]:
    """Run a subprocess and return stdout, or None on any failure."""
    try:
        out = subprocess.check_output(cmd, text=True, timeout=timeout)
        return out
    except subprocess.SubprocessError as exc:
        log.warning("subprocess failed (%s): %s", " ".join(cmd[:3]), exc)
        return None
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("subprocess error (%s): %s", " ".join(cmd[:3]), exc)
        return None


def _resolve_tool(name: str, extra_dirs: tuple[str, ...]) -> Optional[str]:
    """Locate a helper binary even when its dir is not on $PATH.

    systemd services run with a minimal PATH that typically lacks
    /opt/rocm/bin; relying on bare PATH made the daemon blind on exactly
    those hosts. Check $PATH first, then the known install locations
    (including versioned /opt/rocm-7.x/bin trees).
    """
    found = shutil.which(name)
    if found:
        return found
    candidates: list[str] = []
    for d in extra_dirs:
        candidates.append(os.path.join(d, name))
    for pat in ("/opt/rocm-*/" + name, "/usr/lib/rocm-*/" + name):
        candidates.extend(sorted(glob.glob(pat)))
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            log.info("resolved %s outside PATH: %s", name, c)
            return c
    return None


ROCM_SMI = _resolve_tool("rocm-smi", ROCM_CANDIDATE_DIRS)
AMD_SMI = _resolve_tool("amd-smi", AMD_SMI_CANDIDATE_DIRS)
if ROCM_SMI is None:
    log.warning("rocm-smi not found on PATH or in %s — degraded sysfs-only mode",
                list(ROCM_CANDIDATE_DIRS))


# --------------------------------------------------------------------------
# AMD metric sources
# --------------------------------------------------------------------------
def _rocm_json() -> Optional[dict]:
    """Parse `rocm-smi <flags> --json` -> { "cardN": {metric: value}, ... }.

    Returns None on any failure so callers can fall back to sysfs.
    """
    if ROCM_SMI is None:
        return None
    out = _run([ROCM_SMI] + ROCM_FLAGS)
    if out is None:
        return None
    # The JSON is the last line; strip any non-JSON preamble just in case.
    txt = out.strip()
    start = txt.find("{")
    if start == -1:
        log.warning("rocm-smi --json returned no JSON object")
        return None
    try:
        data = json.loads(txt[start:])
    except json.JSONDecodeError as exc:
        log.warning("rocm-smi --json parse error: %s", exc)
        return None
    if not isinstance(data, dict) or not data:
        log.warning("rocm-smi --json returned an empty/non-dict payload")
        return None
    return data


def _rocm_driver_version() -> Optional[str]:
    """`rocm-smi --showdriverversion` -> 'Driver version: <X>'."""
    if ROCM_SMI is None:
        return None
    out = _run([ROCM_SMI, "--showdriverversion"])
    if out is not None:
        m = re.search(r"Driver version:\s*(\S+)", out)
        if m:
            return m.group(1)
    # Fallback: the kernel release is what AMD reports as the driver here
    # (amdgpu ships in-kernel).
    try:
        with open("/proc/sys/kernel/osrelease") as fh:
            return fh.read().strip()
    except OSError:
        return None


# --------------------------------------------------------------------------
# per-card sysfs (amdgpu) — the source of truth for per-GPU hwmon data
# --------------------------------------------------------------------------
def _sysfs_cards() -> list[dict]:
    """One entry per AMD drm card: PCI ids, hwmon dir, VRAM in bytes.

    Only real cards (card0, card1, ...) are considered — connector nodes
    (card0-DP-1) are skipped. Only vendor 0x1002 (AMD) cards are kept.
    """
    try:
        names = [
            n for n in os.listdir("/sys/class/drm")
            if re.fullmatch(r"card\d+", n)
        ]
    except OSError:
        return []

    cards: list[dict] = []
    for name in sorted(names, key=lambda n: int(n[4:])):
        dev = os.path.realpath(os.path.join("/sys/class/drm", name, "device"))
        vendor = _read_str(os.path.join(dev, "vendor"))
        if vendor is None or vendor.lower() != "0x1002":
            continue
        hwmon: Optional[str] = None
        for h in sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*"))):
            if _read_str(os.path.join(h, "name")) == "amdgpu":
                hwmon = h
                break
        cards.append({
            "name": name,
            "device": _read_str(os.path.join(dev, "device")),
            "subsystem_device": _read_str(os.path.join(dev, "subsystem_device")),
            "hwmon": hwmon,
            "vram_total_bytes": _read_int(os.path.join(dev, "mem_info_vram_total")),
            "vram_used_bytes": _read_int(os.path.join(dev, "mem_info_vram_used")),
        })
    return cards


def _match_sysfs(
    rocm_card: Optional[dict],
    idx: int,
    sysfs: list[dict],
    used: set[int],
) -> Optional[dict]:
    """Pick the sysfs card matching a rocm-smi card.

    rocm-smi card indices do NOT match sysfs cardN order (observed reversed
    on 9700X + 9070 XT), so match by PCI Device ID + Subsystem ID, taking
    the first not-yet-used entry. Fall back to positional order when the
    rocm card carries no usable ids (old rocm-smi, or rocm-smi absent).
    """
    dev = sub = None
    if isinstance(rocm_card, dict):
        dev = rocm_card.get("Device ID")
        sub = rocm_card.get("Subsystem ID")
        dev = dev.lower() if isinstance(dev, str) else None
        sub = sub.lower() if isinstance(sub, str) else None
    if dev:
        for j, c in enumerate(sysfs):
            if j in used:
                continue
            if c.get("device") == dev and (sub is None or c.get("subsystem_device") in (sub, None)):
                used.add(j)
                return c
    if idx < len(sysfs) and idx not in used:
        used.add(idx)
        return sysfs[idx]
    return None


def _hwmon_temp_c(hwmon: Optional[str]) -> Optional[int]:
    if not hwmon:
        return None
    v = _read_int(os.path.join(hwmon, "temp1_input"))  # millidegree C
    return None if v is None else v // 1000


def _hwmon_power_w(hwmon: Optional[str]) -> Optional[float]:
    if not hwmon:
        return None
    # Instantaneous sample first, then the (always-present on dGPUs)
    # average counter. Both are micro-watts.
    for f in ("power1_input", "power1_average"):
        v = _read_int(os.path.join(hwmon, f))
        if v is not None:
            return round(v / 1_000_000.0, 3)
    return None


def _hwmon_fan_pct(hwmon: Optional[str]) -> Optional[float]:
    """Fan speed as % of max; None when the card has no fan at all."""
    if not hwmon:
        return None
    mx = _read_int(os.path.join(hwmon, "fan1_max"))
    v = _read_int(os.path.join(hwmon, "fan1_input"))
    if mx is None or v is None or mx <= 0:
        return None
    return round(100.0 * v / mx, 1)


def _hwmon_power_cap_w(hwmon: Optional[str]) -> Optional[float]:
    if not hwmon:
        return None
    v = _read_int(os.path.join(hwmon, "power1_cap"))  # micro-watt
    if v is None or v <= 0:
        return None
    return round(v / 1_000_000.0, 1)


def _amdsmi_mem_mb() -> list[tuple[float, float]]:
    """Parse `amd-smi` overview -> list of (used_mb, total_mb) per GPU.

    The overview has one "NNNNN/NNNNN MB" pair per GPU (unified-memory
    slice the GPU can address). Authoritative memory source on APUs
    (Strix Halo); simply absent on dGPU-only boxes.
    """
    if AMD_SMI is None:
        return []
    out = _run([AMD_SMI])
    if out is None:
        return []
    pairs = re.findall(r"(\d+)/(\d+)\s*MB", out)
    return [(float(u), float(t)) for u, t in pairs]


# --------------------------------------------------------------------------
# GPU assembly
# --------------------------------------------------------------------------
def _gpu_from_sources(
    idx: int,
    rocm: Optional[dict],
    driver_version: Optional[str],
    mem_pairs: list[tuple[float, float]],
    sysfs: list[dict],
    used: set[int],
) -> dict:
    """Build one GPU dict (all target keys present; null where unknown)."""
    card = {}
    if isinstance(rocm, dict):
        card = rocm.get(f"card{idx}") or {}

    def cval(key: str) -> Optional[str]:
        v = card.get(key)
        return v if isinstance(v, str) else None

    sys = _match_sysfs(card if card else None, idx, sysfs, used)
    hwmon = sys["hwmon"] if sys else None

    # --- identity ---
    name = cval("Device Name") or (
        f"AMD GPU {sys['name']}" if sys else f"AMD GPU {idx}"
    )
    uuid = cval("GUID") or cval("Unique ID") or cval("Device ID") or f"amd-gpu-{idx}"

    # --- utilization ---
    gpu_util = _to_float(cval("GPU use (%)"))

    # --- temperature (primary rocm edge; fallback this card's hwmon) ---
    temp_c = _to_int(cval("Temperature (Sensor edge) (C)"))
    if temp_c is None:
        temp_c = _hwmon_temp_c(hwmon)

    # --- power draw (dGPU + APU key names; fallback this card's hwmon) ---
    power_draw_w = None
    for key in POWER_KEYS:
        power_draw_w = _to_float(cval(key))
        if power_draw_w is not None:
            break
    if power_draw_w is None:
        power_draw_w = _hwmon_power_w(hwmon)

    # --- power limit (hwmon power1_cap; null on passive APUs) ---
    power_limit_w = _hwmon_power_cap_w(hwmon)

    # --- fan (hwmon fan1_input/fan1_max; null on passive iGPU/APU) ---
    fan_speed_pct = _hwmon_fan_pct(hwmon)

    power_usage_pct = (
        round(100.0 * power_draw_w / power_limit_w, 2)
        if (power_draw_w is not None and power_limit_w)
        else None
    )

    # --- memory controller / bandwidth utilization (N/A on most parts) ---
    mem_controller_util = _to_float(cval("Memory Activity"))

    # --- VRAM: amd-smi (APU unified memory) -> sysfs -> rocm VRAM % ---
    mem_used_gib = mem_total_gib = mem_used_pct = None
    if idx < len(mem_pairs) and mem_pairs[idx] is not None:
        used_mb, total_mb = mem_pairs[idx]
        mem_used_gib = round(used_mb / 1024.0, 3)
        mem_total_gib = round(total_mb / 1024.0, 3)
        if total_mb:
            mem_used_pct = round(100.0 * used_mb / total_mb, 1)
    elif sys and sys["vram_total_bytes"]:
        total_b = sys["vram_total_bytes"]
        used_b = sys["vram_used_bytes"]
        mem_total_gib = round(total_b / (1024 ** 3), 3)
        if used_b is not None:
            mem_used_gib = round(used_b / (1024 ** 3), 3)
            mem_used_pct = round(100.0 * used_b / total_b, 1)
    else:
        # rocm-smi only exposes a VRAM % (no GiB) — use it for pct only.
        vram_pct = cval("GPU Memory Allocated (VRAM%)")
        if vram_pct:
            mem_used_pct = _to_float(vram_pct)

    return {
        "name": name,
        "uuid": uuid,
        "driver_version": driver_version,
        "gpu_utilization_pct": gpu_util,
        "memory_used_pct": mem_used_pct,
        "memory_used_gib": mem_used_gib,
        "memory_total_gib": mem_total_gib,
        "memory_controller_util_pct": mem_controller_util,
        "power_draw_w": power_draw_w,
        "power_limit_w": power_limit_w,
        "power_usage_pct": power_usage_pct,
        "temperature_c": temp_c,
        "fan_speed_pct": fan_speed_pct,
    }


def _gpu_has_any_value(g: dict) -> bool:
    """True if this GPU dict carries at least one real measurement."""
    probe_keys = (
        "gpu_utilization_pct", "memory_used_gib", "memory_total_gib",
        "memory_used_pct", "power_draw_w", "temperature_c",
    )
    return any(g.get(k) is not None for k in probe_keys) or bool(g.get("name"))


def collect() -> Optional[dict]:
    """Read AMD sources + system metrics and return a snapshot dict.

    Returns None (-> 503) only if we can't produce a single GPU at all.
    """
    rocm = _rocm_json()
    driver_version = _rocm_driver_version()
    mem_pairs = _amdsmi_mem_mb()
    sysfs = _sysfs_cards()

    # How many GPUs? rocm-smi JSON keys (card0..N) define the count; if
    # rocm-smi is unavailable we still emit one GPU per sysfs card so the
    # box stays visible (degraded, hwmon-only) — or a single placeholder.
    n_cards = (
        len(rocm) if isinstance(rocm, dict) and rocm
        else max(1, len(sysfs))
    )

    used: set[int] = set()
    gpus: list[dict] = []
    for idx in range(n_cards):
        g = _gpu_from_sources(idx, rocm, driver_version, mem_pairs, sysfs, used)
        if _gpu_has_any_value(g):
            gpus.append(g)

    if not gpus:
        log.warning("no usable GPU data from any AMD source")
        return None

    first = gpus[0]
    return {
        # v2: explicit list (may contain multiple GPUs)
        "gpus": gpus,
        # v1 compat: first GPU promoted to top level
        **first,
        # system
        "box": socket.gethostname(),
        "cpu": collect_system(),
        "disk": collect_disk(),
        "poll_interval_s": POLL_INTERVAL_S,
        "collected_at": time.time(),
    }


# --------------------------------------------------------------------------
# system metrics (CPU %, CPU temp, RAM) — same logic as the NVIDIA daemon
# --------------------------------------------------------------------------
def _cpu_usage_pct() -> Optional[float]:
    """Sample /proc/stat twice and compute busy% over the window."""
    def sample():
        try:
            with open("/proc/stat") as fh:
                line = fh.readline().split()
        except OSError:
            return None
        nums = list(map(int, line[1:]))
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return idle, total

    s1 = sample()
    if s1 is None:
        return None
    time.sleep(CPU_SAMPLE_S)
    s2 = sample()
    if s2 is None:
        return None
    (idle1, total1), (idle2, total2) = s1, s2
    d_total = total2 - total1
    if d_total <= 0:
        return None
    d_busy = d_total - (idle2 - idle1)
    return round(100.0 * d_busy / d_total, 1)


def _cpu_temperature_c() -> Optional[int]:
    """Find the CPU core temperature from /sys/class/hwmon (k10temp Tctl)."""
    base = "/sys/class/hwmon"
    try:
        chips = sorted(os.listdir(base))
    except OSError:
        return None

    def temp_of(chip: str) -> Optional[int]:
        cdir = os.path.join(base, chip)
        for f in sorted(glob.glob(os.path.join(cdir, "temp*_input"))):
            label = _read_str(f.replace("_input", "_label")) or ""
            if "Tctl" in label:
                v = _read_int(f)
                if v is not None:
                    return v // 1000
        v = _read_int(os.path.join(cdir, "temp1_input"))
        return None if v is None else v // 1000

    for chip in chips:
        if chip == CPU_TEMP_CHIP:
            t = temp_of(chip)
            if t is not None:
                return t
    for chip in chips:
        name = (_read_str(os.path.join(base, chip, "name")) or "").lower()
        if name in ("k10temp", "cpu_thermal", "coretemp", "zenpower", "cpu"):
            t = temp_of(chip)
            if t is not None:
                return t
    return None


def _cpu_name() -> Optional[str]:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def collect_system() -> dict:
    """Collect CPU %, CPU temp, and RAM metrics."""
    def gib_kb(v: Optional[int]) -> Optional[float]:
        return None if v is None else round(v / 1024.0 / 1024.0, 3)

    mem: dict[str, int] = {}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                val = rest.strip().split()
                if val:
                    mem[key] = int(val[0])
    except OSError:
        pass

    ram_total_kb = mem.get("MemTotal")
    ram_available_kb = mem.get("MemAvailable")
    ram_used_kb = (
        (ram_total_kb - ram_available_kb)
        if (ram_total_kb and ram_available_kb is not None)
        else None
    )
    ram_used_gib = gib_kb(ram_used_kb)
    ram_total_gib = gib_kb(ram_total_kb)
    ram_used_pct = (
        round(100.0 * ram_used_kb / ram_total_kb, 1)
        if (ram_used_kb is not None and ram_total_kb)
        else None
    )

    return {
        "name": _cpu_name() or "CPU",
        "usage_pct": _cpu_usage_pct(),
        "temperature_c": _cpu_temperature_c(),
        "ram_used_gib": ram_used_gib,
        "ram_total_gib": ram_total_gib,
        "ram_used_pct": ram_used_pct,
    }


# --------------------------------------------------------------------------
# disk collection (df-compatible) — duplicated in each daemon repo on purpose
# --------------------------------------------------------------------------
DISK_FSTYPES = {"ext4", "xfs", "btrfs", "zfs", "f2fs", "ntfs", "exfat"}
DISK_MIN_TOTAL_GIB = 10.0
_GIB = 1024 ** 3


def _disk_host_root() -> str:
    """Root under which host mounts are visible (container: '/host' bind).

    DISK_HOST_ROOT env wins; else auto-detect a docker container with the
    host root mounted read-only at /host; else bare metal ("").
    """
    env = os.environ.get("DISK_HOST_ROOT")
    if env is not None:
        return env
    if os.path.exists("/.dockerenv") and os.path.exists("/host/proc/mounts"):
        return "/host"
    return ""


def _unescape_mount(m: str) -> str:
    """/proc/mounts escapes spaces as \\040 (and other octal escapes)."""
    return re.sub(r"\\([0-7]{3})", lambda mo: chr(int(mo.group(1), 8)), m)


def collect_disk(host_root=None, mounts_path=None, statvfs_fn=os.statvfs,
                 isdir_fn=os.path.isdir):
    """Return df-compatible per-mountpoint disk stats. Never raises ([]).

    Shape: [{"mount", "device", "fstype", "total_gib", "used_gib", "used_pct"}]
    Filters: real filesystems only (DISK_FSTYPES), total >= DISK_MIN_TOTAL_GIB,
    mountpoints that are real directories (drops file bind mounts such as
    /etc/hostname, /etc/hosts or *.icd listed by the host /proc/mounts).
    Dedupe: per (device, fstype), keep the shortest mountpoint only (the
    canonical root of the filesystem). Sort: "/" first, then mount ascending.
    Mounts source: with host_root set, read host_root + /proc/1/mounts (host
    PID 1 mount table) — procfs "/proc/mounts" is reader-scoped ("self"), so
    from a container it would show the CONTAINER's mounts; fallback
    host_root + /proc/mounts. Without host_root: plain /proc/mounts.
    """
    try:
        if host_root is None:
            host_root = _disk_host_root()
        if mounts_path is None:
            if host_root:
                # Lu depuis un conteneur, « racine + /proc/mounts » renvoie la
                # table du LECTEUR (sémantique procfs « self ») — pas celle de
                # l'hôte. « racine + /proc/1/mounts » (PID 1 hôte) donne la
                # table hôte ; repli sur « racine + /proc/mounts » sinon.
                cand = host_root + "/proc/1/mounts"
                mounts_path = cand if os.path.exists(cand) else host_root + "/proc/mounts"
            else:
                mounts_path = "/proc/mounts"
        entries: list[tuple[str, dict]] = []
        with open(mounts_path) as fh:
            lines = fh.readlines()
        for line in lines:
            parts = line.split()
            if len(parts) < 3:
                continue
            device, mount, fstype = parts[0], _unescape_mount(parts[1]), parts[2]
            if fstype not in DISK_FSTYPES:
                continue
            path = re.sub(r"/{2,}", "/", host_root + mount) if host_root else mount
            try:
                st = statvfs_fn(path)
            except OSError:
                continue
            frsize = getattr(st, "f_frsize", 0) or getattr(st, "f_bsize", 0)
            if frsize <= 0:
                continue
            total = st.f_blocks * frsize
            used = (st.f_blocks - st.f_bfree) * frsize
            avail = st.f_bavail * frsize
            total_gib = total / _GIB
            if total_gib < DISK_MIN_TOTAL_GIB:
                continue
            if not isdir_fn(path):
                continue  # bind mount d'un fichier (ex. /etc/hostname, *.icd)
            denom = used + avail
            used_pct = round(100.0 * used / denom, 1) if denom > 0 else 0.0
            entries.append((mount, {
                "mount": mount,
                "device": device,
                "fstype": fstype,
                "total_gib": round(total_gib, 1),
                "used_gib": round(used / _GIB, 1),
                "used_pct": used_pct,
            }))
        # Dédoublonnage par (device, fstype) : ne garder que le point de
        # montage le plus court (racine canonique du système de fichiers).
        best: dict[tuple[str, str], tuple[int, dict]] = {}
        for mount, entry in entries:
            key = (entry["device"], entry["fstype"])
            cur = best.get(key)
            if cur is None or len(mount) < cur[0]:
                best[key] = (len(mount), entry)
        out = [entry for _len, entry in best.values()]
        out.sort(key=lambda d: (d["mount"] != "/", d["mount"]))
        return out
    except Exception:  # noqa: BLE001 — le daemon ne crashe jamais sur le disk
        return []


# --------------------------------------------------------------------------
# HTTP server
# --------------------------------------------------------------------------
class State:
    """Thread-safe holder for the latest snapshot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.data: Optional[dict] = None
        self.error: Optional[str] = None
        self.last_ok: Optional[float] = None

    def set(self, data: Optional[dict], err: Optional[str] = None) -> None:
        with self._lock:
            if data is not None:
                self.data = data
                self.error = None
                self.last_ok = time.time()
            else:
                self.error = err or "collection failed"

    def get(self) -> dict:
        with self._lock:
            return {"data": self.data, "error": self.error, "last_ok": self.last_ok}


STATE = State()


def poll_loop() -> None:
    while True:
        started = time.time()
        data = collect()
        STATE.set(data, err=None if data is not None else "AMD metric collection failed")
        if data is None:
            log.debug("poll failed")
        elapsed = time.time() - started
        time.sleep(max(0.2, POLL_INTERVAL_S - elapsed))


class Handler(BaseHTTPRequestHandler):
    server_version = "amd-gpu-stats/1.1"

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("", "/"):
            snap = STATE.get()
            if not snap["data"]:
                self._send(
                    503,
                    json.dumps({"error": snap["error"] or "not ready"}).encode(),
                )
                return
            self._send(200, json.dumps(snap["data"], indent=2).encode())
        elif path == "/health":
            self._send(200, json.dumps({"status": "ok"}).encode())
        else:
            self._send(404, b'{"error":"not found"}')

    def log_message(self, fmt: str, *args) -> None:  # quiet access log
        log.debug("http: " + fmt, *args)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Prime the first snapshot before we start serving so the first request
    # doesn't 503.
    first = collect()
    STATE.set(first, err=None if first is not None else "initial collection failed")
    threading.Thread(target=poll_loop, name="poll", daemon=True).start()

    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info("amd_gpu_stats listening on http://%s:%d/", HOST, PORT)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
