"""Vérifie que le shape JSON du daemon AMD satisfait le contrat de
l'intégration Home Assistant `nvidia_gpu` (clés attendues par
coordinator._EXPECTED_KEYS + gpus[] + cpu)."""
import importlib.util

spec = importlib.util.spec_from_file_location("amd_gpu_stats", "amd_gpu_stats.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

data = m.collect()
assert data is not None, "collect() retourne None !"

EXPECTED_TOP = ("gpu_utilization_pct", "memory_used_pct", "memory_used_gib",
                "memory_total_gib", "power_draw_w", "power_limit_w",
                "power_usage_pct", "temperature_c", "fan_speed_pct")
GPU_KEYS = ("name", "uuid", "driver_version", "gpu_utilization_pct",
            "memory_used_pct", "memory_used_gib", "memory_total_gib",
            "memory_controller_util_pct", "power_draw_w", "power_limit_w",
            "power_usage_pct", "temperature_c", "fan_speed_pct")
CPU_KEYS = ("name", "usage_pct", "temperature_c", "ram_used_gib",
            "ram_total_gib", "ram_used_pct")

ok = True
for k in EXPECTED_TOP:
    if k not in data:
        print("MANQUANT top-level:", k); ok = False
for i, g in enumerate(data["gpus"]):
    for k in GPU_KEYS:
        if k not in g:
            print(f"MANQUANT gpus[{i}]:", k); ok = False
    # uuids must be unique across cards
    if sum(1 for x in data["gpus"] if x["uuid"] == g["uuid"]) > 1:
        print(f"uuid en doublon: {g['uuid']}"); ok = False
for k in CPU_KEYS:
    if k not in data["cpu"]:
        print("MANQUANT cpu:", k); ok = False
if "box" not in data:
    print("MANQUANT box"); ok = False
if data["name"] != data["gpus"][0]["name"]:
    print("v1-compat: top-level name != gpus[0].name"); ok = False

print("CONTRAT HA:", "OK — toutes les clés présentes (v1 + v2 + cpu)" if ok else "ECHEC")
print(f"GPU      : {len(data['gpus'])} carte(s)")
for i, g in enumerate(data["gpus"]):
    print(f"  [{i}] {g['name']}  uuid={g['uuid']}  driver={g['driver_version']}")
    print(f"      util={g['gpu_utilization_pct']} %  temp={g['temperature_c']} °C  fan={g['fan_speed_pct']} %")
    print(f"      VRAM={g['memory_used_gib']}/{g['memory_total_gib']} GiB ({g['memory_used_pct']} %)")
    print(f"      power={g['power_draw_w']} W (limit={g['power_limit_w']}, usage={g['power_usage_pct']} %)")
print("CPU      :", data["cpu"]["name"], "| usage:", data["cpu"]["usage_pct"], "% | temp:", data["cpu"]["temperature_c"], "°C")
print("RAM      :", data["cpu"]["ram_used_gib"], "/", data["cpu"]["ram_total_gib"], "GiB")
print("Box      :", data["box"])
