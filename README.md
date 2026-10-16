# AMD GPU Stats — daemon métriques GPU/APU AMD (multi-cartes)

Daemon Python **stdlib uniquement** (aucune dépendance tierce) qui lit les
métriques des GPU AMD d'une machine (dGPU RX 9070/9070 XT, iGPU intégrée,
APU Radeon 8060S…) sur Linux via `rocm-smi` + `amd-smi` + le sysfs `amdgpu`
(hwmon / VRAM / fan / TDP) + `/proc`, et sert un **snapshot JSON** sur HTTP
pour qu'une instance Home Assistant (ou n'importe quel poller) puisse le
consommer sans driver AMD.

Il reproduit **exactement** le shape JSON du daemon NVIDIA existant
(`NVIDIA_GPU_Metric_DEAMON/server.py`), donc l'intégration HA `nvidia_gpu`
fonctionne **sans aucun changement** (mêmes clés, mêmes types).

**Multi-GPU :** chaque carte AMD de la machine est renvoyée dans la liste
`gpus[]` (dGPU + iGPU). L'intégration HA crée un device par GPU
(identifiants stables = `uuid`).

## Endpoints

| Route | Rôle |
|-------|------|
| `GET /` | Snapshot JSON (dernier poll) — 503 tant que le premier poll n'a pas réussi |
| `GET /health` | `{"status": "ok"}` |

Headers `Access-Control-Allow-Origin: *` sur toutes les réponses (CORS OK).

## Variables d'environnement

| Variable | Défaut | Description |
|----------|--------|-------------|
| `AMD_GPU_STATS_PORT` | `8791` | Port HTTP |
| `AMD_GPU_STATS_POLL` | `3` | Intervalle de poll (secondes) |

## Source de chaque métrique

| Champ | Source primaire | Source de secours |
|-------|-----------------|-------------------|
| `name`, `uuid`, `driver_version` | `rocm-smi --showid --json` / `--showdriverversion` | fallback `AMD GPU cardN` / kernel release |
| `gpu_utilization_pct` | `rocm-smi` `GPU use (%)` | — |
| `temperature_c` | `rocm-smi` `Temperature (Sensor edge) (C)` | hwmon `amdgpu` `temp1_input` **de la carte** |
| `power_draw_w` | `rocm-smi` `Average Graphics Package Power (W)` (dGPU) / `Current Socket Graphics Package Power (W)` (APU) | hwmon `power1_input`/`power1_average` **de la carte** |
| `power_limit_w` | hwmon `power1_cap` de la carte (ex. 330 W sur 9070 XT) | **`null`** (APU sans TDP fixe exposé) |
| `fan_speed_pct` | hwmon `fan1_input` / `fan1_max` de la carte | **`null`** (iGPU passive, pas de ventilo) |
| `memory_used_gib` / `memory_total_gib` / `memory_used_pct` | `amd-smi` overview `used/total MB` (APU, mémoire unifiée) | sysfs `mem_info_vram_used/total` (VRAM dGPU) → `rocm-smi` `VRAM%` (% seul) |
| `memory_controller_util_pct` | `rocm-smi` `Memory Activity` | `null` si N/A |
| CPU `usage_pct` | `/proc/stat` (échantillonnage 0,5 s) | — |
| CPU `temperature_c` | hwmon `k10temp` `Tctl` | — |
| RAM `*_gib` / `ram_used_pct` | `/proc/meminfo` | — |
| `box` | `socket.gethostname()` | — |

> **Piège multi-GPU connu :** les indices `cardN` de `rocm-smi` ne
> correspondent **pas** à l'ordre des `cardN` du sysfs (observé inversé sur
> Ryzen 9700X + 9070 XT). Le daemon associe donc chaque GPU rocm-smi à sa
> carte sysfs via les **IDs PCI Device/Subsystem**, jamais par index.
> C'est ce qui garantit que temp/puissance/ventilo/VRAM sysfs arrivent sur
> la bonne carte.

## Limites iGPU / APU (à connaître)

Ces valeurs s'appliquent **par carte** : une dGPU (9070 XT) expose ventilo
et TDP réels via hwmon, une iGPU passive non.

- **Ventilateur : `null`** sur les iGPU passives (Radeon 610M, 8060S…) —
  ni `rocm-smi` ni le hwmon n'expose de vitesse de ventilo. Jamais de `0`
  inventé. Sur une dGPU, `fan_speed_pct = fan1_input / fan1_max`.
- **Mémoire unifiée (APU).** Le GPU et le CPU partagent la RAM système.
  `amd-smi` expose la **tranche de mémoire adressable par le GPU**
  (`used/total MB`) ; c'est ce que nous renvoyons. Ce n'est **pas** la RAM
  système (celle-là est dans `cpu.ram_*`). Sur une dGPU, la VRAM vient de
  sysfs `mem_info_vram_used/total` (ex. 16 Go sur la 9070 XT).
- **Puissance : `power_limit_w` = `null`** quand la carte n'expose pas de
  plafond (`power1_cap` absent sur l'APU) ; dans ce cas `power_usage_pct`
  est aussi `null`. Sur la 9070 XT, le cap (330 W) est lu et le % calculé.
  `power_draw_w` est toujours fourni quand lisible.
- **`memory_controller_util_pct` = `null`** quand `Memory Activity` renvoie
  `N/A` (cas observé) — c'est la bande passante du contrôleur mémoire,
  distincte du % d'occupation.

## Dépannage : « je ne vois qu'un seul GPU / des null »

Symptôme typique : le daemon sert un seul GPU nommé `AMD GPU 0` avec la
quasi-totalité des champs à `null`. Cause : `rocm-smi` absent du `PATH`
du service systemd (il vit dans `/opt/rocm/bin`, hors du PATH minimal de
systemd). Le daemon résout maintenant `rocm-smi`/`amd-smi` hors du PATH
(`/opt/rocm*/bin` inclus) — vérifiez dans le journal :
`journalctl -u amd-gpu-stats | grep rocm`. Si l'unité systemd est
ancienne, ajouter `Environment=PATH=/opt/rocm/bin:...` (fourni dans
`amd-gpu-stats.service`).

## Fichiers

| Fichier | Rôle |
|---------|------|
| `amd_gpu_stats.py` | Le daemon (stdlib uniquement) |
| `amd-gpu-stats.service` | Unité systemd |
| `test_contract.py` | Test du contrat JSON (vérifie toutes les clés attendues par l'intégration HA) |
| `README.md` | Ce document |

## Installation (systemd)

```bash
# 0) ajuster WorkingDirectory / ExecStart / User= dans l'unité si besoin
#    (défaut : /home/thomas/workspace/AMD_GPU_Metric_DEAMON)
# 1) copier l'unité
sudo cp amd-gpu-stats.service /etc/systemd/system/
# 2) recharger + activer
sudo systemctl daemon-reload
sudo systemctl enable --now amd-gpu-stats
# 3) vérifier
systemctl status amd-gpu-stats
curl -s http://127.0.0.1:8791/health
curl -s http://127.0.0.1:8791/ | python3 -m json.tool
```

### Lancer sans systemd (test manuel)

```bash
AMD_GPU_STATS_PORT=8791 python3 amd_gpu_stats.py
# autre terminal :
curl -s http://127.0.0.1:8791/
curl -s http://127.0.0.1:8791/health
```

## Compatibilité Home Assistant

Le daemon émet les **mêmes clés** attendues par l'intégration `nvidia_gpu`
(cf. `nvidia_gpu/coordinator.py` `_EXPECTED_KEYS` et `sensor.py`
`GPU_SENSORS` / `SYSTEM_SENSORS`) :

- GPU : `gpu_utilization_pct`, `memory_used_pct`, `memory_used_gib`,
  `memory_total_gib`, `power_draw_w`, `power_limit_w`, `power_usage_pct`,
  `temperature_c`, `fan_speed_pct` (+ `name`, `uuid`, `driver_version`,
  `memory_controller_util_pct`)
- Système : `cpu.name`, `cpu.usage_pct`, `cpu.temperature_c`,
  `cpu.ram_used_gib`, `cpu.ram_total_gib`, `cpu.ram_used_pct`
- Métadonnées : `box`, `poll_interval_s`, `collected_at`, `gpus[]`

L'intégration lit la liste `gpus[]` (shape v2) avec repli sur les clés top-level
(shape v1, également fournies). **Zéro modification HA requise** — il suffit de
pointer l'intégration sur `http://<machine>:8791/`.

> Note : le champ `box` (hostname) est utilisé par l'intégration pour
> disambiguer plusieurs boîtiers ; il est correctement rempli ici.

## Robustesse

- Si `rocm-smi`/`amd-smi` échouent ou renvoie une sortie illisible, le daemon
  **logue** l'erreur et renvoie **503** (jamais 500) sur `GET /` ; le poll
  suivant retente automatiquement.
- Chaque métrique réellement indisponible renvoie **`null`** (jamais `0`
  inventé).
- `GET /health` renvoie toujours `200 {"status":"ok"}` tant que le processus
  tourne (indépendant du succès du dernier poll).

## ⚠️ Disclaimer

Ce programme a été développé **entièrement avec l'aide d'une IA** (agent
Hermes / modèles de langage). Le code est fourni **tel quel, sans garantie** —
vérifiez-le avant de l'exploiter en production.

## Licence

MIT.
