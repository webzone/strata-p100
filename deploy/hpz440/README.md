# hpz440 Deployment Templates (`strata-p100`)

Templates for deploying `strata-p100` on `hpz440` (1x Tesla P100 16 GB, 62 GiB DDR4-2133, Xeon E5-1650 v4 6C/12T).
Do not overwrite the running `/etc/systemd/system/strata.service` until A/B verification passes.

## Files

- `qwen4-35b-q4kxl.json.in` — Server config template for Qwen4-35B-A3B (`UD-Q4_K_XL` + `Q8_0` engram in RAM + DFlash2, 256K context, keyless LAN, `/metrics` CORS).
- `run-qwen4-p100.sh` — Single-instance wrapper (`flock` + `serve.server` process gate + port gate + `MemAvailable >= 56 GiB` OOM guard).
- `strata-p100.service` — Systemd service template.
