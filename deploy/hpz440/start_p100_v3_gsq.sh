#!/usr/bin/env bash
# Single-instance + memory gate launcher for strata-p100 (0.1.88) on hpz440
# Model: qwen4-35b-a3b-abliterated-codeagent-v3-gsq-rco-iq3_xxs + DFlash2 (256K context)
set -euo pipefail

PORT="${1:-8080}"
NEED_AVAIL_GIB="${STRATA_NEED_AVAIL_GIB:-42}"
LOCK="/run/lock/strata-p100.lock"

die() {
  echo "start_p100_v3_gsq.sh: refused - $1" >&2
  exit 1
}

if [ -w /run/lock ]; then
  exec 9>"$LOCK"
  flock -n 9 || die "another start is already running ($LOCK)"
fi

OLD=$(pgrep -f "serve[/.]server" | tr '\n' ' ' || true)
[ -z "$OLD" ] || die "another server.py is running (pid: $OLD)"

if ss -ltn 2>/dev/null | grep -q ":${PORT}[[:space:]]"; then
  die "port ${PORT} is already in use"
fi

AVAIL=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
[ -n "$AVAIL" ] || die "cannot read MemAvailable"
[ "$AVAIL" -ge "$NEED_AVAIL_GIB" ] || die "MemAvailable ${AVAIL} GiB < ${NEED_AVAIL_GIB} GiB required"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="/home/adminadmin/strata-p100/terminal${PYTHONPATH:+:$PYTHONPATH}"
cd "/home/adminadmin/strata-p100"
exec "/home/adminadmin/Strata-qwen4/.venv/bin/python" \
  "/home/adminadmin/strata-p100/terminal/serve/server.py" \
  --engine strata \
  --config "/home/adminadmin/strata-p100/deploy/hpz440/qwen4-v3-gsq-iq3xxs-p100.json" \
  --port "$PORT"
