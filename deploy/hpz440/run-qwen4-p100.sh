#!/usr/bin/env bash
# Single-instance + RAM gate launcher for strata-p100 on hpz440 (62 GiB RAM, 1x Tesla P100 16 GB).
set -euo pipefail

STRATA_DIR="${STRATA_DIR:-/home/adminadmin/strata-p100}"
CFG="${STRATA_CFG:-/home/adminadmin/strata-data/qwen4-35b-q4kxl/qwen4-35b-q4kxl-p100.json}"
PORT="${STRATA_PORT:-8080}"
NEED_AVAIL_GIB="${STRATA_NEED_AVAIL_GIB:-56}"
LOCK="/run/lock/strata-p100.lock"

die() {
  echo "run-qwen4-p100.sh: refuse start - $1" >&2
  echo "  override RAM gate if intentional: STRATA_NEED_AVAIL_GIB=0 $0" >&2
  exit 1
}

if [ -w /run/lock ]; then
  exec 9>"$LOCK"
  flock -n 9 || die "another start holds $LOCK"
fi

OLD=$(pgrep -f "serve[/.]server" | tr '\n' ' ' || true)
[ -z "$OLD" ] || die "serve.server already running (pid: $OLD)"

if ss -ltn 2>/dev/null | grep -q ":$PORT[[:space:]]"; then
  die "port $PORT is already listening"
fi

AVAIL=$(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo)
[ -n "$AVAIL" ] || die "cannot read MemAvailable"
[ "$AVAIL" -ge "$NEED_AVAIL_GIB" ] || die "MemAvailable ${AVAIL} GiB < required ${NEED_AVAIL_GIB} GiB"

cd "$STRATA_DIR"
exec "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/terminal/serve/server.py" \
  --engine strata \
  --config "$CFG" \
  --host 0.0.0.0 \
  --port "$PORT"
