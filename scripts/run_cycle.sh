#!/usr/bin/env bash
# Foreground SakuraDou loop:
#   build if needed -> bootstrap if fresh -> self-play -> train -> gate -> iterate
# Every line is timestamped by either Python logging or timestamp_filter.py.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TZ="${TZ:-Asia/Shanghai}"

PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
FILTER="$ROOT/scripts/timestamp_filter.py"
if [ ! -x "$PYTHON_BIN" ]; then
  printf '%s | ERROR | runner | PYTHON_BIN is not executable: %s\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$PYTHON_BIN" >&2
  exit 1
fi

trap 'exit 130' INT TERM
printf '%s | runner | SakuraDou foreground loop starting in %s\n' \
  "$(date '+%Y-%m-%d %H:%M:%S')" "$ROOT"

bash "$ROOT/scripts/build_cpp.sh" 2>&1 | "$PYTHON_BIN" -u "$FILTER"
build_status=${PIPESTATUS[0]}
if [ "$build_status" -ne 0 ]; then
  printf '%s | ERROR | runner | C++ build/test failed with code %d; not starting the loop\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$build_status" >&2
  exit "$build_status"
fi

restart_delay="${SAKURA_RESTART_DELAY:-5}"
while true; do
  "$PYTHON_BIN" -u -m sakuradou.cycle "$@" 2>&1 | "$PYTHON_BIN" -u "$FILTER"
  cycle_status=${PIPESTATUS[0]}
  if [ "$cycle_status" -eq 0 ] || [ "$cycle_status" -eq 130 ] || [ "$cycle_status" -eq 143 ]; then
    exit "$cycle_status"
  fi
  printf '%s | runner | cycle process exited with code %d; auto-restarting in %ss; state is preserved\n' \
    "$(date '+%Y-%m-%d %H:%M:%S')" "$cycle_status" "$restart_delay"
  sleep "$restart_delay"
done

