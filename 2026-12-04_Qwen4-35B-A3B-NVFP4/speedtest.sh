#!/usr/bin/env bash
# Speed-test the Qwen4-35B-A3B-NVFP4 recipe with the Spark Arena v2 profile.
#
#   ./speedtest.sh              benchmark the server that is ALREADY running
#   ./speedtest.sh launch       let sparkrun start the recipe itself, then bench
#   ./speedtest.sh dry          print what would happen, start nothing
#
# Anything after those words is passed straight to sparkrun, e.g.:
#   ./speedtest.sh dry --timeout 600
#   ./speedtest.sh launch --port 8010 -o max_model_len=262144
#
# Env overrides: PROFILE=spark-arena-v1  PORT=8010  TIMEOUT=3600
set -euo pipefail
cd "$(dirname "$0")"

RECIPE=radixark-qwen4-35b-a3b-nvfp4-vllm.yaml
PROFILE="${PROFILE:-spark-arena-v2}"
PORT="${PORT:-8010}"
TIMEOUT="${TIMEOUT:-14400}"

# llama-benchy forwards served_model_name verbatim as the model id, so it has to
# match what the target actually answers to. Defaulted per mode below; override
# with ALIAS=...

mode="${1:-running}"
shift || true

case "$mode" in
  running)
    # Bench whatever already listens on the recipe's port (currently vllm_Qwen4).
    # sparkrun attaches instead of launching, so nothing competes for memory.
    set -- --skip-run "$@"
    ;;
  launch)
    # sparkrun brings its own container up. Port 8000 is taken by the running
    # server, hence the separate default.
    set -- --port "$PORT" "$@"
    ;;
  dry)
    set -- --skip-run -n "$@"
    ;;
  *)
    echo "usage: $0 [running|launch|dry] [extra sparkrun args...]" >&2
    exit 2
    ;;
esac

# A hand-launched server still answers to its old aliases; a sparkrun-launched
# one answers to whatever the recipe sets.
if [[ -z "${ALIAS:-}" ]]; then
  case "$mode" in
    launch) ALIAS="RadixArk/Qwen4-35B-A3B-NVFP4" ;;
    *)      ALIAS="qwen" ;;
  esac
fi

echo "== profile: $PROFILE =="
echo "== mode:    $mode =="
echo "== alias:   $ALIAS =="

# No --trust: the recipe carries no host paths and no absolute model path.
exec sparkrun benchmark performance "$RECIPE" \
  --profile "$PROFILE" \
  --timeout "$TIMEOUT" \
  --fresh \
  -o "served_model_name=$ALIAS" \
  "$@"