#!/bin/bash
# KISS launcher for the NEXTN + fp8-KV sglang recipe (sparkrun path).
#
#   ./runme.sh                                     # launch (detached, waits for readiness)
#   ./runme.sh --dry-run                           # preview only, no container
#   ./runme.sh --port 8001 -o max_model_len=262144 # any sparkrun override works
#
# Stop later with:  sparkrun stop
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec sparkrun run "${SCRIPT_DIR}/qwen4-35b-a3b-nvfp4-dflash-sglang.yaml" "$@"