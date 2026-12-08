#!/bin/bash

# 2026-12-06: launch via the recipe-LOCAL serve_1x_spark.sh copy, not the HF
# hub snapshot blob below. The blob is cache-managed (content-addressed, may be
# GC'd) and must not be edited; the two copies were byte-identical when this
# was changed. Provenance of the original script:
#   /data/models/huggingface/hub/models--cfkydev--Qwen4-35B-A3B-NVFP4-DGX-Spark/snapshots/f1d2e05aad93ea7620252509500869ad4e747758/serve_1x_spark.sh
#   -> ../../blobs/514feea3e3b13facd04d199a52127d5fd229cd77

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_DIR="${SCRIPT_DIR}/models/Qwen4-35B-A3B-NVFP4-DGX-Spark"
#/data/models/huggingface/hub/models--cfkydev--Qwen4-35B-A3B-NVFP4-DGX-Spark/snapshots/f1d2e05aad93ea7620252509500869ad4e747758/
export DRAFT_MODEL_DIR="${SCRIPT_DIR}/models/Qwen4-35B-A3B-Dflash2"
#/data/models/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-DFlash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/
export ENV_FILE="${SCRIPT_DIR}/env"

exec "${MODEL_DIR}/serve_1x_spark.sh" start