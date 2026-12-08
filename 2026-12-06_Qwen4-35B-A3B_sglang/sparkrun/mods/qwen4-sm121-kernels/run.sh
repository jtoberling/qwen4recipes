#!/bin/bash
# qwen4-sm121-kernels mod — installs the SM121-tuned kernel overrides and the
# pruned DFlash draft-vocab head into the lmsysorg/sglang:qwen4 image before
# the serve command starts. This is the sparkrun equivalent of the read-only
# bind-mounts that serve_1x_spark.sh applies via PATCH_SPECS.
#
# The mod directory (this folder, docker-cp'd to /workspace/mods/<name>) is the
# source of truth for the patch files; they are copied over the image defaults.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SGLANG_GEMM="/sgl-workspace/sglang/python/sglang/kernels/ops/gemm"
SGLANG_QSA="/sgl-workspace/sglang/python/sglang/srt/layers/attention/qsa"
SITE_PKG="/opt/sglang/lib/python3.12/site-packages"

place() { # place <src> <dest>
  mkdir -p "$(dirname "$2")"
  cp -f "$1" "$2"
  echo "[qwen4-sm121-kernels] installed $1 -> $2"
}

# SM121 CUDA + Python kernel overrides (overwrite the image's defaults)
place kernels/hc_mix_sm121.cu                    "$SGLANG_GEMM/hc_mix_sm121.cu"
place kernels/qwen4_sm121_ops.cu                 "$SGLANG_GEMM/qwen4_sm121_ops.cu"
place patches/hc_mix_sm121.py                    "$SGLANG_GEMM/hc_mix.py"
place patches/qsa_sm121.py                       "$SGLANG_QSA/sparse_attn.py"
place patches/qwen4_sm121_sitecustomize.py       "$SITE_PKG/sitecustomize.py"

# Pruned DFlash draft-vocab head. DORMANT under the current NEXTN recipe: the
# recipe does not set QWEN4_DFLASH_VOCAB_IDS, so sitecustomize's DFlash2 patch
# never fires and this file is unused. Kept for a possible DFlash2 fallback.
if [[ -f draft_vocab_ids.json ]]; then
  cp -f draft_vocab_ids.json /workspace/qwen4-draft_vocab_ids.json
  echo "[qwen4-sm121-kernels] installed draft_vocab_ids.json -> /workspace/qwen4-draft_vocab_ids.json"
else
  echo "[qwen4-sm121-kernels] WARN: draft_vocab_ids.json not bundled; serving without the pruned draft head." >&2
fi