#!/bin/bash
# Qwen4-35B-A3B on one DGX Spark — myllmbox patched-image stack.
# Same stack as recipe.yaml, launched by hand. Ctrl-C stops it.
#
# DFlash2 taps are baked into this image (config.py marks it "MBX 61"), so no
# taps patch is applied here — running the old one would hash-mismatch and abort.

cd "$(dirname "$0")"

#    --allowed-local-media-path / \


docker run -dt --rm \
  --gpus all \
  --ipc host \
  --network host \
  --shm-size 16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --name vllm_Qwen4_forum \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_MARLIN_USE_ATOMIC_ADD=1 \
  -e HF_HUB_OFFLINE=1 \
  -e QWEN4_DEFAULT_THINKING_BUDGET=65536 \
  -e MBX_DEPTH_MODE=dynamic \
  -e MBX_DEPTH_MIN=2 \
  -e MBX_DEPTH_START=7 \
  -e MBX_DEPTH_WINDOW=48 \
  -e MBX_DEPTH_PROMOTE=35,20 \
  -e MBX_DEPTH_DEMOTE=8,4 \
  -e MBX_DEPTH_CEIL='[4 -> 6, 8 -> 5]' \
  -e MBX_DEPTH_SYNCFREE=1 \
  -e MBX_DFLASH_DRAFT_HEAD=nvfp4 \
  -e TORCH_CUDA_ARCH_LIST=12.1a \
  -e FLASHINFER_CUDA_ARCH_LIST=12.1a \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e MALLOC_MMAP_THRESHOLD_=65536 \
  -e MALLOC_TRIM_THRESHOLD_=131072 \
  -e PYTHONUNBUFFERED=1 \
  -v /data:/data \
  -v /data/cache:/root/.cache \
  -v /data/cache/vllm:/root/.cache/vllm \
  -v /data/cache/flashinfer:/root/.cache/flashinfer \
  -v /data/cache/triton:/root/.triton \
  -v "$(pwd)/mods:/mods:ro" \
  --entrypoint /bin/bash \
  myllmbox/qwen4-35b-a3b-vllm:v1.1@sha256:1165ebc90b8e0b4aadcf381649a51fc00723a58168e7f31b7bd1373b69ee9e6b \
   -c " \
    python3 /mods/qwen4-thinking-budget/apply_thinking_budget.py &&
    taskset -c 5-9,15-19 \
     vllm serve \
     /data/models/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7 \
    --served-model-name qwen \
    --host 0.0.0.0 --port 8000 \
    --trust-remote-code \
    --allowed-origins '[\"*\"]' \
    --limit-mm-per-prompt '{\"image\":2,\"video\":1}' \
    --mm-processor-kwargs '{\"max_pixels\":33000000}' \
    --dtype bfloat16 \
    --kv-cache-dtype nvfp4 \
    --gpu-memory-utilization 0.72 \
    --max-model-len 512k \
    --max-num-seqs 16 \
    --max-num-batched-tokens 32768 \
    --block-size 1344 \
    --async-scheduling \
    --enable-prompt-tokens-details \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --attention-config.indexer_kv_dtype fp8 \
    --engram-config '{\"cpu_offload\":false}' \
    --disable-flashinfer-autotune \
    --quantization-config '{\"targets\":{\"re:.*\\\\.linear_attn\\\\.(in_proj_qkvz|out_proj)$\":\"nvfp4_weight_only\",\"re:.*\\\\.mlp\\\\.shared_expert\\\\.(gate_up_proj|down_proj)$\":\"nvfp4_weight_only\",\"re:.*\\\\.self_attn\\\\.(qkv_proj|o_proj)$\":\"fp8_per_channel\"}}' \
    --enable-prefix-caching \
    --moe-backend marlin \
    --generation-config vllm \
    --override-generation-config '{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"presence_penalty\":1.5,\"min_p\":0.05}' \
    --enable-chunked-prefill \
    --mamba-ssm-cache-dtype bfloat16 \
    --speculative-config '{\"method\":\"dflash\",\"model\":\"/data/models/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7\",\"num_speculative_tokens\":7,\"rejection_sample_method\":\"block\",\"draft_sample_method\":\"probabilistic\",\"kv_cache_dtype\":\"bfloat16\"}' \
    --default-chat-template-kwargs '{\"reasoning_effort\":\"xhigh\"}'
    --compilation-config '{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\"}' \
"

