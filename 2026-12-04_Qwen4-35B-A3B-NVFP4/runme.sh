#!/bin/bash

#  -e VLLM_LOGGING_LEVEL=DEBUG

# 2026-12-04
# docker pull eugr/spark-vllm:latest
# Patch:
#  - pip install --upgrade transformers
#  - pip install torchcodec

python3 build_view.py \
  "/data/models/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7/" \
  "/usr/src/gb10-recipes/2026-12-04_Qwen4-35B-A3B-NVFP4/model_view"

docker run --rm -d \
  --gpus all \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --security-opt seccomp=unconfined \
  --security-opt apparmor=unconfined \
  --name vllm_Qwen4 \
  -e HF_TOKEN=$HF_TOKEN \
  -e B12X_DISK_BACKEND=io_uring \
  -e CUTE_DSL_ARCH=sm_121a \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_SSM_CONV_STATE_LAYOUT=DS \
  -e VLLM_USE_AOT_COMPILE=1 \
  -e VLLM_USE_MEGA_AOT_ARTIFACT=1 \
  -e B12X_POLICY_MODE=auto \
  -e VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=1 \
  -e B12X_W4A16_A4_PREFILL=1 \
  -e SAFETENSORS_FAST_GPU=1 \
  -v /data:/data \
  -v /data/cache:/root/.cache \
  -v /home/jtoberling/.cache/huggingface:/root/.cache/huggingface \
  -v /data/cache/vllm:/root/.cache/vllm \
  -v /data/cache/flashinfer:/root/.cache/flashinfer \
  -v /data/cache/triton:/root/.cache/triton \
  -v /data/cache/b12x:/root/.cache/.b12x \
  -v "$(pwd)/sitecustomize.py:/etc/python3.12/sitecustomize.py" \
  -v "$(pwd)/model_view:/model_view" \
  eugr/spark-vllm:patched-2026-12-04 \
     taskset -c 5-9,15-19 \
     vllm serve \
     /model_view/ \
     --served-model-name qwen Qwen4-35B-A3B-NVFP4 \
     --host 0.0.0.0 \
     --port 8000 \
     --allowed-origins '["*"]' \
     --gpu-memory-utilization 0.65 \
     --trust-remote-code \
     --tensor-parallel-size 1 \
     --pipeline-parallel-size 1 \
     --enable-prefix-caching \
     --enable-chunked-prefill \
     --dtype bfloat16 \
     --kv-cache-dtype fp8 \
     --quantization modelopt_mixed \
     --block-size 16 \
     --load-format fastsafetensors \
     --max-model-len 512000 \
     --max-num-seqs 8 \
     --max-num-batched-tokens 4096 \
     --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
     --linear-backend b12x \
     --no-enable-flashinfer-autotune \
     --reasoning-parser qwen3 \
     --tool-call-parser qwen3_xml \
     --enable-auto-tool-choice \
     --compilation-config '{"pass_config":{"fuse_act_quant":true}}' \
     --override-generation-config '{"temperature": 0.6, "top_p": 0.9, "top_k": 25, "repetition_penalty": 1.15}' \
     --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
     --allowed-local-media-path '/' \
     --limit-mm-per-prompt '{"image":2,"video":1}' \
     --chat-template /model_view/tokenizer-compat/chat_template.jinja

