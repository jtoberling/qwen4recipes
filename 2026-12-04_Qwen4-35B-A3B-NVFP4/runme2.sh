gb10_inference --server --port 8001 \
  --model-dir /data/models/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7/ \
  --draft-dir /data/models/huggingface/hub/models--doth4580--Qwen4-35B-A3B-Dflash2-NVFP4/ \
  --spec-source dflash2 \
  --max-batch 8 \
  --max-seq-len 512000  \
  --kv-cache k8v4 \
  --reasoning-effort low \
  --prefix-cache on --thermal-guard off