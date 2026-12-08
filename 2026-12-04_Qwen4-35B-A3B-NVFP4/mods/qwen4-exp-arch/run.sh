#!/usr/bin/env bash
# run.sh — executed inside the container before `vllm serve`.
#
# The checkpoint announces `qwen4_moe` / Qwen4MoeForConditionalGeneration, but
# this image registers only `Qwen4ExpForConditionalGeneration`. Everything else
# in the checkpoint already speaks the exp dialect (weight-key layout, PLE
# storage dtype), so renaming the four identifying fields is the whole fix:
# no vLLM patch, no weight conversion.
set -euo pipefail

CFG="$(find "${HF_HOME:-/cache/huggingface}/hub" -path "*Qwen4-35B-A3B-NVFP4*/config.json" 2>/dev/null | head -1)"

if [[ -z "$CFG" ]]; then
  echo "[ERROR] config.json for Qwen4-35B-A3B-NVFP4 not found under ${HF_HOME:-/cache/huggingface}/hub" >&2
  exit 1
fi

python3 - "$CFG" <<'PYEOF'
import json, sys

path = sys.argv[1]
with open(path) as fh:
    cfg = json.load(fh)

if cfg.get("model_type") == "qwen4_exp":
    print("[INFO] config.json already rewritten; nothing to do.")
    sys.exit(0)

cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["model_type"] = "qwen4_exp"
cfg.setdefault("text_config", {})["model_type"] = "qwen4_exp_text"
if "vision_config" in cfg:
    cfg["vision_config"]["model_type"] = "qwen4_exp"

with open(path, "w") as fh:
    json.dump(cfg, fh, indent=1)

print("[INFO] rewrote %s -> qwen4_exp / Qwen4ExpForConditionalGeneration" % path)
PYEOF