#!/usr/bin/env python3
"""Build the served-model view for RadixArk/Qwen4-35B-A3B-NVFP4.

The checkpoint declares `qwen4_moe` / `Qwen4MoeForConditionalGeneration`; the
b12x image (vllm-node-b12x-20261102) only registers `qwen4_exp` /
`Qwen4Exp*`. Everything else in the checkpoint already speaks the exp dialect:
the weight-key layout (hyper_connection_mixer, attn_hyper_connection,
linear_attn.in_proj_*, mlp.experts.*, ple.ple_embedding.ngram_embedding.shard_N)
and the PLE storage dtype (F8_E4M3) are what vllm/models/qwen4_exp expects.

So the view is: symlink every file from the snapshot (zero copy, the 47 GB
stays where it is) + one rewritten config.json with three model_type fields and
architectures renamed. Nothing else is touched -- no vLLM patch, no mod.
"""
import json
import os
import sys


def main(src: str, out: str) -> int:
    if not os.path.isdir(src):
        print(f"FATAL: snapshot not found: {src}", file=sys.stderr)
        return 1
    os.makedirs(out, exist_ok=True)

    linked = 0
    for f in sorted(os.listdir(src)):
        p = os.path.join(src, f)
        if not os.path.exists(p) or f == "config.json":
            continue
        d = os.path.join(out, f)
        if os.path.islink(d) or os.path.exists(d):
            os.remove(d)
        os.symlink(os.path.realpath(p), d)
        linked += 1

    cfg_path = os.path.join(out, "config.json")
    with open(os.path.join(src, "config.json")) as fh:
        c = json.load(fh)

    before = (c.get("model_type"), tuple(c.get("architectures") or ()),
              c.get("text_config", {}).get("model_type"),
              c.get("vision_config", {}).get("model_type"))
    c["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    c["model_type"] = "qwen4_exp"
    c.setdefault("text_config", {})["model_type"] = "qwen4_exp_text"
    c.setdefault("vision_config", {})["model_type"] = "qwen4_exp"
    with open(cfg_path, "w") as fh:
        json.dump(c, fh, indent=1)

    print(f"view: {linked} files linked, config rewritten")
    print(f"  model_type:  {before[0]} -> qwen4_exp")
    print(f"  arch:        {before[1]} -> ('Qwen4ExpForConditionalGeneration',)")
    print(f"  text_config: {before[2]} -> qwen4_exp_text")
    print(f"  vision:      {before[3]} -> qwen4_exp")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
