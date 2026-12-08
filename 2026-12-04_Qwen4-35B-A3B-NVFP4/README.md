# Qwen4-35B-A3B NVFP4 (RadixArk) — single GB10, b12x stack

**What it is:** `RadixArk/Qwen4-35B-A3B-NVFP4`, 40 layers, 256 experts / 8 active, linear+full attention (3+1), hyper-connection, PLE ngram memory, its own 1-layer MTP, NVFP4 (W4A4, group 16) experts, FP8 PLE. 46.9 GB of weights, of which **20.5 GB is the PLE ngram table** — that is what dictates memory.

**Where:** `/usr/src/gb10-recipes/2026-12-04_Qwen4-35B-A3B-NVFP4_b12x/` — `runme.sh` + `build_view.py`. No YAML, no `run-recipe.py`, no image swap: the same `vllm-node-b12x-20261102` that prod runs on.

## The one genuinely problematic point, and how it was handled

The checkpoint declares the name `qwen4_moe` / `Qwen4MoeForConditionalGeneration`. The 2026-11-02 image **only registers the `qwen4_exp` archetype** (among 391 arches there is no `Qwen4*` without `Exp`). This is not an incomplete download, not a config error: the checkpoint and the image speak two naming schemes from two different generations.

The fix is not a patch: the checkpoint **already speaks the exp dialect in every respect** — the weight keys (`hyper_connection_mixer`, `attn_hyper_connection`, `linear_attn.in_proj_a/b/qkv/z`, `mlp.experts.*`, `ple.ple_embedding.ngram_embedding.shard_N`) and the PLE storage dtype (`F8_E4M3`) are exactly what `vllm/models/qwen4_exp` expects. Hence the view symlink plus a single rewritten `config.json`, with three `model_type` fields and the `architectures` rename.

**Without that, nothing is rewritten between the checkpoint and kernel execution.** No mod, no vLLM patch, no weight conversion.

## What I verified, and did not just write down

- **Checkpoint intact:** 11 shards, 44748 MiB (=46.9 GB), zero `.incomplete` blobs. The early `du` showed 11 MB — that was just the symlink; the blobs carry the real size.
- **Config gate inside the actual image, executed:** `get_config("/tmp/view", trust_remote_code=True)` → `Qwen4ExpConfig`, text: `Qwen4ExpTextConfig`, 40 layers, 256 experts, `ple_layer_ids=[2]`, and `INFO Resolved PLE embedding storage dtype from checkpoint: float8_e4m3fn` appeared. This is the deepest gate short of booting; this is where it would fail if the arch switch did not work.
- **View builder live:** 30 files linked, the shard symlinks point at real blobs.
- **`runme.sh check` ran live**, and the memory guard fired: `masik vLLM fut (vllm_qwen38fn)`. That is a good sign, not an error — see below.
- `bash -n` clean.

**What I have NOT tested:** weight loading, kernel path, tokenizer. Those need a real boot, and that is the next decision.

## The decision that comes before running

The guard rightly stopped you: prod (`vllm_qwen38fn`, 125B INT4) is ~73 GB weights + 13 GB KV, and this is 47 GB weights + KV. **On 128 GB the two do not fit.** I am not deciding for you which one to stop; the recipe will still run if `NAME`/`PORT` differ, but I am not tricking the RAM out of it.

## Running

```
cd /usr/src/gb10-recipes/2026-12-04_Qwen4-35B-A3B-NVFP4_b12x
./runme.sh check          # if the guard fires here, stop prod
./runme.sh start          # ~5-8 min; Ctrl-C does not stop it, only the tail
./runme.sh probe          # 256 tokens, T=0, tok/s
./runme.sh stop
```

Port **8010** — so it does not collide with prod on `:8000` if you do end up running them together.

## Env knobs worth playing with

- `Q4_MOE=auto|b12x` — `auto` for the first pass. This is NVFP4, so `b12x` MoE is **legal** here (unlike the INT4/AutoRound branch, which raises `ValueError` at boot); look for the speed here, but only after a clean boot.
- `Q4_PLE=disk|ram` — `disk` by default. 20.5 GB table; with `ram` roughly ~55 GB of the 128 GB is left for KV and active weights.
- `Q4_MM=0|1` — `--language-model-only` by default, i.e. text-only. The vision tower (27 blocks) is off for now; that keeps first-boot risk lowest.
- `Q4_MTP=1` — enables the checkpoint's own 1-layer MTP draft, with no separate folder needed. On the 125B here k=4 was the sweet spot; here it is 1, no more.
- `Q4_KV=8g`, `Q4_MAXLEN=262144` — the checkpoint advertises 1M, we start at 256K.
- `Q4_PREFILL_A4=1|0` — `1`: W4A4 prefill; `0`: W4A16, less compute craziness, more RAM.

## What I deliberately left alone

- `--block-size` is not set. On the 125B branch 1632 was needed for the QSA ring; the ring here is different, and I will not write it in from a guess.
- No tool-call/reasoning parser wired up. `tokenizer-compat/` and `test_compat_tool_order.py` in the checkpoint suggest the parser format is not identical to `qwen3_coder`'s; I will not open that up on a hunch.
- No `--chat-template`. The repo's `tokenizer_config.json` brings its own template.
- No `--quantization`. vLLM detects `modelopt` NVFP4 on its own; if it does not, the error message says more precisely than my guess would.
