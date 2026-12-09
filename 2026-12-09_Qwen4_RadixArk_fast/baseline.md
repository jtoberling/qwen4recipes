# Speed baseline — DGX Spark (GB10)

Two measurement methods live in this file. **Do not mix them.**

| Section | Method | Comparable to |
|---|---|---|
| [Part 3 — vLLM stack](#part-3--the-vllm-stack-this-directory-runs) | `tool-eval-bench` → llama-benchy 0.4.0, controlled | the forum post and Spark Arena |
| [Parts 1–2 — sglang setups](#parts-12--sglang-setups-log-derived) | serving-log aggregates, real traffic | each other only |

Log-derived medians are **not** pp or tg and must not be quoted as such; see
[Part 2](#filters-applied-both-sglang-setups).

---

# Parts 1–2 — sglang setups (log-derived)

Recorded 2026-12-09, before the vLLM stack in this directory was started.
Purpose: measured numbers for *this box*, so the new stack is compared against
what the hardware actually does rather than a figure quoted from someone else's
machine.

**Both measurements are the same checkpoint on the same image.** Setup B differs
from A only in speculation algorithm and a few memory settings, which makes
A-vs-B a clean comparison and B the closer analogue of the DFlash2 stack about
to be launched.

| | **Setup A — NEXTN** | **Setup B — DFLASH** |
|---|---|---|
| Container | `sparkrun_bdd007819c30607b_…_solo` | `qwen4-1xspark` (exited) |
| Status | running, up ~23 h | stopped 2026-12-08 19:37, exit 137, **not** OOM |
| Image | `lmsysorg/sglang:qwen4` | `lmsysorg/sglang:qwen4` |
| Checkpoint | `cfkydev/Qwen4-35B-A3B-NVFP4-DGX-Spark` @ `f357a525…` | same weights, local copy |
| Speculation | `NEXTN`, 3 steps, eagle-topk 1, 4 draft tokens | `DFLASH` + `Qwen4-35B-A3B-Dflash2`, block size 8, bf16 draft KV, block verification |
| mem-fraction-static | 0.65 | 0.70 |
| chunked-prefill-size | 8192 | 16384 |
| KV / indexer dtype | `fp8_e4m3` / `fp8_e4m3` | not set (default) |
| Window | 2026-12-08 20:52 → 12-09 19:55 (~23 h) | 2026-12-06 22:36 → 12-08 19:37 (~45 h) |
| Log | `/tmp/sparkrun_serve.log` *inside* the container | `docker logs` (44,073 lines) |

Setup B also mounts sm_121 kernel patches (`hc_mix_sm121`, `qwen4_sm121_ops`,
`qsa_sm121`) from `2026-12-06_Qwen4-35B-A3B_sglang/`.

Both share: `--max-running-requests 8`, `--context-length 524288`,
`--no-ple-offload-embedding`, `--sleep-on-idle`, `--enable-metrics`.

## Headline numbers (log-derived aggregates, NOT benchy pp/tg)

| | Setup A (NEXTN) | Setup B (DFLASH) |
|---|---|---|
| **Prefill**, full-chunk median | **4,428 tok/s** | **3,696 tok/s** |
| Prefill, full-chunk p90 | 4,583 | 4,275 |
| Prefill samples used / dropped | 2,473 / 206 | 596 / 117 |
| Prefix-cache hit rate | 78.1% | 93.5% |
| **Decode @ 1 stream**, median | **64.8 tok/s** | **70.8 tok/s** |
| Decode @ 1, p90 | 84.7 | 99.1 |
| Decode @ 2 streams, median | 97.7 | 102.5 |
| Decode @ 4 streams, median | *rejected* (n=8) | 126.2 (n=105) |
| Accept length @ 1 stream | 2.29 | **2.56** |
| Accept rate @ 1 stream | 0.43 | 0.22 |

**Setup B decodes ~9% faster at one stream** (70.8 vs 64.8) and pulls a longer
accept length — 2.56 of 8 block positions vs 2.29 of 4 draft tokens. Its lower
accept *rate* is not worse: a bigger draft block offers more candidates per
round, so the fraction accepted falls while the absolute tokens accepted per step
rises.

Setup A prefills faster per chunk (4,428 vs 3,696), but that is partly a chunk
size artefact: A's chunks are 8,192 tokens, B's are 16,384. B's own
`BENCH_REPORT.md` independently reports 3,674.8 tok/s prefill in its 8K bucket —
within 0.6% of the 3,696 measured here, which cross-checks both.

## Filters applied (both setups)

Real artefacts were present and would have made this baseline meaningless:

1. **Impossible prefill rates — dropped above 12,000 tok/s.** A reported
   203,830 tok/s for a 2,280-token batch: an ~11 ms prefill through a 35B MoE,
   impossible on ~250 GB/s. B had 117 such batches too. They are not scattered —
   158 of A's 206 fall in the single hour holding 1,776 of its 3,798 prefill
   batches, i.e. load-correlated timing attribution, not fast hardware. The
   12,000 cut is defended by independent GB10 figures (forum pp2048 4,798–5,842;
   myllmbox 128k prefill 6,311), not by eyeballing the distribution.
2. **Stalled decode steps — dropped below 20 tok/s.** A showed 3–8 tok/s samples
   at running-req 5 and 8.
3. **Thin or bimodal concurrency levels — reported as rejected, not averaged.**
   A's levels 4–8 had 5–65 samples, with p25 = 8.0 but p75 = 165.5 at req 8.
   B's levels 5–6 had 21–23 samples. Threshold: ≥40 usable samples and <15%
   discarded.
4. **Meaningless tiny prefills** — 234 batches of `#new-token: 1` in A (median
   0 tok/s), excluded by the 4,096-token floor.

## Caveats

- **Neither is the stack being started.** This directory serves
  `RadixArk/Qwen4-35B-A3B-NVFP4` under **vLLM** with DFlash2; both baselines are
  **sglang** on a `cfkydev` DGX-Spark-tuned build of that checkpoint. Setup B is
  the closest reference (same drafter, same block size 8), but engine, quant path
  and online-quantisation config all differ.
- **Observational, not benchmarked.** Real-traffic samples over 23 h and 45 h,
  not controlled runs — mixed prompt lengths, cache states and concurrency.
- **Setup B ended by SIGKILL (exit 137), OOMKilled=false** — killed, not
  memory-exhausted. Its tail may not represent steady state.

## Reproduce

```bash
# Setup A (log lives inside the container)
docker exec sparkrun_bdd007819c30607b_a8609ac54240_solo \
  cat /tmp/sparkrun_serve.log > sglang_nextn.log
# Setup B (already exited; docker logs still works)
docker logs qwen4-1xspark > sglang_dflash.log 2>&1
```

Parse `Prefill batch` for `#new-token` / `input throughput (token/s)`, and
`Decode batch` for `#running-req` / `accept len` / `gen throughput (token/s)`.
Apply the four filters above before quoting anything.

---

# Part 3 — the vLLM stack this directory runs

Measured 2026-12-09 ~21:20 with **`tool-eval-bench bench --perf-only`**, which
wraps **llama-benchy 0.4.0** — the same tool, version and settings (`pp2048`,
`tg128`, `runs=3`) the forum post and Spark Arena use. These numbers **are**
comparable to the forum's table. They are **not** comparable to Parts 1–2.

| | This stack | Forum reference |
|---|---|---|
| Image | `myllmbox/qwen4-35b-a3b-vllm:v1.1` @ `sha256:1165ebc9…` | `vllm/vllm-openai:qwen4` @ `sha256:63a160da…` |
| vLLM | `0.1.dev26393+gf247de72b` | same commit |
| Checkpoint | `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3…` | same |
| Drafter | DFlash2, `num_speculative_tokens` 7 | DFlash2, k=7 |
| KV dtype | `nvfp4` + fp8 indexer | fp8 + bf16 indexer |
| gpu-memory-utilization | 0.72 | 0.75 |
| max-model-len | 512000 | 262144 |
| Extras | MBX dynamic draft depth, fused HC kernel, taskset pin | taps patch only |

## Measured results

| Test | pp t/s | tg t/s | TTFT | Total |
|---|---|---|---|---|
| pp2048 tg128 @ d0, c1 | 6,220 | 91.8 | 346 ms | 1,688 ms |
| pp2048 tg128 @ d4096, c1 | 6,595 | 92.2 | 899 ms | 2,234 ms |
| pp2048 tg128 @ d8192, c1 | 6,589 | 93.6 | 1,456 ms | 2,772 ms |
| pp2048 tg128 @ d0, c10 | 6,394 | 309.0 | 2,929 ms | 6,652 ms |
| pp2048 tg128 @ d4096, c10 | 6,483 | 294.2 | 8,356 ms | 11,706 ms |
| pp2048 tg128 @ d8192, c10 | 6,386 | *111.0 — suspect* | 12,719 ms | 17,174 ms |
| pp2048 tg128 @ d0, c16 | 6,496 | **419.7** | 4,652 ms | 8,967 ms |
| pp2048 tg128 @ d4096, c16 | 6,412 | *prefill-bound* | 12,456 ms | 17,734 ms |
| pp2048 tg128 @ d8192, c16 | 6,346 | *prefill-bound* | 18,307 ms | 25,176 ms |

Versus the forum's own table:

| Test | This stack | Forum | Δ |
|---|---|---|---|
| pp2048, c1 | 6,220 – 6,595 | 4,798 ± 78 | **+30%** |
| pp2048, c10 | 6,386 – 6,483 | 5,759 ± 107 | **+11%** |
| tg128, c1 | 91.8 – 93.6 | 96.0 ± 9.4 | parity (inside their spread) |
| tg128, c10 total | 294 – 309 | 353.6 ± 18.8 | **−13%** |

Prefill wins outright. Single-stream decode is a tie. The c10 aggregate deficit
is real but its cause is **unverified** — see below.

**Do not compare c16 against the forum's c10.** Different concurrency levels;
the gap between them says nothing.

## Speculative decoding behaviour

Per-position acceptance, median across 108 windows:

```
pos 1: 72.1%   pos 2: 49.2%   pos 3: 32.7%   pos 4: 21.7%
pos 5: 14.1%   pos 6:  1.2%   pos 7:  0.0%
```

Mean acceptance length **2.93** (max 3.81); 35.7% of drafted tokens accepted
(157,854 of 441,738); one zero-accept window in 109. That beats both sglang
setups (2.56 and 2.29).

**Positions 6 and 7 are dead weight.** An A/B of `num_speculative_tokens: 5` vs
7 is worth running. Note the MBX controller already caps drafting at 5 once
concurrency reaches 8+, so it partially self-corrects under load.

## Read this before quoting any deep-context number

At c16 the d4096/d8192 `tg` figures are **not decode speed**. Dividing the
prompt volume by the measured prefill rate reproduces the reported wall clock:
16 × 10,240 = 163,840 tokens ÷ 6,346 tok/s = **25.8 s predicted vs 25.2 s
actual**. Nearly all the time is prefill. Only the d0 rows measure decode.

This is not resource strain — KV cache peaked at **30.5%**, there were **zero**
preemptions or allocation failures, and prefill throughput never degraded.

**There is no concurrency cap.** `Running: 16, Waiting: 0` occurred **22 times**,
the most common busy state in the log, so `max-num-seqs 16` is reached
normally. Brief dips (`Running: 5, Waiting: 11`, three occurrences) are chunked
prefill consuming the 32,768-token budget while 16 × ~10K-token prompts queue.

## Two errors made and corrected during measurement

Recorded so they are not repeated:

1. **A cold-start sample of 63.6 tok/s** for c1 tg was quoted from a first sweep
   that also showed "deeper context decodes faster". Both were warm-up drift.
   Isolated re-run: 91.8, and flat across depths.
2. **"The scheduler caps at ~5 concurrent"** was inferred from a 15-minute
   window around one test. Counting the whole log refuted it — see above.

Also discarded: log-derived `Avg generation tput` medians (236.6 tok/s) and an
ad-hoc `/v1/completions` probe (127 tok/s). Neither is pp or tg. vLLM measures
rate over the *prior* interval while printing `Reqs Running` read at log time,
so 27 windows report high throughput with zero running requests.

## Startup verified

Every setting took effect: thinking-budget patch (65,536), DFlash2 loaded as
`DFlash2DraftModel` with `num_spec_tokens=7`, Rust frontend launched from
`dist-packages/vllm/vllm-rs`, `kv_cache_dtype=nvfp4` accepted, engram PLE table
resident on `cuda:0`, `max_seq_len=512000`, and **160 layers quantised** — 30+30
`linear_attn` nvfp4, 40+40 `shared_expert` nvfp4, 10+10 `self_attn`
fp8_per_channel, matching the three target regexes exactly. No errors in the
log; the only two matches are benign `transformers` notes about the model type.

MBX controller live: `dynamic · min 2 · max 7 · ceiling [(4,6),(8,5)] · window 48
· promote [35,20] · demote [8,4] · sync-free on`, with a view at
`http://127.0.0.1:8019/mbx/depth`.

One warning worth keeping: **this box has no native FP4 compute**, so vLLM falls
back to weight-only FP4 through Marlin. nvfp4 buys memory here, not arithmetic
speed — which is why `moe-backend marlin` is pinned.

## Open items

- **Cause of the c10 −13% deficit is unestablished.** The MBX drafted-depth
  ceiling dropping to 5 at 8+ concurrent requests is a plausible explanation
  consistent with the startup line, but nothing tested it.
- **The c10 @ d8192 value of 111.0 tok/s was never reproduced in isolation**,
  unlike every other suspicious figure here. Treat it as unknown.

## Reproduce

```bash
tool-eval-bench bench --perf-only --pp 2048 --tg 128 \
  --base-url http://127.0.0.1:8000/v1 --model qwen --backend vllm
# single point, to defeat ordering effects:
tool-eval-bench bench --perf-only --pp 2048 --tg 128 \
  --depth 8192 --concurrency 16 \
  --base-url http://127.0.0.1:8000/v1 --model qwen --backend vllm
```

Discard the first sweep's low values and re-run isolated before quoting.