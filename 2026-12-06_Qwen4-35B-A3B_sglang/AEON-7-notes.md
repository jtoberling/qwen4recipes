# AEON-7 — kutatási jegyzet (2026-12-08)

**Döntés: egyelőre marad az sglang (ez a recept). AEON = jövőbeli opció a vLLM tracken.**

## Mi az AEON-7?

GitHub/HF org, amely DGX Spark-ra (GB10 / sm_121a) optimalizált **vLLM** konténtert
és NVFP4 modelleket ad ki:

- Image: `ghcr.io/aeon-7/aeon-vllm-ultimate:latest` — vLLM 0.29.0, slim (~8.2 GB pull / ~18.3 GB)
- Repók: `AEON-7/vllm-ultimate-dgx-spark` ("canonical Spark recipe"), `AEON-7/AEON-7` (index),
  modell repók (`Ornith-1.0-35B-AEON-Ultimate-*`, `Qwen3.6-27B-AEON-Ultimate-*`, DFlash drafterek)
- sm_121a-native build (`TORCH_CUDA_ARCH_LIST=12.1a`), CUTLASS NVFP4/FP8 kernellek, amiket a GB10 tényleg dispatchel
- DFlash / DFlash2 speculative decoding (hidden-state hook Qwen4/Flash-Next osztályokhoz), MTP, EAGLE3, ngram
- Triton NVFP4 KV cache (~3x KV kapacitás sm_121a-n) — **csak causalis speculatorokkal** (MTP, EAGLE3, ngram)

## Performance claimek (README szerint, DGX Sparkon)

| Modell | stock vLLM | AEON | Nyereség |
|---|---|---|---|
| Qwen3.6-27B (c=1) | ~10.5 tok/s | 38–56 tok/s | ~4–5x |
| Gemma-4-26B-A4B @ 128 conc | 789 tok/s (régi cap) | 1151 tok/s | +46% |
| Qwen3.8-Flash-Next DFlash2 (2xSpark TP=2) | 34.3 tok/s (drafter nélkül) | 65.1 tok/s single-user | +90% |

## Korlátok (fontos!)

1. **DFlash + NVFP4 KV NEM kompatibilis sm_121a-n** — a DFlash nem causalis, az NVFP4-KV backend causalis-only.
   DFlash mellé FP8 vagy BF16 KV kell.
2. `--gpu-memory-utilization` ≤ **0.88** DGX Sparkon (unified memory; fölötte page thrash).
3. `VLLM_ENABLE_STARTUP_PLAN=1` **TILOS** GB10-en (az NVML nem kérdez le unified memoryt → engine hal meg initnél).
4. Magas `num_speculative_tokens` rontja a concurrent teljesítményt (n=12 → 0.53x baseline @ 64 conc).
   Single-stream: magas n; batch: alacsony n.
5. A GB10 decode memory-bandwidth-bound; a valódi leverők: FP8 KV + tartós cache mount
   (kerüli a ~13 perces cold autotune-ot restartnál).

## Miért most nem (marad az sglang)

- Az AEON **vLLM**, ez a recept **sglang** — nem drop-in csere.
- Kohozósági benchmark (NVIDIA forum, qwen38-27b DFlash2 szál): Sparkon a **vLLM ≈ fele annyi,
  mint a SGLang+DFlash2** (7.9 vs 17.2 tok/s @ 3 agent).
- Ehhez a modellhez már van vLLM recept: `/usr/src/gb10-recipes/2026-12-04_Qwen4-35B-A3B-NVFP4/`
  (`eugr/spark-vllm:patched-2026-12-04` + benchmarkolt CSV-k). Ha AEON-t.experimental, akkor
  **ott** kell behelyettesíteni — de előbb ki kell valueálni, hogy a `qwen4_moe` model type
  betölthető-e (az AEON a Qwen4-et `qwen4_exp` osztályon keresztül kezeli; a mi configunk `qwen4_moe`).
- A sglang stack itt tanúsítottan működik (43h uptime, a modell szerzőjének tuningja, kernel patchek a mods-on keresztül).

## Halrid endek, amiket equivalentsül.checkoltunk (2026-12-08)

- `scitrera/dgx-spark-sglang` (a sparkrun csapat saját image csala): legfrissebb tag 0.5.17 (2026-08)
  — régebbi a mi 0.5.24.dev1 buildünknél, és a `qwen4_moe` nincs benne.
- `lmsysorg/sglang` dev/nightly (v1.0.0 kora): upstream main-ben nincs `qwen4_moe.py` → a mi
  checkPoint-unkat nem tudja betölteni.
- A `qwen4` tag 2026-12-04 óta nem mozgott — továbbra is az egyetlen image, ami a modellt futtatja.
- A `QWEN4_HYBRID_CUTLASS_PREFILL_MOE` (+29–37% cold prefill) kódja se a pinelt image-ben, se
  upstreamben nincs — a szerző újabb buildjához tartozik; amint a `qwen4` tag frissül vele,
  bekapcsolható (1x Sparkon opt-in, ~18 GB extra weight view). Lásd a recept env commentjét.

## Források

- https://github.com/AEON-7/vllm-ultimate-dgx-spark
- https://huggingface.co/AEON-7/Ornith-1.0-35B-AEON-Ultimate-Uncensored-NVFP4/blob/main/QUICKSTART_DGX_SPARK.md
- https://forums.developer.nvidia.com/t/qwen3-8-27b-nvfp4-on-single-dual-dgx-spark-sglang-dflash2-fully-openai-compatible/380732
- https://forums.developer.nvidia.com/t/new-pre-built-sglang-docker-images-for-nvidia-dgx-spark/360656
- https://hub.docker.com/v2/repositories/scitrera/dgx-spark-sglang/tags/