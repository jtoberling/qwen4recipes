# GDN prefill a DGX Sparkon (GB10 / sm_121) — kutatási jegyzet (2026-12-08)

**Kérdés:** a ~3k tok/s cold prefill nevetséges — mit lehet tenni, hogy sglang-al több legyen? Van-e patch/workaround a gyors GDN prefill kernelhez sm_121-en?

## Rövid válasz

- A 3k **nem a vas plafonja**: ugyanazon a GB10-en a vLLM **6.6k tok/s**-t mért 8k promptnál (35B-A3B GDN-hybrid, NVFP4), a NVIDIA-s fórumon meg ~10k cold prefillfft dense 27B-vel sglang-al.
- A gyors GDN prefill kernel (CuTe-DSL / flashinfer) **SM10x-only** (tcgen05) — az sm_121-en auto-select kizárja, Triton FLA marad.
- **Van experimental workaround**: a flashinfer-nak SM120 CuTe GDN prefill backendje (`sm120_cute`) — de nincs merge-elve és az sglang nem köti be.
- Addig a reális leverök: Triton-ösvény konfiguráció (chunk 8192 — már a receptben), scheduling flagek, és a fusionök neuebb image-e.

## 1. Hardver: nincs tcgen05 az sm_121-en — és ez zárva

A tcgen05 (5. generációs tensor core utasítások + TMEM) **datacenter Blackwell** (SM100/SM103: B100/B200/GB200) kiváltság. A consumer Blackwell (SM120: RTX 5090; SM121: GB10/DGX Spark) **nem rendelkezik TMEM-tel / tcgen05-tel** — a PTX ISA csak sm_100a/sm_103a family-t enged. Patchelni nem lehet azt az utasítást, ami nincs a siliconban; az egyetlen út újraírás mma.sync alapon (és ez létezik is, lásd 3. pont).

## 2. Mi futott le eddig (forrás szinten ellenőrizve, pince konténer)

- `flashinfer_gdn_prefill_default()`: auto-select csak `sm_major in (9, 10)` — az sm_12 (GB10) **kizárva** → Triton.
- `gdn_cutedsl.py`: prefill kernel explicit eldob más arch-on: *"CuTe DSL GDN prefill requires SM10x (tcgen05); got SM12"* — `supports_prefill = current_arch().is_sm(10)`.
- `gdn_flashinfer.py` (FlashInferGDNKernel): SM90/SM100 documentálva, flashinfer ≥ 0.6.14 + CUDA 13 kellene.
- Végül is **Triton FLA chunk kernel** (`sglang.kernels.ops.attention.fla.chunk.chunk_gated_delta_rule`) fut GDN prefillre — ez ugyanaz a kernelcsalád, amivel a vLLM 6.6k-t ért el. A kernel tehát nem a gyenge pont; a konfiguráció/körülmény az (deep context, concurrency, scheduler).

## 3. Amit találtunk: experimental SM120 CuTe GDN prefill (a „patch")

| Tétel | Állapot |
|---|---|
| flashinfer #7118 — `backend="sm120_cute"` tracking | **open**, RTX 6000D-n (156 SM) 100 GPU-teszt passed |
| flashinfer #10114 — single-pass checkpoint az sm120_cute backendön | **open**, RTX PRO 6000-en validálva, **1.22–1.45×** a hivatalos checkpointed útvonalhoz képest |

- **Nem tcgen05 alapú** — SM12x-re újraírt kernel (mma.sync útvonal), pont úgy ahogy a CUTLASS csinálja a consumer Blackwellen.
- **Nincs merge-elve**, stable dispatch-be nem került; az sglang sem adja ki (sglang flashinfer GDN gate: SM90/SM100; cutedsl gate: SM10x). Flag sincs rá.
- GB10 = sm_121, a validált cél SM120 — **ugyanaz a SM12x család**, CuTe-DSL JIT-ként real esély, hogy Gebrauchton is futna, de senki nem validálta.

**Ellenérv a community-től** (sglang #51208, SM120 GDN *decode*): a Triton GDN útvonal SM12x-en már majdnem a bandwidth roofline-on van — a flashinfer csere mérés szerint 0.96× (lassabb), a PR-t (#51890) lezárták. Konszenzus: az igényereség kvantált weightokból jön, nem kernel-cseréből. (Ez decode, nem prefill — de a Triton GDN implementáció minőségére utal.)

## 4. Ami azonnal elérhető (a buildben is), prefill-re

1. **`chunked_prefill: 8192`** — a Spark-közösség de-facto értéke (NVIDIA fórum, minden config). **Már a receptben** (2026-12-08, 16384-ről átállítva).
2. **`--enable-mixed-chunk`** — prefill+decode egy batchbe; cookbook-os ajánlás.
3. **`--max-prefill-tokens 16384–32768`** — nagyobb prefill batch.
4. **`--disable-prefill-cuda-graph`** — a fórum minden Spark configja ezt használja; a receptben jelenleg prefill cuda graph bs=8-cal engedélyezve.
5. **Fusion PR-ek neuebb image-ben** (arch-függetlenek, Triton útvonalat gyorsítják):
   - sglang #53226: INT8 checkpoint transformat fusion a Triton GDN prefillbe — P50 latency −5–12%
   - sglang #18917 / #19321 / #20074 / #19631: GDN projection + elementwise fusionök (kevesebb GEMM/launch prefillben)

## 5. Blokkolt útvonalak (ne próbálkozzunk velük)

- **TRT-LLM MHA/MLA backend**: Sparkon blokkolva (datacenter Blackwell gated).
- **FA3**: sm_121a-n nem fut (az sglang-spark build is kikapcsolta).
- **FP8 CUTLASS kernel**: GB10-en dispatch hiba → legacy lassú FP8 fallback (sglang #11658) — prefill compute sűrűséget is veri; sgl-kernel sm_121a rebuild kellene.
- **`--linear-attn-prefill-backend flashinfer/cutedsl`**: sm_121-en elhasal (1. pont) — ne állítsuk be.

## 6. Reális várakozás a célterhelésre (512K × 4-8 session)

- Single-stream cold: ~5-7k reális cél (Triton FLA + konfiguráció + fusionök).
- Concurrent aggregate: ~3k around **fizika, nem bug** — a fórum is lapos concurrent prefill kapacitast mért (~2.7-3.4k TP=2-vel is).
- Deep context throughthput naturalisan csökken (234K-nél ~fele) — az 512K-soport mer sosem fog 10k-ot adni.
- A radix cache már visualisan vitte a hátrányt: cache hitre 0.3-0.7s TTFT.

## 7. Watchlist ((amikor ezek mozdulnak, újraértékelni))

- flashinfer **#7118 / #10114** (sm120_cute merge + sglang wiring) → ha megtörténik, GB10-teszt first.
- sglang **#55778 / #55775** (SM90-en bf16 state + flashinfer GDN prefill, ~2× — log a fallback oknak) → asset a state-dtype gate-re.
- ~~`lmsysorg/sglang:qwen4` tag move → author hybrid CUTLASS prefill MoE~~ **KIJAVÍTVA 2026-12-08:** a hybrid CUTLASS prefill MoE patch a model repó `sitecustomize.py` patchjében jön (a mod telepíti), NEM az sglang image-ben — és minden függőségét verifikáltuk a pinelt image-ben (flashinfer 0.7.4 `cutlass_fused_moe`, `StandardCombineInput`, modelopt_quant szimbólumok, `_moe_runner_backend.is_marlin`). **Image-move nem kell, env-gated:** `QWEN4_HYBRID_CUTLASS_PREFILL_MOE=1` (+`..._MIN_M=256`) — a szerző 1x Sparkon alapból 0-hagyja (~18 GB extra CUTLASS weight view a Marlin mellett, a sparkrun KV-sizing-n kívül eső memória; +29-37% cold prefill claim 128K-1M-en, zero decode regression). A mod 2026-12-08-án szinkronizálva lett a friss HF snapshotról: az új sitecustomize Triton hc_mix prefill kernelt (M ≥ 128) is hozott, és a `qsa_sm121.py` az (16, 2, 1) QSA schedule + nem átfedő K/V SMEM lifetime-okat (6 CTA/SM occupancy).
- sgl-kernel sm_121a rebuild / FP8 CUTLASS dispatch fix (#11658).

## Források

- https://github.com/sgl-project/sglang/issues/11658 (Spark support tracking; FP8 CUTLASS dispatch hiba, TRT-LLM gate)
- https://github.com/sgl-project/sglang/issues/18590 (Qwen3.5/Qwen3-Next optimalizációk tracking; GDN prefill PR-ek)
- https://github.com/sgl-project/sglang/issues/51208 (SM120 GDN decode Triton ~roofline; #51890 closed)
- https://github.com/flashinfer-ai/flashinfer/issues/7118 + pull/10114 (experimental sm120_cute GDN prefill)
- https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.5 (linear-attn-prefill-backend, auto-domain, mixed-chunk, max-prefill-tokens)
- https://hiceron.github.io/spark-nvfp4-lab/ (GB10 prefill/decode mérések; 6.6k @8k 35B-A3B vLLM)
- https://forums.developer.nvidia.com/t/qwen3-8-27b-nvfp4-on-single-dual-dgx-spark-sglang-dflash2-fully-openai-compatible/380732 (Spark sglang configok: chunk 8192, flashinfer, disable-prefill-cuda-graph; ~10k cold prefill)
- https://jxlwqq.github.io/2026/08/28/qwen38-27b-sglang-docker-benchmark-on-dgx-spark/ (GB10 sglang prefill/TTFT tábla, earlyoom caveats)