# SPDX-License-Identifier: Apache-2.0
# Derived from SGLang (Apache-2.0, Copyright SGLang Team) `hc_mix.py`.
# Modified for NVIDIA GB10 (SM121): block-wise symmetric INT8 split-K and streaming CUDA paths.
"""SM121-optimized drop-in replacement for SGLang `hc_mix.py` (`fused_hc_mix`).

Replaces the Triton persistent grid-barrier/atomic kernel (which padded M=1..16 to
ROWS=16, used device-scope spinlock barriers, and polluted GB10's 24 MiB L2 cache)
with a deterministic, zero-barrier two-stage CUDA kernel using `ld.global.nc.L1::no_allocate.L2::256B`
streaming loads on weights and multi-row weight reuse across M=1..16.

Falls back to the original Triton kernel for unsupported shapes/dtypes/HC != 4.
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()
_FUSED_MIX_MAX_ROWS = 16

_SM121_EXT = None
_SM121_EXT_FAILED = False
_T_ACT_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_FP8_HC_ENABLED = os.environ.get("QWEN4_FP8_HC_MIX", "0").strip() == "1"
_INT8_HC_ENABLED = os.environ.get("QWEN4_INT8_HC_MIX", "0").strip() == "1"
_BF16_SPLITK_HC_ENABLED = os.environ.get("QWEN4_BF16_SPLITK_HC_MIX", "1").strip() == "1"
_FP8_HC_WEIGHT_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_INT8_HC_WEIGHT_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FP8_HC_TPART_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_FP8_HC_SPLIT_K = 4


@triton.jit
def _hc_down_bf16_splitk_kernel(
    x_ptr,
    w_ptr,
    t_part_ptr,
    M,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    nb = tl.program_id(0)
    sk = tl.program_id(1)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per_split = K // SPLIT_K
    k_start = sk * k_per_split
    acc = tl.zeros((ROWS_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        k = k_start + k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * K + k[None, :], eviction_policy="evict_first")
        acc = tl.dot(xt, tl.trans(w), acc)
    tl.store(
        t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_up_bf16_from_splitk_kernel(
    t_part_ptr,
    w_ptr,
    x_ptr,
    out_ptr,
    M,
    HS: tl.constexpr,
    HC: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    gj = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    acc = tl.zeros((ROWS_PAD, HC * BLOCK_J), dtype=tl.float32)
    for r0 in range(0, LOWRANK, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        a = tl.zeros((ROWS_PAD, BLOCK_R), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            a += tl.load(
                t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        a = a * (1.0 / HC)
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        w = tl.load(w_ptr + gj[:, None] * LOWRANK + r[None, :], eviction_policy="evict_first")
        acc = tl.dot(t, tl.trans(w), acc)
    gate = tl.sigmoid(tl.reshape(acc, (ROWS_PAD, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * (1.0 / HC)
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_down_fp8_splitk_kernel(
    x_ptr,
    w_fp8_ptr,
    t_part_ptr,
    M,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    nb = tl.program_id(0)
    sk = tl.program_id(1)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per_split = K // SPLIT_K
    k_start = sk * k_per_split
    acc = tl.zeros((ROWS_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        k = k_start + k0 + tl.arange(0, BLOCK_K)
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        w8 = tl.load(w_fp8_ptr + offs_n[:, None] * K + k[None, :], eviction_policy="evict_first")
        acc = tl.dot(xt, tl.trans(w8.to(tl.bfloat16)), acc)
    tl.store(
        t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_up_fp8_from_splitk_kernel(
    t_part_ptr,
    wd_s_ptr,
    w_fp8_ptr,
    wu_s_ptr,
    x_ptr,
    out_ptr,
    M,
    HS: tl.constexpr,
    HC: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    gj = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    acc = tl.zeros((ROWS_PAD, HC * BLOCK_J), dtype=tl.float32)
    for r0 in range(0, LOWRANK, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        a = tl.zeros((ROWS_PAD, BLOCK_R), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            a += tl.load(
                t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        wds = tl.load(wd_s_ptr + r)
        a = a * wds[None, :] * (1.0 / HC)
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        w8 = tl.load(w_fp8_ptr + gj[:, None] * LOWRANK + r[None, :], eviction_policy="evict_first")
        acc = tl.dot(t, tl.trans(w8.to(tl.bfloat16)), acc)
    wus = tl.load(wu_s_ptr + gj)
    gate = tl.sigmoid(tl.reshape(acc * wus[None, :], (ROWS_PAD, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * (1.0 / HC)
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_down_int8_splitk_kernel(
    x_ptr,
    w_i8_ptr,
    wd_s_ptr,
    t_part_ptr,
    M,
    K: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    nb = tl.program_id(0)
    sk = tl.program_id(1)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    k_per_split = K // SPLIT_K
    k_start = sk * k_per_split
    num_k_blks: tl.constexpr = K // BLOCK_K
    acc = tl.zeros((ROWS_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_blk = (k_start + k0) // BLOCK_K
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0)
        w8 = tl.load(w_i8_ptr + offs_n[:, None] * K + k[None, :], eviction_policy="evict_first")
        ws = tl.load(wd_s_ptr + offs_n * num_k_blks + k_blk)
        acc += tl.dot(xt, tl.trans(w8.to(tl.bfloat16))) * ws[None, :]
    tl.store(
        t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )


@triton.jit
def _hc_up_int8_from_splitk_kernel(
    t_part_ptr,
    w_i8_ptr,
    wu_s_ptr,
    x_ptr,
    out_ptr,
    M,
    HS: tl.constexpr,
    HC: tl.constexpr,
    LOWRANK: tl.constexpr,
    ROWS_PAD: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS_PAD)
    mask_m = offs_m < M
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_g = tl.arange(0, HC)
    gj = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    num_r_blks: tl.constexpr = LOWRANK // BLOCK_R
    acc = tl.zeros((ROWS_PAD, HC * BLOCK_J), dtype=tl.float32)
    for r0 in range(0, LOWRANK, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        r_blk = r0 // BLOCK_R
        a = tl.zeros((ROWS_PAD, BLOCK_R), dtype=tl.float32)
        for sk in tl.static_range(0, SPLIT_K):
            a += tl.load(
                t_part_ptr + sk * (ROWS_PAD * LOWRANK) + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        a = a * (1.0 / HC)
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        w8 = tl.load(w_i8_ptr + gj[:, None] * LOWRANK + r[None, :], eviction_policy="evict_first")
        wus = tl.load(wu_s_ptr + gj * num_r_blks + r_blk)
        acc += tl.dot(t, tl.trans(w8.to(tl.bfloat16))) * wus[None, :]
    gate = tl.sigmoid(tl.reshape(acc, (ROWS_PAD, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * (1.0 / HC)
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


def _get_int8_hc_weights(w_down: torch.Tensor, w_up: torch.Tensor):
    key = (w_down.data_ptr(), w_up.data_ptr())
    cached = _INT8_HC_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    # Block-wise symmetric INT8 matching Triton tile widths:
    #   w_down [256, 8192] -> 32 blocks of 256 along K (eliminates 62-sigma per-row outliers)
    #   w_up   [8192, 256] ->  4 blocks of  64 along R
    wd_f = w_down.float().view(256, 32, 256)
    wd_s = (wd_f.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).contiguous()
    wd_8 = (
        (wd_f / wd_s.unsqueeze(-1))
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .view(256, 8192)
        .contiguous()
    )
    wu_f = w_up.float().view(8192, 4, 64)
    wu_s = (wu_f.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).contiguous()
    wu_8 = (
        (wu_f / wu_s.unsqueeze(-1))
        .round()
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .view(8192, 256)
        .contiguous()
    )
    entry = (wd_8, wd_s, wu_8, wu_s)
    _INT8_HC_WEIGHT_CACHE[key] = entry
    return entry


def _get_fp8_hc_weights(w_down: torch.Tensor, w_up: torch.Tensor):
    key = (w_down.data_ptr(), w_up.data_ptr())
    cached = _FP8_HC_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    wd_s = (w_down.abs().amax(dim=1).float().clamp(min=1e-12) / 448.0).contiguous()
    wd_8 = (w_down.float() / wd_s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    wu_s = (w_up.abs().amax(dim=1).float().clamp(min=1e-12) / 448.0).contiguous()
    wu_8 = (w_up.float() / wu_s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    entry = (wd_8, wd_s, wu_8, wu_s)
    _FP8_HC_WEIGHT_CACHE[key] = entry
    return entry


def _get_fp8_tpart(device: torch.device, lowrank: int) -> torch.Tensor:
    key = (device, lowrank)
    buf = _FP8_HC_TPART_CACHE.get(key)
    if buf is None:
        buf = torch.empty((_FP8_HC_SPLIT_K, _FUSED_MIX_MAX_ROWS, lowrank), dtype=torch.float32, device=device)
        _FP8_HC_TPART_CACHE[key] = buf
    return buf


def _load_sm121_ext():
    global _SM121_EXT, _SM121_EXT_FAILED
    if _SM121_EXT is not None:
        return _SM121_EXT
    if _SM121_EXT_FAILED:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        from torch.utils.cpp_extension import load

        cu_path = os.environ.get(
            "QWEN4_HC_MIX_SM121_CU",
            os.path.join(os.path.dirname(__file__), "hc_mix_sm121.cu"),
        )
        if not os.path.isfile(cu_path):
            _SM121_EXT_FAILED = True
            return None
        build_dir = os.path.join(
            os.environ.get("TRITON_CACHE_DIR", "/tmp"), "hc_mix_sm121_ext"
        )
        os.makedirs(build_dir, exist_ok=True)
        _SM121_EXT = load(
            name="hc_mix_sm121_ext",
            sources=[cu_path],
            build_directory=build_dir,
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-arch=sm_121a",
            ],
            verbose=False,
        )
        return _SM121_EXT
    except Exception as exc:
        print(f"[hc_mix_sm121] warning: CUDA ext load failed, using Triton fallback: {exc}")
        _SM121_EXT_FAILED = True
        return None


def _get_t_act(device: torch.device, lowrank: int, dtype: torch.dtype) -> torch.Tensor:
    key = (device, lowrank, dtype)
    buf = _T_ACT_CACHE.get(key)
    if buf is None:
        buf = torch.empty((_FUSED_MIX_MAX_ROWS, lowrank), dtype=dtype, device=device)
        _T_ACT_CACHE[key] = buf
    return buf


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    if _deterministic_inference():
        return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out

    if (
        _INT8_HC_ENABLED
        and 1 <= rows <= _FUSED_MIX_MAX_ROWS
        and hc == 4
        and k == 8192
        and lowrank == 256
        and hs == 2048
        and hyper_input_normed.dtype == torch.bfloat16
    ):
        i8_w = _get_int8_hc_weights(w_down, w_up)
        if i8_w is not None:
            wd_8, wd_s, wu_8, wu_s = i8_w
            t_part = _get_fp8_tpart(device, lowrank)
            _hc_down_int8_splitk_kernel[(lowrank // 16, _FP8_HC_SPLIT_K)](
                hyper_input_normed,
                wd_8,
                wd_s,
                t_part,
                rows,
                K=8192,
                LOWRANK=256,
                ROWS_PAD=_FUSED_MIX_MAX_ROWS,
                BLOCK_N=16,
                BLOCK_K=256,
                SPLIT_K=_FP8_HC_SPLIT_K,
                num_warps=4,
            )
            _hc_up_int8_from_splitk_kernel[(hs // 32,)](
                t_part,
                wu_8,
                wu_s,
                hyper_input_normed,
                out,
                rows,
                HS=2048,
                HC=4,
                LOWRANK=256,
                ROWS_PAD=_FUSED_MIX_MAX_ROWS,
                BLOCK_J=32,
                BLOCK_R=64,
                SPLIT_K=_FP8_HC_SPLIT_K,
                num_warps=4,
            )
            return out

    if (
        _FP8_HC_ENABLED
        and 1 <= rows <= _FUSED_MIX_MAX_ROWS
        and hc == 4
        and k == 8192
        and lowrank == 256
        and hs == 2048
        and hyper_input_normed.dtype == torch.bfloat16
    ):
        fp8_w = _get_fp8_hc_weights(w_down, w_up)
        if fp8_w is not None:
            wd_8, wd_s, wu_8, wu_s = fp8_w
            t_part = _get_fp8_tpart(device, lowrank)
            _hc_down_fp8_splitk_kernel[(lowrank // 16, _FP8_HC_SPLIT_K)](
                hyper_input_normed,
                wd_8,
                t_part,
                rows,
                K=8192,
                LOWRANK=256,
                ROWS_PAD=_FUSED_MIX_MAX_ROWS,
                BLOCK_N=16,
                BLOCK_K=256,
                SPLIT_K=_FP8_HC_SPLIT_K,
                num_warps=4,
            )
            _hc_up_fp8_from_splitk_kernel[(hs // 32,)](
                t_part,
                wd_s,
                wu_8,
                wu_s,
                hyper_input_normed,
                out,
                rows,
                HS=2048,
                HC=4,
                LOWRANK=256,
                ROWS_PAD=_FUSED_MIX_MAX_ROWS,
                BLOCK_J=32,
                BLOCK_R=64,
                SPLIT_K=_FP8_HC_SPLIT_K,
                num_warps=4,
            )
            return out

    if rows == 1 and hc == 4 and (k % 8 == 0) and (lowrank % 8 == 0):
        ext = _load_sm121_ext()
        if ext is not None:
            t_act = _get_t_act(device, lowrank, hyper_input_normed.dtype)
            ext.forward(hyper_input_normed, w_down, w_up, t_act, out, hc, hs)
            return out

    if (
        _BF16_SPLITK_HC_ENABLED
        and 2 <= rows <= _FUSED_MIX_MAX_ROWS
        and hc == 4
        and k == 8192
        and lowrank == 256
        and hs == 2048
        and hyper_input_normed.dtype == torch.bfloat16
    ):
        t_part = _get_fp8_tpart(device, lowrank)
        _hc_down_bf16_splitk_kernel[(lowrank // 16, _FP8_HC_SPLIT_K)](
            hyper_input_normed,
            w_down,
            t_part,
            rows,
            K=8192,
            LOWRANK=256,
            ROWS_PAD=_FUSED_MIX_MAX_ROWS,
            BLOCK_N=16,
            BLOCK_K=256,
            SPLIT_K=_FP8_HC_SPLIT_K,
            num_warps=4,
        )
        _hc_up_bf16_from_splitk_kernel[(hs // 32,)](
            t_part,
            w_up,
            hyper_input_normed,
            out,
            rows,
            HS=2048,
            HC=4,
            LOWRANK=256,
            ROWS_PAD=_FUSED_MIX_MAX_ROWS,
            BLOCK_J=32,
            BLOCK_R=64,
            SPLIT_K=_FP8_HC_SPLIT_K,
            num_warps=4,
        )
        return out

    rows_pad = 16
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out
