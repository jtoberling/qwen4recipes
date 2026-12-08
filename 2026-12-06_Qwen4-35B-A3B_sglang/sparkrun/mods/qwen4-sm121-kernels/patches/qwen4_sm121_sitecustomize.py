# SPDX-License-Identifier: Apache-2.0
# Runtime patches for SGLang (Apache-2.0) on NVIDIA GB10 (SM121).
"""
SM121 / Qwen4-35B-A3B runtime patches loaded via Python sitecustomize.py:

1. Qwen3_5GatedDeltaNet._bind_packed_weight_loaders:
   Include "weight_scale_2" so W4A16_NVFP4 fused in_proj_qkv + in_proj_z checkpoints
   load scalar weight_scale_2 cleanly into in_proj_qkvz.weight_scale_2.

2. DFlash2DraftModel.compute_candidates (Draft Vocab Pruning -> W4A16_NVFP4 Marlin):
   When env QWEN4_DFLASH_VOCAB_IDS points to a JSON list of calibrated token IDs
   (e.g., 40,960 IDs from lxe/Qwen4-35B-A3B-q4x/draft_vocab_ids.json, 99.86% held-out
   coverage), each TP rank builds a pruned W4A16_NVFP4 Marlin draft_lm_head once
   during warmup (before CUDA graph capture).
   - Cuts draft lm_head GEMM from ~2.42 ms (124K BF16) to ~0.17 ms (20.5K W4A16_NVFP4)
     and reduces radix_topk scan width by 6x (~2.3 ms saved every single draft step!).
   - Target verification still uses the FULL 248,320-vocab target lm_head, keeping
     target output distributions 100% lossless.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import logging
import os
import sys
from typing import Optional

logger = logging.getLogger("qwen4_sm121_patch")

_PATCHED_QWEN35 = False
_PATCHED_DFLASH = False
_PATCHED_VOCAB_EMB = False
_PATCHED_UNQUANT_GEMM = False
_PATCHED_HYPERCONN = False
_PATCHED_LN_GATED = False
_PATCHED_HYBRID_MOE = False
_SM121_OPS_EXT = None
_SM121_OPS_FAILED = False
_HC_PREGATE_SLOT: dict[int, Optional[tuple]] = {}
_HC_PREFILL_TRITON_KERNELS = None
_HYBRID_CUTLASS_TUNED: set[tuple[int, int, int, int]] = set()


def _load_sm121_ops_ext():
    global _SM121_OPS_EXT, _SM121_OPS_FAILED
    if _SM121_OPS_EXT is not None:
        return _SM121_OPS_EXT
    if _SM121_OPS_FAILED:
        return None
    cu_path = os.environ.get(
        "QWEN4_SM121_OPS_CU",
        "/sgl-workspace/sglang/python/sglang/kernels/ops/gemm/qwen4_sm121_ops.cu",
    )
    if not os.path.isfile(cu_path):
        _SM121_OPS_FAILED = True
        return None
    try:
        import torch
        from torch.utils.cpp_extension import load

        if torch.cuda.is_current_stream_capturing():
            return None
        build_dir = os.path.join(
            os.environ.get("TRITON_CACHE_DIR", "/cache/triton"),
            "qwen4_sm121_ops_ext",
        )
        os.makedirs(build_dir, exist_ok=True)
        _SM121_OPS_EXT = load(
            name="qwen4_sm121_ops_ext",
            sources=[cu_path],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "-arch=sm_121a"],
            verbose=False,
        )
        logger.info("Loaded qwen4_sm121_ops_ext CUDA extension (%s)", cu_path)
        return _SM121_OPS_EXT
    except Exception as exc:
        logger.warning("Failed to load qwen4_sm121_ops_ext: %s", exc)
        _SM121_OPS_FAILED = True
        return None


def _patch_unquant_small_gemm(mod) -> None:
    global _PATCHED_UNQUANT_GEMM
    if _PATCHED_UNQUANT_GEMM:
        return
    if os.environ.get("QWEN4_SM121_SMALL_GEMM", "0").strip() != "1":
        _PATCHED_UNQUANT_GEMM = True
        return
    cls = getattr(mod, "UnquantizedLinearMethod", None)
    if cls is None:
        return

    orig_apply = cls.apply

    def _patched_apply(self, layer, x, bias=None):
        if (
            bias is None
            and x.is_cuda
            and x.dim() == 2
            and x.dtype == getattr(layer, "weight", None).dtype
            if getattr(layer, "weight", None) is not None
            else False
        ):
            import torch

            w = layer.weight
            if (
                x.dtype == torch.bfloat16
                and x.is_contiguous()
                and w.is_contiguous()
                and w.dim() == 2
            ):
                M, K = x.shape
                N = w.shape[0]
                # Dispatch only to shapes strictly proven faster than cuBLAS cold-L2 on GB10:
                #   N <= 64, K == 2048, M <= 16 (in_proj_ba: 2.04x-2.27x) -> mode=1
                #   256 <= N <= 640, K == 2048, M <= 8 (mlp.gate, shared.gate_up, indexer: 1.10x-1.17x) -> mode=1
                #   N == 2560, K == 2048, M <= 8 (dflash.qkv: 1.11x) -> mode=2
                mode = 0
                if K == 2048:
                    if N <= 64 and 1 <= M <= 16:
                        mode = 1
                    elif 256 <= N <= 640 and 1 <= M <= 8:
                        mode = 1
                    elif N == 2560 and 1 <= M <= 8:
                        mode = 2
                if mode != 0:
                    ext = _load_sm121_ops_ext()
                    if ext is not None:
                        return ext.small_bf16_gemm(x, w, mode)
        return orig_apply(self, layer, x, bias)

    cls.apply = _patched_apply
    _PATCHED_UNQUANT_GEMM = True
    logger.info("Patched UnquantizedLinearMethod.apply with exact lossless SM121 small-M BF16 GEMM")


def _get_hc_prefill_triton_kernels():
    """Lazily compile lossless BF16 Triton Tensor-Core kernels for prefill hc_mix (M >= 128)."""
    global _HC_PREFILL_TRITON_KERNELS
    if _HC_PREFILL_TRITON_KERNELS is not None:
        return _HC_PREFILL_TRITON_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _hc_down_silu_prefill_kernel(
        x_ptr,
        w_down_ptr,
        mid_ptr,
        M,
        K: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(R, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            offs_k = k0 + tl.arange(0, BK)
            xv = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            wv = tl.load(w_down_ptr + offs_n[:, None] * K + offs_k[None, :])
            acc = tl.dot(xv, tl.trans(wv), acc)
        a = acc * 0.25
        mid = (a * tl.sigmoid(a)).to(tl.bfloat16)
        tl.store(mid_ptr + offs_m[:, None] * R + offs_n[None, :], mid, mask=mask_m[:, None])

    @triton.jit
    def _hc_up_sigmoid_mul_mean_4acc_kernel(
        mid_ptr,
        w_up_ptr,
        x_ptr,
        out_ptr,
        M,
        HS: tl.constexpr,
        R: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(HS, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        mask_m = offs_m < M
        offs_n = pid_n * BN + tl.arange(0, BN)

        a0 = tl.zeros((BM, BN), dtype=tl.float32)
        a1 = tl.zeros((BM, BN), dtype=tl.float32)
        a2 = tl.zeros((BM, BN), dtype=tl.float32)
        a3 = tl.zeros((BM, BN), dtype=tl.float32)

        w0_base = w_up_ptr + (0 * HS + offs_n[:, None]) * R
        w1_base = w_up_ptr + (1 * HS + offs_n[:, None]) * R
        w2_base = w_up_ptr + (2 * HS + offs_n[:, None]) * R
        w3_base = w_up_ptr + (3 * HS + offs_n[:, None]) * R

        for k0 in range(0, R, BK):
            offs_k = k0 + tl.arange(0, BK)
            mid = tl.load(mid_ptr + offs_m[:, None] * R + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            w0 = tl.load(w0_base + offs_k[None, :])
            a0 = tl.dot(mid, tl.trans(w0), a0)
            w1 = tl.load(w1_base + offs_k[None, :])
            a1 = tl.dot(mid, tl.trans(w1), a1)
            w2 = tl.load(w2_base + offs_k[None, :])
            a2 = tl.dot(mid, tl.trans(w2), a2)
            w3 = tl.load(w3_base + offs_k[None, :])
            a3 = tl.dot(mid, tl.trans(w3), a3)

        x_row = x_ptr + offs_m[:, None] * (4 * HS) + offs_n[None, :]
        x0 = tl.load(x_row + 0 * HS, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        x1 = tl.load(x_row + 1 * HS, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        x2 = tl.load(x_row + 2 * HS, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)
        x3 = tl.load(x_row + 3 * HS, mask=mask_m[:, None], other=0.0, eviction_policy="evict_first").to(tl.float32)

        out = (tl.sigmoid(a0) * x0 + tl.sigmoid(a1) * x1 + tl.sigmoid(a2) * x2 + tl.sigmoid(a3) * x3) * 0.25
        tl.store(out_ptr + offs_m[:, None] * HS + offs_n[None, :], out.to(tl.bfloat16), mask=mask_m[:, None])

    _HC_PREFILL_TRITON_KERNELS = (_hc_down_silu_prefill_kernel, _hc_up_sigmoid_mul_mean_4acc_kernel)
    return _HC_PREFILL_TRITON_KERNELS


def _patch_hyperconnection(mod) -> None:
    global _PATCHED_HYPERCONN
    if _PATCHED_HYPERCONN:
        return
    if os.environ.get("QWEN4_SM121_HC_COMBINE_NORM", "0").strip() != "1":
        _PATCHED_HYPERCONN = True
        return
    cls = getattr(mod, "GatedResidual", None)
    if cls is None:
        return

    orig_init = cls.__init__
    orig_combine_and_norm = cls.combine_and_normalize
    orig_combine = cls.combine

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        hc_norm = getattr(self, "hc_norm", None)
        inj = getattr(self, "block_inject_weight", None)
        if hc_norm is not None and inj is not None and hasattr(inj, "weight"):
            try:
                setattr(hc_norm, "_sm121_inject_weight", inj.weight)
            except Exception:
                pass
        orig_mix_compute = getattr(self, "_mix_compute", None)
        if orig_mix_compute is not None and self.hc_count == 4 and self.hidden_size == 2048:
            def _fused_prefill_mix_compute(hyper_input_normed, w_down, w_up, hc, hs):
                import torch
                import torch.nn.functional as F
                import triton

                if (
                    hc == 4
                    and hs == 2048
                    and hyper_input_normed.is_cuda
                    and hyper_input_normed.dim() == 2
                    and hyper_input_normed.shape[0] >= 128
                    and hyper_input_normed.shape[1] == 8192
                    and w_down.shape == (256, 8192)
                    and w_up.shape == (8192, 256)
                    and hyper_input_normed.dtype == torch.bfloat16
                    and w_down.dtype == torch.bfloat16
                    and w_up.dtype == torch.bfloat16
                ):
                    M = hyper_input_normed.shape[0]
                    x_c = hyper_input_normed.contiguous()
                    wd_c = w_down.contiguous()
                    wu_c = w_up.contiguous()
                    down_k, up_k = _get_hc_prefill_triton_kernels()
                    if M >= 2048:
                        mid = torch.empty((M, 256), dtype=torch.bfloat16, device=x_c.device)
                        down_k[(triton.cdiv(M, 64) * 2,)](
                            x_c, wd_c, mid, M,
                            K=8192, R=256, BM=64, BN=128, BK=64, GROUP_M=8,
                            num_warps=4, num_stages=3,
                        )
                    else:
                        mid = F.silu(F.linear(x_c, wd_c) * 0.25).contiguous()
                    out = torch.empty((M, 2048), dtype=torch.bfloat16, device=x_c.device)
                    up_k[(triton.cdiv(M, 64) * 64,)](
                        mid, wu_c, x_c, out, M,
                        HS=2048, R=256, BM=64, BN=32, BK=64, GROUP_M=8,
                        num_warps=4, num_stages=3,
                    )
                    return out
                return orig_mix_compute(hyper_input_normed, w_down, w_up, hc, hs)

            self._mix_compute = _fused_prefill_mix_compute

    def _patched_combine(self, block_output, residuals):
        if block_output.is_cuda:
            _HC_PREGATE_SLOT[block_output.device.index] = None
        return orig_combine(self, block_output, residuals)

    def _patched_combine_and_normalize(self, block_output, residuals, next_norm):
        import torch

        hyper_input, hyper_input_normed, partials = residuals
        dev_idx = block_output.device.index if block_output.is_cuda else -1
        if (
            partials is None
            and next_norm is not None
            and self.hc_count == 4
            and self.hidden_size == 2048
            and getattr(next_norm, "group_size", 0) == 2048
            and block_output.is_cuda
            and block_output.dim() == 2
            and block_output.shape[0] >= 1
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and next_norm.weight.dtype == torch.bfloat16
        ):
            M = block_output.shape[0]
            ext = _load_sm121_ops_ext()
            use_smallm = M <= 32 and ext is not None and hasattr(ext, "hc_combine_and_norm_smallm_h2048_hc4_bf16")
            use_largem = M > 32 and ext is not None and hasattr(ext, "hc_combine_and_norm_h2048_hc4_bf16")
            if use_smallm or use_largem:
                inject_w = self.block_inject_weight.weight
                entry = _HC_PREGATE_SLOT.get(dev_idx)
                pre_gates = None
                if (
                    entry is not None
                    and entry[0] is hyper_input_normed
                    and entry[1] is inject_w
                    and entry[2].shape[0] == M
                    and entry[3] == use_smallm
                ):
                    pre_gates = entry[2]
                _HC_PREGATE_SLOT[dev_idx] = None

                next_inject_w = getattr(next_norm, "_sm121_inject_weight", None)
                if (
                    next_inject_w is not None
                    and (
                        not next_inject_w.is_cuda
                        or next_inject_w.dtype != torch.bfloat16
                        or next_inject_w.shape != (4, 8192)
                    )
                ):
                    next_inject_w = None

                fn = (
                    ext.hc_combine_and_norm_smallm_h2048_hc4_bf16
                    if use_smallm
                    else ext.hc_combine_and_norm_h2048_hc4_bf16
                )
                comb, norm, next_gates = fn(
                    block_output.contiguous(),
                    hyper_input.contiguous(),
                    hyper_input_normed.contiguous(),
                    inject_w.contiguous(),
                    next_norm.weight.contiguous(),
                    float(next_norm.variance_epsilon),
                    pre_gates,
                    next_inject_w.contiguous() if next_inject_w is not None else None,
                )
                if next_inject_w is not None:
                    _HC_PREGATE_SLOT[dev_idx] = (norm, next_inject_w, next_gates, use_smallm)
                return comb, norm

        if dev_idx >= 0:
            _HC_PREGATE_SLOT[dev_idx] = None
        return orig_combine_and_norm(self, block_output, residuals, next_norm)

    cls.__init__ = _patched_init
    cls.combine = _patched_combine
    cls.combine_and_normalize = _patched_combine_and_normalize
    _PATCHED_HYPERCONN = True
    logger.info("Patched GatedResidual with SM121 fused combine+norm (small-M + large-M) and L2-tiled prefill hc_mix")


def _patch_layernorm_gated(mod) -> None:
    """Replace Triton's 1-warp _layer_norm_fwd (quant_heads=16/32) with SM121 16-warp CUDA kernel."""
    global _PATCHED_LN_GATED
    if _PATCHED_LN_GATED:
        return
    enabled = os.environ.get(
        "QWEN4_SM121_GDN_NORM_FP8",
        os.environ.get("QWEN4_SM121_HC_COMBINE_NORM", "0"),
    ).strip()
    if enabled != "1":
        _PATCHED_LN_GATED = True
        return
    orig_fn = getattr(mod, "_layer_norm_fwd", None)
    if orig_fn is None:
        return

    def _patched_layer_norm_fwd(
        x,
        weight,
        bias,
        eps,
        z=None,
        out=None,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=False,
        activation="swish",
        quant_heads=0,
    ):
        import torch

        if (
            is_rms_norm
            and norm_before_gate
            and bias is None
            and z is not None
            and out is None
            and (group_size is None or group_size == 128)
            and x.is_cuda
            and z.is_cuda
            and weight.is_cuda
            and x.dim() == 2
            and x.shape[1] == 128
            and x.stride(-1) == 1
            and (x.stride(0) % 4 == 0)
            and x.dtype == torch.bfloat16
            and z.dim() in (2, 3)
            and z.shape[-1] == 128
            and z.numel() == x.numel()
            and z.dtype == torch.bfloat16
            and z.stride(-1) == 1
            and (
                (z.dim() == 2 and z.stride(0) % 4 == 0)
                or (z.dim() == 3 and z.stride(0) % 4 == 0 and z.stride(1) % 4 == 0)
            )
            and weight.dtype == torch.bfloat16
            and weight.numel() == 128
            and activation in ("swish", "silu", "sigmoid")
        ):
            ext = _load_sm121_ops_ext()
            if ext is not None:
                is_silu = activation in ("swish", "silu")
                if quant_heads == 0 and hasattr(ext, "gated_rmsnorm_d128_bf16"):
                    # gated_rmsnorm_d128_bf16: act_mode 0=sigmoid, 1=silu/swish
                    y = ext.gated_rmsnorm_d128_bf16(
                        x, z, weight.contiguous(), float(eps), 1 if is_silu else 0
                    )
                    return y, None, None
                if (
                    quant_heads in (16, 32)
                    and (x.shape[0] % quant_heads == 0)
                    and hasattr(ext, "gated_rmsnorm_fp8_d128_bf16")
                ):
                    # gated_rmsnorm_fp8_d128_bf16: act_mode 0=silu/swish, 1=sigmoid
                    q, s = ext.gated_rmsnorm_fp8_d128_bf16(
                        x, z, weight.contiguous(), float(eps), int(quant_heads), 0 if is_silu else 1
                    )
                    return (q, s), None, None
        return orig_fn(
            x,
            weight,
            bias,
            eps,
            z=z,
            out=out,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            is_rms_norm=is_rms_norm,
            activation=activation,
            quant_heads=quant_heads,
        )

    mod._layer_norm_fwd = _patched_layer_norm_fwd
    _PATCHED_LN_GATED = True
    logger.info("Patched fla.layernorm_gated._layer_norm_fwd with SM121 16-warp gated_rmsnorm_fp8_d128_bf16")


def _patch_vocab_parallel_embedding(mod) -> None:
    global _PATCHED_VOCAB_EMB
    if _PATCHED_VOCAB_EMB:
        return
    cls = getattr(mod, "VocabParallelEmbedding", None)
    if cls is None:
        return

    from sglang.srt.layers.parameter import BlockQuantScaleParameter

    orig_loader = cls.weight_loader

    def _patched_weight_loader(self, param, loaded_weight):
        if isinstance(param, BlockQuantScaleParameter):
            output_dim = getattr(param, "output_dim", 0)
            block_n = self.quant_method.quant_config.weight_block_size[0]
            start_idx = self.shard_indices.org_vocab_start_index // block_n
            shard_size = (
                self.shard_indices.org_vocab_end_index
                - self.shard_indices.org_vocab_start_index
            ) // block_n
            if not self.use_presharded_weights:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
            param[: loaded_weight.shape[0]].data.copy_(loaded_weight)
            if param.shape[0] > loaded_weight.shape[0]:
                param[loaded_weight.shape[0] :].data.fill_(1.0)
            return
        return orig_loader(self, param, loaded_weight)

    cls.weight_loader = _patched_weight_loader
    _PATCHED_VOCAB_EMB = True
    logger.info("Patched VocabParallelEmbedding.weight_loader for FP8 BlockQuantScaleParameter")


def _patch_qwen35(mod) -> None:
    global _PATCHED_QWEN35
    if _PATCHED_QWEN35:
        return
    cls = getattr(mod, "Qwen3_5GatedDeltaNet", None)
    if cls is None:
        return

    orig_bind = cls._bind_packed_weight_loaders.__func__

    @classmethod
    def _patched_bind_packed_weight_loaders(c, module):
        orig_bind(c, module)
        param = getattr(module, "weight_scale_2", None)
        if param is not None:
            original_loader = getattr(param, "weight_loader", None)
            if original_loader is not None:
                wrapped_loader = c._make_packed_weight_loader(module, original_loader)
                c._override_weight_loader(param, wrapped_loader)

    cls._bind_packed_weight_loaders = _patched_bind_packed_weight_loaders
    _PATCHED_QWEN35 = True
    logger.info("Patched Qwen3_5GatedDeltaNet._bind_packed_weight_loaders for weight_scale_2")


def _extract_lm_head_bf16_rows(lm_head, local_indices_gpu) -> "torch.Tensor":
    """Extract selected local rows of target lm_head as BF16 [R, K], supporting BF16 and FP8 block-128."""
    import torch

    w = lm_head.weight
    if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
        return w.index_select(0, local_indices_gpu).to(torch.bfloat16).contiguous()

    if w.dtype == torch.float8_e4m3fn and hasattr(lm_head, "weight_scale_inv"):
        # Fp8LinearMethod block-wise [128, 128] layout: weight [N, K], weight_scale_inv [N//128, K//128]
        K = w.shape[1]
        si = lm_head.weight_scale_inv
        block_n = (w.shape[0] + si.shape[0] - 1) // si.shape[0]
        block_k = (K + si.shape[1] - 1) // si.shape[1]
        w_sel = w.index_select(0, local_indices_gpu).float()  # [R, K]
        si_sel = si.index_select(0, local_indices_gpu // block_n).float()  # [R, K//block_k]
        w_deq = (
            w_sel.view(len(local_indices_gpu), K // block_k, block_k)
            * si_sel.unsqueeze(-1)
        ).view(len(local_indices_gpu), K)
        return w_deq.to(torch.bfloat16).contiguous()

    raise RuntimeError(
        f"Unsupported lm_head weight dtype for pruned draft head: {w.dtype}"
    )


def _build_pruned_draft_head(lm_head, vocab_ids_path: str):
    """Build per-TP-rank pruned W4A16_NVFP4 Marlin draft head from calibrated vocab IDs."""
    import flashinfer
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
    import torch
    import torch.nn as nn
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptNvFp4A16LinearMethod,
    )

    with open(vocab_ids_path, "r", encoding="utf-8") as f:
        raw_ids = json.load(f)
    if not isinstance(raw_ids, list) or not raw_ids:
        raise ValueError(f"Invalid draft_vocab_ids file: {vocab_ids_path}")

    device = lm_head.weight.device
    tp_single = lm_head.tp_size == 1
    if tp_single:
        start_idx = 0
        num_org = int(lm_head.org_vocab_size)
        tp_rank = 0
        tp_size = 1
    else:
        start_idx = int(lm_head.shard_indices.org_vocab_start_index)
        num_org = int(lm_head.shard_indices.num_org_elements)
        tp_rank = int(lm_head.tp_group.rank_in_group)
        tp_size = int(lm_head.tp_group.world_size)
    end_idx = start_idx + num_org

    # Gather calibrated IDs per rank, then rebalance evenly across TP ranks so Rank 0
    # doesn't hold 98% of low-ID BPE tokens while Rank 1 sits idle.
    all_ids = sorted({int(tid) for tid in raw_ids if 0 <= int(tid) < int(lm_head.org_vocab_size)})
    if not all_ids:
        return None

    local_owned_ids = [gid for gid in all_ids if start_idx <= gid < end_idx]
    if local_owned_ids:
        local_idx_t = torch.tensor(
            [gid - start_idx for gid in local_owned_ids], dtype=torch.long, device=device
        )
        w_owned = _extract_lm_head_bf16_rows(lm_head, local_idx_t)  # [M_r, K]
    else:
        w_owned = torch.empty((0, lm_head.weight.shape[1]), dtype=torch.bfloat16, device=device)

    K = w_owned.shape[1]

    if tp_single:
        local_global = local_owned_ids
        w_rows = w_owned
    else:
        import torch.distributed as dist

        pg = lm_head.tp_group.device_group
        # Compute balanced target slice of all_ids for this TP rank
        per_rank = (len(all_ids) + tp_size - 1) // tp_size
        my_lo = tp_rank * per_rank
        my_hi = min(len(all_ids), (tp_rank + 1) * per_rank)
        my_target_ids = all_ids[my_lo:my_hi]
        my_pos = {gid: i for i, gid in enumerate(my_target_ids)}

        w_rows = torch.empty((len(my_target_ids), K), dtype=torch.bfloat16, device=device)

        # Exchange owned counts & ID lists across TP ranks, then broadcast weight blocks
        owned_lists = [None] * tp_size
        dist.all_gather_object(owned_lists, local_owned_ids, group=lm_head.tp_group.cpu_group)

        for src_r in range(tp_size):
            src_ids = owned_lists[src_r]
            n_src = len(src_ids)
            if n_src == 0:
                continue
            buf = w_owned if src_r == tp_rank else torch.empty((n_src, K), dtype=torch.bfloat16, device=device)
            src_global_rank = int(lm_head.tp_group.ranks[src_r])
            dist.broadcast(buf, src=src_global_rank, group=pg)
            # Copy rows belonging to my balanced target slice
            src_sel = []
            dst_sel = []
            for idx_in_src, gid in enumerate(src_ids):
                pos = my_pos.get(gid)
                if pos is not None:
                    src_sel.append(idx_in_src)
                    dst_sel.append(pos)
            if src_sel:
                src_t = torch.tensor(src_sel, dtype=torch.long, device=device)
                dst_t = torch.tensor(dst_sel, dtype=torch.long, device=device)
                w_rows.index_copy_(0, dst_t, buf.index_select(0, src_t))
            if src_r != tp_rank:
                del buf

        del w_owned
        local_global = my_target_ids

    num_valid = len(local_global)
    if num_valid == 0:
        return None

    # Pad N to a multiple of 128 for optimal Marlin tile alignment (N%128 / K%64)
    padded_n = ((num_valid + 127) // 128) * 128

    if padded_n > num_valid:
        w_padded = torch.zeros((padded_n, K), dtype=torch.bfloat16, device=device)
        w_padded[:num_valid].copy_(w_rows)
        local_to_global = torch.tensor(
            local_global + [local_global[0]] * (padded_n - num_valid),
            dtype=torch.long,
            device=device,
        )
    else:
        w_padded = w_rows
        local_to_global = torch.tensor(local_global, dtype=torch.long, device=device)

    # Quantize pruned draft head to W4A16_NVFP4 (Marlin, NVFP4 4/6 MSE)
    amax = max(float(w_padded.abs().max().item()), 1e-12)
    weight_scale_2 = amax / (448.0 * 6.0)
    global_scale = torch.tensor(1.0 / weight_scale_2, device=device, dtype=torch.float32)
    w_fp4, w_sf = flashinfer.fp4_quantize(
        w_padded,
        global_scale=global_scale,
        sf_vec_size=16,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=NVFP44Over6Config(),
    )

    class _DummyTP:
        world_size = 1

    layer = nn.Module()
    layer.tp_group = _DummyTP()
    cfg = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        use_per_token_activation=False,
    )
    method = ModelOptNvFp4A16LinearMethod(cfg)
    method.create_weights(layer, K, [padded_n], K, padded_n, params_dtype=torch.bfloat16)
    layer.to(device)
    layer.weight.data.copy_(w_fp4.view(torch.uint8))
    layer.weight_scale.data.copy_(w_sf.view(torch.float8_e4m3fn))
    layer.weight_scale_2.data.fill_(weight_scale_2)
    method.process_weights_after_loading(layer)

    del w_rows, w_padded, w_fp4, w_sf
    torch.cuda.empty_cache()

    logger.info(
        "Built pruned DFlash2 W4A16_NVFP4 draft lm_head: shard=[%d,%d) valid=%d/%d padded=%d (~%.1f MB)",
        start_idx,
        end_idx,
        num_valid,
        num_org,
        padded_n,
        (padded_n * K * 0.5625) / 1e6,
    )
    return {
        "layer": layer,
        "method": method,
        "local_to_global": local_to_global,
        "num_valid": num_valid,
        "padded_n": padded_n,
        "tp_single": tp_single,
    }


def _quantize_parallel_linear_to_w4a16_marlin(linear_mod) -> tuple[int, int]:
    """Quantize a loaded BF16 ParallelLinear module in-place to W4A16_NVFP4 (4/6 MSE Marlin)."""
    import flashinfer
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
    import torch
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptNvFp4A16LinearMethod,
    )

    w = linear_mod.weight.data
    if w.dtype != torch.bfloat16 or w.ndim != 2:
        return (0, 0)
    N, K = int(w.shape[0]), int(w.shape[1])
    if K % 16 != 0 or N % 16 != 0:
        return (0, 0)

    orig_bytes = w.numel() * w.element_size()
    device = w.device
    amax = max(float(w.abs().max().item()), 1e-12)
    weight_scale_2 = amax / (448.0 * 6.0)
    global_scale = torch.tensor(1.0 / weight_scale_2, device=device, dtype=torch.float32)
    w_fp4, w_sf = flashinfer.fp4_quantize(
        w.contiguous(),
        global_scale=global_scale,
        sf_vec_size=16,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=NVFP44Over6Config(),
    )

    cfg = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        use_per_token_activation=False,
    )
    method = ModelOptNvFp4A16LinearMethod(cfg)
    linear_mod.quant_method = method
    linear_mod.logical_widths = [N]
    linear_mod.input_size_per_partition = K
    linear_mod.output_size_per_partition = N
    linear_mod.params_dtype = torch.bfloat16
    linear_mod.quant_config = cfg

    # Replace BF16 weight parameter in-place so old BF16 storage is freed immediately
    linear_mod.register_parameter(
        "weight", torch.nn.Parameter(w_fp4.view(torch.uint8).contiguous(), requires_grad=False)
    )
    linear_mod.register_parameter(
        "weight_scale",
        torch.nn.Parameter(w_sf.view(torch.float8_e4m3fn).contiguous(), requires_grad=False),
    )
    linear_mod.register_parameter(
        "weight_scale_2",
        torch.nn.Parameter(torch.tensor([weight_scale_2], dtype=torch.float32, device=device), requires_grad=False),
    )
    # Note: DefaultModelLoader.postprocess_weights() will call
    # linear_mod.quant_method.process_weights_after_loading(linear_mod) immediately after load_weights()!
    new_bytes = (
        linear_mod.weight.numel() * linear_mod.weight.element_size()
        + linear_mod.weight_scale.numel() * linear_mod.weight_scale.element_size()
    )
    return (orig_bytes, new_bytes)


def _wrap_nn_linear_w4a16_marlin(fc_mod):
    """Replace an nn.Linear module (e.g. DFlash2 fc) with an in-place W4A16_NVFP4 Marlin wrapper."""
    import flashinfer
    from flashinfer.quantization.nvfp4_quantization_utils import NVFP44Over6Config
    import torch
    import torch.nn as nn
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptNvFp4A16LinearMethod,
    )

    if not isinstance(fc_mod, nn.Linear) or fc_mod.bias is not None:
        return fc_mod, 0, 0
    w = fc_mod.weight.data
    if w.dtype != torch.bfloat16 or w.ndim != 2:
        return fc_mod, 0, 0
    N, K = int(w.shape[0]), int(w.shape[1])
    if K % 16 != 0 or N % 16 != 0:
        return fc_mod, 0, 0

    orig_bytes = w.numel() * w.element_size()
    device = w.device
    amax = max(float(w.abs().max().item()), 1e-12)
    weight_scale_2 = amax / (448.0 * 6.0)
    global_scale = torch.tensor(1.0 / weight_scale_2, device=device, dtype=torch.float32)
    w_fp4, w_sf = flashinfer.fp4_quantize(
        w.contiguous(),
        global_scale=global_scale,
        sf_vec_size=16,
        is_sf_swizzled_layout=False,
        nvfp4_4over6=NVFP44Over6Config(),
    )

    class _DummyTP:
        world_size = 1

    class _MarlinW4A16Linear(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = K
            self.out_features = N
            self.tp_group = _DummyTP()
            self._cfg = ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True,
                group_size=16,
                use_per_token_activation=False,
            )
            self._method = ModelOptNvFp4A16LinearMethod(self._cfg)
            self._method.create_weights(self, K, [N], K, N, params_dtype=torch.bfloat16)
            self.to(device)
            self.weight.data.copy_(w_fp4.view(torch.uint8))
            self.weight_scale.data.copy_(w_sf.view(torch.float8_e4m3fn))
            self.weight_scale_2.data.fill_(weight_scale_2)
            self._method.process_weights_after_loading(self)

        def forward(self, x):
            return self._method.apply(self, x.to(torch.bfloat16), None)

    wrapped = _MarlinW4A16Linear()
    new_bytes = (
        wrapped.weight.numel() * wrapped.weight.element_size()
        + wrapped.weight_scale.numel() * wrapped.weight_scale.element_size()
    )
    return wrapped, orig_bytes, new_bytes


def _quantize_dflash2_draft_in_place(draft_model) -> None:
    """Quantize DFlash2's 5-layer MLP/o_proj + fc in-place to W4A16_NVFP4 (100% lossless to target)."""
    import torch

    tot_orig, tot_new, n_mods = 0, 0, 0
    for layer in getattr(draft_model, "layers", []):
        for mod in (
            getattr(getattr(layer, "mlp", None), "gate_up_proj", None),
            getattr(getattr(layer, "mlp", None), "down_proj", None),
            getattr(getattr(layer, "self_attn", None), "o_proj", None),
        ):
            if mod is not None and hasattr(mod, "quant_method"):
                ob, nb = _quantize_parallel_linear_to_w4a16_marlin(mod)
                if ob > 0:
                    tot_orig += ob
                    tot_new += nb
                    n_mods += 1

    fc = getattr(draft_model, "fc", None)
    if fc is not None:
        if isinstance(fc, torch.nn.Linear):
            wrapped, ob, nb = _wrap_nn_linear_w4a16_marlin(fc)
            if ob > 0:
                draft_model.fc = wrapped
                tot_orig += ob
                tot_new += nb
                n_mods += 1
        elif hasattr(fc, "quant_method"):
            ob, nb = _quantize_parallel_linear_to_w4a16_marlin(fc)
            if ob > 0:
                tot_orig += ob
                tot_new += nb
                n_mods += 1

    torch.cuda.empty_cache()
    if n_mods > 0:
        logger.info(
            "Quantized %d DFlash2 draft modules in-place to W4A16_NVFP4 Marlin: %.1f MB -> %.1f MB (%.2fx smaller)",
            n_mods,
            tot_orig / 1e6,
            tot_new / 1e6,
            tot_orig / max(tot_new, 1),
        )


def _patch_dflash(mod) -> None:
    global _PATCHED_DFLASH
    if _PATCHED_DFLASH:
        return
    cls = getattr(mod, "DFlash2DraftModel", None)
    if cls is None:
        return

    if os.environ.get("QWEN4_QUANTIZE_DFLASH_W4A16", "0").strip() == "1":
        orig_load_weights = cls.load_weights

        def _patched_load_weights(self, weights):
            res = orig_load_weights(self, weights)
            _quantize_dflash2_draft_in_place(self)
            return res

        cls.load_weights = _patched_load_weights
        logger.info("Patched DFlash2DraftModel.load_weights for in-place W4A16_NVFP4 draft quantization")

    vocab_ids_path = os.environ.get("QWEN4_DFLASH_VOCAB_IDS", "").strip()
    if not vocab_ids_path or not os.path.isfile(vocab_ids_path):
        _PATCHED_DFLASH = True
        return

    orig_compute_candidates = cls.compute_candidates
    orig_setattr = cls.__setattr__
    radix_topk = mod.radix_topk
    fused_ag = mod._fused_candidate_all_gather

    def _patched_setattr(self, name, value):
        orig_setattr(self, name, value)
        if name == "lm_head":
            if value is None:
                object.__setattr__(self, "_sm121_pruned_draft_head", None)
                return
            import torch

            if not torch.cuda.is_current_stream_capturing():
                try:
                    state = _build_pruned_draft_head(value, vocab_ids_path)
                except Exception as exc:
                    logger.warning("Failed to build pruned draft head; falling back to full vocab: %s", exc)
                    state = None
                object.__setattr__(
                    self,
                    "_sm121_pruned_draft_head",
                    state if state is not None else False,
                )

    def _pruned_compute_candidates(self, hidden):
        import torch

        assert self.lm_head is not None, "draft_model.lm_head unset before capture"
        state = getattr(self, "_sm121_pruned_draft_head", None)
        if state is None:
            if torch.cuda.is_current_stream_capturing():
                return orig_compute_candidates(self, hidden)
            try:
                state = _build_pruned_draft_head(self.lm_head, vocab_ids_path)
            except Exception as exc:
                logger.warning("Failed to build pruned draft head; falling back to full vocab: %s", exc)
                state = None
            object.__setattr__(
                self,
                "_sm121_pruned_draft_head",
                state if state is not None else False,
            )
            state = getattr(self, "_sm121_pruned_draft_head", False)
        if state is False:
            return orig_compute_candidates(self, hidden)

        k = int(self.candidate_selector.top_k)
        h = hidden.to(torch.bfloat16).contiguous()
        logits = state["method"].apply(state["layer"], h, None).contiguous()
        num_valid = state["num_valid"]
        if state["padded_n"] > num_valid:
            logits[:, num_valid:] = float("-inf")

        vals, local_ids = radix_topk(logits, k)
        global_ids = state["local_to_global"].index_select(
            0, local_ids.reshape(-1).long()
        ).view_as(local_ids)

        if state["tp_single"]:
            return global_ids, self._transform_unary_logits(vals)

        lm_head = self.lm_head
        gathered = fused_ag(lm_head.tp_group, vals, global_ids)
        if gathered is not None:
            gathered_vals, gathered_ids = gathered
        else:
            # Pack fp32 vals + int32 global_ids into a single [rows, 2*k] int32 AllGather
            # so TP=2 pays 1 cross-node RoCE collective per draft step instead of 2.
            rows = vals.shape[0]
            tp = int(lm_head.tp_group.world_size)
            packed = torch.empty((rows, 2 * k), dtype=torch.int32, device=vals.device)
            packed[:, :k].copy_(vals.float().contiguous().view(torch.int32))
            packed[:, k:].copy_(global_ids.to(torch.int32))
            all_packed = lm_head.tp_group.all_gather(packed, dim=0).view(tp, rows, 2 * k)
            gathered_vals = (
                all_packed[:, :, :k].transpose(0, 1).contiguous().view(torch.float32).reshape(rows, tp * k)
            )
            gathered_ids = (
                all_packed[:, :, k:].transpose(0, 1).contiguous().reshape(rows, tp * k)
            )

        top_vals, sel = torch.topk(gathered_vals, k, dim=-1)
        out_ids = torch.gather(gathered_ids, -1, sel).long()
        return out_ids, self._transform_unary_logits(top_vals)

    cls.__setattr__ = _patched_setattr
    cls.compute_candidates = _pruned_compute_candidates
    _PATCHED_DFLASH = True
    logger.info(
        "Patched DFlash2DraftModel.compute_candidates with pruned W4A16_NVFP4 draft vocab (%s)",
        vocab_ids_path,
    )



def _patch_modelopt_nvfp4_hybrid_moe(mod) -> None:
    """Hybrid NVFP4 MoE on SM121: FlashInfer CUTLASS W4A4 for prefill (M >= MIN_M), Marlin W4A16 for decode.

    SGLang defaults SM12x to Marlin W4A16 across all batch sizes because TRT-LLM FP4 MoE is SM10x-only.
    On GB10 (SM121), Marlin W4A16 is ~2x faster than CUTLASS at decode (M=8), whereas FlashInfer CUTLASS
    NVFP4 W4A4 Tensor Cores are ~1.54x faster than Marlin at prefill (M=4096). Keeping a [Up, Gate]
    CUTLASS weight view alongside Marlin weights gives the full prefill speedup with zero decode regression.
    """
    global _PATCHED_HYBRID_MOE
    if _PATCHED_HYBRID_MOE:
        return
    if os.environ.get("QWEN4_HYBRID_CUTLASS_PREFILL_MOE", "0").strip() != "1":
        _PATCHED_HYBRID_MOE = True
        return
    cls = getattr(mod, "ModelOptNvFp4FusedMoEMethod", None)
    if cls is None:
        return

    min_m = int(os.environ.get("QWEN4_HYBRID_CUTLASS_PREFILL_MOE_MIN_M", "256"))
    orig_process = cls.process_weights_after_loading
    orig_apply = cls.apply
    compute_g1 = getattr(mod, "_compute_gemm1_alphas")
    swizzle_bs = getattr(mod, "swizzle_blockscale")

    def _patched_process_weights_after_loading(self, layer):
        import torch

        moe_runner_backend = getattr(self, "_moe_runner_backend", None)
        is_marlin = moe_runner_backend is not None and moe_runner_backend.is_marlin()
        if (
            is_marlin
            and layer.moe_runner_config.is_gated
            and layer.moe_runner_config.activation == "silu"
            and hasattr(layer, "w13_weight")
            and layer.w13_weight.dtype == torch.uint8
            and hasattr(layer, "w13_input_scale")
            and hasattr(layer, "w2_input_scale")
        ):
            try:
                w13_in_max = layer.w13_input_scale.data.max().to(torch.float32)
                w2_in_max = layer.w2_input_scale.data.max().to(torch.float32)
                if float(w13_in_max.item()) != 1.0 and float(w2_in_max.item()) != 1.0:
                    w13_raw = layer.w13_weight.data
                    w13_s_raw = layer.w13_weight_scale.data
                    half_n = w13_raw.shape[1] // 2
                    # Marlin loads [Gate, Up]; FlashInfer CUTLASS SwiGLU expects [Up, Gate].
                    w13_ug = torch.cat([w13_raw[:, half_n:], w13_raw[:, :half_n]], dim=1).contiguous()
                    w13_s_ug = torch.cat([w13_s_raw[:, half_n:], w13_s_raw[:, :half_n]], dim=1).contiguous()
                    w2_c = layer.w2_weight.data.clone().contiguous()
                    w13_sf_swiz = swizzle_bs(w13_s_ug).contiguous()
                    w2_sf_swiz = swizzle_bs(layer.w2_weight_scale.data).contiguous()
                    g1_alphas, _ = compute_g1(layer.w13_weight_scale_2.data, w13_in_max, True)
                    g2_alphas = (w2_in_max * layer.w2_weight_scale_2.data).to(torch.float32).contiguous()
                    w13_in_q = (1.0 / w13_in_max).to(torch.float32).contiguous()
                    w2_in_q = (1.0 / w2_in_max).to(torch.float32).contiguous()
                    layer._hybrid_cutlass_moe = (
                        w13_ug.view(torch.long),
                        w2_c.view(torch.long),
                        [
                            w13_in_q,
                            w13_sf_swiz.view(torch.int32),
                            g1_alphas.contiguous(),
                            w2_in_q,
                            w2_sf_swiz.view(torch.int32),
                            g2_alphas,
                        ],
                    )
            except Exception as exc:
                logger.warning("Failed to prepare hybrid CUTLASS prefill MoE view: %s", exc)
                layer._hybrid_cutlass_moe = None

        return orig_process(self, layer)

    def _patched_apply(self, layer, dispatch_output):
        import torch

        hybrid = getattr(layer, "_hybrid_cutlass_moe", None)
        if (
            hybrid is not None
            and not torch.cuda.is_current_stream_capturing()
            and not self.moe_runner_config.apply_router_weight_on_input
            and dispatch_output.hidden_states_scale is None
            and dispatch_output.hidden_states.dtype == torch.bfloat16
            and dispatch_output.hidden_states.shape[0] >= min_m
        ):
            import flashinfer
            from flashinfer.fused_moe import cutlass_fused_moe
            from flashinfer.fused_moe.core import ActivationType
            from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

            x = dispatch_output.hidden_states
            topk_output = dispatch_output.topk_output
            topk_ids = topk_output.topk_ids.to(torch.int32).contiguous()
            topk_weights = topk_output.topk_weights.to(torch.float32).contiguous()
            w13_w, w2_w, q_scales = hybrid
            rc = self.moe_runner_config

            shape_key = (
                int(w13_w.shape[0]),
                int(w13_w.shape[1]),
                int(x.shape[1]),
                int(topk_ids.shape[1]),
            )
            if shape_key not in _HYBRID_CUTLASS_TUNED:
                cache_dir = os.environ.get("TRITON_CACHE_DIR", "/cache/triton")
                os.makedirs(cache_dir, exist_ok=True)
                cache_path = os.path.join(
                    cache_dir,
                    f"fi_cutlass_moe_sm121_e{shape_key[0]}_n{shape_key[1]}_h{shape_key[2]}_k{shape_key[3]}_r{rc.moe_tp_rank}.json",
                )
                buckets = (256, 512, 1024, 2048, 4096)
                tuner = flashinfer.autotuner.AutoTuner.get()
                if os.path.isfile(cache_path):
                    try:
                        tuner.load_configs(cache_path)
                        _HYBRID_CUTLASS_TUNED.add(shape_key)
                        logger.info("Loaded cached FlashInfer CUTLASS MoE tactics from %s", cache_path)
                    except Exception as exc:
                        logger.warning("Failed to load CUTLASS MoE tactic cache %s: %s", cache_path, exc)
                if shape_key not in _HYBRID_CUTLASS_TUNED:
                    logger.info("Autotuning FlashInfer CUTLASS NVFP4 prefill MoE for %s...", shape_key)
                    with flashinfer.autotuner.autotune(
                        True,
                        cache=cache_path,
                        tuning_buckets=buckets,
                    ):
                        for m_b in buckets:
                            tx = torch.empty((m_b, shape_key[2]), dtype=torch.bfloat16, device=x.device).normal_(0.0, 0.5)
                            ti = torch.randint(0, shape_key[0], (m_b, shape_key[3]), dtype=torch.int32, device=x.device)
                            tw = torch.full((m_b, shape_key[3]), 1.0 / shape_key[3], dtype=torch.float32, device=x.device)
                            cutlass_fused_moe(
                                input=tx,
                                token_selected_experts=ti,
                                token_final_scales=tw,
                                fc1_expert_weights=w13_w,
                                fc2_expert_weights=w2_w,
                                output_dtype=torch.bfloat16,
                                quant_scales=q_scales,
                                ep_size=rc.moe_ep_size,
                                ep_rank=rc.moe_ep_rank,
                                tp_size=rc.moe_tp_size,
                                tp_rank=rc.moe_tp_rank,
                                tune_max_num_tokens=4096,
                                activation_type=ActivationType.Swiglu,
                                use_fused_finalize=True,
                            )
                            del tx, ti, tw
                    _HYBRID_CUTLASS_TUNED.add(shape_key)
                    logger.info("Saved FlashInfer CUTLASS MoE tactics to %s", cache_path)

            out = cutlass_fused_moe(
                input=x,
                token_selected_experts=topk_ids,
                token_final_scales=topk_weights,
                fc1_expert_weights=w13_w,
                fc2_expert_weights=w2_w,
                output_dtype=torch.bfloat16,
                quant_scales=q_scales,
                ep_size=rc.moe_ep_size,
                ep_rank=rc.moe_ep_rank,
                tp_size=rc.moe_tp_size,
                tp_rank=rc.moe_tp_rank,
                tune_max_num_tokens=4096,
                activation_type=ActivationType.Swiglu,
                use_fused_finalize=True,
            )[0]
            return StandardCombineInput(hidden_states=out)

        return orig_apply(self, layer, dispatch_output)

    cls.process_weights_after_loading = _patched_process_weights_after_loading
    cls.apply = _patched_apply
    _PATCHED_HYBRID_MOE = True
    logger.info(
        "Patched ModelOptNvFp4FusedMoEMethod with SM121 hybrid CUTLASS W4A4 prefill (M >= %d) + Marlin W4A16 decode",
        min_m,
    )


class _Qwen4PatchLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, callback):
        self._orig_loader = orig_loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig_loader.exec_module(module)
        self._callback(module)

    def __getattr__(self, name):
        return getattr(self._orig_loader, name)


class _Qwen4PatchFinder(importlib.abc.MetaPathFinder):
    _TARGETS = {
        "sglang.srt.models.qwen3_5": _patch_qwen35,
        "sglang.srt.models.dflash": _patch_dflash,
        "sglang.srt.layers.vocab_parallel_embedding": _patch_vocab_parallel_embedding,
        "sglang.srt.layers.quantization.unquant": _patch_unquant_small_gemm,
        "sglang.srt.layers.hyperconnection": _patch_hyperconnection,
        "sglang.kernels.ops.attention.fla.layernorm_gated": _patch_layernorm_gated,
        "sglang.srt.layers.quantization.modelopt_quant": _patch_modelopt_nvfp4_hybrid_moe,
    }

    def find_spec(self, fullname, path, target=None):
        cb = self._TARGETS.get(fullname)
        if cb is None:
            return None
        # Delegate to remaining finders in sys.meta_path
        idx = sys.meta_path.index(self)
        for finder in sys.meta_path[idx + 1 :]:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Qwen4PatchLoader(spec.loader, cb)
                return spec
        return None


if not any(isinstance(f, _Qwen4PatchFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Qwen4PatchFinder())
