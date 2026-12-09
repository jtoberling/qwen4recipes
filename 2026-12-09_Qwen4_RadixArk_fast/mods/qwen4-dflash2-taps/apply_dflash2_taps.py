#!/usr/bin/env python3
"""Enable DFlash2 auxiliary hidden-state taps on the pinned Qwen4 vLLM image.

Idempotent and hash-checked against the pinned image's config.py and model.py.
Captures each tapped layer's mixed single-stream attention input (block_input)
in place with zero extra hyper-connection compute. When aux_hidden_state_layers
is empty (no speculation, MTP, or ngram), forward() returns the plain tensor.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages/vllm")
CONFIG_PATH = SITE / "model_executor/models/config.py"
MODEL_PATH = SITE / "models/qwen4_exp/nvidia/model.py"
DFLASH_CFG_PATH = SITE / "v1/worker/gpu/spec_decode/dflash/config.py"
DFLASH_UTILS_PATH = SITE / "v1/worker/gpu/spec_decode/dflash/utils.py"
DFLASH_MODEL_PATH = SITE / "model_executor/models/qwen3_dflash2.py"
SPEC_CFG_PATH = SITE / "config/speculative.py"
SPECULATOR_CFG_PATH = SITE / "v1/worker/gpu/spec_decode/speculator_config.py"

CONFIG_SHA256 = "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a"
MODEL_SHA256 = "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb"
DFLASH_CFG_SHA256 = "4f4d7187f4c8f78572c361cc7acf5e02252e5dd6e439295f4867d48d2a1c0160"
DFLASH_UTILS_SHA256 = "5ed8574db58d9c4799ec75b097bcf54693875f8896546cdad4819ca375bb3285"
DFLASH_MODEL_SHA256 = "ad979f22cd9bfeae8ee4ba640ac4f26f319264f915e8af869f693c5b9363137f"
SPEC_CFG_SHA256 = "30c9d65f39c752d7af58db67d22373f809caf76f4a086eaf6a3295f951aa08a2"
SPECULATOR_CFG_SHA256 = "09da962d6b9848e012415782d4c92669c83c4b6578c78c8942b4983f7a6f1389"
MARKER = "# [qwen4-spark-dflash2-taps]"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 match for {label}, found {count}")
    return text.replace(old, new, 1)


def patch_config() -> None:
    text = CONFIG_PATH.read_text()
    if MARKER in text:
        return
    digest = sha256_file(CONFIG_PATH)
    if digest != CONFIG_SHA256:
        raise RuntimeError(
            f"Unexpected config.py sha256: {digest} (expected {CONFIG_SHA256})"
        )
    text = replace_once(
        text,
        '            "mtp",\n            "ngram",\n            "ngram_gpu",\n        }:',
        '            "mtp",\n            "ngram",\n            "ngram_gpu",\n'
        f'            "dflash",  {MARKER}\n        }}:',
        "config.py dflash whitelist",
    )
    compile(text, str(CONFIG_PATH), "exec")
    CONFIG_PATH.write_text(text)


def patch_model() -> None:
    text = MODEL_PATH.read_text()
    if MARKER in text:
        return
    digest = sha256_file(MODEL_PATH)
    if digest != MODEL_SHA256:
        raise RuntimeError(
            f"Unexpected model.py sha256: {digest} (expected {MODEL_SHA256})"
        )
    text = replace_once(
        text,
        "    SupportsReplaySSM,\n    _require_is_multimodal,\n)",
        "    SupportsReplaySSM,\n    _require_is_multimodal,\n"
        f"    EagleModelMixin,  {MARKER}\n    SupportsEagle3,\n)",
        "model.py interface imports",
    )
    text = replace_once(
        text,
        "        ngram_context: torch.Tensor | None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        "        ngram_context: torch.Tensor | None,\n"
        "        aux_hidden_states: list[torch.Tensor] | None = None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:",
        "model.py decoder layer signature",
    )
    text = replace_once(
        text,
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        '        if self.layer_type == "linear_attention":',
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if aux_hidden_states is not None:\n"
        "            aux_hidden_states.append(block_input.clone())\n"
        '        if self.layer_type == "linear_attention":',
        "model.py block_input tap capture",
    )
    text = replace_once(
        text,
        "class Qwen4ExpModel(nn.Module):",
        "class Qwen4ExpModel(nn.Module, EagleModelMixin):",
        "model.py Qwen4ExpModel EagleModelMixin",
    )
    text = replace_once(
        text,
        "        block_output = None\n        injection = None\n        last_layer = None\n",
        "        block_output = None\n        injection = None\n        last_layer = None\n"
        "        aux_hidden_states: list[torch.Tensor] = []\n",
        "model.py aux_hidden_states init",
    )
    text = replace_once(
        text,
        "                ngram_context=ngram_context,\n            )",
        "                ngram_context=ngram_context,\n"
        "                aux_hidden_states=(\n"
        "                    aux_hidden_states\n"
        "                    if layer_idx in self.aux_hidden_state_layers\n"
        "                    else None\n"
        "                ),\n"
        "            )",
        "model.py aux_hidden_states pass-through",
    )
    text = replace_once(
        text,
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        return sample_hidden_states",
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        if self.aux_hidden_state_layers:\n"
        "            return sample_hidden_states, aux_hidden_states\n"
        "        return sample_hidden_states",
        "model.py aux_hidden_states return",
    )
    text = replace_once(
        text,
        "    IsHybrid,\n    SupportsReplaySSM,\n):",
        "    IsHybrid,\n    SupportsReplaySSM,\n    SupportsEagle3,\n):",
        "model.py SupportsEagle3",
    )
    compile(text, str(MODEL_PATH), "exec")
    MODEL_PATH.write_text(text)


def patch_dflash_draft_head() -> None:
    cfg_text = DFLASH_CFG_PATH.read_text()
    if MARKER not in cfg_text:
        digest = sha256_file(DFLASH_CFG_PATH)
        if digest != DFLASH_CFG_SHA256:
            raise RuntimeError(
                f"Unexpected dflash/config.py sha256: {digest} (expected {DFLASH_CFG_SHA256})"
            )
        cfg_text = replace_once(
            cfg_text,
            "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config",
            "from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
            f"    check_draft_lm_head_quantization,  {MARKER}\n"
            "    wrap_eagle_hf_config,\n)",
            "dflash/config.py import",
        )
        cfg_text = replace_once(
            cfg_text,
            "    uses_target_hidden_states = True",
            '    supported_options = frozenset({"draft_lm_head_quantization"})\n'
            "    uses_target_hidden_states = True",
            "dflash/config.py supported_options",
        )
        cfg_text = replace_once(
            cfg_text,
            "        wrap_eagle_hf_config(spec, cls.base_method)",
            "        wrap_eagle_hf_config(spec, cls.base_method)\n\n"
            "    @classmethod\n"
            '    def apply_options(cls, spec: "SpeculativeConfig") -> None:\n'
            "        check_draft_lm_head_quantization(spec)",
            "dflash/config.py apply_options",
        )
        compile(cfg_text, str(DFLASH_CFG_PATH), "exec")
        DFLASH_CFG_PATH.write_text(cfg_text)

    utils_text = DFLASH_UTILS_PATH.read_text()
    if MARKER not in utils_text:
        digest = sha256_file(DFLASH_UTILS_PATH)
        if digest != DFLASH_UTILS_SHA256:
            raise RuntimeError(
                f"Unexpected dflash/utils.py sha256: {digest} (expected {DFLASH_UTILS_SHA256})"
            )
        utils_text = replace_once(
            utils_text,
            "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n"
            "    _should_share,\n"
            "    get_target_lm_head,\n"
            "    maybe_share_target_embed,\n)",
            "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n"
            "    get_target_lm_head,\n"
            "    maybe_share_target_embed,\n"
            f"    share_target_lm_head,  {MARKER}\n)",
            "dflash/utils.py import",
        )
        utils_text = replace_once(
            utils_text,
            "    target_lm_head = get_target_lm_head(target_model, target_language_model)\n"
            '    draft_lm_head = getattr(dflash_model, "lm_head", None)\n'
            "    if (\n"
            "        target_lm_head is not None\n"
            '        and not getattr(dflash_model.config, "has_own_lm_head", False)\n'
            "        and _should_share(\n"
            '            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head\n'
            "        )\n"
            "    ):\n"
            "        if draft_lm_head is not None:\n"
            "            del dflash_model.lm_head\n"
            "        dflash_model.lm_head = target_lm_head",
            "    raw_target_head = get_target_lm_head(target_model, target_language_model)\n"
            "    verifier_fp8_head = share_target_lm_head(\n"
            "        dflash_model,\n"
            "        raw_target_head,\n"
            "        speculative_config.draft_lm_head_quantization,\n"
            '        can_share=not getattr(dflash_model.config, "has_own_lm_head", False),\n'
            "    )\n"
            '    if verifier_fp8_head is not None and speculative_config.draft_lm_head_quantization == "fp8":\n'
            "        import os, torch\n"
            "        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead\n"
            "        from vllm.model_executor.layers.logits_processor import LogitsProcessor\n"
            "        from vllm.model_executor.layers.quantization.online.lm_head import _LM_HEAD_METHODS\n"
            "        from vllm.utils.torch_utils import set_default_torch_dtype\n"
            '        if hasattr(target_language_model, "lm_head"):\n'
            "            del target_language_model.lm_head\n"
            "            target_language_model.lm_head = verifier_fp8_head\n"
            '        elif hasattr(target_model, "lm_head"):\n'
            "            del target_model.lm_head\n"
            "            target_model.lm_head = verifier_fp8_head\n"
            '        trim_n = int(os.environ.get("QWEN4_DFLASH_TRIM_VOCAB", "98304"))\n'
            "        full_v = raw_target_head.weight.shape[0]\n"
            "        if 0 < trim_n < full_v:\n"
            "            spec_start = 248044\n"
            "            n_spec = max(0, full_v - spec_start)\n"
            "            n_bpe = trim_n - n_spec\n"
            "            d2t_ids = torch.cat([\n"
            "                torch.arange(0, n_bpe, dtype=torch.long, device=raw_target_head.weight.device),\n"
            "                torch.arange(spec_start, full_v, dtype=torch.long, device=raw_target_head.weight.device),\n"
            "            ])\n"
            "            dtype = raw_target_head.weight.dtype\n"
            "            trimmed_bf16 = raw_target_head.weight.data[d2t_ids].contiguous()\n"
            "            with set_default_torch_dtype(dtype):\n"
            "                draft_trimmed = ParallelLMHead(\n"
            "                    trim_n,\n"
            "                    raw_target_head.embedding_dim,\n"
            "                    params_dtype=dtype,\n"
            "                    org_num_embeddings=trim_n,\n"
            "                    padding_size=128,\n"
            '                    prefix=raw_target_head.prefix + ".trimmed",\n'
            "                    disable_tp=True,\n"
            '                    quant_method=_LM_HEAD_METHODS["fp8"](),\n'
            "                )\n"
            "            draft_trimmed.weight = torch.nn.Parameter(trimmed_bf16, requires_grad=False)\n"
            "            draft_trimmed.quant_method.process_weights_after_loading(draft_trimmed)\n"
            "            for p in draft_trimmed.parameters(recurse=False):\n"
            '                if hasattr(p, "weight_loader"):\n'
            "                    del p.weight_loader\n"
            "            dflash_model.lm_head = draft_trimmed\n"
            "            dflash_model._d2t_ids = d2t_ids\n"
            "            draft_cfg = dflash_model.config.dflash_config\n"
            '            softcap = float(draft_cfg.get("final_logit_softcapping") or 0.0)\n'
            "            dflash_model.candidate_logits_processor = LogitsProcessor(\n"
            "                trim_n,\n"
            '                scale=float(draft_cfg.get("output_multiplier", 1.0)),\n'
            "                soft_cap=softcap if softcap > 0 else None,\n"
            "            )\n"
            '            print(f"apply_dflash2_taps.py: verifier=FP8({full_v}) draft=FP8_trimmed({trim_n})", flush=True)\n'
            "        else:\n"
            '            print("apply_dflash2_taps.py: shared FP8 lm_head for verifier and draft", flush=True)',
            "dflash/utils.py share_target_lm_head",
        )
        compile(utils_text, str(DFLASH_UTILS_PATH), "exec")
        DFLASH_UTILS_PATH.write_text(utils_text)

    dflash_model_text = DFLASH_MODEL_PATH.read_text()
    if "_d2t_ids" not in dflash_model_text:
        if sha256_file(DFLASH_MODEL_PATH) != DFLASH_MODEL_SHA256:
            raise SystemExit(
                f"unexpected {DFLASH_MODEL_PATH} sha256: {sha256_file(DFLASH_MODEL_PATH)}"
            )
        dflash_model_text = replace_once(
            dflash_model_text,
            "    def compute_candidates(\n"
            "        self, hidden_states: torch.Tensor\n"
            "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        return self.candidate_logits_processor.get_top_k_tokens(\n"
            "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
            "        )",
            "    def compute_candidates(\n"
            "        self, hidden_states: torch.Tensor\n"
            "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        ids, unary = self.candidate_logits_processor.get_top_k_tokens(\n"
            "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
            "        )\n"
            '        d2t = getattr(self, "_d2t_ids", None)\n'
            "        if d2t is not None:\n"
            "            ids = d2t[ids]\n"
            "        return ids, unary",
            "qwen3_dflash2.py compute_candidates",
        )
        compile(dflash_model_text, str(DFLASH_MODEL_PATH), "exec")
        DFLASH_MODEL_PATH.write_text(dflash_model_text)


def patch_draft_quantization_config() -> None:
    s_text = SPEC_CFG_PATH.read_text()
    if MARKER not in s_text:
        digest = sha256_file(SPEC_CFG_PATH)
        if digest != SPEC_CFG_SHA256:
            raise RuntimeError(
                f"Unexpected config/speculative.py sha256: {digest} (expected {SPEC_CFG_SHA256})"
            )
        old_field = (
            "    quantization: me_quant.QuantizationMethods | str | None = None\n"
            '    """Quantization method that was used to quantize the draft model weights.\n'
            "    If `None`, we assume the model weights are not quantized. Note that it only\n"
            '    takes effect when using the draft model-based speculative method."""'
        )
        s_text = replace_once(
            s_text,
            old_field,
            old_field
            + f"\n    quantization_config: dict[str, Any] | None = None  {MARKER}\n"
            '    """Online quantization config for targeted draft model layers."""',
            "speculative.py quantization_config field",
        )
        s_text = replace_once(
            s_text,
            '            "tensor_parallel_size",\n            "quantization",\n            "moe_backend",',
            '            "tensor_parallel_size",\n            "quantization",\n            "quantization_config",\n            "moe_backend",',
            "speculative.py ignored compile factors",
        )
        compile(s_text, str(SPEC_CFG_PATH), "exec")
        SPEC_CFG_PATH.write_text(s_text)

    sc_text = SPECULATOR_CFG_PATH.read_text()
    if MARKER not in sc_text:
        digest = sha256_file(SPECULATOR_CFG_PATH)
        if digest != SPECULATOR_CFG_SHA256:
            raise RuntimeError(
                f"Unexpected speculator_config.py sha256: {digest} (expected {SPECULATOR_CFG_SHA256})"
            )
        sc_text = replace_once(
            sc_text,
            "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
            "        spec.draft_model_config = ModelConfig(",
            "        draft_hf_overrides = cls.draft_hf_overrides(spec)\n"
            f"        draft_quantization_config = None  {MARKER}\n"
            "        if spec.quantization_config is not None:\n"
            "            from vllm.config.quantization import resolve_quantization_config\n"
            "            draft_quantization_config = resolve_quantization_config(\n"
            "                spec.quantization, spec.quantization_config\n"
            "            )\n"
            "        spec.draft_model_config = ModelConfig(",
            "speculator_config.py resolve draft_quantization_config",
        )
        sc_text = replace_once(
            sc_text,
            "            quantization=spec.quantization,\n"
            "            enforce_eager=target.enforce_eager,",
            "            quantization=spec.quantization,\n"
            "            quantization_config=draft_quantization_config,\n"
            "            enforce_eager=target.enforce_eager,",
            "speculator_config.py pass quantization_config",
        )
        sc_text = replace_once(
            sc_text,
            "            config_format=target.config_format,\n        )\n\n"
            "        config_cls = _resolve_checkpoint_config_class(spec, cls)",
            "            config_format=target.config_format,\n        )\n"
            "        if (\n"
            "            draft_quantization_config is not None\n"
            "            and spec.draft_model_config.quantization is None\n"
            "        ):\n"
            '            spec.quantization = "online"\n'
            "            return cls.configure(spec)\n\n"
            "        config_cls = _resolve_checkpoint_config_class(spec, cls)",
            "speculator_config.py online quant fallback",
        )
        compile(sc_text, str(SPECULATOR_CFG_PATH), "exec")
        SPECULATOR_CFG_PATH.write_text(sc_text)


def main() -> None:
    patch_config()
    patch_model()
    patch_dflash_draft_head()
    patch_draft_quantization_config()
    print("apply_dflash2_taps.py: DFlash2 taps, FP8 draft head, and draft quant ready")


if __name__ == "__main__":
    main()
