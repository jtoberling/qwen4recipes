# install the apport exception handler if available
try:
    import apport_python_hook
except ImportError:
    pass
else:
    apport_python_hook.install()


import inspect
import sys
from functools import wraps
from PIL import Image

_SUPPORTED_QWEN4_CHAT_ARGS = {
    "conversation",
    "tools",
    "add_generation_prompt",
    "tokenize",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
    "return_dict",
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
}


def _compute_image_tokens(proc, image_sizes):
    cache = getattr(proc, "_mm_img_token_cache", None)
    if cache is None:
        cache = {}
        proc._mm_img_token_cache = cache

    merge_sq = getattr(proc.image_processor, "merge_size", 2) ** 2
    counts = []
    for sz in image_sizes:
        h, w = int(sz[0]), int(sz[1])
        key = (h, w, merge_sq)
        if key not in cache:
            out = proc.image_processor(
                images=[Image.new("RGB", (w, h), color=0)],
                return_tensors="pt",
            )
            cache[key] = int(out["image_grid_thw"][0].prod().item()) // merge_sq
        counts.append(cache[key])
    return counts


def _compute_video_tokens(proc, video_sizes):
    vp = getattr(proc, "video_processor", None)
    if vp is None:
        return []

    cache = getattr(proc, "_mm_vid_token_cache", None)
    if cache is None:
        cache = {}
        proc._mm_vid_token_cache = cache

    v_merge_sq = getattr(vp, "merge_size", 2) ** 2
    t_patch = getattr(vp, "temporal_patch_size", 2)
    counts = []
    for vsz in video_sizes:
        f, h, w = int(vsz[0]), int(vsz[1]), int(vsz[2])
        key = (f, h, w, v_merge_sq, t_patch)
        if key not in cache:
            n_frames = max(t_patch, (f // t_patch) * t_patch)
            dummy_vid = [[Image.new("RGB", (w, h), color=0) for _ in range(n_frames)]]
            out = vp(videos=dummy_vid, return_tensors="pt")
            cache[key] = int(out["video_grid_thw"][0].prod().item()) // v_merge_sq
        counts.append(cache[key])
    return counts


def _qwen4_get_num_multimodal_tokens(self, image_sizes=None, video_sizes=None, **kwargs):
    return {
        "num_image_tokens": _compute_image_tokens(self, image_sizes) if image_sizes is not None else None,
        "num_video_tokens": _compute_video_tokens(self, video_sizes) if video_sizes is not None else None,
    }


def _wrap_qwen4_apply_chat_template(cls):
    orig_fn = getattr(cls, "apply_chat_template", None)
    if orig_fn is None or getattr(orig_fn, "_qwen4_kwargs_patched", False):
        return

    try:
        sig = inspect.signature(orig_fn)
        allowed = {
            name
            for name, param in sig.parameters.items()
            if name != "self" and param.kind != inspect.Parameter.VAR_KEYWORD
        }
        if not allowed:
            allowed = set(_SUPPORTED_QWEN4_CHAT_ARGS) - {"conversation"}
    except Exception:
        allowed = set(_SUPPORTED_QWEN4_CHAT_ARGS) - {"conversation"}

    @wraps(orig_fn)
    def _wrapped_apply_chat_template(self, conversation, *args, **kwargs):
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        return orig_fn(self, conversation, *args, **filtered_kwargs)

    _wrapped_apply_chat_template._qwen4_kwargs_patched = True
    cls.apply_chat_template = _wrapped_apply_chat_template


def _patch_loaded_qwen4_classes():
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        tok_cls = getattr(mod, "Qwen4Tokenizer", None)
        if isinstance(tok_cls, type):
            _wrap_qwen4_apply_chat_template(tok_cls)
        proc_cls = getattr(mod, "Qwen4VLProcessor", None)
        if isinstance(proc_cls, type) and not hasattr(proc_cls, "_get_num_multimodal_tokens"):
            proc_cls._get_num_multimodal_tokens = _qwen4_get_num_multimodal_tokens


def _attach_if_qwen4(obj):
    _patch_loaded_qwen4_classes()
    if obj is None:
        return obj
    cls = obj if isinstance(obj, type) else type(obj)
    if cls.__name__ == "Qwen4Tokenizer":
        _wrap_qwen4_apply_chat_template(cls)
    if cls.__name__ == "Qwen4VLProcessor" and not hasattr(cls, "_get_num_multimodal_tokens"):
        cls._get_num_multimodal_tokens = _qwen4_get_num_multimodal_tokens
    return obj


def _normalize_qwen4_cfg(cfg):
    if cfg is None:
        return cfg
    if getattr(cfg, "model_type", None) == "qwen4_moe":
        cfg.model_type = "qwen4_exp"
        cfg.architectures = ["Qwen4ExpForConditionalGeneration"]
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        text_cfg.model_type = "qwen4_exp_text"
    vision_cfg = getattr(cfg, "vision_config", None)
    if vision_cfg is not None:
        vision_cfg.model_type = "qwen4_exp"
    return cfg


def _make_from_pretrained_wrapper(orig_fn):
    @wraps(orig_fn)
    def _wrapped_from_pretrained(cls, *args, **kwargs):
        inst = orig_fn(cls, *args, **kwargs)
        return _attach_if_qwen4(inst)

    _wrapped_from_pretrained._qwen4_patched = True
    return _wrapped_from_pretrained


def _install_hooks():
    try:
        from transformers import AutoProcessor, AutoTokenizer
        import transformers.dynamic_module_utils as dmu
        from transformers.processing_utils import ProcessorMixin
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except Exception:
        AutoProcessor = None
        AutoTokenizer = None
        dmu = None
        ProcessorMixin = None
        PreTrainedTokenizerBase = None

    try:
        from transformers.configuration_utils import PretrainedConfig
    except Exception:
        PretrainedConfig = None

    if PretrainedConfig is not None:
        orig_cfg = PretrainedConfig.from_pretrained.__func__
        if not getattr(orig_cfg, "_qwen4_cfg_patched", False):
            @wraps(orig_cfg)
            def _wrapped_cfg(cls, *args, **kwargs):
                cfg = orig_cfg(cls, *args, **kwargs)
                return _normalize_qwen4_cfg(cfg)
            _wrapped_cfg._qwen4_cfg_patched = True
            PretrainedConfig.from_pretrained = classmethod(_wrapped_cfg)

    if dmu is not None:
        orig_get_cls = dmu.get_class_from_dynamic_module
        if not getattr(orig_get_cls, "_qwen4_patched", False):
            @wraps(orig_get_cls)
            def _wrapped_get_cls(*args, **kwargs):
                cls = orig_get_cls(*args, **kwargs)
                return _attach_if_qwen4(cls)
            _wrapped_get_cls._qwen4_patched = True
            dmu.get_class_from_dynamic_module = _wrapped_get_cls

    for target_cls in (PreTrainedTokenizerBase, AutoTokenizer, ProcessorMixin, AutoProcessor):
        if target_cls is None:
            continue
        orig_from_pretrained = target_cls.from_pretrained.__func__
        if getattr(orig_from_pretrained, "_qwen4_patched", False):
            continue
        target_cls.from_pretrained = classmethod(_make_from_pretrained_wrapper(orig_from_pretrained))

    _patch_loaded_qwen4_classes()


_install_hooks()