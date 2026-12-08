"""Model-agnostic backbone registry, LoRA resolver, GGUF loader hook & tiny CPU backbone.

Supports:
- Qwen/Qwen3.5-9B & baselabs/elephant-1 (`qwen3_5`)
- google/gemma-4-12B-it (`gemma4_unified`)
- google/gemma-4-26B-A4B-it & baselabs/groundhog-1 (`gemma4` MoE: freezes router, routed
  experts, vision encoder, norms, embeddings; adapts attention + shared projections; sets
  `experts_implementation="grouped_mm"` on torch >= 2.9!)
- google/gemma-4-31B-it & baselabs/bison-1 (`gemma4` dense)
- tiny-synthetic (`synthetic`) pure-PyTorch CPU backbone for fast deterministic tests

Pure-Python registry/inspection utilities import cleanly without PyTorch installed.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import string
import struct
from typing import Any, Iterable, Sequence

import numpy as np

from openchoice.integrity import content_hash, sha256_file
from openchoice.native import native_answer_ids, render_decision_prompt


@dataclass(frozen=True)
class BackboneSpec:
    """Declarative specification for an OpenChoice v2 training/serving backbone."""

    model_id: str
    family: str
    is_moe: bool = False
    default_mask_mode: str = "causal"
    supports_thinking_flag: bool = False
    preserve_final_logit_softcapping: bool = False
    vision_prefixes: tuple[str, ...] = ()
    default_lora_rank: int = 16
    default_lora_alpha: int = 32
    max_context_tokens: int = 16384
    aliases: tuple[str, ...] = ()
    notes: str = ""


BACKBONE_REGISTRY: dict[str, BackboneSpec] = {
    "Qwen/Qwen3.5-9B": BackboneSpec(
        model_id="Qwen/Qwen3.5-9B",
        family="qwen3_5",
        is_moe=False,
        default_mask_mode="causal",
        supports_thinking_flag=True,
        preserve_final_logit_softcapping=False,
        vision_prefixes=("model.visual.",),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=16384,
        aliases=("qwen3.5-9b", "qwen3_5_9b", "openchoice-9b"),
        notes="Hybrid full/linear attention Qwen3.5-9B base.",
    ),
    "baselabs/elephant-1": BackboneSpec(
        model_id="baselabs/elephant-1",
        family="qwen3_5",
        is_moe=False,
        default_mask_mode="causal",
        supports_thinking_flag=True,
        preserve_final_logit_softcapping=False,
        vision_prefixes=("model.visual.",),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=16384,
        aliases=("elephant-1", "elephant"),
        notes="Base Labs Qwen3.5-9B decision checkpoint (MIT/Apache-2.0).",
    ),
    "google/gemma-4-12B-it": BackboneSpec(
        model_id="google/gemma-4-12B-it",
        family="gemma4_unified",
        is_moe=False,
        default_mask_mode="suffix_nc",
        supports_thinking_flag=False,
        preserve_final_logit_softcapping=True,
        vision_prefixes=("model.vision_tower.", "model.multi_modal_projector."),
        default_lora_rank=32,
        default_lora_alpha=64,
        max_context_tokens=32768,
        aliases=("gemma-4-12b", "gemma-4-12b-it", "gemma4-12b"),
        notes="Gemma-4-12B unified dense multimodal backbone.",
    ),
    "google/gemma-4-26B-A4B-it": BackboneSpec(
        model_id="google/gemma-4-26B-A4B-it",
        family="gemma4",
        is_moe=True,
        default_mask_mode="suffix_nc",
        supports_thinking_flag=False,
        preserve_final_logit_softcapping=True,
        vision_prefixes=("model.vision_tower.", "model.multi_modal_projector."),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=32768,
        aliases=("gemma-4-26b-a4b", "gemma-4-26b-a4b-it", "gemma4-26b-a4b"),
        notes="Gemma-4-26B-A4B MoE; freeze router/routed experts/vision/norms/embeddings.",
    ),
    "baselabs/groundhog-1": BackboneSpec(
        model_id="baselabs/groundhog-1",
        family="gemma4",
        is_moe=True,
        default_mask_mode="block_nc",
        supports_thinking_flag=False,
        preserve_final_logit_softcapping=True,
        vision_prefixes=("model.vision_tower.", "model.multi_modal_projector."),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=32768,
        aliases=("groundhog-1", "groundhog"),
        notes="Base Labs Gemma-4-26B-A4B MoE decision checkpoint (block_nc full-attention).",
    ),
    "google/gemma-4-31B-it": BackboneSpec(
        model_id="google/gemma-4-31B-it",
        family="gemma4",
        is_moe=False,
        default_mask_mode="suffix_nc",
        supports_thinking_flag=False,
        preserve_final_logit_softcapping=True,
        vision_prefixes=("model.vision_tower.", "model.multi_modal_projector."),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=32768,
        aliases=("gemma-4-31b", "gemma-4-31b-it", "gemma4-31b"),
        notes="Gemma-4-31B dense backbone.",
    ),
    "baselabs/bison-1": BackboneSpec(
        model_id="baselabs/bison-1",
        family="gemma4",
        is_moe=False,
        default_mask_mode="block_nc",
        supports_thinking_flag=False,
        preserve_final_logit_softcapping=True,
        vision_prefixes=("model.vision_tower.", "model.multi_modal_projector."),
        default_lora_rank=16,
        default_lora_alpha=32,
        max_context_tokens=32768,
        aliases=("bison-1", "bison"),
        notes="Base Labs Gemma-4-31B dense decision teacher/checkpoint.",
    ),
    "tiny-synthetic": BackboneSpec(
        model_id="tiny-synthetic",
        family="synthetic",
        is_moe=False,
        default_mask_mode="suffix_nc",
        supports_thinking_flag=True,
        preserve_final_logit_softcapping=True,
        vision_prefixes=(),
        default_lora_rank=4,
        default_lora_alpha=8,
        max_context_tokens=2048,
        aliases=("tiny", "synthetic", "tiny-cpu"),
        notes="Tiny pure-PyTorch synthetic decision backbone for offline CPU verification.",
    ),
}

_ALIAS_INDEX: dict[str, str] = {}
for _model_id, _spec in BACKBONE_REGISTRY.items():
    _ALIAS_INDEX[_model_id.lower()] = _model_id
    for _alias in _spec.aliases:
        _ALIAS_INDEX[_alias.lower()] = _model_id


def resolve_backbone_spec(model_id_or_alias: str) -> BackboneSpec:
    """Resolve a backbone HF model ID or short alias to its BackboneSpec."""
    key = model_id_or_alias.strip().lower()
    if key in _ALIAS_INDEX:
        return BACKBONE_REGISTRY[_ALIAS_INDEX[key]]
    raise ValueError(
        f"Unknown backbone {model_id_or_alias!r}; supported backbones: {sorted(BACKBONE_REGISTRY)}"
    )


def list_supported_backbones() -> list[str]:
    return sorted(BACKBONE_REGISTRY)


_FROZEN_SEGMENTS_ALL = (
    "visual",
    "vision_tower",
    "vision_model",
    "multi_modal_projector",
    "mm_projector",
    "audio_tower",
    "embed_tokens",
    "token_embd",
    "lm_head",
    "norm",
    "layernorm",
    "rmsnorm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)

_FROZEN_SEGMENTS_MOE = (
    "router",
    "experts",
    "routed_experts",
    "switch_mlp",
    "ffn_gate_up_exps",
    "ffn_down_exps",
    "gate_network",
)

_ATTN_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
_QWEN_LINEAR_PROJS = ("in_proj_qkv", "in_proj_z", "out_proj")
_MLP_PROJS = ("gate_proj", "up_proj", "down_proj")


def _extract_module_names(module_or_names: Any) -> list[str]:
    if isinstance(module_or_names, (list, tuple, set)):
        return [str(n) for n in module_or_names]
    if hasattr(module_or_names, "named_modules"):
        # Include leaf linear-like modules (works for nn.Linear & LoRALinear).
        names: list[str] = []
        for name, mod in module_or_names.named_modules():
            if not name:
                continue
            cls_name = mod.__class__.__name__.lower()
            has_weight = hasattr(mod, "weight") and getattr(mod, "weight") is not None
            is_linear = "linear" in cls_name or "conv1d" in cls_name
            if is_linear or (has_weight and len(list(mod.children())) == 0):
                names.append(name)
        return names
    return [str(n) for n in module_or_names]


def resolve_lora_target_modules(
    module_or_names: Any,
    spec_or_id: BackboneSpec | str,
    *,
    full_attention_only: bool = False,
    full_attention_layers: Sequence[int] | None = None,
) -> list[str]:
    """Resolve exact LoRA target module names for a backbone family.

    When ``full_attention_only=True``, restricts targets to layers whose
    ``config.layer_types[i] == "full_attention"`` (or explicit ``full_attention_layers``),
    skipping already-causal GatedDeltaNet/SWA layers for ~2.5-3x faster Path A
    mask-adaptation training.

    For Gemma-4 MoE (`gemma-4-26B-A4B-it` / `groundhog-1`), strictly freezes:
      - router (`router`, `.gate` router projections),
      - routed experts (`experts`, `switch_mlp`, `ffn_gate_up_exps`, ...),
      - vision encoder & multimodal projector,
      - all norms & embeddings / lm_head,
    and adapts ONLY attention projections (`self_attn.{q,k,v,o}_proj`) and shared
    projections (`shared_expert*` / dense `mlp.{gate,up,down}_proj` outside routed experts).
    """
    spec = spec_or_id if isinstance(spec_or_id, BackboneSpec) else resolve_backbone_spec(spec_or_id)
    names = _extract_module_names(module_or_names)
    allowed_layers: set[int] | None = None
    if full_attention_only:
        if full_attention_layers is not None:
            allowed_layers = {int(i) for i in full_attention_layers}
        else:
            cfg = getattr(module_or_names, "config", None)
            if cfg is not None and hasattr(cfg, "get_text_config"):
                cfg = cfg.get_text_config()
            lt = getattr(cfg, "layer_types", None)
            if isinstance(lt, (list, tuple)) and lt:
                allowed_layers = {i for i, kind in enumerate(lt) if str(kind) == "full_attention"}
    targets: list[str] = []

    for name in names:
        parts = [p.lower() for p in name.split(".")]
        leaf = parts[-1]
        if any(seg in parts for seg in _FROZEN_SEGMENTS_ALL):
            continue
        if any("norm" in p or "embed" in p for p in parts):
            continue
        if leaf in {"lora_a", "lora_b"}:
            continue
        if allowed_layers is not None and "layers" in parts:
            li = parts.index("layers")
            if li + 1 < len(parts) and parts[li + 1].isdigit():
                if int(parts[li + 1]) not in allowed_layers:
                    continue

        if spec.family == "qwen3_5":
            parent = parts[-2] if len(parts) >= 2 else ""
            if parent == "self_attn" and leaf in _ATTN_PROJS:
                targets.append(name)
            elif parent == "linear_attn" and leaf in _QWEN_LINEAR_PROJS:
                targets.append(name)
            elif parent == "mlp" and leaf in _MLP_PROJS:
                targets.append(name)
        elif spec.family == "gemma4" and spec.is_moe:
            # Strict Gemma-4 MoE exclusion: never touch router or routed experts.
            if any(seg in parts for seg in _FROZEN_SEGMENTS_MOE):
                continue
            if leaf == "gate":
                continue
            parent = parts[-2] if len(parts) >= 2 else ""
            if parent == "self_attn" and leaf in _ATTN_PROJS:
                targets.append(name)
            elif (
                parent in {"shared_expert", "shared_experts", "shared_mlp", "mlp"}
                and leaf in _MLP_PROJS
            ):
                targets.append(name)
        elif spec.family in {"gemma4", "gemma4_unified", "synthetic"}:
            parent = parts[-2] if len(parts) >= 2 else ""
            if parent == "self_attn" and leaf in _ATTN_PROJS:
                targets.append(name)
            elif parent in {"mlp", "shared_mlp", "shared_expert"} and leaf in _MLP_PROJS:
                targets.append(name)
        else:
            raise ValueError(f"Unsupported backbone family: {spec.family!r}")

    return sorted(dict.fromkeys(targets))


def parse_torch_version(version_str: str) -> tuple[int, int]:
    """Parse major.minor from a PyTorch version string such as '2.9.1+cu128'."""
    match = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def build_hf_load_kwargs(
    spec_or_id: BackboneSpec | str,
    *,
    torch_version: str | None = None,
    dtype: Any = "bfloat16",
    revision: str | None = None,
) -> dict[str, Any]:
    """Build HuggingFace `from_pretrained` kwargs with Gemma-4 MoE grouped_mm support."""
    spec = spec_or_id if isinstance(spec_or_id, BackboneSpec) else resolve_backbone_spec(spec_or_id)
    if torch_version is None:
        try:
            import torch
            torch_version = torch.__version__
        except Exception:
            torch_version = "0.0"

    kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "dtype": dtype,
    }
    if revision is not None:
        kwargs["revision"] = revision
    if spec.family == "gemma4" and spec.is_moe and parse_torch_version(torch_version) >= (2, 9):
        kwargs["experts_implementation"] = "grouped_mm"
    return kwargs


def supports_enable_thinking(processor_or_tokenizer: Any) -> bool:
    """Safely detect whether `apply_chat_template` accepts `enable_thinking=False`."""
    fn = getattr(processor_or_tokenizer, "apply_chat_template", None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
        if "enable_thinking" in sig.parameters:
            return True
    except (TypeError, ValueError):
        pass

    template = getattr(processor_or_tokenizer, "chat_template", None)
    if template is None and hasattr(processor_or_tokenizer, "tokenizer"):
        template = getattr(processor_or_tokenizer.tokenizer, "chat_template", None)
    if isinstance(template, str) and "enable_thinking" in template:
        return True
    if isinstance(template, dict):
        if any(isinstance(v, str) and "enable_thinking" in v for v in template.values()):
            return True
    return False


def apply_chat_template_safe(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Invoke `apply_chat_template`, passing `enable_thinking` only when supported."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if supports_enable_thinking(processor):
        kwargs["enable_thinking"] = enable_thinking
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return processor.apply_chat_template(messages, **kwargs)


def apply_final_logit_softcapping(logits: Any, softcap: float | None) -> Any:
    """Preserve Gemma final_logit_softcapping: softcap * tanh(logits / softcap) in FP32."""
    import torch

    z = logits.float()
    if softcap is None or float(softcap) <= 0.0:
        return z
    cap = float(softcap)
    return cap * torch.tanh(z / cap)


def extract_final_logit_softcapping(config: Any) -> float | None:
    """Extract `final_logit_softcapping` from a HuggingFace or nested text_config object."""
    for obj in (config, getattr(config, "text_config", None)):
        if obj is None:
            continue
        val = obj.get("final_logit_softcapping") if isinstance(obj, dict) else getattr(obj, "final_logit_softcapping", None)
        if val is not None and float(val) > 0.0:
            return float(val)
    return None


# ---------------------------------------------------------------------------
# Optional dequantized-Q4 GGUF frozen base loader hook (Gate E2)
# ---------------------------------------------------------------------------

_GGUF_MAGIC = b"GGUF"
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q4_0 = 2
_GGML_TYPE_Q8_0 = 8
_GGML_TYPE_BF16 = 30

_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_gguf_string(buf: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, offset)
    offset += 8
    raw = buf[offset:offset + length]
    return raw.decode("utf-8"), offset + length


def _read_gguf_value(buf: bytes, offset: int, value_type: int) -> tuple[Any, int]:
    if value_type == 8:  # STRING
        return _read_gguf_string(buf, offset)
    if value_type == 9:  # ARRAY
        elem_type, count = struct.unpack_from("<IQ", buf, offset)
        offset += 12
        out = []
        for _ in range(count):
            val, offset = _read_gguf_value(buf, offset, elem_type)
            out.append(val)
        return out, offset
    if value_type not in _GGUF_SCALAR_FMTS:
        raise ValueError(f"Unsupported GGUF metadata value type: {value_type}")
    fmt, size = _GGUF_SCALAR_FMTS[value_type]
    (val,) = struct.unpack_from(fmt, buf, offset)
    return val, offset + size


def _dequantize_q4_0(raw: bytes, num_elements: int) -> np.ndarray:
    if num_elements % 32 != 0:
        raise ValueError(f"Q4_0 tensor length {num_elements} must be divisible by 32")
    n_blocks = num_elements // 32
    expected_bytes = n_blocks * 18
    if len(raw) < expected_bytes:
        raise ValueError(f"Truncated Q4_0 tensor buffer ({len(raw)} < {expected_bytes})")
    blocks = np.frombuffer(raw[:expected_bytes], dtype=np.uint8).reshape(n_blocks, 18)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # (n_blocks, 1)
    qs = blocks[:, 2:]  # (n_blocks, 16)
    low = (qs & 0x0F).astype(np.int8) - 8
    high = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    # Standard ggml Q4_0 layout: first 16 values are low nibbles, next 16 are high nibbles.
    values = np.concatenate([low, high], axis=1).astype(np.float32) * scales
    return values.reshape(-1)


def _dequantize_q8_0(raw: bytes, num_elements: int) -> np.ndarray:
    if num_elements % 32 != 0:
        raise ValueError(f"Q8_0 tensor length {num_elements} must be divisible by 32")
    n_blocks = num_elements // 32
    expected_bytes = n_blocks * 34
    if len(raw) < expected_bytes:
        raise ValueError(f"Truncated Q8_0 tensor buffer ({len(raw)} < {expected_bytes})")
    blocks = np.frombuffer(raw[:expected_bytes], dtype=np.uint8).reshape(n_blocks, 34)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (qs * scales).reshape(-1)


def _dequantize_ggml_tensor(raw: bytes, ggml_type: int, shape: tuple[int, ...]) -> np.ndarray:
    numel = int(math.prod(shape))
    if ggml_type == _GGML_TYPE_F32:
        arr = np.frombuffer(raw[: numel * 4], dtype=np.float32).copy()
    elif ggml_type == _GGML_TYPE_F16:
        arr = np.frombuffer(raw[: numel * 2], dtype=np.float16).astype(np.float32)
    elif ggml_type == _GGML_TYPE_BF16:
        u16 = np.frombuffer(raw[: numel * 2], dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).copy()
    elif ggml_type == _GGML_TYPE_Q4_0:
        arr = _dequantize_q4_0(raw, numel)
    elif ggml_type == _GGML_TYPE_Q8_0:
        arr = _dequantize_q8_0(raw, numel)
    else:
        raise ValueError(
            f"Unsupported GGML quant type {ggml_type}; supported built-in types are "
            "F32(0), F16(1), Q4_0(2), Q8_0(8), BF16(30)"
        )
    # GGUF stores dimensions in reverse (innermost first); convert to row-major PyTorch shape.
    return arr.reshape(tuple(reversed(shape)))


def load_dequantized_gguf_state_dict(
    gguf_path: str | Path,
    *,
    tensor_filter: Iterable[str] | None = None,
    dtype: str = "float32",
    as_torch: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and dequantize GGUF tensors into a frozen base state dict (Gate E2 hook).

    Supports F32, F16, BF16, Q4_0, and Q8_0 directly without external dependencies.
    Returns `(state_dict, metadata)` where `state_dict` maps tensor names to frozen
    PyTorch tensors (when `as_torch=True`) or NumPy arrays.
    """
    path = Path(gguf_path)
    buf = path.read_bytes()
    if len(buf) < 24 or buf[:4] != _GGUF_MAGIC:
        raise ValueError(f"{path} is not a valid GGUF file (bad magic)")

    version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
    if version not in {2, 3}:
        raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")

    offset = 24
    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key, offset = _read_gguf_string(buf, offset)
        (value_type,) = struct.unpack_from("<I", buf, offset)
        offset += 4
        value, offset = _read_gguf_value(buf, offset, value_type)
        metadata[key] = value

    alignment = int(metadata.get("general.alignment", 32))
    tensor_infos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        name, offset = _read_gguf_string(buf, offset)
        (n_dims,) = struct.unpack_from("<I", buf, offset)
        offset += 4
        dims = tuple(struct.unpack_from(f"<{n_dims}Q", buf, offset))
        offset += 8 * n_dims
        ggml_type, rel_offset = struct.unpack_from("<IQ", buf, offset)
        offset += 12
        tensor_infos.append((name, dims, ggml_type, rel_offset))

    data_start = ((offset + alignment - 1) // alignment) * alignment
    allowed = set(tensor_filter) if tensor_filter is not None else None

    torch_mod = None
    target_torch_dtype = None
    if as_torch:
        import torch as torch_mod
        dtype_map = {
            "float32": torch_mod.float32,
            "fp32": torch_mod.float32,
            "float16": torch_mod.float16,
            "fp16": torch_mod.float16,
            "bfloat16": torch_mod.bfloat16,
            "bf16": torch_mod.bfloat16,
        }
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported target dtype: {dtype!r}")
        target_torch_dtype = dtype_map[dtype]

    state_dict: dict[str, Any] = {}
    for idx, (name, dims, ggml_type, rel_offset) in enumerate(tensor_infos):
        if allowed is not None and name not in allowed:
            continue
        start = data_start + rel_offset
        end = data_start + tensor_infos[idx + 1][3] if idx + 1 < len(tensor_infos) else len(buf)
        arr = _dequantize_ggml_tensor(buf[start:end], ggml_type, dims)
        if as_torch and torch_mod is not None:
            t = torch_mod.from_numpy(arr.copy()).to(dtype=target_torch_dtype)
            t.requires_grad_(False)
            state_dict[name] = t
        else:
            state_dict[name] = arr
    return state_dict, metadata


# ---------------------------------------------------------------------------
# Tiny synthetic PyTorch backbone + tokenizer/processor for fast CPU tests
# ---------------------------------------------------------------------------

class TinyTokenizer:
    """Deterministic compact tokenizer guaranteeing distinct single-token A..Z, a..z, Yes, No."""

    def __init__(self) -> None:
        self._id_to_token: list[str] = ["<pad>", "<bos>", "<user>", "<assistant>"]
        # Reserve single-token IDs for all ASCII bytes (0..127) plus Yes / No words.
        self._special_words = ["Yes", "No"]
        self._id_to_token.extend(self._special_words)
        self._id_to_token.extend(chr(b) for b in range(128))
        self._token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self._id_to_token)}

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._token_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [self._token_to_id["<bos>"]] if add_special_tokens else []
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("Yes", i) and (i + 3 == n or not text[i + 3].isalnum()):
                ids.append(self._token_to_id["Yes"])
                i += 3
                continue
            if text.startswith("No", i) and (i + 2 == n or not text[i + 2].isalnum()):
                ids.append(self._token_to_id["No"])
                i += 2
                continue
            ch = text[i]
            code = ord(ch)
            if code < 128:
                ids.append(self._token_to_id[ch])
            else:
                # Deterministic byte folding for non-ASCII characters.
                for b in ch.encode("utf-8"):
                    ids.append(self._token_to_id[chr(b & 0x7F)])
            i += 1
        return ids

    def save_pretrained(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tiny_tokenizer.json").write_text(
            json.dumps({"vocab": self._token_to_id}, indent=2) + "\n"
        )


class TinyProcessor:
    """Minimal processor matching openchoice.native.render_decision_prompt contract."""

    def __init__(self) -> None:
        self.tokenizer = TinyTokenizer()
        self.chat_template = "tiny-decision-chat-template enable_thinking"

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "".join(c["text"] for c in content if c.get("type") == "text")
            else:
                text = str(content)
            parts.append(f"[{msg.get('role', 'user')}]\n{text}\n")
        if add_generation_prompt:
            parts.append("[assistant]\n")
        return "".join(parts)

    def __call__(
        self,
        *,
        text: list[str],
        images: Any = None,
        return_tensors: str = "pt",
        truncation: bool = False,
    ) -> dict[str, Any]:
        encoded = [self.tokenizer.encode(t, add_special_tokens=False) for t in text]
        max_len = max(len(seq) for seq in encoded)
        padded = [seq + [0] * (max_len - len(seq)) for seq in encoded]
        if return_tensors == "pt":
            import torch
            return {"input_ids": torch.tensor(padded, dtype=torch.long)}
        return {"input_ids": padded}

    def save_pretrained(self, path: str | Path) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(out)
        (out / "processor_config.json").write_text(
            json.dumps({"processor_class": "TinyProcessor", "chat_template": self.chat_template}, indent=2) + "\n"
        )


def _build_tiny_torch_classes():
    import torch
    from torch import nn
    from torch.nn import functional as F
    from decision_training.masks import build_attention_mask

    class LoRALinear(nn.Module):
        """Frozen base linear projection with trainable rank-r LoRA A/B matrices."""

        def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.rank = rank
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(rank) if rank > 0 else 0.0
            self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
            nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(max(1, in_features)))
            if rank > 0:
                self.lora_a = nn.Parameter(torch.empty(rank, in_features), requires_grad=True)
                self.lora_b = nn.Parameter(torch.zeros(out_features, rank), requires_grad=True)
                nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            else:
                self.register_parameter("lora_a", None)
                self.register_parameter("lora_b", None)
            self.adapter_enabled = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base = F.linear(x, self.weight)
            if self.adapter_enabled and self.lora_a is not None and self.lora_b is not None:
                delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
                return base + delta
            return base

        def merged_weight_fp32(self) -> torch.Tensor:
            w = self.weight.detach().float()
            if self.lora_a is not None and self.lora_b is not None:
                w = w + (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scaling
            return w

    class TinySelfAttn(nn.Module):
        def __init__(self, d_model: int, n_heads: int, rank: int, alpha: float) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.q_proj = LoRALinear(d_model, d_model, rank=rank, alpha=alpha)
            self.k_proj = LoRALinear(d_model, d_model, rank=rank, alpha=alpha)
            self.v_proj = LoRALinear(d_model, d_model, rank=rank, alpha=alpha)
            self.o_proj = LoRALinear(d_model, d_model, rank=rank, alpha=alpha)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            bsz, seq_len, d_model = x.shape
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
            return self.o_proj(out)

    class TinyMLP(nn.Module):
        def __init__(self, d_model: int, d_ff: int, rank: int, alpha: float) -> None:
            super().__init__()
            self.gate_proj = LoRALinear(d_model, d_ff, rank=rank, alpha=alpha)
            self.up_proj = LoRALinear(d_model, d_ff, rank=rank, alpha=alpha)
            self.down_proj = LoRALinear(d_ff, d_model, rank=rank, alpha=alpha)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class TinyLayer(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, rank: int, alpha: float, is_sliding: bool) -> None:
            super().__init__()
            self.is_sliding = is_sliding
            self.input_layernorm = nn.LayerNorm(d_model)
            self.post_attention_layernorm = nn.LayerNorm(d_model)
            for p in self.input_layernorm.parameters():
                p.requires_grad_(False)
            for p in self.post_attention_layernorm.parameters():
                p.requires_grad_(False)
            self.self_attn = TinySelfAttn(d_model, n_heads, rank, alpha)
            self.mlp = TinyMLP(d_model, d_ff, rank, alpha)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x), attn_mask)
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class TinyDecisionBackbone(nn.Module):
        """Tiny 2-layer hybrid sliding/full-attention backbone for offline CPU training tests."""

        def __init__(
            self,
            *,
            vocab_size: int = 134,
            d_model: int = 32,
            n_heads: int = 4,
            d_ff: int = 64,
            lora_rank: int = 4,
            lora_alpha: float = 8.0,
            final_logit_softcapping: float | None = 30.0,
            seed: int = 42,
        ) -> None:
            super().__init__()
            gen_state = torch.get_rng_state()
            torch.manual_seed(seed)
            try:
                self.vocab_size = vocab_size
                self.d_model = d_model
                self.lora_rank = lora_rank
                self.lora_alpha = float(lora_alpha)
                self.final_logit_softcapping = final_logit_softcapping
                self.embed_tokens = nn.Embedding(vocab_size, d_model)
                self.embed_tokens.weight.requires_grad_(False)
                # 3-layer hybrid schedule (full -> sliding -> full) matching Gemma-4 so
                # block_nc bidirectional prefix context propagates into downstream suffix readout.
                self.layers = nn.ModuleList([
                    TinyLayer(d_model, n_heads, d_ff, lora_rank, lora_alpha, is_sliding=False),
                    TinyLayer(d_model, n_heads, d_ff, lora_rank, lora_alpha, is_sliding=True),
                    TinyLayer(d_model, n_heads, d_ff, lora_rank, lora_alpha, is_sliding=False),
                ])
                self.norm = nn.LayerNorm(d_model)
                for p in self.norm.parameters():
                    p.requires_grad_(False)
                self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
                self.lm_head.weight.requires_grad_(False)
            finally:
                torch.set_rng_state(gen_state)

        def set_adapters_enabled(self, enabled: bool) -> None:
            for mod in self.modules():
                if isinstance(mod, LoRALinear):
                    mod.adapter_enabled = enabled

        @contextmanager
        def disable_adapters(self):
            prev = []
            for mod in self.modules():
                if isinstance(mod, LoRALinear):
                    prev.append((mod, mod.adapter_enabled))
                    mod.adapter_enabled = False
            try:
                yield
            finally:
                for mod, state in prev:
                    mod.adapter_enabled = state

        def adapter_state_dict(self) -> dict[str, torch.Tensor]:
            return {
                name: param.detach().cpu().clone()
                for name, param in self.named_parameters()
                if param.requires_grad
            }

        def load_adapter_state_dict(self, state: dict[str, torch.Tensor]) -> None:
            params = dict(self.named_parameters())
            for name, tensor in state.items():
                if name not in params:
                    raise KeyError(f"Unknown adapter parameter: {name}")
                with torch.no_grad():
                    params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))

        def merged_state_dict_fp32(self) -> dict[str, torch.Tensor]:
            merged: dict[str, torch.Tensor] = {}
            for name, mod in self.named_modules():
                if isinstance(mod, LoRALinear):
                    merged[f"{name}.weight"] = mod.merged_weight_fp32().cpu()
            merged["embed_tokens.weight"] = self.embed_tokens.weight.detach().float().cpu()
            merged["lm_head.weight"] = self.lm_head.weight.detach().float().cpu()
            return merged

        def forward_hidden(
            self,
            input_ids: torch.Tensor,
            *,
            mask_mode: str = "causal",
            prefix_len: int | None = None,
        ) -> torch.Tensor:
            seq_len = input_ids.shape[1]
            p_len = seq_len if prefix_len is None else prefix_len
            x = self.embed_tokens(input_ids)
            for layer in self.layers:
                attn_mask = build_attention_mask(
                    mask_mode,
                    p_len,
                    seq_len,
                    layer_is_sliding=layer.is_sliding,
                    as_additive=True,
                    dtype=x.dtype,
                    device=x.device,
                )
                x = layer(x, attn_mask)
            return self.norm(x)

        def forward_answer_logits(
            self,
            input_ids: torch.Tensor,
            answer_ids: Sequence[int],
            *,
            mask_mode: str = "causal",
            prefix_len: int | None = None,
        ) -> torch.Tensor:
            hidden = self.forward_hidden(input_ids, mask_mode=mask_mode, prefix_len=prefix_len)
            last_state = hidden[0, -1]
            raw = F.linear(last_state, self.lm_head.weight[list(answer_ids)]).float()
            return apply_final_logit_softcapping(raw, self.final_logit_softcapping)

    class TinyDecisionModel(nn.Module):
        """End-to-end CPU-trainable synthetic DecisionModel supporting v2 masks and losses."""

        def __init__(self, config: dict[str, Any], device: str | torch.device = "cpu") -> None:
            super().__init__()
            self.config = dict(config)
            self.device = torch.device(device)
            self.processor = TinyProcessor()
            self.backbone = TinyDecisionBackbone(
                vocab_size=self.processor.tokenizer.vocab_size,
                d_model=int(config.get("d_model", 32)),
                n_heads=int(config.get("n_heads", 4)),
                d_ff=int(config.get("d_ff", 64)),
                lora_rank=int(config.get("lora_rank", 4)),
                lora_alpha=float(config.get("lora_alpha", 8.0)),
                final_logit_softcapping=config.get("final_logit_softcapping", 30.0),
                seed=int(config.get("seed", 42)),
            ).to(self.device)
            self.mask_mode = str(config.get("mask_mode", "causal"))
            self.score_mode = str(config.get("score_mode", "categorical"))
            self.heads = nn.ModuleDict()

        def _prefix_length(self, rendered: str) -> int:
            marker = "\nQuestion: "
            if marker not in rendered:
                return len(self.processor.tokenizer.encode(rendered, add_special_tokens=False))
            prefix_text = rendered[: rendered.index(marker) + 1]
            return len(self.processor.tokenizer.encode(prefix_text, add_special_tokens=False))

        def _encode_prompt(self, row: dict[str, Any], candidates: list[str], aliases: bool) -> tuple[torch.Tensor, str, int, int]:
            rendered, _ = render_decision_prompt(self.processor, row, candidates, aliases)
            encoded = self.processor(text=[rendered], return_tensors="pt", truncation=False)
            input_ids = encoded["input_ids"].to(self.device)
            total_len = int(input_ids.shape[1])
            prefix_len = min(self._prefix_length(rendered), total_len)
            return input_ids, rendered, total_len, prefix_len

        def forward_logits(
            self,
            row: dict[str, Any],
            *,
            mask_mode: str | None = None,
            score_mode: str | None = None,
        ) -> tuple[torch.Tensor, int]:
            primitive = row["primitive"]
            eff_mask = mask_mode or self.mask_mode
            eff_score = score_mode or self.score_mode
            options = [opt["text"] for opt in row.get("options", [])]

            if primitive == "choice" or (primitive == "score" and eff_score == "categorical"):
                input_ids, rendered, total_len, prefix_len = self._encode_prompt(row, options, True)
                aliases = list(string.ascii_uppercase[: len(options)])
                ans_ids = native_answer_ids(self.processor.tokenizer, rendered, aliases)
                logits = self.backbone.forward_answer_logits(
                    input_ids, ans_ids, mask_mode=eff_mask, prefix_len=prefix_len
                )
                return logits, total_len

            if primitive == "score":
                diffs = []
                tokens = 0
                for opt in options:
                    input_ids, rendered, total_len, prefix_len = self._encode_prompt(row, [opt], False)
                    ans_ids = native_answer_ids(self.processor.tokenizer, rendered, ["Yes", "No"])
                    yn = self.backbone.forward_answer_logits(
                        input_ids, ans_ids, mask_mode=eff_mask, prefix_len=prefix_len
                    )
                    diffs.append(yn[0] - yn[1])
                    tokens += total_len
                return torch.stack(diffs), tokens

            input_ids, rendered, total_len, prefix_len = self._encode_prompt(row, [], False)
            ans_ids = native_answer_ids(self.processor.tokenizer, rendered, ["Yes", "No"])
            yn = self.backbone.forward_answer_logits(
                input_ids, ans_ids, mask_mode=eff_mask, prefix_len=prefix_len
            )
            return yn[0] - yn[1], total_len

        def forward(
            self,
            row: dict[str, Any],
            asset_root: Any = None,
            *,
            mask_mode: str | None = None,
            score_mode: str | None = None,
            brier_weight: float = 1.0,
            top_brier_weight: float = 0.25,
            rps_weight: float = 0.0,
            fixed_top_idx: int | None = None,
        ):
            from decision_training.losses import binary_proper_loss, categorical_proper_loss
            from decision_training.model import DecisionOutput

            eff_score = score_mode or self.score_mode
            logits, tokens = self.forward_logits(row, mask_mode=mask_mode, score_mode=eff_score)
            target = row.get("target")
            loss = None
            if target is not None:
                primitive = row["primitive"]
                if primitive == "noul":
                    loss = binary_proper_loss(logits, float(target["value"]), brier_weight=brier_weight)
                else:
                    ids = [opt["id"] for opt in row["options"]]
                    probs = logits.new_tensor(
                        [float(k == target["id"]) for k in ids]
                        if target["kind"] == "class"
                        else [float(target["values"][k]) for k in ids]
                    )
                    if primitive == "score" and eff_score == "independent":
                        loss = binary_proper_loss(logits, probs, brier_weight=brier_weight)
                    else:
                        gold_idx = ids.index(target["id"]) if target["kind"] == "class" else int(torch.argmax(probs).item())
                        j_star = gold_idx if fixed_top_idx is None else fixed_top_idx
                        loss = categorical_proper_loss(
                            logits,
                            probs,
                            brier_weight=brier_weight,
                            top_brier_weight=top_brier_weight,
                            fixed_top_idx=j_star,
                            rps_weight=rps_weight if primitive == "score" else 0.0,
                        )
            support = logits if (row["primitive"] == "score" and eff_score == "independent") else None
            out_logits = F.logsigmoid(logits) if (row["primitive"] == "score" and eff_score == "independent") else logits
            return DecisionOutput(out_logits, loss, tokens, support)

        def save_pretrained(self, path: str | Path) -> None:
            path = Path(path)
            adapter_dir = path / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.backbone.adapter_state_dict(), adapter_dir / "adapter_model.pt")
            torch.save({}, path / "heads.pt")
            files = {
                str(p.relative_to(path)): sha256_file(p)
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.name != "model.json"
            }
            metadata = {
                "schema_version": "openchoice-model-v2",
                "config": self.config,
                "phase": "joint",
                "processor_contract": {
                    "model_id": self.config.get("model_id", "tiny-synthetic"),
                    "revision": self.config.get("revision", "synthetic-v1"),
                    "tokenizer_hash": content_hash(self.processor.tokenizer.get_vocab()),
                },
                "files": files,
            }
            (path / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")

        @classmethod
        def load_pretrained(cls, path: str | Path, device: str | torch.device = "cpu") -> "TinyDecisionModel":
            path = Path(path)
            metadata = json.loads((path / "model.json").read_text())
            for name, expected in metadata["files"].items():
                file = (path / name).resolve()
                if not file.is_relative_to(path.resolve()) or sha256_file(file) != expected:
                    raise ValueError(f"Checkpoint hash mismatch: {name}")
            model = cls(metadata["config"], device=device)
            if content_hash(model.processor.tokenizer.get_vocab()) != metadata["processor_contract"]["tokenizer_hash"]:
                raise ValueError("Pinned processor vocabulary changed")
            adapter = torch.load(path / "adapter/adapter_model.pt", map_location=device, weights_only=True)
            model.backbone.load_adapter_state_dict(adapter)
            return model

    return LoRALinear, TinyDecisionBackbone, TinyDecisionModel


def get_tiny_backbone_classes():
    """Return `(LoRALinear, TinyDecisionBackbone, TinyDecisionModel)` (requires torch)."""
    return _build_tiny_torch_classes()


def create_tiny_decision_model(config: dict[str, Any] | None = None, device: str = "cpu"):
    """Instantiate a TinyDecisionModel for fast deterministic CPU training tests."""
    _, _, TinyDecisionModel = _build_tiny_torch_classes()
    cfg = {
        "model_id": "tiny-synthetic",
        "revision": "synthetic-v1",
        "backbone": "tiny-synthetic",
        "lora_rank": 4,
        "lora_alpha": 8,
        "mask_mode": "causal",
        "score_mode": "categorical",
        "final_logit_softcapping": 30.0,
        "seed": 42,
    }
    if config:
        cfg.update(config)
    return TinyDecisionModel(cfg, device=device)
