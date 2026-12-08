"""Exact 4D PyTorch SDPA attention masks matching OpenChoice llama.cpp ABI v2.

Supported modes:
- `causal`: standard lower-triangular causal mask across all tokens.
- `suffix_nc`: prefix [0, prefix_len) is strictly causal; suffix [prefix_len, total_len)
  attends to the full prefix AND is mutually bidirectional within the suffix; prefix
  NEVER attends to suffix.
- `block_nc`: prefix block [0, prefix_len) is mutually bidirectional; suffix block
  [prefix_len, total_len) attends to the full prefix AND is mutually bidirectional
  within the suffix; prefix NEVER attends to suffix (matching bison-1 / groundhog-1
  full-attention layers while sliding layers remain causal).
"""
from __future__ import annotations

import contextlib
import contextvars
import importlib
from typing import Any, Sequence

import torch

VALID_MASK_MODES = ("causal", "suffix_nc", "block_nc")
_BLOCKS: contextvars.ContextVar = contextvars.ContextVar("openchoice_block_sequence_ids", default=None)


def _validate_lengths(prefix_len: int, total_len: int) -> None:
    if not isinstance(prefix_len, int) or isinstance(prefix_len, bool):
        raise ValueError(f"prefix_len must be an int, got {prefix_len!r}")
    if not isinstance(total_len, int) or isinstance(total_len, bool):
        raise ValueError(f"total_len must be an int, got {total_len!r}")
    if total_len < 1:
        raise ValueError(f"total_len must be >= 1, got {total_len}")
    if prefix_len < 0 or prefix_len > total_len:
        raise ValueError(f"prefix_len ({prefix_len}) must lie in [0, total_len={total_len}]")


def mask_to_additive(
    bool_mask: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    neg_inf: float = float("-inf"),
) -> torch.Tensor:
    """Convert a boolean SDPA mask (True = attend) to float additive mask (0.0 / -inf)."""
    if bool_mask.dtype != torch.bool:
        raise ValueError(f"bool_mask must have dtype torch.bool, got {bool_mask.dtype}")
    out = torch.full(bool_mask.shape, neg_inf, dtype=dtype, device=bool_mask.device)
    return out.masked_fill(bool_mask, 0.0)


def _format_mask(
    bool_mask: torch.Tensor,
    *,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if as_additive or (dtype is not None and dtype != torch.bool):
        return mask_to_additive(bool_mask, dtype=dtype or torch.float32)
    return bool_mask


def build_causal_mask(
    seq_len: int,
    *,
    sliding_window: int | None = None,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a (1, 1, seq_len, seq_len) causal mask (with optional sliding window)."""
    if not isinstance(seq_len, int) or isinstance(seq_len, bool) or seq_len < 1:
        raise ValueError(f"seq_len must be an int >= 1, got {seq_len!r}")
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be >= 1 when set, got {sliding_window}")
    q = torch.arange(seq_len, device=device).unsqueeze(1)
    k = torch.arange(seq_len, device=device).unsqueeze(0)
    allowed = k <= q
    if sliding_window is not None:
        allowed = allowed & ((q - k) < sliding_window)
    mask = allowed.unsqueeze(0).unsqueeze(0)
    return _format_mask(mask, as_additive=as_additive, dtype=dtype)


def build_suffix_nc_mask(
    prefix_len: int,
    total_len: int,
    *,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a (1, 1, total_len, total_len) suffix non-causal mask.

    - Prefix queries (q < prefix_len): causal (k <= q); NEVER attend to suffix (k >= prefix_len).
    - Suffix queries (q >= prefix_len): attend to full prefix + full suffix (all 0 <= k < total_len).
    """
    _validate_lengths(prefix_len, total_len)
    q = torch.arange(total_len, device=device).unsqueeze(1)
    k = torch.arange(total_len, device=device).unsqueeze(0)
    is_prefix_q = q < prefix_len
    is_suffix_q = ~is_prefix_q
    allowed = (is_prefix_q & (k <= q)) | is_suffix_q
    mask = allowed.unsqueeze(0).unsqueeze(0)
    return _format_mask(mask, as_additive=as_additive, dtype=dtype)


def build_block_nc_mask(
    prefix_len: int,
    total_len: int,
    *,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a (1, 1, total_len, total_len) block non-causal mask.

    Matches bison-1 / groundhog-1 full-attention layers:
    - Prefix queries (q < prefix_len): bidirectional within prefix (k < prefix_len);
      NEVER attend to suffix (k >= prefix_len).
    - Suffix queries (q >= prefix_len): attend to full prefix + bidirectional within suffix.
    """
    _validate_lengths(prefix_len, total_len)
    q = torch.arange(total_len, device=device).unsqueeze(1)
    k = torch.arange(total_len, device=device).unsqueeze(0)
    is_prefix_q = q < prefix_len
    is_prefix_k = k < prefix_len
    is_suffix_q = ~is_prefix_q
    allowed = (is_prefix_q & is_prefix_k) | is_suffix_q
    mask = allowed.unsqueeze(0).unsqueeze(0)
    return _format_mask(mask, as_additive=as_additive, dtype=dtype)


def build_attention_mask(
    mode: str,
    prefix_len: int,
    total_len: int,
    *,
    layer_is_sliding: bool = False,
    sliding_window: int | None = None,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Dispatch mask construction for a layer under the given ABI v2 mask mode.

    Sliding-window layers ALWAYS remain causal even when `mode` is `suffix_nc` or `block_nc`,
    matching Gemma-4 / bison-1 / groundhog-1 hybrid layer schedules.
    """
    if mode not in VALID_MASK_MODES:
        raise ValueError(f"Unsupported mask mode {mode!r}; expected one of {VALID_MASK_MODES}")
    _validate_lengths(prefix_len, total_len)
    if layer_is_sliding or mode == "causal":
        return build_causal_mask(
            total_len,
            sliding_window=sliding_window if layer_is_sliding else None,
            as_additive=as_additive,
            dtype=dtype,
            device=device,
        )
    if mode == "suffix_nc":
        return build_suffix_nc_mask(
            prefix_len,
            total_len,
            as_additive=as_additive,
            dtype=dtype,
            device=device,
        )
    return build_block_nc_mask(
        prefix_len,
        total_len,
        as_additive=as_additive,
        dtype=dtype,
        device=device,
    )


def build_packed_suffix_mask(
    prefix_len: int,
    suffix_lens: Sequence[int],
    *,
    prefix_causal: bool = True,
    suffix_causal: bool = False,
    as_additive: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build a packed tree-attention mask for 1 shared prefix + M isolated suffix branches.

    Matches `oc_fork_eval` wave batching:
    - Prefix attends only within prefix (causal if prefix_causal else bidirectional) and
      NEVER attends to any suffix branch.
    - Each suffix branch attends to the full prefix and within its own branch (bidirectional
      when suffix_causal=False, causal when suffix_causal=True), NEVER to sibling branches.
    """
    lens = list(suffix_lens)
    if prefix_len < 0 or any(length < 1 for length in lens):
        raise ValueError("prefix_len must be >= 0 and every suffix length must be >= 1")
    total_len = prefix_len + sum(lens)
    if total_len < 1:
        raise ValueError("Total packed sequence length must be >= 1")

    allowed = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
    if prefix_len > 0:
        if prefix_causal:
            idx = torch.arange(prefix_len, device=device)
            allowed[:prefix_len, :prefix_len] = idx.unsqueeze(0) <= idx.unsqueeze(1)
        else:
            allowed[:prefix_len, :prefix_len] = True

    cursor = prefix_len
    for length in lens:
        end = cursor + length
        if prefix_len > 0:
            allowed[cursor:end, :prefix_len] = True
        if suffix_causal:
            idx = torch.arange(length, device=device)
            allowed[cursor:end, cursor:end] = idx.unsqueeze(0) <= idx.unsqueeze(1)
        else:
            allowed[cursor:end, cursor:end] = True
        cursor = end

    mask = allowed.unsqueeze(0).unsqueeze(0)
    return _format_mask(mask, as_additive=as_additive, dtype=dtype)


def install_noncausal_hook(model: Any) -> None:
    """Route ``_BLOCKS`` ``block_sequence_ids`` into full-attention masks only.

    Outside a :func:`block_context` scope, the model uses standard causal masks.
    Sliding-window layers (Gemma-4) and GatedDeltaNet linear-attention layers
    (Qwen3.5) remain strictly causal, matching Base Labs ``qev/readout.py`` and
    OpenChoice's ``llama.cpp`` ABI v2 runtime.
    """
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    impl = getattr(cfg, "_attn_implementation", None) or getattr(model.config, "_attn_implementation", None)
    if impl not in ("sdpa", "eager", "flex_attention"):
        raise ValueError(f"Non-causal attention requires sdpa, eager, or flex_attention, got {impl!r}")

    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    mod = importlib.import_module(type(target).__module__)
    if getattr(mod, "_openchoice_noncausal_installed", False):
        return
    if not hasattr(mod, "create_causal_mask"):
        raise ValueError(f"{mod.__name__} exposes no create_causal_mask hook")

    orig_causal = mod.create_causal_mask

    def create_causal_mask(*args: Any, **kwargs: Any) -> Any:
        ids = _BLOCKS.get()
        if (
            ids is not None
            and kwargs.get("block_sequence_ids") is None
            and kwargs.get("or_mask_function") is None
            and kwargs.get("and_mask_function") is None
        ):
            kwargs["block_sequence_ids"] = ids
        return orig_causal(*args, **kwargs)

    mod.create_causal_mask = create_causal_mask

    if hasattr(mod, "create_masks_for_generate"):
        from transformers import masking_utils as mu

        orig_gen = mod.create_masks_for_generate

        def create_masks_for_generate(
            config: Any,
            inputs_embeds: Any,
            attention_mask: Any,
            past_key_values: Any,
            position_ids: Any = None,
            **kwargs: Any,
        ) -> Any:
            masks = orig_gen(config, inputs_embeds, attention_mask, past_key_values, position_ids, **kwargs)
            ids = _BLOCKS.get()
            if ids is None:
                return masks
            if isinstance(masks, dict) and "full_attention" in masks:
                text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
                masks["full_attention"] = mu.create_causal_mask(
                    config=text_cfg,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    block_sequence_ids=ids,
                )
            return masks

        mod.create_masks_for_generate = create_masks_for_generate

    mod._openchoice_noncausal_installed = True


@contextlib.contextmanager
def block_context(ids: torch.Tensor | None):
    """Activate ``block_sequence_ids`` for full-attention layers within scope."""
    token = _BLOCKS.set(ids)
    try:
        yield
    finally:
        _BLOCKS.reset(token)


def make_block_ids(
    prefix_len: int,
    total_len: int,
    *,
    mode: str,
    device: torch.device | str | None = None,
) -> torch.Tensor | None:
    """Build ``[1, total_len]`` ``block_sequence_ids`` for HF ``create_causal_mask``.

    - ``causal``: returns ``None``.
    - ``block_nc``: ``0`` on prefix ``[0, prefix_len)``, ``1`` on suffix ``[prefix_len, total_len)``.
    - ``suffix_nc``: ``-1`` on prefix ``[0, prefix_len)`` (causal prefix), ``1`` on suffix
      ``[prefix_len, total_len)`` (bidirectional suffix attending to full prefix).
    """
    if mode not in VALID_MASK_MODES:
        raise ValueError(f"Unsupported mask mode {mode!r}; expected one of {VALID_MASK_MODES}")
    _validate_lengths(prefix_len, total_len)
    if mode == "causal":
        return None
    pos = torch.arange(total_len, device=device)[None]
    prefix_val = 0 if mode == "block_nc" else -1
    return torch.where(pos < prefix_len, prefix_val, 1)
