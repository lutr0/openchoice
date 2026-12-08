"""Direct HuggingFace PyTorch decision adapter for Gate E0 & pre-export evaluation.

Evaluates HF checkpoints (``baselabs/elephant-1``, ``baselabs/groundhog-1``,
``baselabs/bison-1``, ``Qwen/Qwen3.5-9B`` + ``lutr0/OpenChoice-9B`` LoRA,
``google/gemma-4-12B-it``, or local fine-tuned LoRA checkpoints) with:

- Exact shared-prefix KV caching per ``EvalWorld`` (one prefix prefill, forked
  across all questions and symmetry views).
- Exact ABI v2 attention masks on full-attention layers while sliding-window
  (Gemma-4) and GatedDeltaNet linear-attention (Qwen3.5) layers stay causal:
    * ``causal``: causal prefix + causal suffix.
    * ``suffix_nc``: causal prefix + bidirectional suffix (matches streaming
      OpenChoice v2 local serving!).
    * ``block_nc``: bidirectional prefix + bidirectional suffix (matches Base
      Labs ``elephant-1`` / ``groundhog-1`` / ``bison-1``).
- Exact ``qev-labels-v2`` OR ``openchoice-v1`` prompt formatting.
- Exact ``openchoice.views`` + ``openchoice.readout`` log-space symmetry pooling
  (``none``, ``fast2``, ``cyclic``) and optional scalar temperature scaling.
"""

from __future__ import annotations

import copy
import gc
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

from openchoice.native import (
    SCORE_CATEGORICAL_INSTRUCTION,
    alias_labels,
    native_answer_ids,
    noul_question,
    quote,
    render_decision_prompt,
)
from openchoice.qev_prompt import (
    NOUL_DEFAULT_FALSE,
    NOUL_DEFAULT_TRUE,
    PROMPT_VERSION as QEV_PROMPT_VERSION,
    render_qev_split,
)
from openchoice.readout import log_softmax, noul_margin, pool_views, sigmoid, softmax
from openchoice.views import SYMMETRY_MODES, apply_view, make_views, noul_complement

from ..tasks.schema import EvalQuestion, EvalWorld
from .base import DecisionAdapter, QuestionPrediction, WorldPrediction, current_peak_rss_mb

_TEXT_LM_MAP = {
    "qwen3_5": "Qwen3_5ForCausalLM",
    "qwen3_5_text": "Qwen3_5ForCausalLM",
    "qwen3_5_moe": "Qwen3_5MoeForCausalLM",
    "qwen3_5_moe_text": "Qwen3_5MoeForCausalLM",
}


def _infer_prompt_format(model_id: str, lora_path: str | None) -> str:
    low = model_id.lower()
    if any(k in low for k in ("baselabs/", "elephant-1", "groundhog-1", "bison-1", "mammoth-1")):
        return QEV_PROMPT_VERSION
    if lora_path and "openchoice-9b" in lora_path.lower():
        return "openchoice-v1"
    # Check local config.json for Base Labs modeling_overrides / readout.json
    p = Path(model_id)
    if p.is_dir():
        if (p / "readout.json").exists():
            return QEV_PROMPT_VERSION
        cfg_file = p / "config.json"
        if cfg_file.exists():
            try:
                if "modeling_overrides" in json.loads(cfg_file.read_text(encoding="utf-8")):
                    return QEV_PROMPT_VERSION
            except Exception:
                pass
    return QEV_PROMPT_VERSION


def _infer_mask_mode(model_id: str, config: Any) -> str:
    overrides = getattr(config, "modeling_overrides", None)
    if isinstance(overrides, dict):
        full_attn = (overrides.get("attention") or {}).get("full_attention")
        if full_attn == "block_bidirectional":
            return "block_nc"
    low = model_id.lower()
    if any(k in low for k in ("baselabs/elephant", "baselabs/groundhog", "baselabs/bison", "baselabs/mammoth")):
        return "block_nc"
    return "causal"


class HFDecisionAdapter(DecisionAdapter):
    """Exact BF16/FP32 PyTorch decision evaluator with shared-prefix KV caching."""

    def __init__(
        self,
        model_id: str,
        *,
        lora_path: str | None = None,
        revision: str | None = None,
        mask_mode: str | None = None,
        symmetry: str = "none",
        prompt_format: str | None = None,
        score_mode: str = "categorical",
        temperature: float = 1.0,
        device: str = "cuda",
        dtype: str = "bfloat16",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
        batch_size: int = 8,
        name: str | None = None,
        model_override: Any = None,
        tokenizer_override: Any = None,
    ) -> None:
        if symmetry not in SYMMETRY_MODES:
            raise ValueError(f"symmetry must be one of {SYMMETRY_MODES}, got {symmetry!r}")
        if mask_mode is not None and mask_mode not in ("causal", "suffix_nc", "block_nc"):
            raise ValueError(f"Unsupported mask_mode {mask_mode!r}")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ValueError(f"temperature must be > 0 and finite, got {temperature}")

        import torch
        from decision_training.masks import block_context, make_block_ids
        import transformers

        self.model_id = model_id
        self.lora_path = lora_path
        self.revision = revision
        self.symmetry = symmetry
        self.score_mode = score_mode
        self.temperature = float(temperature)
        self.batch_size = max(1, int(batch_size))
        self._model_type = ""
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.torch_dtype = getattr(torch, dtype) if self.device.type == "cuda" else torch.float32
        self.prompt_format = prompt_format or _infer_prompt_format(model_id, lora_path)
        self._answer_cache: dict[tuple[str, tuple[str, ...]], list[int]] = {}

        if model_override is not None and tokenizer_override is not None:
            self.tokenizer = tokenizer_override
            self.model = model_override
            self.mask_mode = mask_mode or "causal"
        else:
            common: dict[str, Any] = {"trust_remote_code": False}
            if revision:
                common["revision"] = revision
            config = transformers.AutoConfig.from_pretrained(model_id, **common)
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **common)
            self.mask_mode = mask_mode or _infer_mask_mode(model_id, config)

            model_type = getattr(config, "model_type", "")
            lm_cls_name = _TEXT_LM_MAP.get(model_type)
            if lm_cls_name and hasattr(transformers, lm_cls_name):
                lm_cls = getattr(transformers, lm_cls_name)
                load_cfg = config.get_text_config()
            else:
                lm_cls = transformers.AutoModelForCausalLM
                load_cfg = config

            load_kw: dict[str, Any] = {
                "config": load_cfg,
                "low_cpu_mem_usage": True,
                "attn_implementation": "sdpa",
                **common,
            }
            if load_in_4bit and self.device.type == "cuda":
                cc_major = torch.cuda.get_device_capability(0)[0]
                comp_dt = torch.bfloat16 if cc_major >= 8 else torch.float16
                load_kw["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=comp_dt,
                )
                load_kw["dtype"] = comp_dt
                is_moe = bool(getattr(load_cfg, "num_experts", 0) or getattr(load_cfg, "enable_moe_block", False))
                load_kw["device_map"] = "auto" if (model_type.startswith("gemma4") and is_moe) else {"": 0}
            elif load_in_8bit and self.device.type == "cuda":
                load_kw["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
                load_kw["dtype"] = torch.float16
                load_kw["device_map"] = {"": 0}
            else:
                load_kw["dtype"] = self.torch_dtype
                if self.device.type == "cuda":
                    load_kw["device_map"] = {"": str(self.device)}
            if model_type.startswith("gemma4") and (getattr(load_cfg, "num_experts", 0) or getattr(load_cfg, "enable_moe_block", False)):
                major, minor = (int(x) for x in torch.__version__.split(".")[:2])
                if (major, minor) >= (2, 9):
                    load_kw["experts_implementation"] = "grouped_mm"

            self._model_type = model_type
            loaded = lm_cls.from_pretrained(model_id, output_loading_info=True, **load_kw)
            if isinstance(loaded, tuple) and len(loaded) == 2:
                model, loading_info = loaded
                missing = loading_info.get("missing_keys") or []
                critical_missing = [
                    k for k in missing
                    if ".layers." in k or "embed_tokens" in k or ".norm." in k
                ]
                if critical_missing:
                    raise RuntimeError(
                        f"Refusing to run {model_id} loaded via {lm_cls.__name__}: "
                        f"{len(critical_missing)} critical missing keys (sample: {critical_missing[:5]})"
                    )
            else:
                model = loaded
            if lora_path:
                from peft import PeftModel

                lp = Path(lora_path)
                if lp.is_dir():
                    adapter_dir = lp / "adapter" if (lp / "adapter").is_dir() else lp
                    model = PeftModel.from_pretrained(model, str(adapter_dir))
                else:
                    try:
                        model = PeftModel.from_pretrained(model, lora_path)
                    except Exception:
                        model = PeftModel.from_pretrained(model, lora_path, subfolder="adapter")
            if self.device.type != "cuda":
                model.to(self.device)
            model.eval()
            self.model = model

        if self.mask_mode != "causal":
            from decision_training.masks import install_noncausal_hook

            install_noncausal_hook(self.model)

        short_id = Path(model_id).name if "/" in model_id else model_id
        lora_tag = f"+{Path(lora_path).name}" if lora_path else ""
        self.name = name or f"hf({short_id}{lora_tag},mask={self.mask_mode},sym={self.symmetry})"

    def close(self) -> None:
        import torch
        from decision_training.masks import block_context, make_block_ids

        if getattr(self, "model", None) is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "HFDecisionAdapter":
        return self

    def __exit__(self, *unused: Any) -> None:
        self.close()

    def _answer_ids(self, rendered: str, answers: Sequence[str]) -> list[int]:
        key = (rendered[-512:], tuple(answers))
        cached = self._answer_cache.get(key)
        if cached is not None:
            return cached
        ids = native_answer_ids(self.tokenizer, rendered[-512:], list(answers))
        self._answer_cache[key] = ids
        return ids

    def _render_openchoice_split(
        self,
        state_text: str,
        question_text: str,
        primitive: str,
        candidates: list[str],
        aliases: bool,
        *,
        labels: list[str] | None = None,
        instruction: str | None = None,
    ) -> tuple[str, str]:
        row = {
            "context": state_text,
            "question": question_text,
            "primitive": primitive,
            "options": [{"id": str(i), "text": c} for i, c in enumerate(candidates)],
            "assets": [],
        }
        rendered, _ = render_decision_prompt(
            self.tokenizer,
            row,
            candidates,
            aliases,
            labels=labels,
            instruction=instruction,
        )
        evidence = "Evidence: " + quote(state_text) + "\n"
        cut = rendered.index(evidence) + len(evidence)
        return rendered[:cut], rendered[cut:]

    def _build_branches(
        self, world: EvalWorld
    ) -> tuple[list[tuple[str, str, tuple[str, ...]]], list[tuple[EvalQuestion, str, list[int], list[Any]]]]:
        """Build `(head, tail, answers)` branches and per-question specs for one world."""
        branches: list[tuple[str, str, tuple[str, ...]]] = []
        specs: list[tuple[EvalQuestion, str, list[int], list[Any]]] = []
        state = world.state_text()
        state_text = state

        for q in world.questions:
            if self.prompt_format == QEV_PROMPT_VERSION:
                if q.question_type == "choice":
                    keys = list(q.options.keys())
                    descs = [q.options[k] for k in keys]
                    views = make_views("choice", len(keys), self.symmetry)
                    idxs: list[int] = []
                    for view in views:
                        head, tail, ans = render_qev_split(
                            self.tokenizer,
                            state,
                            "choice",
                            q.instructions,
                            apply_view(keys, view),
                            apply_view(descs, view),
                        )
                        branches.append((head, tail, tuple(ans)))
                        idxs.append(len(branches) - 1)
                    specs.append((q, "choice", idxs, views))
                elif q.question_type == "score":
                    descs = [q.options[str(i)] for i in range(len(q.options))]
                    names = [f"level {i}" for i in range(len(descs))]
                    head, tail, ans = render_qev_split(
                        self.tokenizer, state, "score", q.instructions, names, descs
                    )
                    branches.append((head, tail, tuple(ans)))
                    specs.append((q, "categorical", [len(branches) - 1], []))
                else:  # noul
                    t_desc = q.options.get("yes") or NOUL_DEFAULT_TRUE
                    f_desc = q.options.get("no") or NOUL_DEFAULT_FALSE
                    views = make_views("noul", 0, self.symmetry)
                    idxs = []
                    for view in views:
                        if view.polarity >= 0:
                            head, tail, ans = render_qev_split(
                                self.tokenizer, state, "noul", q.instructions, ["yes", "no"], [t_desc, f_desc]
                            )
                        else:
                            head, tail, ans = render_qev_split(
                                self.tokenizer, state, "noul", q.instructions, ["no", "yes"], [f_desc, t_desc]
                            )
                        branches.append((head, tail, tuple(ans)))
                        idxs.append(len(branches) - 1)
                    specs.append((q, "noul", idxs, views))
            else:
                # openchoice-v1 native prompt contract
                if q.question_type == "choice":
                    descs = list(q.options.values())
                    labels = alias_labels(len(descs))
                    views = make_views("choice", len(descs), self.symmetry)
                    idxs = []
                    for view in views:
                        head, tail = self._render_openchoice_split(
                            state_text,
                            q.instructions or "Choose the matching option.",
                            "choice",
                            apply_view(descs, view),
                            True,
                            labels=labels,
                        )
                        branches.append((head, tail, tuple(labels)))
                        idxs.append(len(branches) - 1)
                    specs.append((q, "choice", idxs, views))
                elif q.question_type == "score":
                    descs = [q.options[str(i)] for i in range(len(q.options))]
                    if self.score_mode == "independent":
                        idxs = []
                        for desc in descs:
                            head, tail = self._render_openchoice_split(
                                state_text,
                                q.instructions or "Evaluate the evidence against the criterion.",
                                "score",
                                [desc],
                                False,
                            )
                            branches.append((head, tail, ("Yes", "No")))
                            idxs.append(len(branches) - 1)
                        specs.append((q, "independent", idxs, []))
                    else:
                        labels = alias_labels(len(descs))
                        head, tail = self._render_openchoice_split(
                            state_text,
                            q.instructions or "Evaluate the evidence against the criterion.",
                            "score",
                            descs,
                            True,
                            labels=labels,
                            instruction=SCORE_CATEGORICAL_INSTRUCTION,
                        )
                        branches.append((head, tail, tuple(labels)))
                        specs.append((q, "categorical", [len(branches) - 1], []))
                else:  # noul
                    t_c = q.options.get("yes")
                    f_c = q.options.get("no")
                    stmt = q.instructions or "The statement in the state is true."
                    views = make_views("noul", 0, self.symmetry)
                    idxs = []
                    for view in views:
                        if view.polarity < 0:
                            c_stmt, c_t, c_f = noul_complement(stmt, t_c, f_c)
                            qtxt = noul_question(c_stmt, c_t, c_f)
                        else:
                            qtxt = noul_question(stmt, t_c, f_c)
                        head, tail = self._render_openchoice_split(state_text, qtxt, "noul", [], False)
                        branches.append((head, tail, ("Yes", "No")))
                        idxs.append(len(branches) - 1)
                    specs.append((q, "noul", idxs, views))

        return branches, specs

    def _eval_branches_shared_prefix(
        self,
        branches: list[tuple[str, str, tuple[str, ...]]],
    ) -> tuple[list[list[float]], int]:
        """Evaluate all branches of one state with a single shared-prefix KV prefill."""
        import torch
        from decision_training.masks import block_context, make_block_ids

        head_str = branches[0][0]
        all_same_head = all(b[0] == head_str for b in branches)
        if not all_same_head:
            # Fallback if distinct heads ever occur
            out_logits: list[list[float]] = []
            tot_tokens = 0
            for head, tail, answers in branches:
                res, tok = self._eval_branches_shared_prefix([(head, tail, answers)])
                out_logits.extend(res)
                tot_tokens += tok
            return out_logits, tot_tokens

        full_seqs = [self.tokenizer.encode(h + t, add_special_tokens=False) for h, t, _ in branches]
        raw_head_ids = self.tokenizer.encode(head_str, add_special_tokens=False)
        prefix_len = len(raw_head_ids)
        while prefix_len > 0 and not all(seq[:prefix_len] == raw_head_ids[:prefix_len] for seq in full_seqs):
            prefix_len -= 1
        # Ensure every suffix has >= 1 token so the cached pass always decodes at least 1 token.
        min_seq = min(len(s) for s in full_seqs)
        prefix_len = min(prefix_len, max(0, min_seq - 1))

        prefix_ids = raw_head_ids[:prefix_len]
        suffixes = [seq[prefix_len:] for seq in full_seqs]
        ans_id_lists = [self._answer_ids(h + t, ans) for h, t, ans in branches]

        dev = self.device
        out_logits = []
        tot_tokens = prefix_len + sum(len(s) for s in suffixes)

        with torch.inference_mode():
            # Fast single-branch path: skip 2-call KV cache split + deepcopy entirely!
            if len(branches) == 1:
                full = full_seqs[0]
                ans_ids = ans_id_lists[0]
                inp = torch.tensor([full], dtype=torch.long, device=dev)
                attn = torch.ones_like(inp)
                b_ids = None if self.mask_mode == "causal" else make_block_ids(prefix_len, len(full), mode=self.mask_mode, device=dev)
                with block_context(b_ids):
                    o = self.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True, logits_to_keep=1)
                return [o.logits[0, -1, ans_ids].float().cpu().tolist()], len(full)

            # Gemma-4 uses hybrid shared KV states; evaluate short-branch counts (<=2)
            # cleanly with use_cache=False to avoid deepcopy(base_kv) bugs and halve peak VRAM.
            if prefix_len == 0 or (getattr(self, "_model_type", "").startswith("gemma4") and len(branches) <= 2):
                for full, ans_ids in zip(full_seqs, ans_id_lists, strict=True):
                    inp = torch.tensor([full], dtype=torch.long, device=dev)
                    attn = torch.ones_like(inp)
                    b_ids = None if self.mask_mode == "causal" else make_block_ids(prefix_len, len(full), mode=self.mask_mode, device=dev)
                    with block_context(b_ids):
                        o = self.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True, logits_to_keep=1)
                    vec = o.logits[0, -1, ans_ids].float().cpu().tolist()
                    out_logits.append(vec)
                return out_logits, sum(len(s) for s in full_seqs)

            # Pass 1: Prefill the shared prefix ONCE!
            # causal & suffix_nc prefill prefix causally; block_nc prefills prefix bidirectionally (block 0).
            p_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
            p_attn = torch.ones((1, prefix_len), dtype=torch.long, device=dev)
            p_blocks = (
                torch.zeros((1, prefix_len), dtype=torch.long, device=dev)
                if self.mask_mode == "block_nc"
                else None
            )
            with block_context(p_blocks):
                p_out = self.model(
                    input_ids=p_tensor,
                    attention_mask=p_attn,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
            base_kv = p_out.past_key_values
            del p_out

            # Pass 2: Fork cached prefix for each suffix branch.
            for idx, (suf, ans_ids) in enumerate(zip(suffixes, ans_id_lists, strict=True)):
                # Reuse base_kv in-place on the final branch to save one deepcopy!
                kv = base_kv if idx == len(suffixes) - 1 else copy.deepcopy(base_kv)
                s_tensor = torch.tensor([suf], dtype=torch.long, device=dev)
                total_len = prefix_len + len(suf)
                s_attn = torch.ones((1, total_len), dtype=torch.long, device=dev)
                if self.mask_mode == "causal":
                    s_blocks = None
                else:
                    # Both suffix_nc and block_nc attend from suffix queries to all prefix keys + bidirectional suffix!
                    s_blocks = make_block_ids(prefix_len, total_len, mode="block_nc", device=dev)
                with block_context(s_blocks):
                    s_out = self.model(
                        input_ids=s_tensor,
                        attention_mask=s_attn,
                        past_key_values=kv,
                        use_cache=True,
                        return_dict=True,
                        logits_to_keep=1,
                    )
                vec = s_out.logits[0, -1, ans_ids].float().cpu().tolist()
                out_logits.append(vec)
                del s_out, kv
            del base_kv

        return out_logits, tot_tokens

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        q_preds: dict[str, QuestionPrediction] = {}
        t0 = time.perf_counter()
        try:
            branches, specs = self._build_branches(world)
            raw_outputs, total_tokens = self._eval_branches_shared_prefix(branches)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = f"hf_error:{type(exc).__name__}:{exc}"
            for q in world.questions:
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=None,
                    error=err,
                )
            return WorldPrediction(
                world_id=world.world_id,
                adapter_name=self.name,
                model_id=self.model_id,
                question_predictions=q_preds,
                latency_ms=elapsed_ms,
                peak_rss_mb=current_peak_rss_mb(),
                error=err,
            )

        T = self.temperature
        view_logits_map: dict[str, list[list[float]]] = {}
        for q, kind, idxs, views in specs:
            try:
                vals = [raw_outputs[i] for i in idxs]
                view_logits_map[q.question_id] = [[float(x) for x in v] for v in vals]
                if kind == "choice":
                    pooled = pool_views(vals, views)
                    probs_vec = softmax(pooled, temperature=T).tolist()
                    keys = list(q.options.keys())
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                elif kind == "categorical":
                    probs_vec = softmax(log_softmax(vals[0]), temperature=T).tolist()
                    keys = [str(i) for i in range(len(probs_vec))]
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                elif kind == "independent":
                    diffs = [float(v[0]) - float(v[1]) for v in vals]
                    sup = [sigmoid(d / T) for d in diffs]
                    tot = sum(sup)
                    probs_vec = [x / tot if tot > 0 else 1.0 / len(sup) for x in sup]
                    keys = [str(i) for i in range(len(probs_vec))]
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                else:  # noul
                    diffs = [float(v[0]) - float(v[1]) for v in vals]
                    margin = noul_margin(diffs[0], diffs[1] if len(diffs) > 1 else None)
                    p_yes = sigmoid(margin / T)
                    probs = {"no": 1.0 - p_yes, "yes": p_yes}
                    raw_conf = abs(2.0 * p_yes - 1.0)
                decline_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id is not None else 0.0
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=probs,
                    decline_prob=decline_p,
                    raw_confidence=raw_conf,
                    error=None,
                )
            except Exception as exc:
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=None,
                    error=f"readout_error:{type(exc).__name__}:{exc}",
                )

        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=q_preds,
            latency_ms=elapsed_ms,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=total_tokens,
            output_tokens=0,
            billing_units=0,
            estimated_cost_usd=0.0,
            error=None,
            metadata={
                "mask_mode": self.mask_mode,
                "symmetry": self.symmetry,
                "prompt_format": self.prompt_format,
                "view_logits": view_logits_map,
            },
        )

    def _world_prediction_from_raw(
        self,
        world: EvalWorld,
        specs: list[Any],
        raw_outputs: list[list[float]],
        total_tokens: int,
        elapsed_ms: float,
    ) -> WorldPrediction:
        q_preds: dict[str, QuestionPrediction] = {}
        T = self.temperature
        view_logits_map: dict[str, list[list[float]]] = {}
        for q, kind, idxs, views in specs:
            try:
                vals = [raw_outputs[i] for i in idxs]
                view_logits_map[q.question_id] = [[float(x) for x in v] for v in vals]
                if kind == "choice":
                    pooled = pool_views(vals, views)
                    probs_vec = softmax(pooled, temperature=T).tolist()
                    keys = list(q.options.keys())
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                elif kind == "categorical":
                    probs_vec = softmax(log_softmax(vals[0]), temperature=T).tolist()
                    keys = [str(i) for i in range(len(probs_vec))]
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                elif kind == "independent":
                    diffs = [float(v[0]) - float(v[1]) for v in vals]
                    sup = [sigmoid(d / T) for d in diffs]
                    tot = sum(sup)
                    probs_vec = [x / tot if tot > 0 else 1.0 / len(sup) for x in sup]
                    keys = [str(i) for i in range(len(probs_vec))]
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                else:
                    diffs = [float(v[0]) - float(v[1]) for v in vals]
                    margin = noul_margin(diffs[0], diffs[1] if len(diffs) > 1 else None)
                    p_yes = sigmoid(margin / T)
                    probs = {"no": 1.0 - p_yes, "yes": p_yes}
                    raw_conf = abs(2.0 * p_yes - 1.0)
                decline_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id is not None else 0.0
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=probs,
                    decline_prob=decline_p,
                    raw_confidence=raw_conf,
                    error=None,
                )
            except Exception as exc:
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=None,
                    error=f"readout_error:{type(exc).__name__}:{exc}",
                )
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=q_preds,
            latency_ms=elapsed_ms,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=total_tokens,
            output_tokens=0,
            billing_units=0,
            estimated_cost_usd=0.0,
            error=None,
            metadata={
                "mask_mode": self.mask_mode,
                "symmetry": self.symmetry,
                "prompt_format": self.prompt_format,
                "view_logits": view_logits_map,
            },
        )

    def predict_worlds_batch(
        self,
        worlds: Sequence[EvalWorld],
        *,
        batch_size: int | None = None,
        max_batch_tokens: int = 1024,
        on_world_done: Any = None,
    ) -> list[WorldPrediction]:
        """High-throughput batched inference for short worlds with right-padded exact masks."""
        import torch
        from decision_training.masks import block_context

        bsz_limit = max(1, int(batch_size or getattr(self, "batch_size", 8)))
        if bsz_limit <= 1 or self.device.type != "cuda":
            out: list[WorldPrediction] = []
            for w in worlds:
                wp = self.predict_world(w)
                out.append(wp)
                if on_world_done is not None:
                    on_world_done(w, wp)
            return out

        results: list[WorldPrediction | None] = [None] * len(worlds)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        short_entries: list[dict[str, Any]] = []
        long_indices: list[int] = []
        for idx, w in enumerate(worlds):
            try:
                branches, specs = self._build_branches(w)
            except Exception:
                long_indices.append(idx)
                continue
            if len(branches) > 2:
                long_indices.append(idx)
                continue
            full_seqs: list[list[int]] = []
            p_lens: list[int] = []
            ans_lists: list[list[int]] = []
            too_long = False
            for head, tail, answers in branches:
                rendered = head + tail
                f_ids = self.tokenizer.encode(rendered, add_special_tokens=False)
                if len(f_ids) > max_batch_tokens:
                    too_long = True
                    break
                h_ids = self.tokenizer.encode(head, add_special_tokens=False)
                p_len = len(h_ids)
                while p_len > 0 and f_ids[:p_len] != h_ids[:p_len]:
                    p_len -= 1
                p_len = min(p_len, max(0, len(f_ids) - 1))
                full_seqs.append(f_ids)
                p_lens.append(p_len)
                ans_lists.append(self._answer_ids(rendered, answers))
            if too_long:
                long_indices.append(idx)
            else:
                short_entries.append({
                    "idx": idx,
                    "world": w,
                    "specs": specs,
                    "full_seqs": full_seqs,
                    "p_lens": p_lens,
                    "ans_lists": ans_lists,
                    "max_len": max(len(s) for s in full_seqs),
                })

        short_entries.sort(key=lambda e: e["max_len"])
        core = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        backbone = getattr(core, "model", None)
        lm_head = getattr(core, "lm_head", None)
        use_last_token_head = backbone is not None and lm_head is not None

        flat_branches: list[tuple[int, int, list[int], int, list[int]]] = []
        for e_i, entry in enumerate(short_entries):
            for b_i, (seq, plen, aids) in enumerate(zip(entry["full_seqs"], entry["p_lens"], entry["ans_lists"], strict=True)):
                flat_branches.append((e_i, b_i, seq, plen, aids))

        entry_outputs: list[list[list[float] | None]] = [[None] * len(e["full_seqs"]) for e in short_entries]
        entry_ms: list[float] = [0.0] * len(short_entries)
        completed_entries: set[int] = set()

        with torch.inference_mode():
            for start in range(0, len(flat_branches), bsz_limit):
                chunk = flat_branches[start : start + bsz_limit]
                t_b = time.perf_counter()
                bsz = len(chunk)
                max_len = max(len(c[2]) for c in chunk)
                inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
                attn = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
                b_ids = None if self.mask_mode == "causal" else torch.full((bsz, max_len), -1, dtype=torch.long, device=self.device)
                last_pos: list[int] = []
                for row_i, (_, _, seq, plen, _) in enumerate(chunk):
                    L = len(seq)
                    inp[row_i, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn[row_i, :L] = 1
                    if b_ids is not None:
                        if self.mask_mode == "block_nc":
                            b_ids[row_i, :plen] = 0
                        b_ids[row_i, plen:L] = 1
                    last_pos.append(L - 1)
                with block_context(b_ids):
                    if use_last_token_head:
                        hid = backbone(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True).last_hidden_state
                        idx_b = torch.arange(bsz, device=self.device)
                        idx_t = torch.tensor(last_pos, dtype=torch.long, device=self.device)
                        last_logits = lm_head(hid[idx_b, idx_t]).float()
                    else:
                        out_m = self.model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True)
                        idx_b = torch.arange(bsz, device=self.device)
                        idx_t = torch.tensor(last_pos, dtype=torch.long, device=self.device)
                        last_logits = out_m.logits[idx_b, idx_t].float()
                batch_ms = (time.perf_counter() - t_b) * 1000.0
                per_branch_ms = batch_ms / float(bsz)
                for row_i, (e_i, b_i, _, _, aids) in enumerate(chunk):
                    entry_outputs[e_i][b_i] = last_logits[row_i, aids].cpu().tolist()
                    entry_ms[e_i] += per_branch_ms
                    if e_i not in completed_entries and all(v is not None for v in entry_outputs[e_i]):
                        completed_entries.add(e_i)
                        ent = short_entries[e_i]
                        wp = self._world_prediction_from_raw(
                            ent["world"],
                            ent["specs"],
                            [v for v in entry_outputs[e_i] if v is not None],
                            sum(len(s) for s in ent["full_seqs"]),
                            entry_ms[e_i],
                        )
                        results[ent["idx"]] = wp
                        if on_world_done is not None:
                            on_world_done(ent["world"], wp)

        for idx in long_indices:
            w = worlds[idx]
            wp = self.predict_world(w)
            results[idx] = wp
            if on_world_done is not None:
                on_world_done(w, wp)

        return [r for r in results if r is not None]


class HFDecisionView(HFDecisionAdapter):
    """Lightweight view over an already-loaded :class:`HFDecisionAdapter` (zero weight reload)."""

    def __init__(
        self,
        parent: HFDecisionAdapter,
        *,
        mask_mode: str | None = None,
        symmetry: str | None = None,
        temperature: float | None = None,
        name: str | None = None,
        release_on_close: bool = False,
    ) -> None:
        self._parent = parent
        self._release_on_close = release_on_close
        self.model = parent.model
        self.tokenizer = parent.tokenizer
        self.model_id = parent.model_id
        self.lora_path = parent.lora_path
        self.revision = parent.revision
        self.device = parent.device
        self.torch_dtype = parent.torch_dtype
        self.prompt_format = parent.prompt_format
        self.score_mode = parent.score_mode
        self.batch_size = getattr(parent, "batch_size", 8)
        self._answer_cache = parent._answer_cache
        self.mask_mode = mask_mode if mask_mode is not None else parent.mask_mode
        self.symmetry = symmetry if symmetry is not None else parent.symmetry
        self.temperature = float(temperature) if temperature is not None else parent.temperature
        if self.mask_mode != "causal":
            from decision_training.masks import install_noncausal_hook

            install_noncausal_hook(self.model)
        short_id = Path(self.model_id).name if "/" in self.model_id else self.model_id
        self.name = name or f"hf({short_id},mask={self.mask_mode},sym={self.symmetry})"

    def close(self) -> None:
        if self._release_on_close:
            self._parent.close()
        self.model = None

