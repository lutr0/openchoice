"""Model-agnostic PyTorch LoRA training reader for OpenChoice v2 decision models.

Supports Qwen3.5 (`Qwen/Qwen3.5-9B`, `baselabs/elephant-1`) and Gemma-4 (`12B`,
`26B-A4B`/`groundhog-1` MoE with `grouped_mm`, `31B`/`bison-1`), optional
dequantized-GGUF frozen base loading, ABI v2 attention masks (`causal`,
`suffix_nc`, `block_nc`), and preserved Gemma `final_logit_softcapping`.

Serving uses llama.cpp. Quantization here is exclusively a training/evaluation
choice; saved adapters are always portable BF16/FP32 safetensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import string

import torch
from torch import nn
from torch.nn import functional as F

from decision_training.backbones import (
    apply_chat_template_safe,
    apply_final_logit_softcapping,
    build_hf_load_kwargs,
    extract_final_logit_softcapping,
    load_dequantized_gguf_state_dict,
    resolve_backbone_spec,
    resolve_lora_target_modules,
)
from decision_training.masks import (
    block_context,
    install_noncausal_hook,
    make_block_ids,
)
from openchoice.integrity import content_hash, sha256_file
from openchoice.native import (
    SCORE_CATEGORICAL_INSTRUCTION,
    alias_labels,
    native_answer_ids,
    quote,
    render_decision_prompt,
)
from openchoice.qev_prompt import (
    NOUL_DEFAULT_FALSE,
    NOUL_DEFAULT_TRUE,
    PROMPT_VERSION as QEV_PROMPT_VERSION,
    render_qev_split,
)


@dataclass
class DecisionOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None
    processed_tokens: int
    support_logits: torch.Tensor | None = None


def target_loss(logits, row, *, score_mode: str = "independent"):
    target = row["target"]
    if target is None:
        return None
    if row["primitive"] == "noul":
        return F.binary_cross_entropy_with_logits(logits.float(), logits.new_tensor(float(target["value"]), dtype=torch.float32))
    ids = [option["id"] for option in row["options"]]
    probabilities = logits.new_tensor(
        [float(key == target["id"]) for key in ids]
        if target["kind"] == "class"
        else [target["values"][key] for key in ids],
        dtype=torch.float32,
    )
    if row["primitive"] == "score" and score_mode == "independent":
        return F.binary_cross_entropy_with_logits(logits.float(), probabilities)
    return -(probabilities * F.log_softmax(logits.float(), dim=-1)).sum()


def _render_prompt_model_agnostic(
    processor,
    row,
    candidates,
    aliases=False,
    *,
    labels=None,
    instruction=None,
):
    """Render native prompt via the shared serving contract (byte-identical to runtime)."""
    return render_decision_prompt(
        processor,
        row,
        candidates,
        aliases,
        labels=labels,
        instruction=instruction,
    )


class DecisionModel(nn.Module):
    """Frozen backbone (Qwen3.5 or Gemma-4 family) plus resolved LoRA adapter inventory."""

    def __init__(self, config, device, *, quantization=None):
        super().__init__()
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        self.config = dict(config)
        self.device = torch.device(device)
        self.quantization = quantization
        self.arm = "slot"
        self.spec = resolve_backbone_spec(config.get("model_id", "Qwen/Qwen3.5-9B"))
        self.mask_mode = str(config.get("mask_mode", self.spec.default_mask_mode))
        self.prompt_format = str(config.get("prompt_format", "openchoice-v1"))
        self.score_mode = str(config.get("score_mode", "categorical" if config.get("score_loss") == "categorical" else "independent"))

        if config.get("arm") != "slot" or config.get("initialization", "pretrained") != "pretrained":
            raise ValueError("Fine-tuning supports only the released pretrained native slot reader")
        if quantization not in {None, "nf4"}:
            raise ValueError("Training quantization must be nf4 or omitted")
        if quantization and self.device.type != "cuda":
            raise ValueError("QLoRA requires a CUDA GPU")

        pinned = dict(revision=config.get("revision"), trust_remote_code=False, token=False)
        pinned = {k: v for k, v in pinned.items() if v is not None}
        self.processor = AutoProcessor.from_pretrained(config["model_id"], **pinned)

        loading = build_hf_load_kwargs(
            self.spec,
            dtype=torch.bfloat16,
            revision=config.get("revision"),
        )
        loading["attn_implementation"] = "sdpa"
        loading["token"] = False
        if quantization:
            loading["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            loading["device_map"] = {"": str(self.device)}

        if self.spec.family == "qwen3_5" and config.get("text_only", False):
            from transformers import AutoConfig, Qwen3_5ForCausalLM
            cfg = AutoConfig.from_pretrained(config["model_id"], **pinned)
            base = Qwen3_5ForCausalLM.from_pretrained(config["model_id"], config=cfg.get_text_config(), **loading)
        elif self.spec.family == "qwen3_5":
            from transformers import Qwen3_5ForConditionalGeneration
            base = Qwen3_5ForConditionalGeneration.from_pretrained(config["model_id"], **loading)
        else:
            try:
                base = AutoModelForCausalLM.from_pretrained(config["model_id"], **loading)
            except Exception:
                base = AutoModelForImageTextToText.from_pretrained(config["model_id"], **loading)

        install_noncausal_hook(base)

        if config.get("dequantized_gguf_path"):
            gguf_sd, _ = load_dequantized_gguf_state_dict(
                config["dequantized_gguf_path"], dtype="bfloat16", as_torch=True
            )
            base.load_state_dict(gguf_sd, strict=False)

        base.config.use_cache = False
        if hasattr(base.config, "text_config"):
            base.config.text_config.use_cache = False
        self.final_logit_softcapping = (
            extract_final_logit_softcapping(base.config)
            if self.spec.preserve_final_logit_softcapping
            else None
        )

        if quantization:
            base = prepare_model_for_kbit_training(
                base,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            base.to(self.device)
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        targets = resolve_lora_target_modules(base, self.spec)
        if not targets:
            raise ValueError(f"Base model {self.spec.model_id} matched zero LoRA target modules")
        self.backbone = get_peft_model(
            base,
            LoraConfig(
                r=config.get("lora_rank", self.spec.default_lora_rank),
                lora_alpha=config.get("lora_alpha", self.spec.default_lora_alpha),
                lora_dropout=config.get("lora_dropout", 0),
                target_modules=targets,
                bias="none",
            ),
        )
        # Native slot decisions have no learned auxiliary head; keep the released
        # empty heads artifact for checkpoint integrity and interchange.
        self.heads = nn.ModuleDict()

    def _encode(self, row, candidates, asset_root, aliases=False, *, labels=None, instruction=None):
        from PIL import Image

        rendered, _ = _render_prompt_model_agnostic(
            self.processor,
            row,
            candidates,
            aliases,
            labels=labels,
            instruction=instruction,
        )
        images = []
        if asset_root is not None:
            root = Path(asset_root).resolve()
            for asset in row.get("assets", []):
                path = (root / asset["path"]).resolve()
                if not path.is_relative_to(root) or sha256_file(path) != asset["sha256"]:
                    raise ValueError("Image asset path/hash mismatch")
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
        encoded = self.processor(text=[rendered], images=images or None, return_tensors="pt", truncation=False)
        count = encoded["input_ids"].shape[1]
        max_seq = self.config.get("max_sequence_tokens", self.spec.max_context_tokens)
        if count > max_seq:
            raise ValueError(f"Native sequence exceeds {max_seq} tokens; shorten the evidence or image")
        evidence = "Evidence: " + quote(row["context"]) + "\n"
        if evidence in rendered:
            cut = rendered.index(evidence) + len(evidence)
            prefix_len = len(self.processor.tokenizer.encode(rendered[:cut], add_special_tokens=False))
        else:
            prefix_len = count
        payload = {k: v.to(self.device) for k, v in encoded.items() if k != "token_type_ids"}
        return payload, rendered, count, min(prefix_len, count)

    def _encode_qev(self, row, primitive, names, descriptions):
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        head, tail, answers = render_qev_split(
            tokenizer,
            row["context"],
            primitive,
            row["question"],
            names,
            descriptions,
        )
        rendered = head + tail
        full_ids = tokenizer.encode(rendered, add_special_tokens=False)
        head_ids = tokenizer.encode(head, add_special_tokens=False)
        prefix_len = len(head_ids)
        while prefix_len > 0 and full_ids[:prefix_len] != head_ids[:prefix_len]:
            prefix_len -= 1
        count = len(full_ids)
        max_seq = self.config.get("max_sequence_tokens", self.spec.max_context_tokens)
        if count > max_seq:
            raise ValueError(f"Native sequence exceeds {max_seq} tokens; shorten the evidence")
        payload = {
            "input_ids": torch.tensor([full_ids], dtype=torch.long, device=self.device),
            "attention_mask": torch.ones((1, count), dtype=torch.long, device=self.device),
        }
        return payload, rendered, count, min(prefix_len, count), answers

    def _native_logits(self, encoded, rendered, answers, *, mask_mode: str = "causal", prefix_len: int | None = None):
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        ids = native_answer_ids(tokenizer, rendered, answers)
        native = self.backbone.get_base_model()
        seq_len = int(encoded["input_ids"].shape[1])
        p_len = seq_len if prefix_len is None else prefix_len
        b_ids = make_block_ids(p_len, seq_len, mode=mask_mode, device=self.device)
        with block_context(b_ids):
            output = native.model(**encoded, use_cache=False, return_dict=True, output_hidden_states=False)
        state = output.last_hidden_state[0, -1]
        lm_head = native.get_output_embeddings()
        raw = F.linear(state.to(lm_head.weight.dtype), lm_head.weight[ids]).float()
        return apply_final_logit_softcapping(raw, self.final_logit_softcapping)

    def forward_logits(self, row, asset_root=None, *, mask_mode: str | None = None, score_mode: str | None = None):
        from decision_training.data import validate_row

        validate_row(row)
        eff_mask = mask_mode or self.mask_mode
        eff_score = score_mode or self.score_mode
        primitive = row["primitive"]
        options = [option["text"] for option in row.get("options", [])]

        if self.prompt_format == QEV_PROMPT_VERSION:
            if primitive == "choice":
                names = [opt.get("name") or opt.get("id") for opt in row.get("options", [])]
                encoded, rendered, tokens, prefix_len, answers = self._encode_qev(row, "choice", names, options)
                logits = self._native_logits(encoded, rendered, answers, mask_mode=eff_mask, prefix_len=prefix_len)
                return logits, tokens
            if primitive == "score":
                names = [f"level {i}" for i in range(len(options))]
                encoded, rendered, tokens, prefix_len, answers = self._encode_qev(row, "score", names, options)
                logits = self._native_logits(encoded, rendered, answers, mask_mode=eff_mask, prefix_len=prefix_len)
                return logits, tokens
            # noul
            t_desc = row.get("true_criterion") or NOUL_DEFAULT_TRUE
            f_desc = row.get("false_criterion") or NOUL_DEFAULT_FALSE
            encoded, rendered, tokens, prefix_len, answers = self._encode_qev(
                row, "noul", ["yes", "no"], [t_desc, f_desc]
            )
            ab = self._native_logits(encoded, rendered, answers, mask_mode=eff_mask, prefix_len=prefix_len)
            return ab[0] - ab[1], tokens

        use_categorical = primitive == "choice" or (primitive == "score" and eff_score == "categorical")
        candidates = [options] if use_categorical else ([[o] for o in options] if primitive == "score" else [[]])
        cat_labels = alias_labels(len(options)) if use_categorical else None
        cat_instruction = SCORE_CATEGORICAL_INSTRUCTION if (primitive == "score" and use_categorical) else None
        prepared = [
            self._encode(
                row,
                c,
                asset_root,
                use_categorical,
                labels=cat_labels,
                instruction=cat_instruction,
            )
            for c in candidates
        ]
        tokens = sum(count for _, _, count, _ in prepared)
        if tokens > self.config.get("max_decision_tokens", 32768):
            raise ValueError("Decision exceeds total token budget")
        if use_categorical:
            encoded, rendered, _, prefix_len = prepared[0]
            logits = self._native_logits(
                encoded,
                rendered,
                cat_labels,
                mask_mode=eff_mask,
                prefix_len=prefix_len,
            )
            return logits, tokens
        differences = []
        for encoded, rendered, _, prefix_len in prepared:
            yes_no = self._native_logits(
                encoded,
                rendered,
                ["Yes", "No"],
                mask_mode=eff_mask,
                prefix_len=prefix_len,
            )
            differences.append(yes_no[0] - yes_no[1])
        logits = torch.stack(differences) if primitive == "score" else differences[0]
        return logits, tokens

    def forward(self, row, asset_root, *, mask_mode: str | None = None, score_mode: str | None = None):
        eff_score = score_mode or self.score_mode
        logits, tokens = self.forward_logits(row, asset_root, mask_mode=mask_mode, score_mode=eff_score)
        loss = target_loss(logits, row, score_mode=eff_score)
        is_ind_score = row["primitive"] == "score" and eff_score == "independent"
        support = logits if is_ind_score else None
        return DecisionOutput(F.logsigmoid(logits) if is_ind_score else logits, loss, tokens, support)

    def save_pretrained(self, path):
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(path / "adapter", safe_serialization=True, save_embedding_layers=False)
        # PEFT emits a template card with unfilled sections; checkpoints are
        # machine artifacts, not auto-published model cards.
        (path / "adapter/README.md").unlink(missing_ok=True)
        save_file({}, path / "heads.safetensors")
        metadata = dict(
            config=self.config,
            phase="joint",
            processor_contract={
                "model_id": self.config["model_id"],
                "revision": self.config.get("revision", "main"),
                "tokenizer_hash": content_hash(self.processor.tokenizer.get_vocab()),
            },
            files={
                str(p.relative_to(path)): sha256_file(p)
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.name != "model.json"
            },
        )
        (path / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")

    @classmethod
    def load_pretrained(cls, path, device, *, quantization=None):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        path = Path(path)
        metadata = json.loads((path / "model.json").read_text())
        for name, expected in metadata["files"].items():
            file = (path / name).resolve()
            if not file.is_relative_to(path.resolve()) or sha256_file(file) != expected:
                raise ValueError(f"Checkpoint hash mismatch: {name}")
        model = cls(metadata["config"], device, quantization=quantization)
        if content_hash(model.processor.tokenizer.get_vocab()) != metadata["processor_contract"]["tokenizer_hash"]:
            raise ValueError("Pinned processor vocabulary changed")
        set_peft_model_state_dict(model.backbone, load_file(path / "adapter/adapter_model.safetensors"))
        model.heads.load_state_dict(load_file(path / "heads.safetensors"), strict=True)
        return model
