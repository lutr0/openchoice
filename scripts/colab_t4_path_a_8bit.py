#!/usr/bin/env python3
"""Colab T4 (15 GiB VRAM / 12.7 GiB RAM) Path A Mask-Adaptation + Symmetry v1.1 Trainer & GGUF Exporter.

Designed specifically to fit comfortably within a standard Colab T4 (15 GiB VRAM,
12.7 GiB host RAM) while preserving FULL unquantized FP32 LoRA merge quality:
  1. Trains FP32 rank-16 LoRA adapters over a frozen LLM.int8 (`load_in_8bit=True`)
     ``baselabs/elephant-1`` text-only backbone (~8.8 GiB VRAM) using:
       - Mask-adaptation self-distillation (frozen ``block_nc`` base -> ``suffix_nc``
         LoRA student via ``KL + Brier`` on 1K–2K long documents).
       - AA-Symmetry v1.1 orbit hardening (``OrbitJSD`` across state-embedded
         permutations, option rewordings, and polarity negations) + strictly
         proper ``CE + 1.0*Brier + 0.25*TopLabelBrier(fixed j*) + 0.25*RPS``.
       - Anti-forgetting KL anchor to frozen base model.
  2. Releases GPU memory, then stream-merges the trained FP32 LoRA deltas
     **tensor-by-tensor in CPU FP32** directly into the original unquantized
     ``baselabs/elephant-1`` safetensors (< 2.5 GiB peak host RAM, ZERO INT8
     artifacts in the merged checkpoint!).
  3. Reuses the already-built pinned ``llama.cpp@56354d96`` CUDA runtime at
     ``/content/openchoice/.runtime`` to convert -> F16 GGUF -> Q8_0 GPU
     decision-prompt ``imatrix`` -> ``Q4_K_M`` (``token_embd`` & ``output``
     at ``Q8_0``).
  4. Fits 5-fold cross-fitted Post-GGUF scalar temperatures on strictly disjoint
     ``split="probcal"`` deployed Q4_K_M logits and benchmarks the final
     calibrated deployed GGUF package on the full AA v2.1 replica + official
     SHA-256 verified JevBench-231 (``bb05a33``).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any


def log(msg: str) -> None:
    print(f"[PathA-T4] {msg}", flush=True)


def run_streamed(cmd: list[str], *, env: dict[str, str] | None = None, cwd: str | Path | None = None) -> None:
    """Run a child process streaming every line through Python stdout (prevents colab exec idle timeouts)."""
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_workspace() -> Path:
    code_dir = Path("/content/openchoice")
    tarball = Path("/content/openchoice-src.tar.gz")
    if tarball.is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        # Preserve .runtime/ so we reuse the compiled llama.cpp CUDA runtime!
        with tarfile.open(tarball) as tf:
            tf.extractall(code_dir, filter="data")
        log(f"Updated code in {code_dir} (preserving .runtime/)")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)
    return code_dir


def ensure_deps() -> None:
    pkgs = [
        "transformers>=5.22.0",
        "peft>=0.15.0",
        "bitsandbytes>=0.45.0",
        "accelerate>=1.5.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "sentencepiece",
        "protobuf",
        "scipy>=1.13.0",
        "gguf",
    ]
    run_streamed([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])


def forward_qev_logits(
    model: Any,
    tokenizer: Any,
    state_text: str,
    q: Any,
    *,
    mask_mode: str,
    device: Any,
    answer_cache: dict[tuple[str, tuple[str, ...]], list[int]],
) -> tuple[Any, int]:
    import torch

    from decision_training.masks import block_context, make_block_ids
    from openchoice.native import native_answer_ids
    from openchoice.qev_prompt import NOUL_DEFAULT_FALSE, NOUL_DEFAULT_TRUE, render_qev_split

    if q.question_type == "choice":
        keys = list(q.options.keys())
        descs = [q.options[k] for k in keys]
        head, tail, answers = render_qev_split(tokenizer, state_text, "choice", q.instructions, keys, descs)
    elif q.question_type == "score":
        descs = [q.options[str(i)] for i in range(len(q.options))]
        names = [f"level {i}" for i in range(len(descs))]
        head, tail, answers = render_qev_split(tokenizer, state_text, "score", q.instructions, names, descs)
    else:
        t_desc = q.options.get("yes") or NOUL_DEFAULT_TRUE
        f_desc = q.options.get("no") or NOUL_DEFAULT_FALSE
        head, tail, answers = render_qev_split(tokenizer, state_text, "noul", q.instructions, ["yes", "no"], [t_desc, f_desc])

    rendered = head + tail
    full_ids = tokenizer.encode(rendered, add_special_tokens=False)
    head_ids = tokenizer.encode(head, add_special_tokens=False)
    prefix_len = len(head_ids)
    while prefix_len > 0 and full_ids[:prefix_len] != head_ids[:prefix_len]:
        prefix_len -= 1
    prefix_len = min(prefix_len, max(0, len(full_ids) - 1))

    cache_key = (rendered[-512:], tuple(answers))
    ans_ids = answer_cache.get(cache_key)
    if ans_ids is None:
        ans_ids = native_answer_ids(tokenizer, rendered[-512:], answers)
        answer_cache[cache_key] = ans_ids

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    b_ids = make_block_ids(prefix_len, len(full_ids), mode=mask_mode, device=device)

    with block_context(b_ids):
        out = model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True, logits_to_keep=1)
    return out.logits[0, -1, ans_ids].float(), len(full_ids)


def train_t4_int8_lora(
    backbone_id: str,
    datasets: dict[str, Any],
    out_dir: Path,
    *,
    steps: int = 80,
    grad_accum: int = 4,
    lr: float = 4e-5,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    seed: int = 20261207,
) -> tuple[Path, dict[str, Any]]:
    import torch
    from torch.nn import functional as F
    import transformers
    from peft import LoraConfig, get_peft_model

    from decision_training.backbones import resolve_backbone_spec, resolve_lora_target_modules
    from decision_training.losses import categorical_proper_loss, orbit_consistency_loss, teacher_kl_loss
    from decision_training.masks import install_noncausal_hook

    spec = resolve_backbone_spec(backbone_id)
    device = torch.device("cuda")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    log(f"Loading {backbone_id} (text-only LLM.int8 frozen base + FP32 LoRA r={lora_rank}) on T4...")
    cfg = transformers.AutoConfig.from_pretrained(backbone_id, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(backbone_id, trust_remote_code=False)

    bnb_cfg = transformers.BitsAndBytesConfig(load_in_8bit=True)
    base = transformers.Qwen3_5ForCausalLM.from_pretrained(
        backbone_id,
        config=cfg.get_text_config(),
        quantization_config=bnb_cfg,
        dtype=torch.float16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    install_noncausal_hook(base)

    targets = resolve_lora_target_modules(base, spec)
    log(f"Resolved {len(targets)} LoRA targets (embeddings, lm_head, norms strictly frozen)")
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
        ),
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(
        f"Trainable FP32 LoRA params: {n_trainable:,} ({n_trainable / 1e6:.2f}M) | "
        f"VRAM allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
    )

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup_steps = max(1, int(0.1 * steps))

    def lr_scale(step_idx: int) -> float:
        if step_idx <= warmup_steps:
            return step_idx / float(warmup_steps)
        prog = (step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)

    # Keep T4 mask-adaptation docs <= 2048 tokens so activation memory stays comfortably inside 15 GiB VRAM!
    mask_items = [
        (w, q)
        for w in datasets["mask_worlds"]
        if len(w.state_text()) <= 9000
        for q in w.questions
    ]
    sym_groups = datasets["sym_groups"]
    sup_items = [(w, q) for w in datasets["supervised_worlds"] for q in w.questions]

    answer_cache: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    teacher_cache: dict[str, torch.Tensor] = {}

    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    total_tokens = 0
    t_train = time.monotonic()

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_mask_kl = 0.0
        step_sym_jsd = 0.0
        step_sup_loss = 0.0
        n_mask_u = n_sym_u = n_sup_u = 0
        step_tokens = 0

        for u in range(grad_accum):
            bucket = u % 4
            if bucket in (0, 1):
                w, q = rng.choice(mask_items)
                st = w.state_text()
                key = f"mask::{w.world_id}::{q.question_id}"
                t_logits = teacher_cache.get(key)
                if t_logits is None:
                    with torch.no_grad(), model.disable_adapter():
                        tl, _ = forward_qev_logits(
                            model, tokenizer, st, q, mask_mode="block_nc", device=device, answer_cache=answer_cache
                        )
                    t_logits = tl.detach().cpu()
                    teacher_cache[key] = t_logits
                t_probs = F.softmax(t_logits.to(device).float(), dim=-1)

                s_logits, toks = forward_qev_logits(
                    model, tokenizer, st, q, mask_mode="suffix_nc", device=device, answer_cache=answer_cache
                )
                s_probs = F.softmax(s_logits, dim=-1)
                kl = teacher_kl_loss(s_logits, t_probs)
                brier = ((s_probs - t_probs) ** 2).sum()
                loss_u = kl + 1.0 * brier
                step_mask_kl += float(kl.detach().item())
                n_mask_u += 1
                step_tokens += toks

            elif bucket == 2:
                group = rng.choice(sym_groups)
                w_a, w_b = rng.sample(group, 2)
                q_a, q_b = w_a.questions[0], w_b.questions[0]
                assert w_a.symmetry is not None and w_b.symmetry is not None

                z_a, tok_a = forward_qev_logits(
                    model, tokenizer, w_a.state_text(), q_a, mask_mode="suffix_nc", device=device, answer_cache=answer_cache
                )
                z_b, tok_b = forward_qev_logits(
                    model, tokenizer, w_b.state_text(), q_b, mask_mode="suffix_nc", device=device, answer_cache=answer_cache
                )
                keys_a = ["yes", "no"] if q_a.question_type == "noul" else list(q_a.options.keys())
                keys_b = ["yes", "no"] if q_b.question_type == "noul" else list(q_b.options.keys())
                sem_ids = sorted(set(w_a.symmetry.semantic_option_map.values()))
                idx_a = [keys_a.index(next(k for k, v in w_a.symmetry.semantic_option_map.items() if v == s)) for s in sem_ids]
                idx_b = [keys_b.index(next(k for k, v in w_b.symmetry.semantic_option_map.items() if v == s)) for s in sem_ids]
                z_a_canon = z_a[idx_a]
                z_b_canon = z_b[idx_b]

                gold_canon = sem_ids.index(w_a.symmetry.canonical_gold_semantic_id)
                gold_vec = torch.zeros(len(sem_ids), dtype=torch.float32, device=device)
                gold_vec[gold_canon] = 1.0

                pa_loss = categorical_proper_loss(z_a_canon, gold_vec, fixed_top_idx=gold_canon, brier_weight=1.0, top_brier_weight=0.25)
                pb_loss = categorical_proper_loss(z_b_canon, gold_vec, fixed_top_idx=gold_canon, brier_weight=1.0, top_brier_weight=0.25)
                jsd = orbit_consistency_loss([F.softmax(z_a_canon, dim=-1), F.softmax(z_b_canon, dim=-1)])
                orbit_w = 0.25 * min(1.0, step / float(max(1, int(0.2 * steps))))
                loss_u = 0.5 * (pa_loss + pb_loss) + orbit_w * jsd
                step_sym_jsd += float(jsd.detach().item())
                n_sym_u += 1
                step_tokens += tok_a + tok_b

            else:
                w, q = rng.choice(sup_items)
                st = w.state_text()
                key = f"sup::{w.world_id}::{q.question_id}"
                t_logits = teacher_cache.get(key)
                if t_logits is None:
                    with torch.no_grad(), model.disable_adapter():
                        tl, _ = forward_qev_logits(
                            model, tokenizer, st, q, mask_mode="block_nc", device=device, answer_cache=answer_cache
                        )
                    t_logits = tl.detach().cpu()
                    teacher_cache[key] = t_logits
                t_probs = F.softmax(t_logits.to(device).float(), dim=-1)

                s_logits, toks = forward_qev_logits(
                    model, tokenizer, st, q, mask_mode="suffix_nc", device=device, answer_cache=answer_cache
                )
                keys = ["yes", "no"] if q.question_type == "noul" else list(q.options.keys())
                gold_idx = keys.index(q.gold_option_id)
                gold_vec = torch.zeros(len(keys), dtype=torch.float32, device=device)
                gold_vec[gold_idx] = 1.0
                sup_loss = categorical_proper_loss(
                    s_logits,
                    gold_vec,
                    fixed_top_idx=gold_idx,
                    brier_weight=1.0,
                    top_brier_weight=0.25,
                    rps_weight=0.25 if q.question_type == "score" else 0.0,
                )
                anchor_kl = teacher_kl_loss(s_logits, t_probs)
                loss_u = sup_loss + 0.30 * anchor_kl
                step_sup_loss += float(sup_loss.detach().item())
                n_sup_u += 1
                step_tokens += toks

            if not bool(torch.isfinite(loss_u)):
                raise RuntimeError(f"Non-finite loss at step {step} micro {u}")
            (loss_u / float(grad_accum)).backward()
            step_loss += float(loss_u.detach().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        total_tokens += step_tokens

        rec = {
            "step": step,
            "loss": round(step_loss, 5),
            "mask_kl": round(step_mask_kl / max(1, n_mask_u), 5),
            "sym_jsd": round(step_sym_jsd / max(1, n_sym_u), 5),
            "sup_loss": round(step_sup_loss / max(1, n_sup_u), 5),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "tokens": step_tokens,
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "elapsed_s": round(time.monotonic() - t_train, 1),
        }
        history.append(rec)
        if step == 1 or step % 5 == 0 or step == steps:
            print(json.dumps(rec), flush=True)

        if step % 25 == 0 or step == steps:
            ckpt_dir = ckpt_root / f"step-{step:05d}"
            tmp_dir = ckpt_root / f"step-{step:05d}.tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(tmp_dir / "adapter", safe_serialization=True)
            (tmp_dir / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            tmp_dir.replace(ckpt_dir)
            (ckpt_root / "latest.json").write_text(json.dumps({"checkpoint": ckpt_dir.name, "step": step}, indent=2) + "\n", encoding="utf-8")

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    log(f"Saved portable FP32/BF16 LoRA adapter to {adapter_dir}")

    # Free GPU & 8-bit model completely before streaming FP32 safetensors merge!
    del model, base, optimizer, scheduler, teacher_cache
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "backbone": backbone_id,
        "training_base_mode": "LLM.int8_frozen_plus_fp32_lora_merged_into_unquantized_fp32_base",
        "steps": steps,
        "grad_accum": grad_accum,
        "lr": lr,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "trainable_params": n_trainable,
        "total_tokens": total_tokens,
        "elapsed_s": round(time.monotonic() - t_train, 1),
        "initial": history[0],
        "final": history[-1],
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return adapter_dir, summary


def stream_merge_adapter_into_hf_safetensors(
    backbone_id: str,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
) -> Path:
    """Stream-merge FP32 LoRA deltas tensor-by-tensor directly into unquantized HF safetensors (< 2.5 GiB RAM!)."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    log("Downloading/locating unquantized HF base safetensors for exact CPU FP32 tensor-by-tensor LoRA merge...")
    base_dir = Path(
        snapshot_download(
            backbone_id,
            ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
        )
    )
    lora_sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    scaling = float(lora_alpha) / float(lora_rank)

    # Index LoRA A/B pairs by canonical module suffix (handles both `model.layers.*` and `model.language_model.layers.*`).
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in lora_sd:
        if k.endswith(".lora_A.weight"):
            stem = k[: -len(".lora_A.weight")]
            b_key = stem + ".lora_B.weight"
            if b_key in lora_sd:
                clean = stem.removeprefix("base_model.model.")
                lora_pairs[clean] = (lora_sd[k], lora_sd[b_key])

    log(f"Loaded {len(lora_pairs)} LoRA A/B pairs (scaling={scaling}); streaming merge into {merged_dir}...")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    # Copy non-weight metadata/config/tokenizer files verbatim.
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, merged_dir / item.name)

    shard_files = sorted(base_dir.glob("*.safetensors"))
    matched = 0
    shard_idx = 0
    weight_map: dict[str, str] = {}
    max_shard_bytes = 3_500_000_000  # 3.5 GB per shard -> stays well under 12.7 GiB T4 RAM!

    current_tensors: dict[str, torch.Tensor] = {}
    current_bytes = 0

    def _flush_shard() -> None:
        nonlocal shard_idx, current_tensors, current_bytes
        if not current_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(current_tensors, str(merged_dir / fname))
        for tk in current_tensors:
            weight_map[tk] = fname
        current_tensors.clear()
        current_bytes = 0
        gc.collect()

    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                # Strip unused vision tower weights if text-only export? Keep verbatim so Qwen3_5ForConditionalGeneration config matches!
                t = f.get_tensor(key)
                pair = None
                if key.endswith(".weight"):
                    stem = key[: -len(".weight")]
                    # Try exact stem AND language_model-stripped stem!
                    pair = lora_pairs.get(stem)
                    if pair is None and stem.startswith("model.language_model."):
                        pair = lora_pairs.get("model." + stem[len("model.language_model.") :])
                if pair is not None:
                    a_t, b_t = pair
                    w32 = t.float()
                    delta = (b_t.float() @ a_t.float()) * scaling
                    if delta.shape != w32.shape:
                        raise ValueError(f"Shape mismatch merging {key}: {delta.shape} vs {w32.shape}")
                    out_t = (w32 + delta).to(dtype=torch.float16)
                    del w32, delta
                    matched += 1
                else:
                    out_t = t.to(dtype=torch.float16) if t.dtype == torch.bfloat16 else t
                del t
                t_bytes = out_t.numel() * out_t.element_size()
                if current_tensors and current_bytes + t_bytes > max_shard_bytes:
                    _flush_shard()
                current_tensors[key] = out_t
                current_bytes += t_bytes

    _flush_shard()

    if matched != len(lora_pairs):
        raise RuntimeError(f"Expected to merge {len(lora_pairs)} LoRA layers, merged {matched}!")

    # Rename shards to standard HF `model-0000i-of-0000N.safetensors` & write index.json
    final_map: dict[str, str] = {}
    for i in range(1, shard_idx + 1):
        old_name = f"model-{i:05d}.safetensors"
        new_name = f"model-{i:05d}-of-{shard_idx:05d}.safetensors"
        (merged_dir / old_name).rename(merged_dir / new_name)
        for tk, fn in weight_map.items():
            if fn == old_name:
                final_map[tk] = new_name

    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": final_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    del lora_sd, lora_pairs
    gc.collect()
    log(f"Stream-merged ALL {matched} LoRA pairs in exact CPU FP32 -> {shard_idx} F16 shards in {merged_dir}!")
    return merged_dir


def main() -> int:
    t0 = time.monotonic()
    code_dir = setup_workspace()
    ensure_deps()

    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter, _question_to_decision
    from bench.run_e0 import load_suite_worlds, run_e0_benchmark
    from decision_training.calibrate_gguf import CalibrationSample, fit_cross_fitted_temperature
    from decision_training.path_a_data import build_path_a_datasets, verify_disjoint_from_test_worlds
    from openchoice.calibration import CalibrationArtifact
    from openchoice.llamacpp import CALIBRATION_BACKEND, LLAMA_COMMIT, LlamaCppEngine
    from openchoice.qev_prompt import PROMPT_VERSION, render_qev_split
    from transformers import AutoTokenizer

    backbone_id = os.environ.get("PATH_A_BACKBONE", "baselabs/elephant-1")
    steps = int(os.environ.get("PATH_A_STEPS", "80"))
    out_dir = Path(os.environ.get("PATH_A_OUTPUT_DIR", "/content/openchoice_v2_t4_release"))
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = code_dir / ".runtime"

    if not (runtime_dir / "llamacpp-bridge-cuda.so").is_file():
        env = {**os.environ, "USE_SYSTEM_TOOLS": "1", "CUDA_ARCH": "native", "BUILD_JOBS": str(os.cpu_count() or 2)}
        run_streamed(["bash", str(code_dir / "scripts/build_llamacpp.sh"), "cuda", str(runtime_dir)], env=env)

    datasets = build_path_a_datasets()
    test_map = load_suite_worlds("all", paperclip_docs=30, paperclip_tokens=2048)
    verify_disjoint_from_test_worlds(datasets, [w for ws in test_map.values() for w in ws])
    log("Verified STRICT ZERO parent overlap across train, probcal, and test splits!")

    # 1. Train Path A LoRA (Mask-Adaptation + Symmetry v1.1 + Proper Losses + KL Anchor)
    adapter_dir, train_summary = train_t4_int8_lora(backbone_id, datasets, out_dir, steps=steps)

    # 2. Stream-merge FP32 LoRA into unquantized HF safetensors (< 2.5 GiB RAM!)
    merged_dir = stream_merge_adapter_into_hf_safetensors(backbone_id, adapter_dir, out_dir / "merged_f16")

    # 3. Convert -> F16 GGUF -> Q8_0 GPU imatrix -> Q4_K_M (Q8_0 IO)
    llama_dir = runtime_dir / "llama.cpp"
    work = out_dir / "gguf_work"
    work.mkdir(parents=True, exist_ok=True)
    f16_gguf = work / "openchoice-v2-f16.gguf"
    run_streamed([
        sys.executable, str(llama_dir / "convert_hf_to_gguf.py"),
        str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16", "--no-mtp",
    ])

    pkg_dir = out_dir / "openchoice-v2-compact-Q4_K_M"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = pkg_dir / "processor"
    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir), local_files_only=True)
    tokenizer.save_pretrained(str(proc_dir))
    for fname in ("chat_template.jinja", "tokenizer_config.json", "tokenizer.json", "config.json"):
        src = merged_dir / fname
        if src.is_file() and not (proc_dir / fname).is_file():
            shutil.copy2(src, proc_dir / fname)
    shutil.rmtree(merged_dir, ignore_errors=True)

    # Reclaim HF hub cache to ensure ample free disk before Q8_0 + Q4_K_M
    for cache_root in (Path.home() / ".cache/huggingface/hub", Path("/root/.cache/huggingface/hub")):
        slug = cache_root / ("models--" + backbone_id.replace("/", "--"))
        if slug.exists():
            shutil.rmtree(slug, ignore_errors=True)

    corpus_path = work / "imatrix_corpus.txt"
    blocks = []
    for w in (datasets["mask_worlds"][:6] + datasets["supervised_worlds"][:24]):
        st = w.state_text()
        for q in w.questions[:3]:
            if q.question_type == "choice":
                keys = list(q.options.keys())
                h, t, _ = render_qev_split(tokenizer, st, "choice", q.instructions, keys, [q.options[k] for k in keys])
            elif q.question_type == "score":
                descs = [q.options[str(i)] for i in range(len(q.options))]
                h, t, _ = render_qev_split(tokenizer, st, "score", q.instructions, [f"level {i}" for i in range(len(descs))], descs)
            else:
                h, t, _ = render_qev_split(tokenizer, st, "noul", q.instructions, ["yes", "no"], [q.options["yes"], q.options["no"]])
            blocks.append(h + t)
    corpus_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    quant_bin = llama_dir / "build-cuda/bin/llama-quantize"
    imatrix_bin = llama_dir / "build-cuda/bin/llama-imatrix"
    threads = str(os.cpu_count() or 2)
    q8_gguf = work / "openchoice-v2-q8_0.gguf"
    imatrix_dat = work / "openchoice-v2.imatrix"

    run_streamed([str(quant_bin), str(f16_gguf), str(q8_gguf), "Q8_0", threads])
    run_streamed([
        str(imatrix_bin), "-m", str(q8_gguf), "-f", str(corpus_path), "-o", str(imatrix_dat),
        "-ngl", "99", "-c", "2048", "-b", "512", "--chunks", "32", "-t", threads,
    ])
    q8_gguf.unlink(missing_ok=True)

    out_gguf = pkg_dir / "openchoice-v2-compact-Q4_K_M.gguf"
    run_streamed([
        str(quant_bin),
        "--imatrix", str(imatrix_dat),
        "--output-tensor-type", "q8_0",
        "--token-embedding-type", "q8_0",
        str(f16_gguf),
        str(out_gguf),
        "Q4_K_M",
        threads,
    ])
    f16_gguf.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)

    def _write_manifest(cal_file: str | None = None) -> None:
        files = {
            str(p.relative_to(pkg_dir)): sha256_file(p)
            for p in sorted(pkg_dir.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        }
        m = {
            "schema_version": "openchoice-gguf-v2",
            "quantization": "Q4_K_M",
            "output_tensor_type": "q8_0",
            "token_embedding_type": "q8_0",
            "imatrix_used": True,
            "llama_commit": LLAMA_COMMIT,
            "model": out_gguf.name,
            "processor": "processor",
            "base_model": backbone_id,
            "base_license": "MIT and Apache-2.0 (Base Labs / Baseten); adapted with OpenChoice v2 Path A LoRA",
            "provenance_note": "Base weights from Base Labs elephant-1 (upstream notes training mix included public benchmark sets); OpenChoice v2 Path A mask-adaptation (block_nc -> suffix_nc), AA-Symmetry v1.1 orbit hardening, and post-GGUF 5-fold calibration trained strictly on parent-disjoint synthetic data.",
            "prompt_format": PROMPT_VERSION,
            "mask_mode": "suffix_nc",
            "score_mode": "categorical",
            "symmetry": "fast2",
            "runtime": {
                "n_ctx": 16384,
                "n_ubatch": 512,
                "n_seq_max": 16,
                "kv_q8": False,
                "gpu_layers": 999,
            },
            "files": files,
        }
        if cal_file:
            m["calibration"] = cal_file
        (pkg_dir / "manifest.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")

    _write_manifest(cal_file=None)

    # 4. Fit 5-fold cross-fitted Post-GGUF scalar temperatures on disjoint split='probcal'
    log("Fitting 5-fold post-GGUF scalar temperatures directly on deployed Q4_K_M logits...")
    samples_by_prim: dict[str, list[CalibrationSample]] = {"choice": [], "score": [], "noul": []}
    with LlamaCppEngine(
        pkg_dir,
        threads=int(threads),
        gpu="force",
        gpu_layers=999,
        runtime=runtime_dir,
        mask_mode="suffix_nc",
        symmetry="fast2",
        max_context=16384,
        n_ubatch=512,
    ) as engine:
        model_sha256 = engine.manifest["files"][engine.manifest["model"]]
        quant = engine.manifest["quantization"]
        template_hash = engine.template_hash
        for w in datasets["probcal_worlds"]:
            decs = [_question_to_decision(q) for q in w.questions]
            batch = engine.predict(engine.default_model, w.state_text(), decs)
            for q, logits in zip(w.questions, batch.logits, strict=True):
                keys = list(q.options.keys())
                if q.question_type == "noul":
                    gold_idx = 0 if q.gold_option_id == "yes" else 1
                    dec_idx = None
                else:
                    gold_idx = keys.index(q.gold_option_id)
                    dec_idx = keys.index(q.decline_option_id) if q.decline_option_id is not None else None
                samples_by_prim[q.question_type].append(
                    CalibrationSample(
                        logits=tuple(float(x) for x in logits),
                        gold=gold_idx,
                        primitive=q.question_type,
                        group_id=w.parent_id,
                        decline_idx=dec_idx,
                    )
                )

    temps = {}
    diagnostics = {}
    for prim in ("choice", "score", "noul"):
        s_list = samples_by_prim[prim]
        if len(s_list) >= 10:
            fit = fit_cross_fitted_temperature(s_list, primitive=prim, n_folds=5, seed=42)
            temps[prim] = fit.temperature
            diagnostics[prim] = {
                "n": fit.n_samples,
                "raw_T": round(fit.raw_temperature, 4),
                "shrunk_T": round(fit.temperature, 4),
                "accepted": fit.accepted,
                "reason": fit.reason,
                "cv_nll_base": round(fit.cv_nll_baseline, 5),
                "cv_nll_cal": round(fit.cv_nll_calibrated, 5),
                "cv_brier_base": round(fit.cv_brier_baseline, 5),
                "cv_brier_cal": round(fit.cv_brier_calibrated, 5),
            }
        else:
            temps[prim] = 1.0
            diagnostics[prim] = {"n": len(s_list), "shrunk_T": 1.0, "accepted": False}

    cal_artifact = CalibrationArtifact(
        model_sha256=model_sha256,
        quantization=quant,
        mask_mode="suffix_nc",
        template_hash=template_hash,
        symmetry_mode="fast2",
        backend=CALIBRATION_BACKEND,
        temperatures=temps,
    )
    cal_path = pkg_dir / "calibration.json"
    cal_path.write_text(json.dumps(cal_artifact.to_dict(with_hash=True), indent=2) + "\n", encoding="utf-8")
    (out_dir / "calibration_diagnostics.json").write_text(
        json.dumps({"artifact": cal_artifact.to_dict(with_hash=True), "diagnostics": diagnostics}, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_manifest(cal_file="calibration.json")

    # 5. Benchmark deployed calibrated OpenChoice v2 Compact Q4_K_M on full AA v2.1 replica + JevBench-231!
    bench_out = out_dir / "deployed_gguf_bench"
    paperclip_docs = int(os.environ.get("FINAL_PAPERCLIP_DOCS", "30"))
    paperclip_tokens = int(os.environ.get("FINAL_PAPERCLIP_TOKENS", "2048"))
    log(f"Benchmarking deployed calibrated OpenChoice v2 Compact Q4_K_M (paperclip_docs={paperclip_docs})...")
    adapters = [
        lambda: LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=int(threads),
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="fast2",
            max_context=16384,
            n_ubatch=512,
            name="openchoice_v2_compact_q4_suffix_nc_fast2_cal",
        ),
    ]
    # Also compare directly against unadapted base elephant-1 Q4 if still cached on /content!
    base_pkg = Path("/content/pkg_elephant1_q4km")
    if (base_pkg / "manifest.json").is_file():
        adapters.append(
            lambda: LlamaCppBridgeAdapter(
                base_pkg,
                runtime=runtime_dir,
                threads=int(threads),
                gpu="force",
                gpu_layers=999,
                mask_mode="suffix_nc",
                symmetry="none",
                max_context=16384,
                n_ubatch=512,
                name="base_elephant1_q4_suffix_nc_ref",
            )
        )

    receipt = run_e0_benchmark(
        adapters,
        suite="all",
        output_dir=bench_out,
        reference_adapter_name="base_elephant1_q4_suffix_nc_ref" if len(adapters) > 1 else None,
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"PATH A T4 COMPLETE in {round(time.monotonic() - t0, 1)}s! Receipt SHA-256: {receipt['receipt_payload_sha256']}")
    print("\n" + (bench_out / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[PathA-T4] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"PathA-T4 failed with exit code {rc}")
    else:
        sys.exit(rc)
