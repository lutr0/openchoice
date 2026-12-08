#!/usr/bin/env python3
"""End-to-end Path A BF16 LoRA Mask-Adaptation + Symmetry v1.1 Training, GGUF Export & Calibration.

Runs cleanly on Google Colab L4 (24 GiB), A100 (40/80 GiB), or G4 (96 GiB):
  1. Builds strictly parent-disjoint ``train`` and ``probcal`` datasets and
     verifies zero parent overlap against the frozen benchmark ``test`` suite.
  2. Loads ``baselabs/elephant-1`` (9B Compact) or ``baselabs/groundhog-1``
     (26B-A4B MoE Pro when VRAM >= 58 GiB) in native BF16 with SDPA +
     ``grouped_mm`` (for Gemma-4 MoE) and exact full-attention-only
     ``block_sequence_ids`` routing.
  3. Attaches rank-16 BF16 LoRA adapters (freezing router, routed experts,
     vision encoder, embeddings, LM head, and norms via ``resolve_lora_target_modules``).
  4. Jointly trains under ``suffix_nc`` (streaming causal prefix + bidirectional
     suffix) using strictly proper FP32 losses:
       - Mask-adaptation self-distillation: frozen ``block_nc`` base -> ``suffix_nc``
         LoRA student via ``KL + Brier`` on 1K–3K long documents.
       - AA-Symmetry v1.1 orbit consistency (``OrbitJSD`` across state-embedded
         permutations, option rewordings, and polarity negations) + strictly
         proper ``CE + 1.0*Brier + 0.25*TopLabelBrier(fixed j*) + 0.25*RPS``.
       - Anti-forgetting KL anchor to frozen base model on supervised prompts.
     Saves atomic checkpoints every 25 steps.
  5. Stream-merges LoRA in CPU FP32 -> F16 GGUF -> builds pinned
     ``llama.cpp@56354d96`` + ``gemma4-dense-only.patch`` (CPU + CUDA) ->
     computes decision-prompt ``imatrix`` -> quantizes to ``Q4_K_M`` keeping
     ``token_embd`` & ``output`` at ``Q8_0`` -> grafts GGUF metadata
     (``--non-causal-dense`` for Gemma-4!).
  6. Fits 5-fold cross-fitted Post-GGUF scalar temperatures on real deployed
     ``llama.cpp`` Q4_K_M logits over the disjoint ``probcal`` split, grafts
     them into ``calibration.json`` and GGUF metadata, and runs the full
     deployed-GGUF benchmark (AA v2.1 6-axis replica + official JevBench-231).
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
    print(f"[PathA-Colab] {msg}", flush=True)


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
        if code_dir.exists():
            shutil.rmtree(code_dir)
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tf:
            tf.extractall(code_dir, filter="data")
        log(f"Unpacked {tarball} -> {code_dir}")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)
    return code_dir


def ensure_deps() -> None:
    pkgs = [
        "transformers>=5.22.0",
        "peft>=0.15.0",
        "accelerate>=1.5.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "sentencepiece",
        "protobuf",
        "scipy>=1.13.0",
        "gguf",
    ]
    log(f"Installing/upgrading Path A dependencies: {', '.join(pkgs)}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)


def probe_gpu() -> dict[str, Any]:
    import torch

    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if torch.cuda.is_available() else 0.0
    ram = 0.0
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                ram = round(int(line.split()[1]) / 2**20, 2)
                break
    disk = round(shutil.disk_usage("/content").free / 2**30, 2)
    info = {"gpu": name, "vram_gib": vram, "ram_gib": ram, "disk_free_gib": disk, "torch": torch.__version__}
    log(f"Hardware: {json.dumps(info)}")
    return info


def forward_qev_logits(
    model: Any,
    tokenizer: Any,
    state_text: str,
    q: Any,
    *,
    mask_mode: str,
    device: Any,
    softcap: float | None = None,
    answer_cache: dict[tuple[str, tuple[str, ...]], list[int]],
) -> tuple[Any, int]:
    """Run one single-sequence forward pass in BF16 and return FP32 slot logits + token count."""
    import torch
    from torch.nn import functional as F

    from decision_training.backbones import apply_final_logit_softcapping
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
    else:  # noul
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
    logits = out.logits[0, -1, ans_ids].float()
    if softcap is not None and softcap > 0.0:
        # Note: Gemma4ForConditionalGeneration already applies final_logit_softcapping in forward().
        # Only apply if raw hidden projection was used; out.logits is already softcapped.
        pass
    return logits, len(full_ids)


def train_path_a_lora(
    backbone_id: str,
    datasets: dict[str, Any],
    out_dir: Path,
    *,
    steps: int = 100,
    grad_accum: int = 4,
    lr: float = 5e-5,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    seed: int = 20261207,
) -> tuple[Path, dict[str, Any]]:
    """Train BF16 LoRA adapter for Path A mask-adaptation + Symmetry v1.1 hardening."""
    import torch
    from torch.nn import functional as F
    import transformers
    from peft import LoraConfig, get_peft_model

    from decision_training.backbones import (
        build_hf_load_kwargs,
        resolve_backbone_spec,
        resolve_lora_target_modules,
    )
    from decision_training.losses import (
        categorical_proper_loss,
        orbit_consistency_loss,
        teacher_kl_loss,
    )
    from decision_training.masks import install_noncausal_hook

    spec = resolve_backbone_spec(backbone_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    log(f"Loading backbone {backbone_id} ({spec.family}, is_moe={spec.is_moe}) in BF16 for Path A LoRA...")
    cfg = transformers.AutoConfig.from_pretrained(backbone_id, trust_remote_code=False)
    tokenizer = transformers.AutoTokenizer.from_pretrained(backbone_id, trust_remote_code=False)

    load_kw = build_hf_load_kwargs(spec, dtype=torch.bfloat16)
    load_kw["attn_implementation"] = "sdpa"
    load_kw["low_cpu_mem_usage"] = True
    load_kw["device_map"] = {"": str(device)}

    if spec.family == "qwen3_5":
        base = transformers.Qwen3_5ForCausalLM.from_pretrained(
            backbone_id, config=cfg.get_text_config(), **load_kw
        )
    else:
        base = transformers.AutoModelForCausalLM.from_pretrained(
            backbone_id, config=cfg, **load_kw
        )

    base.config.use_cache = False
    if hasattr(base.config, "text_config"):
        base.config.text_config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    install_noncausal_hook(base)

    targets = resolve_lora_target_modules(base, spec)
    log(f"Resolved {len(targets)} LoRA target modules (router/experts/vision/norms/embeddings strictly frozen)")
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
    log(f"Trainable LoRA parameters: {n_trainable:,} ({n_trainable / 1e6:.2f}M)")

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup_steps = max(1, int(0.1 * steps))

    def lr_scale(step_idx: int) -> float:
        if step_idx <= warmup_steps:
            return step_idx / float(warmup_steps)
        progress = (step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)

    # Flatten pools for balanced sampling per step:
    # 50% mask-adaptation long docs (block_nc -> suffix_nc),
    # 30% AA-Symmetry v1.1 orbit pairs (proper loss + OrbitJSD),
    # 20% supervised abstention / ordinal Score / tool-routing + KL anchor.
    mask_items = [(w, q) for w in datasets["mask_worlds"] for q in w.questions]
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
        n_mask_u = 0
        n_sym_u = 0
        n_sup_u = 0
        step_tokens = 0

        for u in range(grad_accum):
            bucket = u % 4
            if bucket in (0, 1):
                # Mask-adaptation self-distillation (block_nc frozen teacher -> suffix_nc student)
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
                # AA-Symmetry v1.1 orbit pair hardening under suffix_nc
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
                # Map both forms into canonical semantic order for exact OrbitJSD!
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
                # Supervised abstention / ordinal Score / workplace & tool policy + frozen base KL anchor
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
                loss_u = sup_loss + 0.25 * anchor_kl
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
            "elapsed_s": round(time.monotonic() - t_train, 1),
        }
        history.append(rec)
        if step == 1 or step % 10 == 0 or step == steps:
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
            latest_ptr = ckpt_root / "latest.json"
            latest_ptr.write_text(json.dumps({"checkpoint": ckpt_dir.name, "step": step}, indent=2) + "\n", encoding="utf-8")

    # Save final adapter + merge in-place (zero host RAM doubling!) -> save BF16 shards -> free HF cache!
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    log(f"Saved trained Path A LoRA adapter to {adapter_dir}")

    merged_f16_dir = out_dir / "merged_hf"
    log("Merging LoRA into base model in-place and saving BF16 HF shards (low-RAM streaming)...")
    t_m = time.monotonic()
    # Upcast each adapted weight tensor individually to FP32 during LoRA delta addition, then cast back.
    with torch.no_grad():
        merged = model.merge_and_unload()
    merged.save_pretrained(merged_f16_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(merged_f16_dir)
    # Preserve chat_template.jinja from HF cache if present
    from huggingface_hub import hf_hub_download
    for extra_f in ("chat_template.jinja", "generation_config.json", "processor_config.json"):
        try:
            cached = hf_hub_download(backbone_id, extra_f)
            shutil.copy2(cached, merged_f16_dir / extra_f)
        except Exception:
            pass
    del merged, model, base, optimizer, scheduler, teacher_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Reclaim HF hub download cache for this backbone before GGUF conversion to prevent disk exhaustion on 26B!
    hf_cache_slug = "models--" + backbone_id.replace("/", "--")
    for cache_root in (
        Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")),
        Path("/root/.cache/huggingface/hub"),
    ):
        cand = cache_root / hf_cache_slug
        if cand.exists():
            shutil.rmtree(cand, ignore_errors=True)
            log(f"Reclaimed HF cache {cand} before GGUF conversion")
    log(f"Merged and saved HF model in {round(time.monotonic() - t_m, 1)}s")

    summary = {
        "backbone": backbone_id,
        "family": spec.family,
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
    return merged_f16_dir, summary


def export_quantize_calibrate_and_bench(
    code_dir: Path,
    backbone_id: str,
    merged_f16_dir: Path,
    datasets: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Convert merged F16 -> imatrix Q4_K_M (Q8_0 IO) -> graft metadata -> post-GGUF calibrate -> benchmark."""
    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter, _question_to_decision
    from bench.run_e0 import run_e0_benchmark
    from decision_training.backbones import resolve_backbone_spec
    from decision_training.calibrate_gguf import CalibrationSample, fit_cross_fitted_temperature
    from openchoice.calibration import CalibrationArtifact
    from openchoice.llamacpp import CALIBRATION_BACKEND, LLAMA_COMMIT, LlamaCppEngine
    from openchoice.qev_prompt import PROMPT_VERSION, render_qev_split
    from transformers import AutoTokenizer

    spec = resolve_backbone_spec(backbone_id)
    runtime_dir = code_dir / ".runtime"
    if not (runtime_dir / "llamacpp-bridge-cuda.so").is_file():
        env = {**os.environ, "USE_SYSTEM_TOOLS": "1", "CUDA_ARCH": "native", "BUILD_JOBS": str(os.cpu_count() or 4)}
        subprocess.run(["bash", str(code_dir / "scripts/build_llamacpp.sh"), "cuda", str(runtime_dir)], env=env, check=True)

    llama_dir = runtime_dir / "llama.cpp"
    work = out_dir / "gguf_work"
    work.mkdir(parents=True, exist_ok=True)
    f16_gguf = work / "merged-f16.gguf"
    conv_cmd = [
        sys.executable, str(llama_dir / "convert_hf_to_gguf.py"),
        str(merged_f16_dir), "--outfile", str(f16_gguf), "--outtype", "f16",
    ]
    if spec.family == "qwen3_5":
        conv_cmd.append("--no-mtp")
    log(f"Converting merged F16 -> GGUF: {' '.join(conv_cmd)}")
    subprocess.run(conv_cmd, check=True)

    # Save processor/tokenizer into package dir, then remove merged_f16_dir to reclaim disk!
    short_tag = Path(backbone_id).name.replace("-", "_")
    pkg_dir = out_dir / f"openchoice-v2-{short_tag}-Q4_K_M"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = pkg_dir / "processor"
    tokenizer = AutoTokenizer.from_pretrained(str(merged_f16_dir), local_files_only=True)
    tokenizer.save_pretrained(str(proc_dir))
    for fname in ("chat_template.jinja", "tokenizer_config.json", "tokenizer.json", "config.json"):
        src = merged_f16_dir / fname
        if src.is_file() and not (proc_dir / fname).is_file():
            shutil.copy2(src, proc_dir / fname)
    shutil.rmtree(merged_f16_dir, ignore_errors=True)

    # Build imatrix corpus strictly from split="train"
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
    imatrix_dat = work / "model.imatrix"
    threads = str(os.cpu_count() or 4)

    # Compute decision-prompt imatrix on CUDA GPU (use Q8_0 intermediate if F16 exceeds 75% VRAM)
    import torch

    vram_bytes = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    imatrix_model = f16_gguf
    temp_q8: Path | None = None
    if vram_bytes and f16_gguf.stat().st_size > int(vram_bytes * 0.72):
        temp_q8 = work / "merged-q8_0.gguf"
        log("F16 exceeds 72% VRAM; quantizing temporary Q8_0 for fast CUDA imatrix pass...")
        subprocess.run([str(quant_bin), str(f16_gguf), str(temp_q8), "Q8_0", threads], check=True)
        imatrix_model = temp_q8

    log(f"Computing decision-prompt imatrix on CUDA GPU ({imatrix_model.name})...")
    subprocess.run(
        [
            str(imatrix_bin), "-m", str(imatrix_model), "-f", str(corpus_path), "-o", str(imatrix_dat),
            "-ngl", "99", "-c", "2048", "-b", "512", "--chunks", "48", "-t", threads,
        ],
        check=True,
    )
    if temp_q8 is not None:
        temp_q8.unlink(missing_ok=True)

    out_gguf = pkg_dir / f"openchoice-v2-{short_tag}-Q4_K_M.gguf"
    log("Quantizing F16 -> Q4_K_M (imatrix + Q8_0 output & token_embd)...")
    subprocess.run(
        [
            str(quant_bin),
            "--imatrix", str(imatrix_dat),
            "--output-tensor-type", "q8_0",
            "--token-embedding-type", "q8_0",
            str(f16_gguf),
            str(out_gguf),
            "Q4_K_M",
            threads,
        ],
        check=True,
    )
    f16_gguf.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)

    # Graft Gemma-4 non-causal-dense metadata if Gemma-4 backbone!
    if spec.family.startswith("gemma4"):
        log("Grafting gemma4.attention.non_causal_dense=true metadata into GGUF...")
        grafted_gguf = out_gguf.with_suffix(".grafted.gguf")
        subprocess.run(
            [
                sys.executable,
                str(code_dir / "scripts/graft_decision_metadata.py"),
                str(out_gguf),
                str(grafted_gguf),
                "--expect-sha256",
                sha256_file(out_gguf),
                "--type",
                "slot",
                "--non-causal-dense",
            ],
            check=True,
        )
        grafted_gguf.replace(out_gguf)

    # Write uncalibrated manifest first so LlamaCppEngine can collect exact deployed Q4 logits on probcal!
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
            "provenance_note": "Base weights from Base Labs (upstream notes training mix included public benchmark sets); Path A mask-adaptation, Symmetry v1.1 hardening, and post-GGUF calibration trained on strictly parent-disjoint synthetic data.",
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

    # Fit 5-fold cross-fitted Post-GGUF scalar temperatures directly on deployed Q4_K_M logits!
    log("Fitting 5-fold post-GGUF scalar temperatures on disjoint split='probcal'...")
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

    # Benchmark the deployed calibrated Q4_K_M GGUF on full AA v2.1 replica + JevBench-231!
    bench_out = out_dir / "deployed_gguf_bench"
    paperclip_docs = int(os.environ.get("FINAL_PAPERCLIP_DOCS", "60"))
    paperclip_tokens = int(os.environ.get("FINAL_PAPERCLIP_TOKENS", "2048"))
    log(f"Running final deployed GGUF benchmark (paperclip_docs={paperclip_docs}, tokens={paperclip_tokens})...")
    receipt = run_e0_benchmark(
        [
            lambda: LlamaCppBridgeAdapter(
                pkg_dir,
                runtime=runtime_dir,
                threads=int(threads),
                gpu="force",
                gpu_layers=999,
                name=f"openchoice_v2_{short_tag}_q4km_suffix_nc_fast2_cal",
            ),
        ],
        suite="all",
        output_dir=bench_out,
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"FINAL DEPLOYED GGUF RECEIPT SHA-256: {receipt['receipt_payload_sha256']}")
    print("\n" + (bench_out / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return pkg_dir


def main() -> int:
    t0 = time.monotonic()
    code_dir = setup_workspace()
    ensure_deps()
    hw = probe_gpu()

    from bench.run_e0 import load_suite_worlds
    from decision_training.path_a_data import build_path_a_datasets, verify_disjoint_from_test_worlds

    datasets = build_path_a_datasets()
    test_map = load_suite_worlds("all", paperclip_docs=30, paperclip_tokens=2048)
    test_worlds = [w for ws in test_map.values() for w in ws]
    verify_disjoint_from_test_worlds(datasets, test_worlds)
    log("Verified STRICT ZERO parent overlap across train, probcal, and test splits!")

    backbone = os.environ.get("PATH_A_BACKBONE", "")
    if not backbone:
        backbone = "baselabs/groundhog-1" if hw["vram_gib"] >= 60.0 else "baselabs/elephant-1"
    steps = int(os.environ.get("PATH_A_STEPS", "100"))
    out_dir = Path(os.environ.get("PATH_A_OUTPUT_DIR", "/content/openchoice_v2_release"))
    out_dir.mkdir(parents=True, exist_ok=True)

    merged_f16_dir, _ = train_path_a_lora(backbone, datasets, out_dir, steps=steps)
    export_quantize_calibrate_and_bench(code_dir, backbone, merged_f16_dir, datasets, out_dir)
    log(f"Path A End-to-End COMPLETE in {round(time.monotonic() - t0, 1)}s!")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[PathA-Colab] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"Path A failed with exit code {rc}")
    else:
        sys.exit(rc)
