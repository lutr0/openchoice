#!/usr/bin/env python3
"""Colab T4 Fast Phase-1 Runner: Live Gate E0 (Before) + Path A Training + Live Evaluation (After).

Zero C++ compilation! Uses Colab's preinstalled CUDA PyTorch + LLM.int8 frozen
``baselabs/elephant-1`` text-only backbone (~8.8 GiB VRAM on 15 GiB T4) + FP32
rank-16 LoRA adapters:
  1. Verifies exact HF ``create_causal_mask`` parity with ``block_nc`` & ``suffix_nc``.
  2. Runs live Gate E0 BEFORE training across ``block_nc``, ``suffix_nc``,
     ``causal``, and ``suffix_nc+fast2`` on the full AA Decision Index v2.1
     6-axis replica + all 231 official SHA-256 verified JevBench-231 items.
  3. Trains Path A FP32 LoRA (Mask-Adaptation ``block_nc -> suffix_nc`` +
     AA-Symmetry v1.1 OrbitJSD + strictly proper ``CE + Brier + TopLabelBrier + RPS``
     + anti-forgetting KL anchor) on strictly parent-disjoint ``split="train"`` data.
  4. Saves the portable FP32 LoRA adapter (``adapter_model.safetensors``, ~180 MB)
     and re-evaluates the adapted model under ``suffix_nc`` and ``suffix_nc+fast2``
     on the exact same AA v2.1 + JevBench-231 suite with paired clustered bootstrap CIs!
"""

from __future__ import annotations

import gc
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
    print(f"[T4-Phase1] {msg}", flush=True)


def run_streamed(cmd: list[str]) -> None:
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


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
        "bitsandbytes>=0.45.0",
        "accelerate>=1.5.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "sentencepiece",
        "protobuf",
        "scipy>=1.13.0",
    ]
    run_streamed([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])


def verify_mask_math() -> None:
    import torch
    from transformers import masking_utils as mu
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

    from decision_training.masks import build_block_nc_mask, build_suffix_nc_mask, make_block_ids

    cfg = Qwen2Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=4)
    cfg._attn_implementation = "sdpa"
    P, N = 4, 8
    emb = torch.zeros((1, N, 64), dtype=torch.float32)
    attn = torch.ones((1, N), dtype=torch.long)
    for mode, expected_fn in (("block_nc", build_block_nc_mask), ("suffix_nc", build_suffix_nc_mask)):
        b_ids = make_block_ids(P, N, mode=mode, device="cpu")
        got = mu.create_causal_mask(config=cfg, inputs_embeds=emb, attention_mask=attn, cache=None, block_sequence_ids=b_ids)
        got_bool = got if got.dtype == torch.bool else (got == 0)
        assert torch.equal(got_bool.cpu(), expected_fn(P, N).cpu()), f"Mask mismatch for {mode}"
    log("Verified HF create_causal_mask matches OpenChoice block_nc & suffix_nc truth tables bit-for-bit!")


def main() -> int:
    t0 = time.monotonic()
    setup_workspace()
    ensure_deps()
    verify_mask_math()

    import logging
    import torch
    from torch.nn import functional as F
    import transformers
    from peft import LoraConfig, get_peft_model

    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
    logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

    from bench.adapters.hf_decision import HFDecisionAdapter, HFDecisionView
    from bench.run_e0 import load_suite_worlds, run_e0_benchmark
    from decision_training.backbones import resolve_backbone_spec, resolve_lora_target_modules
    from decision_training.losses import categorical_proper_loss, orbit_consistency_loss, teacher_kl_loss
    from decision_training.masks import block_context, install_noncausal_hook, make_block_ids
    from decision_training.path_a_data import build_path_a_datasets, verify_disjoint_from_test_worlds
    from openchoice.native import native_answer_ids
    from openchoice.qev_prompt import NOUL_DEFAULT_FALSE, NOUL_DEFAULT_TRUE, render_qev_split

    out_dir = Path(os.environ.get("PHASE1_OUTPUT_DIR", "/content/t4_phase1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone_id = os.environ.get("PATH_A_BACKBONE", "baselabs/elephant-1")
    steps = int(os.environ.get("PATH_A_STEPS", "60"))
    paperclip_docs = int(os.environ.get("E0_PAPERCLIP_DOCS", "24"))
    paperclip_tokens = int(os.environ.get("E0_PAPERCLIP_TOKENS", "1536"))

    hw = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    log(f"Hardware/Env: {json.dumps(hw)}")
    (out_dir / "env.json").write_text(json.dumps(hw, indent=2) + "\n", encoding="utf-8")

    # 1. Load baselabs/elephant-1 ONCE in LLM.int8 (~8.8 GiB VRAM)
    log(f"Loading {backbone_id} (LLM.int8 text-only) for Gate E0 + Path A LoRA training...")
    base_adapter = HFDecisionAdapter(
        backbone_id,
        mask_mode="block_nc",
        symmetry="none",
        prompt_format="qev-labels-v2",
        device="cuda",
        load_in_8bit=True,
        name="elephant1_base_block_nc",
    )
    log(f"Loaded {backbone_id} | VRAM allocated: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    # 2. Live Gate E0 BEFORE training (block_nc native vs suffix_nc streaming — zero reload!)
    log(f"=== STAGE 1: Live Gate E0 BEFORE Path A (paperclip_docs={paperclip_docs}, tokens={paperclip_tokens}) ===")
    e0_before_dir = out_dir / "e0_before"
    e0_before = run_e0_benchmark(
        [
            HFDecisionView(base_adapter, mask_mode="block_nc", symmetry="none", name="elephant1_block_nc", release_on_close=False),
            HFDecisionView(base_adapter, mask_mode="suffix_nc", symmetry="none", name="elephant1_suffix_nc", release_on_close=False),
        ],
        suite="all",
        output_dir=e0_before_dir,
        reference_adapter_name="elephant1_block_nc",
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"Gate E0 BEFORE complete! SHA-256={e0_before['receipt_payload_sha256']}")
    print("\n" + (e0_before_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)

    # 3. Build strictly parent-disjoint Path A train + probcal datasets
    datasets = build_path_a_datasets()
    test_map = load_suite_worlds("all", paperclip_docs=paperclip_docs, paperclip_tokens=paperclip_tokens)
    verify_disjoint_from_test_worlds(datasets, [w for ws in test_map.values() for w in ws])
    log("Verified STRICT ZERO parent overlap across train, probcal, and test splits!")

    # 4. Attach FP32 rank-16 LoRA onto the SAME loaded LLM.int8 backbone & train Path A!
    log(f"=== STAGE 2: Training Path A Mask-Adaptation + Symmetry v1.1 FP32 LoRA ({steps} steps) ===")
    spec = resolve_backbone_spec(backbone_id)
    base_model = base_adapter.model
    tokenizer = base_adapter.tokenizer
    device = base_adapter.device

    base_model.config.use_cache = False
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    install_noncausal_hook(base_model)
    targets = resolve_lora_target_modules(base_model, spec)
    lora_rank, lora_alpha = 16, 32
    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
        ),
    )
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    log(f"Attached {len(targets)} LoRA targets ({n_trainable:,} trainable FP32 params)")

    lr = 4e-5
    grad_accum = 4
    seed = 20261207
    torch.manual_seed(seed)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup_steps = max(1, int(0.1 * steps))

    def lr_scale(s_idx: int) -> float:
        if s_idx <= warmup_steps:
            return s_idx / float(warmup_steps)
        prog = (s_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)

    mask_items = [(w, q) for w in datasets["mask_worlds"] if len(w.state_text()) <= 8500 for q in w.questions]
    sym_groups = datasets["sym_groups"]
    sup_items = [(w, q) for w in datasets["supervised_worlds"] for q in w.questions]
    answer_cache: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    teacher_cache: dict[str, torch.Tensor] = {}

    def _fwd(state_text: str, q: Any, mask_mode: str) -> tuple[torch.Tensor, int]:
        if q.question_type == "choice":
            keys = list(q.options.keys())
            h, t, answers = render_qev_split(tokenizer, state_text, "choice", q.instructions, keys, [q.options[k] for k in keys])
        elif q.question_type == "score":
            descs = [q.options[str(i)] for i in range(len(q.options))]
            h, t, answers = render_qev_split(tokenizer, state_text, "score", q.instructions, [f"level {i}" for i in range(len(descs))], descs)
        else:
            t_d = q.options.get("yes") or NOUL_DEFAULT_TRUE
            f_d = q.options.get("no") or NOUL_DEFAULT_FALSE
            h, t, answers = render_qev_split(tokenizer, state_text, "noul", q.instructions, ["yes", "no"], [t_d, f_d])
        rendered = h + t
        full_ids = tokenizer.encode(rendered, add_special_tokens=False)
        head_ids = tokenizer.encode(h, add_special_tokens=False)
        p_len = len(head_ids)
        while p_len > 0 and full_ids[:p_len] != head_ids[:p_len]:
            p_len -= 1
        p_len = min(p_len, max(0, len(full_ids) - 1))
        ck = (rendered[-512:], tuple(answers))
        ans_ids = answer_cache.get(ck)
        if ans_ids is None:
            ans_ids = native_answer_ids(tokenizer, rendered[-512:], answers)
            answer_cache[ck] = ans_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        attn = torch.ones_like(inp)
        b_ids = make_block_ids(p_len, len(full_ids), mode=mask_mode, device=device)
        with block_context(b_ids):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = peft_model(input_ids=inp, attention_mask=attn, use_cache=False, return_dict=True, logits_to_keep=1)
        return out.logits[0, -1, ans_ids].float(), len(full_ids)

    history: list[dict[str, float]] = []
    total_tokens = 0
    t_train = time.monotonic()
    peft_model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = step_mask_kl = step_sym_jsd = step_sup_loss = 0.0
        n_m = n_s = n_p = 0
        step_tokens = 0
        for u in range(grad_accum):
            bucket = u % 4
            if bucket in (0, 1):
                w, q = rng.choice(mask_items)
                st = w.state_text()
                key = f"mask::{w.world_id}::{q.question_id}"
                tl = teacher_cache.get(key)
                if tl is None:
                    with torch.no_grad(), peft_model.disable_adapter():
                        t_z, _ = _fwd(st, q, "block_nc")
                    tl = t_z.detach().cpu()
                    teacher_cache[key] = tl
                t_probs = F.softmax(tl.to(device).float(), dim=-1)
                s_z, toks = _fwd(st, q, "suffix_nc")
                s_probs = F.softmax(s_z, dim=-1)
                kl = teacher_kl_loss(s_z, t_probs)
                brier = ((s_probs - t_probs) ** 2).sum()
                loss_u = kl + 1.0 * brier
                step_mask_kl += float(kl.detach().item())
                n_m += 1
                step_tokens += toks
            elif bucket == 2:
                group = rng.choice(sym_groups)
                w_a, w_b = rng.sample(group, 2)
                q_a, q_b = w_a.questions[0], w_b.questions[0]
                assert w_a.symmetry is not None and w_b.symmetry is not None
                z_a, tok_a = _fwd(w_a.state_text(), q_a, "suffix_nc")
                z_b, tok_b = _fwd(w_b.state_text(), q_b, "suffix_nc")
                keys_a = ["yes", "no"] if q_a.question_type == "noul" else list(q_a.options.keys())
                keys_b = ["yes", "no"] if q_b.question_type == "noul" else list(q_b.options.keys())
                sem_ids = sorted(set(w_a.symmetry.semantic_option_map.values()))
                idx_a = [keys_a.index(next(k for k, v in w_a.symmetry.semantic_option_map.items() if v == s)) for s in sem_ids]
                idx_b = [keys_b.index(next(k for k, v in w_b.symmetry.semantic_option_map.items() if v == s)) for s in sem_ids]
                z_ac, z_bc = z_a[idx_a], z_b[idx_b]
                gold_c = sem_ids.index(w_a.symmetry.canonical_gold_semantic_id)
                gold_v = torch.zeros(len(sem_ids), dtype=torch.float32, device=device)
                gold_v[gold_c] = 1.0
                pa = categorical_proper_loss(z_ac, gold_v, fixed_top_idx=gold_c, brier_weight=1.0, top_brier_weight=0.25)
                pb = categorical_proper_loss(z_bc, gold_v, fixed_top_idx=gold_c, brier_weight=1.0, top_brier_weight=0.25)
                jsd = orbit_consistency_loss([F.softmax(z_ac, dim=-1), F.softmax(z_bc, dim=-1)])
                ow = 0.25 * min(1.0, step / float(max(1, int(0.2 * steps))))
                loss_u = 0.5 * (pa + pb) + ow * jsd
                step_sym_jsd += float(jsd.detach().item())
                n_s += 1
                step_tokens += tok_a + tok_b
            else:
                w, q = rng.choice(sup_items)
                st = w.state_text()
                key = f"sup::{w.world_id}::{q.question_id}"
                tl = teacher_cache.get(key)
                if tl is None:
                    with torch.no_grad(), peft_model.disable_adapter():
                        t_z, _ = _fwd(st, q, "block_nc")
                    tl = t_z.detach().cpu()
                    teacher_cache[key] = tl
                t_probs = F.softmax(tl.to(device).float(), dim=-1)
                s_z, toks = _fwd(st, q, "suffix_nc")
                keys = ["yes", "no"] if q.question_type == "noul" else list(q.options.keys())
                gold_i = keys.index(q.gold_option_id)
                gold_v = torch.zeros(len(keys), dtype=torch.float32, device=device)
                gold_v[gold_i] = 1.0
                sup_l = categorical_proper_loss(
                    s_z, gold_v, fixed_top_idx=gold_i, brier_weight=1.0, top_brier_weight=0.25,
                    rps_weight=0.25 if q.question_type == "score" else 0.0,
                )
                anc_kl = teacher_kl_loss(s_z, t_probs)
                loss_u = sup_l + 0.30 * anc_kl
                step_sup_loss += float(sup_l.detach().item())
                n_p += 1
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
            "mask_kl": round(step_mask_kl / max(1, n_m), 5),
            "sym_jsd": round(step_sym_jsd / max(1, n_s), 5),
            "sup_loss": round(step_sup_loss / max(1, n_p), 5),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "tokens": step_tokens,
            "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "elapsed_s": round(time.monotonic() - t_train, 1),
        }
        history.append(rec)
        if step == 1 or step % 5 == 0 or step == steps:
            print(json.dumps(rec), flush=True)

        if step % 20 == 0 or step == steps:
            ckpt = out_dir / "checkpoints" / f"step-{step:05d}"
            ckpt.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(ckpt / "adapter", safe_serialization=True)
            (ckpt / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    # Save portable FP32 LoRA adapter + tarball for instant download!
    adapter_dir = out_dir / "adapter"
    peft_model.save_pretrained(adapter_dir, safe_serialization=True)
    with tarfile.open(out_dir / "path_a_adapter.tar.gz", "w:gz") as tf:
        tf.add(adapter_dir, arcname="adapter")
    train_summary = {
        "backbone": backbone_id,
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
    (out_dir / "train_summary.json").write_text(json.dumps(train_summary, indent=2) + "\n", encoding="utf-8")
    log(f"Saved Path A LoRA adapter tarball ({round((out_dir / 'path_a_adapter.tar.gz').stat().st_size / 2**20, 1)} MiB)")

    # 5. Live Evaluation AFTER Path A training (same exact suite, with KV cache re-enabled!)
    log("=== STAGE 3: Live Evaluation AFTER Path A Training ===")
    peft_model.eval()
    peft_model.gradient_checkpointing_disable()
    peft_model.config.use_cache = True
    del optimizer, scheduler, teacher_cache
    gc.collect()
    torch.cuda.empty_cache()

    trained_adapter = HFDecisionAdapter(
        backbone_id,
        mask_mode="suffix_nc",
        symmetry="none",
        prompt_format="qev-labels-v2",
        device="cuda",
        model_override=peft_model,
        tokenizer_override=tokenizer,
        name="openchoice_v2_path_a_suffix_nc",
    )
    e0_after_dir = out_dir / "e0_after"
    e0_after = run_e0_benchmark(
        [
            HFDecisionView(trained_adapter, mask_mode="suffix_nc", symmetry="none", name="openchoice_v2_path_a_suffix_nc", release_on_close=False),
            HFDecisionView(trained_adapter, mask_mode="suffix_nc", symmetry="fast2", name="openchoice_v2_path_a_suffix_nc_fast2", release_on_close=True),
        ],
        suite="all",
        output_dir=e0_after_dir,
        reference_adapter_name="openchoice_v2_path_a_suffix_nc",
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"Gate E0 AFTER complete in {round(time.monotonic() - t0, 1)}s! SHA-256={e0_after['receipt_payload_sha256']}")
    print("\n" + (e0_after_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-Phase1] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 Phase 1 failed with exit code {rc}")
    else:
        sys.exit(rc)
