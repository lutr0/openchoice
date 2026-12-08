"""Mask-Adaptation Self-Distillation trainer (`block_nc` teacher -> `suffix_nc` student).

Adapts a model originally trained under `block_nc` (bidirectional prefix + bidirectional
suffix on full-attention layers, like `bison-1` / `groundhog-1`) to run faithfully with
a streaming causal prefix (`suffix_nc`: causal prefix + bidirectional suffix) on unlabeled
long documents using pure KL + Brier self-distillation!

- Teacher = frozen base weights (adapters disabled) evaluated under `mask_mode="block_nc"`.
- Student = identical base weights + trainable LoRA adapters evaluated under `mask_mode="suffix_nc"`.
- Loss = `KL(p_teacher || p_student) + brier_weight * ||p_student - p_teacher||^2` in FP32.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from decision_training.losses import binary_teacher_kl_loss, teacher_kl_loss


@dataclass(frozen=True)
class MaskAdaptConfig:
    """Hyperparameters for mask-adaptation self-distillation."""

    steps: int = 20
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    brier_weight: float = 1.0
    teacher_temperature: float = 1.0
    teacher_mask_mode: str = "block_nc"
    student_mask_mode: str = "suffix_nc"
    seed: int = 42


@dataclass
class MaskAdaptReport:
    """Summary metrics from a mask-adaptation self-distillation run."""

    steps: int
    initial_loss: float
    final_loss: float
    history: list[dict[str, float]]
    elapsed_seconds: float


def mask_adapt_step_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    primitive: str = "choice",
    brier_weight: float = 1.0,
    teacher_temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure FP32 KL + Brier self-distillation loss between frozen `block_nc` and `suffix_nc`."""
    if teacher_temperature <= 0.0 or not math.isfinite(teacher_temperature):
        raise ValueError(f"teacher_temperature must be > 0 and finite, got {teacher_temperature}")
    t_z = teacher_logits.detach().float() / float(teacher_temperature)
    s_z = student_logits.float()

    if primitive == "noul":
        t_prob = torch.sigmoid(t_z)
        s_prob = torch.sigmoid(s_z)
        kl = binary_teacher_kl_loss(s_z, t_prob)
        brier = ((s_prob - t_prob) ** 2).mean()
        return kl + float(brier_weight) * brier, kl, brier

    t_probs = F.softmax(t_z, dim=-1)
    s_probs = F.softmax(s_z, dim=-1)
    kl = teacher_kl_loss(s_z, t_probs)
    brier = ((s_probs - t_probs) ** 2).sum(dim=-1).mean()
    return kl + float(brier_weight) * brier, kl, brier


def _forward_teacher_logits(model: Any, row: Mapping[str, Any], mask_mode: str) -> torch.Tensor:
    """Run the frozen base weights (with adapters disabled) under `block_nc`."""
    backbone = getattr(model, "backbone", model)
    with torch.no_grad():
        if hasattr(backbone, "disable_adapters"):
            with backbone.disable_adapters():
                logits, _ = model.forward_logits(dict(row), mask_mode=mask_mode)
                return logits.detach()
        if hasattr(backbone, "disable_adapter"):
            with backbone.disable_adapter():
                logits, _ = model.forward_logits(dict(row), mask_mode=mask_mode)
                return logits.detach()
        logits, _ = model.forward_logits(dict(row), mask_mode=mask_mode)
        return logits.detach()


def run_mask_adaptation(
    model: Any,
    unlabeled_rows: Sequence[Mapping[str, Any]],
    config: MaskAdaptConfig | None = None,
    *,
    output_dir: str | Path | None = None,
) -> MaskAdaptReport:
    """Train LoRA adapters via pure KL + Brier self-distillation on unlabeled documents.

    Accepts unlabeled rows (`target=None`, `target_mask=False`) and adapts the model
    from `block_nc` teacher behavior to streaming `suffix_nc` student behavior while
    keeping all base weights strictly frozen.
    """
    cfg = config or MaskAdaptConfig()
    if not unlabeled_rows:
        raise ValueError("unlabeled_rows must not be empty")
    if cfg.steps < 1 or cfg.batch_size < 1:
        raise ValueError("steps and batch_size must be >= 1")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("Model has no trainable LoRA parameters for mask adaptation")

    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    started = time.monotonic()
    history: list[dict[str, float]] = []

    # Cache deterministic teacher logits for the unlabeled rows since teacher is frozen!
    model.eval()
    teacher_cache: list[torch.Tensor] = [
        _forward_teacher_logits(model, row, cfg.teacher_mask_mode)
        for row in unlabeled_rows
    ]

    model.train()
    n_rows = len(unlabeled_rows)
    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rng = random.Random(f"mask_adapt:{cfg.seed}:{step}")
        loss_acc = 0.0
        kl_acc = 0.0
        brier_acc = 0.0
        for _ in range(cfg.batch_size):
            idx = rng.randrange(n_rows)
            row = unlabeled_rows[idx]
            t_logits = teacher_cache[idx]
            s_logits, _ = model.forward_logits(dict(row), mask_mode=cfg.student_mask_mode)
            loss, kl, brier = mask_adapt_step_loss(
                s_logits,
                t_logits,
                primitive=str(row["primitive"]),
                brier_weight=cfg.brier_weight,
                teacher_temperature=cfg.teacher_temperature,
            )
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite mask adaptation loss at step {step}")
            (loss / float(cfg.batch_size)).backward()
            loss_acc += float(loss.detach().item()) / float(cfg.batch_size)
            kl_acc += float(kl.detach().item()) / float(cfg.batch_size)
            brier_acc += float(brier.detach().item()) / float(cfg.batch_size)

        torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip_norm)
        optimizer.step()
        history.append(
            {
                "step": float(step),
                "loss": loss_acc,
                "kl": kl_acc,
                "brier": brier_acc,
            }
        )

    elapsed = time.monotonic() - started
    report = MaskAdaptReport(
        steps=cfg.steps,
        initial_loss=history[0]["loss"],
        final_loss=history[-1]["loss"],
        history=history,
        elapsed_seconds=elapsed,
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(out / "model")
        report_path = out / "mask-adapt-report.json"
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "schema_version": "openchoice-mask-adapt-v2",
                    "steps": report.steps,
                    "initial_loss": report.initial_loss,
                    "final_loss": report.final_loss,
                    "elapsed_seconds": report.elapsed_seconds,
                    "history": report.history,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        tmp.replace(report_path)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m decision_training.mask_adapt` (Colab/gpugrab compatible)."""
    import argparse
    from decision_training.model import DecisionModel

    p = argparse.ArgumentParser(description="OpenChoice v2 mask-adaptation self-distillation (block_nc -> suffix_nc).")
    p.add_argument("--backbone", required=True, help="HF repo ID or alias (e.g. baselabs/groundhog-1, baselabs/elephant-1)")
    p.add_argument("--revision", default=None, help="Optional pinned HF revision")
    p.add_argument("--data", required=True, help="JSONL file of unlabeled decision rows")
    p.add_argument("--output", required=True, help="Output directory for adapted LoRA checkpoint & report")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--brier-weight", type=float, default=1.0)
    p.add_argument("--teacher-temperature", type=float, default=1.0)
    p.add_argument("--teacher-mask-mode", default="block_nc")
    p.add_argument("--student-mask-mode", default="suffix_nc")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--checkpoint-every-seconds", type=int, default=300)
    p.add_argument("--resume", default=None)
    args = p.parse_args(argv)

    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    config = {
        "model_id": args.backbone,
        "revision": args.revision,
        "arm": "slot",
        "initialization": "pretrained",
        "mask_mode": args.student_mask_mode,
        "score_mode": "categorical",
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "seed": args.seed,
    }
    model = DecisionModel(config, device=args.device)
    report = run_mask_adaptation(
        model,
        rows,
        MaskAdaptConfig(
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            brier_weight=args.brier_weight,
            teacher_temperature=args.teacher_temperature,
            teacher_mask_mode=args.teacher_mask_mode,
            student_mask_mode=args.student_mask_mode,
            seed=args.seed,
        ),
        output_dir=args.output,
    )
    print(json.dumps({
        "status": "ok",
        "steps": report.steps,
        "initial_loss": report.initial_loss,
        "final_loss": report.final_loss,
        "elapsed_seconds": report.elapsed_seconds,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
