"""Strictly proper FP32 loss suite for OpenChoice v2 decision training.

Matches Astra + Fable + Carbon convergence:
- Strictly proper categorical loss: CE + Brier + optional fixed-index Top-Label Brier
  + optional ordinal Ranked Probability Score (RPS).
- Strictly proper binary loss: Bernoulli BCE + Brier.
- Exact full-option calibrated-teacher KL distillation.
- Orbit consistency (generalized Jensen-Shannon divergence) + Noul negation antisymmetry,
  with linear warmup over the first 20% of training steps.
- Explicitly NO margin loss, NO label smoothing, and NO focal loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch.nn import functional as F


def _validate_nonnegative(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _validate_probs(probs: torch.Tensor, name: str = "target_probs", atol: float = 1e-4) -> torch.Tensor:
    q = probs.float()
    if q.ndim < 1 or q.shape[-1] < 1:
        raise ValueError(f"{name} must have at least one option class, got shape {tuple(q.shape)}")
    if not bool(torch.isfinite(q).all()):
        raise ValueError(f"{name} contains non-finite values")
    if bool((q < -1e-6).any()):
        raise ValueError(f"{name} contains negative probabilities")
    q = q.clamp(min=0.0)
    sums = q.sum(dim=-1)
    if not bool(torch.allclose(sums, torch.ones_like(sums), atol=atol, rtol=0.0)):
        raise ValueError(f"{name} must sum to 1 along the last dimension (got sums={sums.tolist()})")
    return q / sums.unsqueeze(-1)


def _normalize_fixed_top_idx(
    fixed_top_idx: int | Sequence[int] | torch.Tensor,
    batch_shape: tuple[int, ...],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(fixed_top_idx, torch.Tensor):
        idx = fixed_top_idx.to(device=device, dtype=torch.long)
    elif isinstance(fixed_top_idx, int) and not isinstance(fixed_top_idx, bool):
        idx = torch.tensor(fixed_top_idx, device=device, dtype=torch.long)
        if batch_shape:
            idx = idx.expand(batch_shape)
    else:
        idx = torch.tensor(list(fixed_top_idx), device=device, dtype=torch.long)
    if tuple(idx.shape) != batch_shape:
        raise ValueError(
            f"fixed_top_idx shape {tuple(idx.shape)} does not match batch shape {batch_shape}"
        )
    if bool(((idx < -1) | (idx >= num_classes)).any()):
        raise ValueError(
            f"fixed_top_idx values must lie in [-1, {num_classes - 1}], got {idx.tolist()}"
        )
    return idx


def categorical_proper_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    brier_weight: float = 1.0,
    top_brier_weight: float = 0.25,
    fixed_top_idx: int | Sequence[int] | torch.Tensor | None = None,
    rps_weight: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Strictly proper FP32 categorical loss.

    Computes:
        CE(q_hat, p)
      + brier_weight * ||p - q_hat||^2
      + top_brier_weight * (p[j*] - q_hat[j*])^2       (only when fixed_top_idx j* is provided)
      + rps_weight * mean_{k=0..K-2}(CDF_p(k) - CDF_q(k))^2  (when K > 1)

    Notes:
    - When target_probs is one-hot e_y, (p[j*] - q_hat[j*])^2 == (p[j*] - 1[j* == y])^2.
    - j* MUST be a fixed index (e.g., calibrated teacher or gold best non-decline index),
      NEVER student-selected argmax(p). Passing fixed_top_idx=None disables the top-label term.
    - Passing fixed_top_idx=-1 for an entry skips the top-label term for that entry.
    """
    brier_w = _validate_nonnegative("brier_weight", brier_weight)
    top_w = _validate_nonnegative("top_brier_weight", top_brier_weight)
    rps_w = _validate_nonnegative("rps_weight", rps_weight)

    z = logits.float()
    if z.ndim < 1 or z.shape[-1] < 1:
        raise ValueError(f"logits must have shape (..., K) with K >= 1, got {tuple(z.shape)}")
    if not bool(torch.isfinite(z).all()):
        raise ValueError("logits contains non-finite values")
    q = _validate_probs(target_probs, "target_probs").to(device=z.device)
    if q.shape != z.shape:
        raise ValueError(f"target_probs shape {tuple(q.shape)} must match logits shape {tuple(z.shape)}")

    log_p = F.log_softmax(z, dim=-1)
    p = log_p.exp()

    ce = -(q * log_p).sum(dim=-1)
    total = ce

    if brier_w > 0.0:
        brier = ((p - q) ** 2).sum(dim=-1)
        total = total + brier_w * brier

    if fixed_top_idx is not None and top_w > 0.0:
        idx = _normalize_fixed_top_idx(fixed_top_idx, tuple(z.shape[:-1]), z.shape[-1], z.device)
        valid = idx >= 0
        safe_idx = idx.clamp(min=0).unsqueeze(-1)
        p_j = p.gather(-1, safe_idx).squeeze(-1)
        q_j = q.gather(-1, safe_idx).squeeze(-1)
        top_brier = torch.where(valid, (p_j - q_j) ** 2, torch.zeros_like(p_j))
        total = total + top_w * top_brier

    if rps_w > 0.0 and z.shape[-1] > 1:
        cdf_p = torch.cumsum(p, dim=-1)[..., :-1]
        cdf_q = torch.cumsum(q, dim=-1)[..., :-1]
        rps = ((cdf_p - cdf_q) ** 2).mean(dim=-1)
        total = total + rps_w * rps

    if reduction == "none":
        return total
    if reduction == "sum":
        return total.sum()
    if reduction == "mean":
        return total.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def ranked_probability_score(
    probs: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Strictly proper Ranked Probability Score for ordered Score distributions (K > 1)."""
    p = _validate_probs(probs, "probs")
    q = _validate_probs(target_probs, "target_probs").to(device=p.device)
    if p.shape != q.shape:
        raise ValueError(f"probs shape {tuple(p.shape)} must match target_probs shape {tuple(q.shape)}")
    if p.shape[-1] <= 1:
        zeros = torch.zeros(p.shape[:-1], dtype=torch.float32, device=p.device)
        return zeros if reduction == "none" else zeros.mean()
    cdf_p = torch.cumsum(p, dim=-1)[..., :-1]
    cdf_q = torch.cumsum(q, dim=-1)[..., :-1]
    rps = ((cdf_p - cdf_q) ** 2).mean(dim=-1)
    if reduction == "none":
        return rps
    if reduction == "sum":
        return rps.sum()
    if reduction == "mean":
        return rps.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def binary_proper_loss(
    logit_diff: torch.Tensor,
    target_prob: torch.Tensor | float,
    *,
    brier_weight: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Strictly proper FP32 Bernoulli BCE + Brier loss for Noul / independent Score."""
    brier_w = _validate_nonnegative("brier_weight", brier_weight)
    d = logit_diff.float()
    if not bool(torch.isfinite(d).all()):
        raise ValueError("logit_diff contains non-finite values")
    if isinstance(target_prob, torch.Tensor):
        y = target_prob.to(device=d.device, dtype=torch.float32)
    else:
        y = torch.full_like(d, float(target_prob), dtype=torch.float32)
    if y.shape != d.shape:
        y = y.broadcast_to(d.shape)
    if not bool(torch.isfinite(y).all()) or bool(((y < -1e-6) | (y > 1.0 + 1e-6)).any()):
        raise ValueError("target_prob must lie in [0, 1]")
    y = y.clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(d, y, reduction="none")
    p = torch.sigmoid(d)
    total = bce + brier_w * ((p - y) ** 2)
    if reduction == "none":
        return total
    if reduction == "sum":
        return total.sum()
    if reduction == "mean":
        return total.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def teacher_kl_loss(
    student_logits: torch.Tensor,
    calibrated_teacher_probs: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact full-option KL(t_cal || p_student) in FP32 over the full option menu."""
    z = student_logits.float()
    if not bool(torch.isfinite(z).all()):
        raise ValueError("student_logits contains non-finite values")
    t = _validate_probs(calibrated_teacher_probs, "calibrated_teacher_probs").to(device=z.device)
    if t.shape != z.shape:
        raise ValueError(
            f"calibrated_teacher_probs shape {tuple(t.shape)} must match student_logits shape {tuple(z.shape)}"
        )
    log_p = F.log_softmax(z, dim=-1)
    log_t = torch.where(t > 0.0, torch.log(t.clamp(min=1e-30)), torch.zeros_like(t))
    kl = (t * (log_t - log_p)).sum(dim=-1).clamp(min=0.0)
    if reduction == "none":
        return kl
    if reduction == "sum":
        return kl.sum()
    if reduction == "mean":
        return kl.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def binary_teacher_kl_loss(
    student_logit_diff: torch.Tensor,
    calibrated_teacher_prob: torch.Tensor | float,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact Bernoulli KL(t_cal || sigmoid(d_student)) in FP32."""
    d = student_logit_diff.float()
    if isinstance(calibrated_teacher_prob, torch.Tensor):
        t = calibrated_teacher_prob.to(device=d.device, dtype=torch.float32)
    else:
        t = torch.full_like(d, float(calibrated_teacher_prob), dtype=torch.float32)
    if t.shape != d.shape:
        t = t.broadcast_to(d.shape)
    t = t.clamp(0.0, 1.0)
    logits_2 = torch.stack((d, torch.zeros_like(d)), dim=-1)
    probs_2 = torch.stack((t, 1.0 - t), dim=-1)
    return teacher_kl_loss(logits_2, probs_2, reduction=reduction)


def orbit_consistency_loss(
    aligned_view_probs_list: Sequence[torch.Tensor],
    *,
    eps: float = 1e-7,
    reduction: str = "mean",
) -> torch.Tensor:
    """Generalized Jensen-Shannon consistency: (1/|S|) sum_g KL(p_bar || p_g).

    Each tensor in aligned_view_probs_list must already be permuted back into the
    canonical option order so index k corresponds to the same semantic option across views.
    Equals 0 identically when all aligned views agree, and > 0 on any discrepancy.
    """
    views = list(aligned_view_probs_list)
    if not views:
        raise ValueError("aligned_view_probs_list must not be empty")
    validated = [_validate_probs(v, f"aligned_view_probs[{i}]") for i, v in enumerate(views)]
    first = validated[0]
    if len(validated) == 1:
        zero = (first * 0.0).sum(dim=-1)
        return zero if reduction == "none" else zero.mean()
    for i, v in enumerate(validated[1:], 1):
        if v.shape != first.shape:
            raise ValueError(f"View {i} shape {tuple(v.shape)} does not match view 0 shape {tuple(first.shape)}")
    stacked = torch.stack(validated, dim=0)  # (|S|, ..., K)
    p_bar = stacked.mean(dim=0)  # (..., K)
    log_p_bar = torch.log(p_bar.clamp(min=eps))
    log_p_g = torch.log(stacked.clamp(min=eps))
    p_bar_exp = p_bar.unsqueeze(0)
    kl_per_view = torch.where(
        p_bar_exp > 0.0,
        p_bar_exp * (log_p_bar.unsqueeze(0) - log_p_g),
        torch.zeros_like(stacked),
    ).sum(dim=-1)
    jsd = kl_per_view.mean(dim=0).clamp(min=0.0)
    if reduction == "none":
        return jsd
    if reduction == "sum":
        return jsd.sum()
    if reduction == "mean":
        return jsd.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def negation_antisymmetry_loss(
    d_pos: torch.Tensor,
    d_neg: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Noul negation antisymmetry loss: (d_pos + d_neg)^2 in FP32."""
    pos = d_pos.float()
    neg = d_neg.float().to(device=pos.device)
    if not bool(torch.isfinite(pos).all()) or not bool(torch.isfinite(neg).all()):
        raise ValueError("d_pos and d_neg must be finite")
    sq = (pos + neg) ** 2
    if reduction == "none":
        return sq
    if reduction == "sum":
        return sq.sum()
    if reduction == "mean":
        return sq.mean()
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def symmetry_warmup_weight(
    step: int,
    total_steps: int,
    lambda_sym: float,
    *,
    warmup_fraction: float = 0.2,
) -> float:
    """Linear warmup schedule for lambda_sym over the first 20% of training steps."""
    max_w = _validate_nonnegative("lambda_sym", lambda_sym)
    if max_w == 0.0:
        return 0.0
    if total_steps <= 0 or warmup_fraction <= 0.0:
        return max_w
    warmup_steps = max(1, int(math.ceil(total_steps * warmup_fraction)))
    progress = min(1.0, max(0.0, float(step) / float(warmup_steps)))
    return max_w * progress


@dataclass
class OrbitLossResult:
    """Structured breakdown returned by compute_orbit_loss."""

    total: torch.Tensor
    supervised: torch.Tensor
    teacher_kl: torch.Tensor
    orbit_consistency: torch.Tensor
    effective_lambda_sym: float


def compute_orbit_loss(
    aligned_view_logits: Sequence[torch.Tensor],
    *,
    primitive: str = "choice",
    target_probs: torch.Tensor | float | None = None,
    calibrated_teacher_probs: torch.Tensor | float | None = None,
    fixed_top_idx: int | Sequence[int] | torch.Tensor | None = None,
    brier_weight: float = 1.0,
    top_brier_weight: float = 0.25,
    rps_weight: float = 0.0,
    teacher_kl_weight: float = 0.25,
    lambda_sym: float = 0.0,
    step: int = 0,
    total_steps: int = 1,
    warmup_fraction: float = 0.2,
    d_neg: torch.Tensor | None = None,
) -> OrbitLossResult:
    """Combined strictly proper orbit loss with warmed-up symmetry consistency.

    Combines:
      1. Supervised strictly proper loss (categorical CE + Brier + optional fixed-j* Top-Label
         Brier + optional ordinal RPS; or binary BCE + Brier for Noul).
      2. Optional calibrated teacher KL distillation over the full option menu.
      3. Warmed-up orbit consistency (generalized JSD over aligned views for Choice, or
         (d_pos + d_neg)^2 negation antisymmetry for Noul), linearly warmed up over the
         first `warmup_fraction` (default 20%) of steps.

    Explicitly excludes margin loss, label smoothing, and focal loss.
    """
    views = list(aligned_view_logits)
    if not views:
        raise ValueError("aligned_view_logits must contain at least one view tensor")
    if primitive not in {"choice", "score", "noul"}:
        raise ValueError(f"Unsupported primitive: {primitive!r}")

    _validate_nonnegative("teacher_kl_weight", teacher_kl_weight)
    eff_sym = symmetry_warmup_weight(step, total_steps, lambda_sym, warmup_fraction=warmup_fraction)
    device = views[0].device
    zero = torch.zeros((), dtype=torch.float32, device=device)

    sup_loss = zero
    kl_loss = zero
    sym_loss = zero

    if primitive == "noul":
        d_pos = views[0].float()
        if target_probs is not None:
            pos_sup = binary_proper_loss(d_pos, target_probs, brier_weight=brier_weight)
            if d_neg is not None:
                neg_target = (1.0 - target_probs) if isinstance(target_probs, torch.Tensor) else (1.0 - float(target_probs))
                neg_sup = binary_proper_loss(d_neg.float(), neg_target, brier_weight=brier_weight)
                sup_loss = 0.5 * (pos_sup + neg_sup)
            else:
                sup_loss = pos_sup
        if calibrated_teacher_probs is not None and teacher_kl_weight > 0.0:
            pos_kl = binary_teacher_kl_loss(d_pos, calibrated_teacher_probs)
            if d_neg is not None:
                neg_t = (
                    (1.0 - calibrated_teacher_probs)
                    if isinstance(calibrated_teacher_probs, torch.Tensor)
                    else (1.0 - float(calibrated_teacher_probs))
                )
                neg_kl = binary_teacher_kl_loss(d_neg.float(), neg_t)
                kl_loss = 0.5 * (pos_kl + neg_kl)
            else:
                kl_loss = pos_kl
        if d_neg is not None and eff_sym > 0.0:
            sym_loss = negation_antisymmetry_loss(d_pos, d_neg)
    else:
        effective_rps = rps_weight if primitive == "score" else 0.0
        if target_probs is not None:
            per_view_sup = [
                categorical_proper_loss(
                    z,
                    target_probs,
                    brier_weight=brier_weight,
                    top_brier_weight=top_brier_weight,
                    fixed_top_idx=fixed_top_idx,
                    rps_weight=effective_rps,
                )
                for z in views
            ]
            sup_loss = torch.stack(per_view_sup).mean()
        if calibrated_teacher_probs is not None and teacher_kl_weight > 0.0:
            per_view_kl = [teacher_kl_loss(z, calibrated_teacher_probs) for z in views]
            kl_loss = torch.stack(per_view_kl).mean()
        if len(views) >= 2 and eff_sym > 0.0:
            aligned_probs = [F.softmax(z.float(), dim=-1) for z in views]
            sym_loss = orbit_consistency_loss(aligned_probs)

    total = sup_loss + (teacher_kl_weight * kl_loss if calibrated_teacher_probs is not None else zero) + eff_sym * sym_loss
    return OrbitLossResult(
        total=total,
        supervised=sup_loss,
        teacher_kl=kl_loss,
        orbit_consistency=sym_loss,
        effective_lambda_sym=eff_sym,
    )
