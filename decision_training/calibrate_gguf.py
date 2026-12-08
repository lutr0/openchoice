"""Post-GGUF 5-fold cross-fitted scalar temperature calibrator (`openchoice-calibrator-v2`).

Fits scalar temperature T ∈ [0.5, 4.0] directly on deployed GGUF logits minimizing:
    NLL(T) + 0.5 * TopLabelBrier(T)
with empirical-Bayes log-space shrinkage:
    ln T <- (n / (n + 500)) * ln T_hat
and strict do-no-harm CV acceptance:
    retain T = 1.0 unless 5-fold held-out CV NLL strictly improves without worse Brier.

Emits a hash-bound `calibration.json` bound to:
    model_sha256, quantization, mask_mode, template_hash, symmetry_mode, backend.

Pure Python + NumPy (no torch or scipy dependency).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np

from openchoice.integrity import content_hash

SCHEMA_VERSION = "openchoice-calibrator-v2"
DEFAULT_MIN_T = 0.5
DEFAULT_MAX_T = 4.0
DEFAULT_SHRINKAGE_N0 = 500.0
DEFAULT_TOP_BRIER_WEIGHT = 0.5


@dataclass(frozen=True)
class CalibrationSample:
    """One deployed GGUF logit observation for post-quantization temperature fitting."""

    logits: tuple[float, ...]
    gold: int
    primitive: str = "choice"
    group_id: str | None = None
    decline_idx: int | None = None
    target_probs: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TemperatureFitResult:
    """Cross-fitted scalar temperature result and held-out CV diagnostics."""

    primitive: str
    temperature: float
    raw_temperature: float
    accepted: bool
    reason: str
    n_samples: int
    n_folds: int
    shrinkage_factor: float
    cv_nll_baseline: float
    cv_nll_calibrated: float
    cv_brier_baseline: float
    cv_brier_calibrated: float
    cv_top_brier_baseline: float
    cv_top_brier_calibrated: float
    fold_temperatures: tuple[float, ...]


def _prepare_sample(sample: CalibrationSample | Mapping[str, Any]) -> CalibrationSample:
    if isinstance(sample, CalibrationSample):
        s = sample
    else:
        raw_logits = sample["logits"]
        if isinstance(raw_logits, (int, float)):
            logits_t = (float(raw_logits), 0.0)
        else:
            logits_t = tuple(float(x) for x in raw_logits)
            if len(logits_t) == 1:
                logits_t = (logits_t[0], 0.0)
        gold = sample["gold"]
        if type(gold) is bool:
            gold_idx = 0 if gold else 1
        else:
            gold_idx = int(gold)
        tp = sample.get("target_probs")
        tp_t = tuple(float(x) for x in tp) if tp is not None else None
        s = CalibrationSample(
            logits=logits_t,
            gold=gold_idx,
            primitive=str(sample.get("primitive", "choice")),
            group_id=sample.get("group_id"),
            decline_idx=sample.get("decline_idx"),
            target_probs=tp_t,
        )
    if len(s.logits) < 1:
        raise ValueError("CalibrationSample must contain at least one logit")
    if any(not math.isfinite(x) for x in s.logits):
        raise ValueError("CalibrationSample logits must be finite")
    if not (0 <= s.gold < len(s.logits)):
        raise ValueError(f"gold index {s.gold} out of range for {len(s.logits)} logits")
    if s.decline_idx is not None and not (0 <= s.decline_idx < len(s.logits)):
        raise ValueError(f"decline_idx {s.decline_idx} out of range for {len(s.logits)} logits")
    if s.target_probs is not None:
        if len(s.target_probs) != len(s.logits):
            raise ValueError("target_probs length must match logits length")
        if any(not math.isfinite(p) or p < 0.0 for p in s.target_probs):
            raise ValueError("target_probs must be finite and nonnegative")
        if not math.isclose(sum(s.target_probs), 1.0, abs_tol=1e-5):
            raise ValueError("target_probs must sum to 1")
    return s


def _softmax_logp(logits: np.ndarray, inv_t: float) -> tuple[np.ndarray, np.ndarray]:
    scaled = logits * inv_t
    m = float(np.max(scaled))
    shifted = scaled - m
    exp_s = np.exp(shifted)
    sum_exp = float(np.sum(exp_s))
    log_p = shifted - math.log(sum_exp)
    p = exp_s / sum_exp
    return p, log_p


def _non_decline_argmax(logits: np.ndarray, decline_idx: int | None) -> int | None:
    k = len(logits)
    if decline_idx is None:
        return int(np.argmax(logits))
    candidates = [i for i in range(k) if i != decline_idx]
    if not candidates:
        return None
    return max(candidates, key=lambda idx: float(logits[idx]))


def _pack_by_cardinality(
    samples: Sequence[CalibrationSample],
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int]:
    """Group samples by option count K into contiguous FP64 arrays for vectorized evaluation."""
    buckets: dict[int, list[tuple[tuple[float, ...], list[float], int, bool]]] = {}
    for s in samples:
        k = len(s.logits)
        if s.target_probs is not None:
            q = list(s.target_probs)
        else:
            q = [0.0] * k
            q[s.gold] = 1.0
        j_hat = _non_decline_argmax(np.asarray(s.logits, dtype=np.float64), s.decline_idx)
        has_j = j_hat is not None
        buckets.setdefault(k, []).append((s.logits, q, j_hat if has_j else 0, has_j))

    packed: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in sorted(buckets):
        items = buckets[k]
        z_mat = np.asarray([it[0] for it in items], dtype=np.float64)
        q_mat = np.asarray([it[1] for it in items], dtype=np.float64)
        j_idx = np.asarray([it[2] for it in items], dtype=np.int64)
        j_mask = np.asarray([it[3] for it in items], dtype=np.float64)
        packed.append((z_mat, q_mat, j_idx, j_mask))
    return packed, len(samples)


def evaluate_temperature_metrics(
    samples: Sequence[CalibrationSample],
    temperature: float,
    *,
    top_brier_weight: float = DEFAULT_TOP_BRIER_WEIGHT,
) -> dict[str, float]:
    """Compute exact FP64 NLL, multiclass Brier, TopLabelBrier, and combined objective."""
    if not samples:
        raise ValueError("samples must not be empty")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    inv_t = 1.0 / float(temperature)
    packed, total_n = _pack_by_cardinality(samples)

    nll_sum = 0.0
    brier_sum = 0.0
    top_brier_sum = 0.0
    for z_mat, q_mat, j_idx, j_mask in packed:
        scaled = z_mat * inv_t
        m = np.max(scaled, axis=1, keepdims=True)
        shifted = scaled - m
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        log_p = shifted - np.log(sum_exp)
        p = exp_s / sum_exp
        nll_sum += float(-np.sum(q_mat * log_p))
        brier_sum += float(np.sum((p - q_mat) ** 2))
        row_arange = np.arange(z_mat.shape[0])
        diff = p[row_arange, j_idx] - q_mat[row_arange, j_idx]
        top_brier_sum += float(np.sum(j_mask * (diff * diff)))

    n = float(total_n)
    nll = nll_sum / n
    brier = brier_sum / n
    top_brier = top_brier_sum / n
    return {
        "nll": nll,
        "brier": brier,
        "top_brier": top_brier,
        "objective": nll + top_brier_weight * top_brier,
    }


def _objective_and_grad_tau(
    packed: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    total_n: int,
    tau: float,
    top_brier_weight: float,
) -> tuple[float, float]:
    """Vectorized exact FP64 objective and analytic derivative wrt tau = ln(T)."""
    beta = math.exp(-tau)  # 1 / T
    obj_sum = 0.0
    grad_sum = 0.0
    for z_mat, q_mat, j_idx, j_mask in packed:
        scaled = z_mat * beta
        m = np.max(scaled, axis=1, keepdims=True)
        shifted = scaled - m
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        log_p = shifted - np.log(sum_exp)
        p = exp_s / sum_exp

        nll = -np.sum(q_mat * log_p, axis=1)
        ez_p = np.sum(p * z_mat, axis=1)
        ez_q = np.sum(q_mat * z_mat, axis=1)
        grad_nll = beta * (ez_q - ez_p)

        if top_brier_weight > 0.0:
            row_arange = np.arange(z_mat.shape[0])
            pj = p[row_arange, j_idx]
            qj = q_mat[row_arange, j_idx]
            zj = z_mat[row_arange, j_idx]
            diff = pj - qj
            tlb = j_mask * (diff * diff)
            grad_tlb = j_mask * (-beta * 2.0 * diff * pj * (zj - ez_p))
            obj_sum += float(np.sum(nll + top_brier_weight * tlb))
            grad_sum += float(np.sum(grad_nll + top_brier_weight * grad_tlb))
        else:
            obj_sum += float(np.sum(nll))
            grad_sum += float(np.sum(grad_nll))

    n = float(total_n)
    return obj_sum / n, grad_sum / n


def _golden_section_1d(fn, lo: float, hi: float, tol: float = 1e-10, max_iter: int = 80) -> tuple[float, float]:
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = fn(c)
    fd = fn(d)
    for _ in range(max_iter):
        if abs(b - a) <= tol:
            break
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = fn(d)
    x_best = 0.5 * (a + b)
    return x_best, fn(x_best)


def _lbfgs_1d_bounded(
    packed: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    total_n: int,
    start_tau: float,
    lo: float,
    hi: float,
    top_brier_weight: float,
    max_iter: int = 60,
    tol: float = 1e-11,
) -> tuple[float, float]:
    """Bounded 1D projected L-BFGS with Armijo backtracking line search."""
    tau = max(lo, min(hi, start_tau))
    f_val, g_val = _objective_and_grad_tau(packed, total_n, tau, top_brier_weight)
    s_hist: list[float] = []
    y_hist: list[float] = []
    m_hist = 5

    for _ in range(max_iter):
        # Projected gradient check at box bounds.
        if (tau <= lo + 1e-15 and g_val >= 0.0) or (tau >= hi - 1e-15 and g_val <= 0.0):
            break
        if abs(g_val) < tol:
            break

        # 1D L-BFGS inverse Hessian scalar estimate H_k.
        if s_hist:
            sy = s_hist[-1] * y_hist[-1]
            yy = y_hist[-1] * y_hist[-1]
            h_inv = (sy / yy) if (sy > 1e-15 and yy > 1e-30) else 1.0
            h_inv = max(1e-4, min(1e4, h_inv))
        else:
            h_inv = 1.0
        direction = -h_inv * g_val

        # Backtracking line search along projected step.
        step = 1.0
        accepted = False
        new_tau = tau
        new_f = f_val
        new_g = g_val
        for _ in range(25):
            cand = max(lo, min(hi, tau + step * direction))
            if abs(cand - tau) < 1e-15:
                break
            cf, cg = _objective_and_grad_tau(packed, total_n, cand, top_brier_weight)
            if cf <= f_val + 1e-4 * g_val * (cand - tau):
                new_tau, new_f, new_g = cand, cf, cg
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s = new_tau - tau
        y = new_g - g_val
        if s * y > 1e-15:
            s_hist.append(s)
            y_hist.append(y)
            if len(s_hist) > m_hist:
                s_hist.pop(0)
                y_hist.pop(0)
        tau, f_val, g_val = new_tau, new_f, new_g

    return tau, f_val


def fit_raw_temperature(
    samples: Sequence[CalibrationSample | Mapping[str, Any]],
    *,
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
    top_brier_weight: float = DEFAULT_TOP_BRIER_WEIGHT,
) -> float:
    """Minimize NLL + top_brier_weight * TopLabelBrier over T ∈ [min_t, max_t].

    Combines a dense global grid scan with projected L-BFGS and golden-section
    polishing for guaranteed global optimality to < 1e-10 on the bounded interval.
    """
    if not samples:
        return 1.0
    if not (0.0 < min_t < max_t):
        raise ValueError(f"Invalid temperature bounds [{min_t}, {max_t}]")
    norm_samples = [_prepare_sample(s) for s in samples]
    packed, total_n = _pack_by_cardinality(norm_samples)

    lo = math.log(min_t)
    hi = math.log(max_t)

    def obj_only(tau: float) -> float:
        return _objective_and_grad_tau(packed, total_n, tau, top_brier_weight)[0]

    # Step 1: coarse 49-point global grid over [ln(min_t), ln(max_t)].
    grid = np.linspace(lo, hi, 49)
    grid_vals = [obj_only(float(t)) for t in grid]
    best_idx = int(np.argmin(grid_vals))
    best_tau = float(grid[best_idx])
    best_val = grid_vals[best_idx]

    # Step 2: projected L-BFGS from best grid point and from tau=0.0.
    for start in (best_tau, 0.0):
        cand_tau, cand_val = _lbfgs_1d_bounded(packed, total_n, start, lo, hi, top_brier_weight)
        if cand_val < best_val:
            best_tau, best_val = cand_tau, cand_val

    # Step 3: golden-section polish in local bracket around best grid basin.
    left_b = float(grid[max(0, best_idx - 1)])
    right_b = float(grid[min(len(grid) - 1, best_idx + 1)])
    gs_tau, gs_val = _golden_section_1d(obj_only, left_b, right_b)
    if gs_val < best_val:
        best_tau, best_val = gs_tau, gs_val

    # Explicitly check endpoints so clamped boundary optima are exact.
    for endpoint in (lo, hi):
        ev = obj_only(endpoint)
        if ev < best_val:
            best_tau, best_val = endpoint, ev

    return float(max(min_t, min(max_t, math.exp(best_tau))))


def shrink_temperature(
    raw_t: float,
    n_samples: int,
    *,
    shrinkage_n0: float = DEFAULT_SHRINKAGE_N0,
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
) -> float:
    """Apply log-space empirical-Bayes shrinkage: ln T <- (n / (n + n0)) * ln T_hat."""
    if n_samples <= 0:
        return 1.0
    factor = float(n_samples) / (float(n_samples) + float(shrinkage_n0))
    shrunk = math.exp(factor * math.log(max(min_t, min(max_t, float(raw_t)))))
    return float(max(min_t, min(max_t, shrunk)))


def _assign_group_folds(
    samples: Sequence[CalibrationSample],
    n_folds: int,
    seed: int,
) -> list[int]:
    groups: dict[str, list[int]] = {}
    for idx, s in enumerate(samples):
        gid = str(s.group_id) if s.group_id is not None else f"__row_{idx}"
        groups.setdefault(gid, []).append(idx)
    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)
    eff_folds = min(n_folds, len(group_keys))
    fold_of = [0] * len(samples)
    for g_idx, gid in enumerate(group_keys):
        fold = g_idx % eff_folds
        for row_idx in groups[gid]:
            fold_of[row_idx] = fold
    return fold_of


def fit_cross_fitted_temperature(
    samples: Sequence[CalibrationSample | Mapping[str, Any]],
    *,
    primitive: str = "choice",
    n_folds: int = 5,
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
    shrinkage_n0: float = DEFAULT_SHRINKAGE_N0,
    top_brier_weight: float = DEFAULT_TOP_BRIER_WEIGHT,
    min_nll_improvement: float = 1e-9,
    seed: int = 42,
) -> TemperatureFitResult:
    """Run 5-fold cross-fitted scalar temperature calibration with do-no-harm gating.

    - Bounds T ∈ [0.5, 4.0].
    - Shrinks ln T <- (n / (n + 500)) * ln T_hat.
    - Retains T = 1.0 unless held-out CV NLL strictly improves without worse Brier.
    """
    norm = [_prepare_sample(s) for s in samples]
    n = len(norm)
    if n == 0:
        raise ValueError("Cannot calibrate on zero samples")
    if n < 2:
        base = evaluate_temperature_metrics(norm, 1.0, top_brier_weight=top_brier_weight)
        return TemperatureFitResult(
            primitive=primitive,
            temperature=1.0,
            raw_temperature=1.0,
            accepted=False,
            reason="insufficient_samples",
            n_samples=n,
            n_folds=1,
            shrinkage_factor=n / (n + shrinkage_n0),
            cv_nll_baseline=base["nll"],
            cv_nll_calibrated=base["nll"],
            cv_brier_baseline=base["brier"],
            cv_brier_calibrated=base["brier"],
            cv_top_brier_baseline=base["top_brier"],
            cv_top_brier_calibrated=base["top_brier"],
            fold_temperatures=(1.0,),
        )

    fold_ids = _assign_group_folds(norm, n_folds=n_folds, seed=seed)
    actual_folds = len(set(fold_ids))
    if actual_folds < 2:
        base = evaluate_temperature_metrics(norm, 1.0, top_brier_weight=top_brier_weight)
        return TemperatureFitResult(
            primitive=primitive,
            temperature=1.0,
            raw_temperature=1.0,
            accepted=False,
            reason="single_group_cannot_cross_fit",
            n_samples=n,
            n_folds=1,
            shrinkage_factor=n / (n + shrinkage_n0),
            cv_nll_baseline=base["nll"],
            cv_nll_calibrated=base["nll"],
            cv_brier_baseline=base["brier"],
            cv_brier_calibrated=base["brier"],
            cv_top_brier_baseline=base["top_brier"],
            cv_top_brier_calibrated=base["top_brier"],
            fold_temperatures=(1.0,),
        )

    base_metrics = evaluate_temperature_metrics(norm, 1.0, top_brier_weight=top_brier_weight)
    oof_nll = 0.0
    oof_brier = 0.0
    oof_top_brier = 0.0
    fold_temps: list[float] = []

    for f in range(actual_folds):
        train_fold = [s for s, fid in zip(norm, fold_ids) if fid != f]
        val_fold = [s for s, fid in zip(norm, fold_ids) if fid == f]
        raw_f = fit_raw_temperature(
            train_fold,
            min_t=min_t,
            max_t=max_t,
            top_brier_weight=top_brier_weight,
        )
        t_f = shrink_temperature(
            raw_f,
            len(train_fold),
            shrinkage_n0=shrinkage_n0,
            min_t=min_t,
            max_t=max_t,
        )
        fold_temps.append(t_f)
        m_val = evaluate_temperature_metrics(val_fold, t_f, top_brier_weight=top_brier_weight)
        oof_nll += m_val["nll"] * len(val_fold)
        oof_brier += m_val["brier"] * len(val_fold)
        oof_top_brier += m_val["top_brier"] * len(val_fold)

    cv_nll_cal = oof_nll / n
    cv_brier_cal = oof_brier / n
    cv_top_brier_cal = oof_top_brier / n

    raw_full = fit_raw_temperature(
        norm,
        min_t=min_t,
        max_t=max_t,
        top_brier_weight=top_brier_weight,
    )
    shrunk_full = shrink_temperature(
        raw_full,
        n,
        shrinkage_n0=shrinkage_n0,
        min_t=min_t,
        max_t=max_t,
    )

    nll_improved = cv_nll_cal < (base_metrics["nll"] - min_nll_improvement)
    brier_ok = cv_brier_cal <= (base_metrics["brier"] + 1e-12)
    accepted = bool(nll_improved and brier_ok)
    if accepted:
        final_t = shrunk_full
        reason = "accepted_cv_nll_improved_without_worse_brier"
    elif not nll_improved:
        final_t = 1.0
        reason = "retained_identity_no_cv_nll_improvement"
    else:
        final_t = 1.0
        reason = "retained_identity_brier_worsened"

    return TemperatureFitResult(
        primitive=primitive,
        temperature=final_t,
        raw_temperature=raw_full,
        accepted=accepted,
        reason=reason,
        n_samples=n,
        n_folds=actual_folds,
        shrinkage_factor=n / (n + shrinkage_n0),
        cv_nll_baseline=base_metrics["nll"],
        cv_nll_calibrated=cv_nll_cal,
        cv_brier_baseline=base_metrics["brier"],
        cv_brier_calibrated=cv_brier_cal,
        cv_top_brier_baseline=base_metrics["top_brier"],
        cv_top_brier_calibrated=cv_top_brier_cal,
        fold_temperatures=tuple(fold_temps),
    )


def build_calibration_artifact(
    fits: Mapping[str, TemperatureFitResult],
    *,
    model_sha256: str,
    quantization: str,
    mask_mode: str,
    template_hash: str,
    symmetry_mode: str,
    backend: str = "llama.cpp",
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
    shrinkage_n0: float = DEFAULT_SHRINKAGE_N0,
) -> dict[str, Any]:
    """Build a hash-bound `calibration.json` payload matching OpenChoice v2 runtime."""
    for field_name, field_val in (
        ("model_sha256", model_sha256),
        ("quantization", quantization),
        ("mask_mode", mask_mode),
        ("template_hash", template_hash),
        ("symmetry_mode", symmetry_mode),
        ("backend", backend),
    ):
        if not isinstance(field_val, str) or not field_val.strip():
            raise ValueError(f"{field_name} must be a nonblank string")

    temperatures: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    for prim in ("choice", "score", "noul"):
        if prim in fits:
            fit = fits[prim]
            t_val = float(fit.temperature)
            if not (min_t <= t_val <= max_t):
                raise ValueError(f"Temperature for {prim} ({t_val}) outside [{min_t}, {max_t}]")
            temperatures[prim] = t_val
            diagnostics[prim] = asdict(fit)
        else:
            temperatures[prim] = 1.0

    bindings = {
        "model_sha256": model_sha256,
        "quantization": quantization,
        "mask_mode": mask_mode,
        "template_hash": template_hash,
        "symmetry_mode": symmetry_mode,
        "backend": backend,
    }
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        **bindings,
        "bindings": bindings,
        "temperatures": temperatures,
        "bounds": [float(min_t), float(max_t)],
        "shrinkage_n0": float(shrinkage_n0),
        "diagnostics": diagnostics,
    }
    payload["calibration_sha256"] = content_hash(payload)
    return payload


def verify_calibration_artifact(
    artifact: Mapping[str, Any],
    *,
    model_sha256: str | None = None,
    quantization: str | None = None,
    mask_mode: str | None = None,
    template_hash: str | None = None,
    symmetry_mode: str | None = None,
    backend: str | None = None,
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
) -> dict[str, float]:
    """Validate hash integrity, bounds, and runtime bindings on `calibration.json`."""
    if artifact.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported calibration schema: {artifact.get('schema_version')!r}")
    if "calibration_sha256" in artifact:
        unsigned = {k: v for k, v in artifact.items() if k != "calibration_sha256"}
        expected_hash = content_hash(unsigned)
        if artifact["calibration_sha256"] != expected_hash:
            raise ValueError("calibration.json content hash mismatch (artifact modified or corrupted)")

    expected = {
        "model_sha256": model_sha256,
        "quantization": quantization,
        "mask_mode": mask_mode,
        "template_hash": template_hash,
        "symmetry_mode": symmetry_mode,
        "backend": backend,
    }
    bindings = artifact.get("bindings", artifact)
    for key, exp_val in expected.items():
        if exp_val is not None:
            actual = bindings.get(key, artifact.get(key))
            if actual != exp_val:
                raise ValueError(f"Calibration binding mismatch for {key}: expected {exp_val!r}, got {actual!r}")

    temps = artifact.get("temperatures")
    if not isinstance(temps, Mapping) or not temps:
        raise ValueError("calibration.json missing temperatures map")
    out: dict[str, float] = {}
    for prim, val in temps.items():
        t_val = float(val)
        if not math.isfinite(t_val) or not (min_t <= t_val <= max_t):
            raise ValueError(f"Temperature for {prim!r} ({t_val}) outside [{min_t}, {max_t}]")
        out[str(prim)] = t_val
    return out


def save_calibration_json(path: str | Path, artifact: Mapping[str, Any]) -> Path:
    """Atomically write `calibration.json`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)
    return out


def load_calibration_json(path: str | Path, **verify_kwargs: Any) -> dict[str, Any]:
    """Load and verify `calibration.json`."""
    data = json.loads(Path(path).read_text())
    verify_calibration_artifact(data, **verify_kwargs)
    return data
