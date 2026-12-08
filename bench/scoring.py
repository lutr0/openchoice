"""Exact Artificial Analysis Decision Index v2.1 scoring & Murphy decomposition.

Implements the converged mathematical specification (Astra + Fable + AA v2.1):
1. Item Decision Score:
     D = 50 * (1 + c - (p_chosen - c)^2)
   where `p_chosen` is the raw probability assigned to the selected top
   **non-decline** option WITHOUT renormalizing out decline mass.
   - Outright decline (`p_decline == 1.0` or zero non-decline mass) scores `50.0`
     with `c = 0.0` and `p_chosen = 0.0` (never counted as correct).
   - Ties among top non-decline options are scored by exact expected value under
     uniform random tie-breaking: `c = (# correct in tied set) / |tied set|`,
     `brier = c * (p - 1)^2 + (1 - c) * p^2`, `D = 50 * (1 + c - brier)`.
   - Missing / errored / malformed items receive AA's uniform-guess treatment
     over the K options AND are explicitly counted in `n_errors` / `error_rate`.
2. Murphy Decomposition:
     Brier = REL - RES + acc * (1 - acc)
     D     = 50 * (1 + acc^2 + RES - REL)
   Computed both at exact unique forecast values (satisfying the algebraic
   identity to < 1e-12) and over equal-width calibration bins (with ECE, MCE,
   and within-bin variance correction), plus full multiclass Brier alongside
   AA's selected-answer Brier.
3. AA-Paperclip (30% weight):
     c_doc = prod_{j=1..15} c_j
     p_doc = prod_{j=1..15} p_j
     D_doc = 50 * (1 + c_doc - (p_doc - c_doc)^2)  [generalized for ties]
   Plus per-question accuracy, single-spoiler diagnostics, and worst-field table.
4. AA-Symmetry v1.1 (15% weight):
   Across equivalent forms v in V of a base question:
     - 0.0 if any form errors or if the semantic argmax winner flips across forms;
     - else 100 * (1 - (max_v m_v - min_v m_v)),
       where m_v = (p_top,v - 1/K) / (1 - 1/K).
   Plus separate AA all-pass 5pp spread diagnostic and flip-rate!
5. Weighted AA v2.1 Composite:
     0.30*Paperclip + 0.15*EvalSafe + 0.15*Omniscience + 0.15*HLE_MC
     + 0.15*Symmetry + 0.10*When2Call
6. Paired Parent/Document-Clustered Stratified Bootstrap (95% CI on A - B).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

PROB_SUM_TOL = 1e-3
PROB_RENORM_TOL = 2e-2
TIE_ATOL = 1e-12

AA_V21_WEIGHTS: dict[str, float] = {
    "paperclip": 0.30,
    "evalsafe": 0.15,
    "omniscience": 0.15,
    "hle_mc": 0.15,
    "symmetry": 0.15,
    "when2call": 0.10,
}

PUBLISHED_REFERENCES: dict[str, dict[str, Any]] = {
    "gemini-decision-1": {
        "provider": "Google (Gemini Decisions API)",
        "aa_v21_index": 66.0,
        "jevbench231_accuracy": 213 / 231,
        "jevbench231_correct": 213,
        "jevbench231_total": 231,
        "jevbench231_pct": 92.2,
        "latency_ms_reported": 211.0,
        "price_usd_per_1m_tasks": 345.0,
        "aa_v21_axes_secondary": {
            "paperclip": 56.8,
            "evalsafe": 87.2,
            "omniscience": 66.3,
            "hle_mc": 48.7,
            "symmetry": 70.5,
            "when2call": 80.5,
        },
        "source": "Artificial Analysis Decision Index v2.1 & Google Launch Benchmark Chart",
    },
    "bison-1": {
        "provider": "Base Labs (Gemma-4-31B post-train, MIT+Apache-2.0)",
        "aa_v21_index": 76.0,
        "aa_v21_unrounded": 75.9,
        "brier": 0.14,
        "aa_v21_axes": {
            "paperclip": 73.0,
            "evalsafe": 93.0,
            "omniscience": 60.0,
            "hle_mc": 51.0,
            "symmetry": 89.0,
            "when2call": 98.0,
        },
        "source": "https://huggingface.co/baselabs/bison-1",
    },
    "mammoth-1": {
        "provider": "Base Labs (Qwen3.5-27B post-train, MIT)",
        "aa_v21_index": 71.4,
        "source": "https://huggingface.co/baselabs/mammoth-1",
    },
    "d1.3-ultra": {
        "provider": "Liquid AI",
        "aa_v21_index": 76.4,
        "latency_ms_reported": 191.0,
        "price_usd_per_1m_tasks": 133.0,
        "source": "https://artificialanalysis.ai/decision-models/d1-3-ultra",
    },
    "openchoice-9b-v0.2.0": {
        "provider": "OpenChoice v0.2.0 (Qwen3.5-9B GGUF Q4_K_M CPU)",
        "aa_v21_index": None,
        "jevbench231_accuracy": 188 / 231,
        "jevbench231_correct": 188,
        "jevbench231_total": 231,
        "jevbench231_pct": 81.39,
        "nimble_public_micro": 2926 / 3880,
        "nimble_public_macro": 0.7472,
        "sciq_test_accuracy": 0.953,
        "source": "RESULTS.md / results/gguf-jevbench.json",
    },
    "bespoke-nimble-9b": {
        "provider": "Bespoke Labs (Qwen3.5-9B LoRA)",
        "aa_v21_index": None,
        "jevbench231_accuracy": 184 / 231,
        "jevbench231_correct": 184,
        "jevbench231_total": 231,
        "jevbench231_pct": 79.65,
        "nimble_public_micro": 0.759,
        "nimble_public_macro": 0.748,
        "source": "RESULTS.md (author-published)",
    },
    "jev-1.13.0": {
        "provider": "TypeSafe AI",
        "aa_v21_index": None,
        "jevbench231_accuracy": 200 / 231,
        "jevbench231_correct": 200,
        "jevbench231_total": 231,
        "jevbench231_pct": 86.58,
        "nimble_public_micro": 0.773,
        "nimble_public_macro": 0.760,
        "source": "RESULTS.md (author-published)",
    },
}


@dataclass(frozen=True)
class ItemScoreResult:
    """Scored outcome for a single decision question under AA v2.1 rules."""

    item_id: str
    parent_id: str
    decision_score: float
    correctness: float
    p_chosen: float
    selected_brier: float
    multiclass_brier: float
    chosen_options: tuple[str, ...]
    decline_prob: float
    declined_outright: bool
    is_tie: bool
    is_error: bool
    error_reason: str | None = None
    renormalized_rounding: bool = False
    category: str = ""
    field_name: str = ""


@dataclass(frozen=True)
class CalibrationBin:
    lo: float
    hi: float
    count: int
    mean_confidence: float | None
    mean_accuracy: float | None
    gap: float | None


@dataclass(frozen=True)
class MurphyDecomposition:
    """Exact and binned Murphy decomposition for selected-answer forecasts."""

    n_items: int
    accuracy: float
    selected_brier: float
    multiclass_brier: float
    rel_exact: float
    res_exact: float
    uncertainty: float
    decision_score: float
    decision_score_from_murphy: float
    murphy_identity_gap: float
    rel_binned: float
    res_binned: float
    within_bin_term: float
    ece: float
    mce: float
    bins: tuple[CalibrationBin, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_items": self.n_items,
            "accuracy": self.accuracy,
            "selected_brier": self.selected_brier,
            "multiclass_brier": self.multiclass_brier,
            "rel_exact": self.rel_exact,
            "res_exact": self.res_exact,
            "uncertainty": self.uncertainty,
            "decision_score": self.decision_score,
            "decision_score_from_murphy": self.decision_score_from_murphy,
            "murphy_identity_gap": self.murphy_identity_gap,
            "rel_binned": self.rel_binned,
            "res_binned": self.res_binned,
            "within_bin_term": self.within_bin_term,
            "ece": self.ece,
            "mce": self.mce,
            "bins": [
                {
                    "lo": b.lo,
                    "hi": b.hi,
                    "count": b.count,
                    "mean_confidence": b.mean_confidence,
                    "mean_accuracy": b.mean_accuracy,
                    "gap": b.gap,
                }
                for b in self.bins
            ],
        }


@dataclass(frozen=True)
class SuiteScoreResult:
    """Aggregated metrics for an item-scored benchmark axis."""

    axis: str
    n_items: int
    n_errors: int
    error_rate: float
    n_ties: int
    n_declined_outright: int
    mean_decline_prob: float
    coverage: float
    non_hallucination_rate: float
    decision_score: float
    accuracy: float
    selected_brier: float
    multiclass_brier: float
    murphy: MurphyDecomposition
    items: tuple[ItemScoreResult, ...]
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "n_items": self.n_items,
            "n_errors": self.n_errors,
            "error_rate": self.error_rate,
            "n_ties": self.n_ties,
            "n_declined_outright": self.n_declined_outright,
            "mean_decline_prob": self.mean_decline_prob,
            "coverage": self.coverage,
            "non_hallucination_rate": self.non_hallucination_rate,
            "decision_score": self.decision_score,
            "accuracy": self.accuracy,
            "selected_brier": self.selected_brier,
            "multiclass_brier": self.multiclass_brier,
            "murphy": self.murphy.to_dict(),
            "by_category": self.by_category,
        }


@dataclass(frozen=True)
class PaperclipDocResult:
    """Document-level joint 15-question AA-Paperclip result."""

    doc_id: str
    parent_id: str
    n_questions: int
    c_doc: float
    p_doc: float
    selected_brier_doc: float
    decision_score_doc: float
    question_accuracy: float
    n_question_errors: int
    is_doc_error: bool
    wrong_fields: tuple[str, ...]
    question_results: tuple[ItemScoreResult, ...]


@dataclass(frozen=True)
class PaperclipSuiteResult:
    """Aggregated AA-Paperclip document & sub-question diagnostics."""

    n_documents: int
    n_questions_total: int
    n_doc_errors: int
    n_question_errors: int
    decision_score: float
    all_pass_accuracy: float
    per_question_accuracy: float
    selected_brier_doc: float
    mean_p_doc: float
    single_spoiler_docs: int
    murphy_doc: MurphyDecomposition
    murphy_question: MurphyDecomposition
    worst_fields: list[dict[str, Any]]
    by_category: dict[str, dict[str, float]]
    documents: tuple[PaperclipDocResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_documents": self.n_documents,
            "n_questions_total": self.n_questions_total,
            "n_doc_errors": self.n_doc_errors,
            "n_question_errors": self.n_question_errors,
            "decision_score": self.decision_score,
            "all_pass_accuracy": self.all_pass_accuracy,
            "per_question_accuracy": self.per_question_accuracy,
            "selected_brier_doc": self.selected_brier_doc,
            "mean_p_doc": self.mean_p_doc,
            "single_spoiler_docs": self.single_spoiler_docs,
            "murphy_doc": self.murphy_doc.to_dict(),
            "murphy_question": self.murphy_question.to_dict(),
            "worst_fields": self.worst_fields,
            "by_category": self.by_category,
        }


@dataclass(frozen=True)
class SymmetryGroupResult:
    """AA-Symmetry v1.1 outcome across all equivalent forms of one base question."""

    base_question_id: str
    parent_id: str
    family: str
    n_forms: int
    n_options: int
    symmetry_score: float
    winner_flipped: bool
    has_error: bool
    winning_semantic_id: str | None
    canonical_correct: bool
    margin_min: float
    margin_max: float
    margin_spread: float
    raw_prob_spread: float
    passes_5pp_all_pass: bool


@dataclass(frozen=True)
class SymmetrySuiteResult:
    """Aggregated AA-Symmetry v1.1 suite score & diagnostics."""

    n_groups: int
    n_forms_total: int
    n_error_groups: int
    symmetry_score: float
    flip_rate: float
    all_pass_5pp_rate: float
    canonical_accuracy: float
    mean_margin_spread_unflipped: float
    by_family: dict[str, dict[str, float]]
    groups: tuple[SymmetryGroupResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_groups": self.n_groups,
            "n_forms_total": self.n_forms_total,
            "n_error_groups": self.n_error_groups,
            "symmetry_score": self.symmetry_score,
            "flip_rate": self.flip_rate,
            "all_pass_5pp_rate": self.all_pass_5pp_rate,
            "canonical_accuracy": self.canonical_accuracy,
            "mean_margin_spread_unflipped": self.mean_margin_spread_unflipped,
            "by_family": self.by_family,
        }


@dataclass(frozen=True)
class BootstrapResult:
    """Paired parent/document-clustered stratified bootstrap interval for A - B."""

    model_a: str
    model_b: str
    n_replicates: int
    seed: int
    score_a: float
    score_b: float
    diff_mean_point: float
    diff_boot_mean: float
    diff_se: float
    ci95_low: float
    ci95_high: float
    p_value_two_sided: float
    prob_a_beats_b: float
    per_axis: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_replicates": self.n_replicates,
            "seed": self.seed,
            "score_a": self.score_a,
            "score_b": self.score_b,
            "diff_mean_point": self.diff_mean_point,
            "diff_boot_mean": self.diff_boot_mean,
            "diff_se": self.diff_se,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
            "p_value_two_sided": self.p_value_two_sided,
            "prob_a_beats_b": self.prob_a_beats_b,
            "per_axis": self.per_axis,
        }


def sanitize_distribution(
    probs: Mapping[str, Any] | None,
    option_ids: Sequence[str],
    *,
    sum_tol: float = PROB_SUM_TOL,
    renorm_tol: float = PROB_RENORM_TOL,
) -> tuple[dict[str, float] | None, bool, str | None]:
    """Validate probability dict over exact `option_ids`.

    Returns `(clean_probs, was_renormalized, error_reason)`.
    Fails closed (returns `None`) if keys mismatch, any probability is non-finite
    or outside `[0, 1]`, or sum deviates from 1.0 by more than `renorm_tol`.
    """
    if probs is None or not isinstance(probs, Mapping):
        return None, False, "missing_or_non_mapping_probabilities"
    expected = set(option_ids)
    actual = set(probs.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        return None, False, f"option_keys_mismatch:missing={missing},extra={extra}"

    clean: dict[str, float] = {}
    total = 0.0
    for key in option_ids:
        raw = probs[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return None, False, f"non_numeric_prob:{key}"
        val = float(raw)
        if not math.isfinite(val) or val < -1e-12 or val > 1.0 + 1e-12:
            return None, False, f"prob_out_of_bounds:{key}={val}"
        val = max(0.0, min(1.0, val))
        clean[key] = val
        total += val

    if abs(total - 1.0) <= sum_tol:
        return clean, False, None
    if abs(total - 1.0) <= renorm_tol and total > 0.0:
        return {k: v / total for k, v in clean.items()}, True, None
    return None, False, f"prob_sum_out_of_tolerance:{total:.6f}"


def score_decision_item(
    option_probs: Mapping[str, Any] | None,
    option_ids: Sequence[str],
    gold_option_id: str,
    *,
    decline_option_id: str | None = None,
    item_id: str = "",
    parent_id: str = "default",
    error: str | None = None,
    category: str = "",
    field_name: str = "",
) -> ItemScoreResult:
    """Compute exact AA Decision Index v2.1 item score & Brier quantities.

    Formula:
      D = 50 * (1 + c - (p_chosen - c)^2)
    generalized under ties to exact random tie-breaking expectation:
      brier = c * (p_chosen - 1)^2 + (1 - c) * p_chosen^2
      D     = 50 * (1 + c - brier)
    which equals `50 * (1 + c - (p_chosen - c)^2)` identically whenever `c in {0, 1}`.
    """
    if not option_ids:
        raise ValueError("option_ids must be non-empty")
    if gold_option_id not in option_ids:
        raise ValueError(f"gold_option_id {gold_option_id!r} not in option_ids {list(option_ids)!r}")
    if decline_option_id is not None:
        if decline_option_id not in option_ids:
            raise ValueError(f"decline_option_id {decline_option_id!r} not in option_ids")
        if decline_option_id == gold_option_id:
            raise ValueError("decline_option_id cannot be gold_option_id")

    is_error = False
    error_reason: str | None = None
    renormalized = False

    if error is not None:
        is_error = True
        error_reason = error
        clean = None
    else:
        clean, renormalized, val_err = sanitize_distribution(option_probs, option_ids)
        if clean is None:
            is_error = True
            error_reason = val_err

    # AA uniform-guess treatment on missing or errored responses:
    # uniform mass over non-decline options (or all options when no decline exists),
    # while explicitly logging `is_error = True`.
    if clean is None:
        active_ids = [k for k in option_ids if k != decline_option_id]
        u = 1.0 / len(active_ids)
        clean = {k: (0.0 if k == decline_option_id else u) for k in option_ids}

    decline_prob = clean[decline_option_id] if decline_option_id is not None else 0.0
    non_decline_ids = [k for k in option_ids if k != decline_option_id]

    multiclass_brier = math.fsum(
        (clean[k] - (1.0 if k == gold_option_id else 0.0)) ** 2 for k in option_ids
    )

    max_non_decline = max(clean[k] for k in non_decline_ids)

    # Outright decline: 100% mass on the decline option (zero mass on every
    # non-decline option). Per AA v2.1 methodology, outright decline is NOT a
    # correct answer (`c = 0.0`, `p_chosen = 0.0`) and scores `50.0` exactly.
    if decline_option_id is not None and max_non_decline <= TIE_ATOL:
        return ItemScoreResult(
            item_id=item_id,
            parent_id=parent_id,
            decision_score=50.0,
            correctness=0.0,
            p_chosen=0.0,
            selected_brier=0.0,
            multiclass_brier=multiclass_brier,
            chosen_options=(decline_option_id,),
            decline_prob=decline_prob,
            declined_outright=True,
            is_tie=False,
            is_error=is_error,
            error_reason=error_reason,
            renormalized_rounding=renormalized,
            category=category,
            field_name=field_name,
        )

    # Select top NON-DECLINE option(s) WITHOUT renormalizing out decline mass.
    tied = tuple(
        k for k in non_decline_ids if abs(clean[k] - max_non_decline) <= TIE_ATOL
    )
    is_tie = len(tied) > 1
    p_chosen = math.fsum(clean[k] for k in tied) / len(tied)
    c = (1.0 / len(tied)) if (gold_option_id in tied) else 0.0
    selected_brier = c * ((p_chosen - 1.0) ** 2) + (1.0 - c) * (p_chosen ** 2)
    decision_score = 50.0 * (1.0 + c - selected_brier)

    return ItemScoreResult(
        item_id=item_id,
        parent_id=parent_id,
        decision_score=decision_score,
        correctness=c,
        p_chosen=p_chosen,
        selected_brier=selected_brier,
        multiclass_brier=multiclass_brier,
        chosen_options=tied,
        decline_prob=decline_prob,
        declined_outright=False,
        is_tie=is_tie,
        is_error=is_error,
        error_reason=error_reason,
        renormalized_rounding=renormalized,
        category=category,
        field_name=field_name,
    )


def murphy_decomposition(
    p_chosen_values: Sequence[float],
    correctness_values: Sequence[float],
    selected_brier_values: Sequence[float] | None = None,
    multiclass_brier_values: Sequence[float] | None = None,
    *,
    n_bins: int = 10,
) -> MurphyDecomposition:
    """Compute exact & binned Murphy decomposition of AA Decision Score.

    Verifies the exact identity:
      selected_brier == REL_exact - RES_exact + acc * (1 - acc)
      decision_score == 50 * (1 + acc^2 + RES_exact - REL_exact)
    """
    n = len(p_chosen_values)
    if n == 0:
        raise ValueError("murphy_decomposition requires at least one item")
    if len(correctness_values) != n:
        raise ValueError("p_chosen_values and correctness_values length mismatch")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    p_arr = np.asarray(p_chosen_values, dtype=np.float64)
    c_arr = np.asarray(correctness_values, dtype=np.float64)

    if selected_brier_values is not None:
        b_arr = np.asarray(selected_brier_values, dtype=np.float64)
    else:
        b_arr = c_arr * np.square(p_arr - 1.0) + (1.0 - c_arr) * np.square(p_arr)

    if multiclass_brier_values is not None:
        mb_mean = float(np.mean(np.asarray(multiclass_brier_values, dtype=np.float64)))
    else:
        mb_mean = 2.0 * float(np.mean(b_arr))

    acc = float(np.mean(c_arr))
    brier = float(np.mean(b_arr))
    unc = acc * (1.0 - acc)
    d_score = 50.0 * (1.0 + acc - brier)

    # 1. Exact unique-value grouping (zero binning error!)
    groups: dict[float, list[float]] = defaultdict(list)
    for p_val, c_val in zip(p_arr.tolist(), c_arr.tolist(), strict=True):
        groups[p_val].append(c_val)

    rel_exact = 0.0
    res_exact = 0.0
    for v, cs in groups.items():
        w = len(cs) / n
        c_bar = math.fsum(cs) / len(cs)
        rel_exact += w * ((v - c_bar) ** 2)
        res_exact += w * ((c_bar - acc) ** 2)

    d_from_murphy = 50.0 * (1.0 + (acc ** 2) + res_exact - rel_exact)
    identity_gap = abs(d_score - d_from_murphy)

    # 2. Equal-width binned calibration diagnostics (REL_bin, RES_bin, ECE, MCE)
    bins_out: list[CalibrationBin] = []
    rel_binned = 0.0
    res_binned = 0.0
    within_bin_term = 0.0
    ece = 0.0
    mce = 0.0

    # Assign p in [0, 1] to bins [k/B, (k+1)/B), with p == 1.0 placed in last bin B-1.
    bin_indices = np.minimum(np.floor(p_arr * n_bins).astype(int), n_bins - 1)
    bin_indices = np.maximum(bin_indices, 0)

    for b_idx in range(n_bins):
        lo = b_idx / n_bins
        hi = (b_idx + 1) / n_bins
        mask = bin_indices == b_idx
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append(
                CalibrationBin(
                    lo=lo,
                    hi=hi,
                    count=0,
                    mean_confidence=None,
                    mean_accuracy=None,
                    gap=None,
                )
            )
            continue
        p_b = p_arr[mask]
        c_b = c_arr[mask]
        mean_p = float(np.mean(p_b))
        mean_c = float(np.mean(c_b))
        gap = abs(mean_p - mean_c)
        w = cnt / n
        rel_binned += w * ((mean_p - mean_c) ** 2)
        res_binned += w * ((mean_c - acc) ** 2)
        within_bin_term += float(np.sum((p_b - mean_p) * (p_b + mean_p - 2.0 * c_b))) / n
        ece += w * gap
        mce = max(mce, gap)
        bins_out.append(
            CalibrationBin(
                lo=lo,
                hi=hi,
                count=cnt,
                mean_confidence=mean_p,
                mean_accuracy=mean_c,
                gap=gap,
            )
        )

    return MurphyDecomposition(
        n_items=n,
        accuracy=acc,
        selected_brier=brier,
        multiclass_brier=mb_mean,
        rel_exact=rel_exact,
        res_exact=res_exact,
        uncertainty=unc,
        decision_score=d_score,
        decision_score_from_murphy=d_from_murphy,
        murphy_identity_gap=identity_gap,
        rel_binned=rel_binned,
        res_binned=res_binned,
        within_bin_term=within_bin_term,
        ece=ece,
        mce=mce,
        bins=tuple(bins_out),
    )


def score_decision_suite(
    axis: str,
    items: Sequence[ItemScoreResult],
    *,
    n_bins: int = 10,
) -> SuiteScoreResult:
    """Aggregate item-level `ItemScoreResult` records into axis summary + Murphy stats."""
    if not items:
        raise ValueError(f"score_decision_suite({axis!r}) received empty items")
    n = len(items)
    n_errors = sum(1 for it in items if it.is_error)
    n_ties = sum(1 for it in items if it.is_tie)
    n_declined = sum(1 for it in items if it.declined_outright)
    mean_decline = math.fsum(it.decline_prob for it in items) / n
    coverage = 1.0 - (n_declined / n)
    # Non-hallucination rate: either answered correctly OR declined outright (did not state wrong answer)
    non_hallucination = math.fsum(
        1.0 if it.declined_outright else it.correctness for it in items
    ) / n

    murphy = murphy_decomposition(
        [it.p_chosen for it in items],
        [it.correctness for it in items],
        [it.selected_brier for it in items],
        [it.multiclass_brier for it in items],
        n_bins=n_bins,
    )

    by_cat_groups: dict[str, list[ItemScoreResult]] = defaultdict(list)
    for it in items:
        if it.category:
            by_cat_groups[it.category].append(it)
    by_category: dict[str, dict[str, float]] = {}
    for cat, cat_items in sorted(by_cat_groups.items()):
        m = len(cat_items)
        by_category[cat] = {
            "n": float(m),
            "decision_score": math.fsum(x.decision_score for x in cat_items) / m,
            "accuracy": math.fsum(x.correctness for x in cat_items) / m,
            "selected_brier": math.fsum(x.selected_brier for x in cat_items) / m,
            "mean_decline_prob": math.fsum(x.decline_prob for x in cat_items) / m,
        }

    return SuiteScoreResult(
        axis=axis,
        n_items=n,
        n_errors=n_errors,
        error_rate=n_errors / n,
        n_ties=n_ties,
        n_declined_outright=n_declined,
        mean_decline_prob=mean_decline,
        coverage=coverage,
        non_hallucination_rate=non_hallucination,
        decision_score=murphy.decision_score,
        accuracy=murphy.accuracy,
        selected_brier=murphy.selected_brier,
        multiclass_brier=murphy.multiclass_brier,
        murphy=murphy,
        items=tuple(items),
        by_category=by_category,
    )


def score_paperclip_document(
    doc_id: str,
    question_results: Sequence[ItemScoreResult],
    *,
    parent_id: str | None = None,
    expected_questions: int = 15,
) -> PaperclipDocResult:
    """Score one AA-Paperclip document over M=15 questions as a joint decision.

      c_doc = prod_{j=1..M} c_j
      p_doc = prod_{j=1..M} p_j
      brier_doc = c_doc * (p_doc - 1)^2 + (1 - c_doc) * p_doc^2
      D_doc = 50 * (1 + c_doc - brier_doc)
    """
    if len(question_results) != expected_questions:
        raise ValueError(
            f"Document {doc_id!r} has {len(question_results)} questions, "
            f"expected {expected_questions}"
        )
    c_doc = 1.0
    p_doc = 1.0
    wrong_fields: list[str] = []
    n_q_errors = 0
    for idx, qr in enumerate(question_results):
        c_doc *= qr.correctness
        p_doc *= qr.p_chosen
        if qr.is_error:
            n_q_errors += 1
        if qr.correctness < 1.0 - 1e-9:
            wrong_fields.append(qr.field_name or qr.item_id or f"q{idx:02d}")

    brier_doc = c_doc * ((p_doc - 1.0) ** 2) + (1.0 - c_doc) * (p_doc ** 2)
    d_doc = 50.0 * (1.0 + c_doc - brier_doc)
    q_acc = math.fsum(qr.correctness for qr in question_results) / len(question_results)

    return PaperclipDocResult(
        doc_id=doc_id,
        parent_id=parent_id or doc_id,
        n_questions=len(question_results),
        c_doc=c_doc,
        p_doc=p_doc,
        selected_brier_doc=brier_doc,
        decision_score_doc=d_doc,
        question_accuracy=q_acc,
        n_question_errors=n_q_errors,
        is_doc_error=n_q_errors > 0,
        wrong_fields=tuple(wrong_fields),
        question_results=tuple(question_results),
    )


def score_paperclip_suite(
    documents: Sequence[PaperclipDocResult],
    *,
    n_bins: int = 10,
) -> PaperclipSuiteResult:
    """Aggregate AA-Paperclip document scores, sub-question stats & worst-field diagnostics."""
    if not documents:
        raise ValueError("score_paperclip_suite received empty documents")
    n_docs = len(documents)
    all_q: list[ItemScoreResult] = []
    field_totals: dict[str, int] = defaultdict(int)
    field_errors: dict[str, float] = defaultdict(float)
    field_single_spoilers: dict[str, int] = defaultdict(int)
    single_spoiler_docs = 0

    for doc in documents:
        all_q.extend(doc.question_results)
        if len(doc.wrong_fields) == 1:
            single_spoiler_docs += 1
            field_single_spoilers[doc.wrong_fields[0]] += 1
        for idx, qr in enumerate(doc.question_results):
            fname = qr.field_name or f"q{idx:02d}"
            field_totals[fname] += 1
            field_errors[fname] += 1.0 - qr.correctness

    murphy_doc = murphy_decomposition(
        [d.p_doc for d in documents],
        [d.c_doc for d in documents],
        [d.selected_brier_doc for d in documents],
        n_bins=n_bins,
    )
    murphy_q = murphy_decomposition(
        [q.p_chosen for q in all_q],
        [q.correctness for q in all_q],
        [q.selected_brier for q in all_q],
        [q.multiclass_brier for q in all_q],
        n_bins=n_bins,
    )

    worst_fields = sorted(
        [
            {
                "field_name": fname,
                "n": field_totals[fname],
                "error_rate": field_errors[fname] / field_totals[fname],
                "accuracy": 1.0 - (field_errors[fname] / field_totals[fname]),
                "single_spoiler_count": field_single_spoilers[fname],
            }
            for fname in field_totals
        ],
        key=lambda row: (-row["error_rate"], -row["single_spoiler_count"], row["field_name"]),
    )

    by_cat_groups: dict[str, list[ItemScoreResult]] = defaultdict(list)
    for qr in all_q:
        if qr.category:
            by_cat_groups[qr.category].append(qr)
    by_category = {
        cat: {
            "n": float(len(qs)),
            "accuracy": math.fsum(x.correctness for x in qs) / len(qs),
            "decision_score": math.fsum(x.decision_score for x in qs) / len(qs),
            "selected_brier": math.fsum(x.selected_brier for x in qs) / len(qs),
        }
        for cat, qs in sorted(by_cat_groups.items())
    }

    return PaperclipSuiteResult(
        n_documents=n_docs,
        n_questions_total=len(all_q),
        n_doc_errors=sum(1 for d in documents if d.is_doc_error),
        n_question_errors=sum(d.n_question_errors for d in documents),
        decision_score=murphy_doc.decision_score,
        all_pass_accuracy=murphy_doc.accuracy,
        per_question_accuracy=murphy_q.accuracy,
        selected_brier_doc=murphy_doc.selected_brier,
        mean_p_doc=math.fsum(d.p_doc for d in documents) / n_docs,
        single_spoiler_docs=single_spoiler_docs,
        murphy_doc=murphy_doc,
        murphy_question=murphy_q,
        worst_fields=worst_fields,
        by_category=by_category,
        documents=tuple(documents),
    )


def score_symmetry_group(
    base_question_id: str,
    forms: Sequence[Mapping[str, Any]],
    *,
    parent_id: str | None = None,
    family: str = "state_embedded_order",
    canonical_gold_semantic_id: str | None = None,
) -> SymmetryGroupResult:
    """Score one AA-Symmetry v1.1 base question across equivalent forms v in V.

    Each element of `forms` must contain:
      - `option_ids`: ordered sequence of rendered option keys for form v
      - `option_probs`: mapping option_key -> probability (or None if errored)
      - `semantic_option_map`: mapping option_key -> canonical semantic concept ID
      - `error` (optional): str | None

    Exact AA-Symmetry v1.1 rule:
      - If ANY form errors or has invalid distribution -> 0.0 (`has_error = True`)
      - Map each form's argmax to its semantic concept ID (ties broken by
        first rendered option in `option_ids`, so position-flat / uniform ties
        across reordered or negated forms flip rather than masquerading as a
        consistent decision; strict semantic ties on non-reordered forms also
        fail winner uniqueness if `len(tied) > 1` and semantic sets differ).
      - If semantic winner changes across ANY form -> `0.0` (`winner_flipped = True`)
      - Otherwise:
          m_v = (p_top,v - 1/K) / (1 - 1/K)
          score = 100.0 * (1.0 - (max_v m_v - min_v m_v))
    """
    if len(forms) < 2:
        raise ValueError(f"Symmetry group {base_question_id!r} requires at least 2 forms")

    winners: list[str] = []
    margins: list[float] = []
    raw_tops: list[float] = []
    has_error = False
    n_options_ref: int | None = None

    for form in forms:
        option_ids = list(form["option_ids"])
        sem_map: Mapping[str, str] = form["semantic_option_map"]
        err = form.get("error")
        probs_raw = form.get("option_probs")

        k = len(option_ids)
        if k < 2:
            raise ValueError(f"Symmetry form in {base_question_id!r} must have K >= 2 options")
        if n_options_ref is None:
            n_options_ref = k
        elif n_options_ref != k:
            raise ValueError(f"Inconsistent option count K across forms of {base_question_id!r}")

        if err is not None:
            has_error = True
            continue

        clean, _, val_err = sanitize_distribution(probs_raw, option_ids)
        if clean is None or val_err is not None:
            has_error = True
            continue

        # Argmax in rendered option order (ties pick first rendered option, which
        # exposes order-sensitive / tie ambiguity across permuted/negated forms).
        best_opt = option_ids[0]
        best_p = clean[best_opt]
        for opt_key in option_ids[1:]:
            if clean[opt_key] > best_p + TIE_ATOL:
                best_opt = opt_key
                best_p = clean[opt_key]

        winners.append(sem_map[best_opt])
        raw_tops.append(best_p)
        baseline = 1.0 / k
        m_v = max(0.0, min(1.0, (best_p - baseline) / (1.0 - baseline)))
        margins.append(m_v)

    assert n_options_ref is not None

    if has_error or len(winners) != len(forms):
        return SymmetryGroupResult(
            base_question_id=base_question_id,
            parent_id=parent_id or base_question_id,
            family=family,
            n_forms=len(forms),
            n_options=n_options_ref,
            symmetry_score=0.0,
            winner_flipped=True,
            has_error=True,
            winning_semantic_id=None,
            canonical_correct=False,
            margin_min=0.0,
            margin_max=0.0,
            margin_spread=1.0,
            raw_prob_spread=1.0,
            passes_5pp_all_pass=False,
        )

    canonical_winner = winners[0]
    canonical_correct = (
        canonical_winner == canonical_gold_semantic_id
        if canonical_gold_semantic_id is not None
        else False
    )
    flipped = len(set(winners)) > 1
    m_min = min(margins)
    m_max = max(margins)
    m_spread = m_max - m_min
    raw_spread = max(raw_tops) - min(raw_tops)

    if flipped:
        return SymmetryGroupResult(
            base_question_id=base_question_id,
            parent_id=parent_id or base_question_id,
            family=family,
            n_forms=len(forms),
            n_options=n_options_ref,
            symmetry_score=0.0,
            winner_flipped=True,
            has_error=False,
            winning_semantic_id=None,
            canonical_correct=canonical_correct,
            margin_min=m_min,
            margin_max=m_max,
            margin_spread=m_spread,
            raw_prob_spread=raw_spread,
            passes_5pp_all_pass=False,
        )

    sym_score = 100.0 * (1.0 - m_spread)
    passes_5pp = raw_spread <= 0.05 + 1e-12

    return SymmetryGroupResult(
        base_question_id=base_question_id,
        parent_id=parent_id or base_question_id,
        family=family,
        n_forms=len(forms),
        n_options=n_options_ref,
        symmetry_score=sym_score,
        winner_flipped=False,
        has_error=False,
        winning_semantic_id=canonical_winner,
        canonical_correct=canonical_correct,
        margin_min=m_min,
        margin_max=m_max,
        margin_spread=m_spread,
        raw_prob_spread=raw_spread,
        passes_5pp_all_pass=passes_5pp,
    )


def score_symmetry_suite(groups: Sequence[SymmetryGroupResult]) -> SymmetrySuiteResult:
    """Aggregate AA-Symmetry v1.1 group scores, flip-rate, and 5pp all-pass rate."""
    if not groups:
        raise ValueError("score_symmetry_suite received empty groups")
    n = len(groups)
    n_forms = sum(g.n_forms for g in groups)
    n_err = sum(1 for g in groups if g.has_error)
    sym_score = math.fsum(g.symmetry_score for g in groups) / n
    flip_rate = sum(1 for g in groups if g.winner_flipped) / n
    pass_5pp = sum(1 for g in groups if g.passes_5pp_all_pass) / n
    canon_acc = sum(1 for g in groups if g.canonical_correct) / n
    unflipped_spreads = [g.margin_spread for g in groups if not g.winner_flipped]
    mean_spread = (
        math.fsum(unflipped_spreads) / len(unflipped_spreads) if unflipped_spreads else 1.0
    )

    fam_buckets: dict[str, list[SymmetryGroupResult]] = defaultdict(list)
    for g in groups:
        fam_buckets[g.family].append(g)
    by_family = {
        fam: {
            "n_groups": float(len(gs)),
            "symmetry_score": math.fsum(x.symmetry_score for x in gs) / len(gs),
            "flip_rate": sum(1 for x in gs if x.winner_flipped) / len(gs),
            "all_pass_5pp_rate": sum(1 for x in gs if x.passes_5pp_all_pass) / len(gs),
            "canonical_accuracy": sum(1 for x in gs if x.canonical_correct) / len(gs),
        }
        for fam, gs in sorted(fam_buckets.items())
    }

    return SymmetrySuiteResult(
        n_groups=n,
        n_forms_total=n_forms,
        n_error_groups=n_err,
        symmetry_score=sym_score,
        flip_rate=flip_rate,
        all_pass_5pp_rate=pass_5pp,
        canonical_accuracy=canon_acc,
        mean_margin_spread_unflipped=mean_spread,
        by_family=by_family,
        groups=tuple(groups),
    )


def compute_aa_v21_composite(
    axis_scores: Mapping[str, float],
    *,
    weights: Mapping[str, float] = AA_V21_WEIGHTS,
) -> float:
    """Compute the exact weighted AA Decision Index v2.1 composite score."""
    missing = [k for k in weights if k not in axis_scores]
    if missing:
        raise ValueError(f"Missing required AA v2.1 axes for composite: {missing}")
    total_weight = math.fsum(weights.values())
    if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"AA v2.1 weights must sum to 1.0, got {total_weight}")
    return math.fsum(weights[k] * float(axis_scores[k]) for k in weights)


def paired_clustered_bootstrap(
    model_a_name: str,
    model_b_name: str,
    axis_clusters_a: Mapping[str, Mapping[str, Sequence[float]]],
    axis_clusters_b: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    weights: Mapping[str, float] | None = AA_V21_WEIGHTS,
    n_replicates: int = 2000,
    seed: int = 20261207,
) -> BootstrapResult:
    """Paired parent/document-clustered stratified bootstrap for Model A minus Model B.

    Parameters
    ----------
    axis_clusters_a, axis_clusters_b:
        Mapping `axis -> {parent_id: [item_or_doc_scores...]}`.
        For Paperclip and Symmetry, each `parent_id` cluster typically holds a
        1-element list `[doc_score]` or `[group_score]`. For multi-question
        document suites such as EvalSafe-O*NET, each `parent_id` holds all
        question scores on that document; resampling documents with replacement
        preserves intra-document correlation and weights by cluster item counts.
    weights:
        Axis weights summing to 1.0 (defaults to `AA_V21_WEIGHTS`). If `None`,
        uses equal weights across the provided axes (e.g. single-axis JevBench).
    """
    if n_replicates < 100:
        raise ValueError("n_replicates must be >= 100")
    axes = sorted(axis_clusters_a.keys())
    if set(axes) != set(axis_clusters_b.keys()):
        raise ValueError("Model A and Model B axis sets must match for paired bootstrap")
    if not axes:
        raise ValueError("axis_clusters must be non-empty")

    if weights is None:
        eff_weights = {ax: 1.0 / len(axes) for ax in axes}
    else:
        missing = [ax for ax in weights if ax not in axis_clusters_a]
        if missing:
            raise ValueError(f"Missing axes for weighted bootstrap: {missing}")
        axes = list(weights.keys())
        eff_weights = dict(weights)

    rng = np.random.default_rng(seed)
    boot_comp_a = np.zeros(n_replicates, dtype=np.float64)
    boot_comp_b = np.zeros(n_replicates, dtype=np.float64)
    per_axis_out: dict[str, dict[str, float]] = {}

    point_comp_a = 0.0
    point_comp_b = 0.0

    for ax in axes:
        ca_map = axis_clusters_a[ax]
        cb_map = axis_clusters_b[ax]
        parent_ids = sorted(ca_map.keys())
        if sorted(cb_map.keys()) != parent_ids:
            raise ValueError(f"Cluster parent_ids mismatch on axis {ax!r}")
        n_clusters = len(parent_ids)
        if n_clusters == 0:
            raise ValueError(f"Axis {ax!r} has zero clusters")

        sums_a = np.empty(n_clusters, dtype=np.float64)
        sums_b = np.empty(n_clusters, dtype=np.float64)
        counts = np.empty(n_clusters, dtype=np.float64)

        for idx, pid in enumerate(parent_ids):
            vals_a = ca_map[pid]
            vals_b = cb_map[pid]
            if len(vals_a) != len(vals_b) or len(vals_a) == 0:
                raise ValueError(f"Cluster {pid!r} in {ax!r} has mismatched or empty lengths")
            sums_a[idx] = math.fsum(vals_a)
            sums_b[idx] = math.fsum(vals_b)
            counts[idx] = float(len(vals_a))

        pt_a = float(np.sum(sums_a) / np.sum(counts))
        pt_b = float(np.sum(sums_b) / np.sum(counts))
        w = eff_weights[ax]
        point_comp_a += w * pt_a
        point_comp_b += w * pt_b

        # Stratified paired cluster resample: draw (n_replicates, n_clusters) indices
        sample_idx = rng.integers(0, n_clusters, size=(n_replicates, n_clusters))
        denom = np.sum(counts[sample_idx], axis=1)
        rep_a = np.sum(sums_a[sample_idx], axis=1) / denom
        rep_b = np.sum(sums_b[sample_idx], axis=1) / denom
        rep_diff = rep_a - rep_b

        boot_comp_a += w * rep_a
        boot_comp_b += w * rep_b

        per_axis_out[ax] = {
            "n_clusters": float(n_clusters),
            "n_items": float(np.sum(counts)),
            "weight": w,
            "score_a": pt_a,
            "score_b": pt_b,
            "diff": pt_a - pt_b,
            "ci95_low": float(np.quantile(rep_diff, 0.025)),
            "ci95_high": float(np.quantile(rep_diff, 0.975)),
            "se": float(np.std(rep_diff, ddof=1)),
        }

    comp_diff = boot_comp_a - boot_comp_b
    point_diff = point_comp_a - point_comp_b
    ci_lo = float(np.quantile(comp_diff, 0.025))
    ci_hi = float(np.quantile(comp_diff, 0.975))
    se = float(np.std(comp_diff, ddof=1))
    prob_a_beats_b = float(np.mean(comp_diff > 0.0) + 0.5 * np.mean(comp_diff == 0.0))
    p_two_sided = float(
        min(
            1.0,
            2.0 * min(np.mean(comp_diff <= 0.0), np.mean(comp_diff >= 0.0)),
        )
    )

    return BootstrapResult(
        model_a=model_a_name,
        model_b=model_b_name,
        n_replicates=n_replicates,
        seed=seed,
        score_a=point_comp_a,
        score_b=point_comp_b,
        diff_mean_point=point_diff,
        diff_boot_mean=float(np.mean(comp_diff)),
        diff_se=se,
        ci95_low=ci_lo,
        ci95_high=ci_hi,
        p_value_two_sided=p_two_sided,
        prob_a_beats_b=prob_a_beats_b,
        per_axis=per_axis_out,
    )
