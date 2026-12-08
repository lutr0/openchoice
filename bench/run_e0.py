"""Gate E0 Bake-Off & Benchmark Runner CLI for OpenChoice v2.

Evaluates one or more `DecisionAdapter` instances across:
  - Artificial Analysis Decision Index v2.1 6-axis replica (`paperclip` 30%,
    `evalsafe` 15%, `omniscience` 15%, `hle_mc` 15%, `symmetry` 15%, `when2call` 10%)
  - Legacy JevBench-231 public benchmark + Nimble reference comparators

Computes:
  - Exact AA v2.1 axis scores & weighted composite
  - Exact & binned Murphy decomposition (`REL`, `RES`, `ECE`, `D = 50*(1 + acc^2 + RES - REL)`)
  - Latency p50 / p95 (ms), peak RSS (MiB), token counts, and error rates
  - Paired parent/document-clustered stratified bootstrap 95% CIs vs reference
  - Explicit **Path A vs Path B** Gate E0 engineering recommendation
  - Hash-verified JSON receipt (`e0_receipt.json`) + Markdown report (`e0_report.md`)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .adapters import DecisionAdapter, WorldPrediction, build_adapter
from .adapters.gemini_decisions import (
    BISON_1_AA_V21,
    GEMINI_DECISION_1_AA_V21,
    GEMINI_DECISION_1_JEVBENCH231_CORRECT,
    GEMINI_DECISION_1_JEVBENCH231_PCT,
    GEMINI_DECISION_1_JEVBENCH231_TOTAL,
    MAMMOTH_1_AA_V21,
)
from .scoring import (
    AA_V21_WEIGHTS,
    PUBLISHED_REFERENCES,
    ItemScoreResult,
    compute_aa_v21_composite,
    murphy_decomposition,
    paired_clustered_bootstrap,
    score_decision_item,
    score_decision_suite,
    score_paperclip_document,
    score_paperclip_suite,
    score_symmetry_group,
    score_symmetry_suite,
)
from .tasks import (
    EvalWorld,
    canonical_json,
    dataset_sha256,
    generate_omniscience_worlds,
    generate_paperclip_150,
    generate_symmetry_v11_suite,
    load_evalsafe_onet,
    load_hle_mc,
    load_jevbench231,
    load_when2call,
    score_jevbench231_predictions,
    sha256_hex,
)

AA_AXES_ORDER = ("paperclip", "evalsafe", "omniscience", "hle_mc", "symmetry", "when2call")


def load_suite_worlds(
    suite: str,
    *,
    seed: int = 20261207,
    paperclip_docs: int | None = None,
    paperclip_tokens: int | None = None,
) -> dict[str, list[EvalWorld]]:
    """Load the requested benchmark suite (`quick_offline`, `aa_replica`, `jevbench231`, `all`)."""
    worlds_by_axis: dict[str, list[EvalWorld]] = {}

    if suite == "quick_offline":
        n_pc = paperclip_docs if paperclip_docs is not None else 9
        tok_pc = paperclip_tokens if paperclip_tokens is not None else 1024
        worlds_by_axis["paperclip"] = generate_paperclip_150(
            n_documents=n_pc, target_tokens=tok_pc, seed=seed, split="test"
        )
        worlds_by_axis["evalsafe"] = load_evalsafe_onet(offline=True, max_documents=6, seed=seed)
        worlds_by_axis["omniscience"] = generate_omniscience_worlds(
            n_worlds=16, seed=seed, split="test"
        )
        worlds_by_axis["hle_mc"] = load_hle_mc(offline=True, max_items=16, seed=seed)
        worlds_by_axis["symmetry"] = generate_symmetry_v11_suite(
            n_base_questions=12, seed=seed, split="test"
        )
        worlds_by_axis["when2call"] = load_when2call(offline=True, max_items=16, seed=seed)
        worlds_by_axis["jevbench231"] = load_jevbench231(offline=True, max_items=18, seed=seed)
        return worlds_by_axis

    if suite in ("aa_replica", "all"):
        n_pc = paperclip_docs if paperclip_docs is not None else 150
        tok_pc = paperclip_tokens if paperclip_tokens is not None else 2048
        worlds_by_axis["paperclip"] = generate_paperclip_150(
            n_documents=n_pc, target_tokens=tok_pc, seed=seed, split="test"
        )
        worlds_by_axis["evalsafe"] = load_evalsafe_onet(
            offline=False, max_questions=600, seed=seed
        )
        worlds_by_axis["omniscience"] = generate_omniscience_worlds(
            n_worlds=80, seed=seed, split="test"
        )
        try:
            worlds_by_axis["hle_mc"] = load_hle_mc(offline=False, max_items=100, seed=seed)
        except RuntimeError:
            # Gated dataset fallback when HF_TOKEN is not set locally; provenance explicitly records fixture
            worlds_by_axis["hle_mc"] = load_hle_mc(offline=True, max_items=40, seed=seed)
        worlds_by_axis["symmetry"] = generate_symmetry_v11_suite(
            n_base_questions=120, seed=seed, split="test"
        )
        worlds_by_axis["when2call"] = load_when2call(offline=False, max_items=200, seed=seed)

    if suite in ("jevbench231", "all"):
        worlds_by_axis["jevbench231"] = load_jevbench231(offline=False, seed=seed)

    if not worlds_by_axis:
        raise ValueError(f"Unsupported suite {suite!r}")
    return worlds_by_axis


def _run_adapter_on_worlds(
    adapter: DecisionAdapter,
    worlds: Sequence[EvalWorld],
    *,
    axis: str = "",
    ledger_fh: Any = None,
) -> list[WorldPrediction]:
    total = len(worlds)
    is_mock = adapter.name.startswith("mock_")
    done_count = 0

    def _on_world(w: EvalWorld, wp: WorldPrediction) -> None:
        nonlocal done_count
        done_count += 1
        if ledger_fh is not None:
            view_logits = (wp.metadata or {}).get("view_logits") or {}
            q_records = []
            for q in w.questions:
                qp = wp.question_predictions.get(q.question_id)
                probs = qp.option_probs if qp is not None else None
                pred_top = max(probs, key=probs.get) if probs else None
                q_records.append(
                    {
                        "question_id": q.question_id,
                        "question_type": q.question_type,
                        "category": q.category,
                        "gold": q.gold_option_id,
                        "pred_top": pred_top,
                        "correct": (pred_top == q.gold_option_id) if (pred_top is not None and q.gold_option_id is not None) else None,
                        "option_probs": probs,
                        "view_logits": view_logits.get(q.question_id),
                        "error": qp.error if qp is not None else "missing",
                    }
                )
            meta_clean = {k: v for k, v in (wp.metadata or {}).items() if k != "view_logits"}
            rec = {
                "adapter": adapter.name,
                "model_id": wp.model_id,
                "axis": axis,
                "world_id": w.world_id,
                "parent_id": w.parent_id,
                "state_chars": len(w.state_text()),
                "input_tokens": wp.input_tokens,
                "latency_ms": round(wp.latency_ms, 2),
                "peak_rss_mb": round(wp.peak_rss_mb, 1),
                "error": wp.error,
                "metadata": meta_clean,
                "questions": q_records,
            }
            ledger_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ledger_fh.flush()
        step = 25 if adapter.name.startswith(("mock_", "cal", "over")) else (1 if total <= 25 else 5)
        if not is_mock and (done_count % step == 0 or done_count == total):
            print(f"[Gate E0]   {adapter.name} :: {axis} progress {done_count}/{total}", flush=True)

    if hasattr(adapter, "predict_worlds_batch"):
        return adapter.predict_worlds_batch(worlds, on_world_done=_on_world)

    out: list[WorldPrediction] = []
    for w in worlds:
        wp = adapter.predict_world(w)
        out.append(wp)
        _on_world(w, wp)
    return out


def _shard_worlds_by_parent(
    worlds: Sequence[EvalWorld],
    shard_index: int,
    num_shards: int,
) -> list[EvalWorld]:
    """Longest-first parent-clustered sharding so symmetry/doc groups stay intact."""
    if num_shards <= 1:
        return list(worlds)
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range for num_shards={num_shards}")
    by_parent: dict[str, list[EvalWorld]] = defaultdict(list)
    for w in worlds:
        by_parent[w.parent_id].append(w)
    # Deterministic longest-first greedy bin-packing by estimated cost (chars * n_questions)
    parent_items = sorted(
        by_parent.items(),
        key=lambda kv: (-sum(max(1, len(w.state_text())) * max(1, len(w.questions)) for w in kv[1]), kv[0]),
    )
    loads = [0] * num_shards
    bins: list[list[EvalWorld]] = [[] for _ in range(num_shards)]
    for _, ws in parent_items:
        cost = sum(max(1, len(w.state_text())) * max(1, len(w.questions)) for w in ws)
        target = min(range(num_shards), key=lambda i: (loads[i], i))
        bins[target].extend(ws)
        loads[target] += cost
    return bins[shard_index]


def _score_standard_axis(
    axis: str,
    worlds: Sequence[EvalWorld],
    preds: Sequence[WorldPrediction],
) -> tuple[dict[str, Any], dict[str, list[float]], list[ItemScoreResult]]:
    item_results: list[ItemScoreResult] = []
    clusters: dict[str, list[float]] = defaultdict(list)

    for w, wp in zip(worlds, preds, strict=True):
        for q in w.questions:
            qp = wp.question_predictions.get(q.question_id)
            err = wp.error or (qp.error if qp is not None else "missing_question_prediction")
            probs = qp.option_probs if qp is not None else None
            ir = score_decision_item(
                probs,
                list(q.options.keys()),
                q.gold_option_id,
                decline_option_id=q.decline_option_id,
                item_id=f"{w.world_id}::{q.question_id}",
                parent_id=w.parent_id,
                error=err,
                category=q.category,
                field_name=q.field_name,
            )
            item_results.append(ir)
            clusters[w.parent_id].append(ir.decision_score)

    suite_res = score_decision_suite(axis, item_results)
    return suite_res.to_dict(), dict(clusters), item_results


def _score_paperclip_axis(
    worlds: Sequence[EvalWorld],
    preds: Sequence[WorldPrediction],
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    doc_results = []
    clusters: dict[str, list[float]] = defaultdict(list)

    for w, wp in zip(worlds, preds, strict=True):
        q_items: list[ItemScoreResult] = []
        for q in w.questions:
            qp = wp.question_predictions.get(q.question_id)
            err = wp.error or (qp.error if qp is not None else "missing_question_prediction")
            probs = qp.option_probs if qp is not None else None
            q_items.append(
                score_decision_item(
                    probs,
                    list(q.options.keys()),
                    q.gold_option_id,
                    decline_option_id=q.decline_option_id,
                    item_id=f"{w.world_id}::{q.question_id}",
                    parent_id=w.parent_id,
                    error=err,
                    category=q.category,
                    field_name=q.field_name,
                )
            )
        doc_res = score_paperclip_document(
            w.world_id, q_items, parent_id=w.parent_id, expected_questions=len(w.questions)
        )
        doc_results.append(doc_res)
        clusters[w.parent_id].append(doc_res.decision_score_doc)

    suite_res = score_paperclip_suite(doc_results)
    return suite_res.to_dict(), dict(clusters)


def _score_symmetry_axis(
    worlds: Sequence[EvalWorld],
    preds: Sequence[WorldPrediction],
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    grouped_forms: dict[str, list[tuple[EvalWorld, WorldPrediction]]] = defaultdict(list)
    for w, wp in zip(worlds, preds, strict=True):
        if w.symmetry is None:
            raise ValueError(f"Symmetry world {w.world_id!r} missing SymmetryMetadata")
        grouped_forms[w.symmetry.base_question_id].append((w, wp))

    group_results = []
    clusters: dict[str, list[float]] = defaultdict(list)

    for base_id in sorted(grouped_forms.keys()):
        pairs = grouped_forms[base_id]
        w0 = pairs[0][0]
        assert w0.symmetry is not None
        form_dicts: list[dict[str, Any]] = []
        for w, wp in pairs:
            assert w.symmetry is not None
            q = w.questions[0]
            qp = wp.question_predictions.get(q.question_id)
            err = wp.error or (qp.error if qp is not None else "missing_question_prediction")
            form_dicts.append(
                {
                    "option_ids": list(q.options.keys()),
                    "option_probs": qp.option_probs if qp is not None else None,
                    "semantic_option_map": w.symmetry.semantic_option_map,
                    "error": err,
                }
            )
        g_res = score_symmetry_group(
            base_id,
            form_dicts,
            parent_id=w0.parent_id,
            family=w0.symmetry.family,
            canonical_gold_semantic_id=w0.symmetry.canonical_gold_semantic_id,
        )
        group_results.append(g_res)
        clusters[w0.parent_id].append(g_res.symmetry_score)

    suite_res = score_symmetry_suite(group_results)
    return suite_res.to_dict(), dict(clusters)


def compute_gate_e0_recommendation(
    adapter_reports: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Derive an explicit Path A vs Path B Gate E0 recommendation from measured scores."""
    real_candidates = [
        (name, rep)
        for name, rep in adapter_reports.items()
        if not name.startswith("mock_")
    ]
    ranked_pool = real_candidates if real_candidates else list(adapter_reports.items())

    def _sort_key(item: tuple[str, Mapping[str, Any]]) -> float:
        rep = item[1]
        if rep.get("aa_v21_composite") is not None:
            return float(rep["aa_v21_composite"])
        jb = rep.get("jevbench231") or {}
        return float(jb.get("accuracy", 0.0)) * 100.0

    ranked = sorted(ranked_pool, key=_sort_key, reverse=True)
    best_name, best_rep = ranked[0]
    best_aa = best_rep.get("aa_v21_composite")
    best_jb = (best_rep.get("jevbench231") or {}).get("accuracy")
    murphy_all = best_rep.get("overall_item_murphy") or {}
    rel_binned = float(murphy_all.get("rel_binned", murphy_all.get("rel_exact", 0.0)))
    recoverable_cal_pts = 50.0 * rel_binned
    sym_rep = (best_rep.get("axes") or {}).get("symmetry") or {}
    flip_rate = float(sym_rep.get("flip_rate", 0.0))

    is_mock_only = not bool(real_candidates)

    if is_mock_only:
        path = "GATE0_HARNESS_VERIFIED_AWAITING_REAL_CHECKPOINT_E0"
        summary = (
            "Offline mock mathematical & pipeline verification passed. Run Gate E0 on "
            "deployed `groundhog-1` (Pro, 26B-A4B Q4) and `elephant-1` (Compact, 9B Q4) "
            "to trigger Path A (if R >= 65.0 Compact / >= 69.0 Pro) vs Path B "
            "(clean `bison-1` -> `Gemma-4-12B` distillation if Compact misses or clean lineage required)."
        )
    elif best_aa is None and best_jb is not None:
        path = "JEVBENCH_ONLY_RUN_AWAITING_AA_AXIS"
        summary = (
            f"Candidate `{best_name}` scored JevBench-231 = {float(best_jb) * 100:.2f}% "
            f"(binned REL={rel_binned:.4f}, ~+{recoverable_cal_pts:.2f} calibration pts). "
            "AA v2.1 replica axes were not run in this invocation."
        )
    elif best_aa is not None and float(best_aa) >= GEMINI_DECISION_1_AA_V21 - 1.0:
        if float(best_aa) >= GEMINI_DECISION_1_AA_V21 + 3.0 and (
            best_jb is None or float(best_jb) >= 214 / 231
        ):
            path = "PATH_A_PRO_AND_COMPACT_QUALIFIED"
        else:
            path = "PATH_A_POLISH_AND_POST_GGUF_CALIBRATE"
        summary = (
            f"Candidate `{best_name}` achieved AA v2.1 replica = {float(best_aa):.2f} "
            f"(within-harness proxy; official AA index requires AA evaluation). Proceed with Path A: "
            f"post-GGUF scalar temperature calibration (~+{recoverable_cal_pts:.2f} recoverable "
            f"pts from binned REL={rel_binned:.4f}) + mask-adaptation & `fast2` symmetry pooling "
            f"(current flip rate = {flip_rate * 100:.1f}%), with explicit Base Labs attribution."
        )
    else:
        path = "PATH_B_DISTILL_CALIBRATED_BISON1_INTO_GEMMA4_12B"
        aa_str = f"{float(best_aa):.2f}" if best_aa is not None else "unmeasured"
        summary = (
            f"Best local candidate `{best_name}` scored AA v2.1 replica = {aa_str} "
            f"(below Path A threshold {GEMINI_DECISION_1_AA_V21 - 1.0:.1f} vs `gemini-decision-1` = "
            f"{GEMINI_DECISION_1_AA_V21:.1f}). Trigger Path B: distill calibrated `bison-1` "
            f"(AA = {BISON_1_AA_V21:.1f}) on fresh rights-clean parents into causal `Gemma-4-12B` "
            "with `CE + Brier + TopLabelBrier + OrbitJSD + RPS`."
        )

    return {
        "recommended_path": path,
        "top_measured_adapter": best_name,
        "top_aa_v21_composite": best_aa,
        "gemini_decision_1_target_aa_v21": GEMINI_DECISION_1_AA_V21,
        "gemini_decision_1_target_jevbench231_pct": GEMINI_DECISION_1_JEVBENCH231_PCT,
        "estimated_recoverable_calibration_points": recoverable_cal_pts,
        "symmetry_flip_rate": flip_rate,
        "mock_only_run": is_mock_only,
        "rationale": summary,
    }


def _render_markdown_report(receipt: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# OpenChoice v2 — Gate E0 Benchmark & Comparator Report")
    lines.append("")
    lines.append(f"- **Suite:** `{receipt['suite']}` | **Seed:** `{receipt['seed']}`")
    lines.append(f"- **Generated UTC:** `{receipt['generated_utc']}`")
    lines.append(f"- **Receipt Payload SHA-256:** `{receipt['receipt_payload_sha256']}`")
    lines.append("")

    # 1. Headline AA v2.1 & JevBench Comparison Table (including published references!)
    lines.append("## 1. Headline Comparison vs `gemini-decision-1` & Frontier References")
    lines.append("")
    lines.append(
        "| System / Adapter | Source | AA v2.1 Composite | Paperclip (30%) | EvalSafe (15%) | "
        "Omniscience (15%) | HLE-MC (15%) | Symmetry (15%) | When2Call (10%) | JevBench-231 | "
        "Murphy REL / RES | Latency p50 / p95 (ms) | Peak RSS (MiB) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name, rep in receipt["adapters"].items():
        axes = rep.get("axes") or {}
        comp = f"**{rep['aa_v21_composite']:.2f}**" if rep.get("aa_v21_composite") is not None else "—"
        pc = f"{axes['paperclip']['decision_score']:.2f}" if "paperclip" in axes else "—"
        es = f"{axes['evalsafe']['decision_score']:.2f}" if "evalsafe" in axes else "—"
        om = f"{axes['omniscience']['decision_score']:.2f}" if "omniscience" in axes else "—"
        hl = f"{axes['hle_mc']['decision_score']:.2f}" if "hle_mc" in axes else "—"
        sy = f"{axes['symmetry']['symmetry_score']:.2f}" if "symmetry" in axes else "—"
        w2 = f"{axes['when2call']['decision_score']:.2f}" if "when2call" in axes else "—"
        jb_obj = rep.get("jevbench231")
        jb = (
            f"{jb_obj['accuracy'] * 100:.2f}% ({jb_obj['n_correct']}/{jb_obj['n_total']})"
            if jb_obj
            else "—"
        )
        m_obj = rep.get("overall_item_murphy")
        m_str = f"{m_obj['rel_exact']:.4f} / {m_obj['res_exact']:.4f}" if m_obj else "—"
        tel = rep["telemetry"]
        lat_str = f"{tel['latency_p50_ms']:.2f} / {tel['latency_p95_ms']:.2f}"
        rss_str = f"{tel['peak_rss_mb']:.1f}"
        lines.append(
            f"| `{name}` | measured (`{ receipt['suite'] }`) | {comp} | {pc} | {es} | {om} | "
            f"{hl} | {sy} | {w2} | {jb} | {m_str} | {lat_str} | {rss_str} |"
        )

    # Published reference rows
    lines.append(
        f"| `gemini-decision-1` *(target)* | published (Google) | **{GEMINI_DECISION_1_AA_V21:.1f}** | "
        f"56.8* | 87.2* | 66.3* | 48.7* | 70.5* | 80.5* | "
        f"**{GEMINI_DECISION_1_JEVBENCH231_PCT:.1f}%** ({GEMINI_DECISION_1_JEVBENCH231_CORRECT}/{GEMINI_DECISION_1_JEVBENCH231_TOTAL}) | "
        f"— | 211.0 / — | cloud ($345/1M) |"
    )
    lines.append(
        f"| `baselabs/bison-1` (31B) | published (Base Labs) | **{BISON_1_AA_V21:.1f}** | "
        f"73.0 | 93.0 | 60.0 | 51.0 | 89.0 | 98.0 | — | Brier 0.14 | — | ~18.5 GiB Q4 |"
    )
    lines.append(
        f"| `baselabs/mammoth-1` (27B) | published (Base Labs) | **{MAMMOTH_1_AA_V21:.1f}** | "
        f"64.2* | 89.2* | 58.9* | 47.4* | 88.2* | 95.8* | — | — | — | ~16 GiB Q4 |"
    )
    lines.append(
        "| `OpenChoice-9B v0.2.0` | measured release | — | — | — | — | — | — | — | "
        "**81.39%** (188/231) | — | 1412.2 / — | 6246.4 |"
    )
    lines.append("")
    lines.append(
        "*> Note: Starred (`*`) sub-scores are secondary leaderboard reconstructions; "
        "headline AA v2.1 composites (`66.0`, `76.0`, `71.4`) and legacy JevBench-231 figures "
        "(`92.2%`, `81.39%`) are primary-source verified.*"
    )
    lines.append("")

    # 2. Paired Bootstrap Confidence Intervals
    if receipt.get("paired_bootstraps"):
        lines.append("## 2. Paired Parent/Document-Clustered Stratified Bootstrap (95% CI)")
        lines.append("")
        lines.append(
            f"Reference comparator: **`{receipt['reference_adapter']}`** "
            f"(`{receipt['bootstrap_replicates']}` replicates, seed `{receipt['seed']}`)."
        )
        lines.append("")
        lines.append("| Model A | Model B (Ref) | Score A | Score B | Diff (A - B) | 95% CI | SE | p-value |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for b in receipt["paired_bootstraps"]:
            lines.append(
                f"| `{b['model_a']}` | `{b['model_b']}` | {b['score_a']:.2f} | {b['score_b']:.2f} | "
                f"{b['diff_mean_point']:+.2f} | [{b['ci95_low']:+.2f}, {b['ci95_high']:+.2f}] | "
                f"{b['diff_se']:.2f} | {b['p_value_two_sided']:.4f} |"
            )
        lines.append("")

    # 3. Gate E0 Path A vs Path B Recommendation
    rec = receipt["gate_recommendation"]
    lines.append("## 3. Gate E0 Decision Recommendation (Path A vs Path B)")
    lines.append("")
    lines.append(f"- **Recommended Gate Outcome:** `{rec['recommended_path']}`")
    lines.append(f"- **Top Measured Adapter:** `{rec['top_measured_adapter']}`")
    lines.append(
        f"- **Recoverable Post-GGUF Calibration Headroom (`50 * REL`):** "
        f"`+{rec['estimated_recoverable_calibration_points']:.2f}` Index pts"
    )
    lines.append(f"- **Symmetry v1.1 Winner Flip Rate:** `{rec['symmetry_flip_rate'] * 100:.2f}%`")
    lines.append(f"- **Rationale:** {rec['rationale']}")
    lines.append("")

    # 4. Dataset Integrity Hashes
    lines.append("## 4. Frozen Dataset & Suite Integrity Hashes")
    lines.append("")
    lines.append("| Axis | Worlds | Questions | Canonical SHA-256 |")
    lines.append("|---|---:|---:|---|")
    for ax, info in receipt["dataset_hashes"].items():
        lines.append(
            f"| `{ax}` | {info['n_worlds']} | {info['n_questions']} | `{info['sha256']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_e0_benchmark(
    adapters: Sequence[DecisionAdapter | Callable[[], DecisionAdapter]],
    *,
    suite: str = "quick_offline",
    output_dir: str | Path,
    reference_adapter_name: str | None = None,
    bootstrap_replicates: int = 2000,
    seed: int = 20261207,
    paperclip_docs: int | None = None,
    paperclip_tokens: int | None = None,
    shard_index: int = 0,
    num_shards: int = 1,
    short_first: bool = False,
    save_ledger: bool = True,
) -> dict[str, Any]:
    """Execute Gate E0 evaluation across `adapters`, write JSON + Markdown, and return receipt."""
    if not adapters:
        raise ValueError("At least one adapter is required")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    worlds_by_axis = load_suite_worlds(
        suite,
        seed=seed,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    if num_shards > 1:
        worlds_by_axis = {
            ax: _shard_worlds_by_parent(ws, shard_index, num_shards)
            for ax, ws in worlds_by_axis.items()
        }
    if short_first:
        worlds_by_axis = {
            ax: sorted(ws, key=lambda w: (len(w.state_text()), w.world_id))
            for ax, ws in worlds_by_axis.items()
        }

    only_ids_raw = os.environ.get("EVAL_ONLY_WORLD_IDS", "").strip()
    if only_ids_raw:
        only_ids = {x.strip() for x in only_ids_raw.split(",") if x.strip()}
        worlds_by_axis = {
            ax: [w for w in ws if w.world_id in only_ids]
            for ax, ws in worlds_by_axis.items()
        }

    dataset_hashes: dict[str, dict[str, Any]] = {}
    for ax, ws in worlds_by_axis.items():
        dataset_hashes[ax] = {
            "n_worlds": len(ws),
            "n_questions": sum(len(w.questions) for w in ws),
            "sha256": dataset_sha256(ws),
        }

    has_full_aa = all(ax in worlds_by_axis for ax in AA_AXES_ORDER)
    adapter_reports: dict[str, dict[str, Any]] = {}
    clusters_by_adapter: dict[str, dict[str, dict[str, list[float]]]] = {}

    for adapter_entry in adapters:
        adapter = adapter_entry() if callable(adapter_entry) else adapter_entry
        axes_summary: dict[str, Any] = {}
        adapter_clusters: dict[str, dict[str, list[float]]] = {}
        all_latencies_ms: list[float] = []
        peak_rss_max = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_usd = 0.0
        world_errors = 0
        pooled_items: list[ItemScoreResult] = []
        jevbench_summary: dict[str, Any] | None = None

        ledger_fh = None
        if save_ledger and not adapter.name.startswith("mock_"):
            safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in adapter.name)
            ledger_path = out_path / f"{safe_name}_ledger.jsonl"
            ledger_fh = ledger_path.open("w", encoding="utf-8")

        try:
            for ax, ws in worlds_by_axis.items():
                if not ws:
                    continue
                if not adapter.name.startswith("mock_"):
                    print(f"[Gate E0] {adapter.name} :: {ax} ({len(ws)} worlds)...", flush=True)
                preds = _run_adapter_on_worlds(adapter, ws, axis=ax, ledger_fh=ledger_fh)
                for wp in preds:
                    all_latencies_ms.append(wp.latency_ms)
                    peak_rss_max = max(peak_rss_max, wp.peak_rss_mb)
                    total_input_tokens += wp.input_tokens
                    total_output_tokens += wp.output_tokens
                    total_cost_usd += wp.estimated_cost_usd
                    if wp.error is not None:
                        world_errors += 1

                if ax == "paperclip":
                    ax_rep, ax_clust = _score_paperclip_axis(ws, preds)
                    axes_summary[ax] = ax_rep
                    adapter_clusters[ax] = ax_clust
                elif ax == "symmetry":
                    ax_rep, ax_clust = _score_symmetry_axis(ws, preds)
                    axes_summary[ax] = ax_rep
                    adapter_clusters[ax] = ax_clust
                elif ax == "jevbench231":
                    probs_map = {}
                    errs_map = {}
                    jb_clust: dict[str, list[float]] = defaultdict(list)
                    for w, wp in zip(ws, preds, strict=True):
                        q = w.questions[0]
                        qp = wp.question_predictions.get(q.question_id)
                        probs_map[w.world_id] = qp.option_probs if qp is not None else None
                        errs_map[w.world_id] = wp.error or (qp.error if qp is not None else "missing")
                        ir = score_decision_item(
                            probs_map[w.world_id],
                            list(q.options.keys()),
                            q.gold_option_id,
                            item_id=w.world_id,
                            parent_id=w.parent_id,
                            error=errs_map[w.world_id],
                            category=q.category,
                        )
                        pooled_items.append(ir)
                        jb_clust[w.parent_id].append(ir.correctness * 100.0)
                    jb_res = score_jevbench231_predictions(ws, probs_map, errs_map)
                    jevbench_summary = jb_res.to_dict()
                    if not has_full_aa:
                        adapter_clusters["jevbench231"] = dict(jb_clust)
                else:
                    ax_rep, ax_clust, items = _score_standard_axis(ax, ws, preds)
                    axes_summary[ax] = ax_rep
                    adapter_clusters[ax] = ax_clust
                    pooled_items.extend(items)
        finally:
            if ledger_fh is not None:
                ledger_fh.close()
            if hasattr(adapter, "close"):
                try:
                    adapter.close()
                except Exception:
                    pass

        aa_composite: float | None = None
        if has_full_aa:
            axis_headlines = {
                "paperclip": float(axes_summary["paperclip"]["decision_score"]),
                "evalsafe": float(axes_summary["evalsafe"]["decision_score"]),
                "omniscience": float(axes_summary["omniscience"]["decision_score"]),
                "hle_mc": float(axes_summary["hle_mc"]["decision_score"]),
                "symmetry": float(axes_summary["symmetry"]["symmetry_score"]),
                "when2call": float(axes_summary["when2call"]["decision_score"]),
            }
            aa_composite = compute_aa_v21_composite(axis_headlines)

        overall_murphy = (
            murphy_decomposition(
                [it.p_chosen for it in pooled_items],
                [it.correctness for it in pooled_items],
                [it.selected_brier for it in pooled_items],
                [it.multiclass_brier for it in pooled_items],
            ).to_dict()
            if pooled_items
            else None
        )

        lat_arr = np.asarray(all_latencies_ms, dtype=np.float64) if all_latencies_ms else np.zeros(1)
        telemetry = {
            "n_worlds_evaluated": len(all_latencies_ms),
            "world_errors": world_errors,
            "latency_mean_ms": float(np.mean(lat_arr)),
            "latency_p50_ms": float(np.quantile(lat_arr, 0.50)),
            "latency_p95_ms": float(np.quantile(lat_arr, 0.95)),
            "total_wall_ms": float(np.sum(lat_arr)),
            "peak_rss_mb": peak_rss_max,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "estimated_cost_usd": total_cost_usd,
        }

        adapter_reports[adapter.name] = {
            "adapter_name": adapter.name,
            "model_id": adapter.model_id,
            "aa_v21_composite": aa_composite,
            "delta_vs_gemini_decision_1": (
                (aa_composite - GEMINI_DECISION_1_AA_V21) if aa_composite is not None else None
            ),
            "axes": axes_summary,
            "jevbench231": jevbench_summary,
            "overall_item_murphy": overall_murphy,
            "telemetry": telemetry,
        }
        clusters_by_adapter[adapter.name] = adapter_clusters

    # Paired bootstrap comparisons against reference adapter
    adapter_names = list(adapter_reports.keys())
    ref_name = reference_adapter_name
    if ref_name is None:
        if "mock_uniform" in adapter_names and len(adapter_names) > 1:
            ref_name = "mock_uniform"
        else:
            ref_name = adapter_names[-1]

    boot_results: list[dict[str, Any]] = []
    if len(adapter_names) > 1 and ref_name in clusters_by_adapter:
        boot_weights = AA_V21_WEIGHTS if has_full_aa else None
        for cand_name in adapter_names:
            if cand_name == ref_name:
                continue
            b_res = paired_clustered_bootstrap(
                cand_name,
                ref_name,
                clusters_by_adapter[cand_name],
                clusters_by_adapter[ref_name],
                weights=boot_weights,
                n_replicates=bootstrap_replicates,
                seed=seed,
            )
            boot_results.append(b_res.to_dict())

    gate_rec = compute_gate_e0_recommendation(adapter_reports)

    payload_core = {
        "schema_version": "openchoice-v2-e0-receipt-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "suite": suite,
        "seed": seed,
        "aa_v21_weights": AA_V21_WEIGHTS,
        "dataset_hashes": dataset_hashes,
        "adapters": adapter_reports,
        "reference_adapter": ref_name,
        "bootstrap_replicates": bootstrap_replicates,
        "paired_bootstraps": boot_results,
        "published_references": PUBLISHED_REFERENCES,
        "gate_recommendation": gate_rec,
    }
    receipt_hash = sha256_hex(canonical_json(payload_core))
    receipt = {
        **payload_core,
        "receipt_payload_sha256": receipt_hash,
    }

    json_path = out_path / "e0_receipt.json"
    md_path = out_path / "e0_report.md"

    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(receipt, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp_json.replace(json_path)

    md_text = _render_markdown_report(receipt)
    tmp_md = md_path.with_suffix(".md.tmp")
    tmp_md.write_text(md_text, encoding="utf-8")
    tmp_md.replace(md_path)

    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapters",
        default=None,
        help="Comma-separated adapter specs (e.g. mock_perfect,mock_overconfident,mock_uniform,mock_biased)",
    )
    parser.add_argument(
        "--suite",
        choices=("quick_offline", "aa_replica", "jevbench231", "all"),
        default="quick_offline",
        help="Benchmark suite to run",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for hash-verified e0_receipt.json and e0_report.md",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help="Optional reference adapter name for paired bootstrap CIs",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2000,
        help="Number of paired clustered bootstrap replicates (default: 2000)",
    )
    parser.add_argument("--seed", type=int, default=20261207, help="Deterministic RNG seed")
    parser.add_argument(
        "--paperclip-docs",
        type=int,
        default=None,
        help="Override number of Paperclip documents",
    )
    parser.add_argument(
        "--paperclip-tokens",
        type=int,
        default=None,
        help="Override target token length for Paperclip documents (1024..16384)",
    )
    parser.add_argument(
        "--shard",
        default="0/1",
        help="Parent-clustered shard specification 'i/N' (0-indexed, default 0/1)",
    )
    parser.add_argument(
        "--short-first",
        action="store_true",
        help="Evaluate shortest worlds first for fast early signal in live ledger",
    )
    args = parser.parse_args(argv)
    shard_parts = args.shard.split("/")
    if len(shard_parts) != 2:
        parser.error("--shard must have format i/N (e.g. 0/3)")
    shard_index, num_shards = int(shard_parts[0]), int(shard_parts[1])

    raw_adapters = args.adapters or (
        "mock_perfect,mock_overconfident,mock_uniform,mock_biased"
        if args.suite == "quick_offline"
        else "openchoice"
    )
    adapter_specs = [s.strip() for s in raw_adapters.split(",") if s.strip()]
    adapters = [lambda s=spec: build_adapter(s) for spec in adapter_specs]

    receipt = run_e0_benchmark(
        adapters,
        suite=args.suite,
        output_dir=args.output,
        reference_adapter_name=args.reference,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        paperclip_docs=args.paperclip_docs,
        paperclip_tokens=args.paperclip_tokens,
        shard_index=shard_index,
        num_shards=num_shards,
        short_first=args.short_first,
    )

    print(f"[Gate E0] Suite={receipt['suite']} | Output={args.output}")
    print(f"[Gate E0] Receipt SHA-256: {receipt['receipt_payload_sha256']}")
    for name, rep in receipt["adapters"].items():
        comp = rep["aa_v21_composite"]
        comp_str = f"{comp:.2f}" if comp is not None else "N/A"
        jb = rep.get("jevbench231")
        jb_str = f"{jb['accuracy'] * 100:.2f}% ({jb['n_correct']}/{jb['n_total']})" if jb else "N/A"
        print(
            f"  - {name:20s}: AA_v2.1={comp_str:>6s} (vs Gemini 66.0) | "
            f"JevBench={jb_str:>16s} | p50={rep['telemetry']['latency_p50_ms']:.2f}ms"
        )
    print(f"[Gate E0] Recommendation: {receipt['gate_recommendation']['recommended_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
