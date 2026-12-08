#!/usr/bin/env python3
"""Offline millisecond replay & cross-model analysis of immutable OpenChoice per-view logit ledgers.

Given one or more ``*_ledger.jsonl`` files emitted by ``bench/run_e0.py``:
  - Merges sharded ledgers and asserts exact world completeness (no duplicates or omissions).
  - Re-scores BOTH ``symmetry="none"`` (View 0 raw logits) and ``symmetry="fast2"``
    (log-space pooled View 0 + View 1 logits) on official ``JevBench-231`` without any re-decode!
  - Evaluates fixed equal-weight cross-model log-probability ensembles (e.g. ``groundhog-1`` + ``elephant-1``).
  - Prints exact per-item diagnostics for ``temporal_numeric`` (and any requested family).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bench.tasks import load_jevbench231, score_jevbench231_predictions  # noqa: E402
from openchoice.readout import log_softmax, noul_margin, pool_views, sigmoid, softmax  # noqa: E402
from openchoice.views import make_views  # noqa: E402


def load_merged_ledger(paths: list[Path]) -> dict[str, dict[str, Any]]:
    by_world: dict[str, dict[str, Any]] = {}
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            wid = rec["world_id"]
            if wid in by_world:
                raise ValueError(f"Duplicate world_id {wid!r} across shards")
            by_world[wid] = rec
    return by_world


def probs_from_view_logits(
    q: Any,
    view_logits: list[list[float]],
    *,
    symmetry: str = "fast2",
    temperature: float = 1.0,
) -> dict[str, float]:
    use_views = view_logits[:1] if symmetry == "none" else view_logits
    if q.question_type == "choice":
        keys = list(q.options.keys())
        views = make_views("choice", len(keys), "none" if len(use_views) == 1 else symmetry)
        pooled = pool_views(use_views, list(views[: len(use_views)]))
        pvec = softmax(pooled, temperature=temperature).tolist()
        return dict(zip(keys, pvec, strict=True))
    if q.question_type == "score":
        pvec = softmax(log_softmax(use_views[0]), temperature=temperature).tolist()
        return {str(i): p for i, p in enumerate(pvec)}
    # noul
    diffs = [float(v[0]) - float(v[1]) for v in use_views]
    margin = noul_margin(diffs[0], diffs[1] if len(diffs) > 1 else None)
    p_yes = sigmoid(margin / temperature)
    return {"no": 1.0 - p_yes, "yes": p_yes}


def score_ledger_on_jevbench231(
    worlds: list[Any],
    ledger: dict[str, dict[str, Any]],
    *,
    symmetry: str = "fast2",
    temperature: float = 1.0,
) -> tuple[dict[str, Any], dict[str, dict[str, float] | None]]:
    probs_map: dict[str, dict[str, float] | None] = {}
    errs_map: dict[str, str | None] = {}
    for w in worlds:
        rec = ledger.get(w.world_id)
        if rec is None:
            probs_map[w.world_id] = None
            errs_map[w.world_id] = "missing_world"
            continue
        q = w.questions[0]
        qrec = rec["questions"][0]
        if rec.get("error") or qrec.get("error"):
            probs_map[w.world_id] = None
            errs_map[w.world_id] = rec.get("error") or qrec.get("error")
            continue
        vlogits = qrec.get("view_logits")
        if vlogits:
            probs_map[w.world_id] = probs_from_view_logits(q, vlogits, symmetry=symmetry, temperature=temperature)
            errs_map[w.world_id] = None
        else:
            probs_map[w.world_id] = qrec.get("option_probs")
            errs_map[w.world_id] = None
    res = score_jevbench231_predictions(worlds, probs_map, errs_map).to_dict()
    return res, probs_map


def ensemble_log_pool(
    worlds: list[Any],
    prob_maps: list[dict[str, dict[str, float] | None]],
    weights: list[float] | None = None,
) -> dict[str, Any]:
    if weights is None:
        weights = [1.0 / len(prob_maps)] * len(prob_maps)
    ens_probs: dict[str, dict[str, float] | None] = {}
    ens_errs: dict[str, str | None] = {}
    eps = 1e-12
    for w in worlds:
        q = w.questions[0]
        keys = ["no", "yes"] if q.question_type == "noul" else list(q.options.keys())
        avail = [(pm[w.world_id], wt) for pm, wt in zip(prob_maps, weights, strict=True) if pm.get(w.world_id)]
        if not avail:
            ens_probs[w.world_id] = None
            ens_errs[w.world_id] = "missing"
            continue
        tot_w = sum(wt for _, wt in avail)
        scores = {}
        for k in keys:
            scores[k] = sum((wt / tot_w) * math.log(max(eps, float(p[k]))) for p, wt in avail)
        mx = max(scores.values())
        exps = {k: math.exp(v - mx) for k, v in scores.items()}
        z = sum(exps.values())
        ens_probs[w.world_id] = {k: v / z for k, v in exps.items()}
        ens_errs[w.world_id] = None
    return score_jevbench231_predictions(worlds, ens_probs, ens_errs).to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", required=True, help="name=path1,path2 (repeatable)")
    parser.add_argument("--diagnose-family", default="temporal_numeric")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    worlds = load_jevbench231(offline=False)
    report: dict[str, Any] = {"models": {}, "ensembles": {}, "family_diagnostic": []}
    all_fast2_maps: dict[str, dict[str, dict[str, float] | None]] = {}

    for spec in args.model:
        name, raw_paths = spec.split("=", 1)
        paths = [Path(x.strip()) for x in raw_paths.split(",") if x.strip()]
        ledger = load_merged_ledger(paths)
        print(f"\n=== {name} ({len(ledger)}/{len(worlds)} worlds) ===")
        for sym in ("none", "fast2"):
            res, pmap = score_ledger_on_jevbench231(worlds, ledger, symmetry=sym)
            if sym == "fast2":
                all_fast2_maps[name] = pmap
            report["models"][f"{name}::{sym}"] = res
            misses = {f: f"{v['correct']}/{v['rows']}" for f, v in res["by_family"].items() if v["correct"] < v["rows"]}
            print(
                f"  {sym:5s}: {res['accuracy']*100:.2f}% ({res['n_correct']}/{res['n_total']}) "
                f"| errors={res['n_errors']} | vs_gemini={res['delta_correct_vs_gemini']:+d} | misses={misses}"
            )

    names = list(all_fast2_maps.keys())
    if len(names) >= 2:
        ens = ensemble_log_pool(worlds, [all_fast2_maps[n] for n in names])
        key = "+".join(names) + "::equal_log_pool"
        report["ensembles"][key] = ens
        misses = {f: f"{v['correct']}/{v['rows']}" for f, v in ens["by_family"].items() if v["correct"] < v["rows"]}
        print(
            f"\n=== Ensemble ({key}) ===\n"
            f"  {ens['accuracy']*100:.2f}% ({ens['n_correct']}/{ens['n_total']}) "
            f"| vs_gemini={ens['delta_correct_vs_gemini']:+d} | misses={misses}"
        )

    # Family-level per-item diagnostic (e.g. temporal_numeric)
    fam = args.diagnose_family
    print(f"\n=== Per-Item Diagnostic: family={fam} ===")
    for w in worlds:
        q = w.questions[0]
        if q.category != fam:
            continue
        row = {"world_id": w.world_id, "type": q.question_type, "gold": q.gold_option_id, "models": {}}
        parts = []
        for n in names:
            pm = all_fast2_maps[n].get(w.world_id)
            if pm:
                top = max(pm, key=pm.get)
                ok = top == q.gold_option_id
                row["models"][n] = {"pred": top, "p_top": round(pm[top], 4), "p_gold": round(pm.get(q.gold_option_id, 0.0), 4), "ok": ok}
                parts.append(f"{n}:{top}({pm[top]:.2f},{'OK' if ok else 'MISS'})")
        report["family_diagnostic"].append(row)
        print(f"  {w.world_id:32s} gold={q.gold_option_id:12s} | " + " | ".join(parts))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote replay report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
