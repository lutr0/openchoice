#!/usr/bin/env python3
"""Merge sharded mmdm-eval predictions.jsonl files and score with official mmdm_eval.runner.report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmdm-repo", type=Path, default=Path("/tmp/mmdm"))
    parser.add_argument("--dataset", type=Path, default=Path("/tmp/mmdm/data/mmdm.jsonl"))
    parser.add_argument("--shards", type=Path, nargs="+", required=True, help="Shard predictions.jsonl paths")
    parser.add_argument("--meta", type=Path, nargs="*", default=[], help="Optional shard run_meta.json paths")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.mmdm_repo))
    from mmdm_eval.common import actor, digest, file_sha, jsonl, rows, save
    from mmdm_eval.metrics import score
    from mmdm_eval.runner import report

    data = list(rows(args.dataset))
    by_id = {r["id"]: r for r in data}
    merged: dict[object, dict] = {}
    for shard_path in args.shards:
        for rec in rows(shard_path):
            rid = rec["id"]
            if rid not in by_id:
                raise ValueError(f"Unknown prediction ID {rid!r} in {shard_path}")
            if rid in merged:
                raise ValueError(f"Duplicate prediction ID {rid!r} across shards")
            if rec.get("actor_sha256") != digest(actor(by_id[rid])):
                raise ValueError(f"actor_sha256 mismatch for ID {rid!r}")
            merged[rid] = rec

    ordered_preds = [merged[r["id"]] for r in data if r["id"] in merged]
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in args.meta if p.is_file()]
    identity = {
        "protocol": "mmdm-state-head-tail-v1",
        "dataset_sha256": file_sha(args.dataset),
        "dataset_rows": len(data),
        "merged_rows": len(ordered_preds),
        "n_shards": len(args.shards),
        "shard_meta": metas,
    }
    stats = report(data, merged, identity)
    scored = [score(r, merged[r["id"]]) for r in data if r["id"] in merged]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl(args.out_dir / "predictions.jsonl", ordered_preds)
    jsonl(args.out_dir / "scored.jsonl", scored)
    save(args.out_dir / "identity.json", identity)
    save(args.out_dir / "summary.json", stats)
    if len(ordered_preds) == len(data):
        save(
            args.out_dir / "COMPLETE.json",
            {
                "rows": len(data),
                "valid": stats["overall"]["valid"],
                "dataset_sha256": identity["dataset_sha256"],
                "summary_sha256": file_sha(args.out_dir / "summary.json"),
                "predictions_sha256": file_sha(args.out_dir / "predictions.jsonl"),
            },
        )

    ov = stats["overall"]
    hs = ov.get("hard_single") or {}
    hset = ov.get("hard_set") or {}
    sb = ov.get("soft_brier") or {}
    stv = ov.get("soft_tv") or {}
    smae = ov.get("score_mae") or {}
    snmae = ov.get("score_normalized_mae") or {}
    print(f"Merged {len(ordered_preds)}/{len(data)} rows (valid={ov['valid']}, coverage={ov['coverage']*100:.2f}%)")
    print(f"  Hard Single Acc : {hs.get('accuracy_all', 0)*100:.2f}% ({hs.get('correct')}/{hs.get('rows')})")
    print(f"  Hard Set Acc    : {hset.get('accuracy_all', 0)*100:.2f}% ({hset.get('correct')}/{hset.get('rows')})")
    print(f"  Soft Brier / TV : {sb.get('mean')} (n={sb.get('n')}) / {stv.get('mean')}")
    print(f"  Score MAE / NMAE: {smae.get('mean')} / {snmae.get('mean')} (n={smae.get('n')})")
    print(f"  Modes           : {ov.get('modes')} | Invalid: {ov.get('invalid_statuses')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
