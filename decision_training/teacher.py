"""Offline calibrated probability teacher pipeline for OpenChoice v2 distillation.

Pipeline invariants:
1. Rights-clean parent filtering: verifies provenance license against an allowlist.
2. Benchmark contamination guard: computes canonical parent hashes and rejects any
   row whose hash matches a forbidden benchmark contamination hash set.
3. Teacher calibration FIRST: fits scalar temperature T_t on a strictly disjoint
   reserved calibration split (`probcal` / `teacher_cal`) before generating soft
   probability targets `t_cal = softmax(logits / T_t)` (or `sigmoid(d / T_t)` for Noul).
4. Emits fixed non-decline best index `fixed_top_idx` for Astra's strictly proper
   fixed-index Top-Label Brier loss.
5. Stores compact JSONL probability targets + provenance SHA-256 + sidecar manifest.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from openchoice.integrity import content_hash, sha256_file
from decision_training.calibrate_gguf import (
    CalibrationSample,
    DEFAULT_MAX_T,
    DEFAULT_MIN_T,
    TemperatureFitResult,
    fit_cross_fitted_temperature,
)
from decision_training.orbits import canonical_parent_hash

TEACHER_SCHEMA_VERSION = "openchoice-teacher-targets-v2"

RIGHTS_CLEAN_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "cc-by-4.0",
    "cc-by-3.0",
    "cc0-1.0",
    "bsd-3-clause",
    "bsd-2-clause",
    "isc",
    "public-domain",
    "synthetic-clean",
    "user-owned",
})


@dataclass(frozen=True)
class TeacherTargetRecord:
    """Compact JSONL teacher target record for one canonical parent."""

    id: str
    parent_hash: str
    primitive: str
    option_ids: tuple[str, ...]
    calibrated_probs: tuple[float, ...]
    fixed_top_idx: int | None
    teacher_temperature: float
    teacher_id: str
    provenance_sha256: str


@dataclass(frozen=True)
class TeacherPipelineReport:
    """Summary receipt written alongside teacher target JSONL."""

    schema_version: str
    teacher_id: str
    output_path: str
    output_sha256: str
    total_target_rows: int
    rejected_contaminated: int
    rejected_license: int
    temperatures: dict[str, float]
    calibration_diagnostics: dict[str, Any]


def _extract_license(row: Mapping[str, Any]) -> str | None:
    prov = row.get("provenance")
    if not isinstance(prov, Mapping):
        return None
    lic = prov.get("license")
    if isinstance(lic, str) and lic.strip():
        return lic.strip().lower()
    return None


def _is_rights_clean(row: Mapping[str, Any], allowed_licenses: frozenset[str]) -> bool:
    lic = _extract_license(row)
    return lic in allowed_licenses


def _gold_index_from_row(row: Mapping[str, Any]) -> int | None:
    target = row.get("target")
    if target is None:
        return None
    primitive = row["primitive"]
    if primitive == "noul":
        val = target["value"]
        return 0 if float(val) >= 0.5 else 1
    ids = [opt["id"] for opt in row.get("options", [])]
    if target["kind"] == "class":
        return ids.index(target["id"])
    probs = [float(target["values"][k]) for k in ids]
    return max(range(len(probs)), key=probs.__getitem__)


def _decline_index_from_row(row: Mapping[str, Any]) -> int | None:
    prov = row.get("provenance") or {}
    if isinstance(prov, Mapping) and prov.get("decline_idx") is not None:
        return int(prov["decline_idx"])
    for idx, opt in enumerate(row.get("options", [])):
        if opt.get("is_decline"):
            return idx
    return None


def _softmax_probs(logits: Sequence[float], temperature: float) -> list[float]:
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = float(np.max(arr))
    ex = np.exp(arr - m)
    probs = ex / float(np.sum(ex))
    return [float(x) for x in probs]


def _normalize_scorer_output(row: Mapping[str, Any], raw_logits: Any) -> list[float]:
    primitive = row["primitive"]
    if primitive == "noul":
        if isinstance(raw_logits, (int, float)):
            return [float(raw_logits), 0.0]
        seq = [float(x) for x in raw_logits]
        if len(seq) == 1:
            return [seq[0], 0.0]
        if len(seq) == 2:
            return seq
        raise ValueError(f"Noul teacher scorer must return 1 or 2 logits, got {len(seq)}")
    seq = [float(x) for x in raw_logits]
    expected = len(row.get("options", []))
    if len(seq) != expected:
        raise ValueError(f"Teacher scorer returned {len(seq)} logits for {expected} options on {row['id']!r}")
    if any(not math.isfinite(x) for x in seq):
        raise ValueError(f"Non-finite teacher logits on row {row['id']!r}")
    return seq


def _best_non_decline_index(probs: Sequence[float], decline_idx: int | None) -> int | None:
    candidates = [i for i in range(len(probs)) if i != decline_idx]
    if not candidates:
        return None
    return max(candidates, key=lambda idx: probs[idx])


def load_contamination_hashes(path: str | Path) -> set[str]:
    """Load forbidden benchmark content hashes from newline-delimited text or JSON."""
    p = Path(path)
    text = p.read_text().strip()
    if not text:
        return set()
    if text.startswith("[") or text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return {str(h).strip() for h in parsed if str(h).strip()}
        if isinstance(parsed, dict):
            values = parsed.get("hashes", parsed.keys())
            return {str(h).strip() for h in values if str(h).strip()}
    return {line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")}


def generate_calibrated_teacher_targets(
    calibration_rows: Sequence[Mapping[str, Any]],
    target_rows: Sequence[Mapping[str, Any]],
    scorer: Callable[[Mapping[str, Any]], Sequence[float] | float],
    output_path: str | Path,
    *,
    teacher_id: str = "baselabs/bison-1",
    contamination_hashes: Iterable[str] = (),
    on_contaminated: str = "raise",
    allowed_licenses: frozenset[str] = RIGHTS_CLEAN_LICENSES,
    require_rights_clean: bool = True,
    min_t: float = DEFAULT_MIN_T,
    max_t: float = DEFAULT_MAX_T,
    seed: int = 42,
) -> TeacherPipelineReport:
    """Calibrate teacher T_t on `calibration_rows`, then emit calibrated soft targets for `target_rows`.

    Enforces:
    - Disjointness between `calibration_rows` and `target_rows` by canonical parent hash.
    - Rejection of any row matching `contamination_hashes` (`on_contaminated="raise"` or `"drop"`).
    - Rights-clean license verification when `require_rights_clean=True`.
    - Compact JSONL output + SHA-256 receipt.
    """
    if on_contaminated not in {"raise", "drop"}:
        raise ValueError(f"on_contaminated must be 'raise' or 'drop', got {on_contaminated!r}")
    forbidden = {str(h).strip() for h in contamination_hashes if str(h).strip()}

    cal_hashes = {canonical_parent_hash(r) for r in calibration_rows}
    if not cal_hashes:
        raise ValueError("calibration_rows must be non-empty so teacher T_t can be calibrated first")

    # Step 1: Score and calibrate teacher temperature T_t per primitive on reserved split.
    cal_by_prim: dict[str, list[CalibrationSample]] = {}
    for row in calibration_rows:
        p_hash = canonical_parent_hash(row)
        if p_hash in forbidden:
            if on_contaminated == "raise":
                raise ValueError(f"Benchmark contamination detected in calibration row {row.get('id')!r} ({p_hash[:12]})")
            continue
        gold = _gold_index_from_row(row)
        if gold is None:
            raise ValueError(f"Calibration row {row.get('id')!r} must have a supervised target")
        logits = _normalize_scorer_output(row, scorer(row))
        prim = row["primitive"]
        cal_by_prim.setdefault(prim, []).append(
            CalibrationSample(
                logits=tuple(logits),
                gold=gold,
                primitive=prim,
                group_id=str(row.get("group_id") or p_hash),
                decline_idx=_decline_index_from_row(row),
            )
        )

    fits: dict[str, TemperatureFitResult] = {}
    temps: dict[str, float] = {}
    for prim, samples in cal_by_prim.items():
        fit = fit_cross_fitted_temperature(
            samples,
            primitive=prim,
            min_t=min_t,
            max_t=max_t,
            seed=seed,
        )
        fits[prim] = fit
        temps[prim] = fit.temperature

    # Step 2: Score rights-clean target parents and emit calibrated soft targets.
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")

    rejected_contaminated = 0
    rejected_license = 0
    written = 0
    with tmp.open("w", encoding="utf-8") as stream:
        for row in target_rows:
            p_hash = canonical_parent_hash(row)
            if p_hash in cal_hashes:
                raise ValueError(
                    f"Target row {row.get('id')!r} ({p_hash[:12]}) overlaps with reserved teacher calibration split"
                )
            if p_hash in forbidden:
                rejected_contaminated += 1
                if on_contaminated == "raise":
                    raise ValueError(
                        f"Benchmark contamination hash matched for row {row.get('id')!r} ({p_hash[:12]})"
                    )
                continue
            if require_rights_clean and not _is_rights_clean(row, allowed_licenses):
                rejected_license += 1
                raise ValueError(
                    f"Row {row.get('id')!r} failed rights-clean license check: {_extract_license(row)!r}"
                )

            prim = row["primitive"]
            t_t = temps.get(prim, 1.0)
            logits = _normalize_scorer_output(row, scorer(row))
            probs = _softmax_probs(logits, t_t)
            option_ids = (
                ("true", "false")
                if prim == "noul"
                else tuple(opt["id"] for opt in row.get("options", []))
            )
            decline_idx = _decline_index_from_row(row) if prim != "noul" else None
            fixed_top = None if prim == "noul" else _best_non_decline_index(probs, decline_idx)
            prov_payload = {
                "parent_hash": p_hash,
                "teacher_id": teacher_id,
                "teacher_temperature": t_t,
                "license": _extract_license(row),
                "source_id": row.get("source_id"),
            }
            record = TeacherTargetRecord(
                id=str(row["id"]),
                parent_hash=p_hash,
                primitive=prim,
                option_ids=option_ids,
                calibrated_probs=tuple(probs),
                fixed_top_idx=fixed_top,
                teacher_temperature=t_t,
                teacher_id=teacher_id,
                provenance_sha256=content_hash(prov_payload),
            )
            stream.write(json.dumps(asdict(record), separators=(",", ":"), allow_nan=False) + "\n")
            written += 1

    tmp.replace(out)
    out_sha = sha256_file(out)
    report = TeacherPipelineReport(
        schema_version=TEACHER_SCHEMA_VERSION,
        teacher_id=teacher_id,
        output_path=str(out),
        output_sha256=out_sha,
        total_target_rows=written,
        rejected_contaminated=rejected_contaminated,
        rejected_license=rejected_license,
        temperatures=temps,
        calibration_diagnostics={k: asdict(v) for k, v in fits.items()},
    )
    manifest_path = out.with_suffix(out.suffix + ".manifest.json")
    manifest_tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    manifest_tmp.write_text(json.dumps(asdict(report), indent=2, allow_nan=False) + "\n")
    manifest_tmp.replace(manifest_path)
    return report


def load_teacher_targets(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load calibrated teacher targets keyed by both row `id` and `parent_hash`."""
    p = Path(path)
    if expected_sha256 is not None:
        actual = sha256_file(p)
        if actual != expected_sha256:
            raise ValueError(f"Teacher targets SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    targets: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            probs = rec.get("calibrated_probs")
            if not isinstance(probs, list) or not probs:
                raise ValueError(f"{p}:{line_no}: missing calibrated_probs")
            if not math.isclose(sum(probs), 1.0, abs_tol=1e-4):
                raise ValueError(f"{p}:{line_no}: teacher calibrated_probs do not sum to 1")
            targets[str(rec["id"])] = rec
            if rec.get("parent_hash"):
                targets[str(rec["parent_hash"])] = rec
    return targets
