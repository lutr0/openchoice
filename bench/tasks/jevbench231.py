"""Exact loader & scorer for legacy JevBench-231 public items + Nimble comparators.

Pinned strictly to upstream commit `bb05a335bc809e61b20c0f745d25499a82b326fc`
(`https://github.com/fstandhartinger/jevbench`) with SHA-256 verification of all
three public JSONL task files (`easy.jsonl`, `original.jsonl`, `hard.jsonl`)
matching `results/jevbench-method-compatibility.json`.

Records published reference figures:
  - `gemini-decision-1`: 213 / 231 = 92.2% (point-win threshold: >= 214 / 231 = 92.64%)
  - `OpenChoice-9B v0.2.0 (GGUF CPU)`: 188 / 231 = 81.39%
  - `Jev 1.13.0`: 200 / 231 = 86.58%
  - `SemIf (Qwen3.5-4B)`: 187 / 231 = 80.95%
  - `Bespoke-Nimble-9B`: 184 / 231 = 79.65%
  - Nimble public 3,880 rows: OpenChoice-9B GGUF 75.41% micro / 74.72% macro,
    Bespoke-Nimble-9B 75.9% micro / 74.8% macro, Jev 1.13.0 77.3% / 76.0%.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import urllib.request

from .schema import EvalQuestion, EvalWorld, Provenance, sha256_hex

JEVBENCH_UPSTREAM_REPO = "https://github.com/fstandhartinger/jevbench"
JEVBENCH_PINNED_COMMIT = "bb05a335bc809e61b20c0f745d25499a82b326fc"

JEVBENCH_EXPECTED_SHA256: dict[str, str] = {
    "easy.jsonl": "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b",
    "original.jsonl": "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180",
    "hard.jsonl": "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb",
}

JEVBENCH_EXPECTED_COUNTS: dict[str, int] = {
    "easy.jsonl": 48,
    "original.jsonl": 72,
    "hard.jsonl": 111,
}

JEVBENCH231_REFERENCES: dict[str, dict[str, Any]] = {
    "gemini-decision-1": {
        "correct": 213,
        "total": 231,
        "accuracy": 213 / 231,
        "published_pct": 92.2,
        "status": "published (Google launch chart, attributed to legacy 231 public items)",
    },
    "jev-1.13.0": {
        "correct": 200,
        "total": 231,
        "accuracy": 200 / 231,
        "published_pct": 86.6,
        "status": "published (TypeSafe hosted)",
    },
    "openchoice-9b-v0.2.0-gguf": {
        "correct": 188,
        "total": 231,
        "accuracy": 188 / 231,
        "published_pct": 81.39,
        "status": "measured local GGUF Q4_K_M CPU (results/gguf-jevbench.json)",
    },
    "semif-qwen3.5-4b": {
        "correct": 187,
        "total": 231,
        "accuracy": 187 / 231,
        "published_pct": 81.0,
        "status": "published",
    },
    "bespoke-nimble-9b": {
        "correct": 184,
        "total": 231,
        "accuracy": 184 / 231,
        "published_pct": 79.7,
        "status": "published",
    },
    "openchoice-9b-v0.2.0-nf4": {
        "correct": 179,
        "total": 231,
        "accuracy": 179 / 231,
        "published_pct": 77.49,
        "status": "measured historical NF4 (3 early config errors counted wrong)",
    },
}

NIMBLE_PUBLIC_REFERENCES: dict[str, dict[str, Any]] = {
    "jev-1.13.0": {"rows": 3880, "micro_accuracy": 0.773, "macro_accuracy": 0.760, "status": "published"},
    "bespoke-nimble-9b": {"rows": 3880, "micro_accuracy": 0.759, "macro_accuracy": 0.748, "status": "published"},
    "openchoice-9b-v0.2.0-gguf": {
        "rows": 3880,
        "correct": 2926,
        "micro_accuracy": 2926 / 3880,
        "macro_accuracy": 0.7472,
        "status": "measured local GGUF Q4_K_M CPU (results/gguf-nimble-public.json)",
    },
}

SUM_TOL = 1e-3
RENORM_TOL = 2e-2


@dataclass(frozen=True)
class JevBenchSuiteSummary:
    """Exact upstream JevBench `bb05a33` scoring summary over 231 public tasks."""

    n_total: int
    n_valid: int
    n_strict_valid: int
    n_renormalized: int
    n_errors: int
    n_correct: int
    accuracy: float
    beats_gemini_point_estimate: bool
    delta_correct_vs_gemini: int
    delta_correct_vs_openchoice_v02: int
    by_family: dict[str, dict[str, Any]]
    by_primitive: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_total": self.n_total,
            "n_valid": self.n_valid,
            "n_strict_valid": self.n_strict_valid,
            "n_renormalized": self.n_renormalized,
            "n_errors": self.n_errors,
            "n_correct": self.n_correct,
            "accuracy": self.accuracy,
            "beats_gemini_point_estimate": self.beats_gemini_point_estimate,
            "delta_correct_vs_gemini": self.delta_correct_vs_gemini,
            "delta_correct_vs_openchoice_v02": self.delta_correct_vs_openchoice_v02,
            "references": JEVBENCH231_REFERENCES,
            "nimble_public_references": NIMBLE_PUBLIC_REFERENCES,
            "by_family": self.by_family,
            "by_primitive": self.by_primitive,
        }


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("OPENCHOICE_BENCH_CACHE", "~/.cache/openchoice/bench")).expanduser()
    return base / f"jevbench-{JEVBENCH_PINNED_COMMIT[:7]}"


def _record_to_world(raw: dict[str, Any], *, subset_file: str) -> EvalWorld:
    q = raw["question"]
    qtype = str(q["type"])
    instructions = str(q.get("instructions") or "")
    criteria = q.get("criteria")
    labels = [str(x) for x in raw["labels"]]
    expected_raw = raw.get("expected")
    if expected_raw is None:
        raise ValueError(f"JevBench public task {raw['id']!r} missing expected target")
    gold_id = str(expected_raw)

    if qtype == "noul":
        false_txt = "No / False"
        true_txt = "Yes / True"
        if isinstance(criteria, dict):
            if criteria.get("false") is not None:
                false_txt = str(criteria["false"])
            if criteria.get("true") is not None:
                true_txt = str(criteria["true"])
        options = {"no": false_txt, "yes": true_txt}
    elif qtype == "choice":
        if not isinstance(criteria, dict):
            raise ValueError(f"JevBench choice task {raw['id']!r} missing dict criteria")
        options = {
            str(k): (str(k) if v is None else (v if isinstance(v, str) else json.dumps(v, sort_keys=True)))
            for k, v in criteria.items()
        }
    elif qtype == "score":
        if not isinstance(criteria, list):
            raise ValueError(f"JevBench score task {raw['id']!r} missing list criteria")
        options = {
            str(i): (v if isinstance(v, str) else json.dumps(v, sort_keys=True))
            for i, v in enumerate(criteria)
        }
    else:
        raise ValueError(f"Unsupported JevBench question type {qtype!r}")

    prov_raw = raw.get("provenance") or {}
    task_id = str(raw["id"])
    group_id = str(raw.get("group") or task_id)
    family = str(raw["family"])

    eval_q = EvalQuestion(
        question_id="decision",
        question_type=qtype,  # type: ignore[arg-type]
        instructions=instructions,
        options=options,
        gold_option_id=gold_id,
        category=family,
        field_name=subset_file.replace(".jsonl", ""),
        metadata={
            "raw_question": q,
            "labels": labels,
            "subset": subset_file.replace(".jsonl", ""),
        },
    )
    return EvalWorld(
        world_id=f"jevbench231::{task_id}",
        axis="jevbench231",
        parent_id=f"jevbench_group::{group_id}",
        split="test",
        state=raw["state"],
        questions=(eval_q,),
        provenance=Provenance(
            source=str(prov_raw.get("source") or JEVBENCH_UPSTREAM_REPO),
            license=str(prov_raw.get("license") or prov_raw.get("attribution") or "Apache-2.0"),
            revision=JEVBENCH_PINNED_COMMIT,
            source_id=task_id,
            is_synthetic=False,
            is_offline_fixture=False,
        ),
    )


def generate_jevbench231_offline_fixture(
    n_items: int = 18,
    *,
    seed: int = 20261207,
) -> list[EvalWorld]:
    """Deterministic rights-clean JevBench-shaped smoke fixture across families & primitives."""
    _ = seed
    templates: list[tuple[str, str, Any, str, dict[str, str], str]] = [
        (
            "routing",
            "choice",
            "Customer email: 'Invoice #88412 billed twice on my corporate Visa ending 4019.'",
            "Select the support queue that owns this ticket.",
            {
                "billing_refunds": "Duplicate charges, invoice corrections, and card refunds.",
                "technical_incident": "API outages, 5xx errors, and SDK bugs.",
                "account_security": "Compromised credentials, MFA resets, and SSO lockouts.",
            },
            "billing_refunds",
        ),
        (
            "policy",
            "noul",
            "Policy: Meal reimbursements above $75 require an itemized receipt AND VP sign-off. "
            "Claim #902: $92 client dinner with itemized receipt attached; manager (Director) approved; no VP sign-off.",
            "Is Claim #902 compliant for immediate payout under the stated policy?",
            {"no": "Non-compliant (missing required condition).", "yes": "Compliant for immediate payout."},
            "no",
        ),
        (
            "ordinal",
            "score",
            "Incident Postmortem: Root cause identified (connection pool leak in v2.4.1), "
            "automated regression test merged in PR #418, pager alert threshold lowered to 70%.",
            "Score the completeness of remediation in the postmortem.",
            {
                "0": "No root cause and no remediation actions.",
                "1": "Root cause hypothesized, no concrete code or monitoring fix.",
                "2": "Code fix merged, but no automated test or monitoring guard.",
                "3": "Verified root cause PLUS merged regression test AND monitoring alert update.",
            },
            "3",
        ),
        (
            "temporal_numeric",
            "choice",
            "Contract signed 2026-03-10 with a 45-calendar-day cure window triggered by written notice "
            "delivered on 2026-06-01 (June has 30 days).",
            "On which exact date does the 45-calendar-day cure window expire?",
            {
                "2026-07-15": "July 15, 2026",
                "2026-07-16": "July 16, 2026",
                "2026-07-17": "July 17, 2026",
                "2026-08-01": "August 1, 2026",
            },
            "2026-07-16",
        ),
        (
            "tool_selection",
            "choice",
            "Task: Fetch the SHA-256 checksum of release artifact `v2.1.0-linux-amd64.tar.gz` without modifying state.",
            "Choose the least-privileged tool capable of completing the task.",
            {
                "get_release_metadata": "Read-only lookup of release asset hashes and sizes.",
                "delete_release_asset": "Permanently deletes a release binary.",
                "publish_draft_release": "Promotes a draft release to production.",
            },
            "get_release_metadata",
        ),
        (
            "multi_hop",
            "noul",
            "Service A depends on Service B (99.0% SLA) and Cache C. Service A stays up iff Service B is up "
            "AND at least one of {Cache C1, Cache C2} is healthy. Currently: B is healthy, C1 is down, C2 is healthy.",
            "Is Service A currently operational according to its dependency rule?",
            {"no": "Service A is down.", "yes": "Service A is operational."},
            "yes",
        ),
    ]

    worlds: list[EvalWorld] = []
    for idx in range(n_items):
        fam, qtype, state_txt, instr, opts, gold = templates[idx % len(templates)]
        tid = f"offline_jb_{idx:03d}"
        q = EvalQuestion(
            question_id="decision",
            question_type=qtype,  # type: ignore[arg-type]
            instructions=instr,
            options=dict(opts),
            gold_option_id=gold,
            category=fam,
            field_name="offline",
        )
        worlds.append(
            EvalWorld(
                world_id=f"jevbench231::{tid}",
                axis="jevbench231",
                parent_id=f"jevbench_offline_group::{idx:03d}",
                split="test",
                state=f"[Fixture #{idx + 1}] {state_txt}",
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/jevbench231-offline-fixture",
                    license="Apache-2.0",
                    revision="v1",
                    source_id=tid,
                    is_synthetic=True,
                    is_offline_fixture=True,
                ),
            )
        )
    return worlds


def load_jevbench231(
    *,
    offline: bool = False,
    local_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    max_items: int | None = None,
    seed: int = 20261207,
) -> list[EvalWorld]:
    """Load and SHA-256 verify all 231 legacy public JevBench tasks (`bb05a33`)."""
    if offline:
        count = max_items if max_items is not None else 18
        return generate_jevbench231_offline_fixture(count, seed=seed)

    env_dir = os.environ.get("JEVBENCH_PUBLIC_DIR")
    candidate_dirs = [
        Path(local_dir) if local_dir is not None else None,
        Path(env_dir) if env_dir else None,
        Path(cache_dir) if cache_dir is not None else _default_cache_dir(),
    ]
    target_dir = next((d for d in candidate_dirs if d is not None and (d / "easy.jsonl").exists()), None)
    if target_dir is None:
        target_dir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname, expected_hash in JEVBENCH_EXPECTED_SHA256.items():
            dest = target_dir / fname
            if not dest.exists():
                url = (
                    f"https://raw.githubusercontent.com/fstandhartinger/jevbench/"
                    f"{JEVBENCH_PINNED_COMMIT}/datasets/public/{fname}"
                )
                req = urllib.request.Request(url, headers={"User-Agent": "OpenChoice-Bench/2.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                actual_hash = sha256_hex(data)
                if actual_hash != expected_hash:
                    raise ValueError(
                        f"SHA-256 mismatch downloading JevBench {fname}: "
                        f"expected {expected_hash}, got {actual_hash}"
                    )
                tmp = dest.with_suffix(".jsonl.tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)

    worlds: list[EvalWorld] = []
    for fname in ("easy.jsonl", "original.jsonl", "hard.jsonl"):
        fpath = target_dir / fname
        raw_bytes = fpath.read_bytes()
        actual_hash = sha256_hex(raw_bytes)
        expected_hash = JEVBENCH_EXPECTED_SHA256[fname]
        if actual_hash != expected_hash:
            raise ValueError(
                f"Frozen JevBench SHA-256 verification failed for {fpath}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
        lines = [ln for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        if len(lines) != JEVBENCH_EXPECTED_COUNTS[fname]:
            raise ValueError(
                f"Expected {JEVBENCH_EXPECTED_COUNTS[fname]} rows in {fname}, got {len(lines)}"
            )
        for ln in lines:
            worlds.append(_record_to_world(json.loads(ln), subset_file=fname))

    if max_items is not None and max_items < len(worlds):
        worlds = worlds[:max_items]
    return worlds


def score_jevbench231_predictions(
    worlds: Sequence[EvalWorld],
    probs_by_world_id: Mapping[str, Mapping[str, float] | None],
    errors_by_world_id: Mapping[str, str | None] | None = None,
) -> JevBenchSuiteSummary:
    """Evaluate predictions using exact upstream `jevbench@bb05a33` rules.

    - Validates label keys & finite probabilities in `[0, 1]`.
    - `SUM_TOL = 1e-3` (`strict_valid`), `RENORM_TOL = 2e-2` (`valid`, renormalized).
    - Ties broken by lexicographically smallest label key (`sorted(probs.keys())`).
    - Errors or invalid distributions count as incorrect against the full denominator.
    """
    n_total = len(worlds)
    if n_total == 0:
        raise ValueError("score_jevbench231_predictions requires non-empty worlds")

    n_valid = 0
    n_strict = 0
    n_renorm = 0
    n_errors = 0
    n_correct = 0
    fam_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "correct": 0, "errors": 0})
    prim_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "correct": 0, "errors": 0})

    for w in worlds:
        q = w.questions[0]
        fam = q.category or "unknown"
        prim = q.question_type
        fam_stats[fam]["rows"] += 1
        prim_stats[prim]["rows"] += 1

        err = (errors_by_world_id or {}).get(w.world_id)
        raw_probs = probs_by_world_id.get(w.world_id)

        if err is not None or raw_probs is None or not isinstance(raw_probs, Mapping):
            n_errors += 1
            fam_stats[fam]["errors"] += 1
            prim_stats[prim]["errors"] += 1
            continue

        want = set(q.options.keys())
        got = set(raw_probs.keys())
        if want != got:
            n_errors += 1
            fam_stats[fam]["errors"] += 1
            prim_stats[prim]["errors"] += 1
            continue

        clean: dict[str, float] = {}
        bad = False
        for k, v in raw_probs.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                bad = True
                break
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                bad = True
                break
            clean[str(k)] = fv

        if bad:
            n_errors += 1
            fam_stats[fam]["errors"] += 1
            prim_stats[prim]["errors"] += 1
            continue

        total = sum(clean.values())
        if abs(total - 1.0) <= SUM_TOL:
            n_valid += 1
            n_strict += 1
        elif abs(total - 1.0) <= RENORM_TOL and total > 0.0:
            n_valid += 1
            n_renorm += 1
            clean = {k: v / total for k, v in clean.items()}
        else:
            n_errors += 1
            fam_stats[fam]["errors"] += 1
            prim_stats[prim]["errors"] += 1
            continue

        # Upstream JevBench lexicographic argmax tie-break:
        best_label: str | None = None
        best_p = -1.0
        for label in sorted(clean.keys()):
            if clean[label] > best_p:
                best_label = label
                best_p = clean[label]

        if best_label == q.gold_option_id:
            n_correct += 1
            fam_stats[fam]["correct"] += 1
            prim_stats[prim]["correct"] += 1

    by_family = {
        k: {
            "rows": v["rows"],
            "correct": v["correct"],
            "errors": v["errors"],
            "accuracy": v["correct"] / v["rows"],
        }
        for k, v in sorted(fam_stats.items())
    }
    by_primitive = {
        k: {
            "rows": v["rows"],
            "correct": v["correct"],
            "errors": v["errors"],
            "accuracy": v["correct"] / v["rows"],
        }
        for k, v in sorted(prim_stats.items())
    }

    return JevBenchSuiteSummary(
        n_total=n_total,
        n_valid=n_valid,
        n_strict_valid=n_strict,
        n_renormalized=n_renorm,
        n_errors=n_errors,
        n_correct=n_correct,
        accuracy=n_correct / n_total,
        beats_gemini_point_estimate=(n_total == 231 and n_correct >= 214)
        or (n_correct / n_total > 213 / 231),
        delta_correct_vs_gemini=n_correct - round(n_total * (213 / 231)),
        delta_correct_vs_openchoice_v02=n_correct - round(n_total * (188 / 231)),
        by_family=by_family,
        by_primitive=by_primitive,
    )
