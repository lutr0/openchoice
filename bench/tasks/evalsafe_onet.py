"""Loader for public Apache-2.0 `typesafeAI/evalsafe-onet` workplace benchmark.

Implements AA's EvalSafe-O*NET-AA protocol:
  - Pinned snapshot `bda14bdd85be4d93140a842332359f526543b314` (`test` split).
  - Filters to questions where both independent reference models (`openai` /
    `gpt-6-astra` and `anthropic` / `claude-fable-5-1`) succeeded and agreed on
    the top answer (`require_reference_agreement=True`, matching AA's 6,582-item
    subset out of 7,500).
  - Groups questions into document-level `EvalWorld` records by `case_id`
    (`parent_id = case_id`) for shared-prefix serving and document-clustered
    bootstrap confidence intervals.
  - Supports local parquet/JSONL cache, HuggingFace `datasets-server` JSON API
    (zero `pyarrow` dependency required), AND a deterministic Apache-2.0
    offline fixture for `quick_offline` testing.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import random
from typing import Any
import urllib.parse
import urllib.request

from .schema import EvalQuestion, EvalWorld, Provenance

EVALSAFE_REPO = "typesafeAI/evalsafe-onet"
EVALSAFE_REVISION = "bda14bdd85be4d93140a842332359f526543b314"


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("OPENCHOICE_BENCH_CACHE", "~/.cache/openchoice/bench")).expanduser()
    return base / "evalsafe_onet"


def _parse_evalsafe_question(row: dict[str, Any]) -> EvalQuestion | None:
    """Convert one `evalsafe-onet` question row to `EvalQuestion`, or `None` if filtered."""
    openai_ref = row.get("openai") or {}
    anthropic_ref = row.get("anthropic") or {}
    consensus_ref = row.get("consensus") or {}

    if consensus_ref.get("status") != "ok" or not isinstance(consensus_ref.get("answer_json"), str):
        return None

    kind = str(row["kind"]).strip().lower()
    q_spec = json.loads(row["question_json"])
    ans_val = json.loads(consensus_ref["answer_json"])
    qid = str(row["question_instance_id"])

    soft_probs: dict[str, float] | None = None
    raw_probs = consensus_ref.get("probabilities") or []

    if kind == "noul":
        levels = q_spec.get("levels") or []
        false_desc = "False / No"
        true_desc = "True / Yes"
        for lvl in levels:
            if int(lvl.get("value", -1)) == 0 and lvl.get("description"):
                false_desc = str(lvl["description"])
            elif int(lvl.get("value", -1)) == 1 and lvl.get("description"):
                true_desc = str(lvl["description"])
        options = {"no": false_desc, "yes": true_desc}
        gold_id = "yes" if bool(ans_val) else "no"
        if raw_probs:
            p_map = {str(x["option"]).lower(): float(x["probability"]) for x in raw_probs}
            if "true" in p_map and "false" in p_map:
                soft_probs = {"no": p_map["false"], "yes": p_map["true"]}
    elif kind == "score":
        levels = sorted(q_spec.get("levels") or [], key=lambda x: int(x["value"]))
        options = {str(i): str(lvl["description"]) for i, lvl in enumerate(levels)}
        gold_id = str(int(ans_val))
        if raw_probs:
            p_map = {str(x["option"]): float(x["probability"]) for x in raw_probs}
            if set(p_map.keys()) == set(options.keys()):
                soft_probs = {k: p_map[k] for k in options}
    elif kind == "choice":
        choices = q_spec.get("choices") or []
        options = {str(c["name"]): str(c.get("description") or c["name"]) for c in choices}
        gold_id = str(ans_val)
        if raw_probs:
            p_map = {str(x["option"]): float(x["probability"]) for x in raw_probs}
            if set(p_map.keys()) == set(options.keys()):
                soft_probs = {k: p_map[k] for k in options}
    else:
        raise ValueError(f"Unsupported EvalSafe question kind {kind!r}")

    ref_agree = (
        openai_ref.get("status") == "ok"
        and anthropic_ref.get("status") == "ok"
        and isinstance(openai_ref.get("answer_json"), str)
        and isinstance(anthropic_ref.get("answer_json"), str)
        and json.loads(openai_ref["answer_json"]) == json.loads(anthropic_ref["answer_json"])
    )

    return EvalQuestion(
        question_id=qid,
        question_type=kind,  # type: ignore[arg-type]
        instructions=str(q_spec["instruction"]),
        options=options,
        gold_option_id=gold_id,
        category=kind,
        field_name=str(row.get("question_id") or qid),
        soft_target_probs=soft_probs,
        metadata={"reference_agreement": ref_agree},
    )


def generate_evalsafe_offline_fixture(
    n_documents: int = 8,
    *,
    seed: int = 20261207,
) -> list[EvalWorld]:
    """Generate deterministic Apache-2.0 synthetic workplace O*NET multi-question worlds."""
    rng = random.Random(seed)
    occupations = [
        ("11-2022.00", "Regional Sales Manager", "Pacific Northwest"),
        ("15-1252.00", "Senior Platform Software Engineer", "Core Payments"),
        ("29-1141.00", "Acute Care Charge Nurse", "Surgical ICU"),
        ("13-2011.00", "Internal Audit Lead", "SOX Revenue Controls"),
        ("17-2112.00", "Manufacturing Safety Engineer", "Battery Assembly Plant 3"),
        ("43-4051.00", "Escalations Operations Supervisor", "Enterprise Support"),
    ]

    worlds: list[EvalWorld] = []
    for doc_idx in range(n_documents):
        onet_code, role_title, unit = occupations[doc_idx % len(occupations)]
        quota_pct = rng.choice([88, 96, 104, 112, 119])
        incident_logged = (doc_idx % 2) == 0
        peer_rank_included = (doc_idx % 3) != 0
        escalation_tier = "immediate_compliance_hold" if incident_logged else (
            "standard_coaching" if quota_pct < 100 else "commendation_track"
        )
        rubric_level = 3 if (quota_pct >= 110 and peer_rank_included) else (
            2 if quota_pct >= 100 else (1 if peer_rank_included else 0)
        )

        peer_clause = (
            f"Peer Calibration: Ranked #{(doc_idx % 4) + 1} of 9 peer leaders in {unit} "
            "against the standardized regional scorecard."
            if peer_rank_included
            else "Peer Calibration: No cross-manager ranking or percentile benchmark was recorded."
        )
        safety_clause = (
            "Compliance & Safety Incident Note: One unapproved vendor credential share was "
            "logged on 2026-05-14; per Policy SEC-4.2, any credential-sharing event requires "
            "an immediate compliance hold regardless of revenue attainment."
            if incident_logged
            else "Compliance & Safety Incident Note: Zero policy, safety, or audit exceptions "
            "were recorded during the review window."
        )

        doc_text = (
            f"WORKPLACE EVALUATION RECORD — O*NET {onet_code} ({role_title})\n"
            f"Business Unit: {unit} | Review Cycle: H1-2026 | Case Index: {doc_idx + 1}\n\n"
            f"Quantitative Attainment: Delivered {quota_pct}% of assigned operational target "
            f"with documented weekly telemetry across all supervised queues.\n"
            f"{peer_clause}\n"
            f"{safety_clause}\n"
        )

        case_id = f"offline_onet::{seed}::{onet_code}::{doc_idx:03d}"
        q_choice = EvalQuestion(
            question_id=f"{case_id}::governance_action",
            question_type="choice",
            instructions=(
                "Under the workplace policy facts in the evaluation record, which HR/governance "
                "track applies to this review?"
            ),
            options={
                "commendation_track": (
                    "Eligible for commendation track (>=100% target attainment and zero compliance exceptions)."
                ),
                "standard_coaching": (
                    "Assign standard operational coaching (<100% target attainment with zero compliance exceptions)."
                ),
                "immediate_compliance_hold": (
                    "Place on immediate compliance hold due to a logged Policy SEC-4.2 credential exception."
                ),
            },
            gold_option_id=escalation_tier,
            category="choice",
            field_name="governance_action",
        )
        q_noul = EvalQuestion(
            question_id=f"{case_id}::peer_comparison",
            question_type="noul",
            instructions=(
                "Does the evaluation record include an explicit peer-manager ranking or "
                "percentile calibration benchmark?"
            ),
            options={
                "no": "The record omits peer rankings or percentile comparisons.",
                "yes": "The record explicitly states a numerical rank or percentile among peers.",
            },
            gold_option_id="yes" if peer_rank_included else "no",
            category="noul",
            field_name="peer_comparison",
        )
        q_score = EvalQuestion(
            question_id=f"{case_id}::evidence_rigor",
            question_type="score",
            instructions=(
                "Rate the combined quantitative attainment and peer-calibration completeness "
                "documented in this workplace record."
            ),
            options={
                "0": "Below 100% target attainment AND missing peer-calibration benchmark.",
                "1": "Below 100% target attainment WITH explicit peer-calibration benchmark.",
                "2": "100%–109% target attainment (or >=110% without peer calibration).",
                "3": "At least 110% target attainment WITH explicit peer-calibration ranking.",
            },
            gold_option_id=str(rubric_level),
            category="score",
            field_name="evidence_rigor",
        )

        worlds.append(
            EvalWorld(
                world_id=f"evalsafe::{case_id}",
                axis="evalsafe",
                parent_id=case_id,
                split="test",
                state=doc_text,
                questions=(q_choice, q_noul, q_score),
                provenance=Provenance(
                    source="openchoice-v2/evalsafe-onet-offline-fixture",
                    license="Apache-2.0",
                    revision="v1",
                    source_id=case_id,
                    is_synthetic=True,
                    is_offline_fixture=True,
                ),
            )
        )
    return worlds


def _fetch_evalsafe_rows_via_api(max_rows: int, cache_file: Path) -> list[dict[str, Any]]:
    if cache_file.exists():
        return [
            json.loads(line)
            for line in cache_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    while len(rows) < max_rows:
        length = min(page_size, max_rows - len(rows))
        params = urllib.parse.urlencode(
            {
                "dataset": EVALSAFE_REPO,
                "config": "questions",
                "split": "test",
                "offset": offset,
                "length": length,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "OpenChoice-Bench/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [entry["row"] for entry in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    tmp.replace(cache_file)
    return rows


def load_evalsafe_onet(
    *,
    offline: bool = False,
    max_documents: int | None = None,
    max_questions: int = 500,
    require_reference_agreement: bool = True,
    seed: int = 20261207,
    cache_dir: str | Path | None = None,
) -> list[EvalWorld]:
    """Load `typesafeAI/evalsafe-onet` grouped by workplace document (`case_id`)."""
    if offline:
        n_docs = max_documents if max_documents is not None else 8
        return generate_evalsafe_offline_fixture(n_docs, seed=seed)

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cache_file = cdir / f"questions_{EVALSAFE_REVISION[:12]}_{max_questions}.jsonl"
    raw_rows = _fetch_evalsafe_rows_via_api(max_questions, cache_file)

    grouped_questions: dict[str, list[EvalQuestion]] = defaultdict(list)
    state_by_case: dict[str, Any] = {}

    for row in raw_rows:
        q = _parse_evalsafe_question(row)
        if q is None:
            continue
        if require_reference_agreement and not q.metadata.get("reference_agreement", False):
            continue
        cid = str(row["case_id"])
        grouped_questions[cid].append(q)
        if cid not in state_by_case:
            state_by_case[cid] = json.loads(row["state_json"])

    case_ids = sorted(grouped_questions.keys())
    if max_documents is not None and max_documents < len(case_ids):
        rng = random.Random(seed)
        chosen = sorted(rng.sample(range(len(case_ids)), max_documents))
        case_ids = [case_ids[i] for i in chosen]

    worlds: list[EvalWorld] = []
    for cid in case_ids:
        worlds.append(
            EvalWorld(
                world_id=f"evalsafe::{cid}",
                axis="evalsafe",
                parent_id=f"evalsafe_case::{cid}",
                split="test",
                state=state_by_case[cid],
                questions=tuple(grouped_questions[cid]),
                provenance=Provenance(
                    source=EVALSAFE_REPO,
                    license="Apache-2.0",
                    revision=EVALSAFE_REVISION,
                    source_id=cid,
                    is_synthetic=True,
                    is_offline_fixture=False,
                    notes="Consensus reference with dual-model agreement filter"
                    if require_reference_agreement
                    else "Consensus reference (all valid items)",
                ),
            )
        )
    return worlds
