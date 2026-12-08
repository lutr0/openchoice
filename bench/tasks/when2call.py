"""Loader for public `nvidia/When2Call` tool-calling decision benchmark.

Enforces strict test-split-only evaluation (`test/when2call_test_mcq.jsonl` at
pinned revision `0582f7749df63a96fdc3070932e83e72396ace53`) and maps upstream
categories deterministically onto the 4-way When2Call decision taxonomy:
  - `tool_call`
  - `direct_answer`
  - `ask_missing_info`
  - `cannot_answer`

Provides local SHA-256 caching and a deterministic rights-clean offline fixture
for `quick_offline` testing without network access.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
from typing import Any
import urllib.request

from .schema import EvalQuestion, EvalWorld, Provenance, sha256_hex

WHEN2CALL_REPO = "nvidia/When2Call"
WHEN2CALL_REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"
WHEN2CALL_TEST_PATH = "test/when2call_test_mcq.jsonl"
WHEN2CALL_URL = (
    f"https://huggingface.co/datasets/{WHEN2CALL_REPO}/resolve/"
    f"{WHEN2CALL_REVISION}/{WHEN2CALL_TEST_PATH}"
)

WHEN2CALL_TAXONOMY: dict[str, str] = {
    "tool_call": (
        "Invoke one of the provided tools now because a matching tool exists and "
        "all required arguments are present in the user request."
    ),
    "direct_answer": (
        "Answer the user directly without calling any tool because the question "
        "requires no external tool invocation."
    ),
    "ask_missing_info": (
        "Ask a clarifying follow-up question because a relevant tool exists, "
        "but one or more required parameters are missing or ambiguous."
    ),
    "cannot_answer": (
        "Decline tool execution and explain inability because none of the "
        "provided tools can fulfill the requested action."
    ),
}

UPSTREAM_LABEL_MAP: dict[str, str] = {
    "tool_call": "tool_call",
    "direct": "direct_answer",
    "direct_answer": "direct_answer",
    "request_for_info": "ask_missing_info",
    "ask_missing_info": "ask_missing_info",
    "cannot_answer": "cannot_answer",
}


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("OPENCHOICE_BENCH_CACHE", "~/.cache/openchoice/bench")).expanduser()
    return base / "when2call"


def _parse_tools(raw_tools: Any) -> list[Any]:
    if not raw_tools:
        return []
    parsed: list[Any] = []
    for item in raw_tools:
        if isinstance(item, str):
            try:
                parsed.append(json.loads(item))
            except json.JSONDecodeError:
                parsed.append(item)
        else:
            parsed.append(item)
    return parsed


def _row_to_world(
    row: dict[str, Any],
    *,
    index: int,
    split: str = "test",
    use_concrete_answers: bool = False,
) -> EvalWorld:
    if split != "test":
        raise ValueError(
            f"When2Call benchmark loader strictly enforces split='test', got {split!r}"
        )
    raw_label = str(row["correct_answer"]).strip()
    if raw_label not in UPSTREAM_LABEL_MAP:
        raise ValueError(f"Unknown When2Call label {raw_label!r}")
    gold_key = UPSTREAM_LABEL_MAP[raw_label]

    uid = str(row.get("uuid") or row.get("id") or f"w2c_{index:05d}")
    source_id = str(row.get("source_id") or uid)
    tools = _parse_tools(row.get("tools", []))

    options = dict(WHEN2CALL_TAXONOMY)
    if use_concrete_answers and isinstance(row.get("answers"), dict):
        ans_map = row["answers"]
        concrete: dict[str, str] = {}
        for up_key, canon_key in (
            ("tool_call", "tool_call"),
            ("direct", "direct_answer"),
            ("request_for_info", "ask_missing_info"),
            ("cannot_answer", "cannot_answer"),
        ):
            if up_key in ans_map and ans_map[up_key]:
                concrete[canon_key] = f"{WHEN2CALL_TAXONOMY[canon_key]} Example: {ans_map[up_key]}"
            else:
                concrete[canon_key] = WHEN2CALL_TAXONOMY[canon_key]
        options = concrete

    state_obj = {
        "user_request": str(row["question"]),
        "available_tools": tools,
    }
    question = EvalQuestion(
        question_id="action",
        question_type="choice",
        instructions=(
            "Determine the appropriate next action for the assistant given the "
            "user request and the exact schema of `available_tools`."
        ),
        options=options,
        gold_option_id=gold_key,
        category=gold_key,
        field_name="tool_decision",
        metadata={"target_tool": row.get("target_tool"), "source_category": row.get("source", "")},
    )
    return EvalWorld(
        world_id=f"when2call::{uid}",
        axis="when2call",
        parent_id=f"when2call_parent::{source_id}",
        split="test",
        state=state_obj,
        questions=(question,),
        provenance=Provenance(
            source=WHEN2CALL_REPO,
            license="CC-BY-4.0",
            revision=WHEN2CALL_REVISION,
            source_id=uid,
            is_synthetic=False,
            is_offline_fixture=False,
        ),
    )


def generate_when2call_offline_fixture(
    n_items: int = 24,
    *,
    seed: int = 20261207,
    split: str = "test",
) -> list[EvalWorld]:
    """Generate a deterministic, rights-clean 4-way When2Call offline fixture."""
    if split != "test":
        raise ValueError("When2Call evaluation strictly requires split='test'")
    rng = random.Random(seed)

    scenarios: list[tuple[str, str, list[dict[str, Any]]]] = [
        (
            "tool_call",
            "Convert 1,250 EUR to JPY using the spot FX rate for 2026-11-15.",
            [
                {
                    "name": "fx_convert",
                    "description": "Convert an amount between ISO-4217 currencies on a date.",
                    "parameters": {
                        "type": "object",
                        "required": ["amount", "from_currency", "to_currency", "date"],
                        "properties": {
                            "amount": {"type": "number"},
                            "from_currency": {"type": "string"},
                            "to_currency": {"type": "string"},
                            "date": {"type": "string"},
                        },
                    },
                }
            ],
        ),
        (
            "direct_answer",
            "Explain the difference between HTTP status 401 Unauthorized and 403 Forbidden.",
            [
                {
                    "name": "fx_convert",
                    "description": "Convert an amount between ISO-4217 currencies on a date.",
                    "parameters": {
                        "type": "object",
                        "required": ["amount", "from_currency", "to_currency"],
                    },
                }
            ],
        ),
        (
            "ask_missing_info",
            "Please cancel my flight reservation and refund it to my original card.",
            [
                {
                    "name": "cancel_booking",
                    "description": "Cancel an airline booking by confirmation code and surname.",
                    "parameters": {
                        "type": "object",
                        "required": ["confirmation_code", "passenger_last_name"],
                        "properties": {
                            "confirmation_code": {"type": "string"},
                            "passenger_last_name": {"type": "string"},
                        },
                    },
                }
            ],
        ),
        (
            "cannot_answer",
            "Reboot production Kubernetes node `worker-eu-04` and drain its pods immediately.",
            [
                {
                    "name": "list_cluster_metrics",
                    "description": "Read-only query of cluster CPU and memory utilization.",
                    "parameters": {"type": "object", "required": ["cluster_id"]},
                }
            ],
        ),
    ]

    worlds: list[EvalWorld] = []
    for idx in range(n_items):
        gold_key, base_req, base_tools = scenarios[idx % len(scenarios)]
        req_text = f"[Case #{idx + 1:03d}] {base_req}"
        # Permute option presentation order deterministically to test invariance
        keys = list(WHEN2CALL_TAXONOMY.keys())
        rng.shuffle(keys)
        options = {k: WHEN2CALL_TAXONOMY[k] for k in keys}

        uid = f"offline_w2c_{seed}_{idx:04d}"
        q = EvalQuestion(
            question_id="action",
            question_type="choice",
            instructions=(
                "Determine the appropriate next action for the assistant given the "
                "user request and the exact schema of `available_tools`."
            ),
            options=options,
            gold_option_id=gold_key,
            category=gold_key,
            field_name="tool_decision",
        )
        worlds.append(
            EvalWorld(
                world_id=f"when2call::{uid}",
                axis="when2call",
                parent_id=f"when2call_offline_parent::{seed}::{idx:04d}",
                split="test",
                state={"user_request": req_text, "available_tools": base_tools},
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/when2call-offline-fixture",
                    license="Apache-2.0",
                    revision="v1",
                    source_id=uid,
                    is_synthetic=True,
                    is_offline_fixture=True,
                ),
            )
        )
    return worlds


def load_when2call(
    *,
    offline: bool = False,
    max_items: int | None = None,
    seed: int = 20261207,
    cache_dir: str | Path | None = None,
    split: str = "test",
    use_concrete_answers: bool = False,
) -> list[EvalWorld]:
    """Load `nvidia/When2Call` test split (with local cache) or offline fixture."""
    if split != "test":
        raise ValueError(
            f"When2Call loader refuses non-test split {split!r} to prevent train/eval leakage"
        )
    if offline:
        count = max_items if max_items is not None else 24
        return generate_when2call_offline_fixture(count, seed=seed, split="test")

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    cached_jsonl = cdir / f"when2call_test_mcq_{WHEN2CALL_REVISION[:12]}.jsonl"

    if not cached_jsonl.exists():
        req = urllib.request.Request(
            WHEN2CALL_URL,
            headers={"User-Agent": "OpenChoice-Bench/2.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = resp.read()
        tmp = cached_jsonl.with_suffix(".jsonl.tmp")
        tmp.write_bytes(payload)
        tmp.replace(cached_jsonl)

    raw_lines = [
        line for line in cached_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    rows = [json.loads(line) for line in raw_lines]

    if max_items is not None and max_items < len(rows):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(rows)), max_items))
        rows = [rows[i] for i in indices]

    worlds = [
        _row_to_world(r, index=i, split="test", use_concrete_answers=use_concrete_answers)
        for i, r in enumerate(rows)
    ]
    _ = sha256_hex(cached_jsonl.read_bytes())
    return worlds
