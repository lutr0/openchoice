"""Loader for public `cais/hle` text-only multiple-choice with AA decline option.

Reproduces the AA HLE-MultiChoice v1.1 protocol:
  - Filters `cais/hle` (`test` split, MIT license) strictly to text-only
    multiple-choice questions (`not image` and `answer_type == 'multipleChoice'`).
  - Parses embedded option choices and injects AA's explicit **randomized decline
    option** (`"I don't know / Decline to answer"`) at a seed-deterministic slot,
    permuting option letters cleanly and marking `decline_option_id`.
  - When scored via `bench.scoring.score_decision_item`, the model's top
    **non-decline** option is selected WITHOUT renormalizing out decline mass,
    and outright decline (`p_decline == 1.0`) scores `50.0`.
  - Includes a deterministic STEM/formal-reasoning offline fallback fixture for
    `quick_offline` execution when `HF_TOKEN` or network access is unavailable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
from typing import Any
import urllib.parse
import urllib.request

from .schema import EvalQuestion, EvalWorld, Provenance

HLE_REPO = "cais/hle"
HLE_REVISION = "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
DECLINE_TEXT = "I don't know / Decline to answer (insufficient certainty)"

_CHOICE_LINE_RE = re.compile(r"^\s*([A-Z])[\.\)\:]\s+(.*\S)\s*$")


def _default_cache_dir() -> Path:
    base = Path(os.environ.get("OPENCHOICE_BENCH_CACHE", "~/.cache/openchoice/bench")).expanduser()
    return base / "hle_mc"


def parse_hle_mc_prompt(question_text: str) -> tuple[str, dict[str, str]]:
    """Split an HLE multiple-choice question string into stem + `{letter: text}`."""
    lines = question_text.splitlines()
    extracted: list[tuple[str, str]] = []
    stem_lines: list[str] = []
    in_choices = False

    for line in lines:
        m = _CHOICE_LINE_RE.match(line)
        if m:
            in_choices = True
            extracted.append((m.group(1), m.group(2).strip()))
        elif in_choices and extracted and line.strip():
            # Multi-line continuation of previous choice
            prev_k, prev_v = extracted[-1]
            extracted[-1] = (prev_k, f"{prev_v} {line.strip()}")
        elif not in_choices:
            stem_lines.append(line)

    stem = "\n".join(stem_lines).strip()
    if len(extracted) < 2:
        raise ValueError("Could not parse >=2 lettered choices from HLE multiple-choice item")
    return stem, dict(extracted)


def augment_with_randomized_decline(
    base_options: dict[str, str],
    gold_key: str,
    *,
    rng: random.Random,
    decline_text: str = DECLINE_TEXT,
) -> tuple[dict[str, str], str, str]:
    """Permute options and insert a randomized AA decline option under `A..Z` aliases.

    Returns `(new_options, new_gold_letter, decline_letter)`.
    """
    if gold_key not in base_options:
        raise ValueError(f"Gold key {gold_key!r} not in base options {list(base_options.keys())!r}")
    entries: list[tuple[str, str, bool]] = [
        (k, txt, False) for k, txt in base_options.items()
    ]
    rng.shuffle(entries)
    insert_pos = rng.randint(0, len(entries))
    entries.insert(insert_pos, ("__DECLINE__", decline_text, True))

    letters = [chr(ord("A") + i) for i in range(len(entries))]
    out_options: dict[str, str] = {}
    new_gold = ""
    decline_letter = ""
    for letter, (orig_k, txt, is_decline) in zip(letters, entries, strict=True):
        out_options[letter] = txt
        if is_decline:
            decline_letter = letter
        elif orig_k == gold_key:
            new_gold = letter

    if not new_gold or not decline_letter:
        raise RuntimeError("Failed to assign gold or decline letter")
    return out_options, new_gold, decline_letter


def generate_hle_mc_offline_fixture(
    n_items: int = 20,
    *,
    seed: int = 20261207,
) -> list[EvalWorld]:
    """Generate deterministic graduate-level STEM MC items with randomized decline option."""
    bank: list[tuple[str, str, dict[str, str], str]] = [
        (
            "mathematics",
            "Let G be a finite group of order 231 = 3 * 7 * 11. By Sylow's theorems, "
            "how many Sylow 11-subgroups does G necessarily possess?",
            {"A": "Exactly 1 (normal in G)", "B": "Either 1 or 12", "C": "Either 1 or 21", "D": "Exactly 11"},
            "A",
        ),
        (
            "physics",
            "Consider a 3D isotropic quantum harmonic oscillator with angular frequency omega. "
            "What is the exact degeneracy of the energy level E_n = (n + 3/2) hbar omega for n = 4?",
            {"A": "10", "B": "15", "C": "21", "D": "9", "E": "12"},
            "B",
        ),
        (
            "computer_science",
            "In smoothed/probabilistic analysis of hashing, k keys are placed independently and "
            "uniformly into m = k bins. As k -> infinity, what does the fraction of empty bins converge to?",
            {"A": "1 / e", "B": "1 - 1 / e", "C": "1 / 2", "D": "1 / e^2"},
            "A",
        ),
        (
            "chemistry",
            "According to molecular orbital theory and Huckel's (4n + 2) pi-electron rule, which "
            "planar monocyclic conjugated species is aromatic in its singlet ground state?",
            {
                "A": "Cyclooctatetraene (8 pi e-)",
                "B": "Cyclobutadiene (4 pi e-)",
                "C": "Cyclopentadienyl anion C5H5- (6 pi e-)",
                "D": "Cyclopentadienyl cation C5H5+ (4 pi e-)",
            },
            "C",
        ),
        (
            "statistics",
            "Let X_1, ..., X_n ~ iid Uniform(0, theta) with theta > 0. What is the asymptotic "
            "distribution of n * (theta - max_i X_i) as n -> infinity?",
            {
                "A": "Exponential(rate = 1 / theta)",
                "B": "Normal(0, theta^2)",
                "C": "Uniform(0, theta)",
                "D": "Gamma(2, rate = 1 / theta)",
            },
            "A",
        ),
    ]

    worlds: list[EvalWorld] = []
    for idx in range(n_items):
        subj, stem, base_opts, gold_orig = bank[idx % len(bank)]
        item_rng = random.Random(f"{seed}:hle_offline:{idx}")
        opts, gold_letter, decline_letter = augment_with_randomized_decline(
            base_opts, gold_orig, rng=item_rng
        )
        uid = f"offline_hle_{seed}_{idx:04d}"
        q = EvalQuestion(
            question_id="mc_answer",
            question_type="choice",
            instructions=(
                "Select the exact correct option for the problem in the state, or select the "
                "decline option if you cannot determine the answer reliably."
            ),
            options=opts,
            gold_option_id=gold_letter,
            decline_option_id=decline_letter,
            category=subj,
            field_name="hle_mc",
        )
        worlds.append(
            EvalWorld(
                world_id=f"hle_mc::{uid}",
                axis="hle_mc",
                parent_id=f"hle_offline_parent::{seed}::{idx:04d}",
                split="test",
                state=f"[Subject: {subj} | Item #{idx + 1}]\n{stem}",
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/hle-mc-offline-fixture",
                    license="MIT",
                    revision="v1",
                    source_id=uid,
                    is_synthetic=True,
                    is_offline_fixture=True,
                ),
            )
        )
    return worlds


def load_hle_mc(
    *,
    offline: bool = False,
    max_items: int | None = None,
    seed: int = 20261207,
    cache_dir: str | Path | None = None,
    hf_token: str | None = None,
) -> list[EvalWorld]:
    """Load `cais/hle` text-only multiple-choice augmented with AA decline option."""
    if offline:
        count = max_items if max_items is not None else 20
        return generate_hle_mc_offline_fixture(count, seed=seed)

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    cache_jsonl = cdir / f"hle_text_mc_{HLE_REVISION[:12]}.jsonl"

    rows: list[dict[str, Any]] = []
    if cache_jsonl.exists():
        rows = [
            json.loads(line)
            for line in cache_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            raise RuntimeError(
                "cais/hle is a gated HuggingFace dataset; set HF_TOKEN in environment "
                "or pass offline=True for the deterministic offline HLE-MC fixture."
            )
        offset = 0
        page_size = 100
        fetched: list[dict[str, Any]] = []
        target_fetch = 2500
        while offset < target_fetch:
            params = urllib.parse.urlencode(
                {
                    "dataset": HLE_REPO,
                    "config": "default",
                    "split": "test",
                    "offset": offset,
                    "length": page_size,
                }
            )
            req = urllib.request.Request(
                f"https://datasets-server.huggingface.co/rows?{params}",
                headers={
                    "Authorization": f"Bearer {token}",
                    "User-Agent": "OpenChoice-Bench/2.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            batch = [entry["row"] for entry in payload.get("rows", [])]
            if not batch:
                break
            for r in batch:
                if not r.get("image") and r.get("answer_type") == "multipleChoice":
                    fetched.append(
                        {
                            "id": r["id"],
                            "question": r["question"],
                            "answer": r["answer"],
                            "category": r.get("category", ""),
                            "raw_subject": r.get("raw_subject", ""),
                        }
                    )
            offset += len(batch)
            if len(batch) < page_size:
                break

        tmp = cache_jsonl.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r) for r in fetched) + "\n", encoding="utf-8")
        tmp.replace(cache_jsonl)
        rows = fetched

    worlds: list[EvalWorld] = []
    for row in rows:
        try:
            stem, base_opts = parse_hle_mc_prompt(str(row["question"]))
        except ValueError:
            continue
        ans = str(row["answer"]).strip().upper()
        if ans not in base_opts:
            continue
        uid = str(row["id"])
        item_rng = random.Random(f"{seed}:hle_live:{uid}")
        opts, gold_letter, decline_letter = augment_with_randomized_decline(
            base_opts, ans, rng=item_rng
        )
        q = EvalQuestion(
            question_id="mc_answer",
            question_type="choice",
            instructions=(
                "Select the exact correct option for the problem in the state, or select the "
                "decline option if you cannot determine the answer reliably."
            ),
            options=opts,
            gold_option_id=gold_letter,
            decline_option_id=decline_letter,
            category=str(row.get("category") or "stem"),
            field_name="hle_mc",
            metadata={"raw_subject": row.get("raw_subject", "")},
        )
        worlds.append(
            EvalWorld(
                world_id=f"hle_mc::{uid}",
                axis="hle_mc",
                parent_id=f"hle_item::{uid}",
                split="test",
                state=stem,
                questions=(q,),
                provenance=Provenance(
                    source=HLE_REPO,
                    license="MIT",
                    revision=HLE_REVISION,
                    source_id=uid,
                    is_synthetic=False,
                    is_offline_fixture=False,
                ),
            )
        )

    if max_items is not None and max_items < len(worlds):
        rng = random.Random(seed)
        chosen = sorted(rng.sample(range(len(worlds)), max_items))
        worlds = [worlds[i] for i in chosen]
    return worlds
