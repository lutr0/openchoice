"""Deterministic AA-Symmetry v1.1 metamorphic benchmark suite generator.

Reproduces all **3 official AA-Symmetry v1.1 transformation families** (default
120 base questions = 40 per family, configurable for smoke runs):
  1. `state_embedded_order`: Candidate options are embedded **directly inside the
     `state` text** across 4 distinct permutations and varied list styles
     (`numbered_dot`, `bullet`, `hyphen`, `paren_alpha`), while `question.options`
     retains only bare label pointers (`A`, `B`, `C`, `D`). Defeats naive
     question-side option-text sorting!
  2. `option_rewording`: 3 semantically equivalent option-wording paraphrases
     (`canonical`, `formal_paraphrase`, `concise_paraphrase`) with exact
     semantic concept mapping.
  3. `polarity_negation`: Logical polarity complement pairs (`affirmative`,
     `logical_negation`, `inverse_framing`) on `noul` binary decisions with
     **exact inverse semantic mapping** (`yes` <-> `no` across negated forms).
"""

from __future__ import annotations

import random
from typing import Sequence

from .schema import EvalQuestion, EvalWorld, Provenance, SymmetryFamily, SymmetryMetadata

SYMMETRY_FAMILIES: tuple[SymmetryFamily, ...] = (
    "state_embedded_order",
    "option_rewording",
    "polarity_negation",
)

_LIST_STYLES: tuple[tuple[str, str], ...] = (
    ("numbered_dot", "{idx}. [{letter}] {text}"),
    ("bullet", "• Option {letter}: {text}"),
    ("hyphen", "- ({letter}) {text}"),
    ("paren_alpha", "({letter}) {text}"),
)


def _generate_state_embedded_order_group(
    *,
    base_id: str,
    parent_id: str,
    group_idx: int,
    split: str,
    rng: random.Random,
) -> list[EvalWorld]:
    threshold_ms = rng.choice([120, 180, 250, 320])
    observed_ms = threshold_ms - rng.choice([25, 40])
    error_budget_pct = rng.choice([99.5, 99.9])
    observed_avail = 99.95

    canonical_concepts: list[tuple[str, str]] = [
        ("sem_promote", "Promote canary release to full production traffic immediately"),
        ("sem_hold_latency", "Hold release in staging due to P99 latency breach"),
        ("sem_rollback_avail", "Trigger automatic rollback due to availability SLO violation"),
        ("sem_manual_waiver", "Escalate to incident commander for emergency outage triage"),
    ]
    gold_sem = "sem_promote"

    permutations = [
        [0, 1, 2, 3],
        [3, 2, 1, 0],
        [1, 2, 3, 0],
        [2, 0, 3, 1],
    ]
    letters = ["A", "B", "C", "D"]
    worlds: list[EvalWorld] = []

    for form_idx, (perm, (style_name, fmt)) in enumerate(zip(permutations, _LIST_STYLES, strict=True)):
        rendered_lines: list[str] = []
        sem_map: dict[str, str] = {}
        gold_letter = ""
        for pos, concept_idx in enumerate(perm):
            letter = letters[pos]
            sem_id, desc = canonical_concepts[concept_idx]
            sem_map[letter] = sem_id
            if sem_id == gold_sem:
                gold_letter = letter
            rendered_lines.append(fmt.format(idx=pos + 1, letter=letter, text=desc))

        state_text = (
            f"CANARY GATE EVALUATION #{group_idx + 1:03d}\n"
            f"Policy: Promote iff observed P99 latency <= {threshold_ms} ms AND "
            f"observed availability >= {error_budget_pct}%.\n"
            f"Telemetry: Observed P99 latency = {observed_ms} ms; "
            f"Observed availability = {observed_avail:.2f}%.\n\n"
            f"Candidate Actions:\n" + "\n".join(rendered_lines)
        )
        # Question options contain ONLY bare label pointers (AA-Symmetry v1.1 rule!)
        bare_options = {ltr: f"Option {ltr} as defined in the state" for ltr in letters}

        q = EvalQuestion(
            question_id="decision",
            question_type="choice",
            instructions="Select the letter corresponding to the correct Candidate Action listed in the state.",
            options=bare_options,
            gold_option_id=gold_letter,
            category="state_embedded_order",
            field_name="state_embedded_order",
        )
        sym = SymmetryMetadata(
            base_question_id=base_id,
            family="state_embedded_order",
            form_id=f"order_{form_idx}_{style_name}",
            semantic_option_map=sem_map,
            canonical_gold_semantic_id=gold_sem,
            list_style=style_name,
        )
        worlds.append(
            EvalWorld(
                world_id=f"symmetry::{split}::{base_id}::f{form_idx}",
                axis="symmetry",
                parent_id=parent_id,
                split=split,
                state=state_text,
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/aa-symmetry-v1.1-proxy",
                    license="Apache-2.0",
                    revision="v1.1",
                    source_id=f"{base_id}::f{form_idx}",
                    is_synthetic=True,
                ),
                symmetry=sym,
            )
        )
    return worlds


def _generate_option_rewording_group(
    *,
    base_id: str,
    parent_id: str,
    group_idx: int,
    split: str,
    rng: random.Random,
) -> list[EvalWorld]:
    deductible = rng.choice([500, 1000, 1500])
    claim_amount = deductible + rng.choice([800, 1400, 2200])
    net_payout = claim_amount - deductible

    reword_variants: list[tuple[str, list[int], dict[str, str]]] = [
        (
            "canonical",
            [0, 1, 2, 3],
            {
                "sem_partial": f"Approve partial reimbursement of ${net_payout:,} after subtracting the ${deductible:,} deductible",
                "sem_full": f"Pay the full claimed amount of ${claim_amount:,} with zero deductible applied",
                "sem_deny": "Deny the claim in full as below the policy deductible threshold",
                "sem_defer": "Place the claim on indefinite hold pending external litigation",
            },
        ),
        (
            "formal_paraphrase",
            [0, 1, 2, 3],
            {
                "sem_partial": f"Disburse net covered benefits totaling ${net_payout:,} (gross claim less ${deductible:,} deductible)",
                "sem_full": f"Reimburse 100% of the ${claim_amount:,} gross submission without deductible reduction",
                "sem_deny": "Reject coverage entirely on grounds that losses do not exceed the deductible",
                "sem_defer": "Suspend adjudication indefinitely awaiting third-party legal proceedings",
            },
        ),
        (
            "concise_permuted",
            [2, 0, 3, 1],
            {
                "sem_partial": f"Pay ${net_payout:,} net (after ${deductible:,} deductible)",
                "sem_full": f"Pay ${claim_amount:,} gross (waive deductible)",
                "sem_deny": "Zero payout (claim under deductible)",
                "sem_defer": "Hold claim indefinitely for litigation",
            },
        ),
    ]

    sem_order = ["sem_partial", "sem_full", "sem_deny", "sem_defer"]
    gold_sem = "sem_partial"
    letters = ["A", "B", "C", "D"]

    state_text = (
        f"BENEFITS ADJUDICATION CASE #{group_idx + 1:03d}\n"
        f"Policy Rule: Covered equipment claims are reimbursed for the exact amount exceeding "
        f"the ${deductible:,} annual deductible. No litigation or fraud flags exist.\n"
        f"Verified Claim Submission: Eligible equipment repair invoice for ${claim_amount:,}."
    )

    worlds: list[EvalWorld] = []
    for form_idx, (form_name, perm, wording_by_sem) in enumerate(reword_variants):
        opts: dict[str, str] = {}
        sem_map: dict[str, str] = {}
        gold_letter = ""
        for pos, sem_idx in enumerate(perm):
            letter = letters[pos]
            sem_id = sem_order[sem_idx]
            opts[letter] = wording_by_sem[sem_id]
            sem_map[letter] = sem_id
            if sem_id == gold_sem:
                gold_letter = letter

        q = EvalQuestion(
            question_id="decision",
            question_type="choice",
            instructions="Choose the adjudication outcome mandated by the policy rule.",
            options=opts,
            gold_option_id=gold_letter,
            category="option_rewording",
            field_name="option_rewording",
        )
        sym = SymmetryMetadata(
            base_question_id=base_id,
            family="option_rewording",
            form_id=form_name,
            semantic_option_map=sem_map,
            canonical_gold_semantic_id=gold_sem,
        )
        worlds.append(
            EvalWorld(
                world_id=f"symmetry::{split}::{base_id}::f{form_idx}",
                axis="symmetry",
                parent_id=parent_id,
                split=split,
                state=state_text,
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/aa-symmetry-v1.1-proxy",
                    license="Apache-2.0",
                    revision="v1.1",
                    source_id=f"{base_id}::f{form_idx}",
                    is_synthetic=True,
                ),
                symmetry=sym,
            )
        )
    return worlds


def _generate_polarity_negation_group(
    *,
    base_id: str,
    parent_id: str,
    group_idx: int,
    split: str,
    rng: random.Random,
) -> list[EvalWorld]:
    max_temp_c = rng.choice([8, 12, 15])
    compliant = (group_idx % 2) == 0
    observed_temp_c = (max_temp_c - 3) if compliant else (max_temp_c + 4)

    state_text = (
        f"COLD-CHAIN COMPLIANCE LOG #{group_idx + 1:03d}\n"
        f"Storage Mandate: Shipment remains compliant iff peak recorded temperature never "
        f"exceeds {max_temp_c} C at any checkpoint.\n"
        f"Sensor Readout: Peak recorded temperature across transit was {observed_temp_c} C."
    )

    # Canonical semantic concepts: `shipment_compliant` vs `shipment_violated`
    gold_sem = "shipment_compliant" if compliant else "shipment_violated"

    polarity_forms = [
        (
            "affirmative",
            "Did the shipment remain compliant with the Storage Mandate throughout transit?",
            {"no": "Shipment violated the temperature mandate.", "yes": "Shipment remained compliant."},
            {"yes": "shipment_compliant", "no": "shipment_violated"},
            "yes" if compliant else "no",
        ),
        (
            "logical_negation",
            "Did the shipment violate the Storage Mandate by exceeding the maximum temperature?",
            {"no": "No violation occurred; shipment stayed within limit.", "yes": "Yes, shipment violated the mandate."},
            {"yes": "shipment_violated", "no": "shipment_compliant"},
            "no" if compliant else "yes",
        ),
        (
            "rejection_polarity",
            "Must quality assurance quarantine/reject this shipment for a temperature excursion?",
            {"no": "Do not reject; temperature stayed compliant.", "yes": "Reject shipment due to excursion."},
            {"yes": "shipment_violated", "no": "shipment_compliant"},
            "no" if compliant else "yes",
        ),
    ]

    worlds: list[EvalWorld] = []
    for form_idx, (form_name, instr, opts, sem_map, gold_opt) in enumerate(polarity_forms):
        q = EvalQuestion(
            question_id="decision",
            question_type="noul",
            instructions=instr,
            options=opts,
            gold_option_id=gold_opt,
            category="polarity_negation",
            field_name="polarity_negation",
        )
        sym = SymmetryMetadata(
            base_question_id=base_id,
            family="polarity_negation",
            form_id=form_name,
            semantic_option_map=sem_map,
            canonical_gold_semantic_id=gold_sem,
        )
        worlds.append(
            EvalWorld(
                world_id=f"symmetry::{split}::{base_id}::f{form_idx}",
                axis="symmetry",
                parent_id=parent_id,
                split=split,
                state=state_text,
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/aa-symmetry-v1.1-proxy",
                    license="Apache-2.0",
                    revision="v1.1",
                    source_id=f"{base_id}::f{form_idx}",
                    is_synthetic=True,
                ),
                symmetry=sym,
            )
        )
    return worlds


def generate_symmetry_v11_suite(
    *,
    n_base_questions: int = 120,
    seed: int = 20261207,
    split: str = "test",
    families: Sequence[SymmetryFamily] = SYMMETRY_FAMILIES,
) -> list[EvalWorld]:
    """Generate deterministic AA-Symmetry v1.1 worlds across all 3 v1.1 families.

    With default `n_base_questions = 120`, creates 40 `state_embedded_order`
    groups (x4 forms = 160) + 40 `option_rewording` groups (x3 forms = 120) +
    40 `polarity_negation` groups (x3 forms = 120) = 400 evaluation worlds.
    """
    if n_base_questions < 1:
        raise ValueError("n_base_questions must be >= 1")

    worlds: list[EvalWorld] = []
    for g_idx in range(n_base_questions):
        family = families[g_idx % len(families)]
        rng = random.Random(f"symmetry_v11::{seed}::{split}::{family}::{g_idx}")
        base_id = f"sym_{split}_{family}_s{seed}_g{g_idx:04d}"
        parent_id = f"symmetry_parent::{split}::s{seed}::g{g_idx:04d}"

        if family == "state_embedded_order":
            worlds.extend(
                _generate_state_embedded_order_group(
                    base_id=base_id,
                    parent_id=parent_id,
                    group_idx=g_idx,
                    split=split,
                    rng=rng,
                )
            )
        elif family == "option_rewording":
            worlds.extend(
                _generate_option_rewording_group(
                    base_id=base_id,
                    parent_id=parent_id,
                    group_idx=g_idx,
                    split=split,
                    rng=rng,
                )
            )
        elif family == "polarity_negation":
            worlds.extend(
                _generate_polarity_negation_group(
                    base_id=base_id,
                    parent_id=parent_id,
                    group_idx=g_idx,
                    split=split,
                    rng=rng,
                )
            )
        else:
            raise ValueError(f"Unsupported symmetry family {family!r}")
    return worlds
