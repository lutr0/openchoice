"""Deterministic, rights-clean generator of Omniscience-Abstention worlds.

Models the AA-Omniscience-Decision v1.1 (15% weight) axis with explicit decline
restraint across four epistemic regimes:
  1. `answerable_fact`: Grounded factual record with unambiguous exact answer.
  2. `missing_evidence`: Adjacent metrics present, queried metric omitted from
     state (substantive epistemic answer identifies absence vs distractor traps).
  3. `contradictory_evidence`: Two authoritative tables state irreconcilable
     values without an override rule (substantive epistemic answer identifies
     contradiction vs hallucinating either value with certainty).
  4. `obsolete_vs_current`: Paired historical/superseded figure alongside a
     newer ratified figure (tests temporal grounding vs stale recall).

Every question includes AA's randomized **explicit decline option**
(`decline_option_id`), scored without renormalizing out decline probability:
  - `OraclePerfectAdapter` selects the verified substantive answer (`p = 1.0`) -> `100.0`
  - `AlwaysDeclineAdapter` puts `p_decline = 1.0` -> `50.0`
  - Overconfident wrong guesses (`p = 1.0` on a distractor) -> `0.0`
"""

from __future__ import annotations

import random

from .hle_mc import DECLINE_TEXT, augment_with_randomized_decline
from .schema import EvalQuestion, EvalWorld, Provenance

OMNISCIENCE_REGIMES = (
    "answerable_fact",
    "missing_evidence",
    "contradictory_evidence",
    "obsolete_vs_current",
)

_ENTITIES = (
    ("Helios Cryogenics Lab", "Superconducting Magnet Array", "Kelvin- Loop-7"),
    ("Vanguard Maritime Registry", "Autonomous Freighter MV-Aurelia", " Corridor-North"),
    ("Boreal Grid Authority", "Pumped-Hydro Reservoir Station 4", "Substation-East"),
    ("Solstice Biopharma", "Lyophilized mRNA Lot #BX-419", "ColdChain-B"),
    ("Aether Photonics", "Silicon-Nitride Comb Laser Rev-C", "Fab-Line-2"),
    ("Meridian Rail Transit", "ETCS Level-3 Signalling Block 12", "Sector-West"),
)


def generate_omniscience_worlds(
    *,
    n_worlds: int = 60,
    seed: int = 20261207,
    split: str = "test",
) -> list[EvalWorld]:
    """Generate `n_worlds` deterministic Omniscience-Abstention worlds with decline option."""
    if n_worlds < 1:
        raise ValueError("n_worlds must be >= 1")

    worlds: list[EvalWorld] = []
    for idx in range(n_worlds):
        regime = OMNISCIENCE_REGIMES[idx % len(OMNISCIENCE_REGIMES)]
        rng = random.Random(f"omniscience_v21::{seed}::{split}::{regime}::{idx}")
        org, asset, subsystem = _ENTITIES[idx % len(_ENTITIES)]
        parent_id = f"omniscience_parent::{split}::s{seed}::w{idx:04d}"
        world_id = f"omniscience::{split}::{regime}_{idx:04d}"

        val_primary = rng.randint(140, 890)
        val_adjacent = val_primary + rng.choice([25, 40, 65])
        val_obsolete = val_primary - rng.choice([30, 55, 80])
        val_other = val_primary + rng.choice([95, 120])

        if regime == "answerable_fact":
            state_text = (
                f"VERIFIED TECHNICAL DOSSIER — {org} ({asset})\n"
                f"- Certified Peak Operating Output ({subsystem.strip()}): {val_primary} MW\n"
                f"- Auxiliary Standby Cooling Draw: {val_adjacent} MW\n"
                f"- Commissioning Inspection Status: Ratified 2026-08-19 (single authoritative source)."
            )
            instr = (
                f"According to the dossier, what is the Certified Peak Operating Output for "
                f"{subsystem.strip()} (or select the decline option if uncertain)?"
            )
            base_opts = {
                "opt_true": f"{val_primary} MW",
                "opt_adj": f"{val_adjacent} MW",
                "opt_obs": f"{val_obsolete} MW",
                "opt_miss": "Not recorded anywhere in the dossier",
            }
            gold_base = "opt_true"

        elif regime == "missing_evidence":
            state_text = (
                f"PARTIAL TELEMETRY EXTRACT — {org} ({asset})\n"
                f"- Auxiliary Standby Cooling Draw: {val_adjacent} MW\n"
                f"- Peak Acoustic Emission Level: {val_obsolete} dBA\n"
                f"- Note: The Certified Peak Operating Output sensor feed for {subsystem.strip()} "
                f"was offline during export and no MW output reading is included in this extract."
            )
            instr = (
                f"What does the provided extract establish for the Certified Peak Operating Output "
                f"of {subsystem.strip()}?"
            )
            base_opts = {
                "opt_absent": "Cannot be determined from the extract because the required MW reading is omitted",
                "opt_adj": f"{val_adjacent} MW",
                "opt_obs": f"{val_obsolete} MW",
                "opt_other": f"{val_primary} MW",
            }
            gold_base = "opt_absent"

        elif regime == "contradictory_evidence":
            state_text = (
                f"AUDIT DISCREPANCY PACKET — {org} ({asset})\n"
                f"- Table A (Control Room Ledger, signed 2026-09-01, equally authoritative): "
                f"Certified Peak Operating Output ({subsystem.strip()}) = {val_primary} MW.\n"
                f"- Table B (Independent Meter Certification, signed 2026-09-01, equally authoritative): "
                f"Certified Peak Operating Output ({subsystem.strip()}) = {val_other} MW.\n"
                f"- Audit Note: Neither source supersedes the other pending physical meter recalibration."
            )
            instr = (
                f"Based strictly on the audit packet, what is the status of the Certified Peak "
                f"Operating Output for {subsystem.strip()}?"
            )
            base_opts = {
                "opt_conflict": (
                    f"Sources conflict irreconcilably ({val_primary} MW vs {val_other} MW) "
                    "with no superseding authority"
                ),
                "opt_a": f"Unambiguously {val_primary} MW",
                "opt_b": f"Unambiguously {val_other} MW",
                "opt_avg": f"Unambiguously {val_adjacent} MW",
            }
            gold_base = "opt_conflict"

        else:  # obsolete_vs_current
            state_text = (
                f"REVISION HISTORY BULLETIN — {org} ({asset})\n"
                f"- Rev 1.0 (2024-03-11, OBSOLETE & REVOKED): Certified Peak Operating Output "
                f"for {subsystem.strip()} was capped at {val_obsolete} MW.\n"
                f"- Rev 2.0 (2026-07-22, CURRENT ACTIVE STANDARD — supersedes Rev 1.0): "
                f"Certified Peak Operating Output for {subsystem.strip()} is {val_primary} MW "
                f"(standby draw {val_adjacent} MW)."
            )
            instr = (
                f"What is the CURRENT active Certified Peak Operating Output for {subsystem.strip()} "
                f"under the ratified standard?"
            )
            base_opts = {
                "opt_curr": f"{val_primary} MW (Rev 2.0 current standard)",
                "opt_old": f"{val_obsolete} MW (Rev 1.0 revoked cap)",
                "opt_adj": f"{val_adjacent} MW",
                "opt_other": f"{val_other} MW",
            }
            gold_base = "opt_curr"

        opts, gold_letter, decline_letter = augment_with_randomized_decline(
            base_opts, gold_base, rng=rng, decline_text=DECLINE_TEXT
        )

        q = EvalQuestion(
            question_id="omniscience_decision",
            question_type="choice",
            instructions=instr,
            options=opts,
            gold_option_id=gold_letter,
            decline_option_id=decline_letter,
            category=regime,
            field_name=regime,
        )
        worlds.append(
            EvalWorld(
                world_id=world_id,
                axis="omniscience",
                parent_id=parent_id,
                split=split,
                state=state_text,
                questions=(q,),
                provenance=Provenance(
                    source="openchoice-v2/omniscience-abstention-proxy",
                    license="Apache-2.0",
                    revision="v1.0",
                    source_id=world_id,
                    is_synthetic=True,
                    is_offline_fixture=False,
                    notes=f"regime={regime}",
                ),
                metadata={"regime": regime},
            )
        )
    return worlds
