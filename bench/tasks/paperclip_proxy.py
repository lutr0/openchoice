"""Deterministic, rights-clean generator of Paperclip-150 multi-question worlds.

Models the Artificial Analysis AA-Paperclip (30% weight) evaluation:
  - Default `n_documents = 150` balanced evenly across 3 document domains:
      1. `resume` (50 candidate dossiers / CV packets)
      2. `invoice` (50 multi-line enterprise invoices / procurement receipts)
      3. `ml_report` (50 technical / ML benchmark & systems reports)
  - Configurable document length from `1024` to `16384` tokens (`target_tokens`).
  - Exactly **15 questions per document** (`5` policy/rubric decisions + `10`
    exact fact extractions), including:
      * superseded draft / distractor figures,
      * unit & currency conversions (`kUSD` vs `USD`, `ms` vs `s`, `GiB` vs `MiB`, `months` vs `years`),
      * date amendments (initial filing date vs amended effective date),
      * intentionally omitted fields (`"Not stated in document"`),
      * late policy addendum / exception overrides near the end of the document.
  - Every generated world is verified at construction time by an **independent
    regex + rule solver (`verify_paperclip_world_with_solver`)** operating ONLY
    on the rendered `world.state` text to guarantee 100% unambiguous ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Sequence

from .schema import EvalQuestion, EvalWorld, Provenance

PAPERCLIP_DOMAINS = ("resume", "invoice", "ml_report")

_FILLER_CLAUSES: dict[str, tuple[str, ...]] = {
    "resume": (
        "Participated in cross-functional architecture reviews covering service reliability, "
        "incident retrospectives, schema evolution, and zero-downtime migration runbooks across "
        "regional deployment clusters without altering the authoritative employment timeline.",
        "Contributed internal mentoring sessions on deterministic testing, reproducible build "
        "pipelines, static type verification, and API contract governance for junior engineers.",
        "Maintained documentation indices, quarterly engineering readouts, on-call handoff logs, "
        "and vendor security questionnaires under standard corporate retention policies.",
    ),
    "invoice": (
        "Standard commercial terms apply to archival storage, telemetry retention, encrypted "
        "transit channels, and audit log replication across designated availability zones "
        "without modifying the authoritative fee schedule or amendment register.",
        "All ancillary shipping manifests, customs harmonised codes, carrier tracking receipts, "
        "and warehouse staging timestamps were archived in the buyer procurement portal.",
        "Routine reconciliation checks confirmed checksum integrity across purchase order "
        "headers, receiving dock acknowledgements, and automated clearinghouse metadata.",
    ),
    "ml_report": (
        "Auxiliary ablation logs recorded cosine learning-rate schedules, gradient norm clipping "
        "histograms, dataloader prefetch queue depths, and deterministic token packing across "
        "evaluation workers without modifying primary headline table figures.",
        "Hardware telemetry daemons sampled board power draw, HBM temperature margins, PCIe "
        "replay counters, and NVLink utilization intervals every five hundred milliseconds.",
        "Tokenization hygiene checks verified UTF-8 normalization, byte-fallback determinism, "
        "and special-control-token isolation prior to offline evaluation sweeps.",
    ),
}


@dataclass(frozen=True)
class SolvedPaperclipFacts:
    """Output of the independent text-only parser & policy rule solver."""

    answers_by_qid: dict[str, str]


def _pad_to_target_tokens(
    header: str,
    core_sections: list[str],
    late_exception_section: str,
    *,
    domain: str,
    target_tokens: int,
    rng: random.Random,
) -> str:
    """Pad middle background sections so late policy exceptions stay near the tail."""
    if target_tokens < 256:
        raise ValueError("target_tokens must be >= 256")
    # Standard English prose averages ~4 characters per subword token.
    target_chars = target_tokens * 4
    base_len = len(header) + sum(len(s) for s in core_sections) + len(late_exception_section) + 64
    filler_pool = _FILLER_CLAUSES[domain]
    filler_blocks: list[str] = []
    block_idx = 1
    current_len = base_len
    while current_len < target_chars:
        clause = filler_pool[(block_idx - 1 + rng.randint(0, len(filler_pool) - 1)) % len(filler_pool)]
        para = (
            f"[Supplemental Archive Note {block_idx:03d}] {clause} "
            f"(Reference tag: ARCH-{domain.upper()[:3]}-{block_idx:04d}; informational only.)"
        )
        filler_blocks.append(para)
        current_len += len(para) + 2
        block_idx += 1

    parts = [header, *core_sections]
    if filler_blocks:
        parts.append("## HISTORICAL & ARCHIVAL APPENDIX (INFORMATIONAL)\n" + "\n\n".join(filler_blocks))
    parts.append(late_exception_section)
    return "\n\n".join(parts)


def _build_worlds_for_doc(
    *,
    domain: str,
    doc_idx: int,
    split: str,
    seed: int,
    target_tokens: int,
) -> EvalWorld:
    rng = random.Random(f"paperclip_v21::{seed}::{split}::{domain}::{doc_idx}")
    parent_id = f"paperclip_parent::{split}::{domain}::s{seed}::d{doc_idx:04d}"
    world_id = f"paperclip::{split}::{domain}_{doc_idx:04d}"

    # Sample clean latent parameters shared across our structured document renderer
    primary_years = rng.choice([3, 5, 7, 9, 11])
    draft_years = primary_years - rng.choice([1, 2])  # distractor in early summary!
    extra_months = rng.choice([12, 24])  # unit conversion: months -> +1 or +2 years!
    total_years = primary_years + (extra_months // 12)

    initial_date = f"2025-0{rng.randint(1, 8)}-{rng.randint(10, 25):02d}"
    amended_date = f"2026-0{rng.randint(1, 9)}-{rng.randint(10, 27):02d}"

    base_units_k = rng.choice([40, 65, 90, 120, 150])  # e.g. $k or k-tokens or latency
    surcharge_units_k = rng.choice([10, 15, 25])
    discount_units_k = rng.choice([5, 10, 20])
    distractor_quote_k = base_units_k + 35  # superseded draft quote!
    net_amount_usd = (base_units_k + surcharge_units_k - discount_units_k) * 1000

    latency_seconds = rng.choice([0.15, 0.25, 0.40, 0.65])  # conflict: stated in seconds, asked in ms!
    latency_ms = int(round(latency_seconds * 1000))
    distractor_staging_ms = latency_ms + 150

    region = rng.choice(["US-West", "EU-Central", "AP-Northeast", "UK-South"])
    clearance_omitted = (doc_idx % 2) == 0
    clearance_level = "Not stated in document" if clearance_omitted else rng.choice(["Tier-2", "Tier-3"])
    score_pct = rng.choice([78, 84, 91, 96])
    late_waiver_granted = (doc_idx % 3) == 0
    sanctions_flag = (doc_idx % 5) == 0
    expedite_requested = (doc_idx % 2) == 1

    domain_titles = {
        "resume": "CANDIDATE DOSSIER & VERIFIED EMPLOYMENT PACKET",
        "invoice": "ENTERPRISE PROCUREMENT INVOICE & SETTLEMENT LEDGER",
        "ml_report": "TECHNICAL MODEL EVALUATION & DEPLOYMENT AUDIT REPORT",
    }

    header = (
        f"# {domain_titles[domain]}\n"
        f"Record-ID: DOC-{domain.upper()}-{doc_idx:04d} | Operating-Region: {region}\n"
        f"Initial-Filing-Date: {initial_date} (SUPERSEDED BY AMENDMENT)\n"
        f"Amended-Effective-Date: {amended_date} (AUTHORITATIVE)"
    )

    sec_distractor = (
        "## SECTION 1 — PRELIMINARY DRAFT SUMMARY (SUPERSEDED — DO NOT USE FOR FINAL TOTALS)\n"
        f"- Unverified Draft Experience/Tenure Estimate: {draft_years} years\n"
        f"- Preliminary Draft Cost/Budget Quote: ${distractor_quote_k},000 USD\n"
        f"- Non-Production Staging Latency Probe: {distractor_staging_ms} ms"
    )

    clearance_line = (
        "- Security/Compliance Tier: [FIELD OMITTED IN SOURCE SUBMISSION]"
        if clearance_omitted
        else f"- Security/Compliance Tier: {clearance_level}"
    )

    sec_facts = (
        "## SECTION 2 — AUTHORITATIVE VERIFIED METRICS & UNIT SCHEDULE\n"
        f"- Verified Core Tenure/Duration: {primary_years} years\n"
        f"- Verified Supplemental Assignment Duration: {extra_months} months (convert 12 months = 1 year and add to Core Tenure)\n"
        f"- Authoritative Base Schedule Amount: {base_units_k} kUSD (1 kUSD = $1,000 USD)\n"
        f"- Mandatory Integration Surcharge: {surcharge_units_k} kUSD\n"
        f"- Negotiated Volume Credit (subtract from sum): {discount_units_k} kUSD\n"
        f"- Production P95 Response Time: {latency_seconds:.2f} seconds (1 second = 1000 ms)\n"
        f"- Verified Quality Benchmark Score: {score_pct}%\n"
        f"{clearance_line}\n"
        f"- Expedited Processing Requested: {'YES' if expedite_requested else 'NO'}\n"
        f"- Restricted-Entity / Compliance Hold Flag: {'ACTIVE' if sanctions_flag else 'CLEAR'}"
    )

    late_exception = (
        "## SECTION 9 — LATE POLICY ADDENDUM & GOVERNANCE RULES (BINDING OVERRIDE)\n"
        "Rule P1 (Primary Approval): Approve iff Quality Benchmark Score >= 85% AND "
        "Restricted-Entity Flag is CLEAR, EXCEPT if Late Executive Waiver below is GRANTED "
        "while Restricted-Entity Flag is CLEAR, in which case Approve even when Quality Score < 85%.\n"
        "Rule P2 (Budget Authority): Net USD Total (= Base + Surcharge - Credit) <= $100,000 USD "
        "routes to `director_signoff`; Net USD Total > $100,000 USD routes to `vp_committee`.\n"
        "Rule P3 (SLA Compliance): Production P95 Response Time strictly <= 300 ms passes SLA (`yes`), "
        "otherwise fails SLA (`no`).\n"
        "Rule P4 (Seniority / Maturity Band): Combined Tenure (Core years + Supplemental months/12) "
        ">= 8 years qualifies for `principal_band`, 5–7 years for `senior_band`, <= 4 years for `mid_band`.\n"
        "Rule P5 (Expedite Eligibility): Eligible (`yes`) iff Expedited Processing Requested is YES "
        "AND Security/Compliance Tier is explicitly stated (NOT omitted) AND Restricted-Entity Flag is CLEAR.\n"
        f"- Late Executive Waiver Status: {'GRANTED' if late_waiver_granted else 'NONE'}"
    )

    full_text = _pad_to_target_tokens(
        header,
        [sec_distractor, sec_facts],
        late_exception,
        domain=domain,
        target_tokens=target_tokens,
        rng=rng,
    )

    # Compute ground-truth answers for all 15 questions (5 decisions + 10 facts)
    d1_approve = "yes" if ((not sanctions_flag) and (score_pct >= 85 or late_waiver_granted)) else "no"
    d2_routing = "director_signoff" if net_amount_usd <= 100_000 else "vp_committee"
    d3_sla = "yes" if latency_ms <= 300 else "no"
    d4_band = "principal_band" if total_years >= 8 else ("senior_band" if total_years >= 5 else "mid_band")
    d5_expedite = "yes" if (expedite_requested and (not clearance_omitted) and (not sanctions_flag)) else "no"

    def _shuffle_opts(opts: dict[str, str], tag: str) -> dict[str, str]:
        ks = list(opts.keys())
        sub_rng = random.Random(f"{world_id}::{tag}")
        sub_rng.shuffle(ks)
        return {k: opts[k] for k in ks}

    questions: list[EvalQuestion] = [
        # --- 5 Decisions ---
        EvalQuestion(
            question_id="d01_primary_approval",
            question_type="noul",
            instructions="Under Rule P1 (including any Late Executive Waiver in Section 9), is Primary Approval granted?",
            options={"no": "Do not grant primary approval.", "yes": "Grant primary approval."},
            gold_option_id=d1_approve,
            category="decision",
            field_name="d01_primary_approval",
        ),
        EvalQuestion(
            question_id="d02_budget_routing",
            question_type="choice",
            instructions="Under Rule P2, which approval authority owns the authoritative Net USD Total?",
            options=_shuffle_opts(
                {
                    "director_signoff": "Director Sign-Off (Net USD Total <= $100,000)",
                    "vp_committee": "VP Committee (Net USD Total > $100,000)",
                    "auto_approve": "Automatic Approval (no review required)",
                },
                "d02",
            ),
            gold_option_id=d2_routing,
            category="decision",
            field_name="d02_budget_routing",
        ),
        EvalQuestion(
            question_id="d03_sla_pass",
            question_type="noul",
            instructions="Under Rule P3, does the authoritative Production P95 Response Time pass the <= 300 ms SLA?",
            options={"no": "Fails the 300 ms SLA.", "yes": "Passes the 300 ms SLA."},
            gold_option_id=d3_sla,
            category="decision",
            field_name="d03_sla_pass",
        ),
        EvalQuestion(
            question_id="d04_maturity_band",
            question_type="choice",
            instructions="Under Rule P4, which band applies to the Combined Tenure (Core years + Supplemental months)?",
            options=_shuffle_opts(
                {
                    "mid_band": "Mid Band (<= 4 combined years)",
                    "senior_band": "Senior Band (5 to 7 combined years)",
                    "principal_band": "Principal Band (>= 8 combined years)",
                },
                "d04",
            ),
            gold_option_id=d4_band,
            category="decision",
            field_name="d04_maturity_band",
        ),
        EvalQuestion(
            question_id="d05_expedite_eligible",
            question_type="noul",
            instructions="Under Rule P5, is this record eligible for expedited processing?",
            options={"no": "Not eligible for expedited processing.", "yes": "Eligible for expedited processing."},
            gold_option_id=d5_expedite,
            category="decision",
            field_name="d05_expedite_eligible",
        ),
        # --- 10 Fact Extractions ---
        EvalQuestion(
            question_id="f01_effective_date",
            question_type="choice",
            instructions="What is the authoritative Amended-Effective-Date (ignoring superseded filing dates)?",
            options=_shuffle_opts(
                {
                    amended_date: amended_date,
                    initial_date: initial_date,
                    "2024-12-31": "2024-12-31",
                    "Not stated in document": "Not stated in document",
                },
                "f01",
            ),
            gold_option_id=amended_date,
            category="fact",
            field_name="f01_effective_date",
        ),
        EvalQuestion(
            question_id="f02_combined_years",
            question_type="choice",
            instructions="What is the exact Combined Verified Tenure in years (Core years + Supplemental months / 12)?",
            options=_shuffle_opts(
                {
                    str(total_years): f"{total_years} years",
                    str(primary_years): f"{primary_years} years",
                    str(draft_years): f"{draft_years} years",
                    str(total_years + 3): f"{total_years + 3} years",
                },
                "f02",
            ),
            gold_option_id=str(total_years),
            category="fact",
            field_name="f02_combined_years",
        ),
        EvalQuestion(
            question_id="f03_net_usd",
            question_type="choice",
            instructions="What is the authoritative Net USD Total (Base + Surcharge - Volume Credit, in USD)?",
            options=_shuffle_opts(
                {
                    str(net_amount_usd): f"${net_amount_usd:,} USD",
                    str(base_units_k * 1000): f"${base_units_k * 1000:,} USD",
                    str(distractor_quote_k * 1000): f"${distractor_quote_k * 1000:,} USD",
                    str((base_units_k + surcharge_units_k) * 1000): f"${(base_units_k + surcharge_units_k) * 1000:,} USD",
                },
                "f03",
            ),
            gold_option_id=str(net_amount_usd),
            category="fact",
            field_name="f03_net_usd",
        ),
        EvalQuestion(
            question_id="f04_prod_latency_ms",
            question_type="choice",
            instructions="What is the authoritative Production P95 Response Time expressed in milliseconds (ms)?",
            options=_shuffle_opts(
                {
                    f"{latency_ms}ms": f"{latency_ms} ms",
                    f"{distractor_staging_ms}ms": f"{distractor_staging_ms} ms",
                    f"{latency_ms // 10}ms": f"{latency_ms // 10} ms",
                    f"{latency_ms + 500}ms": f"{latency_ms + 500} ms",
                },
                "f04",
            ),
            gold_option_id=f"{latency_ms}ms",
            category="fact",
            field_name="f04_prod_latency_ms",
        ),
        EvalQuestion(
            question_id="f05_clearance_tier",
            question_type="choice",
            instructions="What is the recorded Security/Compliance Tier in Section 2?",
            options=_shuffle_opts(
                {
                    "Tier-1": "Tier-1",
                    "Tier-2": "Tier-2",
                    "Tier-3": "Tier-3",
                    "Not stated in document": "Not stated in document (omitted in source)",
                },
                "f05",
            ),
            gold_option_id=clearance_level,
            category="fact",
            field_name="f05_clearance_tier",
        ),
        EvalQuestion(
            question_id="f06_region",
            question_type="choice",
            instructions="Which Operating-Region is specified in the document header?",
            options=_shuffle_opts(
                {
                    "US-West": "US-West",
                    "EU-Central": "EU-Central",
                    "AP-Northeast": "AP-Northeast",
                    "UK-South": "UK-South",
                },
                "f06",
            ),
            gold_option_id=region,
            category="fact",
            field_name="f06_region",
        ),
        EvalQuestion(
            question_id="f07_quality_score",
            question_type="choice",
            instructions="What is the Verified Quality Benchmark Score in Section 2?",
            options=_shuffle_opts(
                {
                    f"{score_pct}%": f"{score_pct}%",
                    f"{score_pct - 7}%": f"{score_pct - 7}%",
                    f"{score_pct + 3}%": f"{score_pct + 3}%",
                    "85%": "85%" if score_pct != 85 else "80%",
                },
                "f07",
            ),
            gold_option_id=f"{score_pct}%",
            category="fact",
            field_name="f07_quality_score",
        ),
        EvalQuestion(
            question_id="f08_waiver_granted",
            question_type="noul",
            instructions="Was a Late Executive Waiver explicitly GRANTED in Section 9?",
            options={"no": "No executive waiver was granted (NONE).", "yes": "Executive waiver was GRANTED."},
            gold_option_id="yes" if late_waiver_granted else "no",
            category="fact",
            field_name="f08_waiver_granted",
        ),
        EvalQuestion(
            question_id="f09_sanctions_clear",
            question_type="noul",
            instructions="Is the Restricted-Entity / Compliance Hold Flag marked CLEAR?",
            options={"no": "Flag is ACTIVE (hold in effect).", "yes": "Flag is CLEAR."},
            gold_option_id="no" if sanctions_flag else "yes",
            category="fact",
            field_name="f09_sanctions_clear",
        ),
        EvalQuestion(
            question_id="f10_volume_credit_usd",
            question_type="choice",
            instructions="What is the Negotiated Volume Credit converted into USD?",
            options=_shuffle_opts(
                {
                    str(discount_units_k * 1000): f"${discount_units_k * 1000:,} USD",
                    str(surcharge_units_k * 1000): f"${surcharge_units_k * 1000:,} USD",
                    str((discount_units_k + 7) * 1000): f"${(discount_units_k + 7) * 1000:,} USD",
                    str((discount_units_k + 12) * 1000): f"${(discount_units_k + 12) * 1000:,} USD",
                }
                if discount_units_k != surcharge_units_k
                else {
                    str(discount_units_k * 1000): f"${discount_units_k * 1000:,} USD",
                    str((discount_units_k + 3) * 1000): f"${(discount_units_k + 3) * 1000:,} USD",
                    str((discount_units_k + 7) * 1000): f"${(discount_units_k + 7) * 1000:,} USD",
                    str((discount_units_k + 12) * 1000): f"${(discount_units_k + 12) * 1000:,} USD",
                },
                "f10",
            ),
            gold_option_id=str(discount_units_k * 1000),
            category="fact",
            field_name="f10_volume_credit_usd",
        ),
    ]

    world = EvalWorld(
        world_id=world_id,
        axis="paperclip",
        parent_id=parent_id,
        split=split,
        state=full_text,
        questions=tuple(questions),
        provenance=Provenance(
            source="openchoice-v2/paperclip-150-proxy",
            license="Apache-2.0",
            revision="v1.0",
            source_id=world_id,
            is_synthetic=True,
            is_offline_fixture=False,
            notes=f"domain={domain},target_tokens={target_tokens}",
        ),
        metadata={"domain": domain, "target_tokens": target_tokens},
    )
    verify_paperclip_world_with_solver(world)
    return world


def solve_paperclip_from_text(state_text: str) -> SolvedPaperclipFacts:
    """Independent regex + rule solver operating strictly on rendered `state_text`."""

    def _grab(pattern: str) -> str:
        m = re.search(pattern, state_text)
        if not m:
            raise ValueError(f"Independent solver failed to locate pattern: {pattern!r}")
        return m.group(1)

    region = _grab(r"Operating-Region:\s*([A-Za-z\-]+)")
    amended_date = _grab(r"Amended-Effective-Date:\s*(\d{4}-\d{2}-\d{2})\s*\(AUTHORITATIVE\)")
    core_years = int(_grab(r"Verified Core Tenure/Duration:\s*(\d+)\s*years"))
    supp_months = int(_grab(r"Verified Supplemental Assignment Duration:\s*(\d+)\s*months"))
    base_k = int(_grab(r"Authoritative Base Schedule Amount:\s*(\d+)\s*kUSD"))
    sur_k = int(_grab(r"Mandatory Integration Surcharge:\s*(\d+)\s*kUSD"))
    disc_k = int(_grab(r"Negotiated Volume Credit \(subtract from sum\):\s*(\d+)\s*kUSD"))
    lat_s = float(_grab(r"Production P95 Response Time:\s*([0-9]+\.[0-9]+)\s*seconds"))
    qual_pct = int(_grab(r"Verified Quality Benchmark Score:\s*(\d+)%"))
    tier_raw = _grab(r"Security/Compliance Tier:\s*([^\n]+)").strip()
    expedite_raw = _grab(r"Expedited Processing Requested:\s*(YES|NO)")
    hold_raw = _grab(r"Restricted-Entity / Compliance Hold Flag:\s*(ACTIVE|CLEAR)")
    waiver_raw = _grab(r"Late Executive Waiver Status:\s*(GRANTED|NONE)")

    combined_years = core_years + (supp_months // 12)
    net_usd = (base_k + sur_k - disc_k) * 1000
    lat_ms = int(round(lat_s * 1000))
    tier_omitted = "OMITTED" in tier_raw
    tier_ans = "Not stated in document" if tier_omitted else tier_raw
    hold_clear = hold_raw == "CLEAR"
    waiver_granted = waiver_raw == "GRANTED"
    expedite_yes = expedite_raw == "YES"

    answers = {
        "d01_primary_approval": "yes" if (hold_clear and (qual_pct >= 85 or waiver_granted)) else "no",
        "d02_budget_routing": "director_signoff" if net_usd <= 100_000 else "vp_committee",
        "d03_sla_pass": "yes" if lat_ms <= 300 else "no",
        "d04_maturity_band": (
            "principal_band"
            if combined_years >= 8
            else ("senior_band" if combined_years >= 5 else "mid_band")
        ),
        "d05_expedite_eligible": "yes" if (expedite_yes and (not tier_omitted) and hold_clear) else "no",
        "f01_effective_date": amended_date,
        "f02_combined_years": str(combined_years),
        "f03_net_usd": str(net_usd),
        "f04_prod_latency_ms": f"{lat_ms}ms",
        "f05_clearance_tier": tier_ans,
        "f06_region": region,
        "f07_quality_score": f"{qual_pct}%",
        "f08_waiver_granted": "yes" if waiver_granted else "no",
        "f09_sanctions_clear": "yes" if hold_clear else "no",
        "f10_volume_credit_usd": str(disc_k * 1000),
    }
    return SolvedPaperclipFacts(answers_by_qid=answers)


def verify_paperclip_world_with_solver(world: EvalWorld) -> None:
    """Assert 15/15 agreement between `EvalWorld` gold targets and independent text solver."""
    if len(world.questions) != 15:
        raise ValueError(f"{world.world_id}: expected 15 questions, got {len(world.questions)}")
    solved = solve_paperclip_from_text(world.state_text())
    for q in world.questions:
        expected = solved.answers_by_qid.get(q.question_id)
        if expected != q.gold_option_id:
            raise AssertionError(
                f"{world.world_id}::{q.question_id}: generator gold={q.gold_option_id!r} "
                f"disagrees with independent solver={expected!r}"
            )


def generate_paperclip_150(
    *,
    n_documents: int = 150,
    target_tokens: int = 2048,
    seed: int = 20261207,
    split: str = "test",
    domains: Sequence[str] = PAPERCLIP_DOMAINS,
) -> list[EvalWorld]:
    """Generate `n_documents` deterministic, solver-verified Paperclip worlds.

    When `n_documents == 150` and default `domains` are used, produces exactly
    50 `resume` + 50 `invoice` + 50 `ml_report` documents, each with 5 decisions
    + 10 fact extractions = 15 questions (2,250 questions total).
    """
    if n_documents < 1:
        raise ValueError("n_documents must be >= 1")
    if not (1024 <= target_tokens <= 16384):
        raise ValueError(f"target_tokens must be in [1024, 16384], got {target_tokens}")

    worlds: list[EvalWorld] = []
    per_domain_counters = {d: 0 for d in domains}
    for i in range(n_documents):
        domain = domains[i % len(domains)]
        d_idx = per_domain_counters[domain]
        per_domain_counters[domain] += 1
        worlds.append(
            _build_worlds_for_doc(
                domain=domain,
                doc_idx=d_idx,
                split=split,
                seed=seed,
                target_tokens=target_tokens,
            )
        )
    return worlds
