"""Live Colab compute-unit / cash budget and rate guard.

``colab usage`` (google-colab-cli) prints exactly::

    Current balance: 93.41 compute units
    Usage rate: 4.82/hr
    Active assignments: 1

and ``colab sessions`` prints one line per server-side assignment::

    [name] endpoint | Hardware: L4 | Shape: STANDARD | Variant: GPU

with ``[?]`` for assignments that have no local session state (orphans or
sessions created elsewhere, e.g. in the browser).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .providers.base import BudgetExceededError


class SharedAccountError(BudgetExceededError):
    """Unrelated Colab sessions make CU accounting ambiguous."""


@dataclass(frozen=True)
class ColabUsage:
    balance_cu: float
    rate_cu_per_hour: float
    active_assignments: int


@dataclass(frozen=True)
class ColabSession:
    name: str
    endpoint: str
    hardware: str = ""
    shape: str = ""
    variant: str = ""
    status: str = ""


_BAL = re.compile(r"Current balance:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*compute units", re.I)
_RATE = re.compile(r"Usage rate:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.I)
_ASSIGN = re.compile(r"Active assignments:\s*([0-9]+)", re.I)
_SESSION = re.compile(r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)(?P<rest>.*)$")


def parse_colab_usage(text: str) -> ColabUsage:
    bal, rate, assign = _BAL.search(text), _RATE.search(text), _ASSIGN.search(text)
    if not (bal and rate and assign):
        if "authorize" in text.lower() or "authorization code" in text.lower():
            raise ValueError("colab CLI is not authenticated; run `colab usage` interactively once")
        raise ValueError(f"unrecognized `colab usage` output: {text.strip()[:200]!r}")
    usage = ColabUsage(float(bal.group(1)), float(rate.group(1)), int(assign.group(1)))
    if not (math.isfinite(usage.balance_cu) and math.isfinite(usage.rate_cu_per_hour)) or usage.rate_cu_per_hour < 0:
        raise ValueError(f"nonsensical colab usage values: {usage}")
    return usage


def parse_colab_sessions(text: str) -> list[ColabSession]:
    out = []
    for line in text.splitlines():
        m = _SESSION.match(line.strip())
        if not m or "Hardware:" not in m.group("rest"):
            continue  # e.g. "[colab] No active sessions found on server."
        fields = {}
        for part in m.group("rest").split("|"):
            if ":" in part:
                k, v = part.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        out.append(ColabSession(m.group("name"), m.group("endpoint"), fields.get("hardware", ""),
                                fields.get("shape", ""), fields.get("variant", ""), fields.get("status", "")))
    return out


@dataclass
class BudgetPlan:
    provider: str
    tier: str
    hours: float
    rate: float
    projected_cu: float = 0.0
    projected_usd: float = 0.0
    reserve_cu: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class LiveDecision:
    ok: bool
    spent_cu: float
    remaining_cu: float
    hours_left: float
    reason: str = ""


class BudgetGuard:
    def __init__(self, max_cu: float, max_usd: float, max_hours: float, *,
                 max_cu_per_hour: float = 0.0, teardown_reserve_cu: float = 2.0,
                 allow_shared_account: bool = False):
        self.max_cu = max_cu
        self.max_usd = max_usd
        self.max_hours = max_hours
        self.max_cu_per_hour = max_cu_per_hour
        self.reserve = teardown_reserve_cu
        self.allow_shared = allow_shared_account
        self.start_balance: float | None = None

    @classmethod
    def from_spec(cls, spec) -> "BudgetGuard":
        return cls(spec.max_cu, spec.max_usd, spec.max_hours, max_cu_per_hour=spec.max_cu_per_hour,
                   teardown_reserve_cu=spec.teardown_reserve_cu, allow_shared_account=spec.allow_shared_account)

    # ------------------------------------------------------------ planning
    def plan_colab(self, tier: str, rate: float) -> BudgetPlan:
        """Projection with the worst-case rate over the full ``max_hours``."""
        p = BudgetPlan("colab", tier, self.max_hours, rate, reserve_cu=self.reserve)
        p.projected_cu = rate * self.max_hours + self.reserve
        if self.max_cu_per_hour > 0 and rate > self.max_cu_per_hour:
            raise BudgetExceededError(f"{tier}: {rate:.2f} CU/h exceeds max_cu_per_hour {self.max_cu_per_hour:.2f}")
        if p.projected_cu > self.max_cu:
            # Not fatal: the runtime is capped to what max_cu affords.
            affordable = (self.max_cu - self.reserve) / rate if rate > 0 else self.max_hours
            if affordable <= 0:
                raise BudgetExceededError(f"{tier}: max_cu {self.max_cu} leaves nothing after reserve")
            p.hours = min(self.max_hours, affordable)
            p.projected_cu = rate * p.hours + self.reserve
            p.notes.append(f"runtime capped to {p.hours:.2f}h by max_cu={self.max_cu}")
        return p

    def plan_gce(self, tier: str, usd_per_hour: float) -> BudgetPlan:
        p = BudgetPlan("gce", tier, self.max_hours, usd_per_hour)
        p.projected_usd = usd_per_hour * self.max_hours
        if not self.max_usd > 0:
            raise BudgetExceededError("cash billing disabled (max_usd = 0)")
        if p.projected_usd > self.max_usd:
            hours = self.max_usd / usd_per_hour
            if hours < 0.25:
                raise BudgetExceededError(f"{tier}: max_usd {self.max_usd} buys < 15 min at ${usd_per_hour}/h")
            p.hours = min(self.max_hours, hours)
            p.projected_usd = usd_per_hour * p.hours
            p.notes.append(f"max-run-duration capped to {p.hours:.2f}h by max_usd={self.max_usd}")
        return p

    # ------------------------------------------------------------ preflight
    def preflight_colab(self, usage: ColabUsage, sessions: list[ColabSession], owned_names: set[str],
                        tier: str, est_rate: float) -> BudgetPlan:
        unrelated = [s for s in sessions if s.name not in owned_names]
        ambiguous = unrelated or usage.active_assignments > len(sessions) or (
            usage.rate_cu_per_hour > 0 and not sessions)
        if ambiguous and not self.allow_shared:
            names = ", ".join(f"[{s.name}] {s.hardware}" for s in unrelated) or "server-side assignments"
            raise SharedAccountError(
                f"account has {usage.active_assignments} active assignment(s) burning "
                f"{usage.rate_cu_per_hour:.2f} CU/h not owned by this job ({names}); "
                "stop them or set allow_shared_account=true to accept ambiguous accounting")
        plan = self.plan_colab(tier, est_rate)
        spendable = usage.balance_cu - self.reserve
        if spendable <= 0:
            raise BudgetExceededError(f"Colab balance {usage.balance_cu:.2f} CU <= teardown reserve {self.reserve}")
        if plan.projected_cu > usage.balance_cu:
            hours = spendable / est_rate if est_rate > 0 else plan.hours
            if hours < 0.25:
                raise BudgetExceededError(f"Colab balance {usage.balance_cu:.2f} CU affords < 15 min of {tier}")
            plan.hours = min(plan.hours, hours)
            plan.projected_cu = est_rate * plan.hours + self.reserve
            plan.notes.append(f"runtime capped to {plan.hours:.2f}h by balance {usage.balance_cu:.2f} CU")
        self.start_balance = usage.balance_cu
        return plan

    # ----------------------------------------------------------------- live
    def live_check(self, *, spent_cu: float, rate_cu_per_hour: float, elapsed_hours: float,
                   next_checkpoint_hours: float = 5 / 60) -> LiveDecision:
        """Stop *before* the cap: keep the teardown reserve plus enough
        budget to reach the next checkpoint at the current burn rate."""
        remaining = self.max_cu - spent_cu - self.reserve
        hours_left = remaining / rate_cu_per_hour if rate_cu_per_hour > 0 else math.inf
        hours_left = min(hours_left, self.max_hours - elapsed_hours)
        if self.max_cu_per_hour > 0 and rate_cu_per_hour > self.max_cu_per_hour * 1.05:
            return LiveDecision(False, spent_cu, remaining, hours_left,
                                f"burn rate {rate_cu_per_hour:.2f} CU/h above cap {self.max_cu_per_hour:.2f}")
        if remaining - rate_cu_per_hour * next_checkpoint_hours <= 0:
            return LiveDecision(False, spent_cu, remaining, hours_left,
                                f"CU cap: spent {spent_cu:.2f} + reserve {self.reserve} + next checkpoint "
                                f"would exceed max_cu {self.max_cu}")
        if hours_left <= next_checkpoint_hours:
            return LiveDecision(False, spent_cu, remaining, hours_left, "max_hours reached")
        return LiveDecision(True, spent_cu, remaining, hours_left)

    def live_check_usd(self, *, spent_usd: float, usd_per_hour: float, elapsed_hours: float,
                       next_checkpoint_hours: float = 5 / 60) -> LiveDecision:
        remaining = self.max_usd - spent_usd
        hours_left = min(remaining / usd_per_hour if usd_per_hour > 0 else math.inf,
                         self.max_hours - elapsed_hours)
        if not self.max_usd > 0:
            return LiveDecision(False, 0.0, remaining, 0.0, "cash billing disabled (max_usd = 0)")
        if remaining - usd_per_hour * next_checkpoint_hours <= 0:
            return LiveDecision(False, 0.0, remaining, hours_left,
                                f"USD cap: spent ${spent_usd:.2f} + next checkpoint would exceed ${self.max_usd}")
        if hours_left <= next_checkpoint_hours:
            return LiveDecision(False, 0.0, remaining, hours_left, "max_hours reached")
        return LiveDecision(True, 0.0, remaining, hours_left)

    def spent_from_balance(self, current_balance: float) -> float:
        if self.start_balance is None:
            raise ValueError("preflight_colab must run first to record the starting balance")
        return max(0.0, self.start_balance - current_balance)


def cost_per_checkpointed_mtok(cost: float, checkpointed_tokens: int) -> float:
    """Cost (CU or USD) per million tokens that made it into a verified,
    committed checkpoint.  Tokens trained after the last checkpoint are waste
    and deliberately excluded."""
    if checkpointed_tokens <= 0:
        return math.inf
    return cost / (checkpointed_tokens / 1e6)
