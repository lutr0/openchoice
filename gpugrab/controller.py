"""Sequential, single-flight GPU acquisition controller.

``plan`` (and every dry run) performs ZERO mutation: no state files, no
provider calls beyond building command lines.  ``submit`` provisions only
when the spec has ``dry_run: false`` AND the caller confirmed (``--yes``).

Tiers are tried strictly one at a time (Colab GPU preferences first, then
GCE Spot, then GCE Flex-Start when eligible); providers are never raced.
"""
from __future__ import annotations

import contextlib
import fcntl
import random
import shlex
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import lease as L
from .budget import BudgetGuard, SharedAccountError, cost_per_checkpointed_mtok
from .ckpt import CheckpointManager, HeartbeatMonitor
from .lease import LeaseManager
from .providers.base import (
    Allocation,
    AllocationRequest,
    AmbiguousTimeoutError,
    BudgetExceededError,
    CapacityUnavailableError,
    EntitlementError,
    GpuProvider,
    PreemptedError,
    ProviderError,
    ValidationError,
)
from .spec import COLAB_GPUS, GCE_MACHINES, JobSpec


class NoCapacityError(ProviderError):
    """Every eligible tier was exhausted without an allocation."""


class AlreadyRunningError(ProviderError):
    pass


@dataclass(frozen=True)
class Tier:
    provider: str
    tier: str
    rate: float  # CU/h for Colab, USD/h for GCE
    unit: str
    zone: str | None = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.tier}" + (f"@{self.zone}" if self.zone else "")


def backoff_delay(attempt: int, rng: random.Random) -> float:
    """Jittered exponential backoff, always within [30, 300] seconds."""
    lo = min(300.0, 30.0 * (2 ** attempt))
    hi = min(300.0, lo * 2)
    return max(30.0, min(300.0, rng.uniform(lo, hi)))


def default_providers(spec: JobSpec) -> dict[str, GpuProvider]:
    out: dict[str, GpuProvider] = {}
    for name in spec.eligible_providers():
        if name == "colab":
            from .providers.colab import ColabProvider
            out[name] = ColabProvider()
        else:
            from .providers.gce import GceProvider
            out[name] = GceProvider(spec.gcp_project, "SPOT" if name == "gce_spot" else "FLEX_START")
    return out


class Controller:
    def __init__(self, spec: JobSpec, state_dir: str | Path, providers: dict[str, GpuProvider] | None = None, *,
                 sleep=time.sleep, rng: random.Random | None = None, clock=time.time, log=print,
                 usage_poll_seconds: float = 300.0):
        self.spec = spec
        self.state_dir = Path(state_dir)
        self._providers = providers
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.clock = clock
        self.log = log
        self.usage_poll = usage_poll_seconds
        self.leases = LeaseManager(self.state_dir, clock=clock)
        self.guard = BudgetGuard.from_spec(spec)
        self.events: list[dict[str, Any]] = []

    @property
    def providers(self) -> dict[str, GpuProvider]:
        if self._providers is None:
            self._providers = default_providers(self.spec)
        return self._providers

    def _event(self, kind: str, **info: Any) -> None:
        rec = dict(kind=kind, ts=self.clock(), **info)
        self.events.append(rec)
        self.log(f"[gpugrab] {kind}: " + ", ".join(f"{k}={v}" for k, v in info.items()))

    # --------------------------------------------------------------- tiers
    def tiers(self) -> list[Tier]:
        spec = self.spec
        out: list[Tier] = []
        eligible = spec.eligible_providers()
        for p in eligible:
            if p == "colab":
                out += [Tier("colab", g.name, g.cu_per_hour, "CU") for g in spec.colab_tiers()]
            elif p == "gce_spot":
                out += [Tier(p, m, GCE_MACHINES[m].usd_per_hour_spot, "USD")
                        for m in spec.gce_machine_types if GCE_MACHINES[m] in spec.gce_tiers()]
            elif p == "gce_flex":
                out += [Tier(p, m, GCE_MACHINES[m].usd_per_hour_flex, "USD", z)
                        for m in spec.gce_machine_types if GCE_MACHINES[m] in spec.gce_tiers()
                        for z in spec.gce_zones]
        return out

    def _budget_for(self, tier: Tier):
        if tier.unit == "CU":
            return self.guard.plan_colab(tier.tier, tier.rate)
        return self.guard.plan_gce(tier.tier, tier.rate)

    # ---------------------------------------------------------------- plan
    def plan(self) -> dict[str, Any]:
        """Zero-mutation plan: exact commands and budget bounds."""
        spec = self.spec
        name = spec.session_name()
        rows = []
        for t in self.tiers():
            row: dict[str, Any] = {"provider": t.provider, "tier": t.tier, "zone": t.zone,
                                   f"est_{t.unit.lower()}_per_hour": t.rate}
            try:
                b = self._budget_for(t)
            except BudgetExceededError as exc:
                row.update(skipped=str(exc))
                rows.append(row)
                continue
            row.update(hours=round(b.hours, 3), projected_cu=round(b.projected_cu, 3),
                       projected_usd=round(b.projected_usd, 2), notes=b.notes)
            req = AllocationRequest(spec.job_id, spec.attempt_id, "<uuid4 persisted before create>", name,
                                    t.tier, b.hours, labels={"zone": t.zone} if t.zone else {})
            prov = self.providers.get(t.provider)
            if prov is not None:
                row["commands"] = [shlex.join(c) for c in prov.plan_commands(req, spec)]
                if hasattr(prov, "ephemeral_run_cmd"):
                    row["ephemeral_alternative"] = shlex.join(prov.ephemeral_run_cmd(req, spec))
            rows.append(row)
        ineligible = {p: spec.gce_gate_reason() for p in spec.allowed_providers
                      if p not in spec.eligible_providers()}
        skipped_gpus = [g for g in spec.gpu_preferences if g not in {x.name for x in spec.colab_tiers()}]
        return {
            "dry_run": True,
            "mutations": 0,
            "job_id": spec.job_id,
            "attempt_id": spec.attempt_id,
            "owned_resource_name": name,
            "owner_account": spec.owner_account,
            "eligible_providers": spec.eligible_providers(),
            "ineligible_providers": ineligible,
            "colab_gpus_filtered_out": {g: _why_filtered(spec, g) for g in skipped_gpus},
            "order": "sequential; one tier at a time; never raced",
            "bounds": {"max_cu": spec.max_cu, "max_usd": spec.max_usd, "max_hours": spec.max_hours,
                       "max_cu_per_hour": spec.max_cu_per_hour, "teardown_reserve_cu": spec.teardown_reserve_cu,
                       "min_vram_gib": spec.min_vram_gib, "min_ram_gib": spec.min_ram_gib,
                       "min_disk_gib": spec.min_disk_gib},
            "retry_policy": {"capacity_502_503_504": f"backoff 30..300s with jitter, <= {spec.capacity_retries_per_tier} "
                                                     "retries per tier",
                             "entitlement_400_412": "no retry; fail over to next tier immediately",
                             "read_timeout": "reconcile via lookup/`colab sessions` before any retry",
                             "preemption": f"resume from latest verified checkpoint, <= {spec.preemption_retries}x"},
            "tiers": rows,
            "to_provision": "set dry_run: false in the spec and run `gpugrab submit --spec FILE --yes`",
        }

    # -------------------------------------------------------------- submit
    @contextlib.contextmanager
    def _run_lock(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        fh = open(self.state_dir / f".run-{self.spec.job_id}.lock", "a+")
        try:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AlreadyRunningError(f"another controller is already driving {self.spec.job_id}") from exc
            yield
        finally:
            fh.close()

    def submit(self, confirm: bool = False) -> dict[str, Any]:
        if self.spec.dry_run or not confirm:
            plan = self.plan()
            plan["submitted"] = False
            plan["reason"] = ("spec.dry_run is true" if self.spec.dry_run else "submit requires --yes")
            return plan
        with self._run_lock():
            return self._submit()

    def _heartbeat_monitor(self) -> HeartbeatMonitor:
        return HeartbeatMonitor(self.state_dir / "heartbeats" / f"{self.spec.job_id}.json",
                                self.spec.heartbeat_stale_seconds, clock=self.clock)

    def _submit(self) -> dict[str, Any]:
        spec = self.spec
        others = [j for j in self.leases.active_jobs() if j.job_id != spec.job_id]
        if others:  # fail fast; begin_request re-checks under the lock
            o = others[0]
            raise L.LeaseBusyError(f"single-flight: job {o.job_id} holds {o.state} on {o.provider} "
                                   f"({o.provider_op_id}); cancel or clean it up first")
        st = self.leases.ensure_job(spec.job_id, spec.attempt_id, spec.spec_hash())
        if st.state == L.RELEASED and st.details.get("completed"):
            self._event("already_completed", job=spec.job_id)
            return {"submitted": False, "status": "already completed", "state": st.to_dict()}
        adopted = self._reconcile_existing() if st.active else None
        st = self.leases.get(spec.job_id)
        if st.state == L.RELEASED:
            st = self.leases.transition(spec.job_id, st.fence, L.PLANNED, "new attempt")
        tiers = self.tiers()
        preemptions = 0
        while True:
            if adopted is not None:
                tier, alloc = adopted
                adopted = None
            else:
                tier, alloc = self._acquire(tiers)
            try:
                result = self._validate_and_train(tier, alloc)
            except ValidationError as exc:
                self._event("validation_failed", tier=tier.label, error=str(exc))
                tiers = [t for t in tiers if t != tier]
                self._new_attempt("validation failed")
                continue
            except PreemptedError as exc:
                preemptions += 1
                self._event("preempted", tier=tier.label, count=preemptions, error=str(exc))
                if preemptions > spec.preemption_retries:
                    st = self.leases.get(spec.job_id)
                    if st.state == L.RELEASED:
                        st = self.leases.transition(spec.job_id, st.fence, L.PLANNED, "preemption budget")
                    raise
                self._new_attempt("resume after preemption")
                continue
            return result

    def _new_attempt(self, reason: str) -> None:
        st = self.leases.get(self.spec.job_id)
        if st.state != L.RELEASED:
            raise L.LeaseError(f"cannot start a new attempt while {st.state}")
        self.leases.transition(self.spec.job_id, st.fence, L.PLANNED, reason)

    def _provider_for(self, st: L.JobState) -> GpuProvider:
        return self.providers[st.provider or ""]

    def _tier_for(self, st: L.JobState) -> Tier:
        for t in self.tiers():
            if t.provider == st.provider and t.tier == st.accelerator:
                return t
        unit = "CU" if st.provider == "colab" else "USD"
        rate = COLAB_GPUS[st.accelerator].cu_per_hour if st.accelerator in COLAB_GPUS else 0.0
        return Tier(st.provider or "", st.accelerator or "", rate, unit)

    def _reconcile_existing(self) -> tuple[Tier, Allocation] | None:
        """Crash recovery / duplicate submit: reconcile durable state with the
        provider via ``lookup`` only — never create."""
        st = self.leases.get(self.spec.job_id)
        hb = self._heartbeat_monitor()
        if st.state in (L.TRAINING, L.VALIDATED) and not hb.is_stale():
            raise AlreadyRunningError(f"{st.job_id} is {st.state} with a fresh heartbeat")
        prov = self._provider_for(st)
        name = st.provider_op_id or ""
        found = prov.lookup(name) if name else None
        self._event("reconcile", state=st.state, resource=name, exists=bool(found and found.exists))
        if found and found.exists and st.state in (L.REQUESTED, L.ALLOCATED, L.VALIDATED, L.TRAINING):
            if st.state == L.REQUESTED:
                st = self.leases.transition(st.job_id, st.fence, L.ALLOCATED, "adopted after crash/duplicate submit")
            elif st.state in (L.VALIDATED, L.TRAINING):
                # Re-validate and resume from the latest verified checkpoint.
                st = self.leases.transition(st.job_id, st.fence, L.EXPIRED, "stale controller; re-adopting")
                ok = prov.release_and_verify(name)
                if not ok:
                    raise ProviderError(f"could not verify release of {name}; run `gpugrab cleanup`")
                st = self.leases.transition(st.job_id, st.fence, L.RELEASED, "released stale runtime")
                return None
            tier = self._tier_for(st)
            alloc = Allocation(prov.name, name, st.accelerator or "", name,
                               {"adopted": True, "attempt_id": st.attempt_id,
                                "hours": st.details.get("hours", self.spec.max_hours)})
            return tier, alloc
        # Not found (or holding states): make sure nothing bills, then release.
        if found and found.exists:
            if not prov.release_and_verify(name):
                raise ProviderError(f"could not verify release of {name}; run `gpugrab cleanup`")
        if st.state == L.REQUESTED:
            self.leases.transition(st.job_id, st.fence, L.PLANNED, "reconciled: nothing allocated")
        else:
            if st.state not in (L.FAILED, L.CANCELLED, L.EXPIRED):
                to = L.EXPIRED if st.state in (L.ALLOCATED, L.VALIDATED, L.TRAINING) else L.CANCELLED
                st = self.leases.transition(st.job_id, st.fence, to, "reconciled: runtime gone")
            self.leases.transition(st.job_id, st.fence, L.RELEASED, "reconciled: verified absent")
        return None

    def _preflight(self, prov: GpuProvider, tier: Tier, name: str) -> float:
        """Returns the budgeted hours for this tier or raises."""
        if tier.unit == "CU":
            usage = prov.usage()
            sessions = prov.sessions() if hasattr(prov, "sessions") else []
            plan = self.guard.preflight_colab(usage, sessions, {name}, tier.tier, tier.rate)
            spent = float(self.leases.get(self.spec.job_id).details.get("spent_cu", 0.0))
            left = self.spec.max_cu - spent - self.spec.teardown_reserve_cu
            if left <= 0:
                raise BudgetExceededError(f"job already spent {spent:.2f} CU of max_cu {self.spec.max_cu}")
            return min(plan.hours, left / tier.rate if tier.rate > 0 else plan.hours)
        plan = self.guard.plan_gce(tier.tier, tier.rate)
        spent = float(self.leases.get(self.spec.job_id).details.get("spent_usd", 0.0))
        left = self.spec.max_usd - spent
        if left <= 0:
            raise BudgetExceededError(f"job already spent ${spent:.2f} of max_usd {self.spec.max_usd}")
        return min(plan.hours, left / tier.rate if tier.rate > 0 else plan.hours)

    def _acquire(self, tiers: list[Tier]) -> tuple[Tier, Allocation]:
        spec = self.spec
        failures: list[str] = []
        for tier in tiers:
            prov = self.providers[tier.provider]
            for attempt in range(spec.capacity_retries_per_tier + 1):
                st = self.leases.get(spec.job_id)
                name = spec.session_name(st.attempt_id)
                try:
                    hours = self._preflight(prov, tier, name)
                except SharedAccountError:
                    raise
                except BudgetExceededError as exc:
                    failures.append(f"{tier.label}: budget: {exc}")
                    self._event("tier_skipped_budget", tier=tier.label, error=str(exc))
                    break
                lease = self.leases.begin_request(spec.job_id, prov.name, name, tier.tier)
                req = AllocationRequest(spec.job_id, st.attempt_id, lease.request_id, name, tier.tier, hours,
                                        labels={"zone": tier.zone} if tier.zone else {})
                self._event("create", tier=tier.label, resource=name, request_id=lease.request_id,
                            attempt=attempt)
                try:
                    alloc = prov.create(req, spec)
                except CapacityUnavailableError as exc:
                    adopted = self._after_failed_create(prov, lease, name, tier, hours, f"capacity: {exc}")
                    if adopted:
                        return adopted
                    failures.append(f"{tier.label}: capacity")
                    if attempt < spec.capacity_retries_per_tier:
                        delay = backoff_delay(attempt, self.rng)
                        self._event("backoff", tier=tier.label, seconds=round(delay, 1))
                        self.sleep(delay)
                        continue
                    break
                except EntitlementError as exc:
                    # 400 / 412: never retry in a loop; fail over immediately.
                    adopted = self._after_failed_create(prov, lease, name, tier, hours,
                                                        f"{type(exc).__name__}: {exc}")
                    if adopted:
                        return adopted
                    failures.append(f"{tier.label}: {type(exc).__name__}")
                    self._event("failover", tier=tier.label, error=type(exc).__name__)
                    break
                except AmbiguousTimeoutError as exc:
                    # The allocation may exist and bill: reconcile BEFORE retrying.
                    adopted = self._after_failed_create(prov, lease, name, tier, hours, f"ambiguous timeout: {exc}")
                    if adopted:
                        return adopted
                    failures.append(f"{tier.label}: timeout")
                    if attempt < spec.capacity_retries_per_tier:
                        self.sleep(backoff_delay(attempt, self.rng))
                        continue
                    break
                self.leases.transition(spec.job_id, lease.fence, L.ALLOCATED, "allocated",
                                       provider_op_id=alloc.op_id, details={"hours": hours})
                alloc.details.update(attempt_id=st.attempt_id, hours=hours)
                self._event("allocated", tier=tier.label, resource=alloc.resource_name)
                return tier, alloc
        # Every failed create was reconciled back to PLANNED: nothing bills.
        raise NoCapacityError("no eligible tier produced an allocation: " + "; ".join(failures))

    def _after_failed_create(self, prov, lease, name, tier, hours, reason):
        found = prov.lookup(name)
        if found.exists:
            self._event("orphan_adopted", tier=tier.label, resource=name, reason=reason)
            self.leases.transition(self.spec.job_id, lease.fence, L.ALLOCATED, f"adopted after {reason}",
                                   details={"hours": hours, "orphan_adopted": True})
            st = self.leases.get(self.spec.job_id)
            return tier, Allocation(prov.name, name, tier.tier, name,
                                    {"adopted": True, "attempt_id": st.attempt_id, "hours": hours})
        self.leases.transition(self.spec.job_id, lease.fence, L.PLANNED, f"{reason}; verified absent")
        return None

    def _validate_and_train(self, tier: Tier, alloc: Allocation) -> dict[str, Any]:
        spec = self.spec
        prov = self.providers[tier.provider]
        st = self.leases.get(spec.job_id)
        fence = st.fence
        released = False
        started = self.clock()
        spent = {"cu": 0.0, "usd": 0.0}
        prior_cu = float(st.details.get("spent_cu", 0.0))
        prior_usd = float(st.details.get("spent_usd", 0.0))
        stop_reason: list[str] = []
        hb = self._heartbeat_monitor()
        last_poll = [0.0, tier.rate]

        def heartbeat(info: dict[str, Any]) -> bool:
            hb.beat(**{k: v for k, v in info.items() if isinstance(v, (int, float, str))})
            elapsed_h = (self.clock() - started) / 3600
            if tier.unit == "CU":
                if "spent_cu" in info:
                    spent["cu"] = float(info["spent_cu"])
                    rate = float(info.get("rate_cu_per_hour", tier.rate))
                elif hasattr(prov, "usage") and self.clock() - last_poll[0] >= self.usage_poll \
                        and self.guard.start_balance is not None:
                    u = prov.usage()
                    last_poll[:] = [self.clock(), u.rate_cu_per_hour or tier.rate]
                    spent["cu"] = self.guard.spent_from_balance(u.balance_cu)
                    rate = last_poll[1]
                else:
                    rate = last_poll[1]
                    spent["cu"] = max(spent["cu"], rate * elapsed_h)
                d = self.guard.live_check(spent_cu=prior_cu + spent["cu"], rate_cu_per_hour=rate,
                                          elapsed_hours=elapsed_h,
                                          next_checkpoint_hours=spec.checkpoint_every_seconds / 3600)
            else:
                spent["usd"] = tier.rate * elapsed_h
                d = self.guard.live_check_usd(spent_usd=prior_usd + spent["usd"], usd_per_hour=tier.rate,
                                              elapsed_hours=elapsed_h,
                                              next_checkpoint_hours=spec.checkpoint_every_seconds / 3600)
            if not d.ok:
                stop_reason.append(d.reason)
                self._event("budget_stop", reason=d.reason)
            return d.ok

        def record_spend(**extra):
            return {"spent_cu": prior_cu + spent["cu"], "spent_usd": prior_usd + spent["usd"], **extra}

        try:
            facts = prov.validate_runtime(alloc, spec)
            short = facts.shortfalls(spec.min_vram_gib, spec.min_ram_gib, spec.min_disk_gib)
            if short:
                raise ValidationError(f"{alloc.resource_name} ({facts.gpu_name}): " + "; ".join(short))
            self.leases.transition(spec.job_id, fence, L.VALIDATED, f"{facts.gpu_name} ok",
                                   details={"facts": asdict(facts)})
            self.leases.transition(spec.job_id, fence, L.TRAINING, "training")
            self._event("training", tier=tier.label, gpu=facts.gpu_name)
            result = prov.run(alloc, spec, heartbeat)
            if result.exit_code != 0:
                raise ProviderError(f"training exited with code {result.exit_code}")
            ckpt = self._verify_checkpoint()
            details = record_spend(receipt=result.receipt, last_step=result.last_step,
                                   checkpointed_tokens=result.checkpointed_tokens, checkpoint=ckpt,
                                   stop_reason=stop_reason[0] if stop_reason else None)
            self.leases.transition(spec.job_id, fence, L.COMMITTED, "checkpoint committed", details=details)
            released = prov.release_and_verify(alloc.resource_name)
            if not released:
                raise ProviderError(f"release of {alloc.resource_name} not verified")
            completed = not stop_reason
            st = self.leases.transition(spec.job_id, fence, L.RELEASED, "released and verified absent",
                                        details={"completed": completed})
            cost = prior_cu + spent["cu"] if tier.unit == "CU" else prior_usd + spent["usd"]
            out = {"submitted": True, "status": "completed" if completed else "stopped_by_budget",
                   "tier": tier.label, "state": st.to_dict(), "receipt": result.receipt,
                   "checkpointed_tokens": result.checkpointed_tokens,
                   f"cost_{tier.unit.lower()}": round(cost, 4),
                   f"{tier.unit.lower()}_per_checkpointed_mtok": cost_per_checkpointed_mtok(
                       cost, result.checkpointed_tokens)}
            self._event("done", **{k: v for k, v in out.items() if k in ("status", "tier", "checkpointed_tokens")})
            return out
        except (Exception, KeyboardInterrupt, SystemExit) as exc:
            st = self.leases.get(spec.job_id)
            if isinstance(exc, PreemptedError):
                to = L.EXPIRED
            elif isinstance(exc, (KeyboardInterrupt, SystemExit)):
                to = L.CANCELLED
            else:
                to = L.FAILED
            if st.state not in (L.FAILED, L.CANCELLED, L.EXPIRED, L.RELEASED):
                if to == L.EXPIRED and st.state == L.COMMITTED:
                    to = L.FAILED
                st = self.leases.transition(spec.job_id, fence, to, f"{type(exc).__name__}: {exc}",
                                            error=str(exc), details=record_spend())
            if st.state != L.RELEASED:
                released = released or prov.release_and_verify(alloc.resource_name)
                if released:
                    self.leases.transition(spec.job_id, fence, L.RELEASED, "released after error; verified absent")
                else:
                    self._event("release_unverified", resource=alloc.resource_name)
            raise

    def _verify_checkpoint(self) -> dict[str, Any] | None:
        uri = self.spec.checkpoint_uri
        local = uri[7:] if uri.startswith("file://") else uri
        if uri.startswith("gs://") or not Path(local).exists():
            return None  # remote store: the runtime's hash-verified receipt is authoritative
        rec = CheckpointManager(local).latest_verified()
        if rec is None:
            raise ProviderError(f"no verified checkpoint under {local}")
        return {"name": rec.name, "step": rec.step, "tokens": rec.tokens, "tree_sha256": rec.tree_sha256}

    # ------------------------------------------------------- status/cancel
    def status(self) -> dict[str, Any]:
        st = self.leases.get(self.spec.job_id)
        if st is None:
            return {"job_id": self.spec.job_id, "state": None}
        out: dict[str, Any] = {"job_id": st.job_id, "state": st.state, "provider": st.provider,
                               "resource": st.provider_op_id, "request_id": st.request_id,
                               "attempt_id": st.attempt_id, "details": st.details, "error": st.error}
        hb = self._heartbeat_monitor()
        out["heartbeat"] = hb.last()
        if st.active and st.provider_op_id and st.provider in self.providers:
            stale = hb.is_stale()
            out["heartbeat_stale"] = stale
            # Read-only reconciliation; status never creates or deletes.
            found = self._provider_for(st).lookup(st.provider_op_id)
            out["live"] = {"exists": found.exists, "state": found.state, "tier": found.tier}
        return out

    def cancel(self, confirm: bool = False) -> dict[str, Any]:
        st = self.leases.get(self.spec.job_id)
        if st is None or not st.active:
            return {"cancelled": False, "reason": "no active allocation", "state": st.state if st else None}
        if not confirm:
            return {"cancelled": False, "dry_run": True, "would_release": st.provider_op_id, "state": st.state}
        prov = self._provider_for(st)
        if st.state not in (L.FAILED, L.CANCELLED, L.EXPIRED):
            if st.state == L.REQUESTED or L.CANCELLED in L.TRANSITIONS[st.state]:
                st = self.leases.transition(st.job_id, st.fence, L.CANCELLED, "user cancel")
        ok = prov.release_and_verify(st.provider_op_id) if st.provider_op_id else True
        if ok:
            st = self.leases.transition(st.job_id, st.fence, L.RELEASED, "cancelled; verified absent")
        return {"cancelled": ok, "state": st.state, "resource": st.provider_op_id}

    def cleanup(self, confirm: bool = False, all_jobs: bool = False) -> dict[str, Any]:
        """Release resources carrying this grabber's ownership marker (owned
        session-name prefix for Colab, ``grabber=openchoice`` labels for GCE),
        scoped to this job unless ``all_jobs``.  Unowned sessions are never
        touched."""
        job = None if all_jobs else self.spec.job_id
        found: dict[str, list[str]] = {}
        for name, prov in self.providers.items():
            try:
                found[name] = prov.cleanup(job, execute=confirm)
            except ProviderError as exc:
                found[name] = [f"error: {exc}"]
        if confirm:
            st = self.leases.get(self.spec.job_id)
            if st is not None and st.active and st.provider in self.providers \
                    and st.provider_op_id and not self._provider_for(st).lookup(st.provider_op_id).exists:
                if st.state not in (L.FAILED, L.CANCELLED, L.EXPIRED):
                    allowed = L.TRANSITIONS[st.state]
                    to = L.CANCELLED if L.CANCELLED in allowed else L.FAILED
                    st = self.leases.transition(st.job_id, st.fence, to, "cleanup")
                self.leases.transition(st.job_id, st.fence, L.RELEASED, "cleanup verified absent")
        return {"dry_run": not confirm, "scope": job or "all gpugrab-owned", "resources": found}

    def auth_check(self) -> dict[str, Any]:
        return {name: prov.auth_check() for name, prov in self.providers.items()}


def _why_filtered(spec: JobSpec, gpu: str) -> str:
    g = COLAB_GPUS.get(gpu)
    if g is None:
        return "unknown"
    if g.vram_gib < spec.min_vram_gib:
        return f"vram {g.vram_gib} < min_vram_gib {spec.min_vram_gib}"
    if g.ram_gib < spec.min_ram_gib:
        return f"ram {g.ram_gib} < min_ram_gib {spec.min_ram_gib}"
    if spec.max_cu_per_hour > 0 and g.cu_per_hour > spec.max_cu_per_hour:
        return f"~{g.cu_per_hour} CU/h > max_cu_per_hour {spec.max_cu_per_hour}"
    return "filtered"

