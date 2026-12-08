"""Deterministic fault-injecting provider for tests and rehearsals.

Scripted create outcomes (consumed one per ``create`` call, per tier, falling
back to the ``"*"`` script):

* ``"ok"``                 allocate normally
* ``"503"``                ``CapacityUnavailableError`` (nothing allocated)
* ``"412"``                ``TooManyAssignmentsError`` (nothing allocated)
* ``"400"``                ``EntitlementError`` (nothing allocated)
* ``"timeout_orphan"``     resource IS allocated, then ``AmbiguousTimeoutError``
* ``"timeout_absent"``     ``AmbiguousTimeoutError`` with nothing allocated
* ``"crash_after_create"`` resource allocated, then the controller process
  "dies" (``SimulatedCrash``, a ``BaseException``)

Scripted run outcomes (one per ``run`` call): ``"ok"``, ``"preempt@<step>"``
(runtime vanishes -> ``PreemptedError``) or ``"interrupt@<step>"`` (SIGTERM /
Ctrl-C reaching the controller -> ``KeyboardInterrupt``).

Training is a deterministic SHA-256 hash chain over steps, checkpointed
through the real ``CheckpointManager``, so a preempted + resumed run must end
with exactly the same final hash as an uninterrupted run.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any

from ..ckpt import CheckpointManager
from .base import (
    Allocation,
    AllocationRequest,
    AmbiguousTimeoutError,
    CapacityUnavailableError,
    EntitlementError,
    GpuProvider,
    LookupResult,
    PreemptedError,
    RunResult,
    RuntimeFacts,
    TooManyAssignmentsError,
)

GOOD_FACTS = {
    "T4": RuntimeFacts("Tesla T4", 15.0, 12.7, 80.0),
    "L4": RuntimeFacts("NVIDIA L4", 22.5, 53.0, 200.0),
    "A100": RuntimeFacts("NVIDIA A100-SXM4-40GB", 40.0, 83.5, 160.0),
    "G4": RuntimeFacts("NVIDIA RTX PRO 6000 Blackwell", 95.0, 170.0, 200.0),
    "H100": RuntimeFacts("NVIDIA H100 80GB HBM3", 80.0, 170.0, 200.0),
}


class SimulatedCrash(BaseException):
    """The controller process died (not caught by ``except Exception``)."""


def simulated_final_hash(total_steps: int, seed: str = "openchoice") -> str:
    state = hashlib.sha256(seed.encode()).digest()
    for step in range(1, total_steps + 1):
        state = hashlib.sha256(state + step.to_bytes(8, "big")).digest()
    return state.hex()


class FakeProvider(GpuProvider):
    def __init__(self, name: str = "colab", *, create_script: dict[str, list[str]] | list[str] | None = None,
                 run_script: list[str] | None = None, facts: dict[str, RuntimeFacts] | None = None,
                 total_steps: int = 100, tokens_per_step: int = 1000, seed: str = "openchoice",
                 foreign: list[str] | None = None, usage_rate: float = 5.0, balance_cu: float = 100.0,
                 checkpoint_root: str | None = None):
        self.name = name
        self.checkpoint_root = checkpoint_root
        if isinstance(create_script, list):
            create_script = {"*": create_script}
        self.create_script = {k: list(v) for k, v in (create_script or {}).items()}
        self.run_script = list(run_script or [])
        self.facts = {**GOOD_FACTS, **(facts or {})}
        self.total_steps = total_steps
        self.tokens_per_step = tokens_per_step
        self.seed = seed
        self.live: dict[str, str] = {n: "FOREIGN" for n in (foreign or [])}
        self.usage_rate = usage_rate
        self.balance_cu = balance_cu
        self.calls: dict[str, int] = defaultdict(int)
        self.create_log: list[tuple[str, str, str, str]] = []  # (request_id, name, tier, outcome)
        self.allocations_made = 0
        self.duplicate_creates_blocked = 0
        self.released: list[str] = []
        self.max_concurrent = 0
        self.runs: list[dict[str, Any]] = []

    # ------------------------------------------------------------- helpers
    def _next_outcome(self, tier: str) -> str:
        for key in (tier, "*"):
            if self.create_script.get(key):
                return self.create_script[key].pop(0)
        return "ok"

    def _allocate(self, name: str, tier: str) -> None:
        self.live[name] = tier
        self.allocations_made += 1
        owned = [n for n, t in self.live.items() if t != "FOREIGN"]
        self.max_concurrent = max(self.max_concurrent, len(owned))

    # ---------------------------------------------------------- interface
    def plan_commands(self, req: AllocationRequest, spec) -> list[list[str]]:
        return [["fake", "create", req.resource_name, req.tier]]

    def auth_check(self) -> dict[str, Any]:
        return {"provider": self.name, "ok": True, "fake": True}

    def usage(self):
        from ..budget import ColabUsage
        owned = [n for n, t in self.live.items() if t != "FOREIGN"]
        foreign = [n for n, t in self.live.items() if t == "FOREIGN"]
        return ColabUsage(self.balance_cu, self.usage_rate * len(owned + foreign), len(owned + foreign))

    def sessions(self):
        from ..budget import ColabSession
        return [ColabSession(n, f"ep-{n}", t) for n, t in self.live.items()]

    def create(self, req: AllocationRequest, spec) -> Allocation:
        self.calls["create"] += 1
        if req.resource_name in self.live:
            self.duplicate_creates_blocked += 1
            return Allocation(self.name, req.resource_name, self.live[req.resource_name], req.resource_name,
                              {"adopted": True})
        outcome = self._next_outcome(req.tier)
        self.create_log.append((req.request_id, req.resource_name, req.tier, outcome))
        if outcome == "503":
            raise CapacityUnavailableError(f"HTTP 503 while allocating {req.tier}")
        if outcome == "412":
            raise TooManyAssignmentsError("HTTP 412 precondition failed")
        if outcome == "400":
            raise EntitlementError(f"HTTP 400 Backend rejected accelerator '{req.tier}'")
        if outcome == "timeout_absent":
            raise AmbiguousTimeoutError("ReadTimeout")
        self._allocate(req.resource_name, req.tier)
        if outcome == "timeout_orphan":
            raise AmbiguousTimeoutError("ReadTimeout after server-side assignment")
        if outcome == "crash_after_create":
            raise SimulatedCrash("controller killed right after create")
        if outcome != "ok":
            raise ValueError(f"unknown scripted outcome {outcome!r}")
        return Allocation(self.name, req.resource_name, req.tier, req.resource_name, {"request_id": req.request_id})

    def lookup(self, resource_name: str) -> LookupResult:
        self.calls["lookup"] += 1
        if resource_name in self.live:
            return LookupResult(True, "RUNNING", self.live[resource_name])
        return LookupResult(False)

    def validate_runtime(self, alloc: Allocation, spec) -> RuntimeFacts:
        self.calls["validate"] += 1
        return self.facts[alloc.tier]

    def run(self, alloc: Allocation, spec, heartbeat) -> RunResult:
        self.calls["run"] += 1
        script = self.run_script.pop(0) if self.run_script else "ok"
        preempt_at = int(script.split("@", 1)[1]) if script.startswith("preempt@") else None
        interrupt_at = int(script.split("@", 1)[1]) if script.startswith("interrupt@") else None
        mgr = CheckpointManager(self.checkpoint_root or spec.checkpoint_uri)
        latest = mgr.latest_verified()
        if latest:
            state = (latest.path / "state.bin").read_bytes()
            step = latest.step
        else:
            state = hashlib.sha256(self.seed.encode()).digest()
            step = 0
        start_step = step
        tokens_ckpt = latest.tokens if latest else 0
        record = {"start_step": start_step, "resumed_from": latest.name if latest else None,
                  "resumed_tree_sha256": latest.tree_sha256 if latest else None}
        self.runs.append(record)
        every = spec.checkpoint_every_steps
        while step < self.total_steps:
            step += 1
            if preempt_at is not None and step == preempt_at:
                self.live.pop(alloc.resource_name, None)
                record["preempted_at"] = step
                raise PreemptedError(f"{alloc.resource_name} preempted at step {step}")
            if interrupt_at is not None and step == interrupt_at:
                record["interrupted_at"] = step
                raise KeyboardInterrupt("SIGTERM")
            state = hashlib.sha256(state + step.to_bytes(8, "big")).digest()
            if step % every == 0 or step == self.total_steps:
                tokens_ckpt = step * self.tokens_per_step
                mgr.commit({"state.bin": state, "step.json": json.dumps({"step": step}).encode()},
                           step, tokens=tokens_ckpt)
            keep_going = heartbeat({"step": step, "checkpointed_tokens": tokens_ckpt,
                                    "spent_cu": self.usage_rate * step / 60.0,
                                    "rate_cu_per_hour": self.usage_rate})
            if keep_going is False:
                record["stopped_at"] = step
                return RunResult(0, step, tokens_ckpt, {"stopped": True})
        receipt = {"final_sha256": state.hex(), "steps": step, "checkpointed_tokens": tokens_ckpt,
                   "start_step": start_step}
        return RunResult(0, step, tokens_ckpt, receipt)

    def release(self, resource_name: str) -> None:
        self.calls["release"] += 1
        if self.live.get(resource_name) not in (None, "FOREIGN"):
            self.live.pop(resource_name)
            self.released.append(resource_name)

    def list_owned(self, job_id: str | None = None) -> list[str]:
        prefix = f"gpugrab-{job_id}-" if job_id else "gpugrab-"
        return [n for n, t in self.live.items() if t != "FOREIGN" and n.startswith(prefix)]
