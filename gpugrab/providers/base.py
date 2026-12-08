"""Provider interface and typed errors.

Error semantics the controller relies on:

* ``CapacityUnavailableError`` (HTTP 502/503/504, zone stockout): nothing was
  allocated; back off with jitter (>= 30 s, <= 300 s) and retry the same tier
  a bounded number of times.
* ``EntitlementError`` / ``TooManyAssignmentsError`` (HTTP 400 / 412, quota):
  NEVER retried in a loop; fail over to the next allowed tier immediately.
* ``AmbiguousTimeoutError`` (read timeout): the allocation may exist and bill.
  The controller MUST reconcile via ``lookup`` before any retry.
* ``PreemptedError``: the runtime disappeared mid-training; resume from the
  latest verified checkpoint on a fresh attempt.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable


class ProviderError(RuntimeError):
    retryable = False


class CapacityUnavailableError(ProviderError):
    retryable = True


class EntitlementError(ProviderError):
    pass


class TooManyAssignmentsError(EntitlementError):
    pass


class BudgetExceededError(ProviderError):
    pass


class AmbiguousTimeoutError(ProviderError):
    pass


class PreemptedError(ProviderError):
    pass


class AuthError(ProviderError):
    pass


class ValidationError(ProviderError):
    """The assigned runtime does not meet the spec's hardware floor."""


@dataclass(frozen=True)
class AllocationRequest:
    job_id: str
    attempt_id: str
    request_id: str
    resource_name: str
    tier: str  # Colab accelerator (L4, A100, ...) or GCE machine type
    hours: float
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class Allocation:
    provider: str
    resource_name: str
    tier: str
    op_id: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeFacts:
    gpu_name: str
    vram_gib: float
    ram_gib: float
    disk_free_gib: float

    def shortfalls(self, min_vram_gib: float, min_ram_gib: float, min_disk_gib: float) -> list[str]:
        out = []
        if self.vram_gib < min_vram_gib:
            out.append(f"vram {self.vram_gib:.1f} < {min_vram_gib} GiB")
        if self.ram_gib < min_ram_gib:
            out.append(f"ram {self.ram_gib:.1f} < {min_ram_gib} GiB")
        if self.disk_free_gib < min_disk_gib:
            out.append(f"disk {self.disk_free_gib:.1f} < {min_disk_gib} GiB")
        return out


@dataclass(frozen=True)
class LookupResult:
    exists: bool
    state: str = ""
    tier: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    exit_code: int
    last_step: int = 0
    checkpointed_tokens: int = 0
    receipt: dict[str, Any] = field(default_factory=dict)


Heartbeat = Callable[[dict[str, Any]], bool]
"""Called by ``run`` with progress info; returning False requests a graceful
stop at the next checkpoint (budget guard)."""


class GpuProvider(abc.ABC):
    name: str = "abstract"

    @abc.abstractmethod
    def plan_commands(self, req: AllocationRequest, spec) -> list[list[str]]:
        """Exact commands that ``submit`` would execute (for dry-run)."""

    @abc.abstractmethod
    def auth_check(self) -> dict[str, Any]:
        """Non-interactive auth/binary check; never prompts."""

    @abc.abstractmethod
    def create(self, req: AllocationRequest, spec) -> Allocation:
        """Allocate ``req.resource_name``.  Must be idempotent on the name."""

    @abc.abstractmethod
    def lookup(self, resource_name: str) -> LookupResult:
        """Read-only reconciliation."""

    @abc.abstractmethod
    def validate_runtime(self, alloc: Allocation, spec) -> RuntimeFacts:
        """Measure the actual runtime hardware."""

    @abc.abstractmethod
    def run(self, alloc: Allocation, spec, heartbeat: Heartbeat) -> RunResult:
        """Run training; raise ``PreemptedError`` if the runtime vanishes."""

    @abc.abstractmethod
    def release(self, resource_name: str) -> None:
        """Stop/delete the resource (idempotent)."""

    @abc.abstractmethod
    def list_owned(self, job_id: str | None = None) -> list[str]:
        """Resources carrying this grabber's ownership marker (name prefix or
        labels), optionally scoped to one job."""

    def verify_released(self, resource_name: str) -> bool:
        return not self.lookup(resource_name).exists

    def release_and_verify(self, resource_name: str, attempts: int = 3) -> bool:
        for _ in range(attempts):
            self.release(resource_name)
            if self.verify_released(resource_name):
                return True
        return False

    def cleanup(self, job_id: str | None = None, *, execute: bool = False) -> list[str]:
        """Release every owned resource (scoped to ``job_id`` when given)."""
        names = self.list_owned(job_id)
        if execute:
            for n in names:
                self.release_and_verify(n)
        return names

    def usage(self):  # pragma: no cover - only Colab-like providers
        return None
