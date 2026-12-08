"""Single-flight fenced lease manager and durable job state machine.

Invariants:

* At most ONE job may hold an active or pending allocation across all
  providers (checked under an exclusive ``flock`` on ``.lease.lock``).
* ``request_id`` (UUID4) and the deterministic ``provider_op_id`` are written
  to the job's state JSON with ``fsync`` + ``os.replace`` BEFORE the provider
  create call is made.  A crash after create therefore always leaves enough
  durable information to reconcile with ``lookup`` instead of creating twice.
* Every mutation carries a fencing token; a holder with a stale token (e.g. a
  zombie controller process) is rejected.
"""
from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

PLANNED = "PLANNED"
REQUESTED = "REQUESTED"
ALLOCATED = "ALLOCATED"
VALIDATED = "VALIDATED"
TRAINING = "TRAINING"
COMMITTED = "COMMITTED"
RELEASED = "RELEASED"
CANCELLED = "CANCELLED"
EXPIRED = "EXPIRED"
FAILED = "FAILED"
STATES = (PLANNED, REQUESTED, ALLOCATED, VALIDATED, TRAINING, COMMITTED, RELEASED, CANCELLED, EXPIRED, FAILED)

# States that may still hold (or be about to hold) a billable resource.
# FAILED / CANCELLED / EXPIRED remain "active" until release is verified and
# the job moves to RELEASED.
INACTIVE = frozenset({PLANNED, RELEASED})
_ABORT = {FAILED, CANCELLED, EXPIRED}
TRANSITIONS: dict[str, frozenset[str]] = {
    PLANNED: frozenset({REQUESTED, CANCELLED}),
    # REQUESTED -> PLANNED only after reconcile proved nothing was allocated.
    REQUESTED: frozenset({ALLOCATED, PLANNED} | _ABORT),
    ALLOCATED: frozenset({VALIDATED} | _ABORT),
    VALIDATED: frozenset({TRAINING} | _ABORT),
    TRAINING: frozenset({COMMITTED} | _ABORT),
    COMMITTED: frozenset({RELEASED, FAILED, CANCELLED}),
    FAILED: frozenset({RELEASED}),
    CANCELLED: frozenset({RELEASED}),
    EXPIRED: frozenset({RELEASED}),
    # A released job may be re-planned as a fresh attempt (e.g. preemption
    # resume from the latest verified checkpoint).
    RELEASED: frozenset({PLANNED}),
}


class LeaseError(RuntimeError):
    pass


class LeaseBusyError(LeaseError):
    """Another job already holds an active/pending allocation."""


class StaleFenceError(LeaseError):
    """The caller's fencing token is older than the durable one."""


class IllegalTransitionError(LeaseError):
    pass


@dataclass
class JobState:
    job_id: str
    attempt_id: str
    state: str = PLANNED
    fence: int = 0
    request_id: str | None = None
    provider: str | None = None
    provider_op_id: str | None = None
    accelerator: str | None = None
    spec_hash: str | None = None
    attempts: int = 0
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def active(self) -> bool:
        return self.state not in INACTIVE

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "JobState":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass(frozen=True)
class Lease:
    job_id: str
    fence: int
    request_id: str
    provider: str
    provider_op_id: str
    reused: bool  # True when an existing in-flight request was returned


def atomic_write_json(path: Path, data: Any) -> None:
    """tmp -> fsync -> os.replace -> fsync(dir)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


class LeaseManager:
    def __init__(self, state_dir: str | Path, clock=time.time):
        self.dir = Path(state_dir)
        self.clock = clock

    # ------------------------------------------------------------ storage
    def _path(self, job_id: str) -> Path:
        return self.dir / "jobs" / f"{job_id}.json"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.dir / ".lease.lock", "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _next_fence(self) -> int:
        path = self.dir / "fence.json"
        current = json.loads(path.read_text())["fence"] if path.exists() else 0
        atomic_write_json(path, {"fence": current + 1})
        return current + 1

    def _save(self, st: JobState) -> None:
        st.updated_at = self.clock()
        atomic_write_json(self._path(st.job_id), st.to_dict())

    def get(self, job_id: str) -> JobState | None:
        path = self._path(job_id)
        if not path.exists():
            return None
        return JobState.from_dict(json.loads(path.read_text()))

    def all_jobs(self) -> list[JobState]:
        root = self.dir / "jobs"
        if not root.exists():
            return []
        return [JobState.from_dict(json.loads(p.read_text())) for p in sorted(root.glob("*.json"))]

    def active_jobs(self) -> list[JobState]:
        return [j for j in self.all_jobs() if j.active]

    # -------------------------------------------------------------- lease
    def ensure_job(self, job_id: str, attempt_id: str, spec_hash: str | None = None) -> JobState:
        with self._locked():
            st = self.get(job_id)
            if st is None:
                now = self.clock()
                st = JobState(job_id=job_id, attempt_id=attempt_id, spec_hash=spec_hash,
                              created_at=now, history=[{"to": PLANNED, "ts": now, "reason": "created"}])
                self._save(st)
            return st

    def begin_request(self, job_id: str, provider: str, provider_op_id: str,
                      accelerator: str | None = None) -> Lease:
        """Durably record a new create request BEFORE calling the provider.

        Idempotent: if this job already has an in-flight REQUESTED record the
        existing ``request_id`` is returned with ``reused=True`` and the caller
        must reconcile via ``lookup`` instead of creating again.
        """
        with self._locked():
            st = self.get(job_id)
            if st is None:
                raise LeaseError(f"unknown job {job_id}; call ensure_job first")
            others = [j for j in self.active_jobs() if j.job_id != job_id]
            if others:
                o = others[0]
                raise LeaseBusyError(
                    f"single-flight: job {o.job_id} holds {o.state} on {o.provider} ({o.provider_op_id}); "
                    "cancel or release it first")
            if st.state != PLANNED:
                if st.request_id and st.active:
                    return Lease(job_id, st.fence, st.request_id, st.provider or provider,
                                 st.provider_op_id or provider_op_id, reused=True)
                raise IllegalTransitionError(f"{job_id} is {st.state}; cannot request")
            st.fence = self._next_fence()
            st.request_id = str(uuid.uuid4())
            st.provider = provider
            st.provider_op_id = provider_op_id
            st.accelerator = accelerator
            st.attempts += 1
            st.error = None
            self._append(st, REQUESTED, f"request {st.request_id} on {provider}")
            self._save(st)  # durable BEFORE provider.create is called
            return Lease(job_id, st.fence, st.request_id, provider, provider_op_id, reused=False)

    def current_lease(self, job_id: str) -> Lease | None:
        st = self.get(job_id)
        if st is None or not st.active or not st.request_id:
            return None
        return Lease(job_id, st.fence, st.request_id, st.provider or "", st.provider_op_id or "", reused=True)

    def transition(self, job_id: str, fence: int, to: str, reason: str = "",
                   **updates: Any) -> JobState:
        with self._locked():
            st = self.get(job_id)
            if st is None:
                raise LeaseError(f"unknown job {job_id}")
            if fence != st.fence:
                raise StaleFenceError(f"fence {fence} is stale (current {st.fence}) for {job_id}")
            if to not in TRANSITIONS.get(st.state, frozenset()):
                raise IllegalTransitionError(f"{job_id}: {st.state} -> {to} is not allowed")
            for k, v in updates.items():
                if k == "details":
                    st.details.update(v)
                elif hasattr(st, k):
                    setattr(st, k, v)
                else:
                    raise LeaseError(f"unknown state field {k}")
            if to == PLANNED:
                # Fresh attempt: drop the old request so the next create gets
                # a new request_id; history keeps the trail.
                if st.state == RELEASED:
                    st.attempt_id = updates.get("attempt_id") or _bump(st.attempt_id)
                st.request_id = None
                st.provider_op_id = None
            self._append(st, to, reason)
            self._save(st)
            return st

    def _append(self, st: JobState, to: str, reason: str) -> None:
        st.history.append({"from": st.state, "to": to, "ts": self.clock(), "reason": reason,
                           "fence": st.fence, "request_id": st.request_id})
        st.state = to


def _bump(attempt_id: str) -> str:
    head = attempt_id.rstrip("0123456789")
    digits = attempt_id[len(head):]
    return f"{head or 'a'}{int(digits or 0) + 1}"
