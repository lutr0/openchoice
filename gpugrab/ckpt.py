"""Atomic, SHA-256 verified checkpoint manifests and heartbeat reconciliation.

Layout under ``root``::

    checkpoint-000025/            immutable once committed
        ...files...
        MANIFEST.json             {"files": {rel: sha256}, "tree_sha256": ..}
    latest.json                   pointer, swapped via latest.json.tmp + fsync + os.replace

Only the last ``keep`` (default 2) verified generations are retained.  A
corrupt newest generation falls back to the previous verified one.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .lease import atomic_write_json

MANIFEST = "MANIFEST.json"
POINTER = "latest.json"


class CheckpointError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode())
    return h.hexdigest()


def hash_tree(directory: Path) -> dict[str, str]:
    return {str(p.relative_to(directory)): sha256_file(p)
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name != MANIFEST}


def _fsync_tree(directory: Path) -> None:
    for p in directory.rglob("*"):
        if p.is_file():
            with open(p, "rb") as fh:
                os.fsync(fh.fileno())
    for d in [directory, *[p for p in directory.rglob("*") if p.is_dir()]]:
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class CheckpointRecord:
    name: str
    step: int
    tokens: int
    tree_sha256: str
    path: Path


class CheckpointManager:
    def __init__(self, root: str | Path, keep: int = 2):
        if keep < 2:
            raise ValueError("keep must be >= 2 so a corrupt newest generation can fall back")
        self.root = Path(root)
        self.keep = keep

    def commit(self, source: str | Path | dict[str, bytes], step: int, tokens: int = 0,
               meta: dict[str, Any] | None = None) -> CheckpointRecord:
        """Copy ``source`` (a directory or {relpath: bytes}) into an immutable
        generation, verify it, then atomically swap the pointer."""
        self.root.mkdir(parents=True, exist_ok=True)
        name = f"checkpoint-{step:06d}"
        final = self.root / name
        staging = self.root / f".staging-{name}-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        try:
            if isinstance(source, dict):
                for rel, blob in source.items():
                    dest = staging / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(blob)
            else:
                shutil.copytree(source, staging, dirs_exist_ok=True)
                (staging / MANIFEST).unlink(missing_ok=True)
            files = hash_tree(staging)
            if not files:
                raise CheckpointError("refusing to commit an empty checkpoint")
            manifest = dict(schema="gpugrab-checkpoint-v1", name=name, step=step, tokens=tokens,
                            files=files, tree_sha256=tree_digest(files), meta=meta or {},
                            committed_at=time.time())
            (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            _fsync_tree(staging)
            if final.exists():
                existing = self.verify(name)
                if existing is None or existing.tree_sha256 != manifest["tree_sha256"]:
                    raise CheckpointError(f"{name} already exists with different contents (immutable)")
                shutil.rmtree(staging)
            else:
                os.replace(staging, final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        record = self.verify(name)
        if record is None:
            raise CheckpointError(f"{name} failed verification right after commit")
        previous = self._read_pointer()
        atomic_write_json(self.root / POINTER, dict(
            checkpoint=name, step=step, tokens=tokens, tree_sha256=record.tree_sha256,
            previous=previous.get("checkpoint") if previous else None))
        self.prune()
        return record

    def _read_pointer(self) -> dict[str, Any] | None:
        try:
            return json.loads((self.root / POINTER).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def verify(self, name: str) -> CheckpointRecord | None:
        d = self.root / name
        try:
            manifest = json.loads((d / MANIFEST).read_text())
        except (FileNotFoundError, json.JSONDecodeError, NotADirectoryError):
            return None
        files = hash_tree(d)
        if files != manifest.get("files") or tree_digest(files) != manifest.get("tree_sha256"):
            return None
        return CheckpointRecord(name, int(manifest["step"]), int(manifest.get("tokens", 0)),
                                manifest["tree_sha256"], d)

    def generations(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.glob("checkpoint-*") if p.is_dir())

    def latest_verified(self) -> CheckpointRecord | None:
        pointer = self._read_pointer()
        candidates = []
        if pointer:
            candidates += [pointer.get("checkpoint"), pointer.get("previous")]
        candidates += list(reversed(self.generations()))
        seen = set()
        for name in candidates:
            if not name or name in seen:
                continue
            seen.add(name)
            rec = self.verify(name)  # a pointer to a corrupt generation is never trusted
            if rec is not None:
                return rec
        return None

    def prune(self) -> list[str]:
        verified = [g for g in self.generations() if self.verify(g) is not None]
        keep = set(verified[-self.keep:])
        removed = []
        for g in self.generations():
            if g not in keep and verified and g < verified[-1]:
                shutil.rmtree(self.root / g)
                removed.append(g)
        return removed


class HeartbeatMonitor:
    """Heartbeat file written by the training runtime (or relayed by the
    controller).  A stale heartbeat triggers *reconciliation* via the
    provider's ``lookup`` — it never launches a second VM."""

    def __init__(self, path: str | Path, stale_after_s: float, clock=time.time):
        self.path = Path(path)
        self.stale_after = stale_after_s
        self.clock = clock

    def beat(self, **info: Any) -> None:
        atomic_write_json(self.path, dict(ts=self.clock(), **info))

    def last(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def is_stale(self) -> bool:
        last = self.last()
        return last is None or self.clock() - float(last["ts"]) > self.stale_after

    def reconcile_if_stale(self, provider, resource_name: str):
        """Returns None when fresh; otherwise the provider ``LookupResult``.
        Only ``lookup`` is ever called here."""
        if not self.is_stale():
            return None
        return provider.lookup(resource_name)
