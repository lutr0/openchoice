"""Unified evaluation world & question schema for OpenChoice v2 benchmarks.

Every task across AA Decision Index v2.1 axes (Paperclip, EvalSafe-O*NET,
Omniscience, HLE-MC, Symmetry v1.1, When2Call) and legacy JevBench-231 maps
cleanly to `EvalWorld` + `EvalQuestion` with provenance, license, parent ID,
decline-option metadata, symmetry-group metadata, and SHA-256 integrity hashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Literal, Mapping, Sequence

QuestionType = Literal["choice", "score", "noul"]
SymmetryFamily = Literal[
    "state_embedded_order",
    "option_rewording",
    "polarity_negation",
]

BANNED_STATE_KEYS = frozenset(
    {"expected", "label", "ground_truth", "answer_key", "gold_option_id", "target"}
)


def canonical_json(value: Any) -> str:
    """Deterministic UTF-8 canonical JSON serialization without NaN/Inf."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Provenance:
    """Data-rights, origin, and contamination-tracking metadata."""

    source: str
    license: str
    revision: str = ""
    source_id: str = ""
    is_synthetic: bool = False
    is_offline_fixture: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "license": self.license,
            "revision": self.revision,
            "source_id": self.source_id,
            "is_synthetic": self.is_synthetic,
            "is_offline_fixture": self.is_offline_fixture,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SymmetryMetadata:
    """AA-Symmetry v1.1 metamorphic group & semantic-equivalence mapping."""

    base_question_id: str
    family: SymmetryFamily
    form_id: str
    semantic_option_map: dict[str, str]
    canonical_gold_semantic_id: str
    list_style: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_question_id": self.base_question_id,
            "family": self.family,
            "form_id": self.form_id,
            "semantic_option_map": dict(self.semantic_option_map),
            "canonical_gold_semantic_id": self.canonical_gold_semantic_id,
            "list_style": self.list_style,
        }


@dataclass(frozen=True)
class EvalQuestion:
    """Single closed-set typed decision question evaluated against a world state."""

    question_id: str
    question_type: QuestionType
    instructions: str
    options: dict[str, str]
    gold_option_id: str
    decline_option_id: str | None = None
    category: str = ""
    field_name: str = ""
    soft_target_probs: dict[str, float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.question_id:
            raise ValueError("question_id must be non-empty")
        if self.question_type not in ("choice", "score", "noul"):
            raise ValueError(f"{self.question_id}: invalid question_type {self.question_type!r}")
        if not self.options:
            raise ValueError(f"{self.question_id}: options must be non-empty")
        if self.question_type == "noul" and set(self.options.keys()) != {"no", "yes"}:
            raise ValueError(
                f"{self.question_id}: noul options must have exact keys {{'no', 'yes'}}, "
                f"got {list(self.options.keys())!r}"
            )
        if self.question_type == "score":
            expected_keys = [str(i) for i in range(len(self.options))]
            if list(self.options.keys()) != expected_keys:
                raise ValueError(
                    f"{self.question_id}: score options must use zero-based string indices "
                    f"{expected_keys!r}, got {list(self.options.keys())!r}"
                )
        if self.gold_option_id not in self.options:
            raise ValueError(
                f"{self.question_id}: gold_option_id {self.gold_option_id!r} not in "
                f"options {list(self.options.keys())!r}"
            )
        if self.decline_option_id is not None:
            if self.decline_option_id not in self.options:
                raise ValueError(
                    f"{self.question_id}: decline_option_id {self.decline_option_id!r} "
                    f"not in options {list(self.options.keys())!r}"
                )
            if self.decline_option_id == self.gold_option_id:
                raise ValueError(
                    f"{self.question_id}: decline_option_id must not equal gold_option_id "
                    "(AA scores outright decline as 50.0, not as a correct answer)"
                )
            if len(self.options) < 2:
                raise ValueError(
                    f"{self.question_id}: question with decline option needs >= 1 non-decline option"
                )

    @property
    def has_decline_option(self) -> bool:
        return self.decline_option_id is not None

    @property
    def non_decline_option_ids(self) -> tuple[str, ...]:
        return tuple(k for k in self.options if k != self.decline_option_id)

    def to_public_request_dict(self) -> dict[str, Any]:
        """Model-visible specification ONLY; never includes gold targets."""
        return {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "instructions": self.instructions,
            "options": list(self.options.items()),
            "decline_option_id": self.decline_option_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "instructions": self.instructions,
            "options": list(self.options.items()),
            "gold_option_id": self.gold_option_id,
            "decline_option_id": self.decline_option_id,
            "category": self.category,
            "field_name": self.field_name,
            "soft_target_probs": self.soft_target_probs,
            "metadata": self.metadata,
        }

    def request_sha256(self) -> str:
        return sha256_hex(canonical_json(self.to_public_request_dict()))

    def sha256(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


@dataclass(frozen=True)
class EvalWorld:
    """Shared context/document state plus one or more typed decision questions."""

    world_id: str
    axis: str
    parent_id: str
    split: str
    state: str | dict[str, Any] | list[Any]
    questions: tuple[EvalQuestion, ...]
    provenance: Provenance
    symmetry: SymmetryMetadata | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.questions, list):
            object.__setattr__(self, "questions", tuple(self.questions))
        self.validate()

    def validate(self) -> None:
        if not self.world_id:
            raise ValueError("world_id must be non-empty")
        if not self.axis:
            raise ValueError(f"{self.world_id}: axis must be non-empty")
        if not self.parent_id:
            raise ValueError(f"{self.world_id}: parent_id must be non-empty")
        if self.split not in ("test", "dev", "probcal", "train"):
            raise ValueError(f"{self.world_id}: invalid split {self.split!r}")
        if not self.questions:
            raise ValueError(f"{self.world_id}: questions must be non-empty")
        if isinstance(self.state, dict):
            leaked = BANNED_STATE_KEYS.intersection(self.state.keys())
            if leaked:
                raise ValueError(f"{self.world_id}: state contains banned target keys {sorted(leaked)}")
        if not self.provenance.source or not self.provenance.license:
            raise ValueError(f"{self.world_id}: provenance source and license are required")
        seen_qids: set[str] = set()
        for q in self.questions:
            if q.question_id in seen_qids:
                raise ValueError(f"{self.world_id}: duplicate question_id {q.question_id!r}")
            seen_qids.add(q.question_id)
            q.validate()
        if self.symmetry is not None:
            if len(self.questions) != 1:
                raise ValueError(f"{self.world_id}: symmetry world must wrap exactly 1 question")
            q0 = self.questions[0]
            if set(self.symmetry.semantic_option_map.keys()) != set(q0.options.keys()):
                raise ValueError(
                    f"{self.world_id}: symmetry semantic_option_map keys "
                    f"{sorted(self.symmetry.semantic_option_map.keys())} do not match "
                    f"question options {sorted(q0.options.keys())}"
                )
            mapped_gold = self.symmetry.semantic_option_map[q0.gold_option_id]
            if mapped_gold != self.symmetry.canonical_gold_semantic_id:
                raise ValueError(
                    f"{self.world_id}: gold_option_id {q0.gold_option_id!r} maps to "
                    f"{mapped_gold!r}, expected canonical {self.symmetry.canonical_gold_semantic_id!r}"
                )

    def state_text(self) -> str:
        if isinstance(self.state, str):
            return self.state
        return canonical_json(self.state)

    def to_public_request_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "axis": self.axis,
            "state": self.state,
            "questions": [q.to_public_request_dict() for q in self.questions],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "axis": self.axis,
            "parent_id": self.parent_id,
            "split": self.split,
            "state": self.state,
            "questions": [q.to_dict() for q in self.questions],
            "provenance": self.provenance.to_dict(),
            "symmetry": self.symmetry.to_dict() if self.symmetry else None,
            "metadata": self.metadata,
        }

    def request_sha256(self) -> str:
        return sha256_hex(canonical_json(self.to_public_request_dict()))

    def sha256(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


def dataset_sha256(worlds: Sequence[EvalWorld]) -> str:
    """Order-independent canonical SHA-256 over a collection of EvalWorlds."""
    digest = hashlib.sha256()
    for world_hash in sorted(w.sha256() for w in worlds):
        digest.update(world_hash.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def assert_zero_parent_overlap(splits: Mapping[str, Sequence[EvalWorld]]) -> None:
    """Verify strict parent-first split isolation across train/dev/probcal/test."""
    owner_by_parent: dict[str, str] = {}
    for split_name, worlds in splits.items():
        for world in worlds:
            prev = owner_by_parent.get(world.parent_id)
            if prev is not None and prev != split_name:
                raise ValueError(
                    f"Parent overlap violation: parent_id={world.parent_id!r} appears "
                    f"in both {prev!r} and {split_name!r}"
                )
            owner_by_parent[world.parent_id] = split_name
