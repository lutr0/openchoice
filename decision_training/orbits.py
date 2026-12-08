"""Deterministic Symmetry v1.1 orbit augmentation and parent-first split isolation.

Supports:
- Choice option-order permutations with exact inverse maps.
- AA-Symmetry v1.1 "options embedded in state" rendering with varied list styles
  (1., •, -, (a)) while keeping short labels in the question options.
- Semantics-preserving option rewording templates.
- Validated Noul polarity negation pairs.
- Strict invariant: ordered `Score` levels are NEVER permuted.
- Parent-first deduplication & union-find group/parent split assignment across
  train / dev / probcal / final so orbit views can NEVER leak across splits.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
import random
import re
import string
from typing import Any, Mapping, Sequence

from openchoice.integrity import content_hash

VALID_SPLITS = ("train", "dev", "probcal", "final")
LIST_STYLES = ("numbered", "bullet", "dash", "paren_alpha")
REWORD_TEMPLATES = (
    "Select: {text}",
    "The best match is: {text}",
    "Choose this option: {text}",
    "Candidate answer — {text}",
)


@dataclass(frozen=True)
class OrbitView:
    """One deterministic view of a canonical decision parent."""

    row: dict[str, Any]
    parent_hash: str
    transform: str
    perm: tuple[int, ...]
    inv_perm: tuple[int, ...]
    polarity: int = 1
    list_style: str | None = None


@dataclass(frozen=True)
class ParentSplitResult:
    """Result of parent-first deduplication and split assignment."""

    splits: dict[str, list[dict[str, Any]]]
    parent_to_split: dict[str, str]
    deduplicated_count: int


def _norm_text(value: str) -> str:
    return " ".join(str(value).split())


def canonical_parent_hash(row: Mapping[str, Any]) -> str:
    """Hash canonical parent semantics before any orbit view transformations.

    For `choice`, options are sorted canonically by normalized text so two permutations
    of the same parent map to the exact same parent hash.
    For `score`, option order is preserved because rubric levels are ordered.
    """
    primitive = row["primitive"]
    raw_options = row.get("options", [])
    opt_texts = [_norm_text(opt["text"]) for opt in raw_options]
    if primitive == "choice":
        canonical_options = sorted(opt_texts)
    else:
        canonical_options = opt_texts
    asset_hashes = sorted(str(a["sha256"]) for a in row.get("assets", []))
    payload = {
        "primitive": primitive,
        "context": _norm_text(row.get("context", "")),
        "question": _norm_text(row.get("question", "")),
        "options": canonical_options,
        "assets": asset_hashes,
    }
    return content_hash(payload)


def compute_inverse_perm(perm: Sequence[int]) -> tuple[int, ...]:
    """Return inv_perm such that inv_perm[perm[i]] == i for all i."""
    k = len(perm)
    if sorted(perm) != list(range(k)):
        raise ValueError(f"perm must be a permutation of 0..{k - 1}, got {list(perm)}")
    inv = [0] * k
    for view_idx, canon_idx in enumerate(perm):
        inv[canon_idx] = view_idx
    return tuple(inv)


def align_to_canonical(values: Sequence[Any], inv_perm: Sequence[int]) -> list[Any]:
    """Reorder view-ordered probabilities/logits back to canonical option order."""
    if len(values) != len(inv_perm):
        raise ValueError(f"Length mismatch: values ({len(values)}) vs inv_perm ({len(inv_perm)})")
    return [values[view_idx] for view_idx in inv_perm]


def _remap_target(
    target: dict[str, Any] | None,
    orig_options: Sequence[dict[str, str]],
    perm: Sequence[int],
    inv_perm: Sequence[int],
) -> dict[str, Any] | None:
    if target is None:
        return None
    orig_ids = [opt["id"] for opt in orig_options]
    kind = target["kind"]
    if kind == "class":
        old_idx = orig_ids.index(target["id"])
        new_idx = inv_perm[old_idx]
        return {"kind": "class", "id": str(new_idx)}
    if kind == "distribution":
        old_values = target["values"]
        new_values = {str(new_idx): float(old_values[orig_ids[canon_idx]]) for new_idx, canon_idx in enumerate(perm)}
        return {"kind": "distribution", "values": new_values}
    return copy.deepcopy(target)


def _stamp_view_row(
    row: Mapping[str, Any],
    *,
    parent_hash: str,
    transform: str,
    suffix: str,
    context: str | None = None,
    question: str | None = None,
    options: list[dict[str, str]] | None = None,
    target: dict[str, Any] | None = None,
    keep_target: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(dict(row))
    if suffix:
        out["id"] = f"{row['id']}::{suffix}"
    if context is not None:
        out["context"] = context
    if question is not None:
        out["question"] = question
    if options is not None:
        out["options"] = options
    if not keep_target or target is not None:
        out["target"] = target
    provenance = dict(out.get("provenance") or {})
    provenance["parent_hash"] = parent_hash
    provenance["orbit_transform"] = transform
    out["provenance"] = provenance
    return out


def permute_choice_row(
    row: Mapping[str, Any],
    perm: Sequence[int],
    *,
    view_suffix: str = "",
) -> OrbitView:
    """Permute options of a `choice` row with exact inverse mapping.

    Explicitly refuses to permute ordered `score` levels or `noul` rows.
    """
    primitive = row["primitive"]
    if primitive == "score":
        raise ValueError("Ordered `score` levels must NEVER be permuted")
    if primitive != "choice":
        raise ValueError(f"permute_choice_row only supports `choice`, got {primitive!r}")
    orig_options = row.get("options", [])
    k = len(orig_options)
    perm_t = tuple(int(i) for i in perm)
    inv_t = compute_inverse_perm(perm_t)
    if len(perm_t) != k:
        raise ValueError(f"Permutation length {len(perm_t)} != number of options {k}")

    parent_hash = canonical_parent_hash(row)
    new_options = [{"id": str(i), "text": orig_options[p]["text"]} for i, p in enumerate(perm_t)]
    new_target = _remap_target(row.get("target"), orig_options, perm_t, inv_t)
    transform = "identity" if perm_t == tuple(range(k)) else f"perm:{','.join(map(str, perm_t))}"
    suffix = view_suffix or ("id" if transform == "identity" else f"p{'_'.join(map(str, perm_t))}")
    new_row = _stamp_view_row(
        row,
        parent_hash=parent_hash,
        transform=transform,
        suffix=suffix,
        options=new_options,
        target=new_target,
        keep_target=row.get("target") is None,
    )
    return OrbitView(
        row=new_row,
        parent_hash=parent_hash,
        transform=transform,
        perm=perm_t,
        inv_perm=inv_t,
        polarity=1,
    )


def _format_embedded_option(index: int, text: str, style: str) -> tuple[str, str]:
    """Return (question_label, rendered_state_line) for an AA-Symmetry v1.1 list style."""
    if style == "numbered":
        label = f"Option {index + 1}"
        line = f"{index + 1}. {text}"
        return label, line
    if style == "bullet":
        tag = string.ascii_uppercase[index] if index < 26 else f"#{index + 1}"
        label = f"Option {tag}"
        line = f"• {label}: {text}"
        return label, line
    if style == "dash":
        tag = string.ascii_uppercase[index] if index < 26 else f"#{index + 1}"
        label = f"Option {tag}"
        line = f"- {label}: {text}"
        return label, line
    if style == "paren_alpha":
        tag = f"({string.ascii_lowercase[index]})" if index < 26 else f"({index + 1})"
        label = tag
        line = f"{tag} {text}"
        return label, line
    raise ValueError(f"Unsupported list style {style!r}; expected one of {LIST_STYLES}")


def embed_options_in_state(
    row: Mapping[str, Any],
    *,
    style: str = "numbered",
    perm: Sequence[int] | None = None,
    view_suffix: str = "",
) -> OrbitView:
    """AA-Symmetry v1.1 rendering: move option descriptions into `context` (state).

    Formats the embedded option descriptions using one of the 4 official list styles
    (`numbered` `1.`, `bullet` `•`, `dash` `-`, `paren_alpha` `(a)`) while keeping
    compact option labels in `row["options"]`.
    Never permutes ordered `Score` levels.
    """
    if style not in LIST_STYLES:
        raise ValueError(f"Unsupported style {style!r}; expected one of {LIST_STYLES}")
    primitive = row["primitive"]
    if primitive == "noul":
        raise ValueError("embed_options_in_state applies to `choice` or `score`, not `noul`")
    orig_options = row.get("options", [])
    k = len(orig_options)
    if k < 1:
        raise ValueError("Row must have at least one option")

    identity = tuple(range(k))
    perm_t = identity if perm is None else tuple(int(i) for i in perm)
    if primitive == "score" and perm_t != identity:
        raise ValueError("Ordered `score` levels must NEVER be permuted")
    inv_t = compute_inverse_perm(perm_t)
    if len(perm_t) != k:
        raise ValueError(f"Permutation length {len(perm_t)} != option count {k}")

    parent_hash = canonical_parent_hash(row)
    state_lines: list[str] = []
    label_options: list[dict[str, str]] = []
    for view_idx, canon_idx in enumerate(perm_t):
        label, line = _format_embedded_option(view_idx, orig_options[canon_idx]["text"], style)
        state_lines.append(line)
        label_options.append({"id": str(view_idx), "text": label})

    base_context = row.get("context", "").rstrip()
    separator = "\n\n" if base_context else ""
    new_context = f"{base_context}{separator}Options:\n" + "\n".join(state_lines)
    new_target = _remap_target(row.get("target"), orig_options, perm_t, inv_t)
    transform = f"state_embed:{style}"
    suffix = view_suffix or f"se_{style}"
    new_row = _stamp_view_row(
        row,
        parent_hash=parent_hash,
        transform=transform,
        suffix=suffix,
        context=new_context,
        options=label_options,
        target=new_target,
        keep_target=row.get("target") is None,
    )
    return OrbitView(
        row=new_row,
        parent_hash=parent_hash,
        transform=transform,
        perm=perm_t,
        inv_perm=inv_t,
        polarity=1,
        list_style=style,
    )


def reword_options(
    row: Mapping[str, Any],
    *,
    template_index: int = 0,
    perm: Sequence[int] | None = None,
    view_suffix: str = "",
) -> OrbitView:
    """Apply a deterministic semantics-preserving rewording template to options."""
    primitive = row["primitive"]
    if primitive == "noul":
        raise ValueError("reword_options applies to `choice` or `score`, not `noul`")
    orig_options = row.get("options", [])
    k = len(orig_options)
    identity = tuple(range(k))
    perm_t = identity if perm is None else tuple(int(i) for i in perm)
    if primitive == "score" and perm_t != identity:
        raise ValueError("Ordered `score` levels must NEVER be permuted")
    inv_t = compute_inverse_perm(perm_t)
    template = REWORD_TEMPLATES[template_index % len(REWORD_TEMPLATES)]

    parent_hash = canonical_parent_hash(row)
    new_options = [
        {"id": str(view_idx), "text": template.format(text=orig_options[canon_idx]["text"])}
        for view_idx, canon_idx in enumerate(perm_t)
    ]
    new_target = _remap_target(row.get("target"), orig_options, perm_t, inv_t)
    transform = f"reword:{template_index % len(REWORD_TEMPLATES)}"
    suffix = view_suffix or f"rw_{template_index % len(REWORD_TEMPLATES)}"
    new_row = _stamp_view_row(
        row,
        parent_hash=parent_hash,
        transform=transform,
        suffix=suffix,
        options=new_options,
        target=new_target,
        keep_target=row.get("target") is None,
    )
    return OrbitView(
        row=new_row,
        parent_hash=parent_hash,
        transform=transform,
        perm=perm_t,
        inv_perm=inv_t,
        polarity=1,
    )


_NEG_PREFIX = "It is NOT the case that: "
_NEGATION_TOKENS = re.compile(r"\b(not|never|no|none|neither|nor|cannot|can't|isn't|aren't|doesn't|don't|won't)\b", re.I)


def negate_noul_question(question: str) -> str:
    """Deterministically invert polarity of a Noul statement without double negation."""
    lines = question.splitlines()
    if not lines:
        raise ValueError("Noul question must be non-empty")

    true_line = None
    false_line = None
    body_lines: list[str] = []
    for line in lines:
        if line.startswith("True criterion: "):
            true_line = line[len("True criterion: "):]
        elif line.startswith("False criterion: "):
            false_line = line[len("False criterion: "):]
        else:
            body_lines.append(line)

    body = "\n".join(body_lines).strip()
    if body.startswith(_NEG_PREFIX):
        neg_body = body[len(_NEG_PREFIX):].strip()
    elif body.endswith(" is true.") and not _NEGATION_TOKENS.search(body):
        neg_body = body[:-len(" is true.")] + " is false."
    elif body.endswith(" is false.") and not _NEGATION_TOKENS.search(body):
        neg_body = body[:-len(" is false.")] + " is true."
    else:
        neg_body = _NEG_PREFIX + body

    rebuilt = [neg_body]
    if false_line is not None:
        rebuilt.append(f"True criterion: {false_line}")
    if true_line is not None:
        rebuilt.append(f"False criterion: {true_line}")
    return "\n".join(rebuilt)


def validate_negation_pair(pos_row: Mapping[str, Any], neg_row: Mapping[str, Any]) -> None:
    """Validate that (pos_row, neg_row) is a clean, unambiguous Noul polarity pair."""
    if pos_row.get("primitive") != "noul" or neg_row.get("primitive") != "noul":
        raise ValueError("Negation pairs require primitive == 'noul'")
    if pos_row.get("context") != neg_row.get("context"):
        raise ValueError("Negation pair context must remain identical")
    q_pos = pos_row.get("question", "")
    q_neg = neg_row.get("question", "")
    if not q_neg.strip() or _norm_text(q_pos) == _norm_text(q_neg):
        raise ValueError("Negated question must be non-empty and distinct from positive question")
    if (_NEG_PREFIX + _NEG_PREFIX) in q_neg or re.search(r"\bnot\s+not\b", q_neg, re.I):
        raise ValueError(f"Malformed double negation detected: {q_neg!r}")

    t_pos = pos_row.get("target")
    t_neg = neg_row.get("target")
    if (t_pos is None) != (t_neg is None):
        raise ValueError("Negation pair target presence mismatch")
    if t_pos is not None:
        v_pos = float(t_pos["value"])
        v_neg = float(t_neg["value"])
        if not math.isclose(v_pos + v_neg, 1.0, abs_tol=1e-9):
            raise ValueError(f"Negation pair target probabilities must sum to 1 (got {v_pos} + {v_neg})")


def build_noul_negation_view(row: Mapping[str, Any], *, view_suffix: str = "neg") -> OrbitView:
    """Create and validate a polarity-negated partner view for a `noul` row."""
    if row["primitive"] != "noul":
        raise ValueError(f"build_noul_negation_view requires primitive == 'noul', got {row['primitive']!r}")
    parent_hash = canonical_parent_hash(row)
    neg_q = negate_noul_question(row["question"])
    target = row.get("target")
    if target is None:
        neg_target = None
    else:
        val = target["value"]
        neg_val: bool | float = (not val) if type(val) is bool else max(0.0, min(1.0, 1.0 - float(val)))
        neg_target = {"kind": "binary", "value": neg_val}
    neg_row = _stamp_view_row(
        row,
        parent_hash=parent_hash,
        transform="negation",
        suffix=view_suffix,
        question=neg_q,
        target=neg_target,
        keep_target=target is None,
    )
    validate_negation_pair(row, neg_row)
    return OrbitView(
        row=neg_row,
        parent_hash=parent_hash,
        transform="negation",
        perm=(),
        inv_perm=(),
        polarity=-1,
    )


def _deterministic_rng(seed: int, parent_hash: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{parent_hash}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def generate_orbit_views(
    row: Mapping[str, Any],
    *,
    seed: int = 42,
    num_views: int = 4,
    include_state_embed: bool = True,
    include_reword: bool = True,
    include_negation: bool = True,
) -> list[OrbitView]:
    """Deterministically generate Symmetry v1.1 orbit views for a canonical parent row.

    Invariants:
    - Reproducible for fixed (seed, canonical_parent_hash(row)).
    - First view is ALWAYS the canonical identity view.
    - Ordered `Score` levels are NEVER permuted under any view.
    - `Noul` rows produce validated (positive, negative) polarity pairs.
    """
    if num_views < 1:
        raise ValueError(f"num_views must be >= 1, got {num_views}")
    primitive = row["primitive"]
    parent_hash = canonical_parent_hash(row)
    rng = _deterministic_rng(seed, parent_hash)

    if primitive == "noul":
        id_row = _stamp_view_row(row, parent_hash=parent_hash, transform="identity", suffix="")
        views = [OrbitView(row=id_row, parent_hash=parent_hash, transform="identity", perm=(), inv_perm=(), polarity=1)]
        if include_negation and num_views >= 2:
            views.append(build_noul_negation_view(row))
        return views[:num_views]

    options = row.get("options", [])
    k = len(options)
    identity = tuple(range(k))
    id_row = _stamp_view_row(row, parent_hash=parent_hash, transform="identity", suffix="")
    views = [
        OrbitView(
            row=id_row,
            parent_hash=parent_hash,
            transform="identity",
            perm=identity,
            inv_perm=identity,
            polarity=1,
        )
    ]
    if num_views == 1:
        return views

    if primitive == "score":
        # Ordered Score levels are NEVER permuted!
        if include_state_embed and len(views) < num_views:
            style = LIST_STYLES[rng.randrange(len(LIST_STYLES))]
            views.append(embed_options_in_state(row, style=style, perm=identity))
        if include_reword and len(views) < num_views:
            tpl_idx = rng.randrange(len(REWORD_TEMPLATES))
            views.append(reword_options(row, template_index=tpl_idx, perm=identity))
        return views[:num_views]

    # Choice primitive: build diverse orbit views with exact inverse maps.
    seen_perms: set[tuple[int, ...]] = {identity}
    if k >= 2 and len(views) < num_views:
        rev_perm = tuple(reversed(identity))
        seen_perms.add(rev_perm)
        views.append(permute_choice_row(row, rev_perm, view_suffix="rev"))

    def _sample_perm() -> tuple[int, ...]:
        if k <= 1:
            return identity
        for _ in range(16):
            cand = list(identity)
            rng.shuffle(cand)
            cand_t = tuple(cand)
            if cand_t not in seen_perms:
                seen_perms.add(cand_t)
                return cand_t
        # Fallback cyclic shift
        shift = (len(seen_perms)) % k
        return tuple((i + shift) % k for i in range(k))

    if include_state_embed and len(views) < num_views:
        style = LIST_STYLES[rng.randrange(len(LIST_STYLES))]
        views.append(embed_options_in_state(row, style=style, perm=_sample_perm()))

    if include_reword and len(views) < num_views:
        tpl_idx = rng.randrange(len(REWORD_TEMPLATES))
        views.append(reword_options(row, template_index=tpl_idx, perm=_sample_perm()))

    extra_idx = 0
    while len(views) < num_views and k >= 2:
        if len(seen_perms) >= math.factorial(min(k, 7)):
            style = LIST_STYLES[extra_idx % len(LIST_STYLES)]
            views.append(
                embed_options_in_state(
                    row,
                    style=style,
                    perm=_sample_perm(),
                    view_suffix=f"se_{style}_{extra_idx}",
                )
            )
        else:
            perm = _sample_perm()
            views.append(permute_choice_row(row, perm, view_suffix=f"p{extra_idx}"))
        extra_idx += 1

    return views[:num_views]


def deduplicate_parents(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate rows by canonical parent hash before any split or view generation."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for row in rows:
        p_hash = canonical_parent_hash(row)
        copied = copy.deepcopy(dict(row))
        provenance = dict(copied.get("provenance") or {})
        provenance["parent_hash"] = p_hash
        copied["provenance"] = provenance
        if p_hash in seen:
            duplicates.append(copied)
        else:
            seen.add(p_hash)
            unique.append(copied)
    return unique, duplicates


def assign_parent_splits(
    rows: Sequence[Mapping[str, Any]],
    *,
    ratios: Mapping[str, float] | None = None,
    seed: int = 42,
    deduplicate: bool = True,
) -> ParentSplitResult:
    """Assign parents to train/dev/probcal/final BEFORE generating orbit views.

    Uses union-find across both `canonical_parent_hash` and `group_id` so related items
    or duplicate parents can never cross split boundaries.
    """
    split_ratios = dict(ratios or {"train": 0.70, "dev": 0.10, "probcal": 0.10, "final": 0.10})
    if not split_ratios:
        raise ValueError("ratios must not be empty")
    for name, val in split_ratios.items():
        if name not in VALID_SPLITS:
            raise ValueError(f"Unknown split {name!r}; expected subset of {VALID_SPLITS}")
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Split ratio for {name!r} must be finite and >= 0")
    total_ratio = sum(split_ratios.values())
    if not math.isclose(total_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    if deduplicate:
        working, dups = deduplicate_parents(rows)
        dedup_count = len(dups)
    else:
        working = []
        for row in rows:
            copied = copy.deepcopy(dict(row))
            provenance = dict(copied.get("provenance") or {})
            provenance["parent_hash"] = canonical_parent_hash(row)
            copied["provenance"] = provenance
            working.append(copied)
        dedup_count = 0

    n = len(working)
    if n == 0:
        return ParentSplitResult(
            splits={name: [] for name in split_ratios},
            parent_to_split={},
            deduplicated_count=dedup_count,
        )

    # Union-find linking rows sharing either group_id OR canonical parent_hash.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_group: dict[str, int] = {}
    by_hash: dict[str, int] = {}
    for idx, row in enumerate(working):
        gid = str(row.get("group_id") or row.get("id") or idx)
        ph = row["provenance"]["parent_hash"]
        if gid in by_group:
            union(idx, by_group[gid])
        else:
            by_group[gid] = idx
        if ph in by_hash:
            union(idx, by_hash[ph])
        else:
            by_hash[ph] = idx

    clusters_map: dict[int, list[int]] = {}
    for idx in range(n):
        clusters_map.setdefault(find(idx), []).append(idx)

    # Deterministic cluster ordering keyed by min parent_hash before seeded shuffle.
    clusters = sorted(
        clusters_map.values(),
        key=lambda idxs: min(working[i]["provenance"]["parent_hash"] for i in idxs),
    )
    rng = random.Random(seed)
    rng.shuffle(clusters)

    active_splits = [name for name, r in split_ratios.items() if r > 0.0]
    total_clusters = len(clusters)
    # Allocate counts cleanly using largest-remainder method.
    raw_counts = {name: split_ratios[name] * total_clusters for name in active_splits}
    counts = {name: int(math.floor(raw_counts[name])) for name in active_splits}
    remainder = total_clusters - sum(counts.values())
    order_rem = sorted(active_splits, key=lambda name: -(raw_counts[name] - counts[name]))
    for name in order_rem[:remainder]:
        counts[name] += 1

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in split_ratios}
    parent_to_split: dict[str, str] = {}
    cursor = 0
    for name in active_splits:
        take = counts[name]
        for cluster in clusters[cursor:cursor + take]:
            for idx in cluster:
                row = working[idx]
                row["split"] = name
                ph = row["provenance"]["parent_hash"]
                parent_to_split[ph] = name
                splits[name].append(row)
        cursor += take

    verify_no_split_leakage([r for bucket in splits.values() for r in bucket])
    return ParentSplitResult(
        splits=splits,
        parent_to_split=parent_to_split,
        deduplicated_count=dedup_count,
    )


def verify_no_split_leakage(items: Sequence[OrbitView | Mapping[str, Any]]) -> None:
    """Assert that NO canonical parent hash or group_id appears in more than one split."""
    parent_splits: dict[str, str] = {}
    group_splits: dict[str, str] = {}
    for item in items:
        row = item.row if isinstance(item, OrbitView) else item
        split = row.get("split")
        if split is None:
            raise ValueError(f"Row {row.get('id')!r} has split=None")
        p_hash = (
            item.parent_hash
            if isinstance(item, OrbitView)
            else (row.get("provenance") or {}).get("parent_hash") or canonical_parent_hash(row)
        )
        prev_p = parent_splits.setdefault(p_hash, split)
        if prev_p != split:
            raise ValueError(f"Parent hash {p_hash[:12]} leaks across splits {prev_p!r} and {split!r}")
        gid = row.get("group_id")
        if gid is not None:
            prev_g = group_splits.setdefault(str(gid), split)
            if prev_g != split:
                raise ValueError(f"Group {gid!r} leaks across splits {prev_g!r} and {split!r}")
