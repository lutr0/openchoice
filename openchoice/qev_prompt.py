"""Torch-free ``qev-labels-v2`` prompt contract shared by serving, training, and benchmarking.

Matches Base Labs / OmniJev ``OneJev@81ce62f1`` (used by ``baselabs/elephant-1``,
``baselabs/groundhog-1``, and ``baselabs/bison-1``) byte-for-byte so PyTorch
training/evaluation and ``llama.cpp`` GGUF serving tokenize identical prefixes
and suffixes.

Prompt layout keeps ``<state>...</state>\\n\\n`` strictly first inside the user turn
so every question and symmetry view over one state shares an exact token-ID
prefix ending immediately before the question suffix.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from .inference import UnsupportedDecision
from .native import _apply_template

PROMPT_VERSION = "qev-labels-v2"

SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NOT_ONE_TOKEN = frozenset({
    "BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ",
    "GJ", "GK", "GQ", "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ",
})
SLOT_LABELS: tuple[str, ...] = tuple(
    list(LETTERS)
    + [a + b for a in LETTERS for b in LETTERS if (a + b) not in _NOT_ONE_TOKEN][: 256 - len(LETTERS)]
)
MAX_SLOTS = len(SLOT_LABELS)

NOUL_DEFAULT_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
NOUL_DEFAULT_TRUE = "the statement is true / the answer is yes"
NOUL_DEFAULT_FALSE = "the statement is false / the answer is no"
CHOICE_DEFAULT_INSTRUCTIONS = "Which option applies to the state?"
SCORE_DEFAULT_INSTRUCTIONS = "Which level describes the state?"


def render_entry(entry: Any) -> str:
    """Render an instruction or option description as text."""
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    return json.dumps(entry, ensure_ascii=False, indent=2)


def render_state(state: Any) -> str:
    """Render a state payload (str or JSON structure) without mutation."""
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=2)


def qev_state_block(state: Any) -> str:
    """Shared state prefix block inside the user turn."""
    return f"<state>\n{render_state(state)}\n</state>\n\n"


def qev_slot_labels(count: int, slot_tokens: Sequence[str] | None = None) -> list[str]:
    """Return ``count`` uppercase slot labels matching ``qev-labels-v2``."""
    pool = list(slot_tokens) if slot_tokens is not None else list(SLOT_LABELS)
    if not 1 <= count <= len(pool):
        raise UnsupportedDecision(f"qev-labels-v2 supports 1–{len(pool)} options, got {count}")
    return pool[:count]


def _options_block(
    letters: Sequence[str],
    names: Sequence[str | None],
    descriptions: Sequence[Any],
) -> str:
    lines: list[str] = []
    for letter, name, desc in zip(letters, names, descriptions, strict=True):
        text = render_entry(desc)
        if name is None or (text and text == name):
            lines.append(f"{letter}. {text or name or ''}")
        elif text:
            lines.append(f"{letter}. {name}: {text}")
        else:
            lines.append(f"{letter}. {name}")
    return "\n".join(lines)


def render_qev_suffix(
    primitive: str,
    instructions: str | None,
    names: Sequence[str | None],
    descriptions: Sequence[Any],
    *,
    slot_tokens: Sequence[str] | None = None,
) -> tuple[str, list[str]]:
    """Render one decision suffix and its corresponding answer slot strings."""
    if primitive not in {"choice", "score", "noul"}:
        raise UnsupportedDecision(f"Unknown primitive {primitive!r}")
    if len(names) != len(descriptions):
        raise ValueError("names and descriptions must have identical length")
    if not names:
        raise UnsupportedDecision("qev-labels-v2 requires at least one option")

    letters = qev_slot_labels(len(names), slot_tokens=slot_tokens)
    instr = render_entry(instructions)
    if not instr:
        instr = {
            "choice": CHOICE_DEFAULT_INSTRUCTIONS,
            "score": SCORE_DEFAULT_INSTRUCTIONS,
            "noul": NOUL_DEFAULT_INSTRUCTIONS,
        }[primitive]

    header = "Rate the state:" if primitive == "score" else "Question:"
    answer_template = (
        "Answer with one letter: {letters}."
        if len(letters) <= len(LETTERS)
        else "Answer with one label: {letters}."
    )
    suffix = (
        f"{header} {instr}\n\n"
        f"Options:\n{_options_block(letters, names, descriptions)}\n\n"
        + answer_template.format(letters=", ".join(letters))
    )
    return suffix, letters


def render_qev_split(
    processor: Any,
    state: Any,
    primitive: str,
    instructions: str | None,
    names: Sequence[str | None],
    descriptions: Sequence[Any],
    *,
    slot_tokens: Sequence[str] | None = None,
    num_images: int = 0,
) -> tuple[str, str, list[str]]:
    """Apply chat template and split cleanly at the end of ``<state>...</state>\\n\\n``.

    Returns ``(head, tail, answer_labels)`` where ``head + tail`` is the full
    rendered prompt with generation prompt appended, and ``head`` ends right
    before the question suffix so every question over ``state`` shares ``head``.
    When ``num_images > 0``, ``num_images`` multimodal image placeholders are
    placed ahead of ``<state>...</state>`` in the user message.
    """
    if num_images < 0:
        raise ValueError("num_images must be non-negative")
    suffix, letters = render_qev_suffix(
        primitive,
        instructions,
        names,
        descriptions,
        slot_tokens=slot_tokens,
    )
    user_text = qev_state_block(state) + suffix
    if num_images > 0:
        user_content: Any = [{"type": "image"} for _ in range(num_images)] + [
            {"type": "text", "text": user_text}
        ]
    else:
        user_content = user_text
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    rendered = _apply_template(processor, messages)
    try:
        cut = rendered.rindex(suffix)
    except ValueError as exc:
        raise RuntimeError("Chat template did not preserve the qev-labels-v2 suffix") from exc
    return rendered[:cut], rendered[cut:], letters
