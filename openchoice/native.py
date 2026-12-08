"""Torch-free native prompt and row contract shared by serving and training.

Prompt layout keeps ``Evidence`` strictly first, before the question and any
options, so every question and view over the same state shares an exact
token-ID prefix (see ``plan.py``).
"""

import json
import string

from .inference import Decision, UnsupportedDecision

# Single-token option aliases: A..Z then a..z (v1 used only A..Z).
ALIASES = string.ascii_uppercase + string.ascii_lowercase
MAX_ALIASES = len(ALIASES)
MAX_SLOT_TOKENS = 255
CHOICE_INSTRUCTION = "Choose the option alias."
SCORE_CATEGORICAL_INSTRUCTION = "Choose the alias of the rubric level the evidence supports."
SUPPORT_INSTRUCTION = "Does the evidence support this decision? Answer Yes or No."
# categorical: one forward over lettered rubric levels, raw alias logits.
# independent: one Yes/No forward per level, unnormalized supports.
# legacy: v0.2 per-level logsigmoid values (v1 packages only).
SCORE_MODES = ("categorical", "independent", "legacy")


def quote(value: str) -> str:
    """JSON strings with literal native control-token delimiters disabled."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")


def alias_labels(count, slot_tokens=None):
    """Distinct alias strings for ``count`` options.

    Defaults to A..Z, a..z (1–52). A package manifest may instead declare up to
    255 dedicated slot tokens, used verbatim in order.
    """
    if slot_tokens is not None:
        slot_tokens = list(slot_tokens)
        if len(slot_tokens) > MAX_SLOT_TOKENS or len(set(slot_tokens)) != len(slot_tokens):
            raise ValueError("Slot tokens must be at most 255 distinct strings")
        if not 1 <= count <= len(slot_tokens):
            raise UnsupportedDecision(f"Native backend supports 1–{len(slot_tokens)} options")
        return slot_tokens[:count]
    if not 1 <= count <= MAX_ALIASES:
        raise UnsupportedDecision(f"Native backend supports 1–{MAX_ALIASES} options")
    return list(ALIASES[:count])


def _template_text(processor):
    for owner in (processor, getattr(processor, "tokenizer", None)):
        template = getattr(owner, "chat_template", None) if owner is not None else None
        if isinstance(template, dict):
            template = "\n".join(str(value) for value in template.values())
        if isinstance(template, str):
            return template
    return None


def chat_template_kwargs(processor) -> dict:
    """``enable_thinking=False`` only for templates that read that variable.

    Templates that know the flag (Qwen 3.x) keep their non-thinking prompt;
    templates that do not (Gemma) get no stray keyword argument.
    """
    cached = getattr(processor, "_openchoice_template_kwargs", None)
    if cached is not None:
        return dict(cached)
    template = _template_text(processor)
    kwargs = {"enable_thinking": False} if template is None or "enable_thinking" in template else {}
    try:
        setattr(processor, "_openchoice_template_kwargs", dict(kwargs))
    except (AttributeError, TypeError):
        pass
    return kwargs


def _apply_template(processor, messages):
    kwargs = chat_template_kwargs(processor)
    try:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        if not kwargs:
            raise
        # The processor's signature rejects the flag outright.
        try:
            setattr(processor, "_openchoice_template_kwargs", {})
        except (AttributeError, TypeError):
            pass
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def render_decision_prompt(processor, row, candidates, aliases=False, *, labels=None, instruction=None):
    """The native prompt contract, shared by training and exact-logit GGUF readers.

    ``labels`` overrides the alias strings (default A..Z, then a..z);
    ``instruction`` overrides the closing instruction (e.g. categorical Score).
    With defaults the rendering is byte-identical to the v1 contract.
    """
    body = "Evidence: " + quote(row["context"]) + "\nQuestion: " + quote(row["question"]) + "\n"
    endpoints = []
    if candidates:
        if aliases:
            labels = alias_labels(len(candidates)) if labels is None else list(labels)
            if len(labels) < len(candidates):
                raise ValueError("Not enough alias labels for the candidates")
        body += "Options:\n" if aliases or len(candidates) > 1 else "Candidate:\n"
        for i, candidate in enumerate(candidates):
            if aliases:
                body += labels[i] + ": "
            body += quote(candidate)
            endpoints.append(len(body))
            body += "\n"
    if instruction is None:
        instruction = CHOICE_INSTRUCTION if aliases else SUPPORT_INSTRUCTION
    body += instruction
    content = [{"type": "image"} for _ in row.get("assets", [])]
    content.append({"type": "text", "text": body})
    rendered = _apply_template(processor, [{"role": "user", "content": content}])
    if rendered.count(body) != 1:
        raise RuntimeError("Native template did not preserve the constructed input")
    start = rendered.index(body)
    return rendered, [start + end for end in endpoints]


def native_answer_ids(tokenizer, rendered, answers):
    """Require distinct single-token answers in their actual rendered context."""
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    ids = []
    for answer in answers:
        completed = tokenizer.encode(rendered + answer, add_special_tokens=False)
        if completed[:-1] != prefix or len(completed) != len(prefix) + 1:
            raise ValueError(f"Native answer {answer!r} is not one token in actual prompt context")
        ids.append(completed[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("Native answer aliases are not distinct")
    return ids


def decision_row(state: str, decision: Decision, *, max_choice=26, max_score=10) -> dict:
    """Validated native row; limits default to the v1 package capabilities."""
    primitive = decision.primitive
    if primitive not in {"choice", "score", "noul"}:
        raise UnsupportedDecision("Unknown native decision primitive")
    count = len(decision.options)
    if primitive == "choice" and not 1 <= count <= max_choice:
        raise UnsupportedDecision(f"Native backend supports 1–{max_choice} Choice options; menus are never cropped or sharded")
    if primitive == "score" and not 1 <= count <= max_score:
        raise UnsupportedDecision(f"Native backend supports 1–{max_score} Score levels")
    if primitive == "noul" and count != 2:
        raise UnsupportedDecision("Native Noul requires true/false response slots")
    if primitive != "noul" and any(not text.strip() for text in decision.options):
        raise UnsupportedDecision("Native backend requires nonblank option descriptions")
    question = decision.instructions or {
        "choice": "Choose the matching option.",
        "score": "Evaluate the evidence against the criterion.",
        "noul": "The statement in the state is true.",
    }[primitive]
    if not question.strip():
        raise UnsupportedDecision("Native backend requires nonblank instructions")
    if primitive == "noul":
        question = noul_question(question, decision.true_criterion, decision.false_criterion)
    return {
        "schema_version": "openchoice-decision-v1", "id": "request", "group_id": "request",
        "source_id": "http", "split": "probe", "primitive": primitive, "family": "serving", "view": "base",
        "context": state, "question": question,
        "options": [] if primitive == "noul" else [
            {"id": str(index), "text": text} for index, text in enumerate(decision.options)
        ],
        "target": None, "target_mask": False, "provenance": {"source": "http-request"},
    }


def noul_question(statement, true_criterion=None, false_criterion=None) -> str:
    """Native Noul question text: statement plus any explicit criteria."""
    question = statement
    for label, criterion in (("True", true_criterion), ("False", false_criterion)):
        if criterion is not None:
            question += f"\n{label} criterion: {quote(criterion)}"
    return question
