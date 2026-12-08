"""Adapter & official reference constants for Google's Gemini Decisions API.

Connects cleanly to `POST https://generativelanguage.googleapis.com/v1beta/decisions`
for `gemini-decision-1` when `GEMINI_API_KEY` is configured:
  - Fails cleanly with an explicit, actionable `GeminiUnconfiguredError` when
    `GEMINI_API_KEY` is absent (never silently fakes live results).
  - Supports multi-question shared-input batching up to 1,000 questions/call.
  - Tracks exact wall-clock `latency_ms` and billed `inputTokenCount`
    (`outputTokenCount == 0` for Gemini Decisions API).
  - Exports verified published leaderboard reference constants for
    `gemini-decision-1`, `bison-1`, and `mammoth-1`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
import urllib.error
import urllib.request

from ..tasks.schema import EvalQuestion, EvalWorld
from .base import DecisionAdapter, QuestionPrediction, WorldPrediction, current_peak_rss_mb

GEMINI_DECISIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"
GEMINI_DECISION_MODEL = "gemini-decision-1"

# Official published leaderboard reference constants (Nov/Dec 2026):
GEMINI_DECISION_1_AA_V21: float = 66.0
GEMINI_DECISION_1_JEVBENCH231_CORRECT: int = 213
GEMINI_DECISION_1_JEVBENCH231_TOTAL: int = 231
GEMINI_DECISION_1_JEVBENCH231_PCT: float = 92.2
GEMINI_DECISION_1_JEVBENCH231_ACC: float = 213 / 231
GEMINI_DECISION_1_REPORTED_LATENCY_MS: float = 211.0
GEMINI_DECISION_1_USD_PER_1M_TASKS: float = 345.0

BISON_1_AA_V21: float = 76.0
BISON_1_AA_V21_UNROUNDED: float = 75.9
MAMMOTH_1_AA_V21: float = 71.4

OFFICIAL_DECISION_REFERENCES: dict[str, dict[str, Any]] = {
    "gemini-decision-1": {
        "aa_v21": GEMINI_DECISION_1_AA_V21,
        "jevbench231_pct": GEMINI_DECISION_1_JEVBENCH231_PCT,
        "jevbench231_correct": GEMINI_DECISION_1_JEVBENCH231_CORRECT,
        "jevbench231_total": GEMINI_DECISION_1_JEVBENCH231_TOTAL,
        "latency_ms": GEMINI_DECISION_1_REPORTED_LATENCY_MS,
        "usd_per_1m_tasks": GEMINI_DECISION_1_USD_PER_1M_TASKS,
    },
    "bison-1": {
        "aa_v21": BISON_1_AA_V21,
        "aa_v21_unrounded": BISON_1_AA_V21_UNROUNDED,
    },
    "mammoth-1": {
        "aa_v21": MAMMOTH_1_AA_V21,
    },
}


class GeminiUnconfiguredError(RuntimeError):
    """Raised when `GEMINI_API_KEY` is missing for live `gemini-decision-1` calls."""


def _build_gemini_question(q: EvalQuestion) -> dict[str, Any]:
    if q.question_type == "choice":
        return {
            "type": "choice",
            "instructions": q.instructions,
            "criteria": dict(q.options),
        }
    if q.question_type == "score":
        # Gemini Decisions API `score` accepts mapped level keys -> rubric descriptions
        return {
            "type": "score",
            "instructions": q.instructions,
            "criteria": {str(i): q.options[str(i)] for i in range(len(q.options))},
        }
    if q.question_type == "noul":
        return {
            "type": "noul",
            "instructions": (
                f"{q.instructions}\n"
                f"(Yes/True criterion: {q.options['yes']} | No/False criterion: {q.options['no']})"
            ),
        }
    raise ValueError(f"Unsupported question_type {q.question_type!r}")


def _parse_gemini_answer(q: EvalQuestion, ans: Any) -> QuestionPrediction:
    if not isinstance(ans, dict):
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=None,
            error="missing_gemini_answer_entry",
        )
    try:
        raw_conf = (
            float(ans["confidence"])
            if "confidence" in ans and ans["confidence"] is not None
            else None
        )
        if q.question_type == "noul":
            p_yes = float(ans["noul"])
            probs = {"no": 1.0 - p_yes, "yes": p_yes}
        elif q.question_type in ("choice", "score"):
            raw_probs = ans.get("probabilities")
            if not isinstance(raw_probs, dict):
                raise ValueError("missing probabilities dict in Gemini response")
            probs = {str(k): float(v) for k, v in raw_probs.items()}
        else:
            raise ValueError(f"Unsupported question_type {q.question_type!r}")
    except (KeyError, TypeError, ValueError) as exc:
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=None,
            error=f"gemini_parse_error:{exc}",
        )

    decline_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id is not None else 0.0
    return QuestionPrediction(
        question_id=q.question_id,
        option_probs=probs,
        decline_prob=decline_p,
        raw_confidence=raw_conf,
        error=None,
    )


class GeminiDecisionsAdapter(DecisionAdapter):
    """REST client for Google's Gemini Decisions API (`gemini-decision-1`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = GEMINI_DECISION_MODEL,
        endpoint: str = GEMINI_DECISIONS_ENDPOINT,
        name: str = "gemini-decision-1",
        timeout_s: float = 120.0,
        max_questions_per_batch: int = 1000,
        input_usd_per_1m_tokens: float = 0.50,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise GeminiUnconfiguredError(
                "GEMINI_API_KEY is not set in the environment. Configure GEMINI_API_KEY "
                "to run live `gemini-decision-1` calls, or compare against the built-in "
                "published `gemini-decision-1` reference constants (AA v2.1 = 66.0, "
                "JevBench-231 = 92.2% / 213 of 231)."
            )
        self._api_key = resolved_key
        self.model_id = model
        self.endpoint = endpoint
        self.name = name
        self.timeout_s = timeout_s
        self.max_questions_per_batch = max(1, min(1000, max_questions_per_batch))
        self.input_usd_per_1m_tokens = input_usd_per_1m_tokens

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        q_preds: dict[str, QuestionPrediction] = {}
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        world_error: str | None = None

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        questions = list(world.questions)
        for start in range(0, len(questions), self.max_questions_per_batch):
            chunk = questions[start : start + self.max_questions_per_batch]
            body = {
                "model": self.model_id,
                "input": world.state_text(),
                "questions": {q.question_id: _build_gemini_question(q) for q in chunk},
            }
            payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers=headers,
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = resp.status
                    raw_text = resp.read().decode("utf-8", errors="replace")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except urllib.error.HTTPError as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status = exc.code
                raw_text = exc.read().decode("utf-8", errors="replace")
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += elapsed_ms
                err_msg = f"gemini_network_error:{type(exc).__name__}:{exc}"
                world_error = world_error or err_msg
                for q in chunk:
                    q_preds[q.question_id] = QuestionPrediction(
                        question_id=q.question_id,
                        option_probs=None,
                        error=err_msg,
                    )
                continue

            total_latency_ms += elapsed_ms
            if status != 200:
                err_msg = f"gemini_http_{status}:{raw_text[:200]}"
                world_error = world_error or err_msg
                for q in chunk:
                    q_preds[q.question_id] = QuestionPrediction(
                        question_id=q.question_id,
                        option_probs=None,
                        error=err_msg,
                    )
                continue

            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                err_msg = f"gemini_invalid_json:{exc}"
                world_error = world_error or err_msg
                for q in chunk:
                    q_preds[q.question_id] = QuestionPrediction(
                        question_id=q.question_id,
                        option_probs=None,
                        error=err_msg,
                    )
                continue

            usage = parsed.get("usageMetadata") or {}
            total_input_tokens += int(usage.get("inputTokenCount") or 0)
            total_output_tokens += int(usage.get("outputTokenCount") or 0)
            answers = parsed.get("answers") or {}
            for q in chunk:
                q_preds[q.question_id] = _parse_gemini_answer(q, answers.get(q.question_id))

        est_cost = (total_input_tokens / 1_000_000.0) * self.input_usd_per_1m_tokens
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=q_preds,
            latency_ms=total_latency_ms,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            billing_units=total_input_tokens,
            estimated_cost_usd=est_cost,
            error=world_error,
        )
