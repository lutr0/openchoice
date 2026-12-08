"""HTTP adapter for local OpenChoice `/v1/systemone` servers (v1 & v2).

Supports Choice, Score, and Noul primitives, multi-question shared-state
batching (e.g. all 15 questions of a Paperclip document in one request!),
exact wall-clock latency tracking, and input-token accounting.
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


def _build_systemone_question(q: EvalQuestion) -> dict[str, Any]:
    if q.question_type == "choice":
        return {
            "type": "choice",
            "instructions": q.instructions,
            "criteria": dict(q.options),
        }
    if q.question_type == "score":
        ordered_levels = [q.options[str(i)] for i in range(len(q.options))]
        return {
            "type": "score",
            "instructions": q.instructions,
            "criteria": ordered_levels,
        }
    if q.question_type == "noul":
        return {
            "type": "noul",
            "instructions": q.instructions,
            "criteria": {
                "true": q.options["yes"],
                "false": q.options["no"],
            },
        }
    raise ValueError(f"Unsupported question_type {q.question_type!r}")


def _parse_systemone_answer(q: EvalQuestion, ans: Any) -> QuestionPrediction:
    if not isinstance(ans, dict):
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=None,
            error="missing_or_invalid_answer_object",
        )
    if ans.get("type") != q.question_type:
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=None,
            error=f"answer_type_mismatch:expected={q.question_type},got={ans.get('type')}",
        )

    try:
        if q.question_type == "noul":
            raw_noul = ans["noul"]
            if isinstance(raw_noul, bool) or not isinstance(raw_noul, (int, float)):
                raise ValueError("noul field must be float")
            p_yes = float(raw_noul)
            probs = {"no": 1.0 - p_yes, "yes": p_yes}
            raw_conf = abs(2.0 * p_yes - 1.0)
        elif q.question_type == "choice":
            raw_probs = ans["probabilities"]
            if not isinstance(raw_probs, dict):
                raise ValueError("choice probabilities must be dict")
            probs = {str(k): float(v) for k, v in raw_probs.items()}
            raw_conf = float(ans["confidence"]) if "confidence" in ans and ans["confidence"] is not None else None
        elif q.question_type == "score":
            if "probabilities" in ans and isinstance(ans["probabilities"], dict):
                probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
            elif "supports" in ans and isinstance(ans["supports"], dict):
                # Fallback if server is explicitly configured in independent mode
                sup = {str(k): float(v) for k, v in ans["supports"].items()}
                tot = sum(sup.values())
                probs = {k: (v / tot if tot > 0 else 1.0 / len(sup)) for k, v in sup.items()}
            else:
                raise ValueError("score answer missing probabilities")
            raw_conf = float(ans["confidence"]) if "confidence" in ans and ans["confidence"] is not None else None
        else:
            raise ValueError(f"Unsupported question_type {q.question_type!r}")
    except (KeyError, TypeError, ValueError) as exc:
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=None,
            error=f"parse_error:{exc}",
        )

    decline_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id is not None else 0.0
    return QuestionPrediction(
        question_id=q.question_id,
        option_probs=probs,
        decline_prob=decline_p,
        raw_confidence=raw_conf,
        error=None,
    )


class OpenChoiceHttpAdapter(DecisionAdapter):
    """Client adapter for local OpenChoice `/v1/systemone` HTTP endpoints."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8768",
        *,
        model: str = "openchoice-latest",
        api_key: str | None = None,
        name: str | None = None,
        timeout_s: float = 120.0,
        max_questions_per_batch: int = 64,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model_id = model
        self.name = name or f"openchoice_http({model})"
        self.api_key = os.environ.get("OPENCHOICE_API_KEY") if api_key is None else api_key
        self.timeout_s = timeout_s
        self.max_questions_per_batch = max(1, max_questions_per_batch)

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        q_preds: dict[str, QuestionPrediction] = {}
        total_latency_ms = 0.0
        total_input_tokens = 0
        total_output_tokens = 0
        total_billing = 0
        resolved_model = self.model_id
        world_error: str | None = None

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        questions = list(world.questions)
        for start in range(0, len(questions), self.max_questions_per_batch):
            chunk = questions[start : start + self.max_questions_per_batch]
            body = {
                "state": world.state,
                "model": self.model_id,
                "questions": {q.question_id: _build_systemone_question(q) for q in chunk},
            }
            payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint}/v1/systemone",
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
                err_msg = f"connection_error:{type(exc).__name__}:{exc}"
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
                err_msg = f"http_{status}:{raw_text[:200]}"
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
                err_msg = f"invalid_json_response:{exc}"
                world_error = world_error or err_msg
                for q in chunk:
                    q_preds[q.question_id] = QuestionPrediction(
                        question_id=q.question_id,
                        option_probs=None,
                        error=err_msg,
                    )
                continue

            resolved_model = str(parsed.get("model") or resolved_model)
            usage = parsed.get("usage") or {}
            total_input_tokens += int(usage.get("input_tokens") or 0)
            total_output_tokens += int(usage.get("output_tokens") or 0)
            total_billing += int(usage.get("billing_units") or 0)

            answers = parsed.get("answers") or {}
            for q in chunk:
                q_preds[q.question_id] = _parse_systemone_answer(q, answers.get(q.question_id))

        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=resolved_model,
            question_predictions=q_preds,
            latency_ms=total_latency_ms,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            billing_units=total_billing,
            estimated_cost_usd=0.0,
            error=world_error,
        )
