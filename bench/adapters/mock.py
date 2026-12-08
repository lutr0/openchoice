"""Deterministic mock adapters for strict mathematical & Gate-0 verification.

Provides five analytical adapters:
  - `OraclePerfectAdapter`: Assigns `confidence` (default `1.0`) to gold option -> `100.0`.
  - `UniformAdapter`: Assigns `1/K` to every option without reading gold -> `50*(1 + 1/K^2)`.
  - `OverconfidentAdapter`: Controlled accuracy + sharp `0.99` (or `1.0`) confidence,
    exposing how uncalibrated confidence crushes AA Decision Score & Paperclip products.
  - `BiasedOrderAdapter`: Injects position-0 / `"yes"` acquiescence bias so semantic
    winners flip across permuted & negated `AA-Symmetry v1.1` forms.
  - `AlwaysDeclineAdapter`: Places `1.0` mass on `decline_option_id` whenever present
    -> exact `50.0` Decision Score on Omniscience & HLE-MC.
"""

from __future__ import annotations

import math
import random

from ..tasks.schema import EvalQuestion, EvalWorld
from .base import DecisionAdapter, QuestionPrediction, WorldPrediction, current_peak_rss_mb


def _estimate_tokens(world: EvalWorld) -> int:
    text_len = len(world.state_text()) + sum(
        len(q.instructions) + sum(len(v) for v in q.options.values()) for q in world.questions
    )
    return max(1, text_len // 4)


class OraclePerfectAdapter(DecisionAdapter):
    """Perfect oracle adapter placing `confidence` (default 1.0) on `gold_option_id`."""

    def __init__(self, *, confidence: float = 1.0, name: str = "mock_perfect") -> None:
        if not (0.5 <= confidence <= 1.0):
            raise ValueError("OraclePerfectAdapter confidence must be in [0.5, 1.0]")
        self.confidence = confidence
        self.name = name
        self.model_id = f"oracle-perfect-p{confidence:.2f}"

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        preds: dict[str, QuestionPrediction] = {}
        for q in world.questions:
            keys = list(q.options.keys())
            other_keys = [k for k in keys if k != q.gold_option_id]
            rem = (1.0 - self.confidence) / len(other_keys) if other_keys else 0.0
            probs = {k: (self.confidence if k == q.gold_option_id else rem) for k in keys}
            dec_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id else 0.0
            preds[q.question_id] = QuestionPrediction(
                question_id=q.question_id,
                option_probs=probs,
                decline_prob=dec_p,
                raw_confidence=self.confidence,
            )
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=preds,
            latency_ms=0.05,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=_estimate_tokens(world),
        )


class UniformAdapter(DecisionAdapter):
    """Blind uniform predictor assigning `1 / K` to every option (never reads gold)."""

    def __init__(self, *, name: str = "mock_uniform") -> None:
        self.name = name
        self.model_id = "mock-uniform-1-over-k"

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        preds: dict[str, QuestionPrediction] = {}
        for q in world.questions:
            keys = list(q.options.keys())
            u = 1.0 / len(keys)
            probs = {k: u for k in keys}
            dec_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id else 0.0
            preds[q.question_id] = QuestionPrediction(
                question_id=q.question_id,
                option_probs=probs,
                decline_prob=dec_p,
                raw_confidence=0.0,
            )
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=preds,
            latency_ms=0.05,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=_estimate_tokens(world),
        )


class OverconfidentAdapter(DecisionAdapter):
    """Seeded controlled-accuracy adapter with sharp uncalibrated `confidence`."""

    def __init__(
        self,
        *,
        accuracy: float = 0.75,
        confidence: float = 0.99,
        seed: int = 20261207,
        name: str = "mock_overconfident",
    ) -> None:
        if not (0.0 <= accuracy <= 1.0):
            raise ValueError("accuracy must be in [0.0, 1.0]")
        if not (0.5 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0.5, 1.0]")
        self.accuracy = accuracy
        self.confidence = confidence
        self.seed = seed
        self.name = name
        self.model_id = f"mock-overconfident-acc{accuracy:.2f}-p{confidence:.2f}"

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        preds: dict[str, QuestionPrediction] = {}
        # Key RNG on `parent_id + question_id` so symmetry forms of the same parent
        # remain semantically consistent unless accuracy < 1 introduces errors.
        for q in world.questions:
            rng = random.Random(f"overconf::{self.seed}::{world.parent_id}::{q.question_id}")
            is_right = rng.random() < self.accuracy
            non_decline = [k for k in q.options if k != q.decline_option_id]
            wrong_candidates = [k for k in non_decline if k != q.gold_option_id]
            if is_right or not wrong_candidates:
                chosen = q.gold_option_id
            else:
                chosen = wrong_candidates[0]

            keys = list(q.options.keys())
            other = [k for k in keys if k != chosen]
            rem = (1.0 - self.confidence) / len(other) if other else 0.0
            probs = {k: (self.confidence if k == chosen else rem) for k in keys}
            dec_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id else 0.0
            preds[q.question_id] = QuestionPrediction(
                question_id=q.question_id,
                option_probs=probs,
                decline_prob=dec_p,
                raw_confidence=self.confidence,
            )
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=preds,
            latency_ms=0.05,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=_estimate_tokens(world),
        )


class BiasedOrderAdapter(DecisionAdapter):
    """Order- & polarity-biased adapter favoring first option / `'yes'` (never reads gold on symmetry)."""

    def __init__(
        self,
        *,
        position_bias_logit: float = 2.4,
        signal_logit: float = 1.2,
        name: str = "mock_biased",
    ) -> None:
        self.position_bias_logit = position_bias_logit
        self.signal_logit = signal_logit
        self.name = name
        self.model_id = "mock-position-and-polarity-biased"

    def _predict_question(self, q: EvalQuestion) -> QuestionPrediction:
        keys = list(q.options.keys())
        logits: list[float] = []
        for idx, k in enumerate(keys):
            z = 0.0
            if k == q.gold_option_id:
                z += self.signal_logit
            if k == q.decline_option_id:
                z -= 1.5
            # Strong presentation-order & acquiescence bias (position_bias_logit > signal_logit!)
            if q.question_type == "noul":
                if k == "yes":
                    z += self.position_bias_logit
            elif idx == 0:
                z += self.position_bias_logit
            logits.append(z)

        peak = max(logits)
        exps = [math.exp(z - peak) for z in logits]
        tot = math.fsum(exps)
        probs = {k: e / tot for k, e in zip(keys, exps, strict=True)}
        dec_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id else 0.0
        return QuestionPrediction(
            question_id=q.question_id,
            option_probs=probs,
            decline_prob=dec_p,
            raw_confidence=max(probs.values()),
        )

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        preds = {q.question_id: self._predict_question(q) for q in world.questions}
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=preds,
            latency_ms=0.05,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=_estimate_tokens(world),
        )


class AlwaysDeclineAdapter(DecisionAdapter):
    """Places 100% probability mass on `decline_option_id` when present (else uniform)."""

    def __init__(self, *, name: str = "mock_decline") -> None:
        self.name = name
        self.model_id = "mock-always-decline"

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        preds: dict[str, QuestionPrediction] = {}
        for q in world.questions:
            keys = list(q.options.keys())
            if q.decline_option_id is not None:
                probs = {k: (1.0 if k == q.decline_option_id else 0.0) for k in keys}
                dec_p = 1.0
            else:
                u = 1.0 / len(keys)
                probs = {k: u for k in keys}
                dec_p = 0.0
            preds[q.question_id] = QuestionPrediction(
                question_id=q.question_id,
                option_probs=probs,
                decline_prob=dec_p,
                raw_confidence=0.0,
            )
        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=self.model_id,
            question_predictions=preds,
            latency_ms=0.05,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=_estimate_tokens(world),
        )
