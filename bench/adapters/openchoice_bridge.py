"""In-process ``llama.cpp`` GGUF adapter for Gate E0 & deployed-artifact evaluation.

Evaluates any verified ``openchoice-gguf-v1`` or ``openchoice-gguf-v2`` package
directly through :class:`openchoice.llamacpp.LlamaCppEngine` (no HTTP layer),
measuring real quantized Q4/Q8 accuracy, Brier, Symmetry, wall-clock latency,
token sharing, and peak RSS.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from openchoice.inference import Decision
from openchoice.llamacpp import LlamaCppEngine

from ..tasks.schema import EvalQuestion, EvalWorld
from .base import DecisionAdapter, QuestionPrediction, WorldPrediction, current_peak_rss_mb


def _softmax(logits: list[float]) -> list[float]:
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("Non-finite logits returned by LlamaCppEngine")
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    tot = math.fsum(exps)
    return [e / tot for e in exps]


def _question_to_decision(q: EvalQuestion) -> Decision:
    if q.question_type == "choice":
        names = tuple(q.options.keys())
        descs = tuple(q.options[k] for k in names)
        return Decision(
            instructions=q.instructions,
            options=descs,
            primitive="choice",
            option_names=names,
        )
    if q.question_type == "score":
        descs = tuple(q.options[str(i)] for i in range(len(q.options)))
        return Decision(
            instructions=q.instructions,
            options=descs,
            primitive="score",
        )
    if q.question_type == "noul":
        true_c = q.options.get("yes")
        false_c = q.options.get("no")
        statement = q.instructions or "The statement in the state is true."
        return Decision(
            instructions=statement,
            options=(
                true_c if true_c is not None else f"Yes. {statement}",
                false_c if false_c is not None else f"No. It is not true that: {statement}",
            ),
            primitive="noul",
            true_criterion=true_c,
            false_criterion=false_c,
        )
    raise ValueError(f"Unsupported question_type {q.question_type!r}")


class LlamaCppBridgeAdapter(DecisionAdapter):
    """Direct in-process adapter over a verified OpenChoice GGUF package."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        runtime: str | Path | None = None,
        threads: int = 4,
        gpu: str = "off",
        gpu_layers: int | None = None,
        symmetry: str | None = None,
        mask_mode: str | None = None,
        max_context: int | None = None,
        n_ubatch: int | None = None,
        kv_q8: bool | None = None,
        score_mode: str | None = None,
        cpu_moe: str | None = None,
        name: str | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.engine = LlamaCppEngine(
            self.model_dir,
            threads=threads,
            gpu=gpu,
            runtime=runtime,
            symmetry=symmetry,
            max_context=max_context,
            kv_q8=kv_q8,
            gpu_layers=gpu_layers,
            score_mode=score_mode,
            mask_mode=mask_mode,
            n_ubatch=n_ubatch,
            cpu_moe=cpu_moe,
        )
        self.model_id = self.engine.default_model
        tag_mask = getattr(self.engine, "mask_mode", "v1")
        tag_sym = getattr(self.engine, "symmetry", "none")
        self.name = name or f"gguf({self.model_dir.name},mask={tag_mask},sym={tag_sym})"

    def close(self) -> None:
        if getattr(self, "engine", None) is not None:
            self.engine.close()
            self.engine = None  # type: ignore[assignment]

    def __enter__(self) -> "LlamaCppBridgeAdapter":
        return self

    def __exit__(self, *unused: Any) -> None:
        self.close()

    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        state_text = world.state_text()
        questions = list(world.questions)
        decisions = [_question_to_decision(q) for q in questions]
        q_preds: dict[str, QuestionPrediction] = {}

        t0 = time.perf_counter()
        try:
            batch = self.engine.predict(self.engine.default_model, state_text, decisions)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = f"llamacpp_error:{type(exc).__name__}:{exc}"
            for q in questions:
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=None,
                    error=err,
                )
            return WorldPrediction(
                world_id=world.world_id,
                adapter_name=self.name,
                model_id=self.model_id,
                question_predictions=q_preds,
                latency_ms=elapsed_ms,
                peak_rss_mb=current_peak_rss_mb(),
                error=err,
            )

        raw_views = (batch.telemetry or {}).get("view_logits")
        view_logits_map: dict[str, list[list[float]]] = {}
        for idx, (q, raw_logits) in enumerate(zip(questions, batch.logits, strict=True)):
            if isinstance(raw_views, list) and idx < len(raw_views) and raw_views[idx]:
                view_logits_map[q.question_id] = [[float(x) for x in v] for v in raw_views[idx]]
            else:
                view_logits_map[q.question_id] = [[float(x) for x in raw_logits]]
            try:
                probs_vec = _softmax(list(raw_logits))
                if q.question_type == "noul":
                    p_yes = probs_vec[0]
                    probs = {"no": 1.0 - p_yes, "yes": p_yes}
                    raw_conf = abs(2.0 * p_yes - 1.0)
                elif q.question_type == "choice":
                    keys = list(q.options.keys())
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                elif q.question_type == "score":
                    keys = [str(i) for i in range(len(probs_vec))]
                    probs = dict(zip(keys, probs_vec, strict=True))
                    raw_conf = max(probs_vec)
                else:
                    raise ValueError(f"Unsupported question_type {q.question_type!r}")
                decline_p = probs.get(q.decline_option_id, 0.0) if q.decline_option_id is not None else 0.0
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=probs,
                    decline_prob=decline_p,
                    raw_confidence=raw_conf,
                    error=None,
                )
            except Exception as exc:
                q_preds[q.question_id] = QuestionPrediction(
                    question_id=q.question_id,
                    option_probs=None,
                    error=f"readout_error:{type(exc).__name__}:{exc}",
                )

        return WorldPrediction(
            world_id=world.world_id,
            adapter_name=self.name,
            model_id=batch.model,
            question_predictions=q_preds,
            latency_ms=elapsed_ms,
            peak_rss_mb=current_peak_rss_mb(),
            input_tokens=int(batch.input_tokens),
            output_tokens=0,
            billing_units=0,
            estimated_cost_usd=0.0,
            error=None,
            metadata={**dict(batch.telemetry or {}), "view_logits": view_logits_map},
        )
