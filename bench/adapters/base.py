"""Abstract base adapter & prediction dataclasses for OpenChoice v2 benchmarks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import resource
import sys
from typing import Any

from ..tasks.schema import EvalWorld


def current_peak_rss_mb() -> float:
    """Return peak resident set size of the current process in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


@dataclass(frozen=True)
class QuestionPrediction:
    """Predicted probability distribution for one `EvalQuestion`."""

    question_id: str
    option_probs: dict[str, float] | None
    decline_prob: float = 0.0
    raw_confidence: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "option_probs": self.option_probs,
            "decline_prob": self.decline_prob,
            "raw_confidence": self.raw_confidence,
            "error": self.error,
        }


@dataclass(frozen=True)
class WorldPrediction:
    """Adapter prediction over all questions in an `EvalWorld` with telemetry."""

    world_id: str
    adapter_name: str
    model_id: str
    question_predictions: dict[str, QuestionPrediction]
    latency_ms: float = 0.0
    peak_rss_mb: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    billing_units: int = 0
    estimated_cost_usd: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "adapter_name": self.adapter_name,
            "model_id": self.model_id,
            "question_predictions": {
                k: v.to_dict() for k, v in self.question_predictions.items()
            },
            "latency_ms": self.latency_ms,
            "peak_rss_mb": self.peak_rss_mb,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "billing_units": self.billing_units,
            "estimated_cost_usd": self.estimated_cost_usd,
            "error": self.error,
            "metadata": self.metadata,
        }


class DecisionAdapter(ABC):
    """Unified interface for local, remote HTTP, and mock decision models."""

    name: str
    model_id: str

    @abstractmethod
    def predict_world(self, world: EvalWorld) -> WorldPrediction:
        """Predict distributions for all questions in `world`."""
        raise NotImplementedError
