from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class Decision:
    instructions: str
    options: tuple[str, ...]
    primitive: Literal["choice", "score", "noul"]
    true_criterion: str | None = None
    false_criterion: str | None = None
    # Score only: None uses the engine default; "categorical" or "independent".
    score_mode: str | None = None
    # Optional display option keys (e.g. Choice criteria dict keys) for qev-labels-v2 prompts.
    option_names: tuple[str, ...] | None = None

@dataclass(frozen=True)
class BatchPrediction:
    model: str
    logits: list[list[float]]
    input_tokens: int
    # Per question: unnormalized per-level supports for independent Score, else None.
    supports: list[list[float] | None] | None = None
    # Optional engine telemetry (e.g. unique_prefix_tokens, suffix_tokens).
    telemetry: dict | None = None

class InputTooLong(ValueError):
    """Input exceeds the model's explicit information budget."""

class UnsupportedDecision(ValueError):
    """Request exceeds native decision model capabilities."""

class ResourceExhausted(RuntimeError):
    """Inference could not obtain device memory; the same request may be retried later."""

class Cancelled(RuntimeError):
    """The client stopped waiting, so the server abandoned the remaining work."""
