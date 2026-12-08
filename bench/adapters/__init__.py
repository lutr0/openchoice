"""Decision model adapters and string-spec resolver for Gate E0."""

from __future__ import annotations

from urllib.parse import parse_qs

from .base import DecisionAdapter, QuestionPrediction, WorldPrediction, current_peak_rss_mb
from .gemini_decisions import (
    BISON_1_AA_V21,
    GEMINI_DECISION_1_AA_V21,
    GEMINI_DECISION_1_JEVBENCH231_ACC,
    GEMINI_DECISION_1_JEVBENCH231_CORRECT,
    GEMINI_DECISION_1_JEVBENCH231_PCT,
    GEMINI_DECISION_1_JEVBENCH231_TOTAL,
    MAMMOTH_1_AA_V21,
    OFFICIAL_DECISION_REFERENCES,
    GeminiDecisionsAdapter,
    GeminiUnconfiguredError,
)
from .mock import (
    AlwaysDeclineAdapter,
    BiasedOrderAdapter,
    OraclePerfectAdapter,
    OverconfidentAdapter,
    UniformAdapter,
)
from .openchoice_http import OpenChoiceHttpAdapter
from .openchoice_bridge import LlamaCppBridgeAdapter
from .hf_decision import HFDecisionAdapter


def _parse_spec_params(spec_body: str) -> tuple[str, dict[str, str]]:
    if "?" not in spec_body:
        return spec_body, {}
    target, query = spec_body.split("?", 1)
    parsed = parse_qs(query, keep_blank_values=False)
    return target, {k: v[-1] for k, v in parsed.items() if v}


def build_adapter(spec: str) -> DecisionAdapter:
    """Resolve a CLI adapter specification into a `DecisionAdapter` instance.

    Supported formats:
      - `mock_perfect` (or `mock_perfect:0.95`)
      - `mock_overconfident` (or `mock_overconfident:0.78:0.99`)
      - `mock_uniform`
      - `mock_biased`
      - `mock_decline`
      - `gemini` / `gemini-decision-1`
      - `openchoice` / `openchoice=http://127.0.0.1:8768` / `openchoice:<model>@http://...`
      - `http://...` / `https://...` (local OpenChoice `/v1/systemone` URL)
      - `hf:<model_id>[?lora=...&mask_mode=block_nc&symmetry=none&prompt_format=qev-labels-v2&temperature=1.0&device=cuda&name=...]`
      - `gguf:<package_dir>[?gpu=off&threads=8&gpu_layers=999&symmetry=fast2&mask_mode=suffix_nc&max_context=16384&n_ubatch=512&runtime=...&name=...]`
    """
    token = spec.strip()
    if not token:
        raise ValueError("Empty adapter specification")

    if token == "mock_perfect":
        return OraclePerfectAdapter()
    if token.startswith("mock_perfect:"):
        conf = float(token.split(":", 1)[1])
        return OraclePerfectAdapter(confidence=conf, name=token)
    if token == "mock_overconfident":
        return OverconfidentAdapter()
    if token.startswith("mock_overconfident:"):
        parts = token.split(":")
        acc = float(parts[1])
        conf = float(parts[2]) if len(parts) > 2 else 0.99
        return OverconfidentAdapter(accuracy=acc, confidence=conf, name=token)
    if token == "mock_uniform":
        return UniformAdapter()
    if token == "mock_biased":
        return BiasedOrderAdapter()
    if token == "mock_decline":
        return AlwaysDeclineAdapter()
    if token in ("gemini", "gemini-decision-1"):
        return GeminiDecisionsAdapter()
    if token == "openchoice":
        return OpenChoiceHttpAdapter()
    if token.startswith("openchoice="):
        url = token.split("=", 1)[1]
        return OpenChoiceHttpAdapter(endpoint=url)
    if token.startswith("openchoice:"):
        rest = token.split(":", 1)[1]
        if "@" in rest:
            model_name, url = rest.split("@", 1)
            return OpenChoiceHttpAdapter(endpoint=url, model=model_name, name=f"openchoice({model_name})")
        return OpenChoiceHttpAdapter(model=rest, name=f"openchoice({rest})")
    if token.startswith("hf:"):
        target, params = _parse_spec_params(token[3:])
        return HFDecisionAdapter(
            target,
            lora_path=params.get("lora"),
            revision=params.get("revision"),
            mask_mode=params.get("mask_mode"),
            symmetry=params.get("symmetry", "none"),
            prompt_format=params.get("prompt_format"),
            score_mode=params.get("score_mode", "categorical"),
            temperature=float(params["temperature"]) if "temperature" in params else 1.0,
            device=params.get("device", "cuda"),
            dtype=params.get("dtype", "bfloat16"),
            load_in_8bit=params.get("load_in_8bit", "").lower() in ("1", "true", "yes"),
            load_in_4bit=params.get("load_in_4bit", "").lower() in ("1", "true", "yes"),
            batch_size=int(params["batch_size"]) if "batch_size" in params else 8,
            name=params.get("name"),
        )
    if token.startswith("gguf:"):
        target, params = _parse_spec_params(token[5:])
        kv_q8_val = None
        if "kv_q8" in params:
            kv_q8_val = params["kv_q8"].lower() in ("1", "true", "yes")
        return LlamaCppBridgeAdapter(
            target,
            runtime=params.get("runtime"),
            threads=int(params["threads"]) if "threads" in params else 4,
            gpu=params.get("gpu", "off"),
            gpu_layers=int(params["gpu_layers"]) if "gpu_layers" in params else None,
            symmetry=params.get("symmetry"),
            mask_mode=params.get("mask_mode"),
            max_context=int(params["max_context"]) if "max_context" in params else None,
            n_ubatch=int(params["n_ubatch"]) if "n_ubatch" in params else None,
            kv_q8=kv_q8_val,
            score_mode=params.get("score_mode"),
            cpu_moe=params.get("cpu_moe"),
            name=params.get("name"),
        )
    if token.startswith(("http://", "https://")):
        return OpenChoiceHttpAdapter(endpoint=token)

    raise ValueError(
        f"Unknown adapter spec {spec!r}. Supported: mock_perfect, mock_overconfident, "
        "mock_uniform, mock_biased, mock_decline, gemini-decision-1, openchoice, hf:..., gguf:..., http://..."
    )


__all__ = [
    "AlwaysDeclineAdapter",
    "BISON_1_AA_V21",
    "BiasedOrderAdapter",
    "DecisionAdapter",
    "GEMINI_DECISION_1_AA_V21",
    "GEMINI_DECISION_1_JEVBENCH231_ACC",
    "GEMINI_DECISION_1_JEVBENCH231_CORRECT",
    "GEMINI_DECISION_1_JEVBENCH231_PCT",
    "GEMINI_DECISION_1_JEVBENCH231_TOTAL",
    "GeminiDecisionsAdapter",
    "GeminiUnconfiguredError",
    "HFDecisionAdapter",
    "LlamaCppBridgeAdapter",
    "MAMMOTH_1_AA_V21",
    "OFFICIAL_DECISION_REFERENCES",
    "OpenChoiceHttpAdapter",
    "OraclePerfectAdapter",
    "OverconfidentAdapter",
    "QuestionPrediction",
    "UniformAdapter",
    "WorldPrediction",
    "build_adapter",
    "current_peak_rss_mb",
]
