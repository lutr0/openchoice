"""Local TypeSafe SDK 0.6-compatible HTTP service (not a Jev implementation).

Compatibility choices: question maps must be nonempty. Singleton choice and
score criteria are accepted as in the current Python SDK/live OpenAPI, despite
older prose/JavaScript score guidance requiring two levels.
Unknown object fields are ignored as in the SDK. Described choices
use only their description, while null descriptions use the choice key. Question
IDs never enter inference. Structured values use canonical JSON, preserving
nested scalar values but rejecting scalar state/instructions/criteria. Score
legends retain the original JSON values and use zero-based string indices.

Confidence follows public adapter commit 0bb819b85d67a98c736d7c3004eae95f49f3daa3:
choice uses rescaled maximum probability; score uses modal distance versus
uniform dispersion. Neither is calibrated. Noul is P(true), no confidence. Billing is
always zero. Input token counts include every processed prompt token, including
evidence repeated across Score levels. --model selects a verified GGUF package.
Choice is limited to 26 options, Score to 10 levels, with no truncation.
CPU is the default; --gpu auto enables optional four-layer CUDA offload.

openchoice-gguf-v2 packages raise the limits (up to 1,000 questions, Choice
1–52, Score 1–52), score Score categorically in one forward by default
(``score_mode: "independent"`` per question returns unnormalized per-level
``supports``; ``probabilities`` are then supports / sum), and accept
--symmetry, --max-context, --kv-q8 and --gpu-layers. v2 usage adds
``unique_prefix_tokens`` and ``suffix_tokens`` telemetry.
Requests run one at a time and cancellation stops decoding between microbatches.
When --max-queued requests are already waiting, new ones get 503.
"""

import argparse
import asyncio
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hashlib
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from .inference import (
    Cancelled, Decision, InputTooLong, ResourceExhausted, UnsupportedDecision,
)

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_MULTIMODAL_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGES = 8
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_777_216
MAX_IMAGE_DIM = 8192
# Schema ceilings; each engine may declare lower limits (v1 defaults below).
MAX_QUESTIONS = 1000
MAX_SCORE_LEVELS = 52
DEFAULT_LIMITS = {"max_questions": 64, "max_score_levels": 10, "max_total_options": 2048}
Content = str | dict[str, JsonValue] | list[JsonValue]
ImageMediaType = Literal["image/png", "image/jpeg", "image/webp"]
_MEDIA_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


class WireModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore")


class ChoiceQuestion(WireModel):
    type: Literal["choice"]
    instructions: Content | None = None
    criteria: Annotated[dict[str, Content | None], Field(min_length=1, max_length=255)]


class ScoreQuestion(WireModel):
    type: Literal["score"]
    instructions: Content | None = None
    # Engine-specific limits (10 for v1 packages) are enforced after parsing.
    criteria: Annotated[list[Content], Field(min_length=1, max_length=MAX_SCORE_LEVELS)]
    score_mode: Literal["categorical", "independent"] | None = None


class NoulCriteria(WireModel):
    true: Content | None = None
    false: Content | None = None


class NoulQuestion(WireModel):
    type: Literal["noul"]
    instructions: Content | None = None
    criteria: NoulCriteria | None = None


Question = Annotated[
    ChoiceQuestion | ScoreQuestion | NoulQuestion, Field(discriminator="type")
]


class ImageInput(WireModel):
    data: str | None = None
    url: str | None = None
    media_type: ImageMediaType | None = None


class SystemOneRequest(WireModel):
    state: Content
    model: str
    questions: Annotated[dict[str, Question], Field(min_length=1, max_length=MAX_QUESTIONS)]
    images: Annotated[list[str | ImageInput], Field(max_length=MAX_IMAGES)] | None = None


def _sniff_image_format(raw: bytes) -> str:
    if len(raw) < 12 or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image size out of bounds")
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24 and raw[12:16] == b"IHDR":
        width, height = struct.unpack(">II", raw[16:24])
        if not (1 <= width <= MAX_IMAGE_DIM and 1 <= height <= MAX_IMAGE_DIM and width * height <= MAX_IMAGE_PIXELS):
            raise ValueError("PNG dimensions exceed safe limits")
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        # Parse JPEG SOF markers to bound decoded dimensions against bombs.
        pos = 2
        while pos + 4 < len(raw):
            if raw[pos] != 0xFF:
                break
            while pos < len(raw) and raw[pos] == 0xFF:
                pos += 1
            if pos >= len(raw):
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if pos + 2 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[pos:pos + 2])[0]
            if seg_len < 2 or pos + seg_len > len(raw):
                raise ValueError("Malformed JPEG segment")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len < 7:
                    raise ValueError("Malformed JPEG SOF header")
                height, width = struct.unpack(">HH", raw[pos + 3:pos + 7])
                if not (1 <= width <= MAX_IMAGE_DIM and 1 <= height <= MAX_IMAGE_DIM and width * height <= MAX_IMAGE_PIXELS):
                    raise ValueError("JPEG dimensions exceed safe limits")
                return "image/jpeg"
            pos += seg_len
        return "image/jpeg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Unsupported or invalid image format (expected PNG, JPEG, or WEBP)")


def _decode_image_input(item: str | ImageInput) -> tuple[bytes, str, str]:
    """Decode and strictly validate one base64/data-URI image input (no SSRF or local paths)."""
    declared_media: str | None = None
    if isinstance(item, str):
        raw_str = item.strip()
        if not raw_str.startswith("data:"):
            raise ValueError("String image entries must be data:image/<type>;base64,... URIs")
        header, sep, b64_payload = raw_str.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("Image data URI must be base64-encoded")
        declared_media = header[5:].split(";", 1)[0].strip().lower()
    else:
        if (item.data is None) == (item.url is None):
            raise ValueError("Image object must set exactly one of 'data' or 'url'")
        if item.url is not None:
            raw_str = item.url.strip()
            if not raw_str.startswith("data:"):
                raise ValueError("Remote URLs and filesystem paths are not allowed; use base64 data URIs")
            header, sep, b64_payload = raw_str.partition(",")
            if not sep or ";base64" not in header.lower():
                raise ValueError("Image data URI must be base64-encoded")
            declared_media = header[5:].split(";", 1)[0].strip().lower()
        else:
            b64_payload = item.data.strip()
            declared_media = item.media_type
    if declared_media is not None and declared_media not in _MEDIA_EXTENSIONS:
        raise ValueError("Unsupported image media type (expected image/png, image/jpeg, or image/webp)")
    if len(b64_payload) > (MAX_IMAGE_BYTES * 4) // 3 + 16:
        raise ValueError("Encoded image exceeds 8 MiB limit")
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("Invalid base64 image payload") from None
    detected = _sniff_image_format(raw)
    if declared_media is not None and declared_media != detected:
        raise ValueError("Declared image media type does not match file bytes")
    return raw, detected, hashlib.sha256(raw).hexdigest()


def _text(value: Content | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite JSON number")
    return number


def _invalid_constant(value):
    raise ValueError("Nonfinite JSON number")


def _probabilities(logits):
    if not logits or not all(math.isfinite(value) for value in logits):
        raise RuntimeError("Invalid model output")
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = math.fsum(weights)
    return [value / total for value in weights]


def _confidence(probabilities, *, score=False):
    if len(probabilities) == 1:
        return 1.0
    count = len(probabilities)
    if score:
        mode = max(range(count), key=probabilities.__getitem__)
        dispersion = math.fsum(p * abs(i - mode) for i, p in enumerate(probabilities))
        center = (count - 1) / 2
        uniform_dispersion = math.fsum(abs(i - center) for i in range(count)) / count
        return max(0.0, min(1.0, 1.0 - dispersion / uniform_dispersion))
    baseline = 1.0 / count
    return max(0.0, min(1.0, (max(probabilities) - baseline) / (1.0 - baseline)))


def _limits(engine):
    return {key: getattr(engine, key, default) for key, default in DEFAULT_LIMITS.items()}


def _consume(future):
    # An abandoned job may still end with Cancelled; retrieve it so asyncio does not
    # report an unhandled exception for a result nobody will read.
    if not future.cancelled():
        future.exception()


async def _disconnect(request):
    # The body is already read, so the next ASGI message is the client going away.
    # Awaiting receive (rather than polling is_disconnected) also works behind
    # Starlette's BaseHTTPMiddleware, which only forwards a disconnect on await.
    while (await request.receive())["type"] != "http.disconnect":
        pass


def create_app(
    *,
    model=None,
    runtime=None,
    threads=12,
    gpu="off",
    engine=None,
    api_key=None,
    max_queued=8,
    symmetry=None,
    max_context=None,
    kv_q8=None,
    gpu_layers=None,
    cpu_moe=None,
):
    """Build an app; lifespan owns one serialized GGUF engine."""
    if (model is None) == (engine is None):
        raise ValueError("pass exactly one of model or engine")
    api_key = os.environ.get("OPENCHOICE_API_KEY") if api_key is None else api_key
    if max_queued < 1:
        raise ValueError("max_queued must be at least 1")

    @asynccontextmanager
    async def lifespan(app):
        app.state.ready = False
        # Startup and inference share one worker, not merely an ASGI-thread lock.
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openchoice-inference")
        app.state.inference_worker = worker
        try:
            def startup():
                if engine is not None:
                    owned_engine = engine
                else:
                    from .llamacpp import LlamaCppEngine

                    options = {
                        key: value for key, value in (
                            ("symmetry", symmetry), ("max_context", max_context),
                            ("kv_q8", kv_q8), ("gpu_layers", gpu_layers),
                            ("cpu_moe", cpu_moe),
                        ) if value is not None
                    }
                    owned_engine = LlamaCppEngine(model, runtime=runtime, threads=threads, gpu=gpu, **options)
                if engine is None:
                    owned_engine.predict(
                        owned_engine.default_model,
                        "Service readiness warmup.",
                        [
                            Decision(
                                "Choose the matching statement.",
                                ["Service readiness warmup.", "Unrelated statement."],
                                primitive="choice",
                            )
                        ],
                    )
                return owned_engine

            app.state.engine = await asyncio.get_running_loop().run_in_executor(worker, startup)
            app.state.ready = True
            yield
        finally:
            app.state.ready = False
            # Stop the request on the worker at its next decision boundary rather than
            # letting a long batch hold shutdown past the service stop timeout.
            for pending in list(app.state.cancels):
                pending.set()
            worker.shutdown(wait=True, cancel_futures=True)
            del app.state.inference_worker
            if hasattr(app.state, "engine"):
                if engine is None:
                    app.state.engine.close()
                del app.state.engine

    app = FastAPI(
        title="OpenChoice local TypeSafe-compatible API",
        version="1.0",
        lifespan=lifespan,
    )
    app.state.ready = False
    app.state.pending = 0
    app.state.cancels = set()

    @app.middleware("http")
    async def request_identity(request: Request, call_next):
        request_id = str(uuid4())
        try:
            response = await call_next(request)
        except Exception:
            response = JSONResponse(
                status_code=500, content={"detail": "Internal server error"}
            )
        response.headers["x-typesafe-request-id"] = request_id
        return response

    async def authenticate(request: Request):
        if api_key:
            header = request.headers.get("authorization", "")
            scheme, _, token = header.partition(" ")
            if scheme.lower() != "bearer" or not hmac.compare_digest(
                token.encode("utf-8"), api_key.encode("utf-8")
            ):
                raise HTTPException(
                    401,
                    "Missing or invalid bearer token",
                    headers={"WWW-Authenticate": "Bearer"},
                )

    async def parse_request(request: Request, _=Depends(authenticate)):
        media_type = (
            request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        )
        if media_type != "application/json":
            raise HTTPException(415, "Content-Type must be application/json")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_MULTIMODAL_BODY_BYTES:
                raise HTTPException(413, "Request body exceeds 16 MiB")
            body.extend(chunk)
        try:
            raw = json.loads(
                body.decode("utf-8"),
                object_pairs_hook=_unique_object,
                parse_float=_finite_float,
                parse_constant=_invalid_constant,
            )
            # Reject unpaired surrogates, including in ignored fields, before any
            # model work or response serialization. Valid UTF-8 keys round-trip.
            json.dumps(raw, ensure_ascii=False, allow_nan=False).encode("utf-8")
            payload = SystemOneRequest.model_validate(raw)
        except (ValueError, UnicodeError, RecursionError, ValidationError):
            raise HTTPException(422, "Invalid JSON or request schema") from None
        if not payload.images and len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Request body exceeds 2 MiB")
        if payload.images:
            try:
                for item in payload.images:
                    _decode_image_input(item)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
        limits = _limits(getattr(app.state, "engine", None))
        if len(payload.questions) > limits["max_questions"]:
            raise HTTPException(422, f"Request exceeds {limits['max_questions']} questions")
        if any(
            isinstance(q, ScoreQuestion) and len(q.criteria) > limits["max_score_levels"]
            for q in payload.questions.values()
        ):
            raise HTTPException(422, f"Score supports at most {limits['max_score_levels']} levels")
        count = sum(
            len(q.criteria) if isinstance(q, (ChoiceQuestion, ScoreQuestion)) else 2
            for q in payload.questions.values()
        )
        if count > limits["max_total_options"]:
            raise HTTPException(422, f"Request exceeds {limits['max_total_options']} total options")
        return payload

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request schema"}
        )

    @app.get("/health")
    async def health():
        if not app.state.ready:
            raise HTTPException(503, "Service not ready")
        return {"status": "ok"}

    @app.get("/v1/models", dependencies=[Depends(authenticate)])
    def models():
        return {
            "models": [
                {
                    "name": name,
                    "description": (
                        f"Local OpenChoice {spec['kind']} scorer; not a Jev model. "
                        "Request-only aliases jev-latest and openchoice-latest route to the selected "
                        f"local default {app.state.engine.default_model}, never a Jev model."
                    ),
                    "release_date": "2026-09-17",
                }
                for name, spec in app.state.engine.models.items()
            ]
        }

    request_schema = SystemOneRequest.model_json_schema(
        ref_template="#/components/schemas/{model}"
    )
    definitions = request_schema.pop("$defs", {})

    @app.post(
        "/v1/systemone",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": request_schema}},
            }
        },
    )
    async def systemone(request: Request, payload: SystemOneRequest = Depends(parse_request)):
        engine = app.state.engine
        try:
            resolved = engine.resolve(payload.model)
        except KeyError:
            raise HTTPException(404, "Unknown model") from None
        decisions = []
        for question in payload.questions.values():
            instructions = _text(question.instructions)
            true_criterion = false_criterion = None
            score_mode = None
            option_names = None
            if isinstance(question, ChoiceQuestion):
                option_names = tuple(question.criteria.keys())
                options = [
                    key if value is None else _text(value)
                    for key, value in question.criteria.items()
                ]
            elif isinstance(question, ScoreQuestion):
                options = [_text(value) for value in question.criteria]
                score_mode = question.score_mode
            else:
                criteria = question.criteria or NoulCriteria()
                true_criterion = (
                    _text(criteria.true) if criteria.true is not None else None
                )
                false_criterion = (
                    _text(criteria.false) if criteria.false is not None else None
                )
                # Historical engines use a two-option comparison. Native Noul
                # receives explicit criteria separately and reads a single scalar.
                statement = instructions or "The statement in the state is true."
                options = [
                    true_criterion if true_criterion is not None else f"Yes. {statement}",
                    false_criterion
                    if false_criterion is not None
                    else f"No. It is not true that: {statement}",
                ]
            decisions.append(
                Decision(
                    instructions,
                    options,
                    primitive=question.type,
                    true_criterion=true_criterion,
                    false_criterion=false_criterion,
                    score_mode=score_mode,
                    option_names=option_names,
                )
            )
        decoded_images: list[tuple[bytes, str, str]] = []
        if payload.images:
            if not getattr(engine, "supports_vision", False) and getattr(engine, "projector_path", None) is None:
                # Allow custom test/mock engines that explicitly accept images; fail fast on GGUF engines without mmproj.
                if hasattr(engine, "supports_vision"):
                    raise HTTPException(422, "Selected model package does not have a vision projector (mmproj)")
            try:
                decoded_images = [_decode_image_input(item) for item in payload.images]
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
        if app.state.pending >= max_queued:
            raise HTTPException(
                503, "Inference queue is full; retry later", headers={"Retry-After": "5"}
            )
        cancel = threading.Event()
        loop = asyncio.get_running_loop()

        def finished(_):
            # Runs when the worker finishes the job or drops it unstarted.
            loop.call_soon_threadsafe(release)

        def release():
            app.state.pending -= 1
            app.state.cancels.discard(cancel)

        def run_predict():
            if not decoded_images:
                return engine.predict(resolved, _text(payload.state), decisions, cancel)
            with tempfile.TemporaryDirectory(prefix="openchoice-vision-") as tmpdir:
                os.chmod(tmpdir, 0o700)
                prepared: list[tuple[str, str]] = []
                for idx, (raw_bytes, media_type, digest) in enumerate(decoded_images):
                    ext = _MEDIA_EXTENSIONS[media_type]
                    fpath = Path(tmpdir) / f"img_{idx}{ext}"
                    fd = os.open(fpath, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    try:
                        os.write(fd, raw_bytes)
                    finally:
                        os.close(fd)
                    prepared.append((str(fpath), digest))
                return engine.predict(resolved, _text(payload.state), decisions, cancel, images=prepared)

        app.state.pending += 1
        app.state.cancels.add(cancel)
        future = app.state.inference_worker.submit(run_predict)
        future.add_done_callback(finished)
        waiter = asyncio.wrap_future(future)
        waiter.add_done_callback(_consume)
        disconnected = asyncio.ensure_future(_disconnect(request))
        try:
            await asyncio.wait({waiter, disconnected}, return_when=asyncio.FIRST_COMPLETED)
            if not waiter.done():
                # Nobody is waiting for this answer any more: drop it if it has not
                # started, otherwise stop it at the next decision boundary.
                cancel.set()
                future.cancel()
                return JSONResponse(status_code=499, content={"detail": "Client closed request"})
        finally:
            disconnected.cancel()
        try:
            prediction = waiter.result()
            if len(prediction.logits) != len(decisions):
                raise RuntimeError("Invalid model output count")
            answers = {}
            supports = getattr(prediction, "supports", None) or [None] * len(decisions)
            if len(supports) != len(decisions):
                raise RuntimeError("Invalid model support count")
            for (key, question), decision, row, support in zip(
                payload.questions.items(), decisions, prediction.logits, supports, strict=True
            ):
                if len(row) != len(decision.options):
                    raise RuntimeError("Invalid model option count")
                probabilities = _probabilities(row)
                if isinstance(question, NoulQuestion):
                    answers[key] = {"type": "noul", "noul": probabilities[0]}
                elif isinstance(question, ChoiceQuestion):
                    keys = list(question.criteria)
                    answers[key] = {
                        "type": "choice",
                        "choice": keys[
                            max(range(len(row)), key=probabilities.__getitem__)
                        ],
                        "confidence": _confidence(probabilities),
                        "probabilities": dict(zip(keys, probabilities, strict=True)),
                    }
                else:
                    keys = [str(index) for index in range(len(row))]
                    answers[key] = {
                        "type": "score",
                        "score": math.fsum(i * p for i, p in enumerate(probabilities)),
                        "confidence": _confidence(probabilities, score=True),
                        "legend": dict(zip(keys, question.criteria, strict=True)),
                        "probabilities": dict(zip(keys, probabilities, strict=True)),
                    }
                    if support is not None:
                        # Independent per-level P(supported); deliberately not
                        # normalized, so overlapping levels can both be likely.
                        if len(support) != len(row) or not all(
                            math.isfinite(value) and 0.0 <= value <= 1.0 for value in support
                        ):
                            raise RuntimeError("Invalid model supports")
                        answers[key]["score_mode"] = "independent"
                        answers[key]["supports"] = dict(zip(keys, support, strict=True))
            usage = {
                "billing_units": 0,
                "input_tokens": prediction.input_tokens,
                "output_tokens": 0,
            }
            telemetry = getattr(prediction, "telemetry", None) or {}
            for field in ("unique_prefix_tokens", "suffix_tokens", "vision_images"):
                if field in telemetry:
                    usage[field] = telemetry[field]
            return {
                "model": prediction.model,
                "answers": answers,
                "usage": usage,
            }
        except InputTooLong:
            raise HTTPException(422, "Input exceeds the model token limit") from None
        except Cancelled:
            return JSONResponse(status_code=499, content={"detail": "Client closed request"})
        except UnsupportedDecision as exc:
            raise HTTPException(422, str(exc)) from None
        except ResourceExhausted:
            raise HTTPException(
                503,
                "Inference memory is temporarily unavailable; retry later",
                headers={"Retry-After": "30"},
            ) from None
        except Exception:
            # Handled here so inference failures never escape into server logs
            # with request-derived model exception messages.
            raise HTTPException(500, "Internal server error") from None

    def openapi():
        if app.openapi_schema is None:
            schema = get_openapi(
                title=app.title, version=app.version, routes=app.routes
            )
            schema.setdefault("components", {}).setdefault("schemas", {}).update(
                definitions
            )
            schema["components"]["securitySchemes"] = {
                "BearerAuth": {"type": "http", "scheme": "bearer"}
            }
            for path in ("/v1/models", "/v1/systemone"):
                for operation in schema["paths"][path].values():
                    operation["security"] = [{"BearerAuth": []}] if api_key else []
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--model", required=True, help="Verified OpenChoice GGUF package directory")
    parser.add_argument("--runtime", help="Pinned local build directory (default: .runtime)")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--gpu", choices=["off", "auto", "force"], default="off")
    parser.add_argument(
        "--cpu-moe", choices=["off", "exps", "vram4g"], default=None,
        help="Pin MoE routed experts (+PLE/token_embd in vram4g) to CPU so MoE models fit in <4 GiB VRAM",
    )
    parser.add_argument(
        "--max-queued", type=int, default=8,
        help="Requests allowed to wait or run at once; more get 503 with Retry-After",
    )
    parser.add_argument(
        "--symmetry", choices=["none", "fast2", "cyclic"],
        help="v2 test-time symmetry views (default: package manifest)",
    )
    parser.add_argument("--max-context", type=int, help="v2 llama.cpp context tokens (default: manifest, 16384)")
    parser.add_argument(
        "--kv-q8", action=argparse.BooleanOptionalAction, default=None,
        help="v2 Q8_0 KV cache with flash attention (default: manifest)",
    )
    parser.add_argument("--gpu-layers", type=int, help="GPU layers admitted by --gpu auto")
    args = parser.parse_args()
    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host.lower() == "localhost"
    if not loopback and not os.environ.get("OPENCHOICE_API_KEY"):
        parser.error("Non-loopback binding requires OPENCHOICE_API_KEY")
    import uvicorn

    uvicorn.run(
        create_app(
            model=args.model,
            runtime=args.runtime,
            threads=args.threads,
            gpu=args.gpu,
            max_queued=args.max_queued,
            symmetry=args.symmetry,
            max_context=args.max_context,
            kv_q8=args.kv_q8,
            gpu_layers=args.gpu_layers,
            cpu_moe=args.cpu_moe,
        ),
        host=args.host,
        port=args.port,
        workers=1,
        # Stop waiting for open requests after 5 s; the lifespan then cancels queued
        # jobs and stops the running one at its next decision boundary.
        timeout_graceful_shutdown=5,
    )


if __name__ == "__main__":
    main()
