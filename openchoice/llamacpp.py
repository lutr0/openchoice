"""Exact native slot readout on a pinned, locally verified llama.cpp runtime.

No generation, remote tokenizer loading, truncation, or cross-request prefix/image
cache. The optional GPU instance is disposable; the CPU instance stays resident.

Two package schemas are served:

- ``openchoice-gguf-v1``: the released v0.2 contract, unchanged (4,096-token
  sequences, 512-token prefix reuse, Choice 1–26, Score 1–10 via per-level
  Yes/No forwards with legacy logsigmoid readout).
- ``openchoice-gguf-v2``: configurable context (``runtime.n_ctx``, ``n_ubatch``,
  ``n_seq_max``, ``kv_q8``, ``gpu_layers``), one exact shared-prefix decode per
  request with every question/view forked as a parallel sequence
  (``oc_prefix``/``oc_fork_eval``), attention ``mask_mode`` in
  {causal, suffix_nc, block_nc}, categorical (default) or independent Score,
  symmetry views with log-space pooling, hash-bound temperature calibration,
  and an optional runtime LoRA (``oc_lora``).

``openchoice-gguf-v2`` manifest keys (all files listed in ``files`` with SHA-256):
``schema_version``, ``quantization``, ``llama_commit`` (must equal LLAMA_COMMIT),
``model``, ``processor``, ``files``; optional ``projector``, ``runtime``
({n_ctx, n_ubatch, n_seq_max, kv_q8, gpu_layers}), ``mask_mode``, ``score_mode``,
``symmetry``, ``slot_tokens`` (<= 255 single-token aliases), ``calibration``
(openchoice-calibration-v1 bound to model SHA-256, quantization, mask_mode,
chat-template SHA-256, symmetry and backend "llamacpp"), ``lora``
({file, scale}), ``image_placeholder`` and ``image_token``. Without a
calibration, ``<arch>.decision.temperature.*`` GGUF metadata is used if present.
Non-causal masks split each prompt right after the Evidence line: the
Evidence prefix is decoded once (bidirectionally for block_nc, which must fit
``n_ubatch``), every question view is a suffix branch. Gemma 4 non-causal
packages need ``gemma4.attention.non_causal_dense = true``
(scripts/graft_decision_metadata.py --non-causal-dense).
"""

import ctypes as C
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import string
import struct
import subprocess
import threading
import time

import numpy as np
from transformers import AutoTokenizer

from . import gguf_meta
from .calibration import CalibrationArtifact
from .native import (
    SCORE_CATEGORICAL_INSTRUCTION, _template_text, alias_labels, decision_row, native_answer_ids,
    noul_question, render_decision_prompt, quote,
)
from .qev_prompt import (
    NOUL_DEFAULT_FALSE, NOUL_DEFAULT_TRUE, PROMPT_VERSION as QEV_PROMPT_VERSION,
    SLOT_LABELS as QEV_SLOT_LABELS, render_qev_split,
)
from .inference import BatchPrediction, Cancelled, Decision, InputTooLong, ResourceExhausted, UnsupportedDecision
from .plan import longest_common_prefix, plan_shared_prefix
from .readout import independent_supports, log_softmax, logsumexp, m_legal, noul_margin, pool_views
from .views import SYMMETRY_MODES, apply_view, make_views, noul_complement

MAX_SEQUENCE_TOKENS = 4096
MAX_DECISION_TOKENS = 32768
MICROBATCH_TOKENS = 512
GPU_POLL_SECONDS = 2.0
GPU_QUIET_SECONDS = 60.0
GPU_ADMISSION_RESERVE_MIB = 2048
GPU_RETENTION_RESERVE_MIB = 1024
LLAMA_COMMIT = "56354d960f6da37d0de1d52f3cc5254b24298423"
# v1 packages verified against the previous pin keep loading on the new runtime.
LEGACY_LLAMA_COMMITS = frozenset({"4364bf7232e65c34eca8d9500c5464389662de6b"})
BRIDGE_ABI = 2
MASK_MODES = ("causal", "suffix_nc", "block_nc", "auto_nc")
PROMPT_FORMATS = ("openchoice-v1", QEV_PROMPT_VERSION)
V2_SCORE_MODES = ("categorical", "independent")
CPU_MOE_MODES = ("off", "exps", "vram4g")
CPU_MOE_PATTERNS = {
    "off": "",
    "exps": r"\.ffn_(up|down|gate|gate_up)_(ch|)exps;per_layer_token_embd",
    "vram4g": r"\.ffn_(up|down|gate|gate_up)_(ch|)exps;per_layer_token_embd;token_embd\.weight",
}
V2_RUNTIME_DEFAULTS = {
    "n_ctx": 16384, "n_ubatch": 512, "n_seq_max": 32, "kv_q8": False, "gpu_layers": 0, "cpu_moe": "off",
}
V2_MAX_QUESTIONS = 1000
V2_MAX_TOTAL_OPTIONS = 65536
CALIBRATION_BACKEND = "llamacpp"
QWEN_IMAGE_WRAPPER = "<|vision_start|><|image_pad|><|vision_end|>"
_LOG = logging.getLogger(__name__)
_ABORT = C.CFUNCTYPE(C.c_bool, C.c_void_p)
_INTS = C.POINTER(C.c_int32)
_FLOATS = C.POINTER(C.c_float)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("Client disconnected")


@dataclass(frozen=True)
class _Prepared:
    rendered: str
    tokens: list[int]
    answer_ids: list[int]
    assets: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class RuntimeConfig:
    """llama.cpp context shape for v2 packages."""
    n_ctx: int = 16384
    n_ubatch: int = 512
    n_seq_max: int = 32
    kv_q8: bool = False
    cpu_moe: str = "off"

    def __post_init__(self):
        for name in ("n_ctx", "n_ubatch", "n_seq_max"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.n_ubatch > self.n_ctx:
            raise ValueError("n_ubatch must not exceed n_ctx")
        if self.n_seq_max > 256:
            raise ValueError("n_seq_max must be at most 256")
        if not isinstance(self.kv_q8, bool):
            raise ValueError("kv_q8 must be a boolean")
        if self.cpu_moe not in CPU_MOE_MODES:
            raise ValueError(f"cpu_moe must be one of {CPU_MOE_MODES}")


def _gguf_shard_paths(model_path: Path) -> list[Path]:
    """Return all split shards if ``model_path`` is shard 00001-of-NNNNN, else ``[model_path]``."""
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", model_path.name)
    if not m:
        return [model_path]
    prefix, _, total = m.groups()
    shards = sorted(model_path.parent.glob(f"{prefix}-*-of-{total}.gguf"))
    return shards or [model_path]


def estimate_gpu_vram_mib(model_path: Path, *, cpu_moe: str = "off", n_ctx: int = 16384, kv_q8: bool = False) -> int:
    """Estimate GPU VRAM MiB for full-layer offload with optional ``cpu_moe`` CPU-pinned tensors."""
    patterns = [re.compile(p) for p in CPU_MOE_PATTERNS.get(cpu_moe, "").split(";") if p]
    gpu_weight_bytes = 0
    for shard in _gguf_shard_paths(Path(model_path)):
        header = gguf_meta.read_header(shard)
        parsed = []
        for raw in header.tensors:
            pos = 0
            (nlen,) = struct.unpack_from("<Q", raw, pos)
            pos += 8
            name = raw[pos:pos + nlen].decode("utf-8")
            pos += nlen
            (ndims,) = struct.unpack_from("<I", raw, pos)
            pos += 4 + 8 * ndims
            (_, offset) = struct.unpack_from("<IQ", raw, pos)
            parsed.append((offset, name))
        parsed.sort()
        data_bytes = shard.stat().st_size - header.data_offset
        for idx, (off, name) in enumerate(parsed):
            nxt = parsed[idx + 1][0] if idx + 1 < len(parsed) else data_bytes
            nbytes = max(0, nxt - off)
            if not any(p.search(name) for p in patterns):
                gpu_weight_bytes += nbytes
    weight_mib = math.ceil(gpu_weight_bytes / (1024 * 1024))
    kv_base = 640 if kv_q8 else 960
    kv_mib = int(math.ceil(kv_base * max(0.5, float(n_ctx) / 8192.0)))
    return weight_mib + kv_mib


class _Runtime:
    def __init__(self, library, model, projector, threads, gpu_layers=0, config=None):
        self.lib = library
        self.cancel = None
        self.config = config
        self.callback = _ABORT(lambda _: self.cancel is not None and self.cancel.is_set())
        if config is None:
            self.handle = self.lib.oc_open(
                str(model).encode(), str(projector).encode(), threads, gpu_layers, self.callback, None,
            )
        else:
            patterns = CPU_MOE_PATTERNS.get(getattr(config, "cpu_moe", "off"), "")
            if patterns and gpu_layers > 0:
                if not hasattr(self.lib, "oc_open_v3"):
                    raise ValueError("cpu_moe requires a rebuilt bridge with oc_open_v3 (scripts/build_llamacpp.sh)")
                self.handle = self.lib.oc_open_v3(
                    str(model).encode(), str(projector or "").encode(), threads, gpu_layers,
                    config.n_ctx, config.n_ubatch, config.n_seq_max, int(config.kv_q8),
                    patterns.encode(), self.callback, None,
                )
            else:
                self.handle = self.lib.oc_open_v2(
                    str(model).encode(), str(projector or "").encode(), threads, gpu_layers,
                    config.n_ctx, config.n_ubatch, config.n_seq_max, int(config.kv_q8), self.callback, None,
                )
        if not self.handle:
            raise ResourceExhausted("Unable to load the verified llama.cpp model/context")

    def close(self):
        if self.handle:
            self.lib.oc_close(self.handle)
            self.handle = None

    def clear(self):
        if self.handle:
            self.lib.oc_clear(self.handle)
        self.cancel = None

    def _check(self, status):
        _cancelled(self.cancel)
        if status == -200:
            raise Cancelled("Client disconnected")
        if status in {-2, -3}:
            raise ResourceExhausted("llama.cpp memory is temporarily unavailable")
        if status in {-106, -110}:
            raise InputTooLong("Input exceeds the configured context or microbatch")
        if status:
            raise RuntimeError(f"llama.cpp evaluation failed (status {status})")

    def eval(self, tokens, answers, *, position=0, reset=True):
        _cancelled(self.cancel)
        output = (C.c_float * len(answers))()
        self._check(self.lib.oc_eval(
            self.handle, (C.c_int32 * len(tokens))(*tokens), len(tokens), position, int(reset),
            (C.c_int32 * len(answers))(*answers), len(answers), output,
        ))
        return list(output)

    def prefix(self, tokens, *, causal=True):
        _cancelled(self.cancel)
        self._check(self.lib.oc_prefix(self.handle, (C.c_int32 * len(tokens))(*tokens), len(tokens), int(causal)))

    def fork_eval(self, suffixes, answers, *, causal=True):
        """Logits of each branch's answers plus its full-vocabulary logZ."""
        _cancelled(self.cancel)
        flat = [token for suffix in suffixes for token in suffix]
        answer_flat = [token for ids in answers for token in ids]
        output = (C.c_float * max(1, len(answer_flat)))()
        logz = (C.c_float * len(suffixes))()
        status = self.lib.oc_fork_eval(
            self.handle, (C.c_int32 * len(flat))(*flat),
            (C.c_int32 * len(suffixes))(*map(len, suffixes)), len(suffixes), int(causal),
            (C.c_int32 * max(1, len(answer_flat)))(*answer_flat),
            (C.c_int32 * len(answers))(*map(len, answers)), output, logz,
        )
        if status == 1:
            # llama_decode found no KV slot for the wave.
            raise ResourceExhausted("llama.cpp KV cache is full")
        self._check(status)
        values, offset = [], 0
        for ids in answers:
            values.append(list(output[offset:offset + len(ids)]))
            offset += len(ids)
        return values, list(logz)

    def lora(self, path, scale=1.0):
        status = self.lib.oc_lora(self.handle, str(path).encode() if path else b"", float(scale))
        if status:
            raise ValueError(f"Unable to apply the runtime LoRA adapter (status {status})")

    def image_tokens(self, prompt, image_token, wrapper=QWEN_IMAGE_WRAPPER, capacity=MAX_SEQUENCE_TOKENS):
        _cancelled(self.cancel)
        if "<__media__>" in prompt.rendered or prompt.rendered.count(wrapper) != len(prompt.assets):
            raise UnsupportedDecision("Input contains reserved or mismatched media placeholder tokens")
        text = prompt.rendered.replace(wrapper, "<__media__>")
        paths = (C.c_char_p * len(prompt.assets))(*(path.encode() for path, _ in prompt.assets))
        hashes = (C.c_char_p * len(prompt.assets))(*(digest.encode() for _, digest in prompt.assets))
        tokens = (C.c_int32 * capacity)()
        count = self.lib.oc_media_prepare(
            self.handle, text.encode(), paths, hashes, len(prompt.assets), image_token,
            tokens, capacity,
        )
        if count == -106:
            raise InputTooLong("Image and text exceed the model token limit")
        if count < 0:
            self._check(count)
        return list(tokens[:count])

    def image_eval(self, prompt, image_token, wrapper=QWEN_IMAGE_WRAPPER, capacity=MAX_SEQUENCE_TOKENS):
        if self.image_tokens(prompt, image_token, wrapper, capacity) != prompt.tokens:
            raise RuntimeError("Image-token alignment changed within a request")
        answers = (C.c_int32 * len(prompt.answer_ids))(*prompt.answer_ids)
        output = (C.c_float * len(answers))()
        self._check(self.lib.oc_media_eval(self.handle, answers, len(answers), output))
        return list(output)


def _library(path):
    lib = C.CDLL(str(path))
    signatures = {
        "oc_abi_version": ([], C.c_int),
        "oc_has_gpu": ([], C.c_int),
        "oc_open": ([C.c_char_p, C.c_char_p, C.c_int, C.c_int, _ABORT, C.c_void_p], C.c_void_p),
        "oc_open_v2": ([C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                        _ABORT, C.c_void_p], C.c_void_p),
        "oc_close": ([C.c_void_p], None),
        "oc_clear": ([C.c_void_p], None),
        "oc_eval": ([C.c_void_p, _INTS, C.c_int, C.c_int, C.c_int, _INTS, C.c_int, _FLOATS], C.c_int),
        "oc_save_prefix": ([C.c_void_p, C.c_int], C.c_size_t),
        "oc_restore_prefix": ([C.c_void_p], C.c_int),
        "oc_prefix": ([C.c_void_p, _INTS, C.c_int, C.c_int], C.c_int),
        "oc_fork_eval": ([C.c_void_p, _INTS, _INTS, C.c_int, C.c_int, _INTS, _INTS, _FLOATS, _FLOATS], C.c_int),
        "oc_lora": ([C.c_void_p, C.c_char_p, C.c_float], C.c_int),
        "oc_media_prepare": ([C.c_void_p, C.c_char_p, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p), C.c_int, C.c_int, _INTS, C.c_int], C.c_int),
        "oc_media_eval": ([C.c_void_p, _INTS, C.c_int, _FLOATS], C.c_int),
    }
    # Check the ABI before binding v2-only symbols, so an old bridge fails cleanly.
    lib.oc_abi_version.argtypes, lib.oc_abi_version.restype = [], C.c_int
    if lib.oc_abi_version() != BRIDGE_ABI:
        raise ValueError("Unsupported OpenChoice llama.cpp bridge ABI; rebuild with scripts/build_llamacpp.sh")
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, result
    if hasattr(lib, "oc_open_v3"):
        lib.oc_open_v3.argtypes = [
            C.c_char_p, C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
            C.c_char_p, _ABORT, C.c_void_p,
        ]
        lib.oc_open_v3.restype = C.c_void_p
    return lib


def _game_running():
    """Linux Steam app IDs and Wine/Proton runtime processes, not the Steam client."""
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            name = (process / "comm").read_text().strip().lower()
            if name.startswith(("wine", "proton")):
                return True
            environment = (process / "environ").read_bytes()
            for item in environment.split(b"\0"):
                key, _, value = item.partition(b"=")
                if key in {b"SteamAppId", b"SteamGameId"} and value not in {b"", b"0"}:
                    return True
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return False


def _free_vram_mib():
    try:
        value = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=1.5,
        )
        return int(value.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class _Branch:
    """One rendered prompt of one question view, split at the end of Evidence."""
    head: str
    tail: str
    answers: tuple[str, ...]
    assets: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class _Spec:
    kind: str                 # choice | categorical | independent | noul
    branches: tuple[int, ...]
    views: tuple = ()


class LlamaCppEngine:
    """Exact native slot logits from a verified GGUF package; no answer generation.

    ``gpu="off"`` loads a CPU-only library. ``gpu="auto"`` keeps that model
    resident and admits GPU layers (four for v1, ``gpu_layers`` for v2) only
    after 60 game-free seconds with 2 GiB beyond the conservative profile
    allowance available. Game detection or less than 1 GiB free releases GPU
    weights at a request boundary; readmission waits another 60 seconds. The
    CUDA library retains a small driver context even while only the CPU model
    is active. CPU/GPU probabilities may differ.

    v1 prompts are checked against strict per-forward and per-decision limits
    before decoding; prefix state is reused only on identical 512-token
    boundaries within one request. v2 prompts share one exact token-ID prefix
    per request (no floor) and fork every question view as its own sequence.
    All state is cleared after each request. Verified local image assets are
    supported by ``predict_rows`` on CPU; the HTTP surface stays text-only.
    """

    _row = staticmethod(decision_row)

    def __init__(self, model, threads=12, gpu="off", runtime=None, *, symmetry=None, max_context=None,
                 kv_q8=None, gpu_layers=None, score_mode=None, mask_mode=None, n_ubatch=None, cpu_moe=None):
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if gpu not in {"off", "auto", "force"}:
            raise ValueError("gpu must be off, auto, or force")
        self.manifest_path = Path(model).resolve() / "manifest.json"
        self.root = self.manifest_path.parent
        self.manifest = json.loads(self.manifest_path.read_text())
        schema = self.manifest.get("schema_version")
        if schema == "openchoice-gguf-v1":
            self.version = 1
            if self.manifest.get("quantization") != "Q4_K_M":
                raise ValueError("Expected an openchoice-gguf-v1 Q4_K_M package")
            if self.manifest.get("llama_commit") not in {LLAMA_COMMIT, *LEGACY_LLAMA_COMMITS}:
                raise ValueError("Unverified llama.cpp revision")
            if any(value is not None for value in (symmetry, max_context, kv_q8, mask_mode, n_ubatch, cpu_moe)) or score_mode == "categorical":
                raise ValueError("v2 serving options require an openchoice-gguf-v2 package")
        elif schema == "openchoice-gguf-v2":
            self.version = 2
            quantization = self.manifest.get("quantization")
            if not isinstance(quantization, str) or not quantization:
                raise ValueError("openchoice-gguf-v2 packages must declare a quantization")
            if self.manifest.get("llama_commit") != LLAMA_COMMIT:
                raise ValueError("Unverified llama.cpp revision")
        else:
            raise ValueError("Expected an openchoice-gguf-v1 Q4_K_M or openchoice-gguf-v2 package")
        self._verify_files()
        self.model_path = self._artifact("model")
        self.checkpoint = self.root
        self.processor = self._load_processor()
        self.threads, self.gpu_mode = threads, gpu
        if self.version == 1:
            self._init_v1(gpu_layers)
        else:
            self._init_v2(symmetry=symmetry, max_context=max_context, kv_q8=kv_q8,
                          gpu_layers=gpu_layers, score_mode=score_mode,
                          mask_mode=mask_mode, n_ubatch=n_ubatch, cpu_moe=cpu_moe)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._monitor = None
        self._gpu = None
        runtime_root = Path(runtime) if runtime else Path(__file__).resolve().parents[1] / ".runtime"
        build = json.loads((runtime_root / "build.json").read_text())
        if build.get("llama_commit") != LLAMA_COMMIT or build.get("bridge_source_sha256") != _sha256(Path(__file__).with_name("llamacpp_bridge.cpp")):
            raise ValueError("Rebuild the pinned runtime with scripts/build_llamacpp.sh")
        patch = Path(__file__).resolve().parents[1] / "patches" / "gemma4-dense-only.patch"
        if patch.is_file() and build.get("patch_sha256") != _sha256(patch):
            raise ValueError("Rebuild the pinned runtime with scripts/build_llamacpp.sh (patch changed)")
        kind = "cuda" if gpu in {"auto", "force"} else "cpu"
        self.lib = _library(runtime_root / f"llamacpp-bridge-{kind}.so")
        if gpu in {"auto", "force"} and not self.lib.oc_has_gpu():
            raise ValueError(f"GPU {gpu} requires a CUDA-enabled bridge")
        if gpu == "force":
            self.last_device = "gpu"
            self._cpu = None
            self._gpu = self._open_runtime(self._gpu_config["layers"])
        else:
            self.last_device = "cpu"
            self._cpu = self._open_runtime(0)
        self._quiet_since = None
        self._last_release = -math.inf
        if gpu == "auto":
            self._monitor = threading.Thread(target=self._monitor_gpu, name="openchoice-gpu-policy", daemon=True)
            self._monitor.start()

    # -- package loading -------------------------------------------------

    def _verify_files(self):
        for name, digest in self.manifest["files"].items():
            path = self.root / name
            if Path(name).is_absolute() or ".." in Path(name).parts or not path.resolve().is_relative_to(self.root) or _sha256(path) != digest:
                raise ValueError(f"Runtime artifact integrity mismatch: {name}")

    def _artifact(self, name, optional=False):
        value = self.manifest.get(name)
        if value is None and optional:
            return None
        if value not in self.manifest["files"]:
            raise ValueError(f"Unverified runtime artifact: {name}")
        return self.root / value

    def _load_processor(self):
        processor_root = (self.root / self.manifest["processor"]).resolve()
        if Path(self.manifest["processor"]).is_absolute() or not processor_root.is_relative_to(self.root):
            raise ValueError("Processor must be stored within the verified runtime")
        # Every local processor file, including the chat template, must be hashed.
        for path in processor_root.rglob("*"):
            if path.is_file() and str(path.relative_to(self.root)) not in self.manifest["files"]:
                raise ValueError("Unverified processor file")
        return AutoTokenizer.from_pretrained(processor_root, local_files_only=True)

    def _init_v1(self, gpu_layers):
        self.projector_path = self._artifact("projector")
        config_path = self._artifact("checkpoint_config")
        config = json.loads(config_path.read_text())
        if config["config"]["arm"] != "slot":
            raise ValueError("The exact-logit GGUF backend requires a slot checkpoint")
        if config["config"]["revision"] != self.manifest["base_revision"]:
            raise ValueError("Checkpoint and GGUF base revisions differ")
        self.image_token = self.processor.convert_tokens_to_ids("<|image_pad|>")
        self.image_wrapper = QWEN_IMAGE_WRAPPER
        self.config = None
        self.lora = None
        self.default_model = f"openchoice-gguf-{self.manifest['files'][self.manifest['model']][:16]}-q4km"
        self.supports_vision = self.projector_path is not None
        self.models = {self.default_model: {
            "kind": "native-slot GGUF Q4_K_M; Choice 1–26, Score 1–10, Noul scalar",
            "vision": self.supports_vision,
        }}
        self.max_questions, self.max_score_levels, self.max_total_options = 64, 10, 2048
        self.score_mode = "legacy"
        # Four layers measured near 1.9 GiB on RTX 4060; round up for admission.
        layers = 4 if gpu_layers is None else gpu_layers
        self._gpu_config = {"layers": layers, "peak_vram_mib": max(2048, 512 * layers)}

    def _init_v2(self, *, symmetry, max_context, kv_q8, gpu_layers, score_mode, mask_mode=None, n_ubatch=None, cpu_moe=None):
        manifest = self.manifest
        self.projector_path = self._artifact("projector", optional=True)
        settings = {**V2_RUNTIME_DEFAULTS, **manifest.get("runtime", {})}
        if max_context is not None:
            settings["n_ctx"] = max_context
        if n_ubatch is not None:
            settings["n_ubatch"] = n_ubatch
        if kv_q8 is not None:
            settings["kv_q8"] = kv_q8
        if gpu_layers is not None:
            settings["gpu_layers"] = gpu_layers
        if cpu_moe is not None:
            settings["cpu_moe"] = cpu_moe
        self.prompt_format = manifest.get("prompt_format", "openchoice-v1")
        if self.prompt_format not in PROMPT_FORMATS:
            raise ValueError(f"prompt_format must be one of {PROMPT_FORMATS}")
        self.mask_mode = mask_mode or manifest.get("mask_mode", "causal")
        if self.mask_mode not in MASK_MODES:
            raise ValueError(f"mask_mode must be one of {MASK_MODES}")
        self.config = RuntimeConfig(
            settings["n_ctx"], min(settings["n_ubatch"], settings["n_ctx"]),
            settings["n_seq_max"], settings["kv_q8"], settings["cpu_moe"],
        )
        layers = settings["gpu_layers"]
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 0:
            raise ValueError("gpu_layers must be a nonnegative integer")
        if "peak_vram_mib" in settings and isinstance(settings["peak_vram_mib"], int) and settings["peak_vram_mib"] > 0:
            peak_vram_mib = settings["peak_vram_mib"]
        elif self.config.cpu_moe != "off":
            try:
                peak_vram_mib = estimate_gpu_vram_mib(
                    self.model_path, cpu_moe=self.config.cpu_moe, n_ctx=self.config.n_ctx, kv_q8=self.config.kv_q8,
                )
            except Exception:
                peak_vram_mib = 3600
        else:
            peak_vram_mib = max(2048, 512 * (layers or 4))
        self._gpu_config = {"layers": layers or (999 if self.config.cpu_moe != "off" else 4), "peak_vram_mib": peak_vram_mib}
        self.score_mode = score_mode or manifest.get("score_mode", "categorical")
        if self.score_mode not in V2_SCORE_MODES:
            raise ValueError(f"score_mode must be one of {V2_SCORE_MODES}")
        self.symmetry = symmetry or manifest.get("symmetry", "none")
        if self.symmetry not in SYMMETRY_MODES:
            raise ValueError(f"symmetry must be one of {SYMMETRY_MODES}")
        self.slot_tokens = manifest.get("slot_tokens")
        if self.slot_tokens:
            self.max_choice = len(alias_labels(len(self.slot_tokens), self.slot_tokens))
        elif self.prompt_format == QEV_PROMPT_VERSION:
            self.max_choice = min(len(QEV_SLOT_LABELS), 255)
        else:
            self.max_choice = 52
        self.max_score_levels = min(self.max_choice, 52)
        self.max_questions, self.max_total_options = V2_MAX_QUESTIONS, V2_MAX_TOTAL_OPTIONS
        self.image_wrapper = manifest.get("image_placeholder", QWEN_IMAGE_WRAPPER)
        image_pad = manifest.get("image_token", "<|image_pad|>")
        self.image_token = self.processor.convert_tokens_to_ids(image_pad)
        lora = manifest.get("lora")
        self.lora = None
        if lora is not None:
            if not isinstance(lora, dict) or lora.get("file") not in manifest["files"]:
                raise ValueError("Unverified runtime artifact: lora")
            scale = lora.get("scale", 1.0)
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
                raise ValueError("lora.scale must be a finite number")
            self.lora = (self.root / lora["file"], float(scale))
        model_sha256 = manifest["files"][manifest["model"]]
        header = gguf_meta.read_header(self.model_path)
        arch = header.architecture or "unknown"
        if self.mask_mode != "causal" and arch == "gemma4":
            env = os.environ.get("OC_GEMMA4_NON_CAUSAL_DENSE", "")
            if header.get("gemma4.attention.non_causal_dense") is not True and env in {"", "0"}:
                raise ValueError(
                    "Gemma 4 non-causal masks need gemma4.attention.non_causal_dense=true "
                    "(scripts/graft_decision_metadata.py --non-causal-dense) or OC_GEMMA4_NON_CAUSAL_DENSE=1"
                )
        self.template_hash = hashlib.sha256((_template_text(self.processor) or "").encode()).hexdigest()
        self.temperatures = {"choice": 1.0, "score": 1.0, "noul": 1.0}
        self.temperature_source = "none"
        embedded = {key: header.get(f"{arch}.decision.temperature.{key}") for key in self.temperatures}
        if any(value is not None for value in embedded.values()):
            for key, value in embedded.items():
                if value is not None:
                    if not 0.5 <= value <= 4.0:
                        raise ValueError(f"Embedded {key} temperature lies outside [0.5, 4.0]")
                    self.temperatures[key] = float(value)
            self.temperature_source = "gguf"
        calibration = self._artifact("calibration", optional=True)
        if calibration is not None:
            artifact = CalibrationArtifact.load(
                calibration, model_sha256=model_sha256, quantization=manifest["quantization"],
                mask_mode=self.mask_mode, template_hash=self.template_hash, symmetry_mode=self.symmetry,
                backend=CALIBRATION_BACKEND,
            )
            self.temperatures.update(artifact.temperatures)
            self.temperature_source = "calibration"
        quant = manifest["quantization"].lower()
        self.default_model = f"openchoice-gguf-{model_sha256[:16]}-{quant}"
        self.supports_vision = self.projector_path is not None
        vision_tag = ", vision" if self.supports_vision else ""
        self.models = {self.default_model: {
            "kind": (f"native-slot GGUF {manifest['quantization']} v2; Choice 1–{self.max_choice}, "
                     f"Score 1–{self.max_score_levels} ({self.score_mode}), Noul scalar; "
                     f"mask {self.mask_mode}, symmetry {self.symmetry}, context {self.config.n_ctx}{vision_tag}"),
            "temperature": dict(self.temperatures),
            "vision": self.supports_vision,
        }}

    def _open_runtime(self, layers):
        runtime = _Runtime(self.lib, self.model_path, self.projector_path, self.threads, layers, self.config)
        if self.lora is not None:
            try:
                runtime.lora(*self.lora)
            except ValueError:
                runtime.close()
                raise
        return runtime

    def resolve(self, model):
        if model in {self.default_model, "openchoice-latest", "jev-latest"}:
            return self.default_model
        raise KeyError(model)

    def close(self):
        self._stop.set()
        if self._monitor is not None:
            self._monitor.join()
            self._monitor = None
        with self._lock:
            if self._gpu is not None:
                self._gpu.close()
                self._gpu = None
            if self._cpu is not None:
                self._cpu.close()
                self._cpu = None

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def _monitor_gpu(self):
        while not self._stop.wait(GPU_POLL_SECONDS):
            if self._lock.acquire(blocking=False):
                try:
                    self._poll_gpu(admit=True)
                finally:
                    self._lock.release()

    def _poll_gpu(self, *, admit=False):
        if self.gpu_mode != "auto":
            return
        game, free = _game_running(), _free_vram_mib()
        now = time.monotonic()
        if game or free is None:
            self._quiet_since = None
        elif self._quiet_since is None:
            # Start at the first observed game-free instant, not the last game
            # observation: the latter could shorten quiet time by one poll period.
            self._quiet_since = now
        reason = "game" if game else "unavailable" if free is None else "low-vram"
        if self._gpu is not None and (game or free is None or free < GPU_RETENTION_RESERVE_MIB):
            self._gpu.close()
            self._gpu = None
            self._last_release = time.monotonic()
            _LOG.info("GPU released: reason=%s free_mib=%s", reason, free)
        elif (
            admit and self._gpu is None and not game and free is not None
            and self._quiet_since is not None
            and now - max(self._quiet_since, self._last_release) >= GPU_QUIET_SECONDS
            and free >= self._gpu_config["peak_vram_mib"] + GPU_ADMISSION_RESERVE_MIB
        ):
            try:
                self._gpu = self._open_runtime(self._gpu_config["layers"])
            except ResourceExhausted:
                self._last_release = time.monotonic()
                _LOG.info("GPU released: reason=allocation-failed free_mib=%s", free)
                return
            after = _free_vram_mib()
            _LOG.info("GPU admitted: reason=quiet-and-headroom layers=%s free_before_mib=%s free_after_mib=%s", self._gpu_config["layers"], free, after)
            # A game may have launched while weights were loading.
            game_after = _game_running()
            if game_after or after is None:
                self._quiet_since = None
            if game_after or after is None or after < GPU_RETENTION_RESERVE_MIB:
                self._gpu.close()
                self._gpu = None
                self._last_release = time.monotonic()
                _LOG.info("GPU released: reason=gate-changed-during-load free_mib=%s", after)

    # -- v1 (openchoice-gguf-v1) ----------------------------------------

    def _prepare_row(self, row, asset_root):
        primitive = row["primitive"]
        options = [option["text"] for option in row.get("options", [])]
        # Reuse the exact serving capability checks; never reconstruct its prompt.
        self._row(row["context"], Decision(row["question"], ["True", "False"] if primitive == "noul" else options, primitive))
        if primitive == "noul" and options:
            raise UnsupportedDecision("Native Noul rows do not contain a Choice menu")
        menus = [options] if primitive == "choice" else [[option] for option in options] if primitive == "score" else [[]]
        answers = string.ascii_uppercase[:len(options)] if primitive == "choice" else ["Yes", "No"]
        root = Path(asset_root).resolve()
        assets = []
        for asset in row.get("assets", []):
            path = (root / asset["path"]).resolve()
            if not path.is_relative_to(root) or _sha256(path) != asset["sha256"]:
                raise ValueError("Image asset path/hash mismatch")
            assets.append((str(path), asset["sha256"]))
        prepared = []
        total = 0
        for menu in menus:
            rendered, _ = render_decision_prompt(self.processor, row, menu, primitive == "choice")
            ids = native_answer_ids(self.processor, rendered, answers)
            if assets:
                tokens = self._cpu.image_tokens(_Prepared(rendered, [], ids, tuple(assets)), self.image_token)
            else:
                tokens = self.processor.encode(rendered, add_special_tokens=False)
            if len(tokens) > MAX_SEQUENCE_TOKENS:
                raise InputTooLong("Native sequence exceeds max_sequence_tokens; no truncation allowed")
            total += len(tokens)
            if total > MAX_DECISION_TOKENS:
                raise InputTooLong("Decision exceeds max_decision_tokens; no partial menu allowed")
            prepared.append(_Prepared(rendered, tokens, ids, tuple(assets)))
        return prepared

    def predict(self, model, state, questions, cancel=None, *, images=None):
        if self.version == 2:
            return self._predict_v2(model, state, questions, cancel, images=images)
        if images:
            raise UnsupportedDecision("v1 packages accept images only through predict_rows()")
        independent = []
        for question in questions:
            if question.primitive == "score" and question.score_mode == "categorical":
                raise UnsupportedDecision("Categorical Score requires an openchoice-gguf-v2 package")
            independent.append(question.primitive == "score" and question.score_mode == "independent")
        prediction = self.predict_rows(
            [self._row(state, question) for question in questions], self.checkpoint,
            model=model, cancel=cancel,
        )
        if not any(independent):
            return prediction
        # Legacy rows hold logsigmoid(d); expose sigmoid(d) as raw supports.
        supports = [[math.exp(value) for value in row] if flag else None
                    for row, flag in zip(prediction.logits, independent, strict=True)]
        return BatchPrediction(prediction.model, prediction.logits, prediction.input_tokens, supports)

    def predict_rows(self, rows, asset_root, *, model="openchoice-latest", cancel=None, reuse_prefix=True):
        resolved = self.resolve(model)
        if self.version == 2:
            return self._predict_v2_rows(resolved, rows, None, cancel, asset_root=asset_root)
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("The llama.cpp engine is closed")
            _cancelled(cancel)
            self._poll_gpu()
            # Offline multimodal requests remain CPU-only, including the projector.
            runtime = self._cpu if any(row.get("assets") for row in rows) else self._gpu or self._cpu
            self.last_device = "gpu" if runtime is self._gpu else "cpu"
            runtime.cancel = cancel
            try:
                prepared = []
                for row in rows:
                    _cancelled(cancel)
                    prepared.append(self._prepare_row(row, asset_root))
                flat = [prompt for group in prepared for prompt in group]
                groups = {}
                for index, prompt in enumerate(flat):
                    key = tuple(prompt.tokens[:MICROBATCH_TOKENS]) if reuse_prefix and not prompt.assets and len(prompt.tokens) > MICROBATCH_TOKENS else index
                    groups.setdefault(key, []).append(index)
                outputs = [None] * len(flat)
                for indices in groups.values():
                    _cancelled(cancel)
                    prefix = 0
                    first = flat[indices[0]]
                    if len(indices) > 1:
                        common = min(len(flat[index].tokens) for index in indices) - 1
                        for index in indices[1:]:
                            tokens = flat[index].tokens
                            common = next((i for i in range(common) if first.tokens[i] != tokens[i]), common)
                        prefix = common // MICROBATCH_TOKENS * MICROBATCH_TOKENS
                    if prefix:
                        runtime.eval(first.tokens[:prefix], [])
                        if not self.lib.oc_save_prefix(runtime.handle, prefix):
                            raise ResourceExhausted("Unable to save request prefix state")
                    for order, index in enumerate(indices):
                        _cancelled(cancel)
                        prompt = flat[index]
                        if prompt.assets:
                            outputs[index] = runtime.image_eval(prompt, self.image_token)
                        else:
                            if prefix and order and self.lib.oc_restore_prefix(runtime.handle) != prefix:
                                raise RuntimeError("Unable to restore request prefix state")
                            outputs[index] = runtime.eval(prompt.tokens[prefix:], prompt.answer_ids, position=prefix, reset=not prefix)
                logits, offset = [], 0
                for row, prompts in zip(rows, prepared):
                    results = outputs[offset:offset + len(prompts)]
                    offset += len(prompts)
                    if row["primitive"] == "choice":
                        logits.append(results[0])
                    else:
                        differences = [np.float32(pair[0]) - np.float32(pair[1]) for pair in results]
                        if row["primitive"] == "noul":
                            logits.append([float(differences[0]), 0.0])
                        else:
                            logits.append([float(-np.logaddexp(np.float32(0), -value)) for value in differences])
                return BatchPrediction(resolved, logits, sum(len(prompt.tokens) for prompt in flat))
            except MemoryError:
                raise ResourceExhausted("CPU memory is temporarily unavailable") from None
            finally:
                runtime.clear()
                self._poll_gpu()

    # -- v2 (openchoice-gguf-v2) ----------------------------------------

    def _render_split(self, row, candidates, aliases, *, labels=None, instruction=None):
        """Render a prompt and split it right after the Evidence line."""
        rendered, _ = render_decision_prompt(self.processor, row, candidates, aliases, labels=labels, instruction=instruction)
        evidence = "Evidence: " + quote(row["context"]) + "\n"
        cut = rendered.index(evidence) + len(evidence)
        return rendered[:cut], rendered[cut:]

    def _resolve_v2_assets(self, row, asset_root):
        raw_assets = row.get("assets") or ()
        if not raw_assets:
            return ()
        resolved = []
        root = Path(asset_root).resolve() if asset_root is not None else None
        for asset in raw_assets:
            if isinstance(asset, tuple) and len(asset) == 2:
                path = Path(asset[0]).resolve()
                digest = str(asset[1])
            elif isinstance(asset, dict):
                raw_path = asset["path"]
                path = (root / raw_path).resolve() if root is not None and not Path(raw_path).is_absolute() else Path(raw_path).resolve()
                if root is not None and not path.is_relative_to(root):
                    raise ValueError("Image asset path escapes asset_root")
                digest = str(asset["sha256"])
            else:
                raise ValueError("Invalid image asset entry")
            if not path.is_file() or _sha256(path) != digest:
                raise ValueError("Image asset path/hash mismatch")
            resolved.append((str(path), digest))
        return tuple(resolved)

    def _v2_specs(self, rows, decisions, *, asset_root=None):
        """Branches (one per question view) and per-question readout specs."""
        if getattr(self, "prompt_format", "openchoice-v1") == QEV_PROMPT_VERSION:
            return self._v2_specs_qev(rows, decisions, asset_root=asset_root)
        branches, specs = [], []

        def add(row, candidates, aliases, answers, assets, **kwargs):
            head, tail = self._render_split(row, candidates, aliases, **kwargs)
            branches.append(_Branch(head, tail, tuple(answers), assets))
            return len(branches) - 1

        for row, decision in zip(rows, decisions, strict=True):
            primitive = row["primitive"]
            options = [option["text"] for option in row.get("options", [])]
            assets = self._resolve_v2_assets(row, asset_root)
            if primitive == "choice":
                labels = alias_labels(len(options), self.slot_tokens)
                views = make_views("choice", len(options), self.symmetry)
                indices = [add(row, apply_view(options, view), True, labels, assets, labels=labels) for view in views]
                specs.append(_Spec("choice", tuple(indices), tuple(views)))
            elif primitive == "score":
                mode = (decision.score_mode if decision is not None and decision.score_mode else self.score_mode)
                if mode not in V2_SCORE_MODES:
                    raise UnsupportedDecision("score_mode must be categorical or independent")
                if mode == "categorical":
                    # One forward over every lettered rubric level; never permuted.
                    labels = alias_labels(len(options), self.slot_tokens)
                    index = add(row, options, True, labels, assets, labels=labels, instruction=SCORE_CATEGORICAL_INSTRUCTION)
                    specs.append(_Spec("categorical", (index,)))
                else:
                    indices = [add(row, [option], False, ("Yes", "No"), assets) for option in options]
                    specs.append(_Spec("independent", tuple(indices)))
            else:
                views = make_views("noul", 0, self.symmetry if decision is not None else "none")
                indices = []
                for view in views:
                    variant = row
                    if view.polarity < 0:
                        statement = decision.instructions or "The statement in the state is true."
                        variant = dict(row, question=noul_question(*noul_complement(
                            statement, decision.true_criterion, decision.false_criterion)))
                    indices.append(add(variant, [], False, ("Yes", "No"), assets))
                specs.append(_Spec("noul", tuple(indices), tuple(views)))
        return branches, specs

    def _v2_specs_qev(self, rows, decisions, *, asset_root=None):
        """Render branches using the exact ``qev-labels-v2`` contract."""
        branches, specs = [], []

        def add_qev(state, primitive, instructions, names, descriptions, assets):
            head, tail, answers = render_qev_split(
                self.processor,
                state,
                primitive,
                instructions,
                names,
                descriptions,
                slot_tokens=self.slot_tokens,
                num_images=len(assets),
            )
            branches.append(_Branch(head, tail, tuple(answers), assets))
            return len(branches) - 1

        for row, decision in zip(rows, decisions, strict=True):
            primitive = row["primitive"]
            state = row["context"]
            options = [option["text"] for option in row.get("options", [])]
            assets = self._resolve_v2_assets(row, asset_root)
            instr = decision.instructions if decision is not None else row.get("question", "")
            if primitive == "choice":
                raw_names = (
                    list(decision.option_names)
                    if (decision is not None and decision.option_names is not None and len(decision.option_names) == len(options))
                    else [None] * len(options)
                )
                views = make_views("choice", len(options), self.symmetry)
                indices = [
                    add_qev(state, "choice", instr, apply_view(raw_names, view), apply_view(options, view), assets)
                    for view in views
                ]
                specs.append(_Spec("choice", tuple(indices), tuple(views)))
            elif primitive == "score":
                mode = (decision.score_mode if decision is not None and decision.score_mode else self.score_mode)
                if mode not in V2_SCORE_MODES:
                    raise UnsupportedDecision("score_mode must be categorical or independent")
                if mode == "categorical":
                    names = [f"level {i}" for i in range(len(options))]
                    index = add_qev(state, "score", instr, names, options, assets)
                    specs.append(_Spec("categorical", (index,)))
                else:
                    indices = [
                        add_qev(state, "noul", f"{instr}\nLevel: {option}", ["yes", "no"], [NOUL_DEFAULT_TRUE, NOUL_DEFAULT_FALSE], assets)
                        for option in options
                    ]
                    specs.append(_Spec("independent", tuple(indices)))
            else:
                true_desc = (
                    decision.true_criterion
                    if (decision is not None and decision.true_criterion is not None)
                    else NOUL_DEFAULT_TRUE
                )
                false_desc = (
                    decision.false_criterion
                    if (decision is not None and decision.false_criterion is not None)
                    else NOUL_DEFAULT_FALSE
                )
                views = make_views("noul", 0, self.symmetry)
                indices = []
                for view in views:
                    if view.polarity >= 0:
                        indices.append(add_qev(state, "noul", instr, ["yes", "no"], [true_desc, false_desc], assets))
                    else:
                        # Polarity -1 swaps option order (A=no, B=yes) so A/B slot bias cancels in noul_margin.
                        indices.append(add_qev(state, "noul", instr, ["no", "yes"], [false_desc, true_desc], assets))
                specs.append(_Spec("noul", tuple(indices), tuple(views)))
        return branches, specs

    def _tokenize(self, branches):
        """Exact token IDs per branch plus the token count of the shared head.

        The common head (template prefix + Evidence) is tokenized once and each
        tail separately; the split is verified against a full tokenization of
        the first and last branch and falls back to full tokenization otherwise.
        """
        heads = {branch.head for branch in branches}
        if len(heads) == 1:
            head = self.processor.encode(branches[0].head, add_special_tokens=False)
            tails = {}
            sequences = []
            for branch in branches:
                if branch.tail not in tails:
                    tails[branch.tail] = self.processor.encode(branch.tail, add_special_tokens=False)
                sequences.append(head + tails[branch.tail])
            checks = {0, len(branches) - 1}
            if all(self.processor.encode(branches[i].head + branches[i].tail, add_special_tokens=False) == sequences[i]
                   for i in checks):
                return sequences, len(head)
        sequences = [self.processor.encode(branch.head + branch.tail, add_special_tokens=False) for branch in branches]
        boundary = min(
            longest_common_prefix([self.processor.encode(branch.head, add_special_tokens=False), tokens])
            for branch, tokens in zip(branches, sequences)
        )
        return sequences, boundary

    def _answer_ids(self, branch, cache):
        # Answer tokens depend only on the fixed generation-prompt tail.
        rendered = branch.head + branch.tail
        key = (rendered[-512:], branch.answers)
        if key not in cache:
            cache[key] = native_answer_ids(self.processor, rendered[-512:], list(branch.answers))
        return cache[key]

    def _predict_v2(self, model, state, questions, cancel, *, images=None):
        resolved = self.resolve(model)
        if len(questions) > self.max_questions:
            raise UnsupportedDecision(f"v2 packages accept at most {self.max_questions} questions")
        rows = [decision_row(state, question, max_choice=self.max_choice, max_score=self.max_score_levels)
                for question in questions]
        if images:
            assets = tuple(images)
            rows = [dict(row, assets=assets) for row in rows]
        return self._predict_v2_rows(resolved, rows, list(questions), cancel)

    def _predict_v2_rows(self, resolved, rows, decisions, cancel, *, asset_root=None):
        decisions = decisions if decisions is not None else [None] * len(rows)
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("The llama.cpp engine is closed")
            _cancelled(cancel)
            self._poll_gpu()
            runtime = self._gpu or self._cpu
            self.last_device = "gpu" if runtime is self._gpu else "cpu"
            runtime.cancel = cancel
            try:
                branches, specs = self._v2_specs(rows, decisions, asset_root=asset_root)
                has_vision = any(branch.assets for branch in branches)
                if has_vision and self.projector_path is None:
                    raise UnsupportedDecision(
                        "This model package has no vision projector (mmproj); attach one with scripts/attach_vision_projector.py"
                    )
                outputs, log_z = [None] * len(branches), [None] * len(branches)
                telemetry = {
                    "unique_prefix_tokens": 0, "suffix_tokens": 0, "branches": len(branches),
                    "waves": 0, "naive_tokens": 0, "mask_mode": self.mask_mode, "symmetry": self.symmetry,
                }
                cache = {}
                # Text-only branches share one prefix per distinct state; multimodal
                # branches reuse encoded image embeddings by SHA-256 via libmtmd.
                groups = {}
                vision_indices = []
                for index, branch in enumerate(branches):
                    if branch.assets:
                        vision_indices.append(index)
                    else:
                        groups.setdefault(branch.head, []).append(index)
                for indices in groups.values():
                    _cancelled(cancel)
                    plan = self._v2_group(runtime, [branches[i] for i in indices], cache, cancel, indices, outputs, log_z)
                    telemetry["unique_prefix_tokens"] += plan.unique_prefix_tokens
                    telemetry["suffix_tokens"] += plan.suffix_tokens
                    telemetry["waves"] += len(plan.waves)
                    telemetry["naive_tokens"] += plan.naive_tokens
                if vision_indices:
                    unique_images = set()
                    for index in vision_indices:
                        _cancelled(cancel)
                        branch = branches[index]
                        rendered = branch.head + branch.tail
                        answers = self._answer_ids(branch, cache)
                        prep = _Prepared(rendered, [], answers, branch.assets)
                        tokens = runtime.image_tokens(
                            prep, self.image_token, wrapper=self.image_wrapper, capacity=self.config.n_ctx,
                        )
                        if len(tokens) > self.config.n_ctx:
                            raise InputTooLong("Native multimodal sequence exceeds configured context; no truncation allowed")
                        out = runtime.image_eval(
                            _Prepared(rendered, tokens, answers, branch.assets),
                            self.image_token, wrapper=self.image_wrapper, capacity=self.config.n_ctx,
                        )
                        outputs[index] = out
                        log_z[index] = logsumexp(out)
                        telemetry["suffix_tokens"] += len(tokens)
                        telemetry["naive_tokens"] += len(tokens)
                        telemetry["waves"] += 1
                        for _, digest in branch.assets:
                            unique_images.add(digest)
                    telemetry["vision_images"] = len(unique_images)
                    telemetry["vision_branches"] = len(vision_indices)
                logits, supports, legal = self._v2_readout(specs, outputs, log_z)
                telemetry["m_legal"] = legal
                telemetry["view_logits"] = [
                    [[float(x) for x in outputs[i]] for i in spec.branches]
                    for spec in specs
                ]
                total = telemetry["unique_prefix_tokens"] + telemetry["suffix_tokens"]
                return BatchPrediction(resolved, logits, total,
                                       supports if any(item is not None for item in supports) else None, telemetry)
            except MemoryError:
                raise ResourceExhausted("CPU memory is temporarily unavailable") from None
            finally:
                runtime.clear()
                self._poll_gpu()

    def _v2_group(self, runtime, branches, cache, cancel, indices, outputs, log_z):
        """Decode one shared prefix and fork every branch of one state."""
        sequences, boundary = self._tokenize(branches)
        config = self.config
        if max(map(len, sequences)) > config.n_ctx:
            raise InputTooLong("Native sequence exceeds the configured context; no truncation allowed")
        answers = [self._answer_ids(branch, cache) for branch in branches]
        if self.mask_mode == "auto_nc":
            prefix_causal = boundary > config.n_ubatch
            suffix_causal = any(len(seq) - boundary > config.n_ubatch for seq in sequences)
        else:
            prefix_causal = self.mask_mode != "block_nc"
            suffix_causal = self.mask_mode == "causal"
        # Non-causal masks were trained with the split right after Evidence;
        # causal attention may share the exact LCP, wherever it ends.
        max_prefix = None if self.mask_mode == "causal" else boundary
        if not prefix_causal and boundary > config.n_ubatch:
            raise InputTooLong("block_nc evidence exceeds one microbatch (raise runtime.n_ubatch)")
        try:
            plan = plan_shared_prefix(
                sequences, n_ctx=config.n_ctx, n_seq_max=config.n_seq_max, n_ubatch=config.n_ubatch,
                prefix_causal=prefix_causal, suffix_causal=suffix_causal, max_prefix=max_prefix,
            )
        except ValueError as exc:
            raise InputTooLong(str(exc)) from None
        if max_prefix is not None and plan.unique_prefix_tokens != boundary:
            raise RuntimeError("Non-causal prefix does not end at the Evidence boundary")
        runtime.prefix(list(plan.prefix), causal=prefix_causal)
        for wave in plan.waves:
            _cancelled(cancel)
            values, partitions = runtime.fork_eval(
                [plan.suffixes[i] for i in wave], [answers[i] for i in wave], causal=suffix_causal,
            )
            for i, value, partition in zip(wave, values, partitions, strict=True):
                outputs[indices[i]], log_z[indices[i]] = value, partition
        return plan

    def _v2_readout(self, specs, outputs, log_z):
        logits, supports, legal = [], [], []
        temperature = self.temperatures
        for spec in specs:
            values = [outputs[i] for i in spec.branches]
            legal.append(min(m_legal(outputs[i], log_z[i]) for i in spec.branches))
            if spec.kind == "choice":
                pooled = pool_views(values, list(spec.views))
                logits.append([float(value) / temperature["choice"] for value in pooled])
                supports.append(None)
            elif spec.kind == "categorical":
                # Raw alias logits: no logsigmoid clamp.
                logits.append([float(value) / temperature["score"] for value in log_softmax(values[0])])
                supports.append(None)
            elif spec.kind == "independent":
                differences = [float(np.float32(yes) - np.float32(no)) for yes, no in values]
                level = independent_supports(differences, temperature["score"])
                supports.append(level)
                # Server softmax of log(support) gives supports / sum(supports).
                logits.append([math.log(max(value, 1e-300)) for value in level])
            else:
                differences = [float(np.float32(yes) - np.float32(no)) for yes, no in values]
                margin = noul_margin(differences[0], differences[1] if len(differences) > 1 else None)
                logits.append([margin / temperature["noul"], 0.0])
                supports.append(None)
        return logits, supports, legal
