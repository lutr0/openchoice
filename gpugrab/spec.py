"""Strict job specification, loader and validator.

The spec is the single source of truth for what the grabber may do.  Unknown
keys are rejected, every type is checked, and every rule that bounds spend or
exposure is enforced here, before any provider is consulted.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROVIDERS = ("colab", "gce_spot", "gce_flex")
GCE_PROVIDERS = ("gce_spot", "gce_flex")

STORAGE_RW_SCOPE = "https://www.googleapis.com/auth/devstorage.read_write"
STORAGE_RO_SCOPE = "https://www.googleapis.com/auth/devstorage.read_only"
LOGGING_WRITE_SCOPE = "https://www.googleapis.com/auth/logging.write"
MONITORING_WRITE_SCOPE = "https://www.googleapis.com/auth/monitoring.write"
DEFAULT_GCE_SCOPES = [STORAGE_RW_SCOPE, LOGGING_WRITE_SCOPE]
# gcloud scope aliases -> canonical URLs.  Anything outside this allowlist is
# rejected; ``cloud-platform`` is rejected explicitly with a clearer message.
SCOPE_ALIASES = {
    "storage-rw": STORAGE_RW_SCOPE,
    "storage-ro": STORAGE_RO_SCOPE,
    "logging-write": LOGGING_WRITE_SCOPE,
    "monitoring-write": MONITORING_WRITE_SCOPE,
}
ALLOWED_SCOPES = frozenset(SCOPE_ALIASES.values())


@dataclass(frozen=True)
class ColabGpu:
    """Colab accelerator facts.  ``cu_per_hour`` is a deliberately
    conservative planning estimate; the live ``colab usage`` rate always
    overrides it once a runtime is assigned."""
    name: str
    vram_gib: float
    ram_gib: float
    cu_per_hour: float


COLAB_GPUS = {
    "T4": ColabGpu("T4", 15.0, 12.0, 2.0),
    "L4": ColabGpu("L4", 22.0, 53.0, 5.0),
    "A100": ColabGpu("A100", 39.5, 83.0, 12.0),
    "G4": ColabGpu("G4", 94.0, 170.0, 14.0),
    "H100": ColabGpu("H100", 79.0, 170.0, 19.0),
}


@dataclass(frozen=True)
class GceMachine:
    """Compute Engine accelerator-optimized shapes with bundled GPUs.
    ``usd_per_hour_*`` are conservative planning ceilings (Spot prices vary
    by zone and over time); the spec's ``max_usd`` is the binding cap."""
    machine_type: str
    gpu: str
    vram_gib: float
    ram_gib: float
    usd_per_hour_spot: float
    usd_per_hour_flex: float
    accelerator: str | None = None  # only for N1 shapes that need --accelerator


GCE_MACHINES = {
    "g2-standard-8": GceMachine("g2-standard-8", "L4", 22.0, 32.0, 0.45, 0.70),
    "g2-standard-16": GceMachine("g2-standard-16", "L4", 22.0, 64.0, 0.60, 0.95),
    "a2-highgpu-1g": GceMachine("a2-highgpu-1g", "A100", 39.5, 85.0, 1.60, 2.60),
    "a2-ultragpu-1g": GceMachine("a2-ultragpu-1g", "A100-80GB", 79.0, 170.0, 2.40, 3.60),
    "g4-standard-48": GceMachine("g4-standard-48", "RTX-PRO-6000", 94.0, 180.0, 2.20, 3.00),
    "n1-standard-8-t4": GceMachine("n1-standard-8", "T4", 15.0, 30.0, 0.30, 0.50,
                                   accelerator="type=nvidia-tesla-t4,count=1"),
}

JOB_ID_RE = re.compile(r"^[a-z][a-z0-9-]{0,30}[a-z0-9]$")
ATTEMPT_ID_RE = re.compile(r"^[a-z0-9]{1,8}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PROJECT_RE = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
ZONE_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+-[a-z]$")
SHA256_RE = re.compile(r"^(sha256:)?[0-9a-f]{64}$")
UNSPECIFIED_BIND_RE = re.compile(r"(^|[^0-9])0\.0\.0\.0([^0-9]|$)|\[::\]|^::$|^:::")


class SpecError(ValueError):
    """Raised for any spec that is malformed or violates a safety rule."""


@dataclass
class JobSpec:
    job_id: str
    owner_account: str
    checkpoint_uri: str
    script_path: str = "scripts/colab_train_runner.py"
    attempt_id: str = "a1"
    gcp_project: str = ""
    allowed_providers: list[str] = field(default_factory=lambda: ["colab"])
    gpu_preferences: list[str] = field(default_factory=lambda: ["L4", "A100", "G4", "T4"])
    gce_machine_types: list[str] = field(default_factory=lambda: ["g2-standard-8", "a2-highgpu-1g"])
    gce_zones: list[str] = field(default_factory=lambda: ["us-central1-a", "us-central1-b", "us-central1-c"])
    gce_service_account: str = ""
    gce_image_family: str = "common-cu128-ubuntu-2204-nvidia-570"
    gce_image_project: str = "deeplearning-platform-release"
    gce_boot_disk_gib: int = 200
    gce_request_valid_for: str = "2h"
    min_vram_gib: float = 20.0
    min_ram_gib: float = 24.0
    min_disk_gib: float = 60.0
    max_cu: float = 50.0
    max_usd: float = 0.0
    max_hours: float = 4.0
    max_cu_per_hour: float = 0.0  # 0 = no per-hour cap beyond max_cu
    teardown_reserve_cu: float = 2.0
    checkpoint_every_steps: int = 25
    checkpoint_every_seconds: int = 300
    heartbeat_stale_seconds: int = 900
    capacity_retries_per_tier: int = 3
    preemption_retries: int = 2
    script_args: list[str] = field(default_factory=list)
    data_hashes: dict[str, str] = field(default_factory=dict)
    port_bindings: list[str] = field(default_factory=list)
    allow_gce_overflow: bool = False
    allow_shared_account: bool = False
    dry_run: bool = True
    gce_scopes: list[str] = field(default_factory=lambda: list(DEFAULT_GCE_SCOPES))

    # ----------------------------------------------------------- derived
    @property
    def colab_enabled(self) -> bool:
        return "colab" in self.allowed_providers

    @property
    def gce_requested(self) -> list[str]:
        return [p for p in self.allowed_providers if p in GCE_PROVIDERS]

    def gce_gate_reason(self) -> str | None:
        """Why GCE providers are NOT eligible (None when they are)."""
        if not self.gce_requested:
            return "no gce provider in allowed_providers"
        if not self.allow_gce_overflow:
            return "allow_gce_overflow is false"
        if not self.max_usd > 0:
            return "max_usd is 0 (cash billing disabled)"
        return None

    def eligible_providers(self) -> list[str]:
        gce_ok = self.gce_gate_reason() is None
        return [p for p in self.allowed_providers if p == "colab" or (p in GCE_PROVIDERS and gce_ok)]

    def colab_tiers(self) -> list[ColabGpu]:
        """Colab GPUs from ``gpu_preferences`` that satisfy VRAM/RAM/rate
        constraints, in preference order."""
        out = []
        for name in self.gpu_preferences:
            gpu = COLAB_GPUS.get(name)
            if gpu is None or gpu.vram_gib < self.min_vram_gib or gpu.ram_gib < self.min_ram_gib:
                continue
            if self.max_cu_per_hour > 0 and gpu.cu_per_hour > self.max_cu_per_hour:
                continue
            out.append(gpu)
        return out

    def gce_tiers(self) -> list[GceMachine]:
        out = []
        for name in self.gce_machine_types:
            m = GCE_MACHINES[name]
            if m.vram_gib >= self.min_vram_gib and m.ram_gib >= self.min_ram_gib:
                out.append(m)
        return out

    def session_name(self, attempt_id: str | None = None) -> str:
        """The Colab session / GCE instance name this job owns."""
        return f"gpugrab-{self.job_id}-{attempt_id or self.attempt_id}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def spec_hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()

    def canonical_scopes(self) -> list[str]:
        return [SCOPE_ALIASES.get(s, s) for s in self.gce_scopes]

    # ---------------------------------------------------------- validate
    def validate(self) -> "JobSpec":
        errors: list[str] = []
        err = errors.append
        if not JOB_ID_RE.match(self.job_id or ""):
            err("job_id must match ^[a-z][a-z0-9-]{0,30}[a-z0-9]$ (it becomes a label and session name)")
        if not ATTEMPT_ID_RE.match(self.attempt_id or ""):
            err("attempt_id must be 1-8 lowercase alphanumerics")
        if not EMAIL_RE.match(self.owner_account or ""):
            err("owner_account must be the Google account email that owns the Colab/GCP billing")
        if not self.allowed_providers:
            err("allowed_providers must not be empty")
        for p in self.allowed_providers:
            if p not in PROVIDERS:
                err(f"unknown provider {p!r}; allowed: {', '.join(PROVIDERS)}")
        if len(set(self.allowed_providers)) != len(self.allowed_providers):
            err("allowed_providers contains duplicates")
        for g in self.gpu_preferences:
            if g not in COLAB_GPUS:
                err(f"unknown Colab GPU {g!r}; supported: {', '.join(COLAB_GPUS)}")
        for m in self.gce_machine_types:
            if m not in GCE_MACHINES:
                err(f"machine type {m!r} not in GCE allowlist: {', '.join(GCE_MACHINES)}")
        for z in self.gce_zones:
            if not ZONE_RE.match(z):
                err(f"invalid GCE zone {z!r}")
        if len({z.rsplit('-', 1)[0] for z in self.gce_zones}) > 1:
            err("gce_zones must all be in one region (regional bulk create)")

        # Spend bounds: every number must be finite and bounded.
        for name in ("min_vram_gib", "min_ram_gib", "min_disk_gib", "max_cu", "max_usd", "max_hours",
                     "max_cu_per_hour", "teardown_reserve_cu"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                err(f"{name} must be a finite non-negative number")
        if not self.max_hours > 0:
            err("max_hours must be > 0 (unbounded runtime is rejected)")
        elif self.max_hours > 24:
            err("max_hours must be <= 24")
        if self.colab_enabled and not self.max_cu > 0:
            err("max_cu must be > 0 when colab is allowed (unbounded CU spend is rejected)")
        if self.colab_enabled and self.max_cu > 0 and self.teardown_reserve_cu >= self.max_cu:
            err("teardown_reserve_cu must be smaller than max_cu")
        if self.max_usd > 10_000:
            err("max_usd above 10000 is rejected as a likely typo")
        for name in ("checkpoint_every_steps", "checkpoint_every_seconds", "heartbeat_stale_seconds",
                     "gce_boot_disk_gib"):
            if getattr(self, name) <= 0:
                err(f"{name} must be positive")
        if self.capacity_retries_per_tier < 0 or self.capacity_retries_per_tier > 10:
            err("capacity_retries_per_tier must be in [0, 10]")
        if self.preemption_retries < 0 or self.preemption_retries > 10:
            err("preemption_retries must be in [0, 10]")

        # Exposure rules.
        for scope in self.gce_scopes:
            if "cloud-platform" in scope:
                err("gce_scopes must never include cloud-platform; use storage-rw,logging-write")
            elif SCOPE_ALIASES.get(scope, scope) not in ALLOWED_SCOPES:
                err(f"gce scope {scope!r} is not in the least-privilege allowlist")
        for b in self.port_bindings:
            if UNSPECIFIED_BIND_RE.search(b.strip()):
                err(f"port binding {b!r} binds all interfaces; bind 127.0.0.1 only")
            elif not b.startswith("127.0.0.1:") and not b.startswith("localhost:"):
                err(f"port binding {b!r} must start with 127.0.0.1:")
        for a in self.script_args:
            if UNSPECIFIED_BIND_RE.search(a):
                err(f"script argument {a!r} binds all interfaces (0.0.0.0); refuse")

        if not self.checkpoint_uri or not re.match(r"^(gs://|/content/drive/|/|file://|\./)", self.checkpoint_uri):
            err("checkpoint_uri must be gs://..., /content/drive/..., or an absolute/relative local path")
        if not self.script_path.endswith(".py"):
            err("script_path must be a .py file")
        for k, v in self.data_hashes.items():
            if not SHA256_RE.match(str(v)):
                err(f"data_hashes[{k!r}] must be a hex SHA-256")

        # Provider eligibility.
        eligible = self.eligible_providers()
        if self.allowed_providers and not eligible:
            err(f"no eligible provider: GCE gated ({self.gce_gate_reason()}) and colab not allowed")
        if any(p in GCE_PROVIDERS for p in eligible):
            if not PROJECT_RE.match(self.gcp_project or ""):
                err("gcp_project is required (valid project id) when GCE overflow is eligible")
            if not self.gce_zones:
                err("gce_zones must not be empty when GCE overflow is eligible")
            if not self.gce_tiers():
                err("no gce_machine_types satisfy min_vram_gib/min_ram_gib")
            if not self.checkpoint_uri.startswith("gs://"):
                err("GCE overflow requires a gs:// checkpoint_uri so Colab and GCE attempts share checkpoints")
        if "colab" in eligible and not self.colab_tiers() and not any(p in GCE_PROVIDERS for p in eligible):
            err("no gpu_preferences satisfy min_vram_gib/min_ram_gib/max_cu_per_hour")
        if errors:
            raise SpecError("invalid job spec:\n  - " + "\n  - ".join(errors))
        return self


_TYPES: dict[str, tuple[type, ...]] = {}
for _f in dataclasses.fields(JobSpec):
    _t = _f.type if isinstance(_f.type, str) else str(_f.type)
    if _t.startswith("list"):
        _TYPES[_f.name] = (list,)
    elif _t.startswith("dict"):
        _TYPES[_f.name] = (dict,)
    elif _t == "bool":
        _TYPES[_f.name] = (bool,)
    elif _t == "int":
        _TYPES[_f.name] = (int,)
    elif _t == "float":
        _TYPES[_f.name] = (int, float)
    else:
        _TYPES[_f.name] = (str,)
_REQUIRED = {f.name for f in dataclasses.fields(JobSpec)
             if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}


def spec_from_dict(data: dict[str, Any]) -> JobSpec:
    if not isinstance(data, dict):
        raise SpecError("spec must be a mapping")
    unknown = sorted(set(data) - set(_TYPES))
    if unknown:
        raise SpecError(f"unknown spec keys: {', '.join(unknown)}")
    missing = sorted(_REQUIRED - set(data))
    if missing:
        raise SpecError(f"missing required spec keys: {', '.join(missing)}")
    clean: dict[str, Any] = {}
    for key, value in data.items():
        types = _TYPES[key]
        # bool is a subclass of int; never accept it for numeric fields.
        if isinstance(value, bool) and bool not in types:
            raise SpecError(f"{key} must be {types[0].__name__}, got bool")
        if not isinstance(value, types):
            raise SpecError(f"{key} must be {types[0].__name__}, got {type(value).__name__}")
        if types == (list,) and not all(isinstance(v, str) for v in value):
            raise SpecError(f"{key} must be a list of strings")
        if types == (dict,) and not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            raise SpecError(f"{key} must map strings to strings")
        clean[key] = float(value) if types == (int, float) else value
    return JobSpec(**clean).validate()


def load_spec(path: str | Path) -> JobSpec:
    """Load a spec from JSON or YAML.  YAML needs PyYAML; without it, a
    ``.yaml`` file is still accepted when its content is JSON (a YAML
    subset)."""
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise SpecError(f"{path}: not JSON and PyYAML is not installed; write the spec as JSON") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SpecError(f"{path}: invalid YAML: {exc}") from exc
    return spec_from_dict(data)


def example_spec(**overrides: Any) -> JobSpec:
    data: dict[str, Any] = dict(
        job_id="oc-v2-e0",
        attempt_id="a1",
        owner_account="you@example.com",
        gcp_project="",
        allowed_providers=["colab", "gce_spot", "gce_flex"],
        gpu_preferences=["L4", "A100", "G4", "T4"],
        min_vram_gib=20.0,
        min_ram_gib=24.0,
        max_cu=50.0,
        max_usd=0.0,
        max_hours=4.0,
        checkpoint_uri="/content/drive/MyDrive/openchoice-runs/oc-v2-e0",
        script_path="scripts/colab_train_runner.py",
        script_args=["--mode", "e0"],
        data_hashes={},
        allow_gce_overflow=False,
        dry_run=True,
    )
    data.update(overrides)
    return spec_from_dict(data)
