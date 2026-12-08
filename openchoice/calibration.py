"""Hash-bound temperature calibration artifacts.

A calibration is valid only for the exact serving configuration it was fit
on: model weights (SHA-256), quantization, attention mask mode, chat-template
hash, symmetry mode, and backend. Any mismatch is rejected rather than
silently applying temperatures fit on something else.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from .integrity import content_hash

SCHEMA_VERSION = "openchoice-calibration-v1"
T_MIN, T_MAX = 0.5, 4.0
BINDINGS = ("model_sha256", "quantization", "mask_mode", "template_hash", "symmetry_mode", "backend")
PRIMITIVES = ("choice", "score", "noul")


class CalibrationMismatch(ValueError):
    """The artifact is malformed or bound to a different serving configuration."""


@dataclass(frozen=True)
class CalibrationArtifact:
    model_sha256: str
    quantization: str
    mask_mode: str
    template_hash: str
    symmetry_mode: str
    backend: str
    temperatures: dict

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationArtifact":
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            raise CalibrationMismatch(f"Expected a {SCHEMA_VERSION} artifact")
        missing = [key for key in (*BINDINGS, "temperatures") if key not in data]
        if missing:
            raise CalibrationMismatch(f"Calibration is missing {', '.join(missing)}")
        for key in BINDINGS:
            if not isinstance(data[key], str) or not data[key]:
                raise CalibrationMismatch(f"Calibration binding {key} must be a nonempty string")
        for key in ("model_sha256", "template_hash"):
            value = data[key]
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise CalibrationMismatch(f"Calibration {key} must be a lowercase SHA-256 hex digest")
        if "content_sha256" in data:
            body = {key: value for key, value in data.items() if key != "content_sha256"}
            if content_hash(body) != data["content_sha256"]:
                raise CalibrationMismatch("Calibration content hash mismatch")
        temperatures = data["temperatures"]
        if not isinstance(temperatures, dict) or not temperatures:
            raise CalibrationMismatch("Calibration temperatures must be a nonempty object")
        for primitive, value in temperatures.items():
            if primitive not in PRIMITIVES:
                raise CalibrationMismatch(f"Unknown calibrated primitive {primitive!r}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or not T_MIN <= value <= T_MAX:
                raise CalibrationMismatch(f"Temperature for {primitive} must lie in [{T_MIN}, {T_MAX}]")
        return cls(**{key: data[key] for key in BINDINGS},
                   temperatures={key: float(value) for key, value in temperatures.items()})

    @classmethod
    def load(cls, path, **expected) -> "CalibrationArtifact":
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError) as exc:
            raise CalibrationMismatch(f"Unreadable calibration artifact: {exc}") from None
        artifact = cls.from_dict(data)
        if expected:
            artifact.validate(**expected)
        return artifact

    def validate(self, **expected) -> "CalibrationArtifact":
        """Require every given binding to match exactly."""
        unknown = set(expected) - set(BINDINGS)
        if unknown:
            raise ValueError(f"Unknown calibration bindings: {sorted(unknown)}")
        for key, value in expected.items():
            if getattr(self, key) != value:
                raise CalibrationMismatch(f"Calibration {key} mismatch")
        return self

    def temperature(self, primitive: str) -> float:
        return self.temperatures.get(primitive, 1.0)

    def to_dict(self, *, with_hash=True) -> dict:
        data = {"schema_version": SCHEMA_VERSION, **{key: getattr(self, key) for key in BINDINGS},
                "temperatures": dict(self.temperatures)}
        if with_hash:
            data["content_sha256"] = content_hash(data)
        return data
