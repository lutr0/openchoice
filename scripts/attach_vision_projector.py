#!/usr/bin/env python3
"""Attach a verified multimodal vision projector (mmproj GGUF) to an OpenChoice v2 package.

Supports official frozen vision encoders for:
  - Qwen3.5-9B (``openchoice-v2-compact-Q4_K_M``, ``stock-elephant1-Q4_K_M``):
      ``unsloth/Qwen3.5-9B-GGUF`` -> ``mmproj-F16.gguf``
  - Gemma-4-26B-A4B (``openchoice-v2-pro-groundhog1-Q4_K_M``):
      ``unsloth/gemma-4-26B-A4B-it-GGUF`` -> ``mmproj-F16.gguf``
  - Qwen4-35B-A3B (``qwen4-35b-a3b-Q4_K_M``):
      ``ggml-org/Qwen4-35B-A3B-GGUF`` -> ``mmproj-Qwen4-35B-A3B-Q8_0.gguf``

Recomputes exact SHA-256 into ``manifest.json["files"]`` and sets architecture-specific
``projector``, ``image_placeholder``, and ``image_token`` fields atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from openchoice import gguf_meta  # noqa: E402


ARCH_VISION_DEFAULTS = {
    "gemma4": {
        "image_placeholder": "<|image|>",
        "image_token": "<|image|>",
    },
    "qwen35": {
        "image_placeholder": "<|vision_start|><|image_pad|><|vision_end|>",
        "image_token": "<|image_pad|>",
    },
    "qwen4": {
        "image_placeholder": "<|vision_start|><|image_pad|><|vision_end|>",
        "image_token": "<|image_pad|>",
    },
}

PRESETS = {
    "qwen35-9b": ("unsloth/Qwen3.5-9B-GGUF", "mmproj-F16.gguf", "qwen35"),
    "gemma4-26b": ("unsloth/gemma-4-26B-A4B-it-GGUF", "mmproj-F16.gguf", "gemma4"),
    "gemma4-31b": ("unsloth/gemma-4-31B-it-GGUF", "mmproj-F16.gguf", "gemma4"),
    "qwen35-27b": ("unsloth/Qwen3.5-27B-GGUF", "mmproj-F16.gguf", "qwen35"),
    "qwen4-35b": ("ggml-org/Qwen4-35B-A3B-GGUF", "mmproj-Qwen4-35B-A3B-Q8_0.gguf", "qwen4"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_arch(pkg_dir: Path, manifest: dict) -> str:
    model_path = pkg_dir / manifest["model"]
    header = gguf_meta.read_header(model_path)
    arch = (header.architecture or "").lower()
    if "gemma4" in arch:
        return "gemma4"
    if "qwen4" in arch or "qwen35moe" in arch or "qwen3moe" in arch:
        return "qwen4"
    return "qwen35"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path, help="Path to openchoice-gguf-v2 package directory")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="Known official frozen mmproj preset")
    parser.add_argument("--hf-repo", help="HuggingFace repo containing mmproj GGUF")
    parser.add_argument("--hf-file", help="Filename inside --hf-repo")
    parser.add_argument("--local-mmproj", type=Path, help="Existing local mmproj GGUF file to copy")
    parser.add_argument("--arch", choices=sorted(ARCH_VISION_DEFAULTS), default=None)
    parser.add_argument("--dest-name", default=None, help="Filename inside package dir (default: mmproj-<arch>.gguf)")
    args = parser.parse_args(argv)

    pkg_dir = args.package_dir.resolve()
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {pkg_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "openchoice-gguf-v2":
        raise ValueError(f"Expected openchoice-gguf-v2 package, got {manifest.get('schema_version')!r}")

    arch = args.arch
    hf_repo, hf_file = args.hf_repo, args.hf_file
    if args.preset:
        hf_repo, hf_file, preset_arch = PRESETS[args.preset]
        arch = arch or preset_arch
    arch = arch or detect_arch(pkg_dir, manifest)
    dest_name = args.dest_name or (Path(hf_file).name if hf_file else f"mmproj-{arch}.gguf")
    dest_path = pkg_dir / dest_name

    if args.local_mmproj is not None:
        src = args.local_mmproj.resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        if src != dest_path:
            shutil.copy2(src, dest_path)
    elif hf_repo and hf_file:
        from huggingface_hub import hf_hub_download

        print(f"[attach-vision] Downloading {hf_repo}/{hf_file} -> {dest_path}...", flush=True)
        cached = Path(hf_hub_download(repo_id=hf_repo, filename=hf_file))
        tmp = dest_path.with_suffix(dest_path.suffix + ".tmp")
        shutil.copy2(cached, tmp)
        tmp.replace(dest_path)
    else:
        raise ValueError("Specify --preset, --hf-repo + --hf-file, or --local-mmproj")

    # Sanity-check GGUF magic header
    header = gguf_meta.read_header(dest_path)
    proj_arch = header.architecture or "unknown"
    digest = sha256_file(dest_path)
    size_mib = dest_path.stat().st_size / (1024 * 1024)

    vision_cfg = ARCH_VISION_DEFAULTS[arch]
    manifest["projector"] = dest_name
    manifest["image_placeholder"] = vision_cfg["image_placeholder"]
    manifest["image_token"] = vision_cfg["image_token"]
    manifest["files"][dest_name] = digest
    if hf_repo and hf_file:
        manifest["vision_projector_source"] = f"https://huggingface.co/{hf_repo}/blob/main/{hf_file}"

    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    print(
        f"[attach-vision] Attached {dest_name} ({size_mib:.1f} MiB, gguf_arch={proj_arch}, "
        f"placeholder={vision_cfg['image_placeholder']!r}, sha256={digest[:16]}...) -> {pkg_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
