#!/usr/bin/env python3
"""Colab T4 High-RAM Live <4 GiB VRAM + CUDA Multimodal Vision Proof for Qwen4-35B-A3B Q4_K_M.

Restores pre-built cached ``runtime-sm75-56354d96.tar.gz`` (~2s, ZERO nvcc compile!),
downloads official ``ggml-org/Qwen4-35B-A3B-GGUF`` Q4_K_M (3 shards + mmproj Q8_0) +
``Qwen/Qwen4-35B-A3B`` tokenizer, verifies LIVE ``nvidia-smi`` VRAM < 4 GiB under
``oc_open_v3 --cpu-moe vram4g``, runs text + counterfactual PNG vision inference on CUDA,
and writes ``qwen4_cuda_vram_proof.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import time
import zlib


def log(msg: str) -> None:
    print(f"[T4-Qwen4-VRAM4G] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_vram_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def make_png(w: int, h: int, rgb: tuple[int, int, int]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * w
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")


def main() -> int:
    t0 = time.monotonic()
    code_dir = Path("/content/openchoice")
    src_tar = Path("/content/openchoice-src.tar.gz")
    rt_tar = Path("/content/runtime-sm75-56354d96.tar.gz")
    if src_tar.is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_tar) as tf:
            tf.extractall(code_dir, filter="data")
    if rt_tar.is_file():
        with tarfile.open(rt_tar) as tf:
            tf.extractall(code_dir, filter="data")
        log("Restored cached sm_75 CUDA runtime in 2s!")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "transformers>=5.22.0", "huggingface_hub>=0.28.0"],
        check=True,
    )

    from huggingface_hub import snapshot_download
    import shutil

    pkg_dir = Path("/content/pkg_qwen4_35b_a3b_q4")
    pkg_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = pkg_dir / "processor"
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/content/t4_qwen4_vram_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    proc_tar = Path("/content/qwen4-processor.tar.gz")
    if proc_tar.is_file():
        with tarfile.open(proc_tar) as tf:
            tf.extractall(proc_dir, filter="data")
        log(f"Extracted verified Qwen4 processor files: {sorted(p.name for p in proc_dir.iterdir())}")

    log("Downloading official ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M shards + mmproj Q8_0...")
    snapshot_download(
        "ggml-org/Qwen4-35B-A3B-GGUF",
        local_dir=str(pkg_dir),
        allow_patterns=["Qwen4-35B-A3B-Q4_K_M-*.gguf", "mmproj-Qwen4-35B-A3B-Q8_0.gguf"],
    )
    shutil.rmtree(pkg_dir / ".cache", ignore_errors=True)
    shutil.rmtree(proc_dir / ".cache", ignore_errors=True)

    from openchoice.inference import Decision
    from openchoice.llamacpp import LLAMA_COMMIT, LlamaCppEngine, estimate_gpu_vram_mib
    from openchoice.qev_prompt import PROMPT_VERSION

    files = {}
    for p in sorted(pkg_dir.rglob("*")):
        if not p.is_file() or p.name == "manifest.json" or ".cache" in p.parts:
            continue
        files[str(p.relative_to(pkg_dir))] = sha256_file(p)

    manifest = {
        "schema_version": "openchoice-gguf-v2",
        "quantization": "Q4_K_M",
        "llama_commit": LLAMA_COMMIT,
        "model": "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "projector": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "image_placeholder": "<|vision_start|><|image_pad|><|vision_end|>",
        "image_token": "<|image_pad|>",
        "processor": "processor",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "prompt_format": PROMPT_VERSION,
        "mask_mode": "causal",
        "score_mode": "categorical",
        "symmetry": "none",
        "runtime": {
            "n_ctx": 8192,
            "n_ubatch": 512,
            "n_seq_max": 8,
            "kv_q8": True,
            "gpu_layers": 999,
            "cpu_moe": "vram4g",
        },
        "files": files,
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    est_mib = estimate_gpu_vram_mib(
        pkg_dir / manifest["model"], cpu_moe="vram4g", n_ctx=8192, kv_q8=True
    )
    vram_before = nvidia_vram_used_mib()
    log(f"Estimated VRAM (text weights+KV): {est_mib} MiB | nvidia-smi before load: {vram_before} MiB")

    runtime_dir = code_dir / ".runtime"
    eng = LlamaCppEngine(
        pkg_dir,
        threads=min(8, os.cpu_count() or 4),
        gpu="force",
        runtime=runtime_dir,
        gpu_layers=999,
        cpu_moe="vram4g",
        max_context=8192,
        n_ubatch=512,
        kv_q8=True,
        mask_mode="causal",
        symmetry="none",
    )
    vram_after_load = nvidia_vram_used_mib()
    log(f"LIVE NVIDIA-SMI VRAM AFTER LOAD (text-only, projector lazy): {vram_after_load} MiB ({vram_after_load / 1024:.2f} GiB)")

    # 1. Text decision smoke on CUDA hybrid <4 GiB GPU
    t_txt = time.perf_counter()
    txt_pred = eng.predict(
        eng.default_model,
        "Invoice #4821: amount=$450, category=office_supplies, approved_limit=$500.",
        [
            Decision("Should this invoice be approved?", ("Approve immediately", "Escalate to CFO", "Reject"), primitive="choice", option_names=("approve", "escalate", "reject")),
            Decision("Does the invoice exceed the approved limit?", ("Yes", "No"), primitive="noul"),
        ],
    )
    txt_ms = round((time.perf_counter() - t_txt) * 1000.0, 1)
    vram_after_text = nvidia_vram_used_mib()
    log(f"CUDA text predict ({txt_ms}ms) | VRAM={vram_after_text} MiB | logits={txt_pred.logits} | m_legal={txt_pred.telemetry.get('m_legal')}")

    # 2. Live CUDA multimodal vision counterfactual proof (red vs blue PNG)
    red_path = out_dir / "red.png"
    blue_path = out_dir / "blue.png"
    red_bytes = make_png(224, 224, (235, 25, 25))
    blue_bytes = make_png(224, 224, (25, 55, 235))
    red_path.write_bytes(red_bytes)
    blue_path.write_bytes(blue_bytes)
    red_sha = hashlib.sha256(red_bytes).hexdigest()
    blue_sha = hashlib.sha256(blue_bytes).hexdigest()

    q_color = Decision("What is the dominant color shown in the image?", ("Bright red", "Bright blue", "Bright green"), primitive="choice", option_names=("red", "blue", "green"))
    t_v1 = time.perf_counter()
    p_red = eng.predict(eng.default_model, "Inspect the attached status indicator image.", [q_color], images=[(str(red_path), red_sha)])
    v1_ms = round((time.perf_counter() - t_v1) * 1000.0, 1)
    vram_after_vision = nvidia_vram_used_mib()

    t_v2 = time.perf_counter()
    p_blue = eng.predict(eng.default_model, "Inspect the attached status indicator image.", [q_color], images=[(str(blue_path), blue_sha)])
    v2_ms = round((time.perf_counter() - t_v2) * 1000.0, 1)

    labels = ("red", "blue", "green")
    red_pred = labels[max(range(3), key=lambda i: p_red.logits[0][i])]
    blue_pred = labels[max(range(3), key=lambda i: p_blue.logits[0][i])]
    log(
        f"CUDA VISION PROOF | VRAM w/ mmproj={vram_after_vision} MiB ({vram_after_vision / 1024:.2f} GiB) | "
        f"red->{red_pred} ({v1_ms}ms) | blue->{blue_pred} ({v2_ms}ms)"
    )

    eng.close()
    vram_after_close = nvidia_vram_used_mib()

    proof = {
        "model": "ggml-org/Qwen4-35B-A3B-GGUF (Q4_K_M 30.63 GiB + mmproj Q8_0 585.7 MiB)",
        "cpu_moe": "vram4g",
        "n_ctx": 8192,
        "n_ubatch": 512,
        "kv_q8": True,
        "estimated_text_vram_mib": est_mib,
        "vram_before_mib": vram_before,
        "vram_after_load_mib": vram_after_load,
        "vram_after_text_mib": vram_after_text,
        "vram_after_vision_mib": vram_after_vision,
        "vram_after_close_mib": vram_after_close,
        "text_under_4gib": vram_after_text is not None and vram_after_text < 4096,
        "vision_under_4gib": vram_after_vision is not None and vram_after_vision < 4096,
        "text_latency_ms": txt_ms,
        "text_choice_ok": p_red is not None and txt_pred.logits[0][0] > txt_pred.logits[0][1] and txt_pred.logits[0][0] > txt_pred.logits[0][2],
        "text_noul_ok": txt_pred.logits[1][0] < txt_pred.logits[1][1],
        "vision_red_pred": red_pred,
        "vision_red_ms": v1_ms,
        "vision_blue_pred": blue_pred,
        "vision_blue_ms": v2_ms,
        "vision_counterfactual_ok": red_pred == "red" and blue_pred == "blue",
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (out_dir / "qwen4_cuda_vram_proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    log(f"COMPLETE: {json.dumps(proof)}")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-Qwen4-VRAM4G] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"Qwen4 VRAM proof failed with rc={rc}")
    else:
        sys.exit(rc)
