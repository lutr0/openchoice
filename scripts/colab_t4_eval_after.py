#!/usr/bin/env python3
"""Zero-compile Colab T4 Apples-to-Apples Gate E0 AFTER Path A Evaluation.

Uses the EXACT same LLM.int8 + native FP16 backbone, seed (20261207), and
7-axis suite (AA Decision Index v2.1 6-axis replica + all 231 official SHA-256
JevBench-231 items; paperclip_docs=24, tokens=1536) as ``e0_before/e0_report.md``,
with our trained 56-target Path A FP32 LoRA adapter (``/content/path_a_adapter.tar.gz``)
mounted cleanly on top of ``baselabs/elephant-1``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def log(msg: str) -> None:
    print(f"[T4-After] {msg}", flush=True)


def run_streamed(cmd: list[str]) -> None:
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def setup_workspace() -> Path:
    code_dir = Path("/content/openchoice")
    tarball = Path("/content/openchoice-src.tar.gz")
    if tarball.is_file():
        if code_dir.exists():
            shutil.rmtree(code_dir)
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tf:
            tf.extractall(code_dir, filter="data")
        log(f"Unpacked {tarball} -> {code_dir}")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)
    return code_dir


def main() -> int:
    t0 = time.monotonic()
    setup_workspace()
    run_streamed(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "transformers>=5.22.0",
            "peft>=0.15.0",
            "bitsandbytes>=0.45.0",
            "accelerate>=1.5.0",
            "safetensors>=0.4.5",
            "huggingface_hub>=0.28.0",
            "sentencepiece",
            "protobuf",
            "scipy>=1.13.0",
        ]
    )

    import torch
    import transformers

    logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
    logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

    from bench.adapters.hf_decision import HFDecisionAdapter, HFDecisionView
    from bench.run_e0 import run_e0_benchmark

    adapter_tar = Path("/content/path_a_adapter.tar.gz")
    adapter_work = Path("/content/extracted_path_a")
    if adapter_work.exists():
        shutil.rmtree(adapter_work)
    adapter_work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(adapter_tar) as tf:
        tf.extractall(adapter_work, filter="data")
    adapter_dir = adapter_work / "adapter" if (adapter_work / "adapter").is_dir() else adapter_work

    out_dir = Path("/content/t4_after")
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone_id = os.environ.get("PATH_A_BACKBONE", "baselabs/elephant-1")
    mask_mode = os.environ.get("EVAL_MASK_MODE", "suffix_nc")
    adapter_name = f"openchoice_v2_path_a_{mask_mode}"
    paperclip_docs = int(os.environ.get("E0_PAPERCLIP_DOCS", "24"))
    paperclip_tokens = int(os.environ.get("E0_PAPERCLIP_TOKENS", "1536"))

    log(f"Loading {backbone_id} (LLM.int8 FP16) + trained Path A FP32 LoRA (mask_mode={mask_mode}) from {adapter_dir}...")
    adapter = HFDecisionAdapter(
        backbone_id,
        lora_path=str(adapter_dir),
        mask_mode=mask_mode,
        symmetry="none",
        prompt_format="qev-labels-v2",
        device="cuda",
        load_in_8bit=True,
        name=adapter_name,
    )
    log(
        f"Loaded trained Path A adapter | GPU={torch.cuda.get_device_name(0)} | "
        f"transformers={transformers.__version__} | VRAM={torch.cuda.memory_allocated() / 2**30:.2f} GiB"
    )

    receipt = run_e0_benchmark(
        [
            HFDecisionView(adapter, mask_mode=mask_mode, symmetry="none", name=adapter_name, release_on_close=True),
        ],
        suite="all",
        output_dir=out_dir,
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"Gate E0 AFTER complete in {round(time.monotonic() - t0, 1)}s! SHA-256={receipt['receipt_payload_sha256']}")
    print("\n" + (out_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-After] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 After failed with exit code {rc}")
    else:
        sys.exit(rc)
