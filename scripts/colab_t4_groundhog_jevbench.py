#!/usr/bin/env python3
"""Colab T4 High-MEM Sharded Evaluator for baselabs/groundhog-1 (26B-A4B MoE) & elephant-1.

Runs zero-compile PyTorch NF4 (`load_in_4bit=True, bnb_4bit_compute_dtype=fp16`)
with our new right-padded batched `HFDecisionAdapter.predict_worlds_batch` and emits
an immutable per-item, per-view logit ledger (`*_ledger.jsonl`) so BOTH `symmetry=none`
(view 0) and `symmetry=fast2` (views 0+1 pooled) AND cross-model ensembles can be scored
exactly from ONE fast sharded run!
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
    print(f"[T4-Fleet] {msg}", flush=True)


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

    model_id = os.environ.get("EVAL_MODEL_ID", "baselabs/groundhog-1")
    mask_mode = os.environ.get("EVAL_MASK_MODE", "block_nc")
    symmetry = os.environ.get("EVAL_SYMMETRY", "fast2")
    suite = os.environ.get("EVAL_SUITE", "jevbench231")
    shard_spec = os.environ.get("EVAL_SHARD", "0/1")
    batch_size = int(os.environ.get("EVAL_BATCH_SIZE", "4"))
    use_4bit = os.environ.get("EVAL_4BIT", "1") != "0"
    use_8bit = os.environ.get("EVAL_8BIT", "0") == "1"
    lora_tar = os.environ.get("EVAL_LORA_TAR", "").strip()
    adapter_name = os.environ.get("EVAL_NAME", f"{Path(model_id).name}_{mask_mode}_{symmetry}")
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "/content/t4_fleet_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_index, num_shards = (int(x) for x in shard_spec.split("/"))
    ram_gib = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    log(
        f"Worker config: model={model_id} mask={mask_mode} sym={symmetry} suite={suite} "
        f"shard={shard_index}/{num_shards} bsz={batch_size} 4bit={use_4bit} | "
        f"GPU={torch.cuda.get_device_name(0)} VRAM={torch.cuda.get_device_properties(0).total_memory/2**30:.2f}GiB "
        f"HostRAM={ram_gib}GiB CPUs={os.cpu_count()}"
    )

    lora_path = None
    if lora_tar and Path(lora_tar).is_file():
        dst = Path("/content/extracted_lora")
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        with tarfile.open(lora_tar) as tf:
            tf.extractall(dst, filter="data")
        lora_path = str(dst / "adapter" if (dst / "adapter").is_dir() else dst)
        log(f"Extracted LoRA -> {lora_path}")

    adapter = HFDecisionAdapter(
        model_id,
        lora_path=lora_path,
        mask_mode=mask_mode,
        symmetry=symmetry,
        prompt_format="qev-labels-v2",
        device="cuda",
        load_in_4bit=use_4bit,
        load_in_8bit=(use_8bit and not use_4bit),
        batch_size=batch_size,
        name=adapter_name,
    )
    log(f"Loaded {model_id} in {round(time.monotonic() - t0, 1)}s | VRAM={torch.cuda.memory_allocated()/2**30:.2f} GiB")

    receipt = run_e0_benchmark(
        [HFDecisionView(adapter, mask_mode=mask_mode, symmetry=symmetry, name=adapter_name, release_on_close=True)],
        suite=suite,
        output_dir=out_dir,
        bootstrap_replicates=1000,
        seed=20261207,
        shard_index=shard_index,
        num_shards=num_shards,
        short_first=True,
        save_ledger=True,
    )
    jb = receipt["adapters"][adapter_name].get("jevbench231")
    jb_msg = f"{jb['accuracy']*100:.2f}% ({jb['n_correct']}/{jb['n_total']})" if jb else "N/A"
    log(f"DONE in {round(time.monotonic() - t0, 1)}s | shard={shard_spec} | JevBench={jb_msg} | SHA256={receipt['receipt_payload_sha256']}")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-Fleet] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 Fleet failed with rc={rc}")
    else:
        sys.exit(rc)
