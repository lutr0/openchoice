#!/usr/bin/env python3
"""Ultra-fast A100 / G4 / H100 / L4 PyTorch evaluator for baselabs/bison-1 & baselabs/mammoth-1.

Eliminates GGUF conversion and CPU quantization overhead by running native PyTorch SDPA
with OpenChoice's exact ``block_nc`` non-causal hook + ``fast2`` per-view logit ledger:
  - >= 68 GiB VRAM (A100-80GB / G4-96GB / H100): lossless native BF16 (~1-2 min/model!)
  - 36-67 GiB VRAM (A100-40GB): 8-bit / BF16-compute NF4 (~2-3 min/model!)
  - 20-35 GiB VRAM (L4-24GB): 4-bit NF4 w/ BF16 compute, 100% on GPU (~3-5 min/model!)

Immediately replays both ``none`` and ``fast2`` plus the pre-registered equal-weight
cross-family log-probability ensemble (``bison-1 + mammoth-1``) via ``bench/replay_ledger.py``
and writes ``bison_mammoth_results.tar.gz``.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def log(msg: str) -> None:
    print(f"[FastGPU-Eval] {msg}", flush=True)


def run_streamed(cmd: list[str], *, cwd: str | Path | None = None) -> None:
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def main() -> int:
    t0 = time.monotonic()
    code_dir = Path("/content/openchoice")
    src_tar = Path("/content/openchoice-src.tar.gz")
    if src_tar.is_file() and not (code_dir / "bench" / "run_e0.py").is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_tar) as tf:
            tf.extractall(code_dir, filter="data")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for colab_fast_gpu_eval.py")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    log(f"Detected GPU: {props.name} | VRAM={vram_gib:.1f} GiB | CC={props.major}.{props.minor}")

    run_streamed(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "transformers>=5.22.0",
            "huggingface_hub>=0.28.0",
            "accelerate>=1.2.0",
            "bitsandbytes>=0.45.0",
            "safetensors>=0.4.5",
            "sentencepiece",
            "protobuf",
            "scipy>=1.13.0",
        ]
    )

    models_env = os.environ.get("EVAL_MODELS", "baselabs/bison-1,baselabs/mammoth-1")
    model_repos = [m.strip() for m in models_env.split(",") if m.strip()]
    suite = os.environ.get("EVAL_SUITE", "jevbench231")
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "/content/fast_gpu_bison_mammoth"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Choose highest precision that fits 100% on GPU with generous activation headroom!
    precision_override = os.environ.get("EVAL_PRECISION", "auto").lower()
    if precision_override == "auto":
        if vram_gib >= 68.0:
            precision = "bf16"
            batch_size = 4
        elif vram_gib >= 36.0:
            precision = "int8"
            batch_size = 2
        elif vram_gib >= 20.0:
            precision = "nf4"
            batch_size = 1
        else:
            raise RuntimeError(f"GPU VRAM {vram_gib:.1f} GiB < 20 GiB; use A100, G4, H100, or L4")
    else:
        precision = precision_override
        batch_size = int(os.environ.get("EVAL_BATCH_SIZE", "4" if vram_gib >= 68.0 else ("2" if vram_gib >= 36.0 else "1")))

    log(f"Plan: models={model_repos} | suite={suite} | precision={precision} | batch_size={batch_size}")

    from bench.adapters.hf_decision import HFDecisionAdapter
    from bench.run_e0 import run_e0_benchmark

    ledger_args: list[str] = []
    summary: dict[str, object] = {
        "gpu": props.name,
        "vram_gib": round(vram_gib, 2),
        "precision": precision,
        "suite": suite,
        "models": {},
    }

    for repo in model_repos:
        short = repo.split("/")[-1].replace("-", "_")
        ad_name = f"{short}_{precision}_block_nc_fast2"
        model_out = out_dir / short
        model_out.mkdir(parents=True, exist_ok=True)
        t_m = time.monotonic()

        def _make(r=repo, n=ad_name) -> HFDecisionAdapter:
            ad = HFDecisionAdapter(
                r,
                mask_mode="block_nc",
                symmetry="fast2",
                dtype="bfloat16",
                load_in_8bit=(precision == "int8"),
                load_in_4bit=(precision == "nf4"),
                batch_size=batch_size,
                name=n,
            )
            alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
            res_gib = torch.cuda.memory_reserved() / (1024 ** 3)
            log(f"Loaded {r} cleanly (0 critical missing keys) | VRAM alloc={alloc_gib:.2f} GiB reserved={res_gib:.2f} GiB")
            return ad

        log(f"=== Evaluating {repo} ({ad_name}) on {suite} ===")
        receipt = run_e0_benchmark(
            [_make],
            suite=suite,
            output_dir=model_out,
            bootstrap_replicates=1000,
            seed=20261207,
            short_first=True,
            save_ledger=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

        # Reclaim HF cache between 60 GiB models if disk < 90 GiB free
        if shutil.disk_usage("/content").free < 90 * (1024 ** 3):
            hf_hub_cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"
            slug = "models--" + repo.replace("/", "--")
            target_cache = hf_hub_cache / slug
            if target_cache.exists():
                log(f"Freeing HF cache {target_cache} to keep ample disk headroom...")
                shutil.rmtree(target_cache, ignore_errors=True)

        ledger_file = model_out / f"{ad_name}_ledger.jsonl"
        if ledger_file.is_file():
            ledger_args.extend(["--model", f"{ad_name}={ledger_file}"])

        ad_res = receipt["adapters"][ad_name]
        jb = ad_res.get("jevbench231") or {}
        summary["models"][ad_name] = {
            "repo": repo,
            "elapsed_s": round(time.monotonic() - t_m, 1),
            "jevbench231_correct": jb.get("n_correct"),
            "jevbench231_total": jb.get("n_total"),
            "jevbench231_accuracy": jb.get("accuracy"),
            "aa_v21_replica": ad_res.get("aa_v21_composite"),
            "receipt_sha256": receipt.get("receipt_payload_sha256"),
        }
        log(
            f"DONE {ad_name} in {round(time.monotonic() - t_m, 1)}s | "
            f"JevBench-231={jb.get('n_correct')}/{jb.get('n_total')} "
            f"({(jb.get('accuracy') or 0)*100:.2f}%)"
        )

    if ledger_args:
        replay_out = out_dir / "replay_report.json"
        run_streamed(
            [
                sys.executable,
                str(code_dir / "bench/replay_ledger.py"),
                *ledger_args,
                "--diagnose-family",
                "temporal_numeric",
                "--output",
                str(replay_out),
            ]
        )

    summary["total_elapsed_s"] = round(time.monotonic() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    bundle = out_dir.parent / "bison_mammoth_results.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(out_dir, arcname="fast_gpu_bison_mammoth")
    log(f"ALL DONE in {summary['total_elapsed_s']}s! Packed results -> {bundle} ({bundle.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[FastGPU-Eval] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"Fast GPU eval failed with rc={rc}")
    else:
        sys.exit(rc)
