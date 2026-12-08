#!/usr/bin/env python3
"""Colab T4 Fast CUDA GGUF Exporter, 5-Fold Post-GGUF Calibrator & Full 7-Axis Evaluator.

Builds pinned ``llama.cpp@56354d96`` CUDA runtime with ``FAST_CUDA=1``
(``-DGGML_CUDA_FA=OFF``, ~3-4 min build on T4), then from ONLY the tiny 36 MiB
uploaded FP32 LoRA tarball (``/content/path_a_adapter.tar.gz``):
  1. Exports unadapted ``stock-elephant1-Q4_K_M`` (5.99 GiB, Q8_0 IO) as apples-to-apples ref.
  2. Stream-merges the trained Path A FP32 LoRA tensor-by-tensor in exact CPU FP32 into
     unquantized ``baselabs/elephant-1`` safetensors, converts (--no-mtp), quantizes to
     ``openchoice-v2-compact-Q4_K_M`` (5.99 GiB, Q8_0 IO), and grafts ``qwen35.decision.type=slot``.
  3. Fits 5-fold cross-fitted Post-GGUF scalar temperatures on strictly disjoint
     ``split="probcal"`` (172 worlds) directly on T4 CUDA (~20s!) and attaches
     hash-bound ``calibration.json`` (``openchoice-calibration-v1``).
  4. Evaluates ALL 7 suites (full AA Decision Index v2.1 6-axis replica + all 231 official
     SHA-256 JevBench-231 items = ~1,000 worlds!) directly on deployed Q4_K_M GGUFs via
     ``llama.cpp`` CUDA with paired parent-clustered 2,000-rep bootstrap 95% CIs!
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any


def log(msg: str) -> None:
    print(f"[CUDA-GGUF-Eval] {msg}", flush=True)


def run_streamed(cmd: list[str], *, env: dict[str, str] | None = None, cwd: str | Path | None = None) -> None:
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_workspace() -> Path:
    code_dir = Path("/content/openchoice")
    tarball = Path("/content/openchoice-src.tar.gz")
    if tarball.is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tf:
            tf.extractall(code_dir, filter="data")
        log(f"Unpacked {tarball} -> {code_dir} (preserving .runtime/)")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)
    return code_dir


def main() -> int:
    t0 = time.monotonic()
    code_dir = setup_workspace()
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
            "scipy>=1.13.0",
            "safetensors>=0.4.5",
            "sentencepiece",
            "protobuf",
            "gguf",
        ]
    )

    runtime_dir = code_dir / ".runtime"
    if not (runtime_dir / "llamacpp-bridge-cuda.so").is_file():
        env = {
            **os.environ,
            "USE_SYSTEM_TOOLS": "1",
            "CUDA_ARCH": "native",
            "FAST_CUDA": "1",
            "BUILD_JOBS": str(os.cpu_count() or 2),
        }
        run_streamed(["bash", str(code_dir / "scripts/build_llamacpp.sh"), "cuda", str(runtime_dir)], env=env)

    out_dir = Path(os.environ.get("CUDA_EVAL_OUT", "/content/cuda_gguf_eval"))
    out_dir.mkdir(parents=True, exist_ok=True)
    backbone_id = os.environ.get("PATH_A_BACKBONE", "baselabs/elephant-1")
    adapter_tar = Path(os.environ.get("ADAPTER_TAR", "/content/path_a_adapter.tar.gz"))
    pkg_dir = Path(os.environ.get("GGUF_PKG_DIR", "/content/openchoice-v2-compact-Q4_K_M"))
    ref_dir = Path(os.environ.get("STOCK_REF_DIR", "/content/stock-elephant1-Q4_K_M"))
    work_dir = Path("/content/work_gguf")
    work_dir.mkdir(parents=True, exist_ok=True)
    threads = int(os.cpu_count() or 2)

    from scripts.export_local_compact_v2 import (
        convert_and_quantize_package,
        extract_adapter,
        stream_merge_adapter_into_hf_safetensors,
    )

    # 1. Build both stock reference & Path A merged Compact v2 Q4_K_M GGUF packages from 36 MiB adapter!
    if not (pkg_dir / "manifest.json").is_file() or not (ref_dir / "manifest.json").is_file():
        if not adapter_tar.is_file():
            raise FileNotFoundError(f"Missing adapter tarball at {adapter_tar}")
        adapter_dir = extract_adapter(adapter_tar, work_dir)

        from huggingface_hub import snapshot_download

        log(f"Downloading unquantized {backbone_id} on Colab NVMe (free disk: {shutil.disk_usage('/content').free / 2**30:.1f} GiB)...")
        base_dir = Path(
            snapshot_download(
                backbone_id,
                ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
            )
        )

        # 1a. Stock unadapted Q4_K_M reference (frees F16 immediately!)
        if not (ref_dir / "manifest.json").is_file():
            log("Exporting stock unadapted elephant-1 Q4_K_M (Q8_0 IO) reference...")
            convert_and_quantize_package(
                base_dir,
                ref_dir,
                work_dir / "stock_ref",
                gguf_name="stock-elephant1-Q4_K_M.gguf",
                backbone_id=backbone_id,
                quantization="Q4_K_M",
                provenance_note="Unadapted stock Base Labs elephant-1 converted to Q4_K_M (Q8_0 IO) for apples-to-apples ablation.",
                symmetry="none",
                threads=threads,
            )
            shutil.rmtree(work_dir / "stock_ref", ignore_errors=True)

        # 1b. Exact CPU FP32 LoRA stream-merge -> merged_f16, then IMMEDIATELY reclaim HF hub cache!
        merged_dir = work_dir / "merged_f16"
        merge_stats = stream_merge_adapter_into_hf_safetensors(base_dir, adapter_dir, merged_dir)
        log(f"Stream-merged FP32 LoRA: {json.dumps(merge_stats)}")
        (out_dir / "merge_stats.json").write_text(json.dumps(merge_stats, indent=2) + "\n", encoding="utf-8")

        # Reclaim 18.8 GiB HF cache before converting merged_f16 -> F16 GGUF!
        for cache_root in (Path.home() / ".cache/huggingface/hub", Path("/root/.cache/huggingface/hub")):
            slug = cache_root / ("models--" + backbone_id.replace("/", "--"))
            if slug.exists():
                shutil.rmtree(slug, ignore_errors=True)
        gc.collect()
        log(f"Free disk after reclaiming HF cache: {shutil.disk_usage('/content').free / 2**30:.1f} GiB")

        # 1c. Convert & quantize Path A merged OpenChoice v2 Compact Q4_K_M
        convert_and_quantize_package(
            merged_dir,
            pkg_dir,
            work_dir / "compact_v2",
            gguf_name="openchoice-v2-compact-Q4_K_M.gguf",
            backbone_id=backbone_id,
            quantization="Q4_K_M",
            provenance_note=(
                "Base weights from Base Labs elephant-1 (Qwen3.5-9B, MIT/Apache-2.0; upstream notes training mix "
                "included public benchmark sets). OpenChoice v2 Path A mask-adaptation (block_nc -> suffix_nc) + "
                "AA-Symmetry v1.1 orbit hardening FP32 LoRA stream-merged into unquantized base, quantized to "
                "Q4_K_M (Q8_0 IO), and 5-fold post-GGUF calibrated on strictly parent-disjoint probcal data."
            ),
            symmetry="fast2",
            threads=threads,
        )
        shutil.rmtree(work_dir, ignore_errors=True)
        log(f"Built BOTH Q4_K_M packages! Free disk: {shutil.disk_usage('/content').free / 2**30:.1f} GiB")

    # 2. Fit 5-fold cross-fitted Post-GGUF scalar temperatures on strictly disjoint probcal via T4 CUDA (~20s!)
    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter, _question_to_decision
    from bench.run_e0 import load_suite_worlds, run_e0_benchmark
    from decision_training.calibrate_gguf import CalibrationSample, fit_cross_fitted_temperature
    from decision_training.path_a_data import build_path_a_datasets, verify_disjoint_from_test_worlds
    from openchoice.calibration import CalibrationArtifact
    from openchoice.llamacpp import CALIBRATION_BACKEND, LlamaCppEngine

    paperclip_docs = int(os.environ.get("EVAL_PAPERCLIP_DOCS", "24"))
    paperclip_tokens = int(os.environ.get("EVAL_PAPERCLIP_TOKENS", "1536"))
    datasets = build_path_a_datasets()
    test_map = load_suite_worlds("all", paperclip_docs=paperclip_docs, paperclip_tokens=paperclip_tokens)
    verify_disjoint_from_test_worlds(datasets, [w for ws in test_map.values() for w in ws])
    probcal_worlds = datasets["probcal_worlds"]
    log(f"Fitting 5-fold Post-GGUF temperatures on {len(probcal_worlds)} probcal worlds via T4 CUDA...")

    t_cal = time.monotonic()
    samples_by_prim: dict[str, list[CalibrationSample]] = {"choice": [], "score": [], "noul": []}
    with LlamaCppEngine(
        pkg_dir,
        threads=threads,
        gpu="force",
        gpu_layers=999,
        runtime=runtime_dir,
        mask_mode="suffix_nc",
        symmetry="fast2",
        max_context=16384,
        n_ubatch=512,
    ) as engine:
        model_sha256 = engine.manifest["files"][engine.manifest["model"]]
        quant = engine.manifest["quantization"]
        template_hash = engine.template_hash
        for w in probcal_worlds:
            decs = [_question_to_decision(q) for q in w.questions]
            batch = engine.predict(engine.default_model, w.state_text(), decs)
            for q, logits in zip(w.questions, batch.logits, strict=True):
                keys = list(q.options.keys())
                if q.question_type == "noul":
                    gold_idx = 0 if q.gold_option_id == "yes" else 1
                    dec_idx = None
                else:
                    gold_idx = keys.index(q.gold_option_id)
                    dec_idx = keys.index(q.decline_option_id) if q.decline_option_id is not None else None
                samples_by_prim[q.question_type].append(
                    CalibrationSample(
                        logits=tuple(float(x) for x in logits),
                        gold=gold_idx,
                        primitive=q.question_type,
                        group_id=w.parent_id,
                        decline_idx=dec_idx,
                    )
                )

    temps: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    for prim in ("choice", "score", "noul"):
        s_list = samples_by_prim[prim]
        if len(s_list) >= 10:
            fit = fit_cross_fitted_temperature(s_list, primitive=prim, n_folds=5, seed=42)
            temps[prim] = fit.temperature
            diagnostics[prim] = {
                "n": fit.n_samples,
                "n_folds": fit.n_folds,
                "raw_T": round(fit.raw_temperature, 4),
                "shrunk_T": round(fit.temperature, 4),
                "accepted": fit.accepted,
                "reason": fit.reason,
                "cv_nll_baseline": round(fit.cv_nll_baseline, 5),
                "cv_nll_calibrated": round(fit.cv_nll_calibrated, 5),
                "cv_brier_baseline": round(fit.cv_brier_baseline, 5),
                "cv_brier_calibrated": round(fit.cv_brier_calibrated, 5),
            }
        else:
            temps[prim] = 1.0
            diagnostics[prim] = {"n": len(s_list), "shrunk_T": 1.0, "accepted": False}

    cal_artifact = CalibrationArtifact(
        model_sha256=model_sha256,
        quantization=quant,
        mask_mode="suffix_nc",
        template_hash=template_hash,
        symmetry_mode="fast2",
        backend=CALIBRATION_BACKEND,
        temperatures=temps,
    )
    cal_payload = cal_artifact.to_dict(with_hash=True)
    cal_path = pkg_dir / "calibration.json"
    cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "calibration.json").write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "calibration_diagnostics.json").write_text(
        json.dumps({"elapsed_s": round(time.monotonic() - t_cal, 1), "artifact": cal_payload, "diagnostics": diagnostics}, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"5-fold Post-GGUF calibration done in {round(time.monotonic() - t_cal, 1)}s! temps={temps} | diag={json.dumps(diagnostics)}")

    # Create a calibrated sibling dir (hardlinked GGUF -> 0 extra disk!) so we can benchmark uncalibrated AND calibrated cleanly!
    pkg_cal_dir = Path("/content/openchoice-v2-compact-Q4_K_M-cal")
    if pkg_cal_dir.exists():
        shutil.rmtree(pkg_cal_dir)
    pkg_cal_dir.mkdir(parents=True)
    for item in pkg_dir.iterdir():
        if item.name == "manifest.json":
            continue
        dst = pkg_cal_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            os.link(item, dst)
    cal_manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    cal_manifest["calibration"] = "calibration.json"
    cal_manifest["files"]["calibration.json"] = sha256_file(cal_path)
    (pkg_cal_dir / "manifest.json").write_text(json.dumps(cal_manifest, indent=2) + "\n", encoding="utf-8")
    cal_path.unlink()  # keep pkg_dir uncalibrated for uncalibrated/auto_nc comparisons

    # 3. Full 7-axis deployed Q4_K_M GGUF benchmark on T4 CUDA!
    adapters = [
        lambda: LlamaCppBridgeAdapter(
            ref_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="none",
            max_context=16384,
            n_ubatch=512,
            name="stock_elephant1_q4_suffix_nc",
        ),
        lambda: LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="none",
            max_context=16384,
            n_ubatch=512,
            name="openchoice_v2_compact_q4_suffix_nc",
        ),
        lambda: LlamaCppBridgeAdapter(
            pkg_cal_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="fast2",
            max_context=16384,
            n_ubatch=512,
            name="openchoice_v2_compact_q4_suffix_nc_fast2_cal",
        ),
        lambda: LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="auto_nc",
            symmetry="fast2",
            max_context=16384,
            n_ubatch=2048,
            name="openchoice_v2_compact_q4_auto_nc_fast2",
        ),
    ]

    log(f"Running full 7-axis deployed Q4_K_M GGUF benchmark ({len(adapters)} configs) via llama.cpp CUDA...")
    receipt = run_e0_benchmark(
        adapters,
        suite="all",
        output_dir=out_dir,
        reference_adapter_name="stock_elephant1_q4_suffix_nc",
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    log(f"CUDA GGUF EVAL COMPLETE in {round(time.monotonic() - t0, 1)}s! SHA-256={receipt['receipt_payload_sha256']}")
    print("\n" + (out_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[CUDA-GGUF-Eval] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"CUDA GGUF Eval failed with exit code {rc}")
    else:
        sys.exit(rc)
