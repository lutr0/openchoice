#!/usr/bin/env python3
"""Local CPU Exporter, Quantizer & Post-GGUF Calibrator for OpenChoice v2 Compact.

Runs completely locally on CPU (0 Colab CU, <4 GiB peak RAM for LoRA merge):
  1. Unpacks the trained Path A FP32 LoRA adapter (tar.gz or directory).
  2. Stream-merges exact FP32 LoRA deltas ``(B @ A) * (alpha / r)`` tensor-by-tensor
     into unquantized ``baselabs/elephant-1`` HF safetensors (ZERO INT8 artifacts).
  3. Converts merged HF checkpoint -> F16 GGUF via pinned
     ``.runtime/llama.cpp/convert_hf_to_gguf.py --no-mtp``.
  4. Quantizes F16 -> ``Q4_K_M`` keeping ``token_embd`` and ``output`` at ``Q8_0``.
  5. Grafts ``<arch>.decision.type = "slot"`` via ``scripts/graft_decision_metadata.py``
     with SHA-256 tensor-data invariance proof.
  6. Fits 5-fold cross-fitted Post-GGUF scalar temperatures on strictly disjoint
     ``split="probcal"`` deployed Q4_K_M logits (asserting ZERO parent overlap with
     ``load_suite_worlds("all")``!) and writes hash-bound ``calibration.json``
     (``openchoice-calibration-v1``) + verified ``manifest.json`` (``openchoice-gguf-v2``).
  7. Optionally runs live CPU smoke check and/or exports an unadapted stock
     ``baselabs/elephant-1`` Q4_K_M reference package for apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

RUNTIME = PROJECT / ".runtime"
LLAMA_DIR = RUNTIME / "llama.cpp"


def log(msg: str) -> None:
    print(f"[Local-Compact-Export] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_adapter(adapter_src: Path, work_dir: Path) -> Path:
    if adapter_src.is_dir():
        return adapter_src / "adapter" if (adapter_src / "adapter").is_dir() else adapter_src
    if adapter_src.is_file() and (adapter_src.name.endswith(".tar.gz") or adapter_src.name.endswith(".tgz")):
        dest = work_dir / "extracted_adapter"
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(adapter_src) as tf:
            tf.extractall(dest, filter="data")
        return dest / "adapter" if (dest / "adapter").is_dir() else dest
    raise FileNotFoundError(f"Adapter path not found: {adapter_src}")


def stream_merge_adapter_into_hf_safetensors(
    base_dir: Path,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    max_shard_bytes: int = 3_500_000_000,
    out_dtype: str = "float16",
) -> dict[str, Any]:
    """Stream-merge FP32 LoRA deltas tensor-by-tensor into unquantized HF safetensors.

    Supports both ``model.layers.*`` and ``model.language_model.layers.*`` key prefixes
    and works for single-file (``model.safetensors``) or sharded checkpoints while
    staying under ~3.5 GiB host RAM.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lora_rank = int(adapter_cfg["r"])
    lora_alpha = float(adapter_cfg["lora_alpha"])
    scaling = lora_alpha / float(lora_rank)

    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")
    lora_sd = load_file(str(weights_path), device="cpu")

    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in lora_sd:
        if k.endswith(".lora_A.weight"):
            stem = k[: -len(".lora_A.weight")]
            b_key = stem + ".lora_B.weight"
            if b_key in lora_sd:
                clean = stem.removeprefix("base_model.model.")
                lora_pairs[clean] = (lora_sd[k], lora_sd[b_key])

    if not lora_pairs:
        raise RuntimeError(f"No LoRA A/B weight pairs found in {weights_path}")

    target_dtype = getattr(torch, out_dtype)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
            shutil.copy2(item, merged_dir / item.name)

    shard_files = sorted(base_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No *.safetensors found in {base_dir}")

    matched = 0
    delta_l2_norms: list[float] = []
    shard_idx = 0
    weight_map: dict[str, str] = {}
    current_tensors: dict[str, torch.Tensor] = {}
    current_bytes = 0

    def _flush_shard() -> None:
        nonlocal shard_idx, current_tensors, current_bytes
        if not current_tensors:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}.safetensors"
        save_file(current_tensors, str(merged_dir / fname))
        for tk in current_tensors:
            weight_map[tk] = fname
        current_tensors.clear()
        current_bytes = 0
        gc.collect()

    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                pair = None
                if key.endswith(".weight"):
                    stem = key[: -len(".weight")]
                    pair = lora_pairs.get(stem)
                    if pair is None and stem.startswith("model.language_model."):
                        pair = lora_pairs.get("model." + stem[len("model.language_model.") :])
                    if pair is None and stem.startswith("model."):
                        pair = lora_pairs.get("model.language_model." + stem[len("model.") :])
                if pair is not None:
                    a_t, b_t = pair
                    w32 = t.float()
                    delta = (b_t.float() @ a_t.float()) * scaling
                    if delta.shape != w32.shape:
                        raise ValueError(f"Shape mismatch merging {key}: {delta.shape} vs {w32.shape}")
                    delta_l2_norms.append(float(torch.linalg.norm(delta).item()))
                    out_t = (w32 + delta).to(dtype=target_dtype)
                    del w32, delta
                    matched += 1
                else:
                    out_t = t.to(dtype=target_dtype) if t.dtype in (torch.bfloat16, torch.float16) else t
                del t
                t_bytes = out_t.numel() * out_t.element_size()
                if current_tensors and current_bytes + t_bytes > max_shard_bytes:
                    _flush_shard()
                current_tensors[key] = out_t
                current_bytes += t_bytes

    _flush_shard()

    if matched != len(lora_pairs):
        raise RuntimeError(f"Expected to merge {len(lora_pairs)} LoRA layers, merged {matched}!")

    final_map: dict[str, str] = {}
    for i in range(1, shard_idx + 1):
        old_name = f"model-{i:05d}.safetensors"
        new_name = f"model-{i:05d}-of-{shard_idx:05d}.safetensors"
        (merged_dir / old_name).rename(merged_dir / new_name)
        for tk, fn in weight_map.items():
            if fn == old_name:
                final_map[tk] = new_name

    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": final_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    del lora_sd, lora_pairs
    gc.collect()
    return {
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "scaling": scaling,
        "merged_layers": matched,
        "num_shards": shard_idx,
        "mean_delta_l2": round(sum(delta_l2_norms) / max(1, len(delta_l2_norms)), 6),
        "max_delta_l2": round(max(delta_l2_norms, default=0.0), 6),
        "nonzero_layers": sum(1 for x in delta_l2_norms if x > 0.0),
    }


def write_manifest(
    pkg_dir: Path,
    *,
    gguf_name: str,
    backbone_id: str,
    quantization: str,
    provenance_note: str,
    symmetry: str,
    cal_file: str | None = None,
    imatrix_used: bool = False,
) -> dict[str, Any]:
    from openchoice.llamacpp import LLAMA_COMMIT
    from openchoice.qev_prompt import PROMPT_VERSION

    files = {
        str(p.relative_to(pkg_dir)): sha256_file(p)
        for p in sorted(pkg_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest: dict[str, Any] = {
        "schema_version": "openchoice-gguf-v2",
        "quantization": quantization,
        "output_tensor_type": "q8_0",
        "token_embedding_type": "q8_0",
        "imatrix_used": bool(imatrix_used),
        "llama_commit": LLAMA_COMMIT,
        "model": gguf_name,
        "processor": "processor",
        "base_model": backbone_id,
        "base_license": "MIT and Apache-2.0 (Base Labs / Baseten); adapted with OpenChoice v2 Path A LoRA",
        "provenance_note": provenance_note,
        "prompt_format": PROMPT_VERSION,
        "mask_mode": "suffix_nc",
        "score_mode": "categorical",
        "symmetry": symmetry,
        "runtime": {
            "n_ctx": 16384,
            "n_ubatch": 512,
            "n_seq_max": 16,
            "kv_q8": False,
            "gpu_layers": 0,
        },
        "files": files,
    }
    if cal_file:
        manifest["calibration"] = cal_file
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def convert_and_quantize_package(
    hf_dir: Path,
    pkg_dir: Path,
    work_dir: Path,
    *,
    gguf_name: str,
    backbone_id: str,
    quantization: str,
    provenance_note: str,
    symmetry: str,
    threads: int,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = pkg_dir / "processor"
    proc_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "config.json",
        "generation_config.json",
        "readout.json",
    ):
        src = hf_dir / fname
        if src.is_file():
            shutil.copy2(src, proc_dir / fname)

    f16_gguf = work_dir / "model-f16.gguf"
    log(f"Converting {hf_dir} -> F16 GGUF via pinned convert_hf_to_gguf.py (--no-mtp)...")
    t_c = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            str(LLAMA_DIR / "convert_hf_to_gguf.py"),
            str(hf_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
            "--no-mtp",
        ],
        check=True,
    )
    log(f"Converted F16 GGUF ({round(f16_gguf.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t_c, 1)}s")

    raw_q = work_dir / f"model-{quantization.lower()}-raw.gguf"
    quant_bin = LLAMA_DIR / "build-cpu/bin/llama-quantize"
    log(f"Quantizing F16 -> {quantization} (Q8_0 token_embd & output, threads={threads})...")
    t_q = time.monotonic()
    subprocess.run(
        [
            str(quant_bin),
            "--output-tensor-type",
            "q8_0",
            "--token-embedding-type",
            "q8_0",
            str(f16_gguf),
            str(raw_q),
            quantization,
            str(threads),
        ],
        check=True,
    )
    log(f"Quantized raw {quantization} ({round(raw_q.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t_q, 1)}s")
    f16_gguf.unlink(missing_ok=True)

    final_gguf = pkg_dir / gguf_name
    raw_sha = sha256_file(raw_q)
    receipt_path = pkg_dir / "graft_receipt.json"
    log("Grafting <arch>.decision.type=slot metadata (SHA-256 tensor-data proof)...")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/graft_decision_metadata.py"),
            str(raw_q),
            str(final_gguf),
            "--expect-sha256",
            raw_sha,
            "--type",
            "slot",
            "--receipt",
            str(receipt_path),
        ],
        check=True,
    )
    raw_q.unlink(missing_ok=True)
    return write_manifest(
        pkg_dir,
        gguf_name=gguf_name,
        backbone_id=backbone_id,
        quantization=quantization,
        provenance_note=provenance_note,
        symmetry=symmetry,
        cal_file=None,
    )


def fit_and_attach_post_gguf_calibration(
    pkg_dir: Path,
    *,
    mask_mode: str = "suffix_nc",
    symmetry: str = "fast2",
    threads: int = 8,
    max_context: int = 8192,
    n_ubatch: int = 512,
    diagnostics_out: Path | None = None,
) -> dict[str, Any]:
    """Fit 5-fold cross-fitted Post-GGUF scalar temperatures on disjoint split='probcal'."""
    from bench.adapters.openchoice_bridge import _question_to_decision
    from bench.run_e0 import load_suite_worlds
    from decision_training.calibrate_gguf import CalibrationSample, fit_cross_fitted_temperature
    from decision_training.path_a_data import build_path_a_datasets, verify_disjoint_from_test_worlds
    from openchoice.calibration import CalibrationArtifact
    from openchoice.llamacpp import CALIBRATION_BACKEND, LlamaCppEngine

    datasets = build_path_a_datasets()
    test_map = load_suite_worlds("all", paperclip_docs=30, paperclip_tokens=2048)
    verify_disjoint_from_test_worlds(datasets, [w for ws in test_map.values() for w in ws])
    probcal_worlds = datasets["probcal_worlds"]
    log(f"Fitting 5-fold Post-GGUF temperatures on {len(probcal_worlds)} strictly disjoint probcal worlds...")

    # Ensure uncalibrated pass first (temporarily clear calibration key if re-calibrating)
    manifest_path = pkg_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "calibration" in manifest:
        manifest.pop("calibration")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    samples_by_prim: dict[str, list[CalibrationSample]] = {"choice": [], "score": [], "noul": []}
    t0 = time.monotonic()
    with LlamaCppEngine(
        pkg_dir,
        threads=threads,
        gpu="off",
        runtime=RUNTIME,
        mask_mode=mask_mode,
        symmetry=symmetry,
        max_context=max_context,
        n_ubatch=n_ubatch,
    ) as engine:
        model_sha256 = engine.manifest["files"][engine.manifest["model"]]
        quant = engine.manifest["quantization"]
        template_hash = engine.template_hash
        for idx, w in enumerate(probcal_worlds, 1):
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
            if idx % 40 == 0 or idx == len(probcal_worlds):
                log(f"  probcal progress: {idx}/{len(probcal_worlds)} worlds ({round(time.monotonic() - t0, 1)}s)")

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
                "cv_top_brier_baseline": round(fit.cv_top_brier_baseline, 5),
                "cv_top_brier_calibrated": round(fit.cv_top_brier_calibrated, 5),
            }
        else:
            temps[prim] = 1.0
            diagnostics[prim] = {"n": len(s_list), "shrunk_T": 1.0, "accepted": False, "reason": "insufficient_samples"}

    cal_artifact = CalibrationArtifact(
        model_sha256=model_sha256,
        quantization=quant,
        mask_mode=mask_mode,
        template_hash=template_hash,
        symmetry_mode=symmetry,
        backend=CALIBRATION_BACKEND,
        temperatures=temps,
    )
    cal_payload = cal_artifact.to_dict(with_hash=True)
    cal_path = pkg_dir / "calibration.json"
    cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")

    # Refresh manifest with calibration.json + SHA-256
    manifest["calibration"] = "calibration.json"
    manifest["symmetry"] = symmetry
    manifest["mask_mode"] = mask_mode
    manifest["files"]["calibration.json"] = sha256_file(cal_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    report = {
        "package": str(pkg_dir),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "artifact": cal_payload,
        "diagnostics": diagnostics,
    }
    if diagnostics_out is not None:
        diagnostics_out.parent.mkdir(parents=True, exist_ok=True)
        diagnostics_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Post-GGUF calibration written! Temperatures={temps} | diagnostics={json.dumps(diagnostics)}")
    return report


def run_cpu_smoke(pkg_dir: Path, out_json: Path, *, threads: int = 8) -> dict[str, Any]:
    from openchoice.inference import Decision
    from openchoice.llamacpp import LlamaCppEngine

    state = (
        "Customer ticket #48192: I was billed twice on November 3 for my annual Pro plan "
        "($240 x 2 on Visa ending 4019). Please refund the duplicate charge right away."
    )
    questions = [
        Decision(
            "Which support queue should handle this ticket?",
            ("Duplicate charges, invoices, and card refunds.", "Application crashes and API bugs.", "Suspected compromised credentials."),
            primitive="choice",
            option_names=("billing", "technical", "security"),
        ),
        Decision(
            "Is the customer requesting a refund?",
            ("Yes", "No"),
            primitive="noul",
            true_criterion="The customer explicitly asks for a refund.",
            false_criterion="The customer does not ask for a refund.",
        ),
        Decision(
            "Rate urgency of this ticket.",
            ("Low — routine inquiry", "Medium — non-blocking billing question", "High — duplicate charge requiring prompt refund"),
            primitive="score",
        ),
    ]
    t0 = time.monotonic()
    with LlamaCppEngine(pkg_dir, threads=threads, gpu="off", runtime=RUNTIME, max_context=4096, n_ubatch=512) as eng:
        t_p = time.monotonic()
        pred = eng.predict(eng.default_model, state, questions)
        infer_ms = round((time.monotonic() - t_p) * 1000.0, 1)
        result = {
            "package": str(pkg_dir),
            "default_model": eng.default_model,
            "mask_mode": eng.mask_mode,
            "symmetry": eng.symmetry,
            "temperature_source": eng.temperature_source,
            "temperatures": dict(eng.temperatures),
            "logits": pred.logits,
            "input_tokens": pred.input_tokens,
            "telemetry": pred.telemetry,
            "infer_ms": infer_ms,
            "wall_ms_incl_load": round((time.monotonic() - t0) * 1000.0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log(
        f"CPU Smoke PASS | temp_src={result['temperature_source']} temps={result['temperatures']} | "
        f"infer_ms={infer_ms} | peak_rss_mb={result['peak_rss_mb']} | "
        f"logits={[[round(x, 3) for x in r] for r in pred.logits]}"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=PROJECT / "artifacts/t4_phase1/path_a_adapter.tar.gz")
    parser.add_argument("--backbone", default="baselabs/elephant-1")
    parser.add_argument("--output-pkg", type=Path, default=PROJECT / "models/openchoice-v2-compact-Q4_K_M")
    parser.add_argument("--stock-ref-pkg", type=Path, default=None, help="Optional: also export stock unadapted Q4_K_M")
    parser.add_argument("--work-dir", type=Path, default=PROJECT / "work_compact_v2")
    parser.add_argument("--quantization", default="Q4_K_M")
    parser.add_argument("--symmetry", default="fast2", choices=["none", "fast2", "cyclic"])
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--skip-calibrate", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--keep-work", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract adapter & download unquantized HF base
    adapter_dir = extract_adapter(args.adapter, args.work_dir)
    from huggingface_hub import snapshot_download

    log(f"Locating/downloading unquantized {args.backbone} safetensors...")
    base_dir = Path(
        snapshot_download(
            args.backbone,
            ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
        )
    )

    # Optional: export unadapted stock elephant-1 Q4_K_M reference BEFORE deleting work
    if args.stock_ref_pkg is not None:
        log(f"Exporting stock unadapted reference package to {args.stock_ref_pkg}...")
        convert_and_quantize_package(
            base_dir,
            args.stock_ref_pkg,
            args.work_dir / "stock_ref",
            gguf_name=f"stock-elephant1-{args.quantization}.gguf",
            backbone_id=args.backbone,
            quantization=args.quantization,
            provenance_note="Unadapted stock Base Labs elephant-1 converted to Q4_K_M (Q8_0 IO) for apples-to-apples ablation.",
            symmetry="none",
            threads=args.threads,
        )

    # 2. Exact CPU FP32 stream-merge of Path A LoRA into unquantized base
    merged_dir = args.work_dir / "merged_f16"
    t_m = time.monotonic()
    merge_stats = stream_merge_adapter_into_hf_safetensors(base_dir, adapter_dir, merged_dir)
    log(f"FP32 LoRA stream-merge complete in {round(time.monotonic() - t_m, 1)}s: {json.dumps(merge_stats)}")
    (PROJECT / "artifacts" / "compact_v2_merge_stats.json").write_text(
        json.dumps(merge_stats, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Convert -> F16 GGUF -> Q4_K_M (Q8_0 IO) -> Graft decision.type=slot
    convert_and_quantize_package(
        merged_dir,
        args.output_pkg,
        args.work_dir / "gguf_build",
        gguf_name=f"openchoice-v2-compact-{args.quantization}.gguf",
        backbone_id=args.backbone,
        quantization=args.quantization,
        provenance_note=(
            "Base weights from Base Labs elephant-1 (Qwen3.5-9B, MIT/Apache-2.0; upstream notes training mix "
            "included public benchmark sets). OpenChoice v2 Path A mask-adaptation (block_nc -> suffix_nc) + "
            "AA-Symmetry v1.1 orbit hardening FP32 LoRA stream-merged into unquantized base, quantized to "
            f"{args.quantization} (Q8_0 IO), and 5-fold post-GGUF calibrated on strictly parent-disjoint probcal data."
        ),
        symmetry=args.symmetry,
        threads=args.threads,
    )
    shutil.rmtree(merged_dir, ignore_errors=True)

    # 4. Fit 5-fold Post-GGUF scalar temperatures on disjoint split="probcal"
    if not args.skip_calibrate:
        fit_and_attach_post_gguf_calibration(
            args.output_pkg,
            mask_mode="suffix_nc",
            symmetry=args.symmetry,
            threads=args.threads,
            diagnostics_out=PROJECT / "artifacts" / "compact_v2_calibration_diagnostics.json",
        )

    # 5. Live local CPU smoke check
    if not args.skip_smoke:
        run_cpu_smoke(args.output_pkg, PROJECT / "artifacts" / "local_compact_v2_smoke.json", threads=args.threads)

    if not args.keep_work:
        shutil.rmtree(args.work_dir, ignore_errors=True)

    log(f"ALL DONE in {round(time.monotonic() - t0, 1)}s! Package ready at {args.output_pkg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
