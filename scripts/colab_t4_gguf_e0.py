#!/usr/bin/env python3
"""Colab T4 / GPU Deployed-GGUF Gate E0 & Post-GGUF Calibration Runner.

Builds our pinned ``llama.cpp@56354d96`` + ``gemma4-dense-only.patch`` CUDA runtime,
converts ``baselabs/elephant-1`` (9B Compact) to imatrix-guided ``Q4_K_M`` (with
``token_embd``/``output`` at ``Q8_0``), downloads the released ``lutr0/OpenChoice-9B``
v0.2.0 GGUF control, fits 5-fold cross-fitted post-GGUF scalar temperatures on a
strictly disjoint ``probcal`` split, and evaluates all deployed GGUF configs across
the full AA Decision Index v2.1 6-axis replica + official SHA-256 verified
JevBench-231 (``bb05a33``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def log(msg: str) -> None:
    print(f"[T4-GGUF-E0] {msg}", flush=True)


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


def ensure_deps() -> None:
    pkgs = [
        "transformers>=5.22.0",
        "huggingface_hub>=0.28.0",
        "safetensors>=0.4.5",
        "sentencepiece",
        "protobuf",
        "gguf",
    ]
    log(f"Installing/upgrading lightweight GGUF/HF deps: {', '.join(pkgs)}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)


def build_cuda_runtime(code_dir: Path) -> Path:
    runtime_dir = code_dir / ".runtime"
    cuda_so = runtime_dir / "llamacpp-bridge-cuda.so"
    if cuda_so.is_file() and (runtime_dir / "build.json").is_file():
        log(f"Reusing existing CUDA runtime at {runtime_dir}")
        return runtime_dir
    env = {
        **os.environ,
        "USE_SYSTEM_TOOLS": "1",
        "CUDA_ARCH": "native",
        "BUILD_JOBS": str(os.cpu_count() or 4),
    }
    t0 = time.monotonic()
    log("Building pinned llama.cpp@56354d96 + gemma4-dense-only.patch (cpu + cuda native)...")
    subprocess.run(["bash", str(code_dir / "scripts/build_llamacpp.sh"), "cuda", str(runtime_dir)], env=env, check=True)
    log(f"Built llama.cpp runtime in {round(time.monotonic() - t0, 1)}s")
    return runtime_dir


def build_elephant1_q4km_package(code_dir: Path, runtime_dir: Path, pkg_dir: Path) -> Path:
    """Download baselabs/elephant-1, convert -> F16 -> imatrix (via Q8_0 on GPU) -> Q4_K_M (Q8_0 IO)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from bench.tasks.omniscience_proxy import generate_omniscience_worlds
    from bench.tasks.paperclip_proxy import generate_paperclip_150
    from bench.tasks.symmetry_v11 import generate_symmetry_v11_suite
    from openchoice.llamacpp import LLAMA_COMMIT
    from openchoice.qev_prompt import PROMPT_VERSION, render_qev_split

    if (pkg_dir / "manifest.json").is_file():
        log(f"Reusing existing elephant-1 GGUF package at {pkg_dir}")
        return pkg_dir

    work = Path("/content/work_elephant1")
    work.mkdir(parents=True, exist_ok=True)
    hf_dir = work / "hf"
    log("Downloading baselabs/elephant-1 weights from HuggingFace...")
    t0 = time.monotonic()
    snapshot_download(
        "baselabs/elephant-1",
        local_dir=str(hf_dir),
        ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
    )
    log(f"Downloaded baselabs/elephant-1 in {round(time.monotonic() - t0, 1)}s")

    llama_dir = runtime_dir / "llama.cpp"
    f16_gguf = work / "elephant1-f16.gguf"
    log("Converting baselabs/elephant-1 -> F16 GGUF (--no-mtp)...")
    t1 = time.monotonic()
    subprocess.run(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(hf_dir),
            "--outfile", str(f16_gguf),
            "--outtype", "f16",
            "--no-mtp",
        ],
        check=True,
    )
    log(f"Converted F16 GGUF ({round(f16_gguf.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t1, 1)}s")

    # Save tokenizer/processor into package before freeing HF weights disk space!
    pkg_dir.mkdir(parents=True, exist_ok=True)
    proc_dir = pkg_dir / "processor"
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir), local_files_only=True)
    tokenizer.save_pretrained(str(proc_dir))
    for fname in ("chat_template.jinja", "tokenizer_config.json", "tokenizer.json", "config.json"):
        src = hf_dir / fname
        if src.is_file() and not (proc_dir / fname).is_file():
            shutil.copy2(src, proc_dir / fname)

    # Free the 18 GB HF safetensors immediately to keep disk headroom ample.
    shutil.rmtree(hf_dir, ignore_errors=True)

    # Build a strictly disjoint calibration corpus (split="train", NEVER test!) for llama-imatrix.
    corpus_path = work / "imatrix_corpus.txt"
    cal_worlds = (
        generate_paperclip_150(n_documents=6, target_tokens=1024, seed=9001, split="train")
        + generate_omniscience_worlds(n_worlds=24, seed=9001, split="train")
        + generate_symmetry_v11_suite(n_base_questions=12, seed=9001, split="train")
    )
    blocks = []
    for w in cal_worlds:
        st = w.state_text()
        for q in w.questions[:4]:
            if q.question_type == "choice":
                keys = list(q.options.keys())
                h, t, _ = render_qev_split(tokenizer, st, "choice", q.instructions, keys, [q.options[k] for k in keys])
            elif q.question_type == "score":
                descs = [q.options[str(i)] for i in range(len(q.options))]
                h, t, _ = render_qev_split(tokenizer, st, "score", q.instructions, [f"level {i}" for i in range(len(descs))], descs)
            else:
                h, t, _ = render_qev_split(tokenizer, st, "noul", q.instructions, ["yes", "no"], [q.options["yes"], q.options["no"]])
            blocks.append(h + t)
    corpus_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    # Quantize F16 -> Q8_0 (~9.5 GiB, fits 100% in 15 GiB T4 VRAM!) so llama-imatrix runs at full GPU speed!
    quant_bin = llama_dir / "build-cuda/bin/llama-quantize"
    imatrix_bin = llama_dir / "build-cuda/bin/llama-imatrix"
    q8_gguf = work / "elephant1-q8_0.gguf"
    imatrix_dat = work / "elephant1.imatrix"
    threads = str(os.cpu_count() or 4)

    log("Quantizing F16 -> Q8_0 for fast CUDA imatrix pass...")
    subprocess.run([str(quant_bin), str(f16_gguf), str(q8_gguf), "Q8_0", threads], check=True)

    log("Computing decision-prompt imatrix on CUDA GPU (32 chunks)...")
    t2 = time.monotonic()
    subprocess.run(
        [
            str(imatrix_bin),
            "-m", str(q8_gguf),
            "-f", str(corpus_path),
            "-o", str(imatrix_dat),
            "-ngl", "99",
            "-c", "2048",
            "-b", "512",
            "--chunks", "32",
            "-t", threads,
        ],
        check=True,
    )
    log(f"Computed imatrix in {round(time.monotonic() - t2, 1)}s")
    q8_gguf.unlink(missing_ok=True)

    # Quantize F16 -> Q4_K_M with imatrix + Q8_0 token_embd & output!
    out_gguf = pkg_dir / "openchoice-v2-elephant1-Q4_K_M.gguf"
    log("Quantizing F16 -> Q4_K_M (imatrix + Q8_0 output/token_embd)...")
    t3 = time.monotonic()
    subprocess.run(
        [
            str(quant_bin),
            "--imatrix", str(imatrix_dat),
            "--output-tensor-type", "q8_0",
            "--token-embedding-type", "q8_0",
            str(f16_gguf),
            str(out_gguf),
            "Q4_K_M",
            threads,
        ],
        check=True,
    )
    log(f"Quantized {out_gguf.name} ({round(out_gguf.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t3, 1)}s")
    f16_gguf.unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)

    # Write verified openchoice-gguf-v2 manifest
    files = {
        str(p.relative_to(pkg_dir)): sha256_file(p)
        for p in sorted(pkg_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest = {
        "schema_version": "openchoice-gguf-v2",
        "quantization": "Q4_K_M",
        "output_tensor_type": "q8_0",
        "token_embedding_type": "q8_0",
        "imatrix_used": True,
        "llama_commit": LLAMA_COMMIT,
        "model": out_gguf.name,
        "processor": "processor",
        "base_model": "baselabs/elephant-1",
        "base_license": "MIT and Apache-2.0 (Base Labs / Baseten)",
        "prompt_format": PROMPT_VERSION,
        "mask_mode": "suffix_nc",
        "score_mode": "categorical",
        "symmetry": "fast2",
        "runtime": {
            "n_ctx": 16384,
            "n_ubatch": 512,
            "n_seq_max": 16,
            "kv_q8": False,
            "gpu_layers": 999,
        },
        "files": files,
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Created verified openchoice-gguf-v2 package at {pkg_dir}")
    return pkg_dir


def download_openchoice_v02_gguf(pkg_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    if (pkg_dir / "manifest.json").is_file():
        log(f"Reusing existing OpenChoice-9B v0.2.0 GGUF at {pkg_dir}")
        return pkg_dir
    log("Downloading released lutr0/OpenChoice-9B v0.2.0 GGUF package...")
    t0 = time.monotonic()
    snapshot_download(
        "lutr0/OpenChoice-9B",
        local_dir=str(pkg_dir),
    )
    log(f"Downloaded OpenChoice-9B v0.2.0 GGUF in {round(time.monotonic() - t0, 1)}s")
    return pkg_dir


def fit_post_gguf_calibration(
    pkg_dir: Path,
    runtime_dir: Path,
    *,
    mask_mode: str = "suffix_nc",
    symmetry: str = "fast2",
) -> dict:
    """Fit 5-fold cross-fitted post-GGUF scalar temperatures on strictly disjoint split='probcal'."""
    from bench.adapters.openchoice_bridge import _question_to_decision
    from bench.tasks.omniscience_proxy import generate_omniscience_worlds
    from bench.tasks.paperclip_proxy import generate_paperclip_150
    from bench.tasks.symmetry_v11 import generate_symmetry_v11_suite
    from decision_training.calibrate_gguf import (
        CalibrationSample,
        fit_cross_fitted_temperature,
    )
    from openchoice.calibration import CalibrationArtifact
    from openchoice.llamacpp import CALIBRATION_BACKEND, LlamaCppEngine

    log(f"Fitting 5-fold post-GGUF scalar temperatures on disjoint split='probcal' ({mask_mode}, {symmetry})...")
    probcal_worlds = (
        generate_paperclip_150(n_documents=12, target_tokens=1024, seed=20261207, split="probcal")
        + generate_omniscience_worlds(n_worlds=60, seed=20261207, split="probcal")
        + generate_symmetry_v11_suite(n_base_questions=30, seed=20261207, split="probcal")
    )
    samples_by_prim: dict[str, list[CalibrationSample]] = {"choice": [], "score": [], "noul": []}

    with LlamaCppEngine(
        pkg_dir,
        threads=os.cpu_count() or 4,
        gpu="force",
        gpu_layers=999,
        runtime=runtime_dir,
        mask_mode=mask_mode,
        symmetry=symmetry,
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

    temps = {}
    diagnostics = {}
    for prim in ("choice", "score", "noul"):
        s_list = samples_by_prim[prim]
        if len(s_list) >= 10:
            fit = fit_cross_fitted_temperature(s_list, primitive=prim, n_folds=5, seed=42)
            temps[prim] = fit.temperature
            diagnostics[prim] = {
                "n": fit.n_samples,
                "raw_T": round(fit.raw_temperature, 4),
                "shrunk_T": round(fit.temperature, 4),
                "accepted": fit.accepted,
                "reason": fit.reason,
                "cv_nll_base": round(fit.cv_nll_baseline, 5),
                "cv_nll_cal": round(fit.cv_nll_calibrated, 5),
                "cv_brier_base": round(fit.cv_brier_baseline, 5),
                "cv_brier_cal": round(fit.cv_brier_calibrated, 5),
            }
        else:
            temps[prim] = 1.0
            diagnostics[prim] = {"n": len(s_list), "shrunk_T": 1.0, "accepted": False, "reason": "insufficient_probcal_samples"}

    log(f"Post-GGUF calibration fits: {json.dumps(diagnostics)}")

    cal_artifact = CalibrationArtifact(
        model_sha256=model_sha256,
        quantization=quant,
        mask_mode=mask_mode,
        template_hash=template_hash,
        symmetry_mode=symmetry,
        backend=CALIBRATION_BACKEND,
        temperatures=temps,
    )
    return {"artifact": cal_artifact.to_dict(with_hash=True), "diagnostics": diagnostics}


def make_calibrated_package_clone(src_pkg: Path, dst_pkg: Path, cal_dict: dict, *, mask_mode: str, symmetry: str) -> Path:
    """Create a symlink-backed calibrated package copy without duplicating the 5.5 GiB GGUF on disk."""
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src_pkg / "manifest.json").read_text(encoding="utf-8"))
    gguf_name = manifest["model"]
    os.link(src_pkg / gguf_name, dst_pkg / gguf_name)
    shutil.copytree(src_pkg / "processor", dst_pkg / "processor")

    cal_path = dst_pkg / "calibration.json"
    cal_path.write_text(json.dumps(cal_dict, indent=2) + "\n", encoding="utf-8")

    manifest["mask_mode"] = mask_mode
    manifest["symmetry"] = symmetry
    manifest["calibration"] = "calibration.json"
    manifest["files"]["calibration.json"] = sha256_file(cal_path)
    (dst_pkg / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dst_pkg


def main() -> int:
    t_start = time.monotonic()
    code_dir = setup_workspace()
    ensure_deps()
    runtime_dir = build_cuda_runtime(code_dir)

    out_dir = Path(os.environ.get("E0_OUTPUT_DIR", "/content/e0_t4_gguf_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    elephant_pkg = build_elephant1_q4km_package(code_dir, runtime_dir, Path("/content/pkg_elephant1_q4km"))
    v02_pkg = download_openchoice_v02_gguf(Path("/content/pkg_openchoice_v02_q4km"))

    # Fit post-GGUF scalar calibration strictly on disjoint split='probcal'
    cal_res = fit_post_gguf_calibration(elephant_pkg, runtime_dir, mask_mode="suffix_nc", symmetry="fast2")
    (out_dir / "calibration_diagnostics.json").write_text(json.dumps(cal_res, indent=2) + "\n", encoding="utf-8")
    elephant_cal_pkg = make_calibrated_package_clone(
        elephant_pkg,
        Path("/content/pkg_elephant1_q4km_cal"),
        cal_res["artifact"],
        mask_mode="suffix_nc",
        symmetry="fast2",
    )

    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter
    from bench.run_e0 import run_e0_benchmark

    paperclip_docs = int(os.environ.get("E0_PAPERCLIP_DOCS", "30"))
    paperclip_tokens = int(os.environ.get("E0_PAPERCLIP_TOKENS", "2048"))
    threads = os.cpu_count() or 4

    # Evaluate sequentially with lazy factories so only 1 GGUF (~5.5 GiB) occupies VRAM at a time!
    adapters = [
        lambda: LlamaCppBridgeAdapter(
            elephant_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="block_nc",
            symmetry="none",
            max_context=16384,
            n_ubatch=8192,
            name="elephant1_q4_block_nc",
        ),
        lambda: LlamaCppBridgeAdapter(
            elephant_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="none",
            max_context=16384,
            n_ubatch=512,
            name="elephant1_q4_suffix_nc",
        ),
        lambda: LlamaCppBridgeAdapter(
            elephant_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="causal",
            symmetry="none",
            max_context=16384,
            n_ubatch=512,
            name="elephant1_q4_causal",
        ),
        lambda: LlamaCppBridgeAdapter(
            elephant_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="fast2",
            max_context=16384,
            n_ubatch=512,
            name="elephant1_q4_suffix_nc_fast2",
        ),
        lambda: LlamaCppBridgeAdapter(
            elephant_cal_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            mask_mode="suffix_nc",
            symmetry="fast2",
            max_context=16384,
            n_ubatch=512,
            name="elephant1_q4_suffix_nc_fast2_cal",
        ),
        lambda: LlamaCppBridgeAdapter(
            v02_pkg,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            name="openchoice_v02_q4_ctrl",
        ),
    ]

    log(f"Running live Deployed-GGUF Gate E0 (suite='all', paperclip_docs={paperclip_docs}, tokens={paperclip_tokens})...")
    receipt = run_e0_benchmark(
        adapters,
        suite="all",
        output_dir=out_dir,
        reference_adapter_name="openchoice_v02_q4_ctrl",
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    elapsed = round(time.monotonic() - t_start, 1)
    log(f"T4 Deployed-GGUF Gate E0 COMPLETE in {elapsed}s! Receipt SHA-256: {receipt['receipt_payload_sha256']}")
    print("\n" + (out_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-GGUF-E0] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 GGUF Gate E0 failed with exit code {rc}")
    else:
        sys.exit(rc)
