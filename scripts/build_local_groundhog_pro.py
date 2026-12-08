#!/usr/bin/env python3
"""Build & verify a local OpenChoice v2 Pro GGUF package from ``baselabs/groundhog-1`` (26B-A4B MoE).

Runs completely locally on CPU (0 Colab CU):
  1. Downloads ``baselabs/groundhog-1`` (MIT + Apache-2.0, Base Labs / Baseten).
  2. Converts to F16 GGUF using pinned ``.runtime/llama.cpp/convert_hf_to_gguf.py``.
  3. Quantizes to ``Q4_K_M`` keeping ``token_embd`` and ``output`` at ``Q8_0``.
  4. Grafts ``gemma4.attention.non_causal_dense=true`` and ``gemma4.decision.type=slot``
     via ``scripts/graft_decision_metadata.py`` (verified by SHA-256 tensor-data proof).
  5. Writes verified ``openchoice-gguf-v2`` package to ``models/openchoice-v2-pro-groundhog1-Q4_K_M/``.
  6. Runs live local CPU verification across ``causal``, ``suffix_nc``, and ``block_nc``
     through ``openchoice.llamacpp.LlamaCppEngine``, measuring latency and peak RSS.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / ".runtime"
LLAMA_DIR = RUNTIME / "llama.cpp"


def log(msg: str) -> None:
    print(f"[Local-Groundhog-Pro] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.monotonic()
    os.chdir(PROJECT)
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))

    work = PROJECT / "work_groundhog"
    hf_dir = work / "hf"
    pkg_dir = PROJECT / "models" / "openchoice-v2-pro-groundhog1-Q4_K_M"
    gguf_name = "openchoice-v2-pro-groundhog1-Q4_K_M.gguf"
    final_gguf = pkg_dir / gguf_name

    if not (pkg_dir / "manifest.json").is_file():
        work.mkdir(parents=True, exist_ok=True)
        pkg_dir.mkdir(parents=True, exist_ok=True)

        # 1. Download baselabs/groundhog-1
        from huggingface_hub import snapshot_download

        log("Downloading baselabs/groundhog-1 (~49.5 GiB) from HuggingFace...")
        t_dl = time.monotonic()
        snapshot_download(
            "baselabs/groundhog-1",
            local_dir=str(hf_dir),
            ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
        )
        log(f"Downloaded baselabs/groundhog-1 in {round(time.monotonic() - t_dl, 1)}s")

        # 2. Save processor/tokenizer files into package
        proc_dir = pkg_dir / "processor"
        proc_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "config.json",
            "generation_config.json",
        ):
            src = hf_dir / fname
            if src.is_file():
                shutil.copy2(src, proc_dir / fname)

        # 3. Convert HF -> F16 GGUF (streaming tensor-by-tensor)
        f16_gguf = work / "groundhog1-f16.gguf"
        log("Converting baselabs/groundhog-1 -> F16 GGUF via pinned convert_hf_to_gguf.py...")
        t_conv = time.monotonic()
        subprocess.run(
            [
                sys.executable,
                str(LLAMA_DIR / "convert_hf_to_gguf.py"),
                str(hf_dir),
                "--outfile", str(f16_gguf),
                "--outtype", "f16",
            ],
            check=True,
        )
        log(f"Converted F16 GGUF ({round(f16_gguf.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t_conv, 1)}s")

        # Reclaim 50 GB HF safetensors immediately!
        shutil.rmtree(hf_dir, ignore_errors=True)

        # 4. Quantize F16 -> Q4_K_M keeping token_embd & output at Q8_0
        raw_q4 = work / "groundhog1-q4km-raw.gguf"
        quant_bin = LLAMA_DIR / "build-cpu/bin/llama-quantize"
        threads = str(os.cpu_count() or 8)
        log(f"Quantizing F16 -> Q4_K_M (Q8_0 token_embd/output, threads={threads})...")
        t_q = time.monotonic()
        subprocess.run(
            [
                str(quant_bin),
                "--output-tensor-type", "q8_0",
                "--token-embedding-type", "q8_0",
                str(f16_gguf),
                str(raw_q4),
                "Q4_K_M",
                threads,
            ],
            check=True,
        )
        log(f"Quantized raw Q4_K_M ({round(raw_q4.stat().st_size / 2**30, 2)} GiB) in {round(time.monotonic() - t_q, 1)}s")
        f16_gguf.unlink(missing_ok=True)

        # 5. Graft gemma4.attention.non_causal_dense=true & gemma4.decision.type=slot
        raw_sha = sha256_file(raw_q4)
        receipt_path = pkg_dir / "graft_receipt.json"
        log("Grafting gemma4.attention.non_causal_dense=true metadata (SHA-256 verified)...")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT / "scripts/graft_decision_metadata.py"),
                str(raw_q4),
                str(final_gguf),
                "--expect-sha256", raw_sha,
                "--type", "slot",
                "--non-causal-dense",
                "--receipt", str(receipt_path),
            ],
            check=True,
        )
        raw_q4.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

        # 6. Write verified openchoice-gguf-v2 manifest
        from openchoice.llamacpp import LLAMA_COMMIT
        from openchoice.qev_prompt import PROMPT_VERSION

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
            "imatrix_used": False,
            "llama_commit": LLAMA_COMMIT,
            "model": gguf_name,
            "processor": "processor",
            "base_model": "baselabs/groundhog-1",
            "base_license": "MIT and Apache-2.0 (Base Labs / Baseten)",
            "provenance_note": (
                "Converted from baselabs/groundhog-1 (Gemma-4-26B-A4B MoE, 3.8B active) with "
                "OpenChoice v2 gemma4.attention.non_causal_dense=true patch and Q8_0 IO quantization. "
                "Upstream model card notes training mix included public benchmark sets."
            ),
            "prompt_format": PROMPT_VERSION,
            "mask_mode": "suffix_nc",
            "score_mode": "categorical",
            "symmetry": "fast2",
            "runtime": {
                "n_ctx": 16384,
                "n_ubatch": 512,
                "n_seq_max": 16,
                "kv_q8": False,
                "gpu_layers": 0,
            },
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(f"Built verified OpenChoice v2 Pro package at {pkg_dir} ({round(final_gguf.stat().st_size / 2**30, 2)} GiB)")
    else:
        log(f"Reusing existing package at {pkg_dir}")

    # 7. Real local CPU verification across causal, suffix_nc, and block_nc!
    from openchoice.inference import Decision
    from openchoice.llamacpp import LlamaCppEngine
    import resource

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

    results = {}
    for mode in ("causal", "suffix_nc", "block_nc"):
        t_m = time.monotonic()
        with LlamaCppEngine(
            pkg_dir,
            threads=min(8, os.cpu_count() or 4),
            gpu="off",
            runtime=RUNTIME,
            mask_mode=mode,
            symmetry="none",
            max_context=4096,
            n_ubatch=1024 if mode == "block_nc" else 512,
        ) as eng:
            pred = eng.predict(eng.default_model, state, questions)
            dt_ms = round((time.monotonic() - t_m) * 1000.0, 1)
            results[mode] = {
                "logits": pred.logits,
                "input_tokens": pred.input_tokens,
                "telemetry": pred.telemetry,
                "wall_ms_incl_load": dt_ms,
            }
            log(f"CPU mode={mode:9s} | logits={[[round(x, 3) for x in r] for r in pred.logits]} | tel={pred.telemetry}")

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    smoke_out = PROJECT / "artifacts" / "local_groundhog_pro_smoke.json"
    smoke_out.parent.mkdir(parents=True, exist_ok=True)
    smoke_out.write_text(
        json.dumps({"package": str(pkg_dir), "peak_rss_mb": rss_mb, "elapsed_s": round(time.monotonic() - t0, 1), "modes": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    log(f"LOCAL CPU VERIFICATION COMPLETE! Peak RSS={rss_mb} MiB, elapsed={round(time.monotonic() - t0, 1)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
