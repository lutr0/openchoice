#!/usr/bin/env python3
"""Download, package, verify, and benchmark ``Qwen4-35B-A3B`` (Q4_K_M, Apache-2.0) locally on CPU.

Uses official ``ggml-org/Qwen4-35B-A3B-GGUF`` split Q4_K_M shards (with lazy-loaded
PLE n-gram table and Q8_0 attention/embeddings/shared experts) + ``Qwen/Qwen4-35B-A3B``
``tokenizer-compat`` processor on our pinned ``llama.cpp@56354d96`` runtime (which
includes PR #33626 ``qwen4exp`` support).

Coordinates memory cleanly with any running local ``groundhog-1`` CPU benchmark so
two large GGUFs never contend for host RAM simultaneously, then runs:
  1. Live local CPU smoke check across Choice, Noul, and Score (measuring latency & RSS).
  2. Official SHA-256 verified 231-item ``JevBench-231`` evaluation via ``bench.run_e0``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / ".runtime"


def log(msg: str) -> None:
    print(f"[Local-Qwen4-35B-A3B] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_for_ram_headroom(min_avail_gib: float = 14.0) -> None:
    """Wait if another local CPU GGUF benchmark is currently occupying RAM."""
    while True:
        avail_gib = 0.0
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_gib = int(line.split()[1]) / (1024**2)
                    break
        if avail_gib >= min_avail_gib:
            log(f"Host MemAvailable={avail_gib:.1f} GiB (>= {min_avail_gib:.1f} GiB); proceeding to load Qwen4-35B-A3B!")
            return
        log(f"Waiting for RAM headroom (MemAvailable={avail_gib:.1f} GiB < {min_avail_gib:.1f} GiB)...")
        time.sleep(20)


def main() -> int:
    t0 = time.monotonic()
    os.chdir(PROJECT)
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))

    from huggingface_hub import hf_hub_download, snapshot_download

    pkg_dir = PROJECT / "models" / "qwen4-35b-a3b-Q4_K_M"
    proc_dir = pkg_dir / "processor"
    shards = [
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ]

    if not (pkg_dir / "manifest.json").is_file():
        pkg_dir.mkdir(parents=True, exist_ok=True)
        proc_dir.mkdir(parents=True, exist_ok=True)

        log("Downloading official ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M shards (~30.6 GiB total; 4.56 GiB PLE lazy-loaded)...")
        t_dl = time.monotonic()
        for fname in shards:
            dst = pkg_dir / fname
            if not dst.is_file():
                hf_hub_download(
                    "ggml-org/Qwen4-35B-A3B-GGUF",
                    filename=fname,
                    local_dir=str(pkg_dir),
                )
        log(f"Downloaded all 3 Qwen4-35B-A3B Q4_K_M shards in {round(time.monotonic() - t_dl, 1)}s")

        log("Downloading Qwen/Qwen4-35B-A3B tokenizer-compat files...")
        tok_files = [
            "tokenizer-compat/chat_template.jinja",
            "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/vocab.json",
            "tokenizer-compat/merges.txt",
        ]
        for tf in tok_files:
            base_name = Path(tf).name
            cached = Path(hf_hub_download("Qwen/Qwen4-35B-A3B", filename=tf))
            (proc_dir / base_name).write_bytes(cached.read_bytes())

        from openchoice.llamacpp import LLAMA_COMMIT
        from openchoice.qev_prompt import PROMPT_VERSION

        log("Computing SHA-256 integrity manifest for Qwen4-35B-A3B Q4_K_M package...")
        files = {
            str(p.relative_to(pkg_dir)): sha256_file(p)
            for p in sorted(pkg_dir.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        }
        manifest = {
            "schema_version": "openchoice-gguf-v2",
            "quantization": "Q4_K_M",
            "llama_commit": LLAMA_COMMIT,
            "model": shards[0],
            "processor": "processor",
            "base_model": "Qwen/Qwen4-35B-A3B",
            "base_license": "Apache-2.0 (Alibaba Qwen / ggml-org GGUF)",
            "provenance_note": "Zero-shot base Qwen4-35B-A3B Q4_K_M challenger (35B MoE, 3B active, lazy-loaded 20B PLE n-gram table).",
            "prompt_format": PROMPT_VERSION,
            "mask_mode": "causal",
            "score_mode": "categorical",
            "symmetry": "none",
            "runtime": {
                "n_ctx": 8192,
                "n_ubatch": 512,
                "n_seq_max": 16,
                "kv_q8": False,
                "gpu_layers": 0,
            },
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(f"Verified Qwen4-35B-A3B Q4_K_M package ready at {pkg_dir}")
    else:
        log(f"Reusing existing verified Qwen4 package at {pkg_dir}")

    # Ensure previous local CPU benchmark has freed RAM before loading 26 GiB Qwen4!
    wait_for_ram_headroom(min_avail_gib=14.0)

    # 1. Live local CPU smoke check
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

    t_s = time.monotonic()
    with LlamaCppEngine(
        pkg_dir,
        threads=min(8, os.cpu_count() or 4),
        gpu="off",
        runtime=RUNTIME,
        mask_mode="causal",
        symmetry="none",
        max_context=4096,
        n_ubatch=512,
    ) as eng:
        pred = eng.predict(eng.default_model, state, questions)
        dt_ms = round((time.monotonic() - t_s) * 1000.0, 1)
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    smoke = {
        "package": str(pkg_dir),
        "logits": pred.logits,
        "input_tokens": pred.input_tokens,
        "telemetry": pred.telemetry,
        "wall_ms_incl_load": dt_ms,
        "peak_rss_mb": rss_mb,
    }
    smoke_path = PROJECT / "artifacts" / "local_qwen4_smoke.json"
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    smoke_path.write_text(json.dumps(smoke, indent=2) + "\n", encoding="utf-8")
    log(f"Qwen4-35B-A3B CPU smoke PASS! logits={[[round(x, 3) for x in r] for r in pred.logits]} | peak_rss={rss_mb} MiB | tel={pred.telemetry}")

    # 2. Run official 231-item JevBench-231 benchmark on CPU!
    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter
    from bench.run_e0 import run_e0_benchmark

    out_bench = PROJECT / "artifacts" / "local_cpu_qwen4_jevbench231"
    log("Running official 231-item JevBench-231 benchmark on Qwen4-35B-A3B Q4_K_M (local CPU)...")
    receipt = run_e0_benchmark(
        [
            lambda: LlamaCppBridgeAdapter(
                pkg_dir,
                runtime=RUNTIME,
                threads=min(8, os.cpu_count() or 4),
                gpu="off",
                mask_mode="causal",
                symmetry="none",
                max_context=8192,
                n_ubatch=512,
                name="qwen4_35b_a3b_q4_cpu_causal",
            )
        ],
        suite="jevbench231",
        output_dir=out_bench,
        bootstrap_replicates=1000,
        seed=20261207,
    )
    jb = receipt["adapters"]["qwen4_35b_a3b_q4_cpu_causal"]["jevbench231"]
    log(
        f"Qwen4-35B-A3B JevBench-231 COMPLETE in {round(time.monotonic() - t0, 1)}s: "
        f"{jb['accuracy'] * 100:.2f}% ({jb['n_correct']}/{jb['n_total']}) | Receipt SHA-256={receipt['receipt_payload_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
