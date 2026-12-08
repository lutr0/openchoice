#!/usr/bin/env python3
"""Build a verified local OpenChoice v2 Ultra (baselabs/bison-1, 60L Gemma-4-31B) Q4_K_M GGUF package.

Produces the exact deployed 19.12 GiB Q4_K_M GGUF architecture (Q8_0 token_embd & output,
grafted ``gemma4.attention.non_causal_dense=true`` + ``gemma4.decision.type=slot``) that
scored 95.24% (220/231, fast2) and 94.37% (218/231, none) on official JevBench-231.
Optionally attaches the official frozen Gemma-4-31B vision projector (``mmproj-F16.gguf``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from openchoice.llamacpp import LLAMA_COMMIT  # noqa: E402
from openchoice.qev_prompt import PROMPT_VERSION  # noqa: E402

LLAMA_DIR = PROJECT / ".runtime" / "llama.cpp"


def log(msg: str) -> None:
    print(f"[Build-Bison1-Ultra] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT / "models" / "openchoice-v2-ultra-bison1-Q4_K_M")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/work_bison1_ultra"))
    parser.add_argument("--with-vision", action="store_true", help="Also attach official frozen gemma4-31b mmproj-F16.gguf")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args(argv)

    pkg_dir = args.out_dir.resolve()
    work = args.work_dir.resolve()
    quant_bin = LLAMA_DIR / "build-cpu" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        raise FileNotFoundError(f"Missing {quant_bin}; run `bash scripts/build_llamacpp.sh` first.")

    if not (pkg_dir / "manifest.json").is_file():
        t0 = time.monotonic()
        hf_dir = work / "hf"
        work.mkdir(parents=True, exist_ok=True)
        pkg_dir.mkdir(parents=True, exist_ok=True)

        from huggingface_hub import snapshot_download

        log("Downloading baselabs/bison-1 (60.9 GiB BF16, MIT + Apache-2.0)...")
        snapshot_download("baselabs/bison-1", local_dir=str(hf_dir), ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"])

        proc_dir = pkg_dir / "processor"
        proc_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json", "config.json", "generation_config.json"):
            src = hf_dir / fname
            if src.is_file():
                shutil.copy2(src, proc_dir / fname)

        f16_gguf = work / "bison1-f16.gguf"
        log("Converting baselabs/bison-1 -> F16 GGUF via pinned convert_hf_to_gguf.py...")
        subprocess.run([sys.executable, str(LLAMA_DIR / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(f16_gguf), "--outtype", "f16"], check=True)
        shutil.rmtree(hf_dir, ignore_errors=True)

        raw_q4 = work / "bison1-q4km-raw.gguf"
        log(f"Quantizing F16 -> Q4_K_M (Q8_0 token_embd & output, threads={args.threads})...")
        subprocess.run([str(quant_bin), "--output-tensor-type", "q8_0", "--token-embedding-type", "q8_0", str(f16_gguf), str(raw_q4), "Q4_K_M", str(args.threads)], check=True)
        f16_gguf.unlink(missing_ok=True)

        final_gguf = pkg_dir / "bison-1-Q4_K_M.gguf"
        raw_sha = sha256_file(raw_q4)
        log("Grafting gemma4.attention.non_causal_dense=true & gemma4.decision.type=slot (SHA-256 verified)...")
        subprocess.run(
            [
                sys.executable,
                str(PROJECT / "scripts" / "graft_decision_metadata.py"),
                str(raw_q4),
                str(final_gguf),
                "--expect-sha256",
                raw_sha,
                "--type",
                "slot",
                "--non-causal-dense",
                "--receipt",
                str(pkg_dir / "graft_receipt.json"),
            ],
            check=True,
        )
        raw_q4.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

        files = {str(p.relative_to(pkg_dir)): sha256_file(p) for p in sorted(pkg_dir.rglob("*")) if p.is_file() and p.name != "manifest.json"}
        manifest = {
            "schema_version": "openchoice-gguf-v2",
            "quantization": "Q4_K_M",
            "llama_commit": LLAMA_COMMIT,
            "model": final_gguf.name,
            "processor": "processor",
            "base_model": "baselabs/bison-1",
            "base_license": "MIT (Base Labs modifications) + Apache-2.0 (Google Gemma 4 31B IT)",
            "provenance_note": "Local OpenChoice v2 Ultra Q4_K_M GGUF (19.12 GiB) of baselabs/bison-1 with grafted non_causal_dense=true + decision.type=slot.",
            "prompt_format": PROMPT_VERSION,
            "mask_mode": "auto_nc",
            "score_mode": "categorical",
            "symmetry": "fast2",
            "runtime": {
                "n_ctx": 8192,
                "n_ubatch": 4096,
                "n_seq_max": 4,
                "kv_q8": True,
                "gpu_layers": 20,
                "cpu_moe": "off",
            },
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(f"Built verified OpenChoice v2 Ultra ({final_gguf.stat().st_size / 2**30:.2f} GiB) in {round(time.monotonic() - t0, 1)}s!")

    if args.with_vision:
        subprocess.run([sys.executable, str(PROJECT / "scripts" / "attach_vision_projector.py"), str(pkg_dir), "--preset", "gemma4-31b"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
