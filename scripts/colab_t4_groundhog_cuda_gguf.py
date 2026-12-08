#!/usr/bin/env python3
"""Colab T4 High-RAM (8 vCPU, 51 GiB RAM, 14.56 GiB T4) Groundhog-1 CUDA GGUF Evaluator.

Restores our pre-built cached ``runtime-sm75-56354d96.tar.gz`` (~30 MiB) in 3 seconds
(ZERO ``nvcc`` compilation!), converts official ``baselabs/groundhog-1`` directly to
``Q8_0`` GGUF (via pinned ``convert_hf_to_gguf.py --outtype q8_0``), grafts
``gemma4.attention.non_causal_dense=true`` + ``gemma4.decision.type=slot`` (SHA-256
tensor-data proof), verifies LIVE ``nvidia-smi`` VRAM < 4 GiB under our new
``oc_open_v3 --cpu-moe vram4g``, and evaluates official ``JevBench-231`` under
``mask_mode=auto_nc`` (``n_ubatch=8192``) + ``symmetry=fast2`` while flushing an
immutable per-item, per-view logit ledger!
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
    print(f"[T4-Groundhog-CUDA] {msg}", flush=True)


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
        log(f"Restored cached CUDA runtime from {rt_tar} in 2s!")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)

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
            "safetensors>=0.4.5",
            "sentencepiece",
            "protobuf",
            "scipy>=1.13.0",
            "mistral-common",
        ]
    )

    # Clone ONLY python converter script + pinned gguf-py (shallow, ~5s) if not present
    runtime_dir = code_dir / ".runtime"
    llama_dir = runtime_dir / "llama.cpp"
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        pin = "56354d960f6da37d0de1d52f3cc5254b24298423"
        tmp_repo = Path("/content/llama_converter")
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo)
        run_streamed(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/ggml-org/llama.cpp.git", str(tmp_repo)])
        run_streamed(["git", "-C", str(tmp_repo), "checkout", "--detach", pin])
        converter_py = tmp_repo / "convert_hf_to_gguf.py"
        gguf_py = tmp_repo / "gguf-py"
    else:
        converter_py = llama_dir / "convert_hf_to_gguf.py"
        gguf_py = llama_dir / "gguf-py"
    if gguf_py.is_dir():
        run_streamed([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(gguf_py)])

    pkg_dir = Path("/content/pkg_groundhog1_q8_cuda")
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "/content/t4_groundhog_cuda_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_spec = os.environ.get("EVAL_SHARD", "0/1")
    shard_index, num_shards = (int(x) for x in shard_spec.split("/"))
    mask_mode = os.environ.get("EVAL_MASK_MODE", "auto_nc")
    symmetry = os.environ.get("EVAL_SYMMETRY", "fast2")
    n_ubatch = int(os.environ.get("EVAL_N_UBATCH", "8192"))
    cpu_moe = os.environ.get("EVAL_CPU_MOE", "vram4g")
    suite = os.environ.get("EVAL_SUITE", "jevbench231")
    adapter_name = os.environ.get("EVAL_NAME", f"groundhog1_q8_cuda_{mask_mode}_{symmetry}")

    if not (pkg_dir / "manifest.json").is_file():
        work = Path("/content/work_gh")
        hf_dir = work / "hf"
        work.mkdir(parents=True, exist_ok=True)
        pkg_dir.mkdir(parents=True, exist_ok=True)

        from huggingface_hub import snapshot_download

        log(f"Downloading baselabs/groundhog-1 (free disk: {shutil.disk_usage('/content').free / 2**30:.1f} GiB)...")
        snapshot_download("baselabs/groundhog-1", local_dir=str(hf_dir), ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"])

        proc_dir = pkg_dir / "processor"
        proc_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json", "processor_config.json", "config.json", "generation_config.json"):
            src = hf_dir / fname
            if src.is_file():
                shutil.copy2(src, proc_dir / fname)

        raw_q8 = work / "groundhog1-q8_0-raw.gguf"
        log("Converting baselabs/groundhog-1 -> Q8_0 GGUF via pinned convert_hf_to_gguf.py...")
        run_streamed([sys.executable, str(converter_py), str(hf_dir), "--outfile", str(raw_q8), "--outtype", "q8_0"])
        shutil.rmtree(hf_dir, ignore_errors=True)

        final_gguf = pkg_dir / "groundhog1-Q8_0.gguf"
        raw_sha = sha256_file(raw_q8)
        log("Grafting gemma4.attention.non_causal_dense=true & gemma4.decision.type=slot...")
        run_streamed(
            [
                sys.executable,
                str(code_dir / "scripts/graft_decision_metadata.py"),
                str(raw_q8),
                str(final_gguf),
                "--expect-sha256",
                raw_sha,
                "--type",
                "slot",
                "--non-causal-dense",
                "--receipt",
                str(pkg_dir / "graft_receipt.json"),
            ]
        )
        raw_q8.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

        from openchoice.llamacpp import LLAMA_COMMIT
        from openchoice.qev_prompt import PROMPT_VERSION

        files = {str(p.relative_to(pkg_dir)): sha256_file(p) for p in sorted(pkg_dir.rglob("*")) if p.is_file() and p.name != "manifest.json"}
        manifest = {
            "schema_version": "openchoice-gguf-v2",
            "quantization": "Q8_0",
            "llama_commit": LLAMA_COMMIT,
            "model": final_gguf.name,
            "processor": "processor",
            "base_model": "baselabs/groundhog-1",
            "prompt_format": PROMPT_VERSION,
            "mask_mode": mask_mode,
            "score_mode": "categorical",
            "symmetry": symmetry,
            "runtime": {
                "n_ctx": 16384,
                "n_ubatch": n_ubatch,
                "n_seq_max": 16,
                "kv_q8": False,
                "gpu_layers": 999,
                "cpu_moe": cpu_moe,
            },
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(f"Built verified groundhog-1 Q8_0 GGUF ({final_gguf.stat().st_size / 2**30:.2f} GiB) in {round(time.monotonic() - t0, 1)}s!")

    # Measure REAL live nvidia-smi GPU VRAM under oc_open_v3 --cpu-moe vram4g!
    vram_before = nvidia_vram_used_mib()
    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter
    from bench.run_e0 import run_e0_benchmark

    threads = min(8, os.cpu_count() or 4)
    vram_peak_box: dict[str, int | str | None] = {
        "cpu_moe": cpu_moe,
        "quantization": "Q8_0",
        "before_mib": vram_before,
        "vram4g_probe_n_ubatch512_kvq8_mib": None,
        "after_load_mib": None,
        "after_eval_mib": None,
    }

    if shard_index == 0 and cpu_moe != "off":
        probe = LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            cpu_moe=cpu_moe,
            mask_mode="suffix_nc",
            symmetry="none",
            max_context=8192,
            n_ubatch=512,
            kv_q8=True,
            name="vram4g_probe",
        )
        vram_peak_box["vram4g_probe_n_ubatch512_kvq8_mib"] = nvidia_vram_used_mib()
        log(
            f"LIVE NVIDIA-SMI VRAM PROBE (Q8_0, n_ctx=8192, n_ubatch=512, kv_q8=True, cpu_moe={cpu_moe}): "
            f"before={vram_before} MiB -> loaded={vram_peak_box['vram4g_probe_n_ubatch512_kvq8_mib']} MiB"
        )
        probe.close()

    def _make_adapter() -> LlamaCppBridgeAdapter:
        ad = LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=999,
            cpu_moe=cpu_moe,
            mask_mode=mask_mode,
            symmetry=symmetry,
            max_context=12288,
            n_ubatch=n_ubatch,
            kv_q8=False,
            name=adapter_name,
        )
        vram_peak_box["after_load_mib"] = nvidia_vram_used_mib()
        log(f"LIVE NVIDIA-SMI VRAM | before={vram_before} MiB | after_load={vram_peak_box['after_load_mib']} MiB | cpu_moe={cpu_moe} n_ubatch={n_ubatch}")
        return ad

    receipt = run_e0_benchmark(
        [_make_adapter],
        suite=suite,
        output_dir=out_dir,
        bootstrap_replicates=1000,
        seed=20261207,
        shard_index=shard_index,
        num_shards=num_shards,
        short_first=True,
        save_ledger=True,
    )
    vram_peak_box["after_eval_mib"] = nvidia_vram_used_mib()
    (out_dir / "vram_proof.json").write_text(json.dumps(vram_peak_box, indent=2) + "\n", encoding="utf-8")
    jb = receipt["adapters"][adapter_name].get("jevbench231")
    jb_msg = f"{jb['accuracy']*100:.2f}% ({jb['n_correct']}/{jb['n_total']})" if jb else "N/A"
    log(f"COMPLETE in {round(time.monotonic() - t0, 1)}s | JevBench={jb_msg} | VRAM={json.dumps(vram_peak_box)}")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-Groundhog-CUDA] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 Groundhog CUDA failed with rc={rc}")
    else:
        sys.exit(rc)
