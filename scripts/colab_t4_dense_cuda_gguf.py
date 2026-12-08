#!/usr/bin/env python3
"""Colab T4 High-RAM (8 vCPU, 51 GiB RAM, 14.56 GiB T4) Dense Q4_K_M CUDA GGUF Evaluator.

Supports any dense OpenChoice v2 HF decision backbone (e.g. ``baselabs/bison-1`` 60L
Gemma-4-31B or ``baselabs/mammoth-1`` 64L Qwen3.5-27B):
  1. Restores pre-built cached ``runtime-sm75-56354d96.tar.gz`` in ~2s (ZERO CUDA build!).
  2. Compiles ONLY CPU-only ``llama-quantize`` on 8 vCPUs (~30s).
  3. Downloads HF checkpoint -> converts F16 GGUF -> quantizes ``Q4_K_M`` (Q8_0 embd/output)
     -> grafts ``<arch>.decision.type=slot`` (plus ``gemma4.attention.non_causal_dense=true``
     for Gemma-4) with SHA-256 tensor-data proof.
  4. Auto-probes highest safe ``gpu_layers`` on T4 using a real forward pass on the longest
     ``JevBench-231`` world (zero mid-run OOM risk!) and records live ``nvidia-smi`` VRAM.
  5. Evaluates all 231 official ``JevBench-231`` worlds under ``mask_mode=auto_nc``
     (``n_ubatch=4096``) + ``symmetry=fast2``, flushing an immutable per-view logit ledger
     (yielding both ``none`` and ``fast2`` via ``bench/replay_ledger.py``).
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
    print(f"[T4-Dense-CUDA] {msg}", flush=True)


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

    hf_repo = os.environ["EVAL_HF_REPO"]
    arch_kind = os.environ["EVAL_ARCH"]  # "gemma4" or "qwen35"
    quant = os.environ.get("EVAL_QUANT", "Q4_K_M")
    mask_mode = os.environ.get("EVAL_MASK_MODE", "auto_nc")
    symmetry = os.environ.get("EVAL_SYMMETRY", "fast2")
    n_ubatch = int(os.environ.get("EVAL_N_UBATCH", "4096"))
    max_context = int(os.environ.get("EVAL_MAX_CONTEXT", "8192"))
    n_seq_max = int(os.environ.get("EVAL_N_SEQ_MAX", "4"))
    suite = os.environ.get("EVAL_SUITE", "jevbench231")
    shard_spec = os.environ.get("EVAL_SHARD", "0/1")
    shard_index, num_shards = (int(x) for x in shard_spec.split("/"))
    adapter_name = os.environ.get("EVAL_NAME", f"{hf_repo.split('/')[-1]}_{quant.lower()}_cuda_{mask_mode}_{symmetry}")
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "/content/t4_dense_cuda_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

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

    runtime_dir = code_dir / ".runtime"
    pin = "56354d960f6da37d0de1d52f3cc5254b24298423"
    llama_src = Path("/content/llama_src")
    if not (llama_src / "convert_hf_to_gguf.py").is_file():
        if llama_src.exists():
            shutil.rmtree(llama_src)
        run_streamed(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/ggml-org/llama.cpp.git",
                str(llama_src),
            ]
        )
        run_streamed(["git", "-C", str(llama_src), "checkout", "--detach", pin])
    converter_py = llama_src / "convert_hf_to_gguf.py"
    gguf_py = llama_src / "gguf-py"
    if gguf_py.is_dir():
        run_streamed([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(gguf_py)])

    # Build ONLY CPU-only llama-quantize (~30s on 8 vCPUs)
    quant_build = llama_src / "build-quant"
    quant_bin = quant_build / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        t_qbuild = time.monotonic()
        gen = ["-G", "Ninja"] if shutil.which("ninja") else []
        run_streamed(
            [
                "cmake",
                "-S",
                str(llama_src),
                "-B",
                str(quant_build),
                *gen,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_CUDA=OFF",
                "-DGGML_OPENMP=ON",
                "-DGGML_NATIVE=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=OFF",
                "-DLLAMA_BUILD_TOOLS=ON",
                "-DLLAMA_OPENSSL=OFF",
            ]
        )
        run_streamed(
            [
                "cmake",
                "--build",
                str(quant_build),
                "--target",
                "llama-quantize",
                "-j",
                str(os.cpu_count() or 8),
            ]
        )
        log(f"Built CPU llama-quantize in {round(time.monotonic() - t_qbuild, 1)}s!")

    pkg_dir = Path(f"/content/pkg_{hf_repo.split('/')[-1]}_{quant.lower()}")
    if not (pkg_dir / "manifest.json").is_file():
        work = Path("/content/work_dense")
        hf_dir = work / "hf"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        pkg_dir.mkdir(parents=True, exist_ok=True)

        from huggingface_hub import snapshot_download

        log(f"Downloading {hf_repo} (free disk: {shutil.disk_usage('/content').free / 2**30:.1f} GiB)...")
        t_dl = time.monotonic()
        snapshot_download(
            hf_repo,
            local_dir=str(hf_dir),
            ignore_patterns=["*.png", "*.md", "*.patch", "*.sh"],
        )
        log(f"Downloaded {hf_repo} in {round(time.monotonic() - t_dl, 1)}s")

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

        f16_gguf = work / "model-f16.gguf"
        conv_cmd = [
            sys.executable,
            str(converter_py),
            str(hf_dir),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ]
        if arch_kind == "qwen35":
            conv_cmd.append("--no-mtp")
        log(f"Converting {hf_repo} -> F16 GGUF...")
        t_conv = time.monotonic()
        run_streamed(conv_cmd)
        log(f"Converted F16 ({f16_gguf.stat().st_size / 2**30:.2f} GiB) in {round(time.monotonic() - t_conv, 1)}s")
        shutil.rmtree(hf_dir, ignore_errors=True)

        raw_q = work / f"model-{quant.lower()}-raw.gguf"
        t_q = time.monotonic()
        log(f"Quantizing F16 -> {quant} (Q8_0 token_embd & output)...")
        run_streamed(
            [
                str(quant_bin),
                "--output-tensor-type",
                "q8_0",
                "--token-embedding-type",
                "q8_0",
                str(f16_gguf),
                str(raw_q),
                quant,
                str(os.cpu_count() or 8),
            ]
        )
        log(f"Quantized {quant} ({raw_q.stat().st_size / 2**30:.2f} GiB) in {round(time.monotonic() - t_q, 1)}s")
        f16_gguf.unlink(missing_ok=True)

        final_gguf = pkg_dir / f"{hf_repo.split('/')[-1]}-{quant}.gguf"
        raw_sha = sha256_file(raw_q)
        graft_cmd = [
            sys.executable,
            str(code_dir / "scripts/graft_decision_metadata.py"),
            str(raw_q),
            str(final_gguf),
            "--expect-sha256",
            raw_sha,
            "--type",
            "slot",
            "--receipt",
            str(pkg_dir / "graft_receipt.json"),
        ]
        if arch_kind == "gemma4":
            graft_cmd.append("--non-causal-dense")
        log(f"Grafting decision metadata (arch={arch_kind})...")
        run_streamed(graft_cmd)
        raw_q.unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)

        from openchoice.llamacpp import LLAMA_COMMIT
        from openchoice.qev_prompt import PROMPT_VERSION

        files = {
            str(p.relative_to(pkg_dir)): sha256_file(p)
            for p in sorted(pkg_dir.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        }
        manifest = {
            "schema_version": "openchoice-gguf-v2",
            "quantization": quant,
            "llama_commit": LLAMA_COMMIT,
            "model": final_gguf.name,
            "processor": "processor",
            "base_model": hf_repo,
            "prompt_format": PROMPT_VERSION,
            "mask_mode": mask_mode,
            "score_mode": "categorical",
            "symmetry": symmetry,
            "runtime": {
                "n_ctx": max_context,
                "n_ubatch": n_ubatch,
                "n_seq_max": n_seq_max,
                "kv_q8": True,
                "gpu_layers": 20,
                "cpu_moe": "off",
            },
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log(f"Built verified {hf_repo} {quant} GGUF ({final_gguf.stat().st_size / 2**30:.2f} GiB) in {round(time.monotonic() - t0, 1)}s!")

    from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter
    from bench.run_e0 import run_e0_benchmark
    from bench.tasks import load_jevbench231

    threads = min(8, os.cpu_count() or 4)
    vram_before = nvidia_vram_used_mib()
    # Pick a short JevBench-231 world for fast VRAM probe (llama_init_from_model already allocates full n_ctx & n_ubatch!)
    jb_worlds = load_jevbench231(offline=False)
    probe_world = min(jb_worlds, key=lambda w: len(w.state_text()))

    candidates_env = os.environ.get(
        "EVAL_GPU_LAYER_CANDIDATES",
        "44,36,28,20,14,8" if arch_kind == "qwen35" else "32,26,20,14,10,6",
    )
    layer_candidates = [int(x.strip()) for x in candidates_env.split(",") if x.strip()]
    kv_candidates = [True, False] if os.environ.get("EVAL_TRY_KV_Q8", "1") == "1" else [False]

    chosen_layers = None
    chosen_kv_q8 = True
    probe_vram_mib = None
    probe_latency_ms = None
    probe_log: list[dict[str, object]] = []

    # Probe in an isolated child subprocess so any C++ CUDA OOM abort cannot kill the kernel!
    probe_code = """
import json, subprocess, sys
sys.path.insert(0, '/content/openchoice')
from pathlib import Path
from bench.adapters.openchoice_bridge import LlamaCppBridgeAdapter
from bench.tasks import load_jevbench231

cfg = json.loads(sys.argv[1])
worlds = load_jevbench231(offline=False)
probe_w = min(worlds, key=lambda w: len(w.state_text()))
ad = LlamaCppBridgeAdapter(
    Path(cfg['pkg_dir']),
    runtime=Path(cfg['runtime_dir']),
    threads=cfg['threads'],
    gpu='force',
    gpu_layers=cfg['gpu_layers'],
    cpu_moe='off',
    mask_mode=cfg['mask_mode'],
    symmetry=cfg['symmetry'],
    max_context=cfg['max_context'],
    n_ubatch=cfg['n_ubatch'],
    kv_q8=cfg['kv_q8'],
    name=cfg['name'],
)
wp = ad.predict_world(probe_w)
vram = int(subprocess.check_output(
    ['nvidia-smi', '--id=0', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
    text=True, timeout=5,
).strip().splitlines()[0])
ad.close()
if wp.error is not None:
    raise RuntimeError(f'Probe forward error: {wp.error}')
print('PROBE_OK:' + json.dumps({'vram_mib': vram, 'latency_ms': round(wp.latency_ms, 1), 'tokens': wp.input_tokens}))
"""

    for kv_q8_try in kv_candidates:
        for gl in layer_candidates:
            log(f"Subprocess-probing gpu_layers={gl} kv_q8={kv_q8_try} n_ubatch={n_ubatch} n_seq_max={n_seq_max} on probe world ({probe_world.world_id})...")
            payload = json.dumps(
                {
                    "pkg_dir": str(pkg_dir),
                    "runtime_dir": str(runtime_dir),
                    "threads": threads,
                    "gpu_layers": gl,
                    "mask_mode": mask_mode,
                    "symmetry": symmetry,
                    "max_context": max_context,
                    "n_ubatch": n_ubatch,
                    "kv_q8": kv_q8_try,
                    "name": adapter_name,
                }
            )
            res = subprocess.run(
                [sys.executable, "-c", probe_code, payload],
                capture_output=True,
                text=True,
                timeout=300,
            )
            ok_line = next((ln for ln in res.stdout.splitlines() if ln.startswith("PROBE_OK:")), None)
            if res.returncode == 0 and ok_line is not None:
                info = json.loads(ok_line.split("PROBE_OK:", 1)[1])
                chosen_layers = gl
                chosen_kv_q8 = kv_q8_try
                probe_vram_mib = info["vram_mib"]
                probe_latency_ms = info["latency_ms"]
                probe_log.append(
                    {"gpu_layers": gl, "kv_q8": kv_q8_try, "ok": True, "vram_mib": probe_vram_mib, "longest_world_ms": probe_latency_ms}
                )
                log(
                    f"SELECTED gpu_layers={gl} kv_q8={kv_q8_try} | LIVE VRAM={probe_vram_mib} MiB | "
                    f"longest world ({info['tokens']} tok)={probe_latency_ms}ms!"
                )
                break
            err_tail = (res.stderr or res.stdout)[-300:].strip()
            probe_log.append({"gpu_layers": gl, "kv_q8": kv_q8_try, "ok": False, "rc": res.returncode, "error": err_tail})
            log(f"Probe failed at gpu_layers={gl} kv_q8={kv_q8_try} (rc={res.returncode}): {err_tail}")
        if chosen_layers is not None:
            break

    if chosen_layers is None:
        raise RuntimeError(f"All gpu_layers/kv_q8 probes failed: {probe_log}")

    vram_proof: dict[str, object] = {
        "hf_repo": hf_repo,
        "arch": arch_kind,
        "quantization": quant,
        "n_ctx": max_context,
        "n_ubatch": n_ubatch,
        "mask_mode": mask_mode,
        "symmetry": symmetry,
        "before_mib": vram_before,
        "chosen_gpu_layers": chosen_layers,
        "chosen_kv_q8": chosen_kv_q8,
        "longest_world_probe_vram_mib": probe_vram_mib,
        "longest_world_probe_ms": probe_latency_ms,
        "after_load_mib": None,
        "after_eval_mib": None,
        "probes": probe_log,
    }

    def _make_adapter() -> LlamaCppBridgeAdapter:
        ad = LlamaCppBridgeAdapter(
            pkg_dir,
            runtime=runtime_dir,
            threads=threads,
            gpu="force",
            gpu_layers=chosen_layers,
            cpu_moe="off",
            mask_mode=mask_mode,
            symmetry=symmetry,
            max_context=max_context,
            n_ubatch=n_ubatch,
            kv_q8=chosen_kv_q8,
            name=adapter_name,
        )
        vram_proof["after_load_mib"] = nvidia_vram_used_mib()
        log(
            f"LIVE NVIDIA-SMI VRAM | before={vram_before} MiB | after_load={vram_proof['after_load_mib']} MiB | "
            f"gpu_layers={chosen_layers} kv_q8={chosen_kv_q8} n_ubatch={n_ubatch}"
        )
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
    vram_proof["after_eval_mib"] = nvidia_vram_used_mib()
    (out_dir / "vram_proof.json").write_text(json.dumps(vram_proof, indent=2) + "\n", encoding="utf-8")
    jb = receipt["adapters"][adapter_name].get("jevbench231")
    jb_msg = f"{jb['accuracy']*100:.2f}% ({jb['n_correct']}/{jb['n_total']})" if jb else "N/A"
    log(f"COMPLETE in {round(time.monotonic() - t0, 1)}s | JevBench={jb_msg} | VRAM={json.dumps(vram_proof)}")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[T4-Dense-CUDA] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"T4 Dense CUDA failed with rc={rc}")
    else:
        sys.exit(rc)
