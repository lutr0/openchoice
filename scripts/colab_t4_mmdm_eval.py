#!/usr/bin/env python3
"""Colab T4 High-RAM sharded MMDM (mmdm-v2) evaluator for published OpenChoice v2 HF packages.

Uses cached ``runtime-sm75-56354d96.tar.gz`` (2s restore, zero CUDA build), downloads a
published OpenChoice v2 HF package verbatim (SHA-256 verified by LlamaCppEngine), probes
the highest safe ``gpu_layers`` in an isolated child subprocess, launches an in-VM loopback
``openchoice.server``, and runs official ``mmdm-eval`` on a balanced shard of ``mmdm.jsonl``.

Environment variables:
  EVAL_HF_REPO        Hugging Face repo ID (e.g. Lutr0/OpenChoice-v2-Compact-9B-GGUF)
  EVAL_HF_REV         Pinned Hugging Face commit SHA
  EVAL_SHARD          Shard spec ``i/N`` (default ``0/1``)
  EVAL_CONTEXT_LIMIT  MMDM context limit (default ``32768``)
  EVAL_OVERHEAD       MMDM service overhead (default ``1536``)
  EVAL_OPTION_CAP     MMDM option cap (default ``255``)
  EVAL_N_UBATCH       llama.cpp n_ubatch (default ``2048``)
  EVAL_MASK_MODE      auto_nc | suffix_nc | block_nc | causal (default ``auto_nc``)
  EVAL_SYMMETRY       none | fast2 (default ``none``)
  EVAL_CPU_MOE        off | exps | vram4g (default ``off``)
  EVAL_GPU_LAYERS     auto or integer (default ``auto``)
  EVAL_KV_Q8          1 | 0 (default ``1``)
  EVAL_LIMIT          Optional integer cap for quick smoke checks
  EVAL_OUT_DIR        Output directory (default ``/content/mmdm_out``)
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
import threading
import time
import urllib.request


MMDM_REPO = "shenjunhao/mmdm"
MMDM_REV = "1551e88c3b5290d6c5d3fb4c01b0ec00c57cfe7e"
MMDM_SHA256 = "70fb1ba6a61406bbb25b3125e63c21f3e1fc2ac0dce5b57525ff1cbc0c61d2ed"


def log(msg: str) -> None:
    print(f"[MMDM-T4] {msg}", flush=True)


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


def nvidia_gpu_info() -> tuple[int | None, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
        return int(parts[0]), parts[1]
    except Exception:
        return None, ""


def probe_gpu_layers(
    code_dir: Path,
    pkg_dir: Path,
    *,
    candidates: list[int],
    max_context: int,
    n_ubatch: int,
    kv_q8: bool,
    cpu_moe: str,
    mask_mode: str,
    symmetry: str,
    threads: int,
    max_safe_vram_mib: int,
) -> tuple[int, int]:
    """Probe candidate gpu_layers in isolated child subprocesses (OOM-safe)."""
    probe_code = """
import json, subprocess, sys
sys.path.insert(0, sys.argv[1])
from openchoice.llamacpp import LlamaCppEngine
from openchoice.inference import Decision

pkg = sys.argv[2]
cfg = json.loads(sys.argv[3])
eng = LlamaCppEngine(
    pkg,
    threads=cfg["threads"],
    gpu="force",
    max_context=cfg["max_context"],
    n_ubatch=cfg["n_ubatch"],
    kv_q8=cfg["kv_q8"],
    gpu_layers=cfg["gpu_layers"],
    cpu_moe=cfg["cpu_moe"],
    mask_mode=cfg["mask_mode"],
    symmetry=cfg["symmetry"],
)
try:
    pred = eng.predict(eng.default_model, "Test state: invoice #1042 paid in full.", [Decision("Was it paid?", ("yes", "no"), "choice")])
    vram = int(subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()[0])
    print("PROBE_OK:" + json.dumps({"vram_mib": vram, "model": eng.default_model}), flush=True)
finally:
    eng.close()
"""
    for layers in candidates:
        cfg = {
            "threads": threads,
            "max_context": max_context,
            "n_ubatch": n_ubatch,
            "kv_q8": kv_q8,
            "gpu_layers": layers,
            "cpu_moe": cpu_moe,
            "mask_mode": mask_mode,
            "symmetry": symmetry,
        }
        log(f"Probing gpu_layers={layers} (n_ctx={max_context}, n_ubatch={n_ubatch}, kv_q8={kv_q8}, cpu_moe={cpu_moe})...")
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(code_dir), str(pkg_dir), json.dumps(cfg)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if line.startswith("PROBE_OK:"):
                    info = json.loads(line.split("PROBE_OK:", 1)[1])
                    vram = int(info["vram_mib"])
                    log(f"  SUCCESS gpu_layers={layers} -> VRAM={vram} MiB (limit {max_safe_vram_mib} MiB, model={info['model']})")
                    if vram <= max_safe_vram_mib:
                        return layers, vram
                    log(f"  VRAM {vram} MiB exceeds safety ceiling {max_safe_vram_mib} MiB; trying lower gpu_layers...")
        else:
            tail = (res.stderr or res.stdout)[-300:].replace("\n", " ")
            log(f"  FAILED gpu_layers={layers} (rc={res.returncode}): {tail}")
    raise RuntimeError(f"All gpu_layers candidates failed: {candidates}")


def main() -> int:
    t0 = time.monotonic()
    code_dir = Path("/content/openchoice")
    mmdm_dir = Path("/content/mmdm")
    src_tar = Path("/content/openchoice-src.tar.gz")
    rt_tar = Path("/content/runtime-sm75-56354d96.tar.gz")
    mmdm_tar = Path("/content/mmdm-src.tar.gz")

    if src_tar.is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_tar) as tf:
            tf.extractall(code_dir, filter="data")
    total_vram_mib, compute_cap = nvidia_gpu_info()
    max_safe_vram_mib = (total_vram_mib - 1500) if total_vram_mib else 13600
    log(f"Detected GPU: total_vram={total_vram_mib} MiB, compute_cap={compute_cap!r}, safe_ceiling={max_safe_vram_mib} MiB")
    if compute_cap == "7.5" and rt_tar.is_file():
        with tarfile.open(rt_tar) as tf:
            tf.extractall(code_dir, filter="data")
        log(f"Restored cached sm_75 CUDA runtime from {rt_tar}")
    elif not (code_dir / ".runtime" / "llamacpp-bridge-cuda.so").is_file():
        arch_digits = compute_cap.replace(".", "") if compute_cap else "75"
        env = dict(os.environ, CUDA_ONLY="1", BRIDGE_ONLY="1", FAST_CUDA="1", CUDA_ARCH=arch_digits)
        log(f"Building CUDA bridge for sm_{arch_digits}...")
        proc = subprocess.run(["bash", "scripts/build_llamacpp.sh", "cuda"], cwd=str(code_dir), env=env, check=True)
        _ = proc
    if mmdm_tar.is_file():
        mmdm_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(mmdm_tar) as tf:
            tf.extractall(mmdm_dir, filter="data")
        log(f"Extracted patched mmdm harness to {mmdm_dir}")

    os.chdir(code_dir)
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))

    hf_repo = os.environ["EVAL_HF_REPO"]
    hf_rev = os.environ["EVAL_HF_REV"]
    shard_spec = os.environ.get("EVAL_SHARD", "0/1")
    shard_idx, num_shards = (int(x) for x in shard_spec.split("/"))
    context_limit = int(os.environ.get("EVAL_CONTEXT_LIMIT", "32768"))
    service_overhead = int(os.environ.get("EVAL_OVERHEAD", "1536"))
    option_cap = int(os.environ.get("EVAL_OPTION_CAP", "255"))
    n_ubatch = int(os.environ.get("EVAL_N_UBATCH", "2048"))
    mask_mode = os.environ.get("EVAL_MASK_MODE", "auto_nc")
    symmetry = os.environ.get("EVAL_SYMMETRY", "none")
    cpu_moe = os.environ.get("EVAL_CPU_MOE", "off")
    gpu_layers_env = os.environ.get("EVAL_GPU_LAYERS", "auto")
    kv_q8 = os.environ.get("EVAL_KV_Q8", "1") not in ("0", "false", "False")
    limit_env = os.environ.get("EVAL_LIMIT", "").strip()
    limit = int(limit_env) if limit_env else None
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "/content/mmdm_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    run_streamed(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "huggingface_hub>=0.28.0",
            "tokenizers>=0.21.0",
            "transformers>=5.17.0",
            "fastapi>=0.115.0",
            "uvicorn>=0.32.0",
            "jinja2>=3.1.0",
            "numpy>=2.0.0",
        ]
    )
    run_streamed([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(mmdm_dir)])

    from huggingface_hub import hf_hub_download, snapshot_download

    pkg_dir = Path("/content/pkg")
    if not (pkg_dir / "manifest.json").is_file():
        t_dl = time.monotonic()
        log(f"Downloading {hf_repo} @ {hf_rev}...")
        snapshot_download(
            repo_id=hf_repo,
            revision=hf_rev,
            local_dir=str(pkg_dir),
        )
        log(f"Downloaded {hf_repo} in {round(time.monotonic() - t_dl, 1)}s")

    data_dir = Path("/content/mmdm_data")
    mmdm_jsonl = Path(
        hf_hub_download(
            repo_id=MMDM_REPO,
            filename="mmdm.jsonl",
            repo_type="dataset",
            revision=MMDM_REV,
            local_dir=str(data_dir),
        )
    )
    actual_sha = sha256_file(mmdm_jsonl)
    if actual_sha != MMDM_SHA256:
        raise RuntimeError(f"MMDM dataset SHA mismatch: {actual_sha} != {MMDM_SHA256}")

    # Balanced longest-first sharding across N workers (split strictly on \n, NOT str.splitlines() which breaks on U+2028/U+2029!)
    with mmdm_jsonl.open("r", encoding="utf-8", newline="\n") as fh:
        all_lines = [line.rstrip("\r\n") for line in fh if line.strip()]
    indexed = [(len(line), json.loads(line)["id"], line) for line in all_lines]
    indexed.sort(key=lambda item: (-item[0], str(item[1])))
    shard_lines = [item[2] for pos, item in enumerate(indexed) if pos % num_shards == shard_idx]
    # Run shorter rows first (identical shard set, instant throughput visibility & warmup)
    shard_lines.reverse()
    if limit is not None:
        shard_lines = shard_lines[:limit]
    # Clean any stale state / orphan server from a restarted kernel
    subprocess.run(["pkill", "-9", "-f", "uvicorn.run"], check=False)
    subprocess.run(["fuser", "-k", "8768/tcp"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    eval_out_pre = out_dir / "mmdm_run"
    if eval_out_pre.exists():
        shutil.rmtree(eval_out_pre)
    shard_file = out_dir / f"shard_{shard_idx}_of_{num_shards}.jsonl"
    shard_file.write_text("\n".join(shard_lines) + "\n", encoding="utf-8")
    log(f"Prepared shard {shard_idx}/{num_shards}: {len(shard_lines)} rows (of {len(all_lines)} total)")

    threads = min(8, os.cpu_count() or 4)
    if gpu_layers_env == "auto":
        if cpu_moe != "off":
            cands = [999]
        else:
            cands = [999, 24, 20, 18, 16, 14, 12]
        chosen_layers, probe_vram = probe_gpu_layers(
            code_dir,
            pkg_dir,
            candidates=cands,
            max_context=context_limit,
            n_ubatch=n_ubatch,
            kv_q8=kv_q8,
            cpu_moe=cpu_moe,
            mask_mode=mask_mode,
            symmetry=symmetry,
            threads=threads,
            max_safe_vram_mib=max_safe_vram_mib,
        )
    else:
        chosen_layers = int(gpu_layers_env)
        _, probe_vram = probe_gpu_layers(
            code_dir,
            pkg_dir,
            candidates=[chosen_layers],
            max_context=context_limit,
            n_ubatch=n_ubatch,
            kv_q8=kv_q8,
            cpu_moe=cpu_moe,
            mask_mode=mask_mode,
            symmetry=symmetry,
            threads=threads,
            max_safe_vram_mib=max_safe_vram_mib,
        )

    # Launch local loopback openchoice.server (with n_ubatch passed via env-backed launcher)
    port = 8768
    srv_script = f"""
import sys, uvicorn
sys.path.insert(0, {str(code_dir)!r})
from openchoice.llamacpp import LlamaCppEngine
from openchoice.server import create_app

eng = LlamaCppEngine(
    {str(pkg_dir)!r},
    threads={threads},
    gpu="force",
    max_context={context_limit},
    n_ubatch={n_ubatch},
    kv_q8={kv_q8!r},
    gpu_layers={chosen_layers},
    cpu_moe={cpu_moe!r},
    mask_mode={mask_mode!r},
    symmetry={symmetry!r},
)
app = create_app(engine=eng)
uvicorn.run(app, host="127.0.0.1", port={port}, workers=1, log_level="warning")
"""
    srv_log = (out_dir / "server.log").open("w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-c", srv_script], stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if srv.poll() is not None:
                raise RuntimeError(f"Server exited early (rc={srv.returncode}); check {out_dir / 'server.log'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Server did not become healthy within 120s")

        models_info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read())
        model_name = models_info["models"][0]["name"]
        log(f"Server ready: model={model_name}, gpu_layers={chosen_layers}, vram_mib={nvidia_vram_used_mib()}")

        eval_out = out_dir / "mmdm_run"
        stop_mon = threading.Event()

        def progress_monitor() -> None:
            t_eval = time.monotonic()
            last_p = -1
            preds_path = eval_out / "predictions.jsonl"
            status_path = eval_out / "status.json"
            while not stop_mon.wait(30):
                try:
                    proc_n = 0
                    valid_n = 0
                    plan_n = len(shard_lines)
                    if preds_path.is_file():
                        with preds_path.open("r", encoding="utf-8") as fh:
                            for line in fh:
                                if line.strip():
                                    proc_n += 1
                                    if '"ok": true' in line or '"ok":true' in line:
                                        valid_n += 1
                    elif status_path.is_file():
                        st = json.loads(status_path.read_text(encoding="utf-8"))
                        proc_n = int(st.get("processed", 0))
                        valid_n = int(st.get("valid", 0))
                    if proc_n != last_p:
                        last_p = proc_n
                        elapsed_m = max(0.01, (time.monotonic() - t_eval) / 60.0)
                        rate = proc_n / elapsed_m
                        eta = (plan_n - proc_n) / rate if rate > 0 else 0.0
                        log(
                            f"progress {proc_n}/{plan_n} (valid={valid_n}, "
                            f"{rate:.1f} rows/min, ETA={eta:.1f} min, vram={nvidia_vram_used_mib()} MiB)"
                        )
                except Exception:
                    pass

        mon = threading.Thread(target=progress_monitor, daemon=True)
        mon.start()
        try:
            run_streamed(
                [
                    sys.executable,
                    "-m",
                    "mmdm_eval",
                    "--provider",
                    "custom",
                    "--endpoint",
                    f"http://127.0.0.1:{port}/v1/systemone",
                    "--model",
                    model_name,
                    "--expected-model",
                    model_name,
                    "--tokenizer",
                    str(pkg_dir / "processor" / "tokenizer.json"),
                    "--tokenizer-role",
                    "provider",
                    "--context-limit",
                    str(context_limit),
                    "--service-overhead",
                    str(service_overhead),
                    "--option-cap",
                    str(option_cap),
                    "--concurrency",
                    "1",
                    "--input",
                    str(shard_file),
                    "--output",
                    str(eval_out),
                ]
            )
        finally:
            stop_mon.set()
            mon.join(timeout=5)

        meta = {
            "hf_repo": hf_repo,
            "hf_rev": hf_rev,
            "model_name": model_name,
            "shard": shard_spec,
            "n_rows": len(shard_lines),
            "context_limit": context_limit,
            "service_overhead": service_overhead,
            "option_cap": option_cap,
            "n_ubatch": n_ubatch,
            "mask_mode": mask_mode,
            "symmetry": symmetry,
            "cpu_moe": cpu_moe,
            "kv_q8": kv_q8,
            "chosen_gpu_layers": chosen_layers,
            "probe_vram_mib": probe_vram,
            "elapsed_s": round(time.monotonic() - t0, 1),
        }
        (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        log(f"DONE shard {shard_spec} in {meta['elapsed_s']}s! Summary: {eval_out / 'summary.json'}")
        return 0
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        srv_log.close()


if __name__ == "__main__":
    raise SystemExit(main())
