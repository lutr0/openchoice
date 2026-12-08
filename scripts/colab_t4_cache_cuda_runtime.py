#!/usr/bin/env python3
"""Build & package cached CUDA-only sm_75 llama.cpp runtime tarball ONCE on Colab T4 high-mem.

Produces ``/content/runtime-sm75-56354d96.tar.gz`` (~30 MiB) containing
``llamacpp-bridge-cuda.so``, ``llama.cpp/build-cuda/bin/lib*.so*``, and ``build.json``,
so any future Colab T4 worker restores CUDA GGUF inference in ~3 seconds instead of 40 min!
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def log(msg: str) -> None:
    print(f"[Cache-CUDA-Runtime] {msg}", flush=True)


def run_streamed(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    log(f"RUN: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def main() -> int:
    t0 = time.monotonic()
    code_dir = Path("/content/openchoice")
    tarball = Path("/content/openchoice-src.tar.gz")
    if tarball.is_file():
        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tarball) as tf:
            tf.extractall(code_dir, filter="data")
    os.chdir(code_dir)

    # Install ninja for parallel CMake CUDA builds!
    run_streamed(["apt-get", "-qq", "update"])
    run_streamed(["apt-get", "-qq", "install", "-y", "ninja-build"])

    runtime_dir = code_dir / ".runtime"
    jobs = str(os.cpu_count() or 4)
    log(f"Building CUDA_ONLY=1 BRIDGE_ONLY=1 FAST_CUDA=1 CUDA_ARCH=75 with {jobs} parallel jobs...")
    env = {
        **os.environ,
        "USE_SYSTEM_TOOLS": "1",
        "CUDA_ONLY": "1",
        "BRIDGE_ONLY": "1",
        "FAST_CUDA": "1",
        "CUDA_ARCH": "75",
        "BUILD_JOBS": jobs,
    }
    run_streamed(["bash", str(code_dir / "scripts/build_llamacpp.sh"), "cuda", str(runtime_dir)], env=env)

    # Package ONLY the runtime shared libraries + build.json preserving exact $ORIGIN layout!
    out_tar = Path("/content/runtime-sm75-56354d96.tar.gz")
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(runtime_dir / "build.json", arcname=".runtime/build.json")
        tf.add(runtime_dir / "llamacpp-bridge-cuda.so", arcname=".runtime/llamacpp-bridge-cuda.so")
        bin_dir = runtime_dir / "llama.cpp/build-cuda/bin"
        for p in sorted(bin_dir.glob("lib*.so*")):
            tf.add(p, arcname=f".runtime/llama.cpp/build-cuda/bin/{p.name}")
    log(f"Packaged {out_tar} ({out_tar.stat().st_size / 2**20:.1f} MiB) in {round(time.monotonic() - t0, 1)}s!")
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[Cache-CUDA-Runtime] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"Cache CUDA build failed with rc={rc}")
    else:
        sys.exit(rc)
