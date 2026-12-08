#!/usr/bin/env python3
"""Self-contained live Gate E0 runner for Google Colab GPU sessions.

Runs the OpenChoice v2 Gate E0 bake-off across:
  - baselabs/elephant-1 (9B Compact: block_nc, suffix_nc, causal, suffix_nc+fast2)
  - baselabs/groundhog-1 (26B-A4B Pro, when VRAM >= 58 GiB: block_nc, suffix_nc, suffix_nc+fast2)
  - lutr0/OpenChoice-9B v0.2.0 control (Qwen/Qwen3.5-9B + lutr0/OpenChoice-9B adapter)

Evaluates on the full AA Decision Index v2.1 6-axis replica + official SHA-256
verified JevBench-231 (`bb05a33`), and writes `/content/e0_out/e0_receipt.json`
and `/content/e0_out/e0_report.md`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def log(msg: str) -> None:
    print(f"[GateE0-Colab] {msg}", flush=True)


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
    # Keep Colab's CUDA torch intact; install/upgrade HF + PEFT stack supporting Gemma-4 & Qwen3.5.
    pkgs = [
        "transformers>=5.22.0",
        "peft>=0.15.0",
        "accelerate>=1.5.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.28.0",
        "sentencepiece",
        "protobuf",
        "scipy>=1.13.0",
    ]
    log(f"Installing/upgrading dependencies: {', '.join(pkgs)}")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs],
        check=True,
    )


def probe_env() -> dict:
    import torch
    import transformers

    vram_gib = 0.0
    gpu_name = "none"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gib = round(props.total_memory / (1024**3), 2)
    ram_gib = 0.0
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / (1024**2), 2)
                break
    disk_gib = round(shutil.disk_usage("/content").free / (1024**3), 2)
    info = {
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "ram_gib": ram_gib,
        "disk_free_gib": disk_gib,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    log(f"Hardware/Env: {json.dumps(info)}")
    return info


def verify_block_sequence_mask_math() -> None:
    """Verify transformers create_causal_mask matches OpenChoice block_nc & suffix_nc truth tables."""
    import torch
    from transformers import masking_utils as mu
    from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

    from decision_training.masks import build_block_nc_mask, build_suffix_nc_mask, make_block_ids

    cfg = Qwen2Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=4)
    cfg._attn_implementation = "sdpa"
    P, N = 4, 8
    emb = torch.zeros((1, N, 64), dtype=torch.float32)
    attn = torch.ones((1, N), dtype=torch.long)

    for mode, expected_fn in (("block_nc", build_block_nc_mask), ("suffix_nc", build_suffix_nc_mask)):
        b_ids = make_block_ids(P, N, mode=mode, device="cpu")
        got = mu.create_causal_mask(
            config=cfg,
            inputs_embeds=emb,
            attention_mask=attn,
            cache=None,
            block_sequence_ids=b_ids,
        )
        got_bool = got if got.dtype == torch.bool else (got == 0)
        exp_bool = expected_fn(P, N)
        assert torch.equal(got_bool.cpu(), exp_bool.cpu()), (
            f"HF create_causal_mask mismatch for {mode}!\nGot:\n{got_bool[0,0].int()}\nExp:\n{exp_bool[0,0].int()}"
        )
    log("Verified HF create_causal_mask matches block_nc & suffix_nc truth tables bit-for-bit!")


def main() -> int:
    t_start = time.monotonic()
    setup_workspace()
    ensure_deps()
    env = probe_env()
    verify_block_sequence_mask_math()

    from bench.adapters.hf_decision import HFDecisionAdapter, HFDecisionView
    from bench.run_e0 import run_e0_benchmark

    paperclip_docs = int(os.environ.get("E0_PAPERCLIP_DOCS", "30"))
    paperclip_tokens = int(os.environ.get("E0_PAPERCLIP_TOKENS", "2048"))
    out_dir = Path(os.environ.get("E0_OUTPUT_DIR", "/content/e0_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    run_groundhog = env["vram_gib"] >= 58.0 and os.environ.get("E0_SKIP_GROUNDHOG", "0") != "1"
    run_v02_ctrl = os.environ.get("E0_SKIP_V02", "0") != "1"

    # Build lazy adapter sequence so each large checkpoint loads once, runs all
    # its mask/symmetry views, and frees 100% VRAM before the next checkpoint loads.
    holder: dict[str, HFDecisionAdapter] = {}
    adapter_factories = []

    def _load_elephant() -> HFDecisionAdapter:
        log("Loading baselabs/elephant-1 (9B Compact) in BF16...")
        holder["elephant"] = HFDecisionAdapter(
            "baselabs/elephant-1",
            mask_mode="block_nc",
            symmetry="none",
            prompt_format="qev-labels-v2",
            device="cuda",
            name="elephant1_block_nc",
        )
        return HFDecisionView(holder["elephant"], mask_mode="block_nc", symmetry="none", name="elephant1_block_nc", release_on_close=False)

    adapter_factories.extend([
        _load_elephant,
        lambda: HFDecisionView(holder["elephant"], mask_mode="suffix_nc", symmetry="none", name="elephant1_suffix_nc", release_on_close=False),
        lambda: HFDecisionView(holder["elephant"], mask_mode="causal", symmetry="none", name="elephant1_causal", release_on_close=False),
        lambda: HFDecisionView(holder["elephant"], mask_mode="suffix_nc", symmetry="fast2", name="elephant1_suffix_nc_fast2", release_on_close=True),
    ])

    if run_groundhog:
        def _load_groundhog() -> HFDecisionAdapter:
            log("Loading baselabs/groundhog-1 (26B-A4B MoE Pro) in BF16 (sdpa + grouped_mm)...")
            holder["groundhog"] = HFDecisionAdapter(
                "baselabs/groundhog-1",
                mask_mode="block_nc",
                symmetry="none",
                prompt_format="qev-labels-v2",
                device="cuda",
                name="groundhog1_block_nc",
            )
            return HFDecisionView(holder["groundhog"], mask_mode="block_nc", symmetry="none", name="groundhog1_block_nc", release_on_close=False)

        adapter_factories.extend([
            _load_groundhog,
            lambda: HFDecisionView(holder["groundhog"], mask_mode="suffix_nc", symmetry="none", name="groundhog1_suffix_nc", release_on_close=False),
            lambda: HFDecisionView(holder["groundhog"], mask_mode="suffix_nc", symmetry="fast2", name="groundhog1_suffix_nc_fast2", release_on_close=True),
        ])
    else:
        log(f"Skipping groundhog-1 (VRAM={env['vram_gib']} GiB < 58 GiB or skipped via env)")

    if run_v02_ctrl:
        def _load_v02() -> HFDecisionAdapter:
            log("Loading OpenChoice-9B v0.2.0 control (Qwen/Qwen3.5-9B + lutr0/OpenChoice-9B adapter)...")
            return HFDecisionAdapter(
                "Qwen/Qwen3.5-9B",
                lora_path="lutr0/OpenChoice-9B",
                mask_mode="causal",
                symmetry="none",
                prompt_format="openchoice-v1",
                score_mode="independent",
                device="cuda",
                name="openchoice_v02_ctrl",
            )

        adapter_factories.append(_load_v02)

    log(f"Starting Gate E0 suite='all' (paperclip_docs={paperclip_docs}, paperclip_tokens={paperclip_tokens})...")
    receipt = run_e0_benchmark(
        adapter_factories,
        suite="all",
        output_dir=out_dir,
        reference_adapter_name="openchoice_v02_ctrl" if run_v02_ctrl else "elephant1_causal",
        bootstrap_replicates=2000,
        seed=20261207,
        paperclip_docs=paperclip_docs,
        paperclip_tokens=paperclip_tokens,
    )
    (out_dir / "env.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    elapsed = round(time.monotonic() - t_start, 1)
    log(f"Gate E0 COMPLETE in {elapsed}s! Receipt SHA-256: {receipt['receipt_payload_sha256']}")
    print("\n" + (out_dir / "e0_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if "ipykernel" in sys.modules:
        print(f"[GateE0-Colab] EXIT {rc}", flush=True)
        if rc:
            raise RuntimeError(f"Gate E0 failed with exit code {rc}")
    else:
        sys.exit(rc)
