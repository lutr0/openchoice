"""OpenChoice v2 export pipeline: streamed CPU FP32 merge -> F16 GGUF -> imatrix -> Q4_K_M -> parity -> metadata graft."""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from openchoice.integrity import sha256_file
from openchoice.native import render_decision_prompt
from .data import BASE, REVISION, load_data, require
from .training import load_model, predictions, save_json, setup

LLAMA_COMMIT = "4364bf7232e65c34eca8d9500c5464389662de6b"
LLAMA_COMMIT_V2 = "56354d960f6da37d0de1d52f3cc5254b24298423"
SUPPORTED_LLAMA_COMMITS = frozenset({LLAMA_COMMIT, LLAMA_COMMIT_V2})


def _find_lora_pair(
    base_key: str,
    lora_state: Mapping[str, Any],
) -> tuple[Any, Any] | None:
    """Locate matching (lora_A, lora_B) tensors for a base weight key."""
    if not base_key.endswith(".weight"):
        return None
    stem = base_key[: -len(".weight")]
    candidates = [
        (f"{stem}.lora_A.weight", f"{stem}.lora_B.weight"),
        (f"{stem}.lora_A.default.weight", f"{stem}.lora_B.default.weight"),
        (f"{stem}.lora_a", f"{stem}.lora_b"),
        (f"base_model.model.{stem}.lora_A.weight", f"base_model.model.{stem}.lora_B.weight"),
        (f"base_model.model.{stem}.lora_A.default.weight", f"base_model.model.{stem}.lora_B.default.weight"),
    ]
    for a_key, b_key in candidates:
        if a_key in lora_state and b_key in lora_state:
            return lora_state[a_key], lora_state[b_key]
    return None


def stream_merge_lora_fp32_to_f16(
    base_state: Mapping[str, Any],
    lora_state: Mapping[str, Any],
    *,
    lora_alpha: float,
    lora_rank: int,
    strip_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Streamed CPU FP32 LoRA merge to F16 without duplicating the full FP32 model in RAM.

    For each base weight tensor W:
      1. Skip tensors matching any stripped prefix (e.g. frozen vision tower).
      2. Promote W to CPU FP32.
      3. Accumulate `(lora_alpha / lora_rank) * (B_fp32 @ A_fp32)` when a LoRA pair matches.
      4. Immediately cast back to CPU FP16 (releasing the FP32 temporary).
    """
    import torch

    require(lora_rank > 0, "lora_rank must be positive")
    scaling = float(lora_alpha) / float(lora_rank)
    merged: dict[str, torch.Tensor] = {}
    prefixes = tuple(strip_prefixes)

    for key, tensor in base_state.items():
        if prefixes and any(key.startswith(pref) for pref in prefixes):
            continue
        w_fp32 = tensor.detach().to(device="cpu", dtype=torch.float32)
        pair = _find_lora_pair(key, lora_state)
        if pair is not None:
            a_t, b_t = pair
            delta = (b_t.detach().to(device="cpu", dtype=torch.float32) @ a_t.detach().to(device="cpu", dtype=torch.float32)) * scaling
            if delta.shape != w_fp32.shape:
                raise ValueError(f"LoRA delta shape {tuple(delta.shape)} != weight shape {tuple(w_fp32.shape)} for {key}")
            w_fp32 = w_fp32 + delta
            del delta
        merged[key] = w_fp32.to(dtype=torch.float16)
        del w_fp32
    return merged


def build_convert_f16_command(
    llama_dir: Path,
    hf_f16_dir: Path,
    out_gguf: Path,
    *,
    backbone_family: str = "qwen3_5",
) -> list[str]:
    """Build the `convert_hf_to_gguf.py` F16 conversion command."""
    cmd = [
        sys.executable,
        str(llama_dir / "convert_hf_to_gguf.py"),
        str(hf_f16_dir),
        "--outfile",
        str(out_gguf),
        "--outtype",
        "f16",
    ]
    if backbone_family == "qwen3_5":
        cmd.append("--no-mtp")
    return cmd


def write_imatrix_corpus(examples: Sequence[Any], processor: Any, out_path: Path) -> Path:
    """Render decision prompts into a deterministic calibration corpus for `llama-imatrix`."""
    blocks: list[str] = []
    for e in examples:
        row = e.row
        options = [opt["text"] for opt in row.get("options", [])]
        if row["primitive"] == "choice":
            rendered, _ = render_decision_prompt(processor, row, options, aliases=True)
            blocks.append(rendered)
        elif row["primitive"] == "score":
            rendered, _ = render_decision_prompt(processor, row, options, aliases=True)
            blocks.append(rendered)
        else:
            rendered, _ = render_decision_prompt(processor, row, [], aliases=False)
            blocks.append(rendered)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return out_path


def build_imatrix_command(
    llama_dir: Path,
    f16_gguf: Path,
    corpus_path: Path,
    out_imatrix: Path,
    *,
    threads: int = 4,
    ctx_size: int = 4096,
    chunks: int = 64,
) -> list[str]:
    """Build the decision-prompt `llama-imatrix` command."""
    binary = llama_dir / "build-cpu/bin/llama-imatrix"
    return [
        str(binary),
        "-m",
        str(f16_gguf),
        "-f",
        str(corpus_path),
        "-o",
        str(out_imatrix),
        "-t",
        str(threads),
        "-c",
        str(ctx_size),
        "--chunks",
        str(chunks),
    ]


def build_quantize_command(
    llama_dir: Path,
    f16_gguf: Path,
    out_gguf: Path,
    *,
    quant_type: str = "Q4_K_M",
    threads: int = 4,
    imatrix_path: Path | None = None,
    output_tensor_type: str | None = "q8_0",
    token_embedding_type: str | None = "q8_0",
) -> list[str]:
    """Build the `llama-quantize` command keeping `token_embd` and `output` at Q8_0."""
    quantizer = llama_dir / "build-cpu/bin/llama-quantize"
    cmd = [str(quantizer)]
    if output_tensor_type:
        cmd.extend(["--output-tensor-type", str(output_tensor_type)])
    if token_embedding_type:
        cmd.extend(["--token-embedding-type", str(token_embedding_type)])
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    cmd.extend([str(f16_gguf), str(out_gguf), str(quant_type), str(threads)])
    return cmd


def build_metadata_graft_command(
    graft_script: Path,
    gguf_path: Path,
    *,
    calibration_json: Path | None = None,
    arch: str | None = None,
    decision_type: str = "slot_lm",
) -> list[str]:
    """Build optional GGUF decision-metadata graft invocation."""
    cmd = [sys.executable, str(graft_script), "--gguf", str(gguf_path), "--decision-type", decision_type]
    if calibration_json is not None:
        cmd.extend(["--calibration", str(calibration_json)])
    if arch:
        cmd.extend(["--arch", str(arch)])
    return cmd


def _ensure_llama_binary(llama_dir: Path, target_name: str, threads: int) -> Path:
    binary = llama_dir / "build-cpu/bin" / target_name
    if not binary.is_file():
        subprocess.run(
            ["cmake", "--build", str(llama_dir / "build-cpu"), "--target", target_name, "--parallel", str(min(threads, 4))],
            check=True,
        )
    return binary


def run_export(args):
    from decision_training.backbones import resolve_backbone_spec

    torch = setup(args.seed, args.threads)
    output = Path(args.output).resolve()
    runtime = Path(args.runtime).resolve()
    llama = runtime / "llama.cpp"
    require(not output.exists(), f"{output} exists; export to a new directory")
    require((llama / "convert_hf_to_gguf.py").is_file(), "run bash scripts/build_llamacpp.sh cpu first; --runtime must contain llama.cpp")
    revision = subprocess.check_output(["git", "-C", str(llama), "rev-parse", "HEAD"], text=True).strip()
    expected_commit = getattr(args, "llama_commit", None)
    allowed_commits = {expected_commit} if expected_commit else SUPPORTED_LLAMA_COMMITS
    require(revision in allowed_commits, f"llama.cpp must be pinned to one of {sorted(allowed_commits)}, got {revision}")

    quant_type = str(getattr(args, "quant_type", "Q4_K_M"))
    use_imatrix = bool(getattr(args, "imatrix", False))
    imatrix_chunks = int(getattr(args, "imatrix_chunks", 64))
    keep_high_prec_io = bool(getattr(args, "keep_high_prec_io", True))
    calibration_path = getattr(args, "calibration", None)
    graft_script = getattr(args, "graft_metadata", None)

    examples = [e for e in load_data(args.data, seed=args.seed, dev_fraction=args.dev_fraction) if e.row["split"] == "dev"]
    require(args.parity_rows > 0, "parity rows must be positive")
    examples = examples[: args.parity_rows]
    started = time.monotonic()

    model = load_model(args.checkpoint, args.device, backbone=getattr(args, "backbone", None))
    spec = resolve_backbone_spec(model.config.get("model_id", BASE))

    projector = None
    if getattr(args, "projector_from", None) is not None and spec.vision_prefixes:
        source = Path(args.projector_from).resolve()
        manifest_src = json.loads((source / "manifest.json").read_text())
        if spec.model_id == BASE:
            require(
                manifest_src["base_model"] == BASE and manifest_src["base_revision"] == REVISION,
                "projector package must use the pinned Qwen3.5-9B base",
            )
        projector = (source / manifest_src["projector"]).resolve()
        require(
            projector.is_relative_to(source) and sha256_file(projector) == manifest_src["files"][manifest_src["projector"]],
            "base projector integrity mismatch",
        )

    reference = predictions(model, examples)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Work and final package are siblings: only a complete package is promoted.
    work = Path(tempfile.mkdtemp(prefix=output.name + ".export-", dir=output.parent))
    package = work / "package"
    package.mkdir()
    try:
        # Streamed CPU FP32 merge -> F16: avoids vanishing small LoRA deltas in BF16 merge
        # and avoids holding duplicate FP32 copies in RAM.
        lora_rank = int(model.config.get("lora_rank", spec.default_lora_rank))
        lora_alpha = float(model.config.get("lora_alpha", spec.default_lora_alpha))
        if hasattr(model.backbone, "merge_and_unload"):
            model.backbone.to(device="cpu", dtype=torch.float32)
            merged = model.backbone.merge_and_unload()
            raw_state = merged.state_dict()
            text_weights = stream_merge_lora_fp32_to_f16(
                raw_state,
                {},
                lora_alpha=lora_alpha,
                lora_rank=lora_rank,
                strip_prefixes=spec.vision_prefixes if projector is not None else (),
            )
            merged.save_pretrained(work / "f16", state_dict=text_weights, safe_serialization=True, max_shard_size="4GB")
            merged.config.save_pretrained(package / "processor")
            del raw_state, text_weights, merged
        else:
            merged_fp32 = model.backbone.merged_state_dict_fp32()
            text_weights = {k: v.to(dtype=torch.float16) for k, v in merged_fp32.items()}
            (work / "f16").mkdir(parents=True, exist_ok=True)
            torch.save(text_weights, work / "f16/merged_f16.pt")
            del merged_fp32, text_weights

        model.processor.save_pretrained(work / "f16")
        model.processor.save_pretrained(package / "processor")

        imatrix_corpus = None
        if use_imatrix:
            imatrix_corpus = write_imatrix_corpus(examples, model.processor, work / "imatrix-corpus.txt")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        f16_gguf = work / "model-f16.gguf"
        subprocess.run(
            build_convert_f16_command(llama, work / "f16", f16_gguf, backbone_family=spec.family),
            check=True,
        )

        imatrix_path = None
        if use_imatrix and imatrix_corpus is not None:
            _ensure_llama_binary(llama, "llama-imatrix", args.threads)
            imatrix_path = work / "imatrix.dat"
            subprocess.run(
                build_imatrix_command(
                    llama,
                    f16_gguf,
                    imatrix_corpus,
                    imatrix_path,
                    threads=args.threads,
                    chunks=imatrix_chunks,
                ),
                check=True,
            )

        _ensure_llama_binary(llama, "llama-quantize", args.threads)
        gguf_filename = f"openchoice-{quant_type}.gguf"
        out_gguf = package / gguf_filename
        subprocess.run(
            build_quantize_command(
                llama,
                f16_gguf,
                out_gguf,
                quant_type=quant_type,
                threads=args.threads,
                imatrix_path=imatrix_path,
                output_tensor_type="q8_0" if keep_high_prec_io else None,
                token_embedding_type="q8_0" if keep_high_prec_io else None,
            ),
            check=True,
        )

        metadata_grafted = False
        if graft_script is not None:
            graft_path = Path(graft_script).resolve()
            require(graft_path.is_file(), f"metadata graft script not found: {graft_path}")
            subprocess.run(
                build_metadata_graft_command(
                    graft_path,
                    out_gguf,
                    calibration_json=Path(calibration_path).resolve() if calibration_path else None,
                    arch=spec.family,
                ),
                check=True,
            )
            metadata_grafted = True
        if calibration_path is not None:
            shutil.copyfile(Path(calibration_path).resolve(), package / "calibration.json")

        checkpoint = Path(args.checkpoint)
        shutil.copytree(checkpoint / "adapter", package / "adapter")
        for head_file in ("heads.safetensors", "heads.pt"):
            if (checkpoint / head_file).is_file():
                shutil.copyfile(checkpoint / head_file, package / head_file)
        shutil.copyfile(checkpoint / "model.json", package / "model.json")
        if projector is not None:
            shutil.copyfile(projector, package / "mmproj-q8_0.gguf")

        manifest = dict(
            schema_version="openchoice-gguf-v2" if (revision == LLAMA_COMMIT_V2 or spec.model_id != BASE or use_imatrix or metadata_grafted) else "openchoice-gguf-v1",
            quantization=quant_type,
            output_tensor_type="q8_0" if keep_high_prec_io else quant_type,
            token_embedding_type="q8_0" if keep_high_prec_io else quant_type,
            imatrix_used=use_imatrix,
            metadata_grafted=metadata_grafted,
            model=gguf_filename,
            projector="mmproj-q8_0.gguf" if projector is not None else None,
            processor="processor",
            checkpoint_config="model.json",
            base_model=spec.model_id,
            base_revision=REVISION if spec.model_id == BASE else "main",
            backbone_family=spec.family,
            llama_commit=revision,
            files={
                str(p.relative_to(package)): sha256_file(p)
                for p in sorted(package.rglob("*"))
                if p.is_file()
            },
        )
        save_json(package / "manifest.json", manifest)

        from openchoice.llamacpp import LlamaCppEngine

        records = []
        with LlamaCppEngine(package, threads=args.threads, runtime=runtime) as engine:
            for e, ref in zip(examples, reference, strict=True):
                result = engine.predict_rows([e.row], e.root)
                logits = result.logits[0]
                maximum = max(logits)
                exp = [math.exp(x - maximum) for x in logits]
                probs = [x / sum(exp) for x in exp]
                pred = max(range(len(probs)), key=probs.__getitem__)
                records.append(
                    dict(
                        id=e.row["id"],
                        pytorch=ref["probabilities"],
                        gguf=probs,
                        gold=e.gold,
                        agrees=pred == ref["prediction"],
                        gguf_correct=pred == e.gold,
                        max_probability_error=max(abs(a - b) for a, b in zip(probs, ref["probabilities"])),
                    )
                )
        agreement = sum(r["agrees"] for r in records) / len(records)
        report = dict(
            schema_version="openchoice-export-parity-v2",
            rows=len(records),
            decision_agreement=agreement,
            gguf_accuracy=sum(r["gguf_correct"] for r in records) / len(records),
            max_probability_error=max(r["max_probability_error"] for r in records),
            elapsed_seconds=time.monotonic() - started,
            reference_runtime="pytorch-bfloat16",
            output_runtime=f"llama.cpp-{quant_type}-cpu",
            imatrix_used=use_imatrix,
            keep_high_prec_io=keep_high_prec_io,
            metadata_grafted=metadata_grafted,
            predictions=records,
            warning="Q4 is lossy: parity is measured, not exact equality; reevaluate your full held-out data before deployment.",
            checkpoint_sha256=sha256_file(checkpoint / "model.json"),
            model_sha256=manifest["files"][gguf_filename],
        )
        save_json(output.with_name(output.name + ".parity.json"), report)
        require(
            agreement >= args.min_agreement,
            f"parity agreement {agreement:.1%} below --min-agreement {args.min_agreement:.1%}; report saved, package not promoted",
        )
        package.rename(output)
        return {k: v for k, v in report.items() if k != "predictions"}
    finally:
        shutil.rmtree(work)
