"""Deterministic OpenChoice v2 LoRA trainer and paired user/retention evaluation.

Pure-Python utilities (`save_json`, `summarize`, `DeterministicEpochSampler`,
`resolve_resume_dir`, `prune_old_checkpoints`) work without PyTorch installed.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

from openchoice.integrity import sha256_file
from .data import (
    BASE,
    EXAMPLES,
    REVISION,
    check_replay_leakage,
    dataset_hash,
    inspect_data,
    load_data,
    require,
)

VALID_MASK_MODES = ("causal", "suffix_nc", "block_nc")
VALID_SCORE_MODES = ("categorical", "independent")


def save_json(path: str | Path, value: Any) -> None:
    """Atomically write JSON with fsync before rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class DeterministicEpochSampler:
    """Stateless, resume-invariant `(seed, epoch, index)` sampler.

    Maps any 0-based `global_index` deterministically to `(epoch, index_in_epoch, dataset_idx)`
    so stopping and resuming at any step draws the exact same sequence of examples.
    """

    def __init__(self, size: int, seed: int, tag: str = "train") -> None:
        require(size > 0, "sampler dataset size must be positive")
        self.size = int(size)
        self.seed = int(seed)
        self.tag = str(tag)
        self._cache: dict[int, list[int]] = {}

    def epoch_order(self, epoch: int) -> list[int]:
        order = self._cache.get(epoch)
        if order is None:
            order = list(range(self.size))
            random.Random(f"{self.seed}:{self.tag}:epoch:{epoch}").shuffle(order)
            self._cache[epoch] = order
        return order

    def sample_at(self, global_index: int) -> tuple[int, int, int]:
        """Return `(epoch, index_in_epoch, dataset_idx)` for 0-based `global_index`."""
        require(global_index >= 0, "global_index must be nonnegative")
        epoch, idx_in_epoch = divmod(int(global_index), self.size)
        return epoch, idx_in_epoch, self.epoch_order(epoch)[idx_in_epoch]


def resolve_resume_dir(output: str | Path, resume: str | Path | None) -> Path | None:
    """Resolve `--resume latest` via `<output>/latest.json` or an explicit checkpoint dir."""
    if resume is None:
        return None
    if str(resume) == "latest":
        latest_file = Path(output) / "latest.json"
        if not latest_file.is_file():
            raise FileNotFoundError(f"No latest.json found under {output}; cannot --resume latest")
        meta = json.loads(latest_file.read_text())
        ckpt_name = meta.get("checkpoint")
        require(isinstance(ckpt_name, str) and bool(ckpt_name.strip()), "invalid latest.json checkpoint pointer")
        ckpt_dir = (Path(output) / ckpt_name).resolve()
        require(ckpt_dir.is_relative_to(Path(output).resolve()), "latest.json checkpoint escapes output directory")
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Committed checkpoint missing: {ckpt_dir}")
        return ckpt_dir
    ckpt_dir = Path(resume)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    return ckpt_dir


def prune_old_checkpoints(output: str | Path, keep_generations: int = 2) -> list[str]:
    """Delete older `checkpoint-NNNNNN` directories, retaining only the last `keep_generations`."""
    require(keep_generations >= 1, "keep_generations must be >= 1")
    root = Path(output)
    committed = sorted(
        p for p in root.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-") and p.name[len("checkpoint-"):].isdigit()
    )
    removed: list[str] = []
    if len(committed) > keep_generations:
        for stale in committed[:-keep_generations]:
            shutil.rmtree(stale)
            removed.append(stale.name)
    return removed


def setup(seed: int, threads: int):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    return torch


def _is_tiny_backbone(backbone: str | None, path: str | Path | None = None) -> bool:
    if backbone and backbone.strip().lower() in {"tiny", "tiny-synthetic", "synthetic", "tiny-cpu"}:
        return True
    if path is not None and str(path) != "base":
        model_json = Path(path) / "model.json"
        if model_json.is_file():
            try:
                meta = json.loads(model_json.read_text())
                if meta.get("config", {}).get("model_id") == "tiny-synthetic":
                    return True
            except Exception:
                pass
    return False


def load_model(
    path: str | Path,
    device: str,
    qlora: bool = False,
    seed: int = 42,
    *,
    backbone: str | None = None,
    mask_mode: str = "causal",
    score_mode: str = "categorical",
):
    """Load either the tiny synthetic CPU model (for tests) or a HuggingFace DecisionModel."""
    if _is_tiny_backbone(backbone, path):
        from decision_training.backbones import create_tiny_decision_model, get_tiny_backbone_classes

        _, _, TinyDecisionModel = get_tiny_backbone_classes()
        if str(path) == "base":
            return create_tiny_decision_model(
                {
                    "model_id": "tiny-synthetic",
                    "revision": "synthetic-v1",
                    "backbone": "tiny-synthetic",
                    "mask_mode": mask_mode,
                    "score_mode": score_mode,
                    "seed": seed,
                },
                device=device,
            )
        model = TinyDecisionModel.load_pretrained(Path(path), device=device)
        model.mask_mode = mask_mode
        model.score_mode = score_mode
        return model

    from decision_training.backbones import resolve_backbone_spec
    from decision_training.model import DecisionModel

    if str(path) == "base":
        spec = resolve_backbone_spec(backbone or BASE)
        revision = REVISION if spec.model_id == BASE else "main"
        return DecisionModel(
            dict(
                model_id=spec.model_id,
                revision=revision,
                backbone=spec.model_id,
                family=spec.family,
                arm="slot",
                dtype="bfloat16",
                initialization="pretrained",
                lora_rank=spec.default_lora_rank,
                lora_alpha=spec.default_lora_alpha,
                lora_dropout=0,
                slot_loss="candidate",
                score_loss="categorical" if score_mode == "categorical" else "independent_bce",
                score_mode=score_mode,
                mask_mode=mask_mode,
                max_sequence_tokens=spec.max_context_tokens,
                max_decision_tokens=32768,
                gradient_checkpointing=True,
                seed=seed,
            ),
            device,
            quantization="nf4" if qlora else None,
        )
    return DecisionModel.load_pretrained(Path(path), device, quantization="nf4" if qlora else None)


def predictions(model, examples):
    import torch

    model.eval()
    records = []
    with torch.inference_mode():
        for e in examples:
            out = model(e.row, e.root)
            logits = out.logits.double()
            if e.row["primitive"] == "noul":
                logits = torch.stack((logits, torch.zeros_like(logits)))
            probs = logits.softmax(-1).cpu().tolist()
            target = e.row["target"]
            if e.row["primitive"] == "noul":
                truth = [float(target["value"]), 1 - float(target["value"])]
            elif target["kind"] == "class":
                truth = [float(i == e.gold) for i in range(len(probs))]
            else:
                truth = [target["values"][str(i)] for i in range(len(probs))]
            pred = max(range(len(probs)), key=probs.__getitem__)
            records.append(
                dict(
                    id=e.row["id"],
                    primitive=e.row["primitive"],
                    gold=e.gold,
                    probabilities=probs,
                    prediction=pred,
                    accuracy=float(pred == e.gold),
                    brier=sum((p - t) ** 2 for p, t in zip(probs, truth)),
                    log_loss=-sum(t * math.log(max(p, 1e-15)) for p, t in zip(probs, truth)),
                )
            )
    return records


def summarize(records):
    require(records, "evaluation split is empty")
    metrics = {key: sum(r[key] for r in records) / len(records) for key in ("accuracy", "brier", "log_loss")}
    return dict(rows=len(records), **metrics)


def retention_data(path=None):
    return load_data(path or EXAMPLES / "general-decisions.jsonl", require_split=True)


def _target_tensor_for_row(row: dict[str, Any], device: Any):
    import torch

    target = row.get("target")
    if target is None:
        return None
    if row["primitive"] == "noul":
        return float(target["value"])
    ids = [opt["id"] for opt in row["options"]]
    if target["kind"] == "class":
        vals = [float(k == target["id"]) for k in ids]
    else:
        vals = [float(target["values"][k]) for k in ids]
    return torch.tensor(vals, dtype=torch.float32, device=device)


def _forward_example_v2(
    model,
    example,
    *,
    mask_mode: str,
    score_mode: str,
    brier_weight: float,
    top_brier_weight: float,
    rps_weight: float,
    sym_weight: float,
    sym_views: int,
    teacher_record: dict[str, Any] | None,
    teacher_kl_weight: float,
    step: int,
    total_steps: int,
    seed: int,
):
    """Compute strictly proper v2 orbit/distillation loss for one example."""
    import torch
    from decision_training.losses import binary_proper_loss, compute_orbit_loss
    from decision_training.orbits import generate_orbit_views

    row = example.row
    primitive = row["primitive"]
    device = getattr(model, "device", torch.device("cpu"))

    def _raw_logits(r: dict[str, Any]):
        if hasattr(model, "forward_logits"):
            return model.forward_logits(r, mask_mode=mask_mode, score_mode=score_mode)
        out = model(r, example.root)
        z = out.support_logits if (primitive == "score" and out.support_logits is not None) else out.logits
        return z, out.processed_tokens

    # Independent Score mode keeps per-level Bernoulli BCE + Brier.
    if primitive == "score" and score_mode == "independent":
        logits, tokens = _raw_logits(row)
        target_t = _target_tensor_for_row(row, logits.device)
        loss = binary_proper_loss(logits, target_t, brier_weight=brier_weight)
        return loss, tokens

    target_t = _target_tensor_for_row(row, device)

    teacher_probs = None
    fixed_top_idx: int | None = None
    if teacher_record is not None:
        raw_tp = teacher_record["calibrated_probs"]
        if primitive == "noul":
            teacher_probs = float(raw_tp[0])
        else:
            teacher_probs = torch.tensor(raw_tp, dtype=torch.float32, device=device)
            if teacher_record.get("fixed_top_idx") is not None:
                fixed_top_idx = int(teacher_record["fixed_top_idx"])
    if fixed_top_idx is None and primitive != "noul":
        # Fixed gold non-decline index (NEVER student argmax).
        fixed_top_idx = int(example.gold)

    use_views = sym_views if sym_weight > 0.0 else 1
    if use_views > 1:
        views = generate_orbit_views(row, seed=seed + step, num_views=use_views)
    else:
        views = None

    total_tokens = 0
    if primitive == "noul":
        if views and len(views) >= 2:
            d_pos, t1 = _raw_logits(views[0].row)
            d_neg, t2 = _raw_logits(views[1].row)
            total_tokens = t1 + t2
            breakdown = compute_orbit_loss(
                [d_pos],
                primitive="noul",
                target_probs=target_t,
                calibrated_teacher_probs=teacher_probs,
                brier_weight=brier_weight,
                teacher_kl_weight=teacher_kl_weight,
                lambda_sym=sym_weight,
                step=step,
                total_steps=total_steps,
                d_neg=d_neg,
            )
            return breakdown.total, total_tokens
        d_pos, total_tokens = _raw_logits(row)
        breakdown = compute_orbit_loss(
            [d_pos],
            primitive="noul",
            target_probs=target_t,
            calibrated_teacher_probs=teacher_probs,
            brier_weight=brier_weight,
            teacher_kl_weight=teacher_kl_weight,
            lambda_sym=0.0,
            step=step,
            total_steps=total_steps,
        )
        return breakdown.total, total_tokens

    aligned_logits = []
    if views:
        for v in views:
            z_v, toks = _raw_logits(v.row)
            total_tokens += toks
            inv = torch.tensor(list(v.inv_perm), dtype=torch.long, device=z_v.device)
            aligned_logits.append(z_v.index_select(-1, inv))
    else:
        z_0, total_tokens = _raw_logits(row)
        aligned_logits.append(z_0)

    breakdown = compute_orbit_loss(
        aligned_logits,
        primitive=primitive,
        target_probs=target_t,
        calibrated_teacher_probs=teacher_probs,
        fixed_top_idx=fixed_top_idx,
        brier_weight=brier_weight,
        top_brier_weight=top_brier_weight,
        rps_weight=rps_weight,
        teacher_kl_weight=teacher_kl_weight,
        lambda_sym=sym_weight,
        step=step,
        total_steps=total_steps,
    )
    return breakdown.total, total_tokens


def run_train(args):
    torch = setup(args.seed, args.threads)

    backbone = getattr(args, "backbone", BASE) or BASE
    mask_mode = getattr(args, "mask_mode", "causal")
    score_mode = getattr(args, "score_mode", "categorical")
    brier_weight = float(getattr(args, "brier_weight", 1.0))
    top_brier_weight = float(getattr(args, "top_brier_weight", 0.25))
    rps_weight = float(getattr(args, "rps_weight", 0.0))
    sym_weight = float(getattr(args, "sym_weight", 0.0))
    sym_views = int(getattr(args, "sym_views", 2 if sym_weight > 0.0 else 1))
    teacher_targets_path = getattr(args, "teacher_targets", None)
    teacher_kl_weight = float(getattr(args, "teacher_kl_weight", 0.25))
    checkpoint_every_seconds = float(getattr(args, "checkpoint_every_seconds", 300.0))
    keep_checkpoints = int(getattr(args, "keep_checkpoints", 2))
    stop_after_step = getattr(args, "stop_after_step", None)

    is_tiny = _is_tiny_backbone(backbone, getattr(args, "init", None))
    allow_cpu = bool(getattr(args, "allow_cpu", False) or is_tiny)
    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if not allow_cpu:
        require(
            use_cuda,
            "train requires a CUDA GPU; use a rented 24/48 GB GPU (CPU serving needs no GPU)",
        )
    require(mask_mode in VALID_MASK_MODES, f"mask_mode must be one of {VALID_MASK_MODES}")
    require(score_mode in VALID_SCORE_MODES, f"score_mode must be one of {VALID_SCORE_MODES}")
    require(
        args.steps > 0 and args.batch_size > 0 and args.checkpoint_every > 0,
        "steps, batch size and checkpoint interval must be positive",
    )
    require(
        math.isfinite(args.lr) and args.lr > 0 and 0 <= args.replay_fraction < 1,
        "lr must be positive; replay fraction must be in [0,1)",
    )
    require(
        math.isfinite(checkpoint_every_seconds) and checkpoint_every_seconds >= 0,
        "checkpoint_every_seconds must be finite and >= 0",
    )

    output = Path(args.output)
    resume = resolve_resume_dir(output, args.resume)
    require(resume is not None or not output.exists(), f"{output} exists; choose a new output or --resume a checkpoint")

    user = load_data(args.data, seed=args.seed, dev_fraction=args.dev_fraction)
    replay = retention_data(args.replay)
    check_replay_leakage(user, replay)
    # General DEV is never admitted to training, even when replay is enabled.
    train = [e for e in user if e.row["split"] == "train"]
    general = [e for e in replay if e.row["split"] == "train"]
    require(train, "user training split is empty")
    require(general or args.replay_fraction == 0, "replay training split is empty")

    teacher_map = {}
    teacher_sha256 = None
    if teacher_targets_path is not None:
        from decision_training.teacher import load_teacher_targets

        teacher_sha256 = sha256_file(teacher_targets_path)
        teacher_map = load_teacher_targets(teacher_targets_path)

    contract = dict(
        data_sha256=dataset_hash(user),
        replay_sha256=dataset_hash(replay),
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        replay_fraction=args.replay_fraction,
        qlora=args.qlora,
        initialize=str(args.init),
        backbone=backbone,
        mask_mode=mask_mode,
        score_mode=score_mode,
        brier_weight=brier_weight,
        top_brier_weight=top_brier_weight,
        rps_weight=rps_weight,
        sym_weight=sym_weight,
        sym_views=sym_views,
        teacher_sha256=teacher_sha256,
        teacher_kl_weight=teacher_kl_weight if teacher_sha256 else 0.0,
    )

    started = time.monotonic()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    model = load_model(
        resume / "model" if resume else args.init,
        args.device,
        args.qlora,
        args.seed,
        backbone=backbone,
        mask_mode=mask_mode,
        score_mode=score_mode,
    )
    validation = inspect_data(user + replay, model.processor)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    step = 0
    if resume is not None:
        require(
            json.loads((resume / "contract.json").read_text()) == contract,
            "resume data/hyperparameters differ; restore original arguments or start a new run",
        )
        state = torch.load(resume / "optimizer.pt", map_location=args.device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        torch.set_rng_state(state["rng_cpu"].cpu())
        if use_cuda and state.get("rng_cuda"):
            torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
        if state.get("rng_py") is not None:
            random.setstate(state["rng_py"])
        require(args.steps > step, f"checkpoint already completed {step} steps; --steps is the desired total")

    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "validation.json", validation)
    save_json(output / "contract.json", contract)

    train_sampler = DeterministicEpochSampler(len(train), args.seed, tag="train")
    replay_sampler = DeterministicEpochSampler(len(general), args.seed, tag="replay") if general else None

    model.train()
    history = []
    last_ckpt_time = time.monotonic()

    def checkpoint(number: int) -> Path:
        nonlocal last_ckpt_time
        final_dir = output / f"checkpoint-{number:06d}"
        tmp_dir = output / f".checkpoint-{number:06d}.tmp-{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            model.save_pretrained(tmp_dir / "model")
            opt_state = dict(
                step=number,
                optimizer=optimizer.state_dict(),
                rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all() if use_cuda else [],
                rng_py=random.getstate(),
            )
            opt_tmp = tmp_dir / "optimizer.pt.tmp"
            torch.save(opt_state, opt_tmp)
            with opt_tmp.open("rb") as f:
                os.fsync(f.fileno())
            opt_tmp.replace(tmp_dir / "optimizer.pt")
            save_json(tmp_dir / "contract.json", contract)
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(tmp_dir, final_dir)
            save_json(
                output / "latest.json",
                {
                    "checkpoint": final_dir.name,
                    "step": number,
                    "model_sha256": sha256_file(final_dir / "model/model.json"),
                },
            )
            prune_old_checkpoints(output, keep_generations=keep_checkpoints)
            last_ckpt_time = time.monotonic()
            return final_dir
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            raise

    from decision_training.orbits import canonical_parent_hash

    try:
        for step in range(step + 1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            tokens = 0
            for b_idx in range(args.batch_size):
                global_idx = (step - 1) * args.batch_size + b_idx
                replay_rng = random.Random(f"{args.seed}:replay:{step}:{b_idx}")
                use_replay = (
                    replay_sampler is not None
                    and args.replay_fraction > 0.0
                    and replay_rng.random() < args.replay_fraction
                )
                if use_replay and replay_sampler is not None:
                    _, _, data_idx = replay_sampler.sample_at(global_idx)
                    e = general[data_idx]
                else:
                    _, _, data_idx = train_sampler.sample_at(global_idx)
                    e = train[data_idx]

                t_rec = None
                if teacher_map:
                    t_rec = teacher_map.get(e.row["id"]) or teacher_map.get(canonical_parent_hash(e.row))

                item_loss, item_tokens = _forward_example_v2(
                    model,
                    e,
                    mask_mode=mask_mode,
                    score_mode=score_mode,
                    brier_weight=brier_weight,
                    top_brier_weight=top_brier_weight,
                    rps_weight=rps_weight,
                    sym_weight=sym_weight,
                    sym_views=sym_views,
                    teacher_record=t_rec,
                    teacher_kl_weight=teacher_kl_weight,
                    step=step,
                    total_steps=args.steps,
                    seed=args.seed,
                )
                require(bool(torch.isfinite(item_loss)), f"nonfinite loss at {e.row['id']}; lower learning rate")
                (item_loss / args.batch_size).backward()
                loss_sum += float(item_loss.detach().item()) / args.batch_size
                tokens += int(item_tokens)

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            now = time.monotonic()
            record = dict(step=step, loss=loss_sum, tokens=tokens, elapsed_seconds=now - started)
            history.append(record)
            print(json.dumps(record), flush=True)

            time_due = checkpoint_every_seconds > 0 and (now - last_ckpt_time) >= checkpoint_every_seconds
            should_ckpt = (
                step % args.checkpoint_every == 0
                or time_due
                or step == args.steps
                or (stop_after_step is not None and step == int(stop_after_step))
            )
            if should_ckpt:
                checkpoint(step)
            if stop_after_step is not None and step >= int(stop_after_step):
                raise KeyboardInterrupt(f"Simulated interrupt after committed step {step}")
    except KeyboardInterrupt:
        # Do not save a partially accumulated update. The last committed
        # checkpoint remains independently resumable via --resume latest.
        print("Interrupted; resume from the checkpoint in latest.json", flush=True)
        raise

    model.save_pretrained(output / "model")
    report = dict(
        schema_version="openchoice-finetune-run-v2",
        steps=args.steps,
        updates_this_invocation=len(history),
        elapsed_seconds=time.monotonic() - started,
        gpu=torch.cuda.get_device_name() if use_cuda else "cpu",
        peak_allocated_gib=(torch.cuda.max_memory_allocated() / 2**30) if use_cuda else 0.0,
        peak_reserved_gib=(torch.cuda.max_memory_reserved() / 2**30) if use_cuda else 0.0,
        mode="qlora-nf4" if args.qlora else ("lora-cpu-tiny" if is_tiny else "lora-bfloat16"),
        contract=contract,
        history=history,
        model_sha256=sha256_file(output / "model/model.json"),
    )
    save_json(output / "train-report.json", report)
    return report


def run_eval(args):
    torch = setup(args.seed, args.threads)
    backbone = getattr(args, "backbone", None)
    mask_mode = getattr(args, "mask_mode", "causal")
    score_mode = getattr(args, "score_mode", "categorical")
    user = load_data(args.data, seed=args.seed, dev_fraction=args.dev_fraction)
    panels = {
        "dev": [e for e in user if e.row["split"] == "dev"],
        "retention": [e for e in retention_data(args.retention) if e.row["split"] == "dev"],
    }
    result = dict(
        schema_version="openchoice-finetune-eval-v1",
        data_sha256=dataset_hash(user),
        retention_sha256=dataset_hash(panels["retention"]),
        runtime="nf4" if args.qlora else "bfloat16",
        before={},
        after={},
        calibration="uncalibrated; not an accuracy guarantee",
    )
    for key, path in (("before", args.before), ("after", args.after)):
        model = load_model(
            path,
            args.device,
            args.qlora,
            args.seed,
            backbone=backbone,
            mask_mode=mask_mode,
            score_mode=score_mode,
        )
        inspect_data(user, model.processor)
        for name, panel in panels.items():
            records = predictions(model, panel)
            result[key][name] = dict(summary=summarize(records), predictions=records)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result["delta"] = {
        name: {
            metric: result["after"][name]["summary"][metric] - result["before"][name]["summary"][metric]
            for metric in ("accuracy", "brier", "log_loss")
        }
        for name in panels
    }
    result["retention_warning"] = (
        result["delta"]["retention"]["accuracy"] < -0.02
        or result["delta"]["retention"]["log_loss"] > 0.02
    )
    result["retention_note"] = "Small authored smoke panel, not a general capability guarantee; evaluate your own held-out domains."
    save_json(args.output, result)
    return {
        key: value for key, value in result.items() if key not in {"before", "after"}
    } | {
        key: {name: panel["summary"] for name, panel in result[key].items()}
        for key in ("before", "after")
    }
