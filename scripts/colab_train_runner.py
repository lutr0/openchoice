#!/usr/bin/env -S colab run --gpu L4
"""Self-contained OpenChoice v2 training runner for Colab (and gpugrab GCE VMs).

Run it any of these ways::

    # one-shot ephemeral VM, auto-released by the official Colab CLI
    colab run --gpu L4 scripts/colab_train_runner.py -- --mode finetune \\
        --output /content/drive/MyDrive/openchoice-runs/my-job -- --data my.jsonl --steps 300

    # inside an owned session (what `gpugrab submit` does); args travel in
    # the GPUGRAB_ARGS environment variable as a JSON list
    colab exec -s gpugrab-<job>-a1 -f scripts/colab_train_runner.py --env 'GPUGRAB_ARGS=[...]'

    # inside a notebook cell
    !python scripts/colab_train_runner.py --mode e0 --output /content/runs/e0

Steps: (1) verify GPU VRAM / RAM / disk against the floor, (2) unpack or clone
the code, (3) install Colab GPU deps from ``pyproject.toml`` (keeping Colab's
CUDA torch), (4) resolve ``--resume latest`` to the newest *hash-verified*
checkpoint, (5) run the trainer with 25-step / 5-minute atomic checkpoints, a
heartbeat every 20 s and a hard ``--max-seconds`` deadline, (6) write a
SHA-256 verified receipt before teardown.

Only the Python standard library is used here, so this file can be shipped
alone by ``colab exec -f``.  Everything after a standalone ``--`` is passed
to the trainer verbatim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

MODES = ("e0", "mask_adapt", "distill", "finetune")
HEARTBEAT_SECONDS = 20
DEADLINE_GRACE_SECONDS = 180
# Colab ships a CUDA build of torch; never replace it with a CPU/other wheel.
SKIP_PACKAGES = ("torch", "torchvision", "torchaudio", "cmake", "typesafe-sdk")


# ----------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(f"[runner] {msg}", flush=True)


def emit(tag: str, payload: dict) -> None:
    print(f"{tag} {json.dumps(payload, sort_keys=True)}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(directory: Path) -> tuple[str, dict[str, str]]:
    files = {str(p.relative_to(directory)): sha256_file(p)
             for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode())
    return h.hexdigest(), files


def atomic_write_json(path: Path, data: dict) -> None:
    """tmp -> fsync -> os.replace -> fsync(dir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:  # some FUSE mounts (Drive) do not support dir fsync
        pass


def seal(record: dict) -> dict:
    """Attach ``receipt_sha256`` over the canonical JSON of everything else."""
    body = {k: v for k, v in record.items() if k != "receipt_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return {**body, "receipt_sha256": hashlib.sha256(blob).hexdigest()}


def verify_seal(record: dict) -> bool:
    return seal(record).get("receipt_sha256") == record.get("receipt_sha256")


# ---------------------------------------------------------------- hardware
def probe_hardware(disk_path: str = "/content") -> dict:
    facts = {"gpu_name": "", "vram_gib": 0.0, "ram_gib": 0.0, "disk_free_gib": 0.0}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        name, mem = [x.strip() for x in out[0].split(",")]
        facts["gpu_name"], facts["vram_gib"] = name, round(float(mem) / 1024.0, 2)
    except (OSError, IndexError, ValueError, subprocess.SubprocessError) as exc:
        facts["gpu_error"] = repr(exc)
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    facts["ram_gib"] = round(int(line.split()[1]) / 1024.0 ** 2, 2)
    except OSError:
        pass
    target = disk_path if os.path.isdir(disk_path) else "/"
    facts["disk_free_gib"] = round(shutil.disk_usage(target).free / 2.0 ** 30, 2)
    return facts


def shortfalls(facts: dict, args) -> list[str]:
    out = []
    if facts["vram_gib"] < args.min_vram_gib:
        out.append(f"GPU VRAM {facts['vram_gib']} GiB < {args.min_vram_gib} ({facts.get('gpu_name') or 'no GPU'})")
    if facts["ram_gib"] < args.min_ram_gib:
        out.append(f"RAM {facts['ram_gib']} GiB < {args.min_ram_gib}")
    if facts["disk_free_gib"] < args.min_disk_gib:
        out.append(f"free disk {facts['disk_free_gib']} GiB < {args.min_disk_gib}")
    return out


# -------------------------------------------------------------------- code
def prepare_code(args) -> Path:
    code = Path(args.code_dir)
    if args.code_tarball and Path(args.code_tarball).exists():
        if args.code_sha256 and sha256_file(Path(args.code_tarball)) != args.code_sha256:
            raise SystemExit(f"code tarball hash mismatch for {args.code_tarball}")
        code.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.code_tarball) as tar:
            tar.extractall(code, filter="data")
        log(f"unpacked {args.code_tarball} -> {code}")
    elif (code / "pyproject.toml").exists():
        log(f"using existing code at {code}")
    elif args.repo_url:
        subprocess.run(["git", "clone", "--depth", "1", "--branch", args.repo_ref, args.repo_url, str(code)],
                       check=True)
    else:
        raise SystemExit("no code: pass --code-tarball, --code-dir with an existing checkout, or --repo-url")
    return code


def colab_requirements(code: Path) -> list[str]:
    import tomllib
    data = tomllib.loads((code / "pyproject.toml").read_text())
    reqs = list(data.get("project", {}).get("dependencies", []))
    reqs += list(data.get("dependency-groups", {}).get("train", []))
    keep = []
    for r in reqs:
        if not isinstance(r, str):
            continue
        name = r.split(";")[0].strip()
        base = name.replace(">", "=").replace("<", "=").split("=")[0].strip().lower()
        if base not in SKIP_PACKAGES:
            keep.append(r)
    return keep


def install_deps(code: Path, extra: list[str], passthrough: list[str] | None = None) -> list[str]:
    reqs = colab_requirements(code)
    pt = " ".join(passthrough or []).lower()
    # Gemma-4 / Bison / Groundhog require transformers >= 5.22 + datasets/scipy on Colab.
    if any(tok in pt for tok in ("gemma-4", "gemma4", "bison", "groundhog")):
        reqs = [r for r in reqs if not r.lower().startswith("transformers")]
        reqs.extend(["transformers>=5.22.0", "datasets>=3.0", "scipy>=1.13"])
    reqs = reqs + extra
    log(f"installing {len(reqs)} packages (keeping Colab's CUDA torch)")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *reqs], check=True)
    return reqs


# ------------------------------------------------------------- checkpoints
def latest_checkpoint(run_dir: Path) -> Path | None:
    """Newest checkpoint referenced by latest.json whose files are readable;
    falls back to the newest complete checkpoint-* directory."""
    pointer = run_dir / "latest.json"
    names = []
    try:
        names.append(json.loads(pointer.read_text())["checkpoint"])
    except (OSError, KeyError, ValueError):
        pass
    names += sorted((p.name for p in run_dir.glob("checkpoint-*") if p.is_dir()), reverse=True)
    for name in names:
        d = run_dir / name
        if d.is_dir() and verify_checkpoint(d):
            return d
    return None


def verify_checkpoint(d: Path) -> bool:
    manifest = d / "MANIFEST.json"
    if manifest.exists():  # gpugrab-style manifest: verify every file
        try:
            m = json.loads(manifest.read_text())
        except ValueError:
            return False
        return tree_sha256(d)[0] == m.get("tree_sha256")
    # trainer-native layout (openchoice.finetune): model/ and optimizer.pt are
    # written first, contract.json last, so it is the commit marker.
    return (d / "contract.json").exists() and (d / "optimizer.pt").exists()


def supports_flag(cmd: list[str], flag: str, cwd: Path) -> bool:
    try:
        out = subprocess.run([*cmd, "--help"], capture_output=True, text=True, timeout=300, cwd=cwd)
    except (OSError, subprocess.SubprocessError):
        return False
    return flag in (out.stdout + out.stderr)


def build_command(args, code: Path, run_dir: Path, passthrough: list[str], probe=supports_flag) -> list[str]:
    py = sys.executable
    if args.mode == "e0":
        cmd = [py, "-m", "bench.run_e0", "--output", str(run_dir / "e0")]
        if "--suite" not in passthrough:
            cmd += ["--suite", "all"]
        return cmd + passthrough
    if args.mode == "mask_adapt":
        base = [py, "-m", "decision_training.mask_adapt"]
    else:
        base = [py, "-m", "openchoice.finetune", "train"]
        if args.mode == "distill" and "--teacher-targets" not in passthrough:
            raise SystemExit("--mode distill needs trainer args `-- --teacher-targets <targets.jsonl> ...`")
    cmd = base + ["--output", str(run_dir / "run")]
    cmd += ["--checkpoint-every", str(args.checkpoint_every)]
    if probe(base, "--checkpoint-every-seconds", code):
        cmd += ["--checkpoint-every-seconds", str(args.checkpoint_every_seconds)]
    if args.resume == "latest":
        ckpt = latest_checkpoint(run_dir / "run")
        if ckpt is not None:
            cmd += ["--resume", str(ckpt)]
            log(f"resuming from verified checkpoint {ckpt}")
    elif args.resume not in ("none", ""):
        cmd += ["--resume", args.resume]
    return cmd + passthrough


# ------------------------------------------------------------------ mirror
def mirror(run_dir: Path, uri: str | None) -> None:
    if not uri:
        return
    if uri.startswith("gs://"):
        subprocess.run(["gcloud", "storage", "rsync", "-r", str(run_dir), uri.rstrip("/")], check=False)
    else:
        dest = Path(uri)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(run_dir, dest, dirs_exist_ok=True)


# --------------------------------------------------------------------- run
class Supervisor:
    def __init__(self, args, run_dir: Path, cmd: list[str], cwd: Path):
        self.args = args
        self.run_dir = run_dir
        self.cmd = cmd
        self.cwd = cwd
        self.step = 0
        self.tokens_by_step: dict[int, int] = {}
        self.checkpoints: list[dict] = []
        self.started = time.monotonic()
        self.proc: subprocess.Popen | None = None
        self.stop_reason = ""
        self._lock = threading.Lock()

    def checkpointed_tokens(self) -> int:
        last = self.checkpoints[-1]["step"] if self.checkpoints else 0
        return sum(t for s, t in self.tokens_by_step.items() if s <= last)

    def _scan_checkpoints(self) -> None:
        ckpt = latest_checkpoint(self.run_dir / "run") if self.args.mode != "e0" else None
        if ckpt is None or (self.checkpoints and self.checkpoints[-1]["name"] == ckpt.name):
            return
        digest, files = tree_sha256(ckpt)
        step = int(ckpt.name.rsplit("-", 1)[-1]) if ckpt.name.rsplit("-", 1)[-1].isdigit() else self.step
        self.checkpoints.append({"name": ckpt.name, "step": step, "tree_sha256": digest, "files": len(files)})
        log(f"verified checkpoint {ckpt.name} tree_sha256={digest[:16]}…")
        mirror(self.args_output(), self.args.mirror_uri)

    def args_output(self) -> Path:
        return Path(self.args.output)

    def heartbeat(self) -> None:
        with self._lock:
            self._scan_checkpoints()
            info = {"job_id": self.args.job_id, "attempt_id": self.args.attempt_id, "step": self.step,
                    "elapsed_s": round(time.monotonic() - self.started, 1),
                    "checkpoint": self.checkpoints[-1]["name"] if self.checkpoints else None,
                    "checkpointed_tokens": self.checkpointed_tokens(), "ts": time.time()}
            atomic_write_json(self.args_output() / "heartbeat.json", info)
            emit("GPUGRAB_HEARTBEAT", info)

    def interrupt(self, reason: str) -> None:
        if self.proc and self.proc.poll() is None:
            self.stop_reason = self.stop_reason or reason
            log(f"stopping trainer: {reason}")
            # SIGINT -> trainer's KeyboardInterrupt path; partial updates are
            # never saved, the last committed checkpoint stays resumable.
            os.killpg(self.proc.pid, signal.SIGINT)

    def run(self) -> int:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(self.cwd)}
        self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, start_new_session=True)
        done = threading.Event()

        def ticker():
            deadline = self.args.max_seconds - DEADLINE_GRACE_SECONDS if self.args.max_seconds else None
            killed_at = None
            while not done.wait(HEARTBEAT_SECONDS if not self.args.fast_heartbeat else 0.2):
                self.heartbeat()
                elapsed = time.monotonic() - self.started
                if deadline is not None and elapsed >= deadline and killed_at is None:
                    self.interrupt(f"max-seconds deadline ({self.args.max_seconds}s) reached")
                    killed_at = elapsed
                if killed_at is not None and elapsed - killed_at > DEADLINE_GRACE_SECONDS and self.proc.poll() is None:
                    os.killpg(self.proc.pid, signal.SIGKILL)

        t = threading.Thread(target=ticker, daemon=True)
        t.start()
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            print(line, end="", flush=True)
            s = line.strip()
            if s.startswith("{") and '"step"' in s:
                try:
                    rec = json.loads(s)
                    self.step = int(rec.get("step", self.step))
                    self.tokens_by_step[self.step] = int(rec.get("tokens", 0))
                except (ValueError, TypeError):
                    pass
        self.proc.stdout.close()
        code = self.proc.wait()
        done.set()
        t.join(timeout=5)
        self.heartbeat()
        return code


# -------------------------------------------------------------------- main
def parse_args(argv: list[str]):
    if argv and argv[0] == "--":  # `colab run script -- args` forwards the separator verbatim
        argv = argv[1:]
    passthrough: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output", required=True, help="run directory (Drive path, local path)")
    p.add_argument("--job-id", default="manual")
    p.add_argument("--attempt-id", default="a1")
    p.add_argument("--resume", default="latest", help="'latest', 'none' or a checkpoint directory")
    p.add_argument("--min-vram-gib", type=float, default=20.0)
    p.add_argument("--min-ram-gib", type=float, default=24.0)
    p.add_argument("--min-disk-gib", type=float, default=60.0)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--checkpoint-every-seconds", type=int, default=300)
    p.add_argument("--max-seconds", type=int, default=0, help="hard wall-clock deadline (0 = none)")
    p.add_argument("--code-dir", default="/content/openchoice")
    p.add_argument("--code-tarball", default="")
    p.add_argument("--code-sha256", default="")
    p.add_argument("--repo-url", default="")
    p.add_argument("--repo-ref", default="v2")
    p.add_argument("--mirror-uri", default="", help="gs:// or path to mirror the run directory to")
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--extra-package", action="append", default=[])
    p.add_argument("--dry-run", action="store_true", help="probe + print the command, do not install/train")
    p.add_argument("--fast-heartbeat", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--args-json", default="", help="read arguments from a JSON list file (GCE startup)")
    args = p.parse_args(argv)
    return args, passthrough


def resolve_argv(argv: list[str] | None) -> list[str]:
    if argv is not None:
        return argv
    env = os.environ.get("GPUGRAB_ARGS")
    if env:
        return json.loads(env)
    raw = sys.argv[1:]
    if "--args-json" in raw:
        path = raw[raw.index("--args-json") + 1]
        rest = [a for i, a in enumerate(raw) if a != "--args-json" and (i == 0 or raw[i - 1] != "--args-json")]
        return rest + json.loads(Path(path).read_text())
    return raw


def main(argv: list[str] | None = None) -> int:
    args, passthrough = parse_args(resolve_argv(argv))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    facts = probe_hardware()
    emit("GPUGRAB_FACTS", facts)
    short = shortfalls(facts, args)
    receipt = {"schema": "gpugrab-receipt-v1", "job_id": args.job_id, "attempt_id": args.attempt_id,
               "mode": args.mode, "facts": facts, "started_at": started}
    if short:
        receipt.update(exit_code=3, error="hardware below floor: " + "; ".join(short), finished_at=time.time())
        write_receipt(out, args, receipt)
        log(receipt["error"])
        return 3
    code = prepare_code(args) if not args.dry_run or args.code_tarball or args.repo_url else Path(args.code_dir)
    probe = supports_flag if not args.dry_run else (lambda *_: True)
    cmd = build_command(args, code, out, passthrough, probe=probe)
    receipt["command"] = cmd
    if args.dry_run:
        emit("GPUGRAB_PLAN", {"command": cmd, "facts": facts})
        return 0
    if not args.skip_install:
        receipt["installed"] = install_deps(code, args.extra_package, passthrough)
    data_hashes = {}
    for flag in ("--data", "--replay", "--teacher-targets"):
        if flag in passthrough:
            f = Path(passthrough[passthrough.index(flag) + 1])
            f = f if f.is_absolute() else code / f
            if f.is_file():
                data_hashes[flag.lstrip("-")] = sha256_file(f)
    receipt["data_hashes"] = data_hashes
    sup = Supervisor(args, out, cmd, code)
    previous = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}
    for s in previous:
        try:
            signal.signal(s, lambda signum, _f: sup.interrupt(f"signal {signum}"))
        except ValueError:  # not in main thread (e.g. some kernels)
            pass
    try:
        rc = sup.run()
    finally:
        for s, h in previous.items():
            try:
                signal.signal(s, h)
            except ValueError:
                pass
    final = latest_checkpoint(out / "run") if args.mode != "e0" else None
    if final is not None:
        digest, files = tree_sha256(final)
        receipt["latest_checkpoint"] = {"name": final.name, "tree_sha256": digest, "files": files}
    receipt.update(exit_code=rc, stop_reason=sup.stop_reason, last_step=sup.step,
                   checkpoints=sup.checkpoints, checkpointed_tokens=sup.checkpointed_tokens(),
                   finished_at=time.time())
    write_receipt(out, args, receipt)
    # Budget/deadline stops are a clean outcome: the checkpoint is committed.
    return 0 if rc == 0 or (sup.stop_reason and final is not None) else rc


def write_receipt(out: Path, args, receipt: dict) -> dict:
    sealed = seal(receipt)
    atomic_write_json(out / f"receipt-{args.attempt_id}.json", sealed)
    mirror(out, args.mirror_uri)
    emit("GPUGRAB_RECEIPT", {k: sealed[k] for k in sealed if k not in ("installed",)})
    return sealed


if __name__ == "__main__":
    status = main()
    if "ipykernel" in sys.modules and not os.environ.get("GPUGRAB_ALLOW_EXIT"):
        # `colab exec` runs this file inside the kernel: never SystemExit the
        # kernel; surface failures as an exception so the CLI exits non-zero.
        print(f"GPUGRAB_EXIT {status}", flush=True)
        if status:
            raise RuntimeError(f"colab_train_runner failed with status {status}")
    else:
        sys.exit(status)
