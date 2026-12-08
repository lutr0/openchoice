"""Colab provider built on the official ``googlecolab/google-colab-cli``.

Only documented CLI commands are used: ``colab usage``, ``colab sessions``,
``colab new -s <owned-name> --gpu <GPU>``, ``colab drivemount``,
``colab upload``, ``colab exec``, ``colab run`` (plan alternative) and
``colab stop -s <owned-name>``.  Passing ``public_api=True`` adds the CLI's
``--public-api`` global flag so requests go to the consumer Colab REST API
(``colaboratory.googleapis.com/v1beta``) instead of the legacy tunnel.

The CLI's own assignment retry loop is disabled (``COLAB_CLI_ASSIGN_RETRIES=0``)
so the controller alone owns backoff and failover policy.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..budget import ColabSession, ColabUsage, parse_colab_sessions, parse_colab_usage
from .base import (
    Allocation,
    AllocationRequest,
    AmbiguousTimeoutError,
    AuthError,
    CapacityUnavailableError,
    EntitlementError,
    GpuProvider,
    LookupResult,
    PreemptedError,
    ProviderError,
    RunResult,
    RuntimeFacts,
    TooManyAssignmentsError,
)

OWNED_PREFIX = "gpugrab-"
REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_PATHS = ("openchoice", "decision_training", "bench", "scripts", "patches", "examples", "pyproject.toml", "uv.lock")

PROBE_CODE = r'''
import json, os, shutil, subprocess
facts = {"gpu_name": "", "vram_gib": 0.0, "ram_gib": 0.0, "disk_free_gib": 0.0}
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    name, mem = [x.strip() for x in out[0].split(",")]
    facts["gpu_name"], facts["vram_gib"] = name, float(mem) / 1024.0
except Exception as exc:
    facts["gpu_error"] = repr(exc)
with open("/proc/meminfo") as fh:
    for line in fh:
        if line.startswith("MemTotal:"):
            facts["ram_gib"] = int(line.split()[1]) / 1024.0 ** 2
facts["disk_free_gib"] = shutil.disk_usage("/content" if os.path.isdir("/content") else "/").free / 2.0 ** 30
print("GPUGRAB_FACTS " + json.dumps(facts), flush=True)
'''


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def text(self) -> str:
        return f"{self.stdout}\n{self.stderr}"


Runner = Callable[[list[str], float, dict[str, str]], CmdResult]


def subprocess_runner(cmd: list[str], timeout: float, env: dict[str, str]) -> CmdResult:
    """Non-interactive: stdin is /dev/null, so an OAuth prompt fails fast
    instead of hanging."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, env={**os.environ, **env})
    except subprocess.TimeoutExpired as exc:
        raise AmbiguousTimeoutError(f"{' '.join(cmd[:3])} timed out after {timeout}s") from exc
    return CmdResult(p.returncode, p.stdout or "", p.stderr or "")


def find_colab_binary() -> str | None:
    found = shutil.which("colab")
    if found:
        return found
    local = Path.home() / ".local/bin/colab"
    return str(local) if local.exists() else None


_AUTH = re.compile(r"To authorize colab-cli|Enter the authorization code|not authenticated|invalid_grant", re.I)
_HTTP = re.compile(r"HTTP (\d{3})")


def classify_http_status(status: int, message: str = "") -> ProviderError:
    """Map Colab REST API status codes to typed errors."""
    if status == 412:
        return TooManyAssignmentsError(message or "HTTP 412: too many assignments / precondition failed")
    if status in (400, 403):
        return EntitlementError(message or f"HTTP {status}: no entitlement/quota for this accelerator")
    if status == 401:
        return AuthError(message or "HTTP 401: not authenticated")
    if status in (429, 502, 503, 504):
        return CapacityUnavailableError(message or f"HTTP {status}: capacity unavailable")
    return ProviderError(message or f"HTTP {status}")


def classify_cli_failure(text: str) -> ProviderError:
    """Map google-colab-cli error text (commands/session.py) to typed errors."""
    if _AUTH.search(text):
        return AuthError("colab CLI is not authenticated; run `colab usage` interactively once "
                         "(or use --auth adc after `gcloud auth application-default login`)")
    if "precondition failed" in text or "TooManyAssignments" in text or "HTTP 412" in text:
        return TooManyAssignmentsError(text.strip()[-400:])
    if "Backend rejected accelerator" in text or "HTTP 400" in text or "entitlement" in text.lower():
        return EntitlementError(text.strip()[-400:])
    if "timed out" in text or "ReadTimeout" in text:
        return AmbiguousTimeoutError(text.strip()[-400:])
    m = _HTTP.search(text)
    if m:
        return classify_http_status(int(m.group(1)), text.strip()[-400:])
    if re.search(r"capacity|unavailable|stockout", text, re.I):
        return CapacityUnavailableError(text.strip()[-400:])
    return ProviderError(text.strip()[-400:] or "colab CLI failed")


class ColabProvider(GpuProvider):
    name = "colab"

    def __init__(self, binary: str | None = None, runner: Runner | None = None, *,
                 public_api: bool = False, auth: str | None = None, timeout: float = 300.0,
                 exec_idle_timeout: float = 900.0, repo_root: Path = REPO_ROOT):
        self.binary = binary or find_colab_binary() or "colab"
        self.runner = runner or subprocess_runner
        self.public_api = public_api
        self.auth = auth
        self.timeout = timeout
        self.exec_idle_timeout = exec_idle_timeout
        self.repo_root = Path(repo_root)
        # name -> (endpoints seen before create, accelerator).  Used to
        # attribute an orphaned "[?]" assignment after an ambiguous timeout.
        self._pending: dict[str, tuple[set[str], str]] = {}
        self._endpoints: dict[str, str] = {}

    # --------------------------------------------------------------- utils
    def _base(self) -> list[str]:
        cmd = [self.binary]
        if self.auth:
            cmd += ["--auth", self.auth]
        if self.public_api:
            cmd += ["--public-api"]
        return cmd

    def _env(self) -> dict[str, str]:
        return {"COLAB_CLI_ASSIGN_RETRIES": "0", "PYTHONUNBUFFERED": "1"}

    def _run(self, args: list[str], timeout: float | None = None, check: bool = True) -> CmdResult:
        res = self.runner(self._base() + args, timeout or self.timeout, self._env())
        if check and (res.returncode != 0 or _AUTH.search(res.text)):
            raise classify_cli_failure(res.text)
        return res

    def usage(self) -> ColabUsage:
        res = self._run(["usage"], timeout=60)
        try:
            return parse_colab_usage(res.text)
        except ValueError as exc:
            raise (AuthError(str(exc)) if "authenticated" in str(exc) else ProviderError(str(exc))) from exc

    def sessions(self) -> list[ColabSession]:
        res = self._run(["sessions"], timeout=60)
        return parse_colab_sessions(res.stdout)

    # ---------------------------------------------------------------- plan
    def new_cmd(self, name: str, gpu: str) -> list[str]:
        return self._base() + ["new", "-s", name, "--gpu", gpu]

    def plan_commands(self, req: AllocationRequest, spec) -> list[list[str]]:
        b = self._base()
        runner_args = self.runner_args(req, spec)
        cmds = [b + ["usage"], b + ["sessions"], self.new_cmd(req.resource_name, req.tier),
                b + ["exec", "-s", req.resource_name, "-f", "<gpugrab-probe.py>"]]
        if spec.checkpoint_uri.startswith("/content/drive"):
            cmds.append(b + ["drivemount", "-s", req.resource_name, "/content/drive"])
        cmds += [b + ["upload", "-s", req.resource_name, "<openchoice-src.tar.gz>", "/content/openchoice-src.tar.gz"],
                 b + ["exec", "-s", req.resource_name, "-f", spec.script_path, "--timeout",
                      str(int(self.exec_idle_timeout)), "--env", "GPUGRAB_ARGS=" + json.dumps(runner_args)],
                 b + ["stop", "-s", req.resource_name], b + ["sessions"]]
        return cmds

    def ephemeral_run_cmd(self, req: AllocationRequest, spec) -> list[str]:
        """Equivalent one-shot form (auto-released by the CLI)."""
        return self._base() + ["run", "-s", req.resource_name, "--gpu", req.tier, spec.script_path, "--",
                               *self.runner_args(req, spec)]

    def runner_args(self, req: AllocationRequest, spec) -> list[str]:
        return ["--job-id", spec.job_id, "--attempt-id", req.attempt_id,
                "--output", spec.checkpoint_uri, "--resume", "latest",
                "--min-vram-gib", str(spec.min_vram_gib), "--min-ram-gib", str(spec.min_ram_gib),
                "--min-disk-gib", str(spec.min_disk_gib),
                "--checkpoint-every", str(spec.checkpoint_every_steps),
                "--checkpoint-every-seconds", str(spec.checkpoint_every_seconds),
                "--max-seconds", str(int(req.hours * 3600)),
                "--code-tarball", "/content/openchoice-src.tar.gz", *spec.script_args]

    # ---------------------------------------------------------------- auth
    def auth_check(self) -> dict[str, Any]:
        info: dict[str, Any] = {"provider": self.name, "binary": self.binary,
                                "binary_found": bool(shutil.which(self.binary) or Path(self.binary).exists())}
        if not info["binary_found"]:
            info.update(ok=False, hint="install: uv tool install google-colab-cli")
            return info
        try:
            u = self.usage()
            info.update(ok=True, balance_cu=u.balance_cu, rate_cu_per_hour=u.rate_cu_per_hour,
                        active_assignments=u.active_assignments)
        except AuthError as exc:
            info.update(ok=False, authenticated=False, error=str(exc))
        except ProviderError as exc:
            info.update(ok=False, error=str(exc))
        return info

    # -------------------------------------------------------------- create
    def create(self, req: AllocationRequest, spec) -> Allocation:
        existing = self.lookup(req.resource_name)
        if existing.exists:  # idempotent on the owned name
            return Allocation(self.name, req.resource_name, existing.tier or req.tier, req.resource_name,
                              dict(existing.details, adopted=True))
        before = {s.endpoint for s in self.sessions()}
        self._pending[req.resource_name] = (before, req.tier)
        res = self.runner(self.new_cmd(req.resource_name, req.tier), self.timeout, self._env())
        if res.returncode != 0 or "Session READY" not in res.stdout:
            raise classify_cli_failure(res.text)
        self._pending.pop(req.resource_name, None)
        return Allocation(self.name, req.resource_name, req.tier, req.resource_name, {"request_id": req.request_id})

    def lookup(self, resource_name: str) -> LookupResult:
        sessions = self.sessions()
        for s in sessions:
            if s.name == resource_name:
                self._endpoints[resource_name] = s.endpoint
                return LookupResult(True, s.status or "RUNNING", s.hardware, {"endpoint": s.endpoint})
        pending = self._pending.get(resource_name)
        if pending:
            before, tier = pending
            orphans = [s for s in sessions if s.name == "?" and s.endpoint not in before
                       and (not s.hardware or s.hardware.upper().startswith(tier.upper()))]
            if len(orphans) == 1:
                self._endpoints[resource_name] = orphans[0].endpoint
                return LookupResult(True, "ORPHAN", orphans[0].hardware,
                                    {"endpoint": orphans[0].endpoint, "orphan": True})
        return LookupResult(False)

    # ------------------------------------------------------------ validate
    def validate_runtime(self, alloc: Allocation, spec) -> RuntimeFacts:
        with tempfile.NamedTemporaryFile("w", suffix="-gpugrab-probe.py", delete=False) as fh:
            fh.write(PROBE_CODE)
            probe = fh.name
        try:
            res = self._run(["exec", "-s", alloc.resource_name, "-f", probe, "--timeout", "120"], timeout=300)
        finally:
            os.unlink(probe)
        return parse_facts(res.stdout)

    # ----------------------------------------------------------------- run
    def build_code_tarball(self) -> Path:
        out = Path(tempfile.mkdtemp(prefix="gpugrab-")) / "openchoice-src.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            for rel in CODE_PATHS:
                p = self.repo_root / rel
                if p.exists():
                    tar.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        return out

    def run(self, alloc: Allocation, spec, heartbeat) -> RunResult:
        name = alloc.resource_name
        if spec.checkpoint_uri.startswith("/content/drive"):
            self._run(["drivemount", "-s", name, "/content/drive"], timeout=600)
        tarball = self.build_code_tarball()
        try:
            self._run(["upload", "-s", name, str(tarball), "/content/openchoice-src.tar.gz"], timeout=900)
        finally:
            shutil.rmtree(tarball.parent, ignore_errors=True)
        req = AllocationRequest(spec.job_id, alloc.details.get("attempt_id", spec.attempt_id), "", name,
                                alloc.tier, float(alloc.details.get("hours", spec.max_hours)))
        cmd = self._base() + ["exec", "-s", name, "-f", str(self.repo_root / spec.script_path), "--timeout",
                              str(int(self.exec_idle_timeout)), "--env",
                              "GPUGRAB_ARGS=" + json.dumps(self.runner_args(req, spec))]
        result = RunResult(exit_code=-1)
        stop = threading.Event()

        def on_line(line: str) -> None:
            if line.startswith("GPUGRAB_HEARTBEAT "):
                info = json.loads(line.split(" ", 1)[1])
                result.last_step = int(info.get("step", result.last_step))
                result.checkpointed_tokens = int(info.get("checkpointed_tokens", result.checkpointed_tokens))
                if heartbeat(info) is False:
                    stop.set()
            elif line.startswith("GPUGRAB_RECEIPT "):
                result.receipt = json.loads(line.split(" ", 1)[1])
                result.checkpointed_tokens = int(result.receipt.get("checkpointed_tokens", 0))

        result.exit_code = self._stream(cmd, on_line, stop)
        if result.exit_code != 0 and not result.receipt:
            if not self.lookup(name).exists:
                raise PreemptedError(f"Colab runtime {name} disappeared during training")
            if stop.is_set():
                return result
            raise ProviderError(f"training exited with {result.exit_code}")
        return result

    def _stream(self, cmd: list[str], on_line: Callable[[str], None], stop: threading.Event) -> int:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                stdin=subprocess.DEVNULL, env={**os.environ, **self._env()})
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            try:
                on_line(line.strip())
            except (ValueError, json.JSONDecodeError):
                pass
            if stop.is_set():
                # Hard stop is safe: checkpoints are committed atomically, so
                # the last verified generation is intact.
                proc.terminate()
                break
        return proc.wait()

    # ------------------------------------------------------------- release
    def release(self, resource_name: str) -> None:
        target = resource_name
        found = self.lookup(resource_name)
        if not found.exists:
            return
        if found.details.get("orphan"):
            target = found.details["endpoint"]  # `colab stop -s` accepts an endpoint
        res = self.runner(self._base() + ["stop", "-s", target], self.timeout, self._env())
        if res.returncode != 0 and "not found" not in res.text:
            raise classify_cli_failure(res.text)

    def verify_released(self, resource_name: str) -> bool:
        ok = not self.lookup(resource_name).exists
        if ok:
            self._pending.pop(resource_name, None)
        return ok

    def list_owned(self, job_id: str | None = None) -> list[str]:
        prefix = f"{OWNED_PREFIX}{job_id}-" if job_id else OWNED_PREFIX
        return [s.name for s in self.sessions() if s.name.startswith(prefix)]


def parse_facts(text: str) -> RuntimeFacts:
    for line in text.splitlines():
        if line.startswith("GPUGRAB_FACTS "):
            d = json.loads(line.split(" ", 1)[1])
            return RuntimeFacts(str(d.get("gpu_name", "")), float(d.get("vram_gib", 0)),
                                float(d.get("ram_gib", 0)), float(d.get("disk_free_gib", 0)))
    raise ProviderError("runtime probe produced no GPUGRAB_FACTS line")
