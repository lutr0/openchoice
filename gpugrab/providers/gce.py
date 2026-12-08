"""Compute Engine Spot / Flex-Start overflow provider (official ``gcloud`` only).

Only eligible when the spec sets ``allow_gce_overflow: true`` AND
``max_usd > 0``.  Every VM is created with:

* ``--provisioning-model=SPOT --instance-termination-action=DELETE
  --maintenance-policy=TERMINATE --max-run-duration=<budget hours>`` (Spot,
  regional multi-zone ``instances bulk create --target-distribution-shape=ANY``)
  or ``--provisioning-model=FLEX_START --request-valid-for-duration=...
  --max-run-duration=... --instance-termination-action=DELETE`` (Flex-Start).
* Least-privilege scopes (``devstorage.read_write`` + ``logging.write`` only,
  never ``cloud-platform``), no network tags (so no ingress firewall rules
  apply) and no port bindings.
* Labels ``grabber=openchoice,job=<id>,attempt=<a>,ttl=<epoch>``; cleanup is
  strictly label-scoped.
* A startup script that installs a 15-minute idle-GPU + hard-TTL watchdog
  (systemd timer -> ``shutdown -h now``), downloads the code tarball, runs the
  training runner and shuts the VM down when done.  A guest shutdown leaves a
  TERMINATED VM (GPU no longer billed, disk still billed); the controller and
  ``gpugrab cleanup`` delete it by label.
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from ..spec import GCE_MACHINES, LOGGING_WRITE_SCOPE, STORAGE_RW_SCOPE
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
)
from .colab import REPO_ROOT, CmdResult, Runner, subprocess_runner

LABEL_KEY, LABEL_VALUE = "grabber", "openchoice"

WATCHDOG_STARTUP_SCRIPT = r"""#!/bin/bash
# gpugrab startup script: idle-GPU + TTL watchdog, then run the job once.
set -uo pipefail
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
md() { curl -sf -H 'Metadata-Flavor: Google' "$MD/$1"; }
mkdir -p /var/lib/gpugrab /opt/gpugrab
cat >/usr/local/bin/gpugrab-watchdog <<'WATCHDOG'
#!/bin/bash
# Runs every minute.  Shuts down after 15 consecutive idle-GPU minutes or at TTL.
MD=http://metadata.google.internal/computeMetadata/v1/instance/attributes
TTL=$(curl -sf -H 'Metadata-Flavor: Google' "$MD/gpugrab-ttl" || echo 0)
NOW=$(date +%s)
if [ "$TTL" -gt 0 ] && [ "$NOW" -ge "$TTL" ]; then shutdown -h now "gpugrab: ttl reached"; exit 0; fi
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
UTIL=${UTIL:-0}
N=$(cat /var/lib/gpugrab/idle_minutes 2>/dev/null || echo 0)
if [ "$UTIL" -lt 5 ]; then N=$((N + 1)); else N=0; fi
echo "$N" > /var/lib/gpugrab/idle_minutes
if [ "$N" -ge 15 ]; then shutdown -h now "gpugrab: GPU idle for 15 minutes"; fi
WATCHDOG
chmod 0755 /usr/local/bin/gpugrab-watchdog
cat >/etc/systemd/system/gpugrab-watchdog.service <<'UNIT'
[Unit]
Description=gpugrab idle-GPU watchdog
[Service]
Type=oneshot
ExecStart=/usr/local/bin/gpugrab-watchdog
UNIT
cat >/etc/systemd/system/gpugrab-watchdog.timer <<'UNIT'
[Unit]
Description=gpugrab idle-GPU watchdog timer
[Timer]
OnBootSec=5min
OnUnitActiveSec=1min
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl enable --now gpugrab-watchdog.timer
if [ -f /var/lib/gpugrab/started ]; then exit 0; fi   # never re-run the job on reboot
touch /var/lib/gpugrab/started
cd /opt/gpugrab
gcloud storage cp "$(md gpugrab-code-uri)" code.tar.gz && tar xzf code.tar.gz
md gpugrab-args > args.json
python3 scripts/colab_train_runner.py --args-json args.json --code-dir /opt/gpugrab \
  > /var/log/gpugrab-runner.log 2>&1
gcloud storage cp /var/log/gpugrab-runner.log "$(md gpugrab-log-uri)" || true
shutdown -h now "gpugrab: job finished"
"""

_CAPACITY = re.compile(r"ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|resource pool exhausted|"
                       r"STOCKOUT|currently unavailable|not enough capacity|Flex.?Start.*(not|could not).*fulfil",
                       re.I)
_QUOTA = re.compile(r"QUOTA_EXCEEDED|Quota '|quota exceeded|PERMISSION_DENIED|Required '[a-z.]+' permission|"
                    r"not available in zone|is not supported for", re.I)
_AUTH = re.compile(r"Reauthentication|do not currently have an active account|gcloud auth login", re.I)


def classify_gcloud_failure(text: str) -> ProviderError:
    if _AUTH.search(text):
        return AuthError("gcloud is not authenticated; run `gcloud auth login`")
    if _CAPACITY.search(text):
        return CapacityUnavailableError(text.strip()[-400:])
    if _QUOTA.search(text):
        return EntitlementError(text.strip()[-400:])
    if re.search(r"timed out|deadline exceeded", text, re.I):
        return AmbiguousTimeoutError(text.strip()[-400:])
    return ProviderError(text.strip()[-400:] or "gcloud failed")


def _hours_flag(hours: float) -> str:
    return f"{max(1, int(hours * 60))}m"


class GceProvider(GpuProvider):
    def __init__(self, project: str, provisioning: str = "SPOT", runner: Runner | None = None, *,
                 gcloud: str | None = None, timeout: float = 900.0, poll_seconds: float = 60.0,
                 clock=time.time, sleep=time.sleep, repo_root: Path = REPO_ROOT):
        if provisioning not in ("SPOT", "FLEX_START"):
            raise ValueError("provisioning must be SPOT or FLEX_START")
        self.project = project
        self.provisioning = provisioning
        self.name = "gce_spot" if provisioning == "SPOT" else "gce_flex"
        self.runner = runner or subprocess_runner
        self.gcloud = gcloud or shutil.which("gcloud") or "gcloud"
        self.timeout = timeout
        self.poll = poll_seconds
        self.clock = clock
        self.sleep = sleep
        self.repo_root = Path(repo_root)

    # --------------------------------------------------------------- utils
    def _run(self, args: list[str], timeout: float | None = None, check: bool = True) -> CmdResult:
        res = self.runner([self.gcloud, *args], timeout or self.timeout, {"CLOUDSDK_CORE_DISABLE_PROMPTS": "1"})
        if check and res.returncode != 0:
            raise classify_gcloud_failure(res.text)
        return res

    def labels(self, req: AllocationRequest, ttl_epoch: int) -> dict[str, str]:
        return {LABEL_KEY: LABEL_VALUE, "job": req.job_id, "attempt": req.attempt_id, "ttl": str(ttl_epoch)}

    @staticmethod
    def scopes(spec) -> str:
        scopes = spec.canonical_scopes()
        if any("cloud-platform" in s for s in scopes):  # defense in depth; spec.validate rejects too
            raise EntitlementError("refusing cloud-platform scope")
        return ",".join(scopes or [STORAGE_RW_SCOPE, LOGGING_WRITE_SCOPE])

    def _code_uri(self, spec, req) -> str:
        return f"{spec.checkpoint_uri.rstrip('/')}/code/{req.resource_name}.tar.gz"

    def create_cmd(self, req: AllocationRequest, spec, *, ttl_epoch: int, startup_path: str,
                   args_path: str) -> list[str]:
        machine = GCE_MACHINES[req.tier]
        zones = spec.gce_zones
        region = zones[0].rsplit("-", 1)[0]
        labels = ",".join(f"{k}={v}" for k, v in self.labels(req, ttl_epoch).items())
        common = [
            f"--project={self.project}",
            f"--machine-type={machine.machine_type}",
            f"--max-run-duration={_hours_flag(req.hours)}",
            "--instance-termination-action=DELETE",
            "--maintenance-policy=TERMINATE",
            f"--image-family={spec.gce_image_family}",
            f"--image-project={spec.gce_image_project}",
            f"--boot-disk-size={spec.gce_boot_disk_gib}GB",
            f"--scopes={self.scopes(spec)}",
            f"--labels={labels}",
            "--metadata=install-nvidia-driver=True,enable-oslogin=TRUE,"
            f"gpugrab-ttl={ttl_epoch},gpugrab-job={req.job_id},gpugrab-code-uri={self._code_uri(spec, req)},"
            f"gpugrab-log-uri={spec.checkpoint_uri.rstrip('/')}/logs/{req.resource_name}.log",
            f"--metadata-from-file=startup-script={startup_path},gpugrab-args={args_path}",
        ]
        if spec.gce_service_account:
            common.append(f"--service-account={spec.gce_service_account}")
        if machine.accelerator:
            common.append(f"--accelerator={machine.accelerator}")
        if self.provisioning == "SPOT":
            return [self.gcloud, "compute", "instances", "bulk", "create",
                    f"--predefined-names={req.resource_name}", "--count=1", f"--region={region}",
                    "--target-distribution-shape=ANY",
                    "--location-policy=" + ",".join(f"{z}=allow" for z in zones),
                    "--provisioning-model=SPOT", *common]
        zone = req.labels.get("zone") or zones[0]
        return [self.gcloud, "compute", "instances", "create", req.resource_name, f"--zone={zone}",
                "--provisioning-model=FLEX_START", f"--request-valid-for-duration={spec.gce_request_valid_for}",
                "--reservation-affinity=none", *common]

    def runner_args(self, req: AllocationRequest, spec) -> list[str]:
        return ["--job-id", spec.job_id, "--attempt-id", req.attempt_id,
                "--output", "/opt/gpugrab/run", "--mirror-uri", spec.checkpoint_uri, "--resume", "latest",
                "--min-vram-gib", str(spec.min_vram_gib), "--min-ram-gib", str(spec.min_ram_gib),
                "--min-disk-gib", str(spec.min_disk_gib),
                "--checkpoint-every", str(spec.checkpoint_every_steps),
                "--checkpoint-every-seconds", str(spec.checkpoint_every_seconds),
                "--max-seconds", str(int(req.hours * 3600)), *spec.script_args]

    def plan_commands(self, req: AllocationRequest, spec) -> list[list[str]]:
        ttl = int(self.clock() + req.hours * 3600 + 900)
        g = self.gcloud
        return [
            [g, "storage", "cp", "<openchoice-src.tar.gz>", self._code_uri(spec, req)],
            self.create_cmd(req, spec, ttl_epoch=ttl, startup_path="<gpugrab-startup.sh>",
                            args_path="<gpugrab-args.json>"),
            [g, "compute", "instances", "list", f"--project={self.project}",
             f"--filter=labels.{LABEL_KEY}={LABEL_VALUE} AND labels.job={req.job_id}", "--format=json"],
            [g, "compute", "instances", "delete", req.resource_name, "--zone=<zone>",
             f"--project={self.project}", "--quiet"],
        ]

    # ---------------------------------------------------------------- auth
    def auth_check(self) -> dict[str, Any]:
        info: dict[str, Any] = {"provider": self.name, "binary": self.gcloud,
                                "binary_found": bool(shutil.which(self.gcloud) or Path(self.gcloud).exists())}
        if not info["binary_found"]:
            info.update(ok=False, hint="install the Google Cloud CLI (gcloud)")
            return info
        res = self._run(["auth", "list", "--filter=status:ACTIVE", "--format=value(account)"], 60, check=False)
        info["account"] = res.stdout.strip()
        info["project"] = self.project
        info["ok"] = res.returncode == 0 and bool(info["account"])
        return info

    # -------------------------------------------------------------- create
    def create(self, req: AllocationRequest, spec) -> Allocation:
        found = self.lookup(req.resource_name)
        if found.exists:
            return Allocation(self.name, req.resource_name, req.tier, req.resource_name,
                              dict(found.details, adopted=True))
        ttl = int(self.clock() + req.hours * 3600 + 900)
        work = Path(tempfile.mkdtemp(prefix="gpugrab-gce-"))
        try:
            startup = work / "startup.sh"
            startup.write_text(WATCHDOG_STARTUP_SCRIPT)
            args = work / "args.json"
            args.write_text(json.dumps(self.runner_args(req, spec)))
            tarball = self._tarball(work)
            self._run(["storage", "cp", str(tarball), self._code_uri(spec, req)], 900)
            cmd = self.create_cmd(req, spec, ttl_epoch=ttl, startup_path=str(startup), args_path=str(args))
            res = self.runner(cmd, self.timeout, {"CLOUDSDK_CORE_DISABLE_PROMPTS": "1"})
        finally:
            shutil.rmtree(work, ignore_errors=True)
        if res.returncode != 0:
            if "already exists" in res.text:
                found = self.lookup(req.resource_name)
                if found.exists:
                    return Allocation(self.name, req.resource_name, req.tier, req.resource_name, dict(found.details))
            raise classify_gcloud_failure(res.text)
        found = self.lookup(req.resource_name)
        return Allocation(self.name, req.resource_name, req.tier, req.resource_name,
                          dict(found.details, ttl=ttl, request_id=req.request_id))

    def _tarball(self, work: Path) -> Path:
        import tarfile
        from .colab import CODE_PATHS
        out = work / "code.tar.gz"
        with tarfile.open(out, "w:gz") as tar:
            for rel in CODE_PATHS:
                p = self.repo_root / rel
                if p.exists():
                    tar.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        return out

    def _list(self, filt: str) -> list[dict[str, Any]]:
        res = self._run(["compute", "instances", "list", f"--project={self.project}", f"--filter={filt}",
                         "--format=json"], 120)
        try:
            return json.loads(res.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise ProviderError(f"unparseable gcloud output: {res.stdout[:200]!r}") from exc

    def lookup(self, resource_name: str) -> LookupResult:
        rows = self._list(f"name={resource_name} AND labels.{LABEL_KEY}={LABEL_VALUE}")
        for r in rows:
            if r.get("name") == resource_name:
                zone = str(r.get("zone", "")).rsplit("/", 1)[-1]
                mtype = str(r.get("machineType", "")).rsplit("/", 1)[-1]
                return LookupResult(True, r.get("status", ""), mtype, {"zone": zone, "labels": r.get("labels", {})})
        return LookupResult(False)

    def validate_runtime(self, alloc: Allocation, spec) -> RuntimeFacts:
        found = self.lookup(alloc.resource_name)
        if not found.exists:
            raise PreemptedError(f"{alloc.resource_name} vanished before validation")
        m = next((m for m in GCE_MACHINES.values() if m.machine_type == found.tier), None)
        if m is None:
            raise ProviderError(f"{alloc.resource_name} has unexpected machine type {found.tier}")
        # The in-VM runner re-measures with nvidia-smi and exits non-zero on
        # any shortfall; this is the static allowlist check.
        return RuntimeFacts(m.gpu, m.vram_gib, m.ram_gib, float(spec.gce_boot_disk_gib) * 0.8)

    def _cat(self, uri: str) -> dict[str, Any] | None:
        res = self._run(["storage", "cat", uri], 120, check=False)
        if res.returncode != 0:
            return None
        try:
            return json.loads(res.stdout)
        except json.JSONDecodeError:
            return None

    def run(self, alloc: Allocation, spec, heartbeat) -> RunResult:
        base = spec.checkpoint_uri.rstrip("/")
        attempt = alloc.details.get("attempt_id", spec.attempt_id)
        result = RunResult(exit_code=-1)
        while True:
            found = self.lookup(alloc.resource_name)
            beat = self._cat(f"{base}/heartbeat.json")
            if beat:
                result.last_step = int(beat.get("step", result.last_step))
                result.checkpointed_tokens = int(beat.get("checkpointed_tokens", result.checkpointed_tokens))
                if heartbeat(beat) is False:
                    self.release(alloc.resource_name)
                    result.exit_code = 0
                    return result
            if not found.exists or found.state in ("TERMINATED", "STOPPING", "STOPPED", "SUSPENDED"):
                receipt = self._cat(f"{base}/receipt-{attempt}.json")
                if receipt:
                    result.receipt = receipt
                    result.exit_code = int(receipt.get("exit_code", 0))
                    result.checkpointed_tokens = int(receipt.get("checkpointed_tokens", 0))
                    return result
                raise PreemptedError(f"{alloc.resource_name} is {found.state or 'gone'} without a receipt")
            self.sleep(self.poll)

    def release(self, resource_name: str) -> None:
        found = self.lookup(resource_name)
        if not found.exists:
            return
        self._run(["compute", "instances", "delete", resource_name, f"--zone={found.details['zone']}",
                   f"--project={self.project}", "--quiet"], 900)

    def list_owned(self, job_id: str | None = None) -> list[str]:
        filt = f"labels.{LABEL_KEY}={LABEL_VALUE}" + (f" AND labels.job={job_id}" if job_id else "")
        return [r["name"] for r in self._list(filt)
                if r.get("labels", {}).get(LABEL_KEY) == LABEL_VALUE
                and (job_id is None or r.get("labels", {}).get("job") == job_id)]

    def list_expired(self, now: float | None = None) -> list[str]:
        now = self.clock() if now is None else now
        out = []
        for r in self._list(f"labels.{LABEL_KEY}={LABEL_VALUE}"):
            ttl = r.get("labels", {}).get("ttl", "")
            if ttl.isdigit() and int(ttl) <= now:
                out.append(r["name"])
        return out
