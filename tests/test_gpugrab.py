"""Offline tests for gpugrab (no network, no real Colab/GCE calls).

Run: uv run --group dev python -m unittest tests/test_gpugrab.py -v
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpugrab import cli  # noqa: E402
from gpugrab import lease as L  # noqa: E402
from gpugrab.budget import (  # noqa: E402
    BudgetGuard,
    ColabSession,
    ColabUsage,
    SharedAccountError,
    cost_per_checkpointed_mtok,
    parse_colab_sessions,
    parse_colab_usage,
)
from gpugrab.ckpt import CheckpointError, CheckpointManager, HeartbeatMonitor  # noqa: E402
from gpugrab.controller import Controller, NoCapacityError, backoff_delay  # noqa: E402
from gpugrab.lease import LeaseBusyError, LeaseManager, StaleFenceError  # noqa: E402
from gpugrab.providers.base import (  # noqa: E402
    AllocationRequest,
    AmbiguousTimeoutError,
    AuthError,
    BudgetExceededError,
    CapacityUnavailableError,
    EntitlementError,
    PreemptedError,
    RuntimeFacts,
    TooManyAssignmentsError,
)
from gpugrab.providers.colab import (  # noqa: E402
    CmdResult,
    ColabProvider,
    classify_cli_failure,
    classify_http_status,
    parse_facts,
)
from gpugrab.providers.fake import FakeProvider, SimulatedCrash, simulated_final_hash  # noqa: E402
from gpugrab.providers.gce import WATCHDOG_STARTUP_SCRIPT, GceProvider, classify_gcloud_failure  # noqa: E402
from gpugrab.spec import (  # noqa: E402
    DEFAULT_GCE_SCOPES,
    LOGGING_WRITE_SCOPE,
    STORAGE_RW_SCOPE,
    SpecError,
    example_spec,
    load_spec,
    spec_from_dict,
)

USAGE_TEXT = "Current balance: 93.41 compute units\nUsage rate: 4.82/hr\nActive assignments: 1\n"
AUTH_PROMPT = ("To authorize colab-cli, visit this URL in any browser:\n\n  https://accounts.google.com/...\n"
               "Enter the authorization code: [colab] Warning: failed to fetch compute-unit info: EOF")


def load_runner():
    spec = importlib.util.spec_from_file_location("colab_train_runner", ROOT / "scripts/colab_train_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tmp(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.state = self.tmp / "state"
        self.ckpt = self.tmp / "ckpt"

    def tearDown(self):
        self._td.cleanup()

    def spec(self, **kw):
        base = dict(checkpoint_uri=str(self.ckpt), dry_run=False, gpu_preferences=["L4", "A100"],
                    allowed_providers=["colab"], checkpoint_every_steps=25)
        base.update(kw)
        return example_spec(**base)

    def controller(self, spec, providers, sleeps=None, seed=0):
        sleeps = [] if sleeps is None else sleeps
        return Controller(spec, self.state, providers, sleep=sleeps.append, rng=random.Random(seed),
                          log=lambda *_: None)


# ---------------------------------------------------------------- spec
class SpecTests(Tmp):
    def test_safe_defaults(self):
        s = example_spec()
        self.assertTrue(s.dry_run)
        self.assertEqual(s.max_usd, 0.0)
        self.assertEqual(s.max_cu, 50.0)
        self.assertEqual(s.max_hours, 4.0)
        self.assertFalse(s.allow_gce_overflow)
        self.assertEqual(s.gce_scopes, DEFAULT_GCE_SCOPES)
        self.assertEqual(s.eligible_providers(), ["colab"])  # GCE gated off by default
        self.assertEqual(s.gce_gate_reason(), "allow_gce_overflow is false")

    def test_rejects_cloud_platform_scope(self):
        for scope in ("https://www.googleapis.com/auth/cloud-platform", "cloud-platform"):
            with self.assertRaisesRegex(SpecError, "cloud-platform"):
                example_spec(gce_scopes=[STORAGE_RW_SCOPE, scope])
        with self.assertRaisesRegex(SpecError, "allowlist"):
            example_spec(gce_scopes=["https://www.googleapis.com/auth/compute"])
        self.assertEqual(example_spec(gce_scopes=["storage-rw", "logging-write"]).canonical_scopes(),
                         [STORAGE_RW_SCOPE, LOGGING_WRITE_SCOPE])

    def test_rejects_unbounded_spend(self):
        for bad in (dict(max_hours=0.0), dict(max_hours=-1.0), dict(max_cu=0.0), dict(max_cu=float("nan")),
                    dict(max_hours=float("inf")), dict(max_usd=-5.0)):
            with self.subTest(bad=bad), self.assertRaises(SpecError):
                example_spec(**bad)

    def test_rejects_all_interface_bindings(self):
        for bad in (dict(port_bindings=["0.0.0.0:8000:8000"]), dict(port_bindings=["8000:8000"]),
                    dict(script_args=["--host", "0.0.0.0"]), dict(script_args=["--bind=0.0.0.0:80"])):
            with self.subTest(bad=bad), self.assertRaisesRegex(SpecError, "binds all interfaces|127.0.0.1"):
                example_spec(**bad)
        example_spec(port_bindings=["127.0.0.1:8000:8000"], script_args=["--host", "127.0.0.1"])

    def test_gce_requires_overflow_flag_and_cash_budget(self):
        common = dict(allowed_providers=["colab", "gce_spot"], gcp_project="my-proj-123",
                      checkpoint_uri="gs://bucket/run")
        self.assertEqual(example_spec(**common, allow_gce_overflow=True, max_usd=0.0).eligible_providers(),
                         ["colab"])
        self.assertEqual(example_spec(**common, allow_gce_overflow=False, max_usd=10.0).eligible_providers(),
                         ["colab"])
        s = example_spec(**common, allow_gce_overflow=True, max_usd=10.0)
        self.assertEqual(s.eligible_providers(), ["colab", "gce_spot"])
        with self.assertRaisesRegex(SpecError, "no eligible provider"):
            example_spec(allowed_providers=["gce_spot"], gcp_project="my-proj-123", checkpoint_uri="gs://b/r")
        with self.assertRaisesRegex(SpecError, "gcp_project"):
            example_spec(allowed_providers=["gce_spot"], allow_gce_overflow=True, max_usd=5.0,
                         checkpoint_uri="gs://b/r")
        with self.assertRaisesRegex(SpecError, "gs://"):
            example_spec(**{**common, "checkpoint_uri": "/content/drive/x"}, allow_gce_overflow=True, max_usd=5.0)

    def test_strict_types_and_keys(self):
        good = example_spec().to_dict()
        with self.assertRaisesRegex(SpecError, "unknown spec keys"):
            spec_from_dict({**good, "max_dollars": 5})
        with self.assertRaisesRegex(SpecError, "got bool"):
            spec_from_dict({**good, "max_cu": True})
        with self.assertRaisesRegex(SpecError, "must be bool"):
            spec_from_dict({**good, "dry_run": "false"})
        with self.assertRaisesRegex(SpecError, "missing required"):
            spec_from_dict({k: v for k, v in good.items() if k != "job_id"})
        with self.assertRaisesRegex(SpecError, "job_id"):
            spec_from_dict({**good, "job_id": "Bad_ID"})
        with self.assertRaisesRegex(SpecError, "unknown Colab GPU"):
            spec_from_dict({**good, "gpu_preferences": ["V100"]})
        with self.assertRaisesRegex(SpecError, "SHA-256"):
            spec_from_dict({**good, "data_hashes": {"train": "abc"}})

    def test_loader_json_and_yaml(self):
        data = example_spec().to_dict()
        p = self.tmp / "job.json"
        p.write_text(json.dumps(data))
        self.assertEqual(load_spec(p).job_id, "oc-v2-e0")
        y = self.tmp / "job.yaml"
        y.write_text(json.dumps(data))  # JSON is a YAML subset: works without PyYAML
        self.assertTrue(load_spec(y).dry_run)
        try:
            import yaml  # noqa: F401
        except ImportError:
            return
        y.write_text("job_id: oc-yaml\nowner_account: a@b.co\ncheckpoint_uri: /tmp/x\nmax_cu: 10\n")
        s = load_spec(y)
        self.assertEqual((s.job_id, s.max_cu, s.dry_run), ("oc-yaml", 10.0, True))

    def test_gpu_filtering(self):
        s = example_spec(gpu_preferences=["T4", "L4", "A100"], min_vram_gib=20.0)
        self.assertEqual([g.name for g in s.colab_tiers()], ["L4", "A100"])
        s = example_spec(gpu_preferences=["L4", "A100"], max_cu_per_hour=6.0)
        self.assertEqual([g.name for g in s.colab_tiers()], ["L4"])


# --------------------------------------------------------------- lease
class LeaseTests(Tmp):
    def test_happy_path_and_illegal_transitions(self):
        lm = LeaseManager(self.state)
        lm.ensure_job("job-a", "a1")
        lease = lm.begin_request("job-a", "colab", "gpugrab-job-a-a1", "L4")
        self.assertEqual(uuid.UUID(lease.request_id).version, 4)
        for to in (L.ALLOCATED, L.VALIDATED, L.TRAINING, L.COMMITTED, L.RELEASED):
            lm.transition("job-a", lease.fence, to)
        self.assertFalse(lm.get("job-a").active)
        with self.assertRaises(L.IllegalTransitionError):
            lm.transition("job-a", lease.fence, L.TRAINING)
        st = lm.transition("job-a", lease.fence, L.PLANNED, "resume")
        self.assertEqual(st.attempt_id, "a2")
        self.assertIsNone(st.request_id)
        self.assertEqual([h["to"] for h in st.history][-2:], [L.RELEASED, L.PLANNED])

    def test_request_id_durable_before_create(self):
        lm = LeaseManager(self.state)
        lm.ensure_job("job-a", "a1")
        lease = lm.begin_request("job-a", "colab", "gpugrab-job-a-a1", "L4")
        on_disk = json.loads((self.state / "jobs/job-a.json").read_text())
        self.assertEqual(on_disk["state"], L.REQUESTED)
        self.assertEqual(on_disk["request_id"], lease.request_id)
        self.assertEqual(on_disk["provider_op_id"], "gpugrab-job-a-a1")
        self.assertFalse((self.state / "jobs/job-a.json.tmp").exists())

    def test_duplicate_request_is_idempotent(self):
        lm = LeaseManager(self.state)
        lm.ensure_job("job-a", "a1")
        first = lm.begin_request("job-a", "colab", "gpugrab-job-a-a1", "L4")
        again = lm.begin_request("job-a", "colab", "gpugrab-job-a-a1", "L4")
        self.assertTrue(again.reused)
        self.assertEqual(first.request_id, again.request_id)
        self.assertEqual(lm.get("job-a").attempts, 1)

    def test_single_flight_across_jobs_and_providers(self):
        lm = LeaseManager(self.state)
        lm.ensure_job("job-a", "a1")
        lm.ensure_job("job-b", "a1")
        lm.begin_request("job-a", "colab", "gpugrab-job-a-a1", "L4")
        with self.assertRaises(LeaseBusyError):
            lm.begin_request("job-b", "gce_spot", "gpugrab-job-b-a1", "g2-standard-8")

    def test_stale_fence_rejected(self):
        lm = LeaseManager(self.state)
        lm.ensure_job("job-a", "a1")
        old = lm.begin_request("job-a", "colab", "n", "L4")
        lm.transition("job-a", old.fence, L.PLANNED, "absent")
        new = lm.begin_request("job-a", "colab", "n", "L4")
        self.assertGreater(new.fence, old.fence)
        with self.assertRaises(StaleFenceError):
            lm.transition("job-a", old.fence, L.ALLOCATED)


# -------------------------------------------------------------- budget
class BudgetTests(unittest.TestCase):
    def test_parse_colab_usage(self):
        u = parse_colab_usage(USAGE_TEXT)
        self.assertEqual(u, ColabUsage(93.41, 4.82, 1))
        with self.assertRaisesRegex(ValueError, "not authenticated"):
            parse_colab_usage(AUTH_PROMPT)
        with self.assertRaises(ValueError):
            parse_colab_usage("something else")

    def test_parse_colab_sessions(self):
        text = ("[gpugrab-job-a1] https://x.prod.colab.dev | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
                "[?] https://y.prod.colab.dev | Hardware: T4 | Shape: STANDARD | Variant: GPU\n"
                "[colab] No active sessions found on server.\n")
        s = parse_colab_sessions(text)
        self.assertEqual([(x.name, x.hardware) for x in s], [("gpugrab-job-a1", "L4"), ("?", "T4")])

    def test_shared_account_refused_unless_allowed(self):
        g = BudgetGuard(50, 0, 4)
        sessions = [ColabSession("my-browser-notebook", "ep", "T4")]
        with self.assertRaises(SharedAccountError):
            g.preflight_colab(ColabUsage(90, 2.0, 1), sessions, {"gpugrab-x-a1"}, "L4", 5.0)
        with self.assertRaises(SharedAccountError):  # burning CU with no visible session
            g.preflight_colab(ColabUsage(90, 2.0, 1), [], {"gpugrab-x-a1"}, "L4", 5.0)
        g2 = BudgetGuard(50, 0, 4, allow_shared_account=True)
        self.assertEqual(g2.preflight_colab(ColabUsage(90, 2.0, 1), sessions, {"x"}, "L4", 5.0).hours, 4.0)

    def test_teardown_reserve_and_caps(self):
        g = BudgetGuard(50, 0, 4, teardown_reserve_cu=2.0)
        with self.assertRaises(BudgetExceededError):
            g.preflight_colab(ColabUsage(2.0, 0, 0), [], set(), "L4", 5.0)
        p = g.preflight_colab(ColabUsage(12.0, 0, 0), [], set(), "L4", 5.0)
        self.assertAlmostEqual(p.hours, 2.0)  # (12 - 2 reserve) / 5
        self.assertLessEqual(p.projected_cu, 12.0)
        p = g.plan_colab("A100", 20.0)  # 4h * 20 = 80 > 50 -> capped
        self.assertAlmostEqual(p.hours, 2.4)
        self.assertLessEqual(p.projected_cu, 50.0 + 1e-9)
        with self.assertRaises(BudgetExceededError):
            BudgetGuard(50, 0, 4, max_cu_per_hour=6.0).plan_colab("A100", 12.0)
        with self.assertRaisesRegex(BudgetExceededError, "cash billing disabled"):
            g.plan_gce("g2-standard-8", 0.45)
        self.assertAlmostEqual(BudgetGuard(50, 1.0, 4).plan_gce("a2-highgpu-1g", 2.0).projected_usd, 1.0)

    def test_live_check_stops_before_cap(self):
        g = BudgetGuard(10, 0, 4, teardown_reserve_cu=2.0)
        self.assertTrue(g.live_check(spent_cu=3, rate_cu_per_hour=6, elapsed_hours=0.5).ok)
        d = g.live_check(spent_cu=7.6, rate_cu_per_hour=6, elapsed_hours=1.2)
        self.assertFalse(d.ok)
        self.assertIn("CU cap", d.reason)
        self.assertFalse(g.live_check(spent_cu=0, rate_cu_per_hour=1, elapsed_hours=3.99).ok)
        self.assertFalse(BudgetGuard(10, 2.0, 4).live_check_usd(spent_usd=1.99, usd_per_hour=2,
                                                                 elapsed_hours=1).ok)

    def test_cost_per_checkpointed_mtok(self):
        self.assertAlmostEqual(cost_per_checkpointed_mtok(5.0, 2_500_000), 2.0)
        self.assertEqual(cost_per_checkpointed_mtok(5.0, 0), float("inf"))


# ---------------------------------------------------------- checkpoints
class CheckpointTests(Tmp):
    def test_atomic_commit_pointer_and_retention(self):
        mgr = CheckpointManager(self.ckpt)
        real_replace = os.replace
        calls = []
        with mock.patch("gpugrab.lease.os.replace", side_effect=lambda a, b: (calls.append((a, b)),
                                                                             real_replace(a, b))):
            for step in (25, 50, 75):
                mgr.commit({"state.bin": f"s{step}".encode()}, step, tokens=step * 10)
        self.assertTrue(any(str(a).endswith("latest.json.tmp") and str(b).endswith("latest.json")
                            for a, b in calls))
        self.assertEqual(mgr.generations(), ["checkpoint-000050", "checkpoint-000075"])
        self.assertFalse((self.ckpt / "latest.json.tmp").exists())
        rec = mgr.latest_verified()
        self.assertEqual((rec.name, rec.step, rec.tokens), ("checkpoint-000075", 75, 750))
        pointer = json.loads((self.ckpt / "latest.json").read_text())
        self.assertEqual(pointer["previous"], "checkpoint-000050")
        self.assertEqual(pointer["tree_sha256"], rec.tree_sha256)

    def test_corrupt_newest_falls_back_and_immutable(self):
        mgr = CheckpointManager(self.ckpt)
        mgr.commit({"state.bin": b"a"}, 25)
        good = mgr.commit({"state.bin": b"b"}, 50)
        mgr.commit({"state.bin": b"c"}, 75)
        (self.ckpt / "checkpoint-000075/state.bin").write_bytes(b"bitrot")
        rec = mgr.latest_verified()
        self.assertEqual(rec.name, "checkpoint-000050")
        self.assertEqual(rec.tree_sha256, good.tree_sha256)
        with self.assertRaises(CheckpointError):
            mgr.commit({"state.bin": b"different"}, 50)
        mgr.commit({"state.bin": b"b"}, 50)  # identical re-commit is idempotent

    def test_stale_heartbeat_reconciles_never_creates(self):
        now = [1000.0]
        hb = HeartbeatMonitor(self.tmp / "hb.json", 900, clock=lambda: now[0])
        fake = FakeProvider()
        fake.live["gpugrab-j-a1"] = "L4"
        hb.beat(step=10)
        self.assertIsNone(hb.reconcile_if_stale(fake, "gpugrab-j-a1"))
        now[0] += 901
        res = hb.reconcile_if_stale(fake, "gpugrab-j-a1")
        self.assertTrue(res.exists)
        self.assertEqual(fake.calls["lookup"], 1)
        self.assertEqual(fake.calls["create"], 0)


# ------------------------------------------------------------- colab cli
class ScriptedRunner:
    """Fake subprocess runner keyed on the colab sub-command."""

    def __init__(self, responses):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, timeout, env):
        self.calls.append((cmd, env))
        sub = cmd[1]
        queue = self.responses.get(sub, [])
        if not queue:
            return CmdResult(0, "", "")
        res = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(res, Exception):
            raise res
        return res


class ColabProviderTests(Tmp):
    def test_classification(self):
        self.assertIsInstance(classify_cli_failure(
            "[colab] Backend returned HTTP 503 while allocating L4 GPU. ... capacity"), CapacityUnavailableError)
        e412 = classify_cli_failure("[colab] Allocation refused (precondition failed). This can mean too many")
        self.assertIsInstance(e412, TooManyAssignmentsError)
        self.assertIsInstance(e412, EntitlementError)
        self.assertIsInstance(classify_cli_failure("[colab] Backend rejected accelerator 'A100'."), EntitlementError)
        self.assertIsInstance(classify_cli_failure("[colab] Allocation request for L4 GPU timed out. Run "
                                                   "`colab sessions`"), AmbiguousTimeoutError)
        self.assertIsInstance(classify_cli_failure(AUTH_PROMPT), AuthError)
        for code, cls in ((502, CapacityUnavailableError), (503, CapacityUnavailableError),
                          (504, CapacityUnavailableError), (412, TooManyAssignmentsError), (400, EntitlementError)):
            self.assertIsInstance(classify_http_status(code), cls)

    def test_create_uses_owned_name_and_disables_cli_retries(self):
        r = ScriptedRunner({"sessions": [CmdResult(0, "[colab] No active sessions found on server.\n", "")],
                            "new": [CmdResult(0, "[colab] Creating session 'gpugrab-j-a1'...\n"
                                                 "[colab] Session READY.\n", "")]})
        p = ColabProvider(binary="colab", runner=r)
        req = AllocationRequest("j", "a1", str(uuid.uuid4()), "gpugrab-j-a1", "L4", 2.0)
        alloc = p.create(req, self.spec())
        self.assertEqual(alloc.resource_name, "gpugrab-j-a1")
        new = [c for c in r.calls if c[0][1] == "new"]
        self.assertEqual(new[0][0], ["colab", "new", "-s", "gpugrab-j-a1", "--gpu", "L4"])
        self.assertEqual(new[0][1]["COLAB_CLI_ASSIGN_RETRIES"], "0")

    def test_create_errors_typed(self):
        for text, cls in (("[colab] Backend returned HTTP 503 while allocating", CapacityUnavailableError),
                          ("[colab] Allocation refused (precondition failed).", TooManyAssignmentsError),
                          ("[colab] Backend rejected accelerator 'G4'.", EntitlementError)):
            r = ScriptedRunner({"new": [CmdResult(1, "", text)]})
            with self.subTest(cls=cls.__name__), self.assertRaises(cls):
                ColabProvider(binary="colab", runner=r).create(
                    AllocationRequest("j", "a1", "r", "gpugrab-j-a1", "G4", 1.0), self.spec())

    def test_ambiguous_timeout_orphan_is_found_and_stopped_by_endpoint(self):
        orphan = "[?] https://orphan.prod.colab.dev | Hardware: L4 | Shape: STANDARD | Variant: GPU\n"
        r = ScriptedRunner({
            "sessions": [CmdResult(0, "[colab] No active sessions found on server.\n", ""),
                         CmdResult(0, "[colab] No active sessions found on server.\n", ""),
                         CmdResult(0, orphan, ""), CmdResult(0, orphan, ""),
                         CmdResult(0, "[colab] No active sessions found on server.\n", "")],
            "new": [CmdResult(1, "", "[colab] Allocation request for L4 GPU timed out.")]})
        p = ColabProvider(binary="colab", runner=r)
        with self.assertRaises(AmbiguousTimeoutError):
            p.create(AllocationRequest("j", "a1", "r", "gpugrab-j-a1", "L4", 1.0), self.spec())
        found = p.lookup("gpugrab-j-a1")
        self.assertTrue(found.exists)
        self.assertTrue(found.details["orphan"])
        p.release("gpugrab-j-a1")
        stop = [c[0] for c in r.calls if c[0][1] == "stop"]
        self.assertEqual(stop, [["colab", "stop", "-s", "https://orphan.prod.colab.dev"]])
        self.assertTrue(p.verify_released("gpugrab-j-a1"))

    def test_cleanup_is_name_scoped(self):
        text = ("[gpugrab-job-a-a1] e1 | Hardware: L4\n[gpugrab-job-b-a1] e2 | Hardware: L4\n"
                "[my-notebook] e3 | Hardware: T4\n[?] e4 | Hardware: A100\n")
        p = ColabProvider(binary="colab", runner=ScriptedRunner({"sessions": [CmdResult(0, text, "")]}))
        self.assertEqual(p.list_owned("job-a"), ["gpugrab-job-a-a1"])
        self.assertEqual(sorted(p.list_owned()), ["gpugrab-job-a-a1", "gpugrab-job-b-a1"])

    def test_auth_check_never_prompts(self):
        r = ScriptedRunner({"usage": [CmdResult(0, AUTH_PROMPT, "")]})
        with mock.patch("gpugrab.providers.colab.shutil.which", return_value="/usr/bin/colab"):
            info = ColabProvider(binary="colab", runner=r).auth_check()
        self.assertFalse(info["ok"])
        self.assertFalse(info["authenticated"])
        r = ScriptedRunner({"usage": [CmdResult(0, USAGE_TEXT, "")]})
        with mock.patch("gpugrab.providers.colab.shutil.which", return_value="/usr/bin/colab"):
            info = ColabProvider(binary="colab", runner=r).auth_check()
        self.assertTrue(info["ok"])
        self.assertEqual(info["balance_cu"], 93.41)

    def test_parse_facts_and_plan_commands(self):
        f = parse_facts('noise\nGPUGRAB_FACTS {"gpu_name": "NVIDIA L4", "vram_gib": 22.5, "ram_gib": 53, '
                        '"disk_free_gib": 190}\n')
        self.assertEqual(f, RuntimeFacts("NVIDIA L4", 22.5, 53.0, 190.0))
        p = ColabProvider(binary="colab", runner=ScriptedRunner({}), public_api=True)
        req = AllocationRequest("j", "a1", "r", "gpugrab-j-a1", "L4", 2.0)
        cmds = p.plan_commands(req, self.spec(script_args=["--mode", "finetune"]))
        flat = [" ".join(c) for c in cmds]
        self.assertIn("colab --public-api new -s gpugrab-j-a1 --gpu L4", flat)
        self.assertIn("colab --public-api stop -s gpugrab-j-a1", flat)
        run = " ".join(p.ephemeral_run_cmd(req, self.spec(script_args=["--mode", "finetune"])))
        self.assertIn("run -s gpugrab-j-a1 --gpu L4 scripts/colab_train_runner.py -- --job-id oc-v2-e0", run)
        self.assertTrue(run.endswith("--mode finetune"))


# ------------------------------------------------------------------ gce
class GceProviderTests(Tmp):
    def gspec(self, **kw):
        return example_spec(**{**dict(allowed_providers=["gce_spot", "gce_flex"], gcp_project="my-proj-123",
                                      allow_gce_overflow=True, max_usd=20.0, checkpoint_uri="gs://bkt/run",
                                      gce_zones=["us-central1-a", "us-central1-b"]), **kw})

    def test_spot_bulk_create_flags(self):
        p = GceProvider("my-proj-123", "SPOT", runner=ScriptedRunner({}), gcloud="gcloud", clock=lambda: 1000)
        req = AllocationRequest("oc-v2-e0", "a1", "r", "gpugrab-oc-v2-e0-a1", "g2-standard-8", 3.0)
        cmd = p.create_cmd(req, self.gspec(), ttl_epoch=12345, startup_path="s.sh", args_path="a.json")
        joined = " ".join(cmd)
        self.assertEqual(cmd[:5], ["gcloud", "compute", "instances", "bulk", "create"])
        for flag in ("--provisioning-model=SPOT", "--instance-termination-action=DELETE",
                     "--maintenance-policy=TERMINATE", "--target-distribution-shape=ANY", "--region=us-central1",
                     "--location-policy=us-central1-a=allow,us-central1-b=allow", "--max-run-duration=180m",
                     "--predefined-names=gpugrab-oc-v2-e0-a1", "--count=1",
                     f"--scopes={STORAGE_RW_SCOPE},{LOGGING_WRITE_SCOPE}",
                     "--labels=grabber=openchoice,job=oc-v2-e0,attempt=a1,ttl=12345"):
            self.assertIn(flag, cmd)
        self.assertNotIn("cloud-platform", joined)
        self.assertNotIn("0.0.0.0", joined)
        self.assertNotIn("--tags", joined)

    def test_flex_start_flags(self):
        p = GceProvider("my-proj-123", "FLEX_START", runner=ScriptedRunner({}), gcloud="gcloud")
        req = AllocationRequest("oc-v2-e0", "a1", "r", "gpugrab-oc-v2-e0-a1", "a2-highgpu-1g", 2.0,
                                labels={"zone": "us-central1-b"})
        cmd = p.create_cmd(req, self.gspec(), ttl_epoch=1, startup_path="s", args_path="a")
        for flag in ("--provisioning-model=FLEX_START", "--request-valid-for-duration=2h",
                     "--max-run-duration=120m", "--instance-termination-action=DELETE",
                     "--zone=us-central1-b", "--reservation-affinity=none"):
            self.assertIn(flag, cmd)

    def test_watchdog_script(self):
        self.assertIn('-ge 15 ]; then shutdown -h now', WATCHDOG_STARTUP_SCRIPT)
        self.assertIn("OnUnitActiveSec=1min", WATCHDOG_STARTUP_SCRIPT)
        self.assertIn("gpugrab-ttl", WATCHDOG_STARTUP_SCRIPT)
        self.assertNotIn("0.0.0.0", WATCHDOG_STARTUP_SCRIPT)

    def test_cleanup_by_label_only(self):
        rows = [{"name": "gpugrab-oc-v2-e0-a1", "zone": "z/us-central1-a", "status": "RUNNING",
                 "labels": {"grabber": "openchoice", "job": "oc-v2-e0", "ttl": "1"}},
                {"name": "someone-else", "zone": "z/us-central1-a", "status": "RUNNING",
                 "labels": {"team": "x"}}]
        r = ScriptedRunner({"compute": [CmdResult(0, json.dumps(rows), "")]})
        p = GceProvider("my-proj-123", runner=r, gcloud="gcloud")
        self.assertEqual(p.cleanup("oc-v2-e0", execute=False), ["gpugrab-oc-v2-e0-a1"])
        self.assertEqual(p.list_expired(now=10), ["gpugrab-oc-v2-e0-a1"])
        list_cmds = [c[0] for c in r.calls if "list" in c[0]]
        self.assertTrue(all(any(a.startswith("--filter=labels.grabber=openchoice") or
                                "labels.grabber=openchoice" in a for a in c) for c in list_cmds))
        self.assertFalse([c for c in r.calls if "delete" in c[0]])  # dry: nothing deleted
        p.release("gpugrab-oc-v2-e0-a1")
        deletes = [c[0] for c in r.calls if "delete" in c[0]]
        self.assertEqual(deletes[0][:5], ["gcloud", "compute", "instances", "delete", "gpugrab-oc-v2-e0-a1"])

    def test_classify_and_scope_defense(self):
        self.assertIsInstance(classify_gcloud_failure("ZONE_RESOURCE_POOL_EXHAUSTED"), CapacityUnavailableError)
        self.assertIsInstance(classify_gcloud_failure("Quota 'NVIDIA_L4_GPUS' exceeded"), EntitlementError)
        bad = self.gspec()
        bad.gce_scopes = ["https://www.googleapis.com/auth/cloud-platform"]  # bypass validate()
        with self.assertRaises(EntitlementError):
            GceProvider.scopes(bad)


# ------------------------------------------------------------ controller
class ControllerTests(Tmp):
    def test_plan_is_zero_mutation(self):
        fake = FakeProvider()
        ctl = self.controller(self.spec(), {"colab": fake})
        plan = ctl.plan()
        self.assertEqual(plan["mutations"], 0)
        self.assertEqual([t["tier"] for t in plan["tiers"]], ["L4", "A100"])
        self.assertFalse(self.state.exists())
        self.assertEqual(sum(fake.calls.values()), 0)

    def test_dry_run_default_and_yes_required(self):
        fake = FakeProvider()
        res = self.controller(self.spec(dry_run=True), {"colab": fake}).submit(confirm=True)
        self.assertFalse(res["submitted"])
        self.assertIn("dry_run", res["reason"])
        res = self.controller(self.spec(), {"colab": fake}).submit(confirm=False)
        self.assertFalse(res["submitted"])
        self.assertFalse(self.state.exists())
        self.assertEqual(sum(fake.calls.values()), 0)

    def test_happy_path_commits_and_releases(self):
        fake = FakeProvider()
        res = self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["receipt"]["final_sha256"], simulated_final_hash(100))
        self.assertEqual(res["state"]["state"], L.RELEASED)
        self.assertEqual(fake.released, ["gpugrab-oc-v2-e0-a1"])
        self.assertEqual(fake.live, {})
        self.assertAlmostEqual(res["cu_per_checkpointed_mtok"], res["cost_cu"] / 0.1, places=2)
        states = [h["to"] for h in res["state"]["history"]]
        self.assertEqual(states[-6:], [L.REQUESTED, L.ALLOCATED, L.VALIDATED, L.TRAINING, L.COMMITTED, L.RELEASED])

    def test_503_jittered_backoff_then_success(self):
        fake = FakeProvider(create_script={"L4": ["503", "503", "ok"]})
        sleeps = []
        res = self.controller(self.spec(), {"colab": fake}, sleeps).submit(confirm=True)
        self.assertEqual(res["tier"], "colab:L4")
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(all(30 <= s <= 300 for s in sleeps), sleeps)
        self.assertGreaterEqual(sleeps[1], 60)  # exponential lower bound
        self.assertEqual(len({r for r, *_ in fake.create_log}), 3)  # fresh request_id per durable attempt
        delays = {round(backoff_delay(0, random.Random(s)), 3) for s in range(5)}
        self.assertGreater(len(delays), 1)  # jitter
        self.assertTrue(all(30 <= backoff_delay(k, random.Random(k)) <= 300 for k in range(10)))

    def test_412_and_400_fail_over_without_retry(self):
        for code in ("412", "400"):
            with self.subTest(code=code):
                td = tempfile.TemporaryDirectory()
                self.state = Path(td.name) / "state"
                self.ckpt = Path(td.name) / "ckpt"
                fake = FakeProvider(create_script={"L4": [code, "ok"]})
                sleeps = []
                res = self.controller(self.spec(), {"colab": fake}, sleeps).submit(confirm=True)
                self.assertEqual(res["tier"], "colab:A100")
                self.assertEqual(sleeps, [])
                self.assertEqual([t for _, _, t, _ in fake.create_log], ["L4", "A100"])
                td.cleanup()

    def test_all_tiers_entitlement_errors_stop_cleanly(self):
        fake = FakeProvider(create_script={"*": ["412", "412", "412"]})
        sleeps = []
        ctl = self.controller(self.spec(), {"colab": fake}, sleeps)
        with self.assertRaises(NoCapacityError):
            ctl.submit(confirm=True)
        self.assertEqual(sleeps, [])
        self.assertEqual(fake.calls["create"], 2)
        st = LeaseManager(self.state).get("oc-v2-e0")
        self.assertEqual(st.state, L.PLANNED)
        self.assertFalse(st.active)

    def test_ambiguous_timeout_orphan_is_reconciled_not_duplicated(self):
        fake = FakeProvider(create_script=["timeout_orphan"])
        sleeps = []
        res = self.controller(self.spec(), {"colab": fake}, sleeps).submit(confirm=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(fake.allocations_made, 1)
        self.assertEqual(fake.calls["create"], 1)
        self.assertEqual(sleeps, [])
        self.assertEqual(fake.live, {})  # orphan released after use
        self.assertTrue(res["state"]["details"]["orphan_adopted"])

    def test_ambiguous_timeout_absent_retries_after_lookup(self):
        fake = FakeProvider(create_script=["timeout_absent", "ok"])
        sleeps = []
        res = self.controller(self.spec(), {"colab": fake}, sleeps).submit(confirm=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(fake.allocations_made, 1)

    def test_preemption_resumes_from_verified_checkpoint_with_identical_hash(self):
        fake = FakeProvider(run_script=["preempt@60", "ok"])
        res = self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(len(fake.runs), 2)
        self.assertEqual(fake.runs[0]["preempted_at"], 60)
        self.assertEqual(fake.runs[1]["start_step"], 50)
        self.assertEqual(fake.runs[1]["resumed_from"], "checkpoint-000050")
        self.assertEqual(res["receipt"]["final_sha256"], simulated_final_hash(100))
        self.assertEqual(res["state"]["attempt_id"], "a2")
        self.assertEqual(fake.max_concurrent, 1)
        rec = CheckpointManager(self.ckpt).latest_verified()
        self.assertEqual(rec.step, 100)
        self.assertIn(L.EXPIRED, [h["to"] for h in res["state"]["history"]])

    def test_duplicate_submit_is_idempotent(self):
        fake = FakeProvider()
        self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        again = self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        self.assertEqual(again["status"], "already completed")
        self.assertEqual(fake.calls["create"], 1)
        self.assertEqual(fake.allocations_made, 1)

    def test_crash_after_create_reconciles_on_restart(self):
        fake = FakeProvider(create_script=["crash_after_create"])
        with self.assertRaises(SimulatedCrash):
            self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        st = LeaseManager(self.state).get("oc-v2-e0")
        self.assertEqual(st.state, L.REQUESTED)
        self.assertEqual(st.provider_op_id, "gpugrab-oc-v2-e0-a1")
        self.assertEqual(uuid.UUID(st.request_id).version, 4)
        self.assertIn("gpugrab-oc-v2-e0-a1", fake.live)  # billing orphan exists
        res = self.controller(self.spec(), {"colab": fake}).submit(confirm=True)  # "new process"
        self.assertEqual(res["status"], "completed")
        self.assertEqual(fake.allocations_made, 1)
        self.assertEqual(fake.calls["create"], 1)
        self.assertEqual(fake.live, {})

    def test_single_flight_blocks_second_job(self):
        fake = FakeProvider(create_script=["crash_after_create"])
        with self.assertRaises(SimulatedCrash):
            self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        other = self.controller(self.spec(job_id="other-job"), {"colab": fake})
        with self.assertRaises(LeaseBusyError):
            other.submit(confirm=True)
        self.assertEqual(fake.allocations_made, 1)

    def test_never_races_providers_sequential_overflow(self):
        colab = FakeProvider("colab", create_script={"*": ["412", "412"]}, checkpoint_root=str(self.ckpt))
        gce = FakeProvider("gce_spot", checkpoint_root=str(self.ckpt), facts={
            "g2-standard-8": RuntimeFacts("NVIDIA L4", 22.5, 32.0, 160.0)})
        orig = gce.create

        def guarded(req, spec):
            assert not colab.live, "providers raced"
            return orig(req, spec)
        gce.create = guarded
        spec = self.spec(allowed_providers=["colab", "gce_spot"], allow_gce_overflow=True, max_usd=5.0,
                         gcp_project="my-proj-123", checkpoint_uri="gs://bkt/run",
                         gce_machine_types=["g2-standard-8"])
        res = self.controller(spec, {"colab": colab, "gce_spot": gce}).submit(confirm=True)
        self.assertEqual(res["tier"], "gce_spot:g2-standard-8")
        self.assertIn("cost_usd", res)
        self.assertEqual(colab.allocations_made + gce.allocations_made, 1)

    def test_validation_shortfall_releases_and_moves_on(self):
        fake = FakeProvider(facts={"L4": RuntimeFacts("NVIDIA L4", 10.0, 53.0, 200.0)})
        res = self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        self.assertEqual(res["tier"], "colab:A100")
        self.assertEqual(fake.released[0], "gpugrab-oc-v2-e0-a1")
        self.assertEqual(fake.live, {})

    def test_live_budget_stop_releases(self):
        fake = FakeProvider(usage_rate=240.0, balance_cu=100.0)  # 4 CU per simulated step
        spec = self.spec(max_cu=20.0, gpu_preferences=["L4"], max_cu_per_hour=0.0)
        res = self.controller(spec, {"colab": fake}).submit(confirm=True)
        self.assertEqual(res["status"], "stopped_by_budget")
        self.assertLess(fake.runs[0]["stopped_at"], 100)
        self.assertEqual(fake.live, {})
        self.assertLessEqual(res["state"]["details"]["spent_cu"], 20.0 - 2.0)

    def test_shared_account_refused_before_create(self):
        fake = FakeProvider(foreign=["my-browser-notebook"])
        with self.assertRaises(SharedAccountError):
            self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        self.assertEqual(fake.calls["create"], 0)
        res = self.controller(self.spec(allow_shared_account=True), {"colab": fake}).submit(confirm=True)
        self.assertEqual(res["status"], "completed")
        self.assertIn("my-browser-notebook", fake.live)  # never touched

    def test_interrupt_cancels_and_releases(self):
        fake = FakeProvider(run_script=["interrupt@30"])
        with self.assertRaises(KeyboardInterrupt):
            self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        st = LeaseManager(self.state).get("oc-v2-e0")
        self.assertEqual(st.state, L.RELEASED)
        self.assertIn(L.CANCELLED, [h["to"] for h in st.history])
        self.assertEqual(fake.live, {})

    def test_cancel_and_label_scoped_cleanup(self):
        fake = FakeProvider(create_script=["crash_after_create"], foreign=["user-notebook"])
        spec = self.spec(allow_shared_account=True)
        with self.assertRaises(SimulatedCrash):
            self.controller(spec, {"colab": fake}).submit(confirm=True)
        fake.live["gpugrab-other-job-a1"] = "L4"
        ctl = self.controller(spec, {"colab": fake})
        dry = ctl.cleanup(confirm=False)
        self.assertEqual(dry["resources"]["colab"], ["gpugrab-oc-v2-e0-a1"])
        self.assertIn("gpugrab-oc-v2-e0-a1", fake.live)  # dry run removed nothing
        self.assertFalse(ctl.cancel(confirm=False)["cancelled"])
        res = ctl.cancel(confirm=True)
        self.assertTrue(res["cancelled"])
        self.assertEqual(res["state"], L.RELEASED)
        self.assertNotIn("gpugrab-oc-v2-e0-a1", fake.live)
        self.assertIn("user-notebook", fake.live)
        self.assertIn("gpugrab-other-job-a1", fake.live)  # other job untouched by job-scoped cleanup
        ctl.cleanup(confirm=True, all_jobs=True)
        self.assertEqual(sorted(fake.live), ["user-notebook"])

    def test_status_reconciles_read_only(self):
        fake = FakeProvider(create_script=["crash_after_create"])
        with self.assertRaises(SimulatedCrash):
            self.controller(self.spec(), {"colab": fake}).submit(confirm=True)
        before = dict(fake.calls)
        st = self.controller(self.spec(), {"colab": fake}).status()
        self.assertEqual(st["state"], L.REQUESTED)
        self.assertTrue(st["live"]["exists"])
        self.assertTrue(st["heartbeat_stale"])
        self.assertEqual(fake.calls["create"], before["create"])
        self.assertEqual(fake.calls.get("release", 0), before.get("release", 0))


# ------------------------------------------------------------------ cli
class CliTests(Tmp):
    def run_cli(self, *argv, providers=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--state-dir", str(self.state), *argv], providers=providers)
        return code, out.getvalue(), err.getvalue()

    def test_plan_example(self):
        code, out, _ = self.run_cli("plan", "--example")
        self.assertEqual(code, 0)
        self.assertIn("DRY RUN", out)
        self.assertIn("new -s gpugrab-oc-v2-e0-a1 --gpu L4", out)
        self.assertIn("stop -s gpugrab-oc-v2-e0-a1", out)
        self.assertIn("ineligible: gce_spot (allow_gce_overflow is false)", out)
        self.assertFalse(self.state.exists())
        code, out, _ = self.run_cli("plan", "--example", "--json")
        self.assertEqual(json.loads(out)["mutations"], 0)

    def test_submit_example_is_dry(self):
        fake = FakeProvider()
        code, out, _ = self.run_cli("submit", "--example", "--yes", providers={"colab": fake})
        self.assertEqual(code, 0)
        self.assertIn("NOT SUBMITTED: spec.dry_run is true", out)
        self.assertEqual(sum(fake.calls.values()), 0)

    def test_submit_status_auth_check_with_spec_file(self):
        p = self.tmp / "job.json"
        p.write_text(json.dumps(self.spec().to_dict()))
        fake = FakeProvider()
        code, out, _ = self.run_cli("submit", "--spec", str(p), providers={"colab": fake})
        self.assertIn("NOT SUBMITTED: submit requires --yes", out)
        code, out, _ = self.run_cli("submit", "--spec", str(p), "--yes", providers={"colab": fake})
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["status"], "completed")
        code, out, _ = self.run_cli("status", "--spec", str(p), providers={"colab": fake})
        self.assertEqual(json.loads(out)["state"], L.RELEASED)
        code, out, _ = self.run_cli("auth-check", "--spec", str(p), providers={"colab": fake})
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["colab"]["ok"])

    def test_bad_spec_exit_code(self):
        p = self.tmp / "bad.json"
        p.write_text(json.dumps({**example_spec().to_dict(), "gce_scopes": ["cloud-platform"]}))
        code, _, err = self.run_cli("plan", "--spec", str(p))
        self.assertEqual(code, 2)
        self.assertIn("cloud-platform", err)

    def test_script_entrypoint(self):
        env = {**os.environ, "GPUGRAB_STATE_DIR": str(self.state)}
        p = subprocess.run([sys.executable, str(ROOT / "scripts/gpugrab.py"), "plan", "--example"],
                           capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("DRY RUN", p.stdout)


# --------------------------------------------------------------- runner
class RunnerTests(Tmp):
    def setUp(self):
        super().setUp()
        self.runner = load_runner()

    def test_parse_args_forms(self):
        args, rest = self.runner.parse_args(["--", "--mode", "finetune", "--output", "/x", "--", "--data", "d"])
        self.assertEqual((args.mode, args.output, rest), ("finetune", "/x", ["--data", "d"]))
        with mock.patch.dict(os.environ, {"GPUGRAB_ARGS": json.dumps(["--mode", "e0", "--output", "/y"])}):
            self.assertEqual(self.runner.resolve_argv(None), ["--mode", "e0", "--output", "/y"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.runner.parse_args(["--mode", "bogus", "--output", "/x"])

    def test_receipt_seal(self):
        sealed = self.runner.seal({"a": 1, "b": [1, 2]})
        self.assertTrue(self.runner.verify_seal(sealed))
        self.assertFalse(self.runner.verify_seal({**sealed, "a": 2}))

    def test_build_command_resume_latest_verified_only(self):
        run = self.tmp / "out/run"
        good = run / "checkpoint-000025"
        good.mkdir(parents=True)
        (good / "optimizer.pt").write_bytes(b"x")
        (good / "contract.json").write_text("{}")
        partial = run / "checkpoint-000050"
        (partial / "model").mkdir(parents=True)  # crashed mid-save: no contract.json commit marker
        (run / "latest.json").write_text(json.dumps({"checkpoint": "checkpoint-000050"}))
        args, rest = self.runner.parse_args(["--mode", "finetune", "--output", str(self.tmp / "out"),
                                             "--", "--data", "d.jsonl"])
        with contextlib.redirect_stdout(io.StringIO()):
            cmd = self.runner.build_command(args, ROOT, self.tmp / "out", rest, probe=lambda *_: True)
        self.assertEqual(cmd[1:4], ["-m", "openchoice.finetune", "train"])
        self.assertIn("--checkpoint-every-seconds", cmd)
        self.assertEqual(cmd[cmd.index("--resume") + 1], str(good))
        self.assertEqual(cmd[cmd.index("--checkpoint-every") + 1], "25")
        args, rest = self.runner.parse_args(["--mode", "distill", "--output", "/o"])
        with self.assertRaises(SystemExit):
            self.runner.build_command(args, ROOT, Path("/o"), rest, probe=lambda *_: False)
        args, rest = self.runner.parse_args(["--mode", "e0", "--output", "/o"])
        self.assertIn("bench.run_e0", self.runner.build_command(args, ROOT, Path("/o"), rest))

    def test_hardware_floor_writes_receipt(self):
        out = self.tmp / "out"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = self.runner.main(["--mode", "finetune", "--output", str(out), "--min-vram-gib", "100000"])
        self.assertEqual(rc, 3)
        receipt = json.loads((out / "receipt-a1.json").read_text())
        self.assertIn("hardware below floor", receipt["error"])
        self.assertTrue(self.runner.verify_seal(receipt))

    def test_supervisor_tracks_checkpoints_and_tokens(self):
        out = self.tmp / "out"
        trainer = self.tmp / "trainer.py"
        trainer.write_text(
            "import json, sys, pathlib, time\n"
            "run = pathlib.Path(sys.argv[1])\n"
            "for step in range(1, 7):\n"
            "    print(json.dumps({'step': step, 'loss': 1.0, 'tokens': 100}), flush=True)\n"
            "    if step % 3 == 0:\n"
            "        d = run / f'checkpoint-{step:06d}'\n"
            "        (d / 'model').mkdir(parents=True)\n"
            "        (d / 'optimizer.pt').write_bytes(b'o' * step)\n"
            "        (d / 'contract.json').write_text('{}')\n"
            "        (run / 'latest.json').write_text(json.dumps({'checkpoint': d.name}))\n"
            "    time.sleep(0.3)\n"
            "print(json.dumps({'step': 7, 'tokens': 100}), flush=True)\n")
        args, _ = self.runner.parse_args(["--mode", "finetune", "--output", str(out), "--fast-heartbeat"])
        sup = self.runner.Supervisor(args, out, [sys.executable, str(trainer), str(out / "run")], self.tmp)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = sup.run()
        self.assertEqual(rc, 0)
        self.assertEqual(sup.step, 7)
        self.assertEqual(sup.checkpoints[-1]["name"], "checkpoint-000006")
        self.assertEqual(sup.checkpointed_tokens(), 600)  # step 7 is after the last checkpoint: excluded
        self.assertIn("GPUGRAB_HEARTBEAT", buf.getvalue())
        hb = json.loads((out / "heartbeat.json").read_text())
        self.assertEqual(hb["checkpoint"], "checkpoint-000006")

    def test_dry_run_subprocess(self):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/colab_train_runner.py"), "--mode", "finetune",
                            "--output", str(self.tmp / "o"), "--min-vram-gib", "0", "--min-ram-gib", "0",
                            "--min-disk-gib", "0", "--dry-run", "--code-dir", str(ROOT), "--", "--data",
                            "examples/support-tickets.jsonl"], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        plan = json.loads(next(line for line in p.stdout.splitlines()
                               if line.startswith("GPUGRAB_PLAN ")).split(" ", 1)[1])
        self.assertIn("openchoice.finetune", plan["command"])


# ------------------------------------------------------------- notebook
class NotebookTests(unittest.TestCase):
    def test_notebook_valid_nbformat_v4(self):
        nb = json.loads((ROOT / "notebooks/openchoice_v2_colab.ipynb").read_text())
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(nb["nbformat_minor"], 4)
        self.assertIn("kernelspec", nb["metadata"])
        ids = set()
        src_all = ""
        for cell in nb["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            self.assertIsInstance(cell["source"], list)
            ids.add(cell["id"])
            src = "".join(cell["source"])
            src_all += src
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                py = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("!"))
                ast.parse(py)
        self.assertEqual(len(ids), len(nb["cells"]))
        for needle in ("colab_train_runner.py", "--resume", "latest", "runtime.unassign()", "receipt_sha256",
                       "--checkpoint-every\", \"25", "drive.mount"):
            self.assertIn(needle, src_all)
        try:
            import nbformat
        except ImportError:
            return
        nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))


if __name__ == "__main__":
    unittest.main()
