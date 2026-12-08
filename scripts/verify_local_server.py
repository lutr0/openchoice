#!/usr/bin/env python3
"""Live local CPU HTTP server verification for OpenChoice v2 GGUF packages.

Starts ``python -m openchoice.server`` bound strictly to ``127.0.0.1`` on a free port,
verifies ``/health``, ``/v1/models``, and live ``/v1/systemone`` Choice/Score/Noul
requests (including multi-question shared-prefix inference, error rejection, latency
telemetry, and server RSS), optionally runs ``scripts/check_api.py`` when
``typesafe_sdk`` is available, writes a JSON receipt, and tears down cleanly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PROJECT = Path(__file__).resolve().parents[1]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(method: str, url: str, body: dict[str, Any] | None = None, *, timeout: float = 180.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return int(err.code), parsed


def _proc_rss_mb(pid: int) -> float | None:
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        return None
    for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                if line.startswith("VmHWM:"):
                    return round(int(parts[1]) / 1024.0, 1)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Path to openchoice-gguf-v2 package directory")
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts/local_server_verify.json")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)

    port = args.port or _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-m",
        "openchoice.server",
        "--model",
        str(args.package),
        "--runtime",
        str(PROJECT / ".runtime"),
        "--gpu",
        "off",
        "--threads",
        str(args.threads),
        "--max-context",
        str(args.max_context),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    print(f"[Verify-Server] Starting: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=str(PROJECT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        # Wait for /health
        health = None
        for _ in range(120):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{out[-2000:]}")
            try:
                st, body = _http_json("GET", f"{base_url}/health", timeout=5.0)
                if st == 200 and body.get("status") == "ok":
                    health = body
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if health is None:
            raise RuntimeError("Timed out waiting for /health")
        ready_ms = round((time.monotonic() - t0) * 1000.0, 1)

        st_m, models_body = _http_json("GET", f"{base_url}/v1/models", timeout=10.0)
        assert st_m == 200 and (models_body.get("models") or models_body.get("data")), f"/v1/models failed: {st_m} {models_body}"

        payload = {
            "model": "openchoice-latest",
            "state": (
                "Customer ticket #48192: I was billed twice on November 3 for my annual Pro plan "
                "($240 x 2 on Visa ending 4019). Please refund the duplicate charge right away."
            ),
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Which support queue should handle this ticket?",
                    "criteria": {
                        "billing": "Duplicate charges, invoices, and card refunds.",
                        "technical": "Application crashes and API bugs.",
                        "security": "Suspected compromised credentials.",
                    },
                },
                "refund_requested": {
                    "type": "noul",
                    "instructions": "Is the customer requesting a refund?",
                    "criteria": {
                        "true": "The customer explicitly asks for a refund.",
                        "false": "The customer does not ask for a refund.",
                    },
                },
                "urgency": {
                    "type": "score",
                    "instructions": "Rate urgency of this ticket.",
                    "criteria": [
                        "Low — routine inquiry",
                        "Medium — non-blocking billing question",
                        "High — duplicate charge requiring prompt refund",
                    ],
                },
            },
        }
        t_req1 = time.monotonic()
        st1, body1 = _http_json("POST", f"{base_url}/v1/systemone", payload)
        req1_ms = round((time.monotonic() - t_req1) * 1000.0, 1)
        assert st1 == 200, f"/v1/systemone failed: {st1} {body1}"

        # Second warm request (model already loaded in RAM)
        t_req2 = time.monotonic()
        st2, body2 = _http_json("POST", f"{base_url}/v1/systemone", payload)
        req2_ms = round((time.monotonic() - t_req2) * 1000.0, 1)
        assert st2 == 200, f"Second /v1/systemone failed: {st2} {body2}"

        # Semantic & numerical contract checks
        route_p = body1["answers"]["route"]["probabilities"]
        urg_p = body1["answers"]["urgency"]["probabilities"]
        noul_v = body1["answers"]["refund_requested"]["noul"]
        assert math.isclose(sum(route_p.values()), 1.0, abs_tol=1e-5)
        assert math.isclose(sum(urg_p.values()), 1.0, abs_tol=1e-5)
        assert 0.0 <= noul_v <= 1.0
        assert max(route_p, key=route_p.get) == "billing", f"Unexpected route argmax: {route_p}"
        assert noul_v > 0.7, f"Expected high refund probability, got {noul_v}"
        assert max(urg_p, key=urg_p.get) == "2", f"Unexpected urgency argmax: {urg_p}"

        # Reject invalid empty questions cleanly (422)
        st_err, err_body = _http_json("POST", f"{base_url}/v1/systemone", {"state": "hi", "questions": {}})
        assert st_err == 422, f"Expected 422 on empty questions, got {st_err}: {err_body}"

        # Optional: run scripts/check_api.py if typesafe_sdk is installed in .venv
        check_api_out = None
        venv_py = PROJECT / ".venv/bin/python"
        if venv_py.is_file():
            chk = subprocess.run(
                [str(venv_py), "-c", "import typesafe_sdk"],
                capture_output=True,
                text=True,
            )
            if chk.returncode == 0:
                smoke_path = args.output.with_name(args.output.stem + "_check_api.json")
                if smoke_path.exists():
                    smoke_path.unlink()
                res = subprocess.run(
                    [str(venv_py), str(PROJECT / "scripts/check_api.py"), "--base-url", base_url, "--output", str(smoke_path)],
                    cwd=str(PROJECT),
                    capture_output=True,
                    text=True,
                )
                check_api_out = {
                    "returncode": res.returncode,
                    "output_file": str(smoke_path),
                    "stdout_tail": res.stdout[-500:],
                    "stderr_tail": res.stderr[-500:],
                }

        rss_mb = _proc_rss_mb(proc.pid)
        receipt = {
            "package": str(args.package),
            "base_url": base_url,
            "server_ready_ms": ready_ms,
            "cold_request_ms": req1_ms,
            "warm_request_ms": req2_ms,
            "server_peak_rss_mb": rss_mb,
            "health": health,
            "models": models_body,
            "sample_response": body1,
            "deterministic_max_abs_diff": max(
                abs(route_p[k] - body2["answers"]["route"]["probabilities"][k]) for k in route_p
            ),
            "check_api": check_api_out,
            "passed": True,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Verify-Server] PASS | model={body1['model']} | warm_ms={req2_ms} | "
            f"rss_mb={rss_mb} | route={route_p} | noul={noul_v:.4f} | urgency={urg_p}",
            flush=True,
        )
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
