#!/usr/bin/env python3
"""Live end-to-end counterfactual multimodal vision proof over HTTP /v1/systemone.

Verifies that a deployed OpenChoice v2 GGUF package with attached ``mmproj`` genuinely
decodes real image pixels through ``libmtmd`` and flips its calibrated decision output
when the image changes while the text state and question stay byte-for-byte identical.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import struct
import sys
import time
import zlib

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from fastapi.testclient import TestClient  # noqa: E402
from openchoice.server import create_app  # noqa: E402


def _png_bytes(width: int, height: int, pixel_fn) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            rows.extend((r, g, b))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + chunk(b"IEND", b"")
    )


def _data_uri(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to vision-enabled openchoice-gguf-v2 package")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu", choices=["off", "auto", "force"], default="off")
    parser.add_argument("--symmetry", choices=["none", "fast2"], default="fast2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    w, h = 224, 224
    images = {
        "red": _png_bytes(w, h, lambda x, y: (235, 25, 25)),
        "blue": _png_bytes(w, h, lambda x, y: (25, 55, 235)),
        "green": _png_bytes(w, h, lambda x, y: (25, 215, 45)),
        "checker": _png_bytes(w, h, lambda x, y: (245, 245, 245) if ((x // 32) + (y // 32)) % 2 == 0 else (15, 15, 15)),
    }

    manifest = json.loads((args.model / "manifest.json").read_text(encoding="utf-8"))
    app = create_app(model=str(args.model), threads=args.threads, gpu=args.gpu, symmetry=args.symmetry)

    results: list[dict] = []
    t0 = time.monotonic()
    with TestClient(app) as client:
        models_resp = client.get("/v1/models")
        assert models_resp.status_code == 200, models_resp.text
        model_info = models_resp.json()["models"][0]

        color_q = {
            "color": {
                "type": "choice",
                "instructions": "What is the dominant color shown in the image?",
                "criteria": {
                    "red": "Bright red",
                    "blue": "Bright blue",
                    "green": "Bright green",
                },
            }
        }
        for expected in ("red", "blue", "green"):
            t_req = time.perf_counter()
            resp = client.post(
                "/v1/systemone",
                json={
                    "model": "openchoice-latest",
                    "state": "Inspect the attached status indicator image.",
                    "images": [_data_uri(images[expected])],
                    "questions": color_q,
                },
            )
            dt_ms = round((time.perf_counter() - t_req) * 1000.0, 1)
            assert resp.status_code == 200, f"{expected}: {resp.status_code} {resp.text}"
            body = resp.json()
            ans = body["answers"]["color"]
            ok = ans["choice"] == expected
            results.append(
                {
                    "case": f"counterfactual_color_{expected}",
                    "expected": expected,
                    "predicted": ans["choice"],
                    "ok": ok,
                    "probabilities": ans["probabilities"],
                    "usage": body["usage"],
                    "latency_ms": dt_ms,
                }
            )
            print(
                f"[vision-e2e] {expected:7s} -> pred={ans['choice']:7s} ok={ok} "
                f"p={ans['probabilities'][expected]:.4f} latency={dt_ms}ms usage={body['usage']}",
                flush=True,
            )

        # Counterfactual pattern + Noul check on checkerboard image
        t_req = time.perf_counter()
        resp = client.post(
            "/v1/systemone",
            json={
                "model": "openchoice-latest",
                "state": "Inspect the attached test pattern image.",
                "images": [_data_uri(images["checker"])],
                "questions": {
                    "pattern": {
                        "type": "choice",
                        "instructions": "What pattern appears in the image?",
                        "criteria": {
                            "solid_color": "A single solid uniform color with no grid or squares",
                            "checkerboard": "An alternating black-and-white checkerboard grid pattern",
                        },
                    },
                    "is_checker": {
                        "type": "noul",
                        "instructions": "The image depicts a black-and-white checkerboard pattern.",
                    },
                },
            },
        )
        dt_ms = round((time.perf_counter() - t_req) * 1000.0, 1)
        assert resp.status_code == 200, f"checker: {resp.status_code} {resp.text}"
        body = resp.json()
        p_ans = body["answers"]["pattern"]
        n_ans = body["answers"]["is_checker"]
        ok_pat = p_ans["choice"] == "checkerboard"
        ok_noul = n_ans["noul"] > 0.5
        results.append(
            {
                "case": "checkerboard_choice_and_noul",
                "expected_choice": "checkerboard",
                "predicted_choice": p_ans["choice"],
                "choice_ok": ok_pat,
                "choice_probabilities": p_ans["probabilities"],
                "noul_p_true": n_ans["noul"],
                "noul_ok": ok_noul,
                "usage": body["usage"],
                "latency_ms": dt_ms,
            }
        )
        print(
            f"[vision-e2e] checker -> pred={p_ans['choice']} ok={ok_pat} p={p_ans['probabilities']['checkerboard']:.4f} "
            f"| noul={n_ans['noul']:.4f} ok={ok_noul} latency={dt_ms}ms",
            flush=True,
        )

    n_passed = sum(1 for r in results if r.get("ok", r.get("choice_ok") and r.get("noul_ok")))
    report = {
        "model_dir": str(args.model),
        "projector": manifest.get("projector"),
        "projector_sha256": manifest["files"].get(manifest.get("projector", "")),
        "image_placeholder": manifest.get("image_placeholder"),
        "symmetry": args.symmetry,
        "gpu": args.gpu,
        "model_info": model_info,
        "passed": n_passed,
        "total": len(results),
        "all_passed": n_passed == len(results),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[vision-e2e] COMPLETE: {n_passed}/{len(results)} passed -> {args.output}", flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
