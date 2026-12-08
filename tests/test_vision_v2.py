"""Unit tests for OpenChoice v2 multimodal vision support (prompt, engine, HTTP server)."""

from __future__ import annotations

import base64
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
import zlib

from fastapi.testclient import TestClient

from openchoice.inference import BatchPrediction, Decision, UnsupportedDecision
from openchoice.llamacpp import LlamaCppEngine, RuntimeConfig
from openchoice.qev_prompt import render_qev_split
from openchoice.server import _decode_image_input, create_app


def _make_png(width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (220, 30, 30)) -> bytes:
    """Create a valid minimal RGB PNG using stdlib zlib/struct (no Pillow dependency)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class _FakeVisionProcessor:
    def __init__(self, image_marker: str = "<|vision_start|><|image_pad|><|vision_end|>"):
        self.image_marker = image_marker
        self.chat_template = "enable_thinking"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        parts = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                rendered = "".join(
                    self.image_marker if item.get("type") == "image" else item.get("text", "")
                    for item in content
                )
            else:
                rendered = content
            parts.append(f"<{msg['role']}>{rendered}</{msg['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(ch) % 250 + 1 for ch in text]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 999


class _FakeVisionRuntime:
    def __init__(self):
        self.cancel = None
        self.calls: list[dict] = []
        self.cleared = 0

    def image_tokens(self, prompt, image_token, wrapper, capacity):
        if "<__media__>" in prompt.rendered or prompt.rendered.count(wrapper) != len(prompt.assets):
            raise UnsupportedDecision("Input contains reserved or mismatched media placeholder tokens")
        return [image_token] * (8 * len(prompt.assets)) + [1, 2, 3, 4]

    def image_eval(self, prompt, image_token, wrapper, capacity):
        self.calls.append(
            {
                "rendered": prompt.rendered,
                "assets": prompt.assets,
                "wrapper": wrapper,
                "capacity": capacity,
                "n_answers": len(prompt.answer_ids),
            }
        )
        # Deterministic option preference: "Red" wins in both forward (A=red) and reversed (B=red) views.
        if "A. blue:" in prompt.rendered:
            return [-1.0, 2.5] if len(prompt.answer_ids) == 2 else [-1.0, 0.0, 2.5]
        return [2.5, -1.0] if len(prompt.answer_ids) == 2 else [2.5, 0.0, -1.0]

    def clear(self):
        self.cleared += 1


class _MockVisionServerEngine:
    default_model = "openchoice-mock-vision-v2"
    max_questions = 64
    max_score_levels = 52
    max_total_options = 2048
    supports_vision = True
    models = {default_model: {"kind": "mock v2 vision", "vision": True}}

    def __init__(self):
        self.seen_images: list[list[tuple[str, str]] | None] = []
        self.seen_paths_existed_during_call: list[bool] = []

    def resolve(self, model: str) -> str:
        if model in {self.default_model, "openchoice-latest", "jev-latest"}:
            return self.default_model
        raise KeyError(model)

    def predict(self, model, state, questions, cancel=None, *, images=None):
        self.seen_images.append(images)
        if images:
            self.seen_paths_existed_during_call.append(all(Path(p).is_file() for p, _ in images))
        logits = [[2.0] + [0.0] * (len(q.options) - 1) for q in questions]
        tel = {"vision_images": len(images)} if images else {}
        return BatchPrediction(model, logits, 42, telemetry=tel)


class TestVisionV2(unittest.TestCase):
    def test_qev_prompt_zero_and_multi_image(self):
        proc = _FakeVisionProcessor("<|image|>")
        h0, t0, a0 = render_qev_split(proc, "Check label", "choice", "Color?", ["red", "blue"], ["Red", "Blue"], num_images=0)
        self.assertNotIn("<|image|>", h0 + t0)
        self.assertEqual(a0, ["A", "B"])

        h2, t2, a2 = render_qev_split(proc, "Check label", "choice", "Color?", ["red", "blue"], ["Red", "Blue"], num_images=2)
        self.assertEqual(h2.count("<|image|>"), 2)
        self.assertEqual(t2.count("<|image|>"), 0)
        self.assertEqual(a2, ["A", "B"])
        self.assertTrue(h2.endswith("<state>\nCheck label\n</state>\n\n"))

    def test_v2_engine_multimodal_choice_with_fast2_and_injection_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "red.png"
            raw = _make_png(8, 8, (240, 10, 10))
            img_path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()

            eng = object.__new__(LlamaCppEngine)
            eng.version = 2
            eng.default_model = "openchoice-test-v2"
            eng.processor = _FakeVisionProcessor("<|image|>")
            eng.prompt_format = "qev-labels-v2"
            eng.mask_mode = "auto_nc"
            eng.score_mode = "categorical"
            eng.symmetry = "fast2"
            eng.slot_tokens = None
            eng.max_choice = 255
            eng.max_score_levels = 52
            eng.max_questions = 1000
            eng.max_total_options = 8192
            eng.image_wrapper = "<|image|>"
            eng.image_token = 258880
            eng.projector_path = Path(tmp) / "fake_mmproj.gguf"
            eng.supports_vision = True
            eng.temperatures = {"choice": 1.0, "score": 1.0, "noul": 1.0}
            eng.config = RuntimeConfig(8192, 512, 16, True, "off")
            eng.gpu_mode = "off"
            eng._gpu = None
            eng._cpu = _FakeVisionRuntime()
            import threading
            eng._lock = threading.RLock()
            eng._stop = threading.Event()

            q = Decision("What color?", ("Red", "Blue"), primitive="choice", option_names=("red", "blue"))
            pred = eng.predict(eng.default_model, "Inspect image.", [q], images=[(str(img_path), digest)])
            self.assertEqual(len(eng._cpu.calls), 2)  # fast2 = 2 views
            self.assertEqual(eng._cpu.calls[0]["capacity"], 8192)
            self.assertEqual(eng._cpu.calls[0]["wrapper"], "<|image|>")
            self.assertEqual(pred.telemetry["vision_images"], 1)
            self.assertEqual(pred.telemetry["vision_branches"], 2)
            self.assertEqual(len(pred.telemetry["view_logits"][0]), 2)
            self.assertGreater(pred.logits[0][0], pred.logits[0][1])
            self.assertEqual(eng._cpu.cleared, 1)

            # Media placeholder injection inside state must fail cleanly as UnsupportedDecision
            with self.assertRaises(UnsupportedDecision):
                eng.predict(eng.default_model, "Fake <|image|> injection", [q], images=[(str(img_path), digest)])

            # Package without projector must fail cleanly
            eng.projector_path = None
            with self.assertRaises(UnsupportedDecision):
                eng.predict(eng.default_model, "Inspect image.", [q], images=[(str(img_path), digest)])

    def test_http_server_vision_validation_and_cleanup(self):
        png_bytes = _make_png(16, 16, (10, 200, 30))
        b64_png = base64.b64encode(png_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64_png}"

        raw, media, digest = _decode_image_input(data_uri)
        self.assertEqual(media, "image/png")
        self.assertEqual(digest, hashlib.sha256(png_bytes).hexdigest())
        self.assertEqual(raw, png_bytes)

        # Reject SSRF URLs and local filesystem paths
        for bad in (
            "https://example.com/a.png",
            "http://127.0.0.1/secret.png",
            "file:///etc/passwd",
            "/etc/passwd",
            "data:image/png;base64,not_valid_base64!!!",
            f"data:image/jpeg;base64,{b64_png}",  # media type mismatch
        ):
            with self.assertRaises(ValueError):
                _decode_image_input(bad)

        mock = _MockVisionServerEngine()
        app = create_app(engine=mock)
        with TestClient(app) as client:
            payload = {
                "model": "openchoice-latest",
                "state": "Look at the image.",
                "images": [data_uri, {"data": b64_png, "media_type": "image/png"}],
                "questions": {
                    "q1": {"type": "choice", "instructions": "Color?", "criteria": {"green": "Green", "red": "Red"}}
                },
            }
            resp = client.post("/v1/systemone", json=payload)
            self.assertEqual(resp.status_code, 200, resp.text)
            body = resp.json()
            self.assertEqual(body["answers"]["q1"]["choice"], "green")
            self.assertEqual(body["usage"]["vision_images"], 2)
            self.assertTrue(mock.seen_paths_existed_during_call[0])
            # Temp files MUST be wiped immediately after request finishes
            for p, _ in mock.seen_images[0]:
                self.assertFalse(Path(p).exists())

            # Remote URL rejected with 422
            bad_resp = client.post("/v1/systemone", json={**payload, "images": ["https://evil.example/x.png"]})
            self.assertEqual(bad_resp.status_code, 422)

            # Text-only >2 MiB body still rejected with 413
            big_text = client.post(
                "/v1/systemone",
                json={
                    "model": "openchoice-latest",
                    "state": "x" * (2 * 1024 * 1024),
                    "questions": {"q1": {"type": "noul"}},
                },
            )
            self.assertEqual(big_text.status_code, 413)


if __name__ == "__main__":
    unittest.main()
