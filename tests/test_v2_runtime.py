"""OpenChoice v2 runtime: planning, views, readout, calibration, server, bridge.

Run with: uv run --group dev python -m unittest discover -s tests -p "test_*.py" -v
The bridge tests load the locally built .runtime/llamacpp-bridge-cpu.so
(scripts/build_llamacpp.sh cpu). Set OC_TEST_GGUF=/path/model.gguf to also
run real-decode equivalence checks of oc_prefix/oc_fork_eval against oc_eval.
"""

import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import tempfile
import threading
import unittest

import numpy as np
from fastapi.testclient import TestClient

from openchoice import gguf_meta
from openchoice.calibration import CalibrationArtifact, CalibrationMismatch
from openchoice.inference import BatchPrediction, Decision, InputTooLong, UnsupportedDecision
from openchoice.native import (
    ALIASES, alias_labels, chat_template_kwargs, decision_row, render_decision_prompt,
)
from openchoice.plan import longest_common_prefix, plan_shared_prefix
from openchoice.readout import (
    independent_supports, log_softmax, m_legal, noul_margin, noul_probability, pool_views,
    score_expectation, sigmoid, softmax,
)
from openchoice.server import create_app
from openchoice.views import apply_view, inverse_order, make_views, noul_complement, to_original

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"


# ---------------------------------------------------------------- planning


class PlanTests(unittest.TestCase):
    def branches(self, shared, count=3, tail=5):
        rng = random.Random(shared)
        common = [rng.randrange(1000) for _ in range(shared)]
        return [common + [10_000 + b] + [rng.randrange(1000) for _ in range(tail)] for b in range(count)]

    def test_exact_lcp_at_non_512_boundaries(self):
        for shared in (0, 17, 511, 512, 513):
            with self.subTest(shared=shared):
                branches = self.branches(shared)
                plan = plan_shared_prefix(branches, n_ctx=4096, n_seq_max=32)
                self.assertEqual(longest_common_prefix(branches), shared)
                self.assertEqual(plan.unique_prefix_tokens, shared)
                for branch, suffix in zip(branches, plan.suffixes):
                    self.assertEqual(list(plan.prefix) + list(suffix), branch)
                self.assertEqual(plan.suffix_tokens, sum(len(b) - shared for b in branches))
                self.assertEqual(plan.total_tokens, shared + plan.suffix_tokens)
                self.assertEqual(plan.naive_tokens, 3 * shared + plan.suffix_tokens)

    def test_prefix_leaves_every_branch_a_scored_tip(self):
        same = [[1, 2, 3, 4]] * 3
        plan = plan_shared_prefix(same)
        self.assertEqual(plan.prefix, (1, 2, 3))
        self.assertEqual(plan.suffixes, ((4,),) * 3)
        nested = [[1, 2, 3], [1, 2, 3, 4, 5]]
        self.assertEqual(plan_shared_prefix(nested).prefix, (1, 2))
        self.assertEqual(plan_shared_prefix([[7]]).prefix, ())

    def test_waves_respect_sequences_and_context(self):
        branches = self.branches(40, count=70, tail=9)
        plan = plan_shared_prefix(branches, n_ctx=4096, n_seq_max=32)
        self.assertEqual([len(w) for w in plan.waves], [31, 31, 8])
        self.assertEqual(sorted(i for w in plan.waves for i in w), list(range(70)))
        tight = plan_shared_prefix(branches, n_ctx=40 + 25, n_seq_max=32)
        for wave in tight.waves:
            self.assertLessEqual(sum(len(tight.suffixes[i]) for i in wave), 25)
        single = plan_shared_prefix(branches[:3], n_seq_max=1)
        self.assertEqual(single.waves, ((0,), (1,), (2,)))
        with self.assertRaises(ValueError):
            plan_shared_prefix(branches, n_ctx=45)

    def test_non_causal_limits_and_prefix_cap(self):
        branches = self.branches(600, count=2, tail=5)
        plan = plan_shared_prefix(branches, n_ubatch=512, prefix_causal=False)
        self.assertEqual(plan.unique_prefix_tokens, 512)
        capped = plan_shared_prefix(branches, max_prefix=100)
        self.assertEqual(capped.unique_prefix_tokens, 100)
        long_suffix = [[1] + [2] * 600, [1] + [3] * 600]
        with self.assertRaises(ValueError):
            plan_shared_prefix(long_suffix, n_ubatch=512, suffix_causal=False)
        with self.assertRaises(ValueError):
            plan_shared_prefix([])
        with self.assertRaises(ValueError):
            plan_shared_prefix([[1], []])


# ---------------------------------------------------------------- views


class ViewTests(unittest.TestCase):
    def test_inverse_maps_round_trip(self):
        for sym in ("none", "fast2", "cyclic"):
            for k in range(1, 11):
                for view in make_views("choice", k, sym):
                    with self.subTest(sym=sym, k=k, view=view.name):
                        options = [f"o{i}" for i in range(k)]
                        shown = apply_view(options, view)
                        self.assertEqual(to_original(shown, view), options)
                        self.assertEqual(inverse_order(view.inverse), view.order)
        with self.assertRaises(ValueError):
            inverse_order((0, 0, 1))

    def test_view_counts(self):
        self.assertEqual(len(make_views("choice", 5, "none")), 1)
        self.assertEqual([v.order for v in make_views("choice", 3, "fast2")], [(0, 1, 2), (2, 1, 0)])
        for k in range(2, 7):
            self.assertEqual(len(make_views("choice", k, "cyclic")), k)
        for k in (7, 10, 26, 52):
            views = make_views("choice", k, "cyclic")
            self.assertEqual(len(views), 4)
            self.assertEqual(len({v.order for v in views}), 4)
        self.assertEqual(len(make_views("choice", 1, "cyclic")), 1)
        self.assertEqual([v.polarity for v in make_views("noul", 0, "none")], [1])
        self.assertEqual([v.polarity for v in make_views("noul", 0, "fast2")], [1, -1])
        self.assertEqual([v.polarity for v in make_views("noul", 0, "cyclic")], [1, -1])
        with self.assertRaises(ValueError):
            make_views("choice", 3, "random")

    def test_score_is_never_permuted(self):
        for sym in ("none", "fast2", "cyclic"):
            for k in (1, 2, 5, 10, 52):
                views = make_views("score", k, sym)
                self.assertEqual([v.order for v in views], [tuple(range(k))])

    def test_noul_complement_is_a_validated_involution(self):
        statement, true, false = noul_complement("The invoice is paid.")
        self.assertEqual(statement, "It is not true that: The invoice is paid.")
        self.assertEqual(noul_complement(statement)[0], "The invoice is paid.")
        self.assertEqual(noul_complement("Is it?", "paid", "unpaid"), ("Is it?", "unpaid", "paid"))
        self.assertEqual(noul_complement("Is it?", "paid", None), ("Is it?", None, "paid"))
        with self.assertRaises(UnsupportedDecision):
            noul_complement("Is it?", "same", "same")
        with self.assertRaises(UnsupportedDecision):
            noul_complement("   ")


# ---------------------------------------------------------------- readout


def biased_view_logits(truth, views, bias, rng):
    """Display-order logits = true logit of the shown option + position bias + view offset."""
    return [[truth[original] + bias[position] for position, original in enumerate(view.order)]
            + np.full(len(truth), rng.normal() * 5) for view in views]


class ReadoutTests(unittest.TestCase):
    def test_log_space_pooling_cancels_position_bias(self):
        rng = np.random.default_rng(7)
        for k in range(2, 7):
            truth = rng.normal(size=k) * 3
            bias = rng.normal(size=k) * 4          # arbitrary per-position bias
            views = make_views("choice", k, "cyclic")
            pooled = softmax(pool_views(biased_view_logits(truth, views, bias, rng), views))
            self.assertLess(np.max(np.abs(pooled - softmax(truth))), 1e-6)
            # Without pooling the bias visibly distorts the identity view.
            raw = softmax(biased_view_logits(truth, views[:1], bias, rng)[0])
            self.assertGreater(np.max(np.abs(raw - softmax(truth))), 1e-3)
        for k in (2, 5, 9, 26):
            truth = rng.normal(size=k) * 3
            linear = 0.7 * np.arange(k) - 2.0      # fast2 cancels any linear position bias
            views = make_views("choice", k, "fast2")
            pooled = softmax(pool_views(biased_view_logits(truth, views, linear, rng), views))
            self.assertLess(np.max(np.abs(pooled - softmax(truth))), 1e-6)

    def test_noul_dual_polarity_cancels_acquiescence(self):
        for s in (-6.0, -0.3, 0.0, 1.7, 9.0):
            for yes_bias in (-3.0, 0.5, 4.0):
                d_pos, d_neg = s + yes_bias, -s + yes_bias
                self.assertLess(abs(noul_margin(d_pos, d_neg) - s), 1e-6)
                self.assertLess(abs(noul_probability(d_pos, d_neg, 2.0) - sigmoid(s / 2.0)), 1e-6)
        self.assertEqual(noul_margin(1.25), 1.25)

    def test_temperature_expectation_and_legal_mass(self):
        z = np.array([2.0, 0.5, -1.0])
        for t in (0.5, 1.0, 2.5, 4.0):
            expected = np.exp(z / t) / np.exp(z / t).sum()
            self.assertLess(np.max(np.abs(softmax(z, t) - expected)), 1e-12)
        with self.assertRaises(ValueError):
            softmax(z, 0.0)
        self.assertAlmostEqual(score_expectation([0.2, 0.3, 0.5]), 1.3)
        self.assertAlmostEqual(m_legal([1.0, 2.0], np.logaddexp(1.0, 2.0)), 0.0)
        self.assertAlmostEqual(m_legal([0.0, 0.0], math.log(8.0)), math.log(0.25))
        self.assertLess(np.max(np.abs(log_softmax([1000.0, 0.0]) - [0.0, -1000.0])), 1e-9)


class ScoreModeTests(unittest.TestCase):
    """Categorical vs independent Score readout in the v2 engine."""

    def engine(self):
        from openchoice.llamacpp import LlamaCppEngine, _Spec

        engine = LlamaCppEngine.__new__(LlamaCppEngine)
        engine.temperatures = {"choice": 1.0, "score": 1.0, "noul": 1.0}
        return engine, _Spec

    def test_singleton_both_modes(self):
        engine, Spec = self.engine()
        logits, supports, _ = engine._v2_readout(
            [Spec("categorical", (0,)), Spec("independent", (1,))], [[3.0], [2.0, -1.0]], [3.0, 2.1])
        self.assertEqual(softmax(logits[0]).tolist(), [1.0])
        self.assertIsNone(supports[0])
        self.assertAlmostEqual(supports[1][0], sigmoid(3.0))

    def test_independent_supports_stay_unnormalized(self):
        engine, Spec = self.engine()
        d = math.log(0.99 / 0.01)
        _, supports, _ = engine._v2_readout([Spec("independent", (0, 1))], [[d, 0.0], [d, 0.0]], [d, d])
        self.assertLess(abs(supports[0][0] - 0.99), 1e-6)
        self.assertLess(abs(supports[0][1] - 0.99), 1e-6)
        self.assertGreater(sum(supports[0]), 1.9)
        self.assertLess(np.max(np.abs(np.subtract(independent_supports([d, d]), supports[0]))), 1e-6)

    def test_categorical_has_no_logsigmoid_compression(self):
        engine, Spec = self.engine()
        z = [30.0, 0.0, -5.0]
        logits, _, _ = engine._v2_readout([Spec("categorical", (0,))], [z], [30.0])
        probabilities = softmax(logits[0])
        self.assertLess(abs(probabilities[0] - softmax(z)[0]), 1e-12)
        self.assertGreater(probabilities[0], 0.999999)
        # The v0.2 legacy path compresses the same evidence badly.
        legacy = softmax([-math.log1p(math.exp(-v)) for v in z])
        self.assertLess(legacy[0], 0.7)
        self.assertLess(abs(score_expectation(probabilities) - score_expectation(softmax(z))), 1e-12)


# ---------------------------------------------------------------- calibration


def calibration_data(**updates):
    data = {
        "schema_version": "openchoice-calibration-v1", "model_sha256": "a" * 64, "quantization": "Q4_K_M",
        "mask_mode": "causal", "template_hash": "b" * 64, "symmetry_mode": "fast2", "backend": "llamacpp",
        "temperatures": {"choice": 1.4, "score": 0.8, "noul": 2.0},
    }
    data.update(updates)
    return data


class CalibrationTests(unittest.TestCase):
    bindings = {"model_sha256": "a" * 64, "quantization": "Q4_K_M", "mask_mode": "causal",
                "template_hash": "b" * 64, "symmetry_mode": "fast2", "backend": "llamacpp"}

    def test_valid_artifact_round_trip(self):
        artifact = CalibrationArtifact.from_dict(calibration_data()).validate(**self.bindings)
        self.assertEqual(artifact.temperature("choice"), 1.4)
        hashed = artifact.to_dict()
        self.assertEqual(CalibrationArtifact.from_dict(hashed), artifact)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text(json.dumps(hashed))
            self.assertEqual(CalibrationArtifact.load(path, **self.bindings), artifact)

    def test_every_binding_mismatch_is_rejected(self):
        artifact = CalibrationArtifact.from_dict(calibration_data())
        for key in self.bindings:
            wrong = dict(self.bindings, **{key: "c" * 64 if "sha" in key or "hash" in key else "other"})
            with self.subTest(key=key), self.assertRaises(CalibrationMismatch):
                artifact.validate(**wrong)

    def test_temperature_bounds_and_tampering(self):
        for value in (0.5, 4.0, 1):
            CalibrationArtifact.from_dict(calibration_data(temperatures={"choice": value}))
        for value in (0.49, 4.01, float("nan"), float("inf"), True, "1.0", -1.0):
            with self.subTest(value=value), self.assertRaises(CalibrationMismatch):
                CalibrationArtifact.from_dict(calibration_data(temperatures={"choice": value}))
        for broken in (calibration_data(model_sha256="A" * 64), calibration_data(template_hash="b" * 63),
                       calibration_data(schema_version="v0"), calibration_data(temperatures={"other": 1.0}),
                       calibration_data(temperatures={})):
            with self.assertRaises(CalibrationMismatch):
                CalibrationArtifact.from_dict(broken)
        hashed = CalibrationArtifact.from_dict(calibration_data()).to_dict()
        hashed["temperatures"]["choice"] = 2.0
        with self.assertRaises(CalibrationMismatch):
            CalibrationArtifact.from_dict(hashed)


# ---------------------------------------------------------------- native prompt contract


class FakeTokenizer:
    """Character tokens, with "Yes"/"No" as single tokens; a Qwen-like template."""

    chat_template = "{% if enable_thinking is false %}<think></think>{% endif %}"
    SPECIAL = {"Yes": 1_000_001, "No": 1_000_002}

    def __init__(self, template=None):
        if template is not None:
            self.chat_template = template
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        self.calls.append(kwargs)
        text = "".join(part["text"] if part["type"] == "text" else "<img>" for part in messages[0]["content"])
        return "<user>" + text + "<assistant>"

    def encode(self, text, add_special_tokens=False):
        return [self.SPECIAL.get(piece, ord(piece[0])) for piece in re.findall(r"Yes|No|.", text, re.S)]

    def decode(self, tokens):
        reverse = {v: k for k, v in self.SPECIAL.items()}
        return "".join(reverse.get(t, chr(t)) for t in tokens)

    def convert_tokens_to_ids(self, token):
        return 0


class NativeTests(unittest.TestCase):
    def test_aliases(self):
        self.assertEqual(alias_labels(26), list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        self.assertEqual(alias_labels(52), list(ALIASES))
        self.assertEqual(alias_labels(27)[-1], "a")
        with self.assertRaises(UnsupportedDecision):
            alias_labels(53)
        slots = [f"<slot_{i}>" for i in range(255)]
        self.assertEqual(alias_labels(255, slots), slots)
        with self.assertRaises(ValueError):
            alias_labels(2, ["x", "x"])

    def test_enable_thinking_detection(self):
        qwen, gemma = FakeTokenizer(), FakeTokenizer("{{ messages }}")
        self.assertEqual(chat_template_kwargs(qwen), {"enable_thinking": False})
        self.assertEqual(chat_template_kwargs(gemma), {})
        row = decision_row("state", Decision("q", ("a", "b"), "choice"))
        render_decision_prompt(gemma, row, ["a", "b"], True)
        self.assertEqual(gemma.calls[-1], {})

    def test_v1_rendering_is_unchanged_and_evidence_first(self):
        tokenizer = FakeTokenizer()
        row = decision_row("The <b>state</b>", Decision("Pick", ("x", "y"), "choice"))
        rendered, ends = render_decision_prompt(tokenizer, row, ["x", "y"], True)
        body = ('Evidence: "The \\u003cb\\u003estate\\u003c/b\\u003e"\nQuestion: "Pick"\n'
                'Options:\nA: "x"\nB: "y"\nChoose the option alias.')
        self.assertEqual(rendered, "<user>" + body + "<assistant>")
        self.assertEqual(tokenizer.calls[-1], {"enable_thinking": False})
        self.assertLess(rendered.index("Evidence:"), rendered.index("Question:"))
        self.assertEqual([rendered[:end].rsplit("\n", 1)[-1] for end in ends], ['A: "x"', 'B: "y"'])
        wide = decision_row("s", Decision("q", tuple(f"o{i}" for i in range(52)), "choice"), max_choice=52)
        rendered, _ = render_decision_prompt(tokenizer, wide, [o["text"] for o in wide["options"]], True)
        self.assertIn('z: "o51"', rendered)
        with self.assertRaises(UnsupportedDecision):
            decision_row("s", Decision("q", tuple("abcdefghijk"), "score"))
        self.assertEqual(len(decision_row("s", Decision("q", tuple("abcdefghijk"), "score"), max_score=52)["options"]), 11)


# ---------------------------------------------------------------- v2 engine (fake model)


class FakeRuntime:
    """Simulated forked decode: semantic option value + display-position bias.

    Choice/categorical alias logit for the option shown at position j is
    value(text) + BIAS[j]. Yes/No logit gap is +s+ACQ for a statement, -s+ACQ
    for its complement. The runtime reconstructs prefix + suffix to parse.
    """

    BIAS = [2.0, -1.0, 0.5, 3.0, -2.0, 1.0]
    ACQ = 1.5

    def __init__(self, tokenizer, values, truth):
        self.tokenizer, self.values, self.truth = tokenizer, values, truth
        self.prefixes, self.waves, self.cancel = [], [], None

    def prefix(self, tokens, causal=True):
        self.prefixes.append((list(tokens), causal))

    def fork_eval(self, suffixes, answers, causal=True):
        self.waves.append((len(suffixes), causal))
        prefix = self.prefixes[-1][0]
        logits, log_z = [], []
        for suffix, ids in zip(suffixes, answers):
            text = self.tokenizer.decode(prefix + list(suffix))
            options = re.findall(r'^[A-Za-z]: "(.*)"$', text, re.M)
            if options:
                values = [self.values[o] + self.BIAS[j] for j, o in enumerate(options)]
            else:
                negated = "It is not true that: " in text
                s = self.truth
                gap = (-s if negated else s) + self.ACQ
                values = [gap, 0.0]
            self.assertEqual(len(values), len(ids))
            logits.append(values)
            log_z.append(float(np.logaddexp.reduce(values)) + math.log(2.0))
        return logits, log_z

    def assertEqual(self, a, b):
        if a != b:
            raise AssertionError((a, b))

    def clear(self):
        self.cancel = None


def fake_engine(symmetry="none", mask_mode="causal", score_mode="categorical", n_seq_max=32, truth=0.8,
                values=None, temperatures=None):
    from openchoice.llamacpp import LlamaCppEngine, RuntimeConfig

    tokenizer = FakeTokenizer()
    engine = LlamaCppEngine.__new__(LlamaCppEngine)
    engine.version = 2
    engine.processor = tokenizer
    engine.config = RuntimeConfig(16384, 512, n_seq_max, False)
    engine.mask_mode, engine.symmetry, engine.score_mode = mask_mode, symmetry, score_mode
    engine.slot_tokens, engine.max_choice, engine.max_score_levels = None, 52, 52
    engine.max_questions, engine.max_total_options = 1000, 65536
    engine.temperatures = temperatures or {"choice": 1.0, "score": 1.0, "noul": 1.0}
    engine.default_model = "openchoice-v2-fake"
    engine.models = {engine.default_model: {"kind": "fake"}}
    engine._lock, engine._stop = threading.RLock(), threading.Event()
    engine._gpu, engine.gpu_mode = None, "off"
    engine._cpu = FakeRuntime(tokenizer, values or {}, truth)
    return engine


class V2EngineTests(unittest.TestCase):
    VALUES = {"weather": -1.0, "invoice": 0.5, "refund": 2.0, "spam": -0.2, "other": 0.1}

    def predict(self, engine, questions, state="Please refund my invoice"):
        return engine.predict("openchoice-latest", state, questions)

    def test_choice_symmetry_end_to_end(self):
        options = ("weather", "invoice", "refund", "spam", "other")
        truth = softmax([self.VALUES[o] for o in options])
        biased = self.predict(fake_engine("none", values=self.VALUES), [Decision("Classify", options, "choice")])
        self.assertGreater(np.max(np.abs(softmax(biased.logits[0]) - truth)), 1e-2)
        pooled = self.predict(fake_engine("cyclic", values=self.VALUES), [Decision("Classify", options, "choice")])
        self.assertLess(np.max(np.abs(softmax(pooled.logits[0]) - truth)), 1e-6)
        self.assertEqual(pooled.telemetry["branches"], 5)

    def test_noul_dual_polarity_end_to_end(self):
        decision = Decision("The customer wants a refund.", ("True", "False"), "noul")
        single = self.predict(fake_engine("none", truth=0.8), [decision])
        self.assertAlmostEqual(single.logits[0][0], 0.8 + FakeRuntime.ACQ, places=5)
        dual = self.predict(fake_engine("fast2", truth=0.8), [decision])
        self.assertLess(abs(dual.logits[0][0] - 0.8), 1e-6)
        criteria = Decision("Status?", ("paid", "unpaid"), "noul", true_criterion="paid", false_criterion="unpaid")
        self.assertEqual(len(self.predict(fake_engine("fast2"), [criteria]).logits[0]), 2)

    def test_score_modes_and_shared_prefix_telemetry(self):
        engine = fake_engine("cyclic", values=self.VALUES)
        rubric = ("weather", "invoice", "refund")
        questions = [
            Decision("Score it", rubric, "score"),
            Decision("Score it", rubric, "score", score_mode="independent"),
            Decision("Pick", ("weather", "refund"), "choice"),
        ]
        state = "x" * 700
        prediction = self.predict(engine, questions, state=state)
        # Categorical: 1 branch, never permuted even under cyclic symmetry.
        expected = softmax([self.VALUES[o] + FakeRuntime.BIAS[j] for j, o in enumerate(rubric)])
        self.assertLess(np.max(np.abs(softmax(prediction.logits[0]) - expected)), 1e-6)
        self.assertIsNone(prediction.supports[0])
        self.assertEqual(len(prediction.supports[1]), 3)
        self.assertIsNone(prediction.supports[2])
        telemetry = prediction.telemetry
        self.assertEqual(telemetry["branches"], 1 + 3 + 2)
        prefix = engine._cpu.prefixes[-1][0]
        # Exact LCP: the shared template + Evidence (+ common question text), no 512 floor.
        self.assertEqual(telemetry["unique_prefix_tokens"], len(prefix))
        self.assertGreater(len(prefix), 700)
        self.assertNotEqual(len(prefix) % 512, 0)
        self.assertEqual(prediction.input_tokens, telemetry["unique_prefix_tokens"] + telemetry["suffix_tokens"])
        self.assertLess(prediction.input_tokens, telemetry["naive_tokens"])
        self.assertTrue(all(value <= 0 for value in telemetry["m_legal"]))

    def test_mask_modes_split_at_evidence(self):
        for mode, prefix_causal, suffix_causal in (("suffix_nc", True, False), ("block_nc", False, False)):
            engine = fake_engine("none", mask_mode=mode, values=self.VALUES)
            self.predict(engine, [Decision("Pick", ("weather", "refund"), "choice"),
                                  Decision("Pick", ("weather", "invoice"), "choice")], state="short state")
            prefix, causal = engine._cpu.prefixes[-1]
            self.assertEqual(causal, prefix_causal)
            self.assertTrue(FakeTokenizer().decode(prefix).endswith('Evidence: "short state"\n'))
            self.assertEqual({c for _, c in engine._cpu.waves}, {suffix_causal})
        engine = fake_engine("none", mask_mode="block_nc", values=self.VALUES)
        with self.assertRaises(InputTooLong):
            self.predict(engine, [Decision("Pick", ("weather", "refund"), "choice")], state="y" * 600)

    def test_waves_and_question_limits(self):
        engine = fake_engine("none", n_seq_max=4, values=self.VALUES)
        questions = [Decision(f"Question {i}", ("weather", "refund"), "choice") for i in range(10)]
        prediction = self.predict(engine, questions)
        self.assertEqual([n for n, _ in engine._cpu.waves], [3, 3, 3, 1])
        self.assertEqual(len(prediction.logits), 10)
        with self.assertRaises(UnsupportedDecision):
            self.predict(engine, [Decision("q", ("weather",), "choice")] * 1001)

    def test_temperature_applies_per_primitive(self):
        engine = fake_engine("none", values=self.VALUES, temperatures={"choice": 2.0, "score": 1.0, "noul": 4.0})
        prediction = self.predict(engine, [Decision("Pick", ("weather", "refund"), "choice"),
                                           Decision("Is it?", ("True", "False"), "noul")])
        z = [self.VALUES["weather"] + FakeRuntime.BIAS[0], self.VALUES["refund"] + FakeRuntime.BIAS[1]]
        self.assertLess(np.max(np.abs(softmax(prediction.logits[0]) - softmax(z, 2.0))), 1e-9)
        self.assertAlmostEqual(prediction.logits[1][0], (0.8 + FakeRuntime.ACQ) / 4.0, places=5)


# ---------------------------------------------------------------- server with a v2 engine


class FakeV2Engine:
    models = {"openchoice-v2": {"kind": "test-only"}}
    default_model = "openchoice-v2"
    max_questions, max_score_levels, max_total_options = 1000, 52, 65536

    def resolve(self, model):
        if model in (self.default_model, "openchoice-latest"):
            return self.default_model
        raise KeyError(model)

    def predict(self, model, state, questions, cancel=None):
        logits, supports = [], []
        for question in questions:
            if question.primitive == "score" and question.score_mode == "independent":
                values = [0.99] * len(question.options)
                supports.append(values)
                logits.append([math.log(v) for v in values])
            else:
                supports.append(None)
                logits.append([0.0] * len(question.options))
        return BatchPrediction(self.default_model, logits, 11, supports,
                               {"unique_prefix_tokens": 5, "suffix_tokens": 6})


class V2ServerTests(unittest.TestCase):
    def client(self, engine):
        client = TestClient(create_app(engine=engine, api_key="k"))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def post(self, client, questions):
        return client.post("/v1/systemone", headers={"Authorization": "Bearer k"},
                           json={"model": "openchoice-latest", "state": "s", "questions": questions})

    def test_thousand_questions_and_telemetry(self):
        client = self.client(FakeV2Engine())
        questions = {f"q{i}": {"type": "choice", "criteria": {"a": "x", "b": "y"}} for i in range(1000)}
        response = self.post(client, questions)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["answers"]), 1000)
        self.assertEqual(response.json()["usage"]["unique_prefix_tokens"], 5)
        self.assertEqual(response.json()["usage"]["suffix_tokens"], 6)
        questions["q1000"] = questions["q0"]
        self.assertEqual(self.post(client, questions).status_code, 422)

    def test_independent_score_supports_and_wide_rubric(self):
        client = self.client(FakeV2Engine())
        response = self.post(client, {
            "ind": {"type": "score", "criteria": ["low", "high"], "score_mode": "independent"},
            "cat": {"type": "score", "criteria": [f"l{i}" for i in range(20)]},
        })
        self.assertEqual(response.status_code, 200, response.text)
        answers = response.json()["answers"]
        self.assertEqual(answers["ind"]["supports"], {"0": 0.99, "1": 0.99})
        self.assertEqual(answers["ind"]["score_mode"], "independent")
        self.assertAlmostEqual(sum(answers["ind"]["probabilities"].values()), 1.0)
        self.assertNotIn("supports", answers["cat"])
        self.assertEqual(self.post(client, {"q": {"type": "score", "criteria": ["x"] * 53}}).status_code, 422)
        self.assertEqual(self.post(client, {"q": {"type": "score", "criteria": ["x"], "score_mode": "bogus"}}).status_code, 422)

    def test_v1_limits_remain_for_v1_engines(self):
        from test_api_contract import TinyEngine

        client = self.client(TinyEngine())
        questions = {f"q{i}": {"type": "choice", "criteria": {"a": "x"}} for i in range(65)}
        self.assertEqual(self.post(client, questions).status_code, 422)
        del questions["q64"]
        response = self.post(client, questions)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("unique_prefix_tokens", response.json()["usage"])


# ---------------------------------------------------------------- GGUF metadata graft


def tiny_gguf(path, arch="gemma4"):
    metadata = {
        "general.architecture": gguf_meta.GGUFValue(gguf_meta.STRING, arch),
        "general.alignment": gguf_meta.GGUFValue(gguf_meta.UINT32, 32),
        f"{arch}.block_count": gguf_meta.GGUFValue(gguf_meta.UINT32, 2),
        f"{arch}.attention.sliding_window_pattern": gguf_meta.GGUFValue(gguf_meta.ARRAY, [True, False], gguf_meta.BOOL),
        "tokenizer.ggml.tokens": gguf_meta.GGUFValue(gguf_meta.ARRAY, ["a", "b"], gguf_meta.STRING),
    }
    name = b"t.weight"
    tensor = struct.pack("<Q", len(name)) + name + struct.pack("<IQQ", 2, 2, 2) + struct.pack("<IQ", 0, 0)
    data = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    Path(path).write_bytes(gguf_meta.encode_header(3, metadata, [tensor], 32) + data)
    return data


class GraftTests(unittest.TestCase):
    def setUp(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("graft", ROOT / "scripts" / "graft_decision_metadata.py")
        self.graft = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.graft)

    def test_graft_round_trip_preserves_tensor_data(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "in.gguf", Path(directory) / "out.gguf"
            data = tiny_gguf(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            receipt = self.graft.graft(source, output, temperatures={"choice": 1.25, "score": 0.75, "noul": 2.0},
                                       decision_type="slot", non_causal_dense=True, expect_sha256=digest)
            header = gguf_meta.read_header(output)
            self.assertAlmostEqual(header.get("gemma4.decision.temperature.choice"), 1.25)
            self.assertAlmostEqual(header.get("gemma4.decision.temperature.score"), 0.75)
            self.assertAlmostEqual(header.get("gemma4.decision.temperature.noul"), 2.0)
            self.assertEqual(header.get("gemma4.decision.type"), "slot")
            self.assertIs(header.get("gemma4.attention.non_causal_dense"), True)
            self.assertEqual(header.get("gemma4.attention.sliding_window_pattern"), [True, False])
            self.assertEqual(output.read_bytes()[header.data_offset:], data)
            self.assertEqual(receipt["input_sha256"], digest)
            self.assertEqual(receipt["output_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertEqual(receipt["tensor_data_sha256"], hashlib.sha256(data).hexdigest())
            # Re-grafting replaces keys instead of duplicating them.
            again = Path(directory) / "again.gguf"
            self.graft.graft(output, again, temperatures={"choice": 3.0})
            self.assertAlmostEqual(gguf_meta.read_header(again).get("gemma4.decision.temperature.choice"), 3.0)

    def test_graft_rejects_bad_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "in.gguf", Path(directory) / "out.gguf"
            tiny_gguf(source)
            with self.assertRaises(ValueError):
                self.graft.graft(source, output, temperatures={"choice": 1.0}, expect_sha256="0" * 64)
            for value in (0.4, 4.5, float("nan")):
                with self.assertRaises(ValueError):
                    self.graft.graft(source, output, temperatures={"choice": value})
            with self.assertRaises(ValueError):
                self.graft.graft(source, source, temperatures={"choice": 1.0})
            Path(directory, "bad.gguf").write_bytes(b"nope")
            with self.assertRaises(ValueError):
                gguf_meta.read_header(Path(directory, "bad.gguf"))


# ---------------------------------------------------------------- compiled bridge


@unittest.skipUnless((RUNTIME / "build.json").is_file(), "run scripts/build_llamacpp.sh cpu first")
class BridgeTests(unittest.TestCase):
    def test_compiled_bridge_loads_with_abi_v2(self):
        from openchoice.llamacpp import BRIDGE_ABI, LLAMA_COMMIT, _library, _sha256

        library = RUNTIME / "llamacpp-bridge-cpu.so"
        self.assertTrue(library.is_file(), "build.json exists but the CPU bridge is missing")
        lib = _library(library)
        self.assertEqual(lib.oc_abi_version(), 2)
        self.assertEqual(BRIDGE_ABI, 2)
        self.assertIn(lib.oc_has_gpu(), (0, 1))
        for name in ("oc_open_v2", "oc_open", "oc_prefix", "oc_fork_eval", "oc_lora", "oc_eval",
                     "oc_save_prefix", "oc_restore_prefix", "oc_clear", "oc_close", "oc_media_prepare"):
            self.assertTrue(hasattr(lib, name), name)
        build = json.loads((RUNTIME / "build.json").read_text())
        self.assertEqual(build["llama_commit"], LLAMA_COMMIT)
        self.assertEqual(build["bridge_source_sha256"], _sha256(ROOT / "openchoice" / "llamacpp_bridge.cpp"))
        self.assertEqual(build["patch_sha256"], _sha256(ROOT / "patches" / "gemma4-dense-only.patch"))
        # A missing model fails cleanly with a null handle, not a crash.
        abort = C.CFUNCTYPE(C.c_bool, C.c_void_p)(lambda _: False)
        self.assertFalse(lib.oc_open_v2(b"/nonexistent.gguf", b"", 1, 0, 1024, 256, 4, 0, abort, None))

    def test_patch_is_applied_to_the_pinned_tree(self):
        source = RUNTIME / "llama.cpp" / "src" / "models" / "gemma4.cpp"
        if not source.is_file():
            self.skipTest("llama.cpp source tree not present")
        text = source.read_text()
        self.assertIn("LLM_KV_ATTENTION_NON_CAUSAL_DENSE", text)
        self.assertIn("OC_GEMMA4_NON_CAUSAL_DENSE", text)
        self.assertIn("LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY", text)

    def test_auto_nc_falls_back_to_causal_suffix_when_suffix_exceeds_ubatch(self):
        from openchoice.llamacpp import LlamaCppEngine, RuntimeConfig, _Branch

        calls = []

        class FakeRuntime:
            def prefix(self, tokens, *, causal):
                calls.append(("prefix", len(tokens), causal))

            def fork_eval(self, suffixes, answers, *, causal):
                calls.append(("fork", [len(s) for s in suffixes], causal))
                return ([[0.5, -0.5] for _ in suffixes], [1.0 for _ in suffixes])

        eng = object.__new__(LlamaCppEngine)
        eng.mask_mode = "auto_nc"
        eng.config = RuntimeConfig(n_ctx=256, n_ubatch=16, n_seq_max=4, kv_q8=False)
        eng._tokenize = lambda branches: ([[1] * 10 + [2] * 30], 10)
        eng._answer_ids = lambda branch, cache: [1, 2]
        outputs, log_z = [None], [None]
        eng._v2_group(
            FakeRuntime(), [_Branch("h", "t", ("a", "b"))], {}, None, [0], outputs, log_z
        )
        # Prefix (10 <= 16) stays non-causal; suffix (30 > 16) falls back to causal streaming.
        self.assertEqual(calls, [("prefix", 10, False), ("fork", [30], True)])
        self.assertEqual(outputs[0], [0.5, -0.5])


@unittest.skipUnless(os.environ.get("OC_TEST_GGUF") and (RUNTIME / "llamacpp-bridge-cpu.so").is_file(),
                     "set OC_TEST_GGUF to a small GGUF model to run real-decode checks")
class BridgeDecodeTests(unittest.TestCase):
    """oc_prefix + oc_fork_eval reproduce full-sequence oc_eval logits exactly."""

    @classmethod
    def setUpClass(cls):
        from openchoice.llamacpp import RuntimeConfig, _library, _Runtime

        cls.lib = _library(RUNTIME / "llamacpp-bridge-cpu.so")
        model = os.environ["OC_TEST_GGUF"]
        cls.forked = _Runtime(cls.lib, model, "", 4, 0, RuntimeConfig(2048, 256, 8, False))
        cls.single = _Runtime(cls.lib, model, "", 4, 0, RuntimeConfig(2048, 256, 1, False))
        cls.vocab = int(os.environ.get("OC_TEST_GGUF_VOCAB", "200"))

    @classmethod
    def tearDownClass(cls):
        cls.forked.close()
        cls.single.close()

    def test_fork_matches_full_decode(self):
        rng = random.Random(3)
        prefix = [rng.randrange(1, self.vocab) for _ in range(37)]
        suffixes = [[rng.randrange(1, self.vocab) for _ in range(rng.randrange(1, 9))] for _ in range(11)]
        answers = [[1, 2, 3, 5]] * len(suffixes)
        self.forked.prefix(prefix, causal=True)
        values, log_z = self.forked.fork_eval(suffixes, answers, causal=True)
        for suffix, value, partition in zip(suffixes, values, log_z):
            full = self.single.eval(prefix + suffix, answers[0])
            self.assertLess(max(abs(a - b) for a, b in zip(value, full)), 2e-3)
            self.assertTrue(math.isfinite(partition))
            self.assertLessEqual(m_legal(value, partition), 1e-5)
        # Second call reuses the same prefix (branches were removed after each wave).
        again, _ = self.forked.fork_eval(suffixes[:2], answers[:2], causal=True)
        self.assertLess(max(abs(a - b) for a, b in zip(again[0], values[0])), 1e-4)

    def test_non_causal_limits_return_errors(self):
        with self.assertRaises(InputTooLong):
            self.forked.prefix(list(range(1, 300)), causal=False)
        self.forked.prefix([1, 2, 3], causal=True)
        with self.assertRaises(InputTooLong):
            self.forked.fork_eval([list(range(1, 300))], [[1]], causal=False)
        values, _ = self.forked.fork_eval([[4, 5], [6, 7, 8]], [[1, 2], [1, 2]], causal=False)
        self.assertEqual(len(values), 2)


if __name__ == "__main__":
    unittest.main()
