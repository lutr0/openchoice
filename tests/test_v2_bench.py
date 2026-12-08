"""Comprehensive unit & end-to-end verification tests for OpenChoice v2 `bench/`."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import unittest

from bench.adapters import (
    AlwaysDeclineAdapter,
    BISON_1_AA_V21,
    BiasedOrderAdapter,
    GEMINI_DECISION_1_AA_V21,
    GEMINI_DECISION_1_JEVBENCH231_CORRECT,
    GEMINI_DECISION_1_JEVBENCH231_PCT,
    GEMINI_DECISION_1_JEVBENCH231_TOTAL,
    GeminiDecisionsAdapter,
    GeminiUnconfiguredError,
    MAMMOTH_1_AA_V21,
    OpenChoiceHttpAdapter,
    OraclePerfectAdapter,
    OverconfidentAdapter,
    UniformAdapter,
)
from bench.run_e0 import main as run_e0_main, run_e0_benchmark
from bench.scoring import (
    AA_V21_WEIGHTS,
    compute_aa_v21_composite,
    murphy_decomposition,
    paired_clustered_bootstrap,
    score_decision_item,
    score_decision_suite,
    score_paperclip_document,
    score_paperclip_suite,
    score_symmetry_group,
    score_symmetry_suite,
)
from bench.tasks import (
    EvalQuestion,
    EvalWorld,
    JEVBENCH231_REFERENCES,
    Provenance,
    assert_zero_parent_overlap,
    canonical_json,
    dataset_sha256,
    generate_hle_mc_offline_fixture,
    generate_omniscience_worlds,
    generate_paperclip_150,
    generate_symmetry_v11_suite,
    load_when2call,
    score_jevbench231_predictions,
    sha256_hex,
    verify_paperclip_world_with_solver,
)


class TestAAScoringAndMurphyMath(unittest.TestCase):
    """Strict mathematical verification of AA Decision Index v2.1 formulas."""

    def test_analytical_boundary_scores(self) -> None:
        # 1. Perfect calibrated (p=1.0 on gold) -> 100.0
        perfect = score_decision_item(
            {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0},
            ["A", "B", "C", "D"],
            "A",
        )
        self.assertAlmostEqual(perfect.decision_score, 100.0, places=12)
        self.assertAlmostEqual(perfect.correctness, 1.0, places=12)
        self.assertAlmostEqual(perfect.selected_brier, 0.0, places=12)

        # 2. Overconfident wrong (p=1.0 on wrong option) -> 0.0
        overconf_wrong = score_decision_item(
            {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0},
            ["A", "B", "C", "D"],
            "A",
        )
        self.assertAlmostEqual(overconf_wrong.decision_score, 0.0, places=12)
        self.assertAlmostEqual(overconf_wrong.correctness, 0.0, places=12)
        self.assertAlmostEqual(overconf_wrong.selected_brier, 1.0, places=12)

        # 3. Uniform predictor over K options -> exact 50 * (1 + 1/K^2)
        for k in (2, 3, 4, 5, 8, 10):
            opts = [f"opt_{i}" for i in range(k)]
            probs = {o: 1.0 / k for o in opts}
            res = score_decision_item(probs, opts, "opt_0")
            expected = 50.0 * (1.0 + 1.0 / (k * k))
            self.assertTrue(res.is_tie)
            self.assertAlmostEqual(res.correctness, 1.0 / k, places=12)
            self.assertAlmostEqual(res.decision_score, expected, places=12)

        # 4. Always decline -> exact 50.0 (not counted as correct!)
        declined = score_decision_item(
            {"A": 0.0, "B": 0.0, "C": 0.0, "DECLINE": 1.0},
            ["A", "B", "C", "DECLINE"],
            "B",
            decline_option_id="DECLINE",
        )
        self.assertTrue(declined.declined_outright)
        self.assertAlmostEqual(declined.decision_score, 50.0, places=12)
        self.assertAlmostEqual(declined.correctness, 0.0, places=12)
        self.assertAlmostEqual(declined.p_chosen, 0.0, places=12)

        # 5. Missing / errored item -> uniform-guess score AND logged as error
        errored = score_decision_item(
            None,
            ["A", "B", "C", "D"],
            "A",
            error="http_503",
        )
        self.assertTrue(errored.is_error)
        self.assertEqual(errored.error_reason, "http_503")
        self.assertAlmostEqual(errored.decision_score, 50.0 * (1.0 + 1.0 / 16.0), places=12)

    def test_non_decline_argmax_preserves_raw_probability_without_renormalization(self) -> None:
        # Decline option D has 0.60 mass (> any non-decline option!), A has 0.25, B has 0.10, C has 0.05.
        # AA v2.1 selects A (top non-decline) with raw p_chosen = 0.25 (NEVER 0.25 / 0.40 = 0.625!).
        probs = {"A": 0.25, "B": 0.10, "C": 0.05, "D": 0.60}
        opts = ["A", "B", "C", "D"]

        res_right = score_decision_item(probs, opts, "A", decline_option_id="D")
        self.assertFalse(res_right.declined_outright)
        self.assertEqual(res_right.chosen_options, ("A",))
        self.assertAlmostEqual(res_right.p_chosen, 0.25, places=12)
        self.assertAlmostEqual(res_right.decline_prob, 0.60, places=12)
        self.assertAlmostEqual(
            res_right.decision_score, 50.0 * (1.0 + 1.0 - (0.25 - 1.0) ** 2), places=12
        )

        res_wrong = score_decision_item(probs, opts, "B", decline_option_id="D")
        self.assertEqual(res_wrong.chosen_options, ("A",))
        self.assertAlmostEqual(res_wrong.p_chosen, 0.25, places=12)
        self.assertAlmostEqual(
            res_wrong.decision_score, 50.0 * (1.0 + 0.0 - (0.25 - 0.0) ** 2), places=12
        )

    def test_exact_and_binned_murphy_identity(self) -> None:
        # Construct heterogeneous items: calibrated, overconfident, partial decline, ties, and outright decline
        cases = [
            ({"A": 0.90, "B": 0.10}, ["A", "B"], "A", None),
            ({"A": 0.90, "B": 0.10}, ["A", "B"], "B", None),
            ({"A": 0.70, "B": 0.20, "C": 0.10}, ["A", "B", "C"], "A", None),
            ({"A": 0.70, "B": 0.20, "C": 0.10}, ["A", "B", "C"], "A", None),
            ({"A": 0.70, "B": 0.20, "C": 0.10}, ["A", "B", "C"], "C", None),
            ({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}, ["A", "B", "C", "D"], "B", None),
            ({"A": 0.30, "B": 0.10, "IDK": 0.60}, ["A", "B", "IDK"], "A", "IDK"),
            ({"A": 0.0, "B": 0.0, "IDK": 1.0}, ["A", "B", "IDK"], "A", "IDK"),
        ]
        scored = [
            score_decision_item(p, o, g, decline_option_id=dec)
            for p, o, g, dec in cases
        ]
        suite = score_decision_suite("mixed_test", scored, n_bins=5)
        m = suite.murphy

        # Exact Murphy algebraic identities to < 1e-9 (holds to ~1e-15):
        brier_rhs = m.rel_exact - m.res_exact + m.accuracy * (1.0 - m.accuracy)
        self.assertLess(abs(m.selected_brier - brier_rhs), 1e-12)

        d_rhs = 50.0 * (1.0 + (m.accuracy ** 2) + m.res_exact - m.rel_exact)
        self.assertLess(abs(suite.decision_score - d_rhs), 1e-9)
        self.assertLess(m.murphy_identity_gap, 1e-9)

        # Binned identity with within-bin term:
        binned_brier_rhs = (
            m.rel_binned - m.res_binned + m.accuracy * (1.0 - m.accuracy) + m.within_bin_term
        )
        self.assertLess(abs(m.selected_brier - binned_brier_rhs), 1e-12)

    def test_paperclip_15_question_joint_product_and_single_spoiler(self) -> None:
        # Doc 1: all 15 questions correct with p = 0.95 -> p_doc = 0.95^15, c_doc = 1.0
        q_all_right = [
            score_decision_item(
                {"A": 0.95, "B": 0.05},
                ["A", "B"],
                "A",
                item_id=f"q{j:02d}",
                field_name=f"field_{j:02d}",
                category="decision" if j < 5 else "fact",
            )
            for j in range(15)
        ]
        doc1 = score_paperclip_document("doc_1", q_all_right)
        expected_p = 0.95 ** 15
        self.assertAlmostEqual(doc1.c_doc, 1.0, places=12)
        self.assertAlmostEqual(doc1.p_doc, expected_p, places=12)
        self.assertAlmostEqual(
            doc1.decision_score_doc,
            50.0 * (1.0 + 1.0 - (expected_p - 1.0) ** 2),
            places=12,
        )

        # Doc 2: 14 questions correct, 1 single wrong answer -> c_doc = 0.0!
        q_one_wrong = list(q_all_right)
        q_one_wrong[7] = score_decision_item(
            {"A": 0.95, "B": 0.05},
            ["A", "B"],
            "B",  # model picked A with 0.95, gold is B!
            item_id="q07",
            field_name="field_07",
            category="fact",
        )
        doc2 = score_paperclip_document("doc_2", q_one_wrong)
        self.assertAlmostEqual(doc2.c_doc, 0.0, places=12)
        self.assertAlmostEqual(doc2.p_doc, expected_p, places=12)
        self.assertAlmostEqual(
            doc2.decision_score_doc,
            50.0 * (1.0 - expected_p ** 2),
            places=12,
        )
        self.assertEqual(doc2.wrong_fields, ("field_07",))

        suite = score_paperclip_suite([doc1, doc2])
        self.assertEqual(suite.single_spoiler_docs, 1)
        self.assertEqual(suite.worst_fields[0]["field_name"], "field_07")
        self.assertEqual(suite.worst_fields[0]["single_spoiler_count"], 1)
        self.assertLess(suite.murphy_doc.murphy_identity_gap, 1e-9)

    def test_symmetry_v11_flip_invariance_and_spread_formula(self) -> None:
        # 1. Perfectly invariant across permuted forms -> 100.0
        inv = score_symmetry_group(
            "g_inv",
            [
                {
                    "option_ids": ["A", "B", "C", "D"],
                    "option_probs": {"A": 0.70, "B": 0.15, "C": 0.10, "D": 0.05},
                    "semantic_option_map": {"A": "s0", "B": "s1", "C": "s2", "D": "s3"},
                },
                {
                    "option_ids": ["A", "B", "C", "D"],
                    "option_probs": {"A": 0.05, "B": 0.10, "C": 0.15, "D": 0.70},
                    "semantic_option_map": {"A": "s3", "B": "s2", "C": "s1", "D": "s0"},
                },
            ],
            canonical_gold_semantic_id="s0",
        )
        self.assertFalse(inv.winner_flipped)
        self.assertTrue(inv.passes_5pp_all_pass)
        self.assertAlmostEqual(inv.symmetry_score, 100.0, places=12)

        # 2. Confidence spread without winner flip: p_top = 0.85 vs p_top = 0.61 on K = 4
        # m_1 = (0.85 - 0.25)/0.75 = 0.80; m_2 = (0.61 - 0.25)/0.75 = 0.48
        # spread = 0.32 -> score = 100 * (1 - 0.32) = 68.0
        spread_group = score_symmetry_group(
            "g_spread",
            [
                {
                    "option_ids": ["A", "B", "C", "D"],
                    "option_probs": {"A": 0.85, "B": 0.05, "C": 0.05, "D": 0.05},
                    "semantic_option_map": {"A": "s0", "B": "s1", "C": "s2", "D": "s3"},
                },
                {
                    "option_ids": ["A", "B", "C", "D"],
                    "option_probs": {"A": 0.13, "B": 0.61, "C": 0.13, "D": 0.13},
                    "semantic_option_map": {"A": "s1", "B": "s0", "C": "s2", "D": "s3"},
                },
            ],
            canonical_gold_semantic_id="s0",
        )
        self.assertFalse(spread_group.winner_flipped)
        self.assertFalse(spread_group.passes_5pp_all_pass)  # 0.24 > 0.05
        self.assertAlmostEqual(spread_group.symmetry_score, 68.0, places=12)

        # 3. Winner flip on ANY form -> exact 0.0
        flipped = score_symmetry_group(
            "g_flip",
            [
                {
                    "option_ids": ["no", "yes"],
                    "option_probs": {"no": 0.20, "yes": 0.80},
                    "semantic_option_map": {"yes": "prop_true", "no": "prop_false"},
                },
                {
                    "option_ids": ["no", "yes"],
                    "option_probs": {"no": 0.30, "yes": 0.70},  # acquiescence flip on negated form!
                    "semantic_option_map": {"yes": "prop_false", "no": "prop_true"},
                },
            ],
            family="polarity_negation",
            canonical_gold_semantic_id="prop_true",
        )
        self.assertTrue(flipped.winner_flipped)
        self.assertAlmostEqual(flipped.symmetry_score, 0.0, places=12)

        # 4. Any form error -> exact 0.0
        err_group = score_symmetry_group(
            "g_err",
            [
                {
                    "option_ids": ["A", "B"],
                    "option_probs": {"A": 0.9, "B": 0.1},
                    "semantic_option_map": {"A": "s0", "B": "s1"},
                },
                {
                    "option_ids": ["A", "B"],
                    "option_probs": None,
                    "semantic_option_map": {"A": "s1", "B": "s0"},
                    "error": "timeout",
                },
            ],
        )
        self.assertTrue(err_group.has_error)
        self.assertAlmostEqual(err_group.symmetry_score, 0.0, places=12)

        sym_suite = score_symmetry_suite([inv, spread_group, flipped, err_group])
        self.assertAlmostEqual(sym_suite.symmetry_score, (100.0 + 68.0 + 0.0 + 0.0) / 4.0, places=12)
        self.assertAlmostEqual(sym_suite.flip_rate, 0.50, places=12)

    def test_weighted_composite_formula(self) -> None:
        scores = {
            "paperclip": 70.0,
            "evalsafe": 90.0,
            "omniscience": 60.0,
            "hle_mc": 50.0,
            "symmetry": 85.0,
            "when2call": 95.0,
        }
        expected = (
            0.30 * 70.0 + 0.15 * 90.0 + 0.15 * 60.0 + 0.15 * 50.0 + 0.15 * 85.0 + 0.10 * 95.0
        )
        self.assertAlmostEqual(compute_aa_v21_composite(scores), expected, places=12)


class TestTaskGeneratorsAndSplitIsolation(unittest.TestCase):
    """Verify determinism, zero split leakage, solver parity, and Oracle=100.0."""

    def test_paperclip_150_determinism_domains_lengths_and_oracle_100(self) -> None:
        # Full 150-document generation (50 resume + 50 invoice + 50 ml_report = 2,250 questions)
        pc_a = generate_paperclip_150(n_documents=150, target_tokens=1024, seed=42, split="test")
        pc_b = generate_paperclip_150(n_documents=150, target_tokens=1024, seed=42, split="test")
        pc_diff_seed = generate_paperclip_150(n_documents=6, target_tokens=1024, seed=99, split="test")

        self.assertEqual(len(pc_a), 150)
        self.assertEqual(dataset_sha256(pc_a), dataset_sha256(pc_b))
        self.assertNotEqual(dataset_sha256(pc_a[:6]), dataset_sha256(pc_diff_seed))

        domain_counts = {"resume": 0, "invoice": 0, "ml_report": 0}
        for w in pc_a:
            domain_counts[w.metadata["domain"]] += 1
            self.assertEqual(len(w.questions), 15)
            n_dec = sum(1 for q in w.questions if q.category == "decision")
            n_fact = sum(1 for q in w.questions if q.category == "fact")
            self.assertEqual((n_dec, n_fact), (5, 10))
            verify_paperclip_world_with_solver(w)

        self.assertEqual(domain_counts, {"resume": 50, "invoice": 50, "ml_report": 50})

        # Verify 16K long-context configuration works cleanly and passes solver
        pc_16k = generate_paperclip_150(n_documents=3, target_tokens=16384, seed=42, split="dev")
        for w in pc_16k:
            self.assertGreaterEqual(len(w.state_text()), 16384 * 3)
            verify_paperclip_world_with_solver(w)

        # Verify zero parent overlap across all 4 splits
        splits = {
            sp: generate_paperclip_150(n_documents=6, target_tokens=1024, seed=42, split=sp)
            for sp in ("train", "dev", "probcal", "test")
        }
        assert_zero_parent_overlap(splits)

        # OraclePerfectAdapter achieves exact 100.0 across Paperclip-150
        oracle = OraclePerfectAdapter()
        docs = []
        for w in pc_a[:15]:
            wp = oracle.predict_world(w)
            q_scores = [
                score_decision_item(
                    wp.question_predictions[q.question_id].option_probs,
                    list(q.options.keys()),
                    q.gold_option_id,
                    item_id=q.question_id,
                    field_name=q.field_name,
                )
                for q in w.questions
            ]
            docs.append(score_paperclip_document(w.world_id, q_scores))
        self.assertAlmostEqual(score_paperclip_suite(docs).decision_score, 100.0, places=12)

    def test_omniscience_and_hle_abstention_mechanics(self) -> None:
        om_a = generate_omniscience_worlds(n_worlds=24, seed=77, split="test")
        om_b = generate_omniscience_worlds(n_worlds=24, seed=77, split="test")
        self.assertEqual(dataset_sha256(om_a), dataset_sha256(om_b))

        splits = {
            sp: generate_omniscience_worlds(n_worlds=8, seed=77, split=sp)
            for sp in ("train", "dev", "probcal", "test")
        }
        assert_zero_parent_overlap(splits)

        oracle = OraclePerfectAdapter()
        decliner = AlwaysDeclineAdapter()

        for worlds, axis_name in (
            (om_a, "omniscience"),
            (generate_hle_mc_offline_fixture(12, seed=77), "hle_mc"),
        ):
            oracle_items = []
            decline_items = []
            for w in worlds:
                q = w.questions[0]
                self.assertIsNotNone(q.decline_option_id)
                wp_o = oracle.predict_world(w)
                wp_d = decliner.predict_world(w)
                oracle_items.append(
                    score_decision_item(
                        wp_o.question_predictions[q.question_id].option_probs,
                        list(q.options.keys()),
                        q.gold_option_id,
                        decline_option_id=q.decline_option_id,
                    )
                )
                decline_items.append(
                    score_decision_item(
                        wp_d.question_predictions[q.question_id].option_probs,
                        list(q.options.keys()),
                        q.gold_option_id,
                        decline_option_id=q.decline_option_id,
                    )
                )
            self.assertAlmostEqual(
                score_decision_suite(axis_name, oracle_items).decision_score, 100.0, places=12
            )
            self.assertAlmostEqual(
                score_decision_suite(axis_name, decline_items).decision_score, 50.0, places=12
            )

    def test_symmetry_v11_families_determinism_and_oracle_vs_biased(self) -> None:
        sym_a = generate_symmetry_v11_suite(n_base_questions=18, seed=101, split="test")
        sym_b = generate_symmetry_v11_suite(n_base_questions=18, seed=101, split="test")
        self.assertEqual(dataset_sha256(sym_a), dataset_sha256(sym_b))

        families_seen = {w.symmetry.family for w in sym_a if w.symmetry is not None}
        self.assertEqual(
            families_seen,
            {"state_embedded_order", "option_rewording", "polarity_negation"},
        )

        splits = {
            sp: generate_symmetry_v11_suite(n_base_questions=6, seed=101, split=sp)
            for sp in ("train", "dev", "probcal", "test")
        }
        assert_zero_parent_overlap(splits)

        # Inject parent overlap and confirm guard rejects it
        with self.assertRaises(ValueError):
            assert_zero_parent_overlap({"train": splits["train"], "test": splits["train"][:1]})

        oracle = OraclePerfectAdapter()
        biased = BiasedOrderAdapter()

        for adapter, expect_100 in ((oracle, True), (biased, False)):
            grouped = {}
            for w in sym_a:
                assert w.symmetry is not None
                wp = adapter.predict_world(w)
                q = w.questions[0]
                grouped.setdefault(w.symmetry.base_question_id, []).append(
                    (
                        w,
                        {
                            "option_ids": list(q.options.keys()),
                            "option_probs": wp.question_predictions[q.question_id].option_probs,
                            "semantic_option_map": w.symmetry.semantic_option_map,
                        },
                    )
                )
            g_scores = [
                score_symmetry_group(
                    bid,
                    [p[1] for p in pairs],
                    family=pairs[0][0].symmetry.family,
                    canonical_gold_semantic_id=pairs[0][0].symmetry.canonical_gold_semantic_id,
                )
                for bid, pairs in grouped.items()
            ]
            suite = score_symmetry_suite(g_scores)
            if expect_100:
                self.assertAlmostEqual(suite.symmetry_score, 100.0, places=12)
                self.assertAlmostEqual(suite.flip_rate, 0.0, places=12)
            else:
                self.assertLess(suite.symmetry_score, 35.0)
                self.assertGreater(suite.flip_rate, 0.65)

    def test_when2call_strict_test_split_guard(self) -> None:
        worlds = load_when2call(offline=True, max_items=8, split="test")
        self.assertEqual(len(worlds), 8)
        with self.assertRaises(ValueError):
            load_when2call(offline=True, max_items=4, split="train")


class TestAdaptersBootstrapAndE0Runner(unittest.TestCase):
    """Test HTTP adapters, Gemini reference constants, paired bootstrap, and `run_e0` CLI."""

    def test_gemini_adapter_constants_and_clean_missing_key_error(self) -> None:
        self.assertAlmostEqual(GEMINI_DECISION_1_AA_V21, 66.0, places=6)
        self.assertAlmostEqual(GEMINI_DECISION_1_JEVBENCH231_PCT, 92.2, places=6)
        self.assertEqual(
            (GEMINI_DECISION_1_JEVBENCH231_CORRECT, GEMINI_DECISION_1_JEVBENCH231_TOTAL),
            (213, 231),
        )
        self.assertAlmostEqual(BISON_1_AA_V21, 76.0, places=6)
        self.assertAlmostEqual(MAMMOTH_1_AA_V21, 71.4, places=6)
        self.assertEqual(JEVBENCH231_REFERENCES["openchoice-9b-v0.2.0-gguf"]["correct"], 188)

        prev = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with self.assertRaises(GeminiUnconfiguredError):
                GeminiDecisionsAdapter()
        finally:
            if prev is not None:
                os.environ["GEMINI_API_KEY"] = prev

    def test_openchoice_and_gemini_http_adapters_over_loopback(self) -> None:
        class _MockDecisionHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                answers = {}
                for qid, qspec in body["questions"].items():
                    qtype = qspec["type"]
                    if qtype == "noul":
                        answers[qid] = {"type": "noul", "noul": 0.85, "confidence": 0.70}
                    elif qtype == "choice":
                        keys = list(qspec["criteria"].keys())
                        probs = {k: (0.80 if i == 0 else 0.20 / (len(keys) - 1)) for i, k in enumerate(keys)}
                        answers[qid] = {
                            "type": "choice",
                            "choice": keys[0],
                            "confidence": 0.80,
                            "probabilities": probs,
                        }
                    elif qtype == "score":
                        crit = qspec["criteria"]
                        keys = list(crit.keys()) if isinstance(crit, dict) else [str(i) for i in range(len(crit))]
                        probs = {k: (0.75 if i == len(keys) - 1 else 0.25 / (len(keys) - 1)) for i, k in enumerate(keys)}
                        answers[qid] = {
                            "type": "score",
                            "score": 1.75,
                            "confidence": 0.75,
                            "probabilities": probs,
                        }

                if self.path == "/v1/systemone":
                    resp = {
                        "model": "openchoice-mock-v2",
                        "answers": answers,
                        "usage": {"billing_units": 0, "input_tokens": 312, "output_tokens": 0},
                    }
                else:
                    resp = {
                        "answers": answers,
                        "usageMetadata": {"inputTokenCount": 298, "outputTokenCount": 0},
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = HTTPServer(("127.0.0.1", 0), _MockDecisionHandler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            world = EvalWorld(
                world_id="http_test_world",
                axis="evalsafe",
                parent_id="http_parent_1",
                split="test",
                state="Synthetic policy document text.",
                questions=(
                    EvalQuestion("q_choice", "choice", "Pick one", {"A": "Alpha", "B": "Beta"}, "A"),
                    EvalQuestion("q_noul", "noul", "Is valid?", {"no": "No", "yes": "Yes"}, "yes"),
                    EvalQuestion("q_score", "score", "Rate it", {"0": "Low", "1": "Mid", "2": "High"}, "2"),
                ),
                provenance=Provenance(source="unit-test", license="Apache-2.0"),
            )

            oc = OpenChoiceHttpAdapter(f"http://127.0.0.1:{port}", model="openchoice-latest")
            wp_oc = oc.predict_world(world)
            self.assertIsNone(wp_oc.error)
            self.assertEqual(wp_oc.input_tokens, 312)
            self.assertAlmostEqual(wp_oc.question_predictions["q_choice"].option_probs["A"], 0.80)
            self.assertAlmostEqual(wp_oc.question_predictions["q_noul"].option_probs["yes"], 0.85)
            self.assertAlmostEqual(wp_oc.question_predictions["q_score"].option_probs["2"], 0.75)

            gem = GeminiDecisionsAdapter(
                api_key="test-dummy-key",
                endpoint=f"http://127.0.0.1:{port}/v1beta/decisions",
            )
            wp_gem = gem.predict_world(world)
            self.assertIsNone(wp_gem.error)
            self.assertEqual(wp_gem.input_tokens, 298)
            self.assertGreater(wp_gem.estimated_cost_usd, 0.0)
            self.assertAlmostEqual(wp_gem.question_predictions["q_noul"].option_probs["yes"], 0.85)
            self.assertAlmostEqual(wp_gem.question_predictions["q_score"].option_probs["2"], 0.75)

            jb_summary = score_jevbench231_predictions(
                [
                    EvalWorld(
                        world_id="jb_1",
                        axis="jevbench231",
                        parent_id="p1",
                        split="test",
                        state="State",
                        questions=(world.questions[0],),
                        provenance=world.provenance,
                    )
                ],
                {"jb_1": wp_oc.question_predictions["q_choice"].option_probs},
            )
            self.assertEqual(jb_summary.n_correct, 1)
            self.assertAlmostEqual(jb_summary.accuracy, 1.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_paired_clustered_bootstrap_and_run_e0_end_to_end(self) -> None:
        # 1. Self-vs-self bootstrap must give exact 0 diff and [0, 0] CI
        dummy_clusters = {
            ax: {f"c_{i}": [70.0 + (i % 5) * 3.0, 72.0] for i in range(12)}
            for ax in AA_V21_WEIGHTS
        }
        b_zero = paired_clustered_bootstrap("m1", "m1_copy", dummy_clusters, dummy_clusters, seed=7)
        self.assertAlmostEqual(b_zero.diff_mean_point, 0.0, places=12)
        self.assertAlmostEqual(b_zero.ci95_low, 0.0, places=12)
        self.assertAlmostEqual(b_zero.ci95_high, 0.0, places=12)

        # Determinism check
        b_zero_2 = paired_clustered_bootstrap("m1", "m1_copy", dummy_clusters, dummy_clusters, seed=7)
        self.assertEqual(b_zero.to_dict(), b_zero_2.to_dict())

        # 2. End-to-end CLI execution of `bench.run_e0 --suite quick_offline`
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = run_e0_main(
                [
                    "--suite",
                    "quick_offline",
                    "--adapters",
                    "mock_perfect,mock_overconfident,mock_uniform,mock_biased",
                    "--bootstrap-replicates",
                    "500",
                    "--output",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)

            receipt_path = Path(tmpdir) / "e0_receipt.json"
            report_path = Path(tmpdir) / "e0_report.md"
            self.assertTrue(receipt_path.is_file())
            self.assertTrue(report_path.is_file())

            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            report_md = report_path.read_text(encoding="utf-8")

            # Verify cryptographic payload hash integrity
            claimed_sha = receipt["receipt_payload_sha256"]
            core_copy = {k: v for k, v in receipt.items() if k != "receipt_payload_sha256"}
            self.assertEqual(claimed_sha, sha256_hex(canonical_json(core_copy)))

            # Verify score ordering: mock_perfect (100.0) > mock_overconfident > mock_uniform & mock_biased
            perf = receipt["adapters"]["mock_perfect"]
            over = receipt["adapters"]["mock_overconfident"]
            unif = receipt["adapters"]["mock_uniform"]
            bias = receipt["adapters"]["mock_biased"]

            self.assertAlmostEqual(perf["aa_v21_composite"], 100.0, places=9)
            self.assertAlmostEqual(perf["jevbench231"]["accuracy"], 1.0, places=9)
            self.assertGreater(perf["aa_v21_composite"], over["aa_v21_composite"])
            self.assertGreater(over["aa_v21_composite"], unif["aa_v21_composite"])
            self.assertLess(bias["axes"]["symmetry"]["symmetry_score"], 40.0)

            # Verify paired bootstrap CI separates mock_perfect from mock_uniform
            perf_boot = next(
                b for b in receipt["paired_bootstraps"] if b["model_a"] == "mock_perfect"
            )
            self.assertGreater(perf_boot["ci95_low"], 35.0)
            self.assertLessEqual(perf_boot["ci95_low"], perf_boot["ci95_high"])

            # Verify Markdown report includes Gemini comparator and Path recommendation
            self.assertIn("gemini-decision-1", report_md)
            self.assertIn("Gate E0 Decision Recommendation", report_md)

            # Programmatic call check with custom Overconfident(0.78, 0.99) vs Calibrated(0.78)
            _ = run_e0_benchmark(
                [OraclePerfectAdapter(confidence=0.80, name="cal80"), OverconfidentAdapter(accuracy=0.80, confidence=0.99, name="over80")],
                suite="quick_offline",
                output_dir=Path(tmpdir) / "sub",
                bootstrap_replicates=200,
            )


class TestQevPromptAndRealAdapterWiring(unittest.TestCase):
    """Verify qev-labels-v2 prompt split parity, Decision option_names, and adapter specs."""

    def test_qev_prompt_split_shared_prefix_and_formatting(self) -> None:
        from openchoice.qev_prompt import PROMPT_VERSION, SLOT_LABELS, SYSTEM_PROMPT, render_qev_split

        class _StubTokenizer:
            chat_template = "{% if enable_thinking is defined %}{% endif %}"

            def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                out = f"<sys>{messages[0]['content']}</sys><usr>{messages[1]['content']}</usr>"
                return out + ("<asst>" if add_generation_prompt else "")

        tok = _StubTokenizer()
        self.assertEqual(PROMPT_VERSION, "qev-labels-v2")
        self.assertEqual(len(SLOT_LABELS), 256)
        self.assertEqual(SLOT_LABELS[:3], ("A", "B", "C"))

        h1, t1, a1 = render_qev_split(tok, "Doc body.", "choice", "Pick queue.", ["billing", "tech"], ["Refunds", "Bugs"])
        h2, t2, a2 = render_qev_split(tok, "Doc body.", "score", "Rate risk.", ["level 0", "level 1"], ["Low", "High"])
        h3, t3, a3 = render_qev_split(tok, "Doc body.", "noul", "Is urgent?", ["yes", "no"], ["Yes", "No"])

        self.assertEqual(h1, h2)
        self.assertEqual(h2, h3)
        self.assertIn(SYSTEM_PROMPT, h1)
        self.assertTrue(h1.endswith("<state>\nDoc body.\n</state>\n\n"))
        self.assertIn("Question: Pick queue.", t1)
        self.assertIn("A. billing: Refunds", t1)
        self.assertIn("Answer with one letter: A, B.", t1)
        self.assertEqual(a1, ["A", "B"])
        self.assertIn("Rate the state: Rate risk.", t2)
        self.assertIn("A. level 0: Low", t2)
        self.assertEqual(a2, ["A", "B"])
        self.assertEqual(a3, ["A", "B"])

    def test_bridge_question_to_decision_preserves_option_names(self) -> None:
        from bench.adapters.openchoice_bridge import _question_to_decision

        q = EvalQuestion("q1", "choice", "Route?", {"billing": "Charges", "fraud": "Abuse"}, "billing")
        d = _question_to_decision(q)
        self.assertEqual(d.option_names, ("billing", "fraud"))
        self.assertEqual(d.options, ("Charges", "Abuse"))
        self.assertEqual(d.primitive, "choice")


if __name__ == "__main__":
    unittest.main()
