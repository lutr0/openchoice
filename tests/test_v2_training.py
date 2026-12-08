"""Comprehensive offline CPU verification suite for OpenChoice v2 training stack.

Run with:
  python3 -m unittest tests/test_v2_training.py -v          (full Torch + pure-Python suite)
  uv run --group dev python -m unittest tests/test_v2_training.py -v  (pure-Python/NumPy subset)
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from decision_training.backbones import (
    BACKBONE_REGISTRY,
    build_hf_load_kwargs,
    load_dequantized_gguf_state_dict,
    resolve_backbone_spec,
    resolve_lora_target_modules,
    supports_enable_thinking,
)
from decision_training.calibrate_gguf import (
    CalibrationSample,
    build_calibration_artifact,
    fit_cross_fitted_temperature,
    fit_raw_temperature,
    load_calibration_json,
    save_calibration_json,
    shrink_temperature,
    verify_calibration_artifact,
)
from decision_training.orbits import (
    LIST_STYLES,
    align_to_canonical,
    assign_parent_splits,
    build_noul_negation_view,
    canonical_parent_hash,
    compute_inverse_perm,
    embed_options_in_state,
    generate_orbit_views,
    permute_choice_row,
    reword_options,
    validate_negation_pair,
    verify_no_split_leakage,
)
from decision_training.teacher import (
    generate_calibrated_teacher_targets,
    load_teacher_targets,
)
from openchoice.finetune.__main__ import build_parser
from openchoice.finetune.exporting import (
    build_convert_f16_command,
    build_imatrix_command,
    build_metadata_graft_command,
    build_quantize_command,
)
from openchoice.finetune.training import (
    DeterministicEpochSampler,
    prune_old_checkpoints,
    resolve_resume_dir,
)
from openchoice.integrity import sha256_file

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _make_choice_row(
    idx: int = 0,
    *,
    group_id: str | None = None,
    split: str = "train",
    gold: int = 0,
    license_name: str = "apache-2.0",
    context: str | None = None,
) -> dict:
    return {
        "schema_version": "openchoice-decision-v1",
        "id": f"choice-{idx}",
        "group_id": group_id or f"grp-{idx}",
        "source_id": "synthetic",
        "split": split,
        "primitive": "choice",
        "family": "test",
        "view": "base",
        "context": context or f"Ticket {idx}: Customer requests a refund for duplicate invoice #{100 + idx}.",
        "question": "Select the appropriate department.",
        "options": [
            {"id": "0", "text": "Billing and refunds"},
            {"id": "1", "text": "Account login access"},
            {"id": "2", "text": "Shipping logistics"},
        ],
        "target": {"kind": "class", "id": str(gold)},
        "target_mask": True,
        "provenance": {"source": "unit-test", "license": license_name},
    }


def _make_score_row(idx: int = 0, *, split: str = "train", gold: int = 1) -> dict:
    return {
        "schema_version": "openchoice-decision-v1",
        "id": f"score-{idx}",
        "group_id": f"sgrp-{idx}",
        "source_id": "synthetic",
        "split": split,
        "primitive": "score",
        "family": "test",
        "view": "base",
        "context": f"Shipment {idx} arrived in {3 + idx} days.",
        "question": "Rate delivery speed.",
        "options": [
            {"id": "0", "text": "Fast: 0-2 days"},
            {"id": "1", "text": "Standard: 3-7 days"},
            {"id": "2", "text": "Slow: 8+ days"},
        ],
        "target": {"kind": "class", "id": str(gold)},
        "target_mask": True,
        "provenance": {"source": "unit-test", "license": "mit"},
    }


def _make_noul_row(idx: int = 0, *, split: str = "train", label: bool = True) -> dict:
    return {
        "schema_version": "openchoice-decision-v1",
        "id": f"noul-{idx}",
        "group_id": f"ngrp-{idx}",
        "source_id": "synthetic",
        "split": split,
        "primitive": "noul",
        "family": "test",
        "view": "base",
        "context": f"Audit log {idx}: 12 boxes were sealed and signed.",
        "question": "The audit log confirms 12 sealed boxes.\nTrue criterion: \"Count is 12\"\nFalse criterion: \"Count differs\"",
        "options": [],
        "target": {"kind": "binary", "value": label},
        "target_mask": True,
        "provenance": {"source": "unit-test", "license": "apache-2.0"},
    }


def _write_minimal_gguf(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Write a real GGUF v3 binary containing F32, F16, Q8_0, and Q4_0 tensors."""
    rng = np.random.default_rng(7)
    w_f32 = rng.normal(size=(4, 8)).astype(np.float32)
    w_f16 = rng.normal(size=(4, 8)).astype(np.float16)

    # Exact Q8_0 block (32 elements): scale (fp16) + 32 int8 values
    q8_scale = np.float16(0.25)
    q8_vals = np.arange(-16, 16, dtype=np.int8)
    q8_raw = q8_scale.tobytes() + q8_vals.tobytes()
    expected_q8 = (q8_vals.astype(np.float32) * float(q8_scale)).reshape(1, 32)

    # Exact Q4_0 block (32 elements): scale (fp16) + 16 packed bytes (low nibbles 0..15, high nibbles 16..31)
    q4_scale = np.float16(0.5)
    low_nibbles = np.arange(0, 16, dtype=np.uint8)
    high_nibbles = np.arange(15, -1, -1, dtype=np.uint8)
    packed = (low_nibbles | (high_nibbles << 4)).astype(np.uint8)
    q4_raw = q4_scale.tobytes() + packed.tobytes()
    expected_q4 = (
        np.concatenate([low_nibbles.astype(np.int8) - 8, high_nibbles.astype(np.int8) - 8]).astype(np.float32)
        * float(q4_scale)
    ).reshape(1, 32)

    tensors = [
        ("blk.0.f32", (8, 4), 0, w_f32.tobytes()),
        ("blk.0.f16", (8, 4), 1, w_f16.tobytes()),
        ("blk.0.q8", (32, 1), 8, q8_raw),
        ("blk.0.q4", (32, 1), 2, q4_raw),
    ]

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 1)  # version=3, n_tensors=4, n_kv=1
    # Metadata KV: general.architecture = "gemma4"
    key = b"general.architecture"
    val = b"gemma4"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)  # STRING
    buf += struct.pack("<Q", len(val)) + val

    # Compute relative data offsets aligned to 32 bytes.
    alignment = 32
    data_blob = bytearray()
    offsets: list[int] = []
    for _, _, _, raw in tensors:
        pad = (-len(data_blob)) % alignment
        data_blob += b"\x00" * pad
        offsets.append(len(data_blob))
        data_blob += raw

    for (name, dims, ggml_type, _), rel_off in zip(tensors, offsets):
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        buf += struct.pack(f"<{len(dims)}Q", *dims)
        buf += struct.pack("<IQ", ggml_type, rel_off)

    header_pad = (-len(buf)) % alignment
    buf += b"\x00" * header_pad
    buf += data_blob
    path.write_bytes(bytes(buf))
    return w_f32, w_f16.astype(np.float32), expected_q8, expected_q4


@unittest.skipUnless(HAS_TORCH, "PyTorch required for loss tests")
class ProperLossTests(unittest.TestCase):
    def test_categorical_proper_loss_exact_propriety_and_zero_gradient(self):
        import torch
        from decision_training.losses import categorical_proper_loss

        q_star = torch.tensor([0.55, 0.30, 0.15], dtype=torch.float32)
        logits_star = torch.log(q_star).clone().detach().requires_grad_(True)

        # Expected loss over outcomes y ~ q*: sum_y q*[y] * loss(logits, e_y)
        eye = torch.eye(3, dtype=torch.float32)
        expected_loss = sum(
            q_star[y] * categorical_proper_loss(
                logits_star,
                eye[y],
                brier_weight=1.0,
                top_brier_weight=0.25,
                fixed_top_idx=0,
                rps_weight=0.25,
            )
            for y in range(3)
        )
        expected_loss.backward()
        self.assertTrue(torch.allclose(logits_star.grad, torch.zeros_like(logits_star), atol=1e-6))

        # Finite-difference numerical gradient check at p = q*.
        eps = 1e-4
        for idx in range(3):
            z_plus = torch.log(q_star).clone()
            z_minus = torch.log(q_star).clone()
            z_plus[idx] += eps
            z_minus[idx] -= eps
            l_plus = sum(
                q_star[y] * categorical_proper_loss(z_plus, eye[y], brier_weight=1.0, top_brier_weight=0.25, fixed_top_idx=0, rps_weight=0.25)
                for y in range(3)
            )
            l_minus = sum(
                q_star[y] * categorical_proper_loss(z_minus, eye[y], brier_weight=1.0, top_brier_weight=0.25, fixed_top_idx=0, rps_weight=0.25)
                for y in range(3)
            )
            num_grad = float((l_plus - l_minus) / (2.0 * eps))
            self.assertAlmostEqual(num_grad, 0.0, places=5)

    def test_astra_fixed_top_idx_counterexample_at_0400_0399_0201(self):
        import torch
        from decision_training.losses import categorical_proper_loss

        q_star = torch.tensor([0.400, 0.399, 0.201], dtype=torch.float64)
        p_perturbed = torch.tensor([0.3994, 0.3996, 0.2010], dtype=torch.float64)
        eye = torch.eye(3, dtype=torch.float64)

        def expected_naive_student_argmax(p: torch.Tensor) -> float:
            # Naive student-selected j_hat = argmax(p) — IMPROPER!
            j_hat = int(torch.argmax(p).item())
            total = 0.0
            for y in range(3):
                ce = -math.log(float(p[y]))
                brier = float(((p - eye[y]) ** 2).sum())
                tlb = float((p[j_hat] - (1.0 if j_hat == y else 0.0)) ** 2)
                total += float(q_star[y]) * (ce + 1.0 * brier + 0.25 * tlb)
            return total

        # Proof of Astra's counterexample: student-selected argmax is IMPROPER at (0.400, 0.399, 0.201)!
        naive_at_true = expected_naive_student_argmax(q_star)
        naive_at_flipped = expected_naive_student_argmax(p_perturbed)
        self.assertLess(naive_at_flipped, naive_at_true)

        # Now prove our FIXED j* implementation IS strictly proper at (0.400, 0.399, 0.201)!
        z_true = torch.log(q_star.float()).clone().detach().requires_grad_(True)
        z_pert = torch.log(p_perturbed.float())
        eye_f = torch.eye(3, dtype=torch.float32)

        exp_true = sum(
            q_star[y].float() * categorical_proper_loss(z_true, eye_f[y], brier_weight=1.0, top_brier_weight=0.25, fixed_top_idx=0)
            for y in range(3)
        )
        exp_true.backward()
        self.assertTrue(torch.allclose(z_true.grad, torch.zeros_like(z_true), atol=1e-6))

        exp_pert = sum(
            q_star[y].float() * categorical_proper_loss(z_pert, eye_f[y], brier_weight=1.0, top_brier_weight=0.25, fixed_top_idx=0)
            for y in range(3)
        )
        self.assertLess(float(exp_true.item()), float(exp_pert.item()))

    def test_binary_proper_loss_and_teacher_kl(self):
        import torch
        from decision_training.losses import binary_proper_loss, teacher_kl_loss

        y = 0.72
        d_star = torch.tensor(math.log(y / (1.0 - y)), dtype=torch.float32, requires_grad=True)
        loss = binary_proper_loss(d_star, y, brier_weight=1.0)
        loss.backward()
        self.assertAlmostEqual(float(d_star.grad.item()), 0.0, places=6)

        t_cal = torch.tensor([0.7, 0.3, 0.0], dtype=torch.float32)
        z_match = torch.tensor([math.log(0.7), math.log(0.3), -40.0], dtype=torch.float32)
        self.assertAlmostEqual(float(teacher_kl_loss(z_match, t_cal).item()), 0.0, places=5)
        z_wrong = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        self.assertGreater(float(teacher_kl_loss(z_wrong, t_cal).item()), 0.1)

    def test_orbit_consistency_negation_rps_and_warmup(self):
        import torch
        from decision_training.losses import (
            compute_orbit_loss,
            negation_antisymmetry_loss,
            orbit_consistency_loss,
            ranked_probability_score,
            symmetry_warmup_weight,
        )

        p1 = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float32)
        p2 = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32)
        self.assertAlmostEqual(float(orbit_consistency_loss([p1, p1, p1]).item()), 0.0, places=7)
        diff_jsd = float(orbit_consistency_loss([p1, p2]).item())
        p_bar = 0.5 * (p1 + p2)
        expected_jsd = 0.5 * (
            float((p_bar * (torch.log(p_bar) - torch.log(p1))).sum())
            + float((p_bar * (torch.log(p_bar) - torch.log(p2))).sum())
        )
        self.assertAlmostEqual(diff_jsd, expected_jsd, places=6)
        self.assertGreater(diff_jsd, 0.0)

        # Negation antisymmetry
        self.assertAlmostEqual(float(negation_antisymmetry_loss(torch.tensor(1.5), torch.tensor(-1.5)).item()), 0.0, places=7)
        self.assertAlmostEqual(float(negation_antisymmetry_loss(torch.tensor(1.5), torch.tensor(0.5)).item()), 4.0, places=6)

        # Exact RPS check
        p_ord = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32)
        y_far = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
        y_mid = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        # CDF_p = [0.2, 0.7], CDF_y_far = [0.0, 0.0] -> mean(0.04, 0.49) = 0.265
        self.assertAlmostEqual(float(ranked_probability_score(p_ord, y_far).item()), 0.265, places=6)
        self.assertAlmostEqual(float(ranked_probability_score(p_ord, p_ord).item()), 0.0, places=7)
        self.assertLess(
            float(ranked_probability_score(p_ord, y_mid).item()),
            float(ranked_probability_score(p_ord, y_far).item()),
        )

        # Linear warmup over first 20% of steps
        self.assertAlmostEqual(symmetry_warmup_weight(0, 100, 0.5), 0.0)
        self.assertAlmostEqual(symmetry_warmup_weight(10, 100, 0.5), 0.25)
        self.assertAlmostEqual(symmetry_warmup_weight(20, 100, 0.5), 0.5)
        self.assertAlmostEqual(symmetry_warmup_weight(80, 100, 0.5), 0.5)

        out = compute_orbit_loss(
            [torch.tensor([1.0, 0.2, -0.5]), torch.tensor([0.1, 0.9, -0.4])],
            primitive="choice",
            target_probs=torch.tensor([1.0, 0.0, 0.0]),
            calibrated_teacher_probs=torch.tensor([0.8, 0.15, 0.05]),
            fixed_top_idx=0,
            lambda_sym=0.4,
            step=10,
            total_steps=100,
        )
        self.assertAlmostEqual(out.effective_lambda_sym, 0.2)
        self.assertGreater(float(out.orbit_consistency.item()), 0.0)
        self.assertGreater(float(out.teacher_kl.item()), 0.0)
        self.assertAlmostEqual(
            float(out.total.item()),
            float((out.supervised + 0.25 * out.teacher_kl + 0.2 * out.orbit_consistency).item()),
            places=6,
        )


@unittest.skipUnless(HAS_TORCH, "PyTorch required for mask tests")
class AttentionMaskTests(unittest.TestCase):
    def test_exact_cell_by_cell_truth_tables_for_all_modes(self):
        import torch
        from decision_training.masks import (
            build_attention_mask,
            build_block_nc_mask,
            build_causal_mask,
            build_packed_suffix_mask,
            build_suffix_nc_mask,
        )

        causal = build_causal_mask(5)
        self.assertEqual(tuple(causal.shape), (1, 1, 5, 5))
        expected_causal = [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, True, True, True],
        ]
        self.assertEqual(causal[0, 0].tolist(), expected_causal)

        suffix_nc = build_suffix_nc_mask(3, 5)
        expected_suffix_nc = [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [True, True, True, False, False],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]
        self.assertEqual(suffix_nc[0, 0].tolist(), expected_suffix_nc)
        # Prefix NEVER sees suffix!
        self.assertFalse(bool(suffix_nc[0, 0, :3, 3:].any()))

        block_nc = build_block_nc_mask(3, 5)
        expected_block_nc = [
            [True, True, True, False, False],
            [True, True, True, False, False],
            [True, True, True, False, False],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]
        self.assertEqual(block_nc[0, 0].tolist(), expected_block_nc)
        # Prefix NEVER sees suffix!
        self.assertFalse(bool(block_nc[0, 0, :3, 3:].any()))

        # Additive mask check: True -> 0.0, False -> -inf
        block_add = build_block_nc_mask(3, 5, as_additive=True, dtype=torch.float32)
        self.assertEqual(block_add.dtype, torch.float32)
        self.assertTrue(bool((block_add[0, 0, :3, :3] == 0.0).all()))
        self.assertTrue(bool(torch.isneginf(block_add[0, 0, :3, 3:]).all()))
        self.assertTrue(bool((block_add[0, 0, 3:, :] == 0.0).all()))

        # Sliding layer stays causal even under block_nc / suffix_nc!
        sliding = build_attention_mask("block_nc", 3, 5, layer_is_sliding=True)
        self.assertEqual(sliding[0, 0].tolist(), expected_causal)

        # Packed tree mask: prefix never sees suffixes; sibling suffixes never see each other!
        packed = build_packed_suffix_mask(2, [2, 2], prefix_causal=True, suffix_causal=False)
        self.assertFalse(bool(packed[0, 0, :2, 2:].any()))
        self.assertTrue(bool(packed[0, 0, 2:4, :4].all()))
        self.assertFalse(bool(packed[0, 0, 2:4, 4:6].any()))
        self.assertTrue(bool(packed[0, 0, 4:6, :2].all()))
        self.assertFalse(bool(packed[0, 0, 4:6, 2:4].any()))
        self.assertTrue(bool(packed[0, 0, 4:6, 4:6].all()))

    def test_sdpa_prefix_outputs_invariant_to_suffix_mutations(self):
        import torch
        from torch.nn import functional as F
        from decision_training.masks import build_attention_mask

        torch.manual_seed(0)
        q = torch.randn(1, 2, 6, 8)
        k1 = torch.randn(1, 2, 6, 8)
        v1 = torch.randn(1, 2, 6, 8)
        k2 = k1.clone()
        v2 = v1.clone()
        k2[:, :, 3:, :] += 5.0
        v2[:, :, 3:, :] -= 5.0

        for mode in ("causal", "suffix_nc", "block_nc"):
            mask = build_attention_mask(mode, 3, 6, as_additive=True, dtype=torch.float32)
            out1 = F.scaled_dot_product_attention(q, k1, v1, attn_mask=mask)
            out2 = F.scaled_dot_product_attention(q, k2, v2, attn_mask=mask)
            self.assertTrue(torch.allclose(out1[:, :, :3, :], out2[:, :, :3, :], atol=1e-6))


class OrbitAndSplitTests(unittest.TestCase):
    def test_parent_first_split_isolation_and_deduplication(self):
        rows = [_make_choice_row(i, group_id=f"doc-{i // 2}", gold=i % 3) for i in range(40)]
        # Inject a permuted duplicate of row 0 with a different id & group_id!
        dup_perm = permute_choice_row(rows[0], (2, 0, 1)).row
        dup_perm["id"] = "duplicate-permuted"
        dup_perm["group_id"] = "other-group"
        self.assertEqual(canonical_parent_hash(rows[0]), canonical_parent_hash(dup_perm))

        split_res = assign_parent_splits(rows + [dup_perm], seed=123, deduplicate=True)
        self.assertEqual(split_res.deduplicated_count, 1)
        self.assertEqual(set(split_res.splits.keys()), {"train", "dev", "probcal", "final"})
        self.assertEqual(sum(len(v) for v in split_res.splits.values()), 40)

        # Generate orbit views AFTER parent-first splitting and verify zero cross-split leakage.
        all_views = []
        for bucket in split_res.splits.values():
            for row in bucket:
                all_views.extend(generate_orbit_views(row, seed=99, num_views=4))
        verify_no_split_leakage(all_views)

        # Inject a leaked view across splits and confirm detection!
        leaked = generate_orbit_views(split_res.splits["train"][0], seed=99, num_views=2)[1]
        leaked.row["split"] = "final"
        with self.assertRaisesRegex(ValueError, "leaks across splits"):
            verify_no_split_leakage(all_views + [leaked])

    def test_state_embedded_options_reword_negation_and_score_never_permuted(self):
        choice = _make_choice_row(1, gold=2)
        for style, marker in (("numbered", "1."), ("bullet", "•"), ("dash", "-"), ("paren_alpha", "(a)")):
            view = embed_options_in_state(choice, style=style, perm=(2, 0, 1))
            self.assertIn(marker, view.row["context"])
            self.assertIn("Shipping logistics", view.row["context"])
            self.assertEqual(view.row["target"], {"kind": "class", "id": "0"})
            # Exact inverse map recovers canonical order!
            view_probs = [0.7, 0.2, 0.1]
            aligned = align_to_canonical(view_probs, view.inv_perm)
            self.assertEqual(aligned, [0.2, 0.1, 0.7])
            self.assertEqual(compute_inverse_perm(view.perm), view.inv_perm)

        # Rewording preserves canonical semantics
        rw = reword_options(choice, template_index=1, perm=(1, 2, 0))
        self.assertIn("The best match is:", rw.row["options"][0]["text"])
        self.assertEqual(rw.row["target"], {"kind": "class", "id": "1"})

        # Validated Noul polarity negation pair
        noul = _make_noul_row(5, label=True)
        neg_view = build_noul_negation_view(noul)
        validate_negation_pair(noul, neg_view.row)
        self.assertEqual(neg_view.polarity, -1)
        self.assertEqual(neg_view.row["target"], {"kind": "binary", "value": False})
        self.assertIn('True criterion: "Count differs"', neg_view.row["question"])

        # Score NEVER permuted!
        score = _make_score_row(3, gold=1)
        with self.assertRaisesRegex(ValueError, "NEVER be permuted"):
            permute_choice_row(score, (2, 1, 0))
        with self.assertRaisesRegex(ValueError, "NEVER be permuted"):
            embed_options_in_state(score, style="numbered", perm=(2, 1, 0))
        score_views = generate_orbit_views(score, seed=42, num_views=4)
        for sv in score_views:
            self.assertEqual(sv.perm, (0, 1, 2))
            self.assertEqual(sv.inv_perm, (0, 1, 2))


class BackboneAndGGUFTests(unittest.TestCase):
    def test_registry_moe_lora_targets_and_grouped_mm(self):
        for name in (
            "Qwen/Qwen3.5-9B",
            "baselabs/elephant-1",
            "google/gemma-4-12B-it",
            "google/gemma-4-26B-A4B-it",
            "baselabs/groundhog-1",
            "google/gemma-4-31B-it",
            "baselabs/bison-1",
            "tiny-synthetic",
        ):
            self.assertIn(name, BACKBONE_REGISTRY)
            self.assertEqual(resolve_backbone_spec(name).model_id, name)

        # Gemma-4 MoE target resolution freezes router, routed experts, vision, norms, embeddings!
        mock_moe_modules = [
            "model.embed_tokens",
            "model.vision_tower.encoder.layers.0.self_attn.q_proj",
            "model.multi_modal_projector.linear",
            "model.layers.0.input_layernorm",
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.self_attn.o_proj",
            "model.layers.0.mlp.router.gate",
            "model.layers.0.mlp.gate",
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.mlp.experts.0.up_proj",
            "model.layers.0.mlp.experts.0.down_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_expert.up_proj",
            "model.layers.0.mlp.shared_expert.down_proj",
            "model.norm",
            "lm_head",
        ]
        targets = resolve_lora_target_modules(mock_moe_modules, "baselabs/groundhog-1")
        self.assertEqual(
            targets,
            sorted([
                "model.layers.0.self_attn.q_proj",
                "model.layers.0.self_attn.k_proj",
                "model.layers.0.self_attn.v_proj",
                "model.layers.0.self_attn.o_proj",
                "model.layers.0.mlp.shared_expert.gate_proj",
                "model.layers.0.mlp.shared_expert.up_proj",
                "model.layers.0.mlp.shared_expert.down_proj",
            ]),
        )

        # grouped_mm enabled on torch >= 2.9 for Gemma-4 MoE, omitted on torch < 2.9 or dense!
        kw_29 = build_hf_load_kwargs("baselabs/groundhog-1", torch_version="2.9.1+cu128")
        self.assertEqual(kw_29.get("experts_implementation"), "grouped_mm")
        kw_28 = build_hf_load_kwargs("baselabs/groundhog-1", torch_version="2.8.0")
        self.assertNotIn("experts_implementation", kw_28)
        kw_dense = build_hf_load_kwargs("baselabs/bison-1", torch_version="2.9.1+cu128")
        self.assertNotIn("experts_implementation", kw_dense)

        # enable_thinking detection
        class QwenProc:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
                return ""

        class GemmaProc:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return ""

        self.assertTrue(supports_enable_thinking(QwenProc()))
        self.assertFalse(supports_enable_thinking(GemmaProc()))

    def test_dequantized_gguf_loader_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf_path = Path(tmp) / "tiny.gguf"
            exp_f32, exp_f16, exp_q8, exp_q4 = _write_minimal_gguf(gguf_path)
            sd, meta = load_dequantized_gguf_state_dict(gguf_path, as_torch=False)
            self.assertEqual(meta["general.architecture"], "gemma4")
            np.testing.assert_allclose(sd["blk.0.f32"], exp_f32, atol=1e-6)
            np.testing.assert_allclose(sd["blk.0.f16"], exp_f16, atol=1e-3)
            np.testing.assert_allclose(sd["blk.0.q8"], exp_q8, atol=1e-5)
            np.testing.assert_allclose(sd["blk.0.q4"], exp_q4, atol=1e-5)


class CalibrateGGUFAndTeacherTests(unittest.TestCase):
    def _synthetic_samples(self, n: int, true_t: float, seed: int = 123, k: int = 4) -> list[CalibrationSample]:
        rng = np.random.default_rng(seed)
        samples: list[CalibrationSample] = []
        for i in range(n):
            true_logits = rng.normal(0.0, 1.4, size=k)
            shifted = true_logits - np.max(true_logits)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            gold = int(rng.choice(k, p=probs))
            observed_logits = true_logits * true_t
            samples.append(
                CalibrationSample(
                    logits=tuple(float(x) for x in observed_logits),
                    gold=gold,
                    primitive="choice",
                    group_id=f"g-{i}",
                )
            )
        return samples

    def test_recovers_known_T_2_5_and_obeys_shrinkage_and_bounds(self):
        samples = self._synthetic_samples(n=2500, true_t=2.5, seed=77)
        fit = fit_cross_fitted_temperature(samples, primitive="choice", seed=42)
        self.assertTrue(fit.accepted)
        # Raw MLE/L-BFGS temperature recovers 2.5 accurately
        self.assertAlmostEqual(fit.raw_temperature, 2.5, delta=0.12)
        # Shrunk temperature matches exact formula ln T <- (n / (n + 500)) * ln T_hat
        expected_shrunk = shrink_temperature(fit.raw_temperature, len(samples), shrinkage_n0=500.0)
        self.assertAlmostEqual(fit.temperature, expected_shrunk, places=10)
        self.assertLess(fit.cv_nll_calibrated, fit.cv_nll_baseline)
        self.assertLessEqual(fit.cv_brier_calibrated, fit.cv_brier_baseline)

        # Bounds [0.5, 4.0] strictly enforced on extreme temperatures
        extreme_over = self._synthetic_samples(n=400, true_t=12.0, seed=11)
        raw_hi = fit_raw_temperature(extreme_over)
        self.assertLessEqual(raw_hi, 4.0)
        self.assertGreaterEqual(raw_hi, 3.8)

        extreme_under = self._synthetic_samples(n=400, true_t=0.1, seed=12)
        raw_lo = fit_raw_temperature(extreme_under)
        self.assertGreaterEqual(raw_lo, 0.5)
        self.assertLessEqual(raw_lo, 0.55)

        # Small-n shrinkage pulls strongly toward 1.0
        small_t = shrink_temperature(2.5, n_samples=20, shrinkage_n0=500.0)
        self.assertAlmostEqual(small_t, math.exp((20.0 / 520.0) * math.log(2.5)), places=10)
        self.assertLess(abs(small_t - 1.0), 0.05)

    def test_refuses_to_hurt_nll_on_calibrated_logits_and_hash_binds_json(self):
        # Already perfectly calibrated (T_true = 1.0): cross-fitting must retain T = 1.0!
        cal_samples = self._synthetic_samples(n=300, true_t=1.0, seed=99)
        fit = fit_cross_fitted_temperature(cal_samples, primitive="choice", seed=42)
        if not fit.accepted:
            self.assertEqual(fit.temperature, 1.0)
        else:
            # Even if random sampling finds a tiny CV NLL win, verify NLL strictly improved & Brier did not worsen!
            self.assertLess(fit.cv_nll_calibrated, fit.cv_nll_baseline)
            self.assertLessEqual(fit.cv_brier_calibrated, fit.cv_brier_baseline + 1e-12)

        # Construct adversarial zero-signal data where any T != 1 cannot beat T = 1 in CV.
        neutral = [
            CalibrationSample(logits=(0.0, 0.0, 0.0), gold=i % 3, group_id=f"z-{i}")
            for i in range(60)
        ]
        neutral_fit = fit_cross_fitted_temperature(neutral, primitive="choice", seed=42)
        self.assertFalse(neutral_fit.accepted)
        self.assertEqual(neutral_fit.temperature, 1.0)

        # Hash-bound calibration.json round-trip & tamper detection
        artifact = build_calibration_artifact(
            {"choice": neutral_fit},
            model_sha256="a" * 64,
            quantization="Q4_K_M",
            mask_mode="suffix_nc",
            template_hash="b" * 64,
            symmetry_mode="fast2",
            backend="llama.cpp",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = save_calibration_json(Path(tmp) / "calibration.json", artifact)
            loaded = load_calibration_json(
                cal_path,
                model_sha256="a" * 64,
                quantization="Q4_K_M",
                mask_mode="suffix_nc",
                template_hash="b" * 64,
                symmetry_mode="fast2",
                backend="llama.cpp",
            )
            self.assertEqual(loaded["temperatures"]["choice"], 1.0)

            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                verify_calibration_artifact(loaded, mask_mode="causal")

            tampered = dict(loaded)
            tampered["temperatures"] = {"choice": 1.5, "score": 1.0, "noul": 1.0}
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_calibration_artifact(tampered)

    def test_offline_teacher_calibrates_first_and_rejects_contamination(self):
        rng = np.random.default_rng(101)
        cal_rows = []
        logit_bank: dict[str, list[float]] = {}
        for i in range(200):
            true_z = rng.normal(0.0, 1.2, size=3)
            probs = np.exp(true_z - np.max(true_z))
            probs = probs / probs.sum()
            gold = int(rng.choice(3, p=probs))
            row = _make_choice_row(i, split="dev", gold=gold, context=f"Cal document #{i}")
            cal_rows.append(row)
            logit_bank[row["id"]] = [float(2.2 * x) for x in true_z]

        target_rows = []
        for i in range(200, 215):
            row = _make_choice_row(i, split="train", gold=i % 3, context=f"Train document #{i}")
            target_rows.append(row)
            logit_bank[row["id"]] = [2.4, -0.5, -1.2]

        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "teacher_targets.jsonl"
            report = generate_calibrated_teacher_targets(
                cal_rows,
                target_rows,
                scorer=lambda r: logit_bank[r["id"]],
                output_path=out_jsonl,
                teacher_id="baselabs/bison-1",
            )
            self.assertGreater(report.temperatures["choice"], 1.1)
            self.assertEqual(report.total_target_rows, 15)
            loaded = load_teacher_targets(out_jsonl, expected_sha256=report.output_sha256)
            self.assertIn("choice-200", loaded)
            self.assertEqual(loaded["choice-200"]["fixed_top_idx"], 0)
            self.assertAlmostEqual(sum(loaded["choice-200"]["calibrated_probs"]), 1.0, places=6)

            # Contamination hash rejection!
            bad_hash = canonical_parent_hash(target_rows[0])
            with self.assertRaisesRegex(ValueError, "contamination"):
                generate_calibrated_teacher_targets(
                    cal_rows,
                    target_rows,
                    scorer=lambda r: logit_bank[r["id"]],
                    output_path=Path(tmp) / "blocked.jsonl",
                    contamination_hashes={bad_hash},
                    on_contaminated="raise",
                )

            # Non-clean license rejection!
            bad_lic_row = _make_choice_row(999, split="train", license_name="cc-by-nc-4.0", context="Restricted doc")
            logit_bank[bad_lic_row["id"]] = [1.0, 0.0, -1.0]
            with self.assertRaisesRegex(ValueError, "rights-clean"):
                generate_calibrated_teacher_targets(
                    cal_rows,
                    [bad_lic_row],
                    scorer=lambda r: logit_bank[r["id"]],
                    output_path=Path(tmp) / "bad_lic.jsonl",
                )


class ExportAndCLITests(unittest.TestCase):
    def test_v2_cli_flags_and_quantize_imatrix_commands(self):
        parser = build_parser()
        t_args = parser.parse_args([
            "train",
            "--data", "data.jsonl",
            "--output", "out_dir",
            "--backbone", "baselabs/groundhog-1",
            "--mask-mode", "suffix_nc",
            "--score-mode", "categorical",
            "--brier-weight", "1.0",
            "--top-brier-weight", "0.25",
            "--rps-weight", "0.25",
            "--sym-weight", "0.15",
            "--checkpoint-every-seconds", "300",
            "--resume", "latest",
        ])
        self.assertEqual(t_args.backbone, "baselabs/groundhog-1")
        self.assertEqual(t_args.mask_mode, "suffix_nc")
        self.assertEqual(t_args.score_mode, "categorical")
        self.assertEqual(t_args.checkpoint_every_seconds, 300.0)
        self.assertEqual(t_args.resume, "latest")

        llama_dir = Path("/tmp/llama.cpp")
        q_cmd = build_quantize_command(
            llama_dir,
            Path("/tmp/model-f16.gguf"),
            Path("/tmp/openchoice-Q4_K_M.gguf"),
            quant_type="Q4_K_M",
            threads=4,
            imatrix_path=Path("/tmp/imatrix.dat"),
            output_tensor_type="q8_0",
            token_embedding_type="q8_0",
        )
        # Options must precede positional arguments for llama-quantize!
        idx_out_t = q_cmd.index("--output-tensor-type")
        idx_emb_t = q_cmd.index("--token-embedding-type")
        idx_im = q_cmd.index("--imatrix")
        idx_f16 = q_cmd.index("/tmp/model-f16.gguf")
        self.assertEqual(q_cmd[idx_out_t + 1], "q8_0")
        self.assertEqual(q_cmd[idx_emb_t + 1], "q8_0")
        self.assertLess(idx_out_t, idx_f16)
        self.assertLess(idx_emb_t, idx_f16)
        self.assertLess(idx_im, idx_f16)

        im_cmd = build_imatrix_command(llama_dir, Path("/tmp/m.gguf"), Path("/tmp/c.txt"), Path("/tmp/im.dat"))
        self.assertIn("llama-imatrix", im_cmd[0])
        conv_gemma = build_convert_f16_command(llama_dir, Path("/tmp/hf"), Path("/tmp/m.gguf"), backbone_family="gemma4")
        self.assertNotIn("--no-mtp", conv_gemma)
        conv_qwen = build_convert_f16_command(llama_dir, Path("/tmp/hf"), Path("/tmp/m.gguf"), backbone_family="qwen3_5")
        self.assertIn("--no-mtp", conv_qwen)
        graft_cmd = build_metadata_graft_command(Path("/tmp/graft.py"), Path("/tmp/out.gguf"), calibration_json=Path("/tmp/cal.json"))
        self.assertIn("--calibration", graft_cmd)

    def test_deterministic_sampler_and_checkpoint_pruning(self):
        s1 = DeterministicEpochSampler(size=5, seed=42)
        s2 = DeterministicEpochSampler(size=5, seed=42)
        seq1 = [s1.sample_at(g) for g in range(15)]
        seq2 = [s2.sample_at(g) for g in range(15)]
        self.assertEqual(seq1, seq2)
        # First epoch covers every item 0..4 exactly once!
        self.assertEqual(sorted(x[2] for x in seq1[:5]), [0, 1, 2, 3, 4])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (2, 4, 6, 8):
                (root / f"checkpoint-{n:06d}").mkdir()
            removed = prune_old_checkpoints(root, keep_generations=2)
            self.assertEqual(removed, ["checkpoint-000002", "checkpoint-000004"])
            remaining = sorted(p.name for p in root.iterdir() if p.is_dir())
            self.assertEqual(remaining, ["checkpoint-000006", "checkpoint-000008"])
            (root / "latest.json").write_text(json.dumps({"checkpoint": "checkpoint-000008"}))
            self.assertEqual(resolve_resume_dir(root, "latest"), (root / "checkpoint-000008").resolve())


@unittest.skipUnless(HAS_TORCH, "PyTorch required for CPU training and mask adaptation tests")
class EndToEndCPUTrainingTests(unittest.TestCase):
    def _write_user_dataset(self, path: Path) -> None:
        rows = []
        for i in range(12):
            split = "dev" if i >= 9 else "train"
            if i % 3 == 0:
                rows.append({
                    "id": f"u-choice-{i}",
                    "group": f"ug-{i}",
                    "split": split,
                    "state": f"Invoice {i} was charged twice on card ending 424{i}.",
                    "question": {
                        "type": "choice",
                        "instructions": "Select the action.",
                        "criteria": {"refund": "Issue refund", "ignore": "No action", "escalate": "Escalate fraud"},
                    },
                    "label": "refund" if i % 2 == 0 else "escalate",
                })
            elif i % 3 == 1:
                rows.append({
                    "id": f"u-score-{i}",
                    "group": f"ug-{i}",
                    "split": split,
                    "state": f"Package {i} delivered in {i} days.",
                    "question": {
                        "type": "score",
                        "instructions": "Classify speed.",
                        "criteria": ["Fast", "Medium", "Slow"],
                    },
                    "label": min(2, i % 3),
                })
            else:
                rows.append({
                    "id": f"u-noul-{i}",
                    "group": f"ug-{i}",
                    "split": split,
                    "state": f"Sensor {i} reported status OK.",
                    "question": {"type": "noul", "instructions": "Sensor status is OK."},
                    "label": (i % 2 == 0),
                })
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_interrupt_and_resume_produces_byte_identical_weights(self):
        import torch
        from openchoice.finetune.training import run_train

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "user.jsonl"
            self._write_user_dataset(data_path)

            def make_args(out_dir: Path, *, steps: int, resume=None, stop_after_step=None):
                return SimpleNamespace(
                    data=data_path,
                    output=out_dir,
                    init="base",
                    backbone="tiny-synthetic",
                    device="cpu",
                    qlora=False,
                    seed=77,
                    dev_fraction=0.2,
                    threads=1,
                    steps=steps,
                    batch_size=2,
                    lr=5e-3,
                    replay=None,
                    replay_fraction=0.2,
                    mask_mode="suffix_nc",
                    score_mode="categorical",
                    brier_weight=1.0,
                    top_brier_weight=0.25,
                    rps_weight=0.25,
                    sym_weight=0.15,
                    sym_views=2,
                    teacher_targets=None,
                    teacher_kl_weight=0.25,
                    checkpoint_every=2,
                    checkpoint_every_seconds=300.0,
                    keep_checkpoints=2,
                    resume=resume,
                    allow_cpu=True,
                    stop_after_step=stop_after_step,
                )

            # Run A: uninterrupted 8 steps
            out_a = root / "run_uninterrupted"
            report_a = run_train(make_args(out_a, steps=8))

            # Verify atomic checkpoint pruning kept ONLY the last 2 generations (6 and 8)!
            ckpts_a = sorted(p.name for p in out_a.iterdir() if p.is_dir() and p.name.startswith("checkpoint-"))
            self.assertEqual(ckpts_a, ["checkpoint-000006", "checkpoint-000008"])

            # Run B: train 4 steps -> interrupt -> resume 4 more steps via --resume latest
            out_b = root / "run_resumed"
            with self.assertRaises(KeyboardInterrupt):
                run_train(make_args(out_b, steps=8, stop_after_step=4))

            latest_meta = json.loads((out_b / "latest.json").read_text())
            self.assertEqual(latest_meta["checkpoint"], "checkpoint-000004")

            report_b = run_train(make_args(out_b, steps=8, resume="latest"))
            self.assertEqual(report_b["updates_this_invocation"], 4)

            # Byte-identical weights verification!
            weights_a = torch.load(out_a / "model/adapter/adapter_model.pt", map_location="cpu", weights_only=True)
            weights_b = torch.load(out_b / "model/adapter/adapter_model.pt", map_location="cpu", weights_only=True)
            self.assertEqual(set(weights_a.keys()), set(weights_b.keys()))
            for k in sorted(weights_a.keys()):
                self.assertTrue(
                    torch.equal(weights_a[k], weights_b[k]),
                    f"Adapter parameter {k} differed after interrupt/resume!",
                )
            self.assertEqual(
                sha256_file(out_a / "model/adapter/adapter_model.pt"),
                sha256_file(out_b / "model/adapter/adapter_model.pt"),
            )
            # Step 5..8 losses match identically!
            for rec_a, rec_b in zip(report_a["history"][4:], report_b["history"], strict=True):
                self.assertEqual(rec_a["step"], rec_b["step"])
                self.assertAlmostEqual(rec_a["loss"], rec_b["loss"], places=7)

    def test_mask_adaptation_self_distillation_reduces_kl_and_keeps_base_frozen(self):
        import torch
        from decision_training.backbones import create_tiny_decision_model
        from decision_training.mask_adapt import MaskAdaptConfig, run_mask_adaptation

        model = create_tiny_decision_model({"mask_mode": "suffix_nc", "seed": 11}, device="cpu")
        base_before = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if not param.requires_grad
        }
        unlabeled = []
        for i in range(6):
            row = _make_choice_row(i, context=("Long policy clause " + str(i) + ". ") * 12)
            row["target"] = None
            row["target_mask"] = False
            unlabeled.append(row)

        def eval_full_distill_loss() -> float:
            model.eval()
            total = 0.0
            with torch.no_grad():
                for row in unlabeled:
                    with model.backbone.disable_adapters():
                        t_logits, _ = model.forward_logits(row, mask_mode="block_nc")
                    s_logits, _ = model.forward_logits(row, mask_mode="suffix_nc")
                    from decision_training.mask_adapt import mask_adapt_step_loss
                    loss_val, _, _ = mask_adapt_step_loss(s_logits, t_logits, primitive="choice", brier_weight=1.0)
                    total += float(loss_val.item())
            return total / len(unlabeled)

        loss_before = eval_full_distill_loss()
        self.assertGreater(loss_before, 1e-5)

        report = run_mask_adaptation(
            model,
            unlabeled,
            MaskAdaptConfig(steps=24, batch_size=3, lr=2e-3, brier_weight=1.0, seed=11),
        )
        loss_after = eval_full_distill_loss()
        self.assertLess(loss_after, loss_before * 0.5)
        self.assertLess(report.final_loss, report.initial_loss)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                self.assertTrue(torch.equal(base_before[name], param.detach()), f"Frozen base param {name} changed!")

    def test_stream_merge_lora_fp32_to_f16_preserves_small_deltas(self):
        import torch
        from openchoice.finetune.exporting import stream_merge_lora_fp32_to_f16

        base = {
            "model.layers.0.self_attn.q_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16) * 2.0,
            "model.vision_tower.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        }
        lora = {
            "model.layers.0.self_attn.q_proj.lora_A.weight": torch.ones((2, 4), dtype=torch.float32) * 0.01,
            "model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones((4, 2), dtype=torch.float32) * 0.02,
        }
        merged = stream_merge_lora_fp32_to_f16(
            base, lora, lora_alpha=32.0, lora_rank=16, strip_prefixes=("model.vision_tower.",)
        )
        self.assertNotIn("model.vision_tower.weight", merged)
        w = merged["model.layers.0.self_attn.q_proj.weight"]
        self.assertEqual(w.dtype, torch.float16)
        # Delta = (32/16) * (2 * 0.02 * 0.01) = 2 * 0.0004 = 0.0008 -> 2.0008 in fp16!
        expected = torch.full((4, 4), 2.0008, dtype=torch.float32).to(torch.float16)
        self.assertTrue(torch.equal(w, expected))


if __name__ == "__main__":
    unittest.main()
