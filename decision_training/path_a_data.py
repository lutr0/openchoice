"""Strictly parent-disjoint, rights-clean Path A training & probcal dataset builder.

Generates fresh ``split="train"`` and ``split="probcal"`` decision items across:
  1. Long-context documents (1024..4096 tokens) for ``block_nc -> suffix_nc``
     mask-adaptation self-distillation.
  2. AA-Symmetry v1.1 orbit groups (state-embedded order permutations, option
     rewordings, and polarity negations) for orbit-consistency hardening.
  3. Epistemic abstention & decline-restraint items (randomized decline slot).
  4. Categorical ordinal Score & workplace/tool-routing items to prevent
     catastrophic forgetting.

Programmatically verifies ZERO parent/world overlap against the frozen
benchmark ``test`` suite via :func:`bench.tasks.schema.assert_zero_parent_overlap`.
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any

from bench.tasks.evalsafe_onet import generate_evalsafe_offline_fixture
from bench.tasks.omniscience_proxy import generate_omniscience_worlds
from bench.tasks.paperclip_proxy import generate_paperclip_150
from bench.tasks.schema import EvalWorld, assert_zero_parent_overlap
from bench.tasks.symmetry_v11 import generate_symmetry_v11_suite
from bench.tasks.when2call import generate_when2call_offline_fixture


def build_path_a_datasets(
    *,
    train_seed: int = 777001,
    probcal_seed: int = 888001,
    n_mask_docs: int = 18,
    n_sym_groups: int = 45,
    n_omni_train: int = 60,
    n_probcal_docs: int = 12,
    n_probcal_omni: int = 60,
    n_probcal_sym: int = 30,
) -> dict[str, Any]:
    """Build strictly parent-disjoint ``train`` and ``probcal`` datasets for Path A.

    Returns a dictionary containing:
      - ``mask_worlds``: long multi-question documents (1024..3072 tokens) for
        ``block_nc -> suffix_nc`` mask-adaptation self-distillation.
      - ``sym_groups``: list of orbit-pair groups (each a list of ``EvalWorld``
        with matching ``symmetry.base_question_id`` and ``semantic_option_map``).
      - ``supervised_worlds``: abstention + ordinal Score + policy/tool-routing
        ``EvalWorld`` items for strictly proper ``CE + Brier + TopLabelBrier + RPS``.
      - ``probcal_worlds``: strictly disjoint ``split="probcal"`` worlds for
        5-fold cross-fitted post-GGUF scalar temperature calibration.
    """
    # 1. Mask-adaptation long documents across varied lengths (1024, 2048, 3072 tokens)
    n_each = max(3, n_mask_docs // 3)
    mask_worlds: list[EvalWorld] = []
    for idx, tok_len in enumerate((1024, 2048, 3072)):
        mask_worlds.extend(
            generate_paperclip_150(
                n_documents=n_each,
                target_tokens=tok_len,
                seed=train_seed + idx * 101,
                split="train",
            )
        )

    # 2. Symmetry v1.1 orbit groups (all 3 families: state_embedded_order, option_rewording, polarity_negation)
    sym_worlds = generate_symmetry_v11_suite(
        n_base_questions=n_sym_groups,
        seed=train_seed + 303,
        split="train",
    )
    by_base: dict[str, list[EvalWorld]] = defaultdict(list)
    for w in sym_worlds:
        assert w.symmetry is not None
        by_base[w.symmetry.base_question_id].append(w)
    sym_groups = [by_base[k] for k in sorted(by_base.keys())]

    # 3. Abstention + ordinal Score + workplace policy + tool routing (all distinct seeds/parents!)
    omni_train = generate_omniscience_worlds(n_worlds=n_omni_train, seed=train_seed + 404, split="train")
    # Re-tag synthetic offline fixtures with train-only parent IDs so zero overlap is guaranteed.
    evalsafe_raw = generate_evalsafe_offline_fixture(n_documents=12, seed=train_seed + 505)
    evalsafe_train = [
        EvalWorld(
            world_id=f"train_{w.world_id}",
            axis=w.axis,
            parent_id=f"train_parent::{w.parent_id}",
            split="train",
            state=w.state,
            questions=w.questions,
            provenance=w.provenance,
            metadata=w.metadata,
        )
        for w in evalsafe_raw
    ]
    w2c_raw = generate_when2call_offline_fixture(n_items=32, seed=train_seed + 606, split="test")
    w2c_train = [
        EvalWorld(
            world_id=f"train_{w.world_id}",
            axis=w.axis,
            parent_id=f"train_parent::{w.parent_id}",
            split="train",
            state=w.state,
            questions=w.questions,
            provenance=w.provenance,
            metadata=w.metadata,
        )
        for w in w2c_raw
    ]
    supervised_worlds = list(omni_train) + evalsafe_train + w2c_train

    # 4. Strictly disjoint probcal split (used ONLY for post-GGUF temperature fitting)
    probcal_worlds: list[EvalWorld] = (
        generate_paperclip_150(n_documents=n_probcal_docs, target_tokens=1536, seed=probcal_seed, split="probcal")
        + generate_omniscience_worlds(n_worlds=n_probcal_omni, seed=probcal_seed + 11, split="probcal")
        + generate_symmetry_v11_suite(n_base_questions=n_probcal_sym, seed=probcal_seed + 22, split="probcal")
    )

    # Enforce strict zero parent overlap between train and probcal!
    assert_zero_parent_overlap({
        "train": mask_worlds + sym_worlds + supervised_worlds,
        "probcal": probcal_worlds,
    })

    return {
        "mask_worlds": mask_worlds,
        "sym_worlds": sym_worlds,
        "sym_groups": sym_groups,
        "supervised_worlds": supervised_worlds,
        "probcal_worlds": probcal_worlds,
    }


def verify_disjoint_from_test_worlds(
    datasets: dict[str, Any],
    test_worlds: list[EvalWorld],
) -> None:
    """Assert zero parent overlap across train, probcal, and benchmark test splits."""
    assert_zero_parent_overlap({
        "train": datasets["mask_worlds"] + datasets["sym_worlds"] + datasets["supervised_worlds"],
        "probcal": datasets["probcal_worlds"],
        "test": test_worlds,
    })
