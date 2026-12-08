"""Task schemas, public benchmark loaders, and synthetic AA v2.1 generators."""

from .evalsafe_onet import generate_evalsafe_offline_fixture, load_evalsafe_onet
from .hle_mc import (
    DECLINE_TEXT,
    augment_with_randomized_decline,
    generate_hle_mc_offline_fixture,
    load_hle_mc,
    parse_hle_mc_prompt,
)
from .jevbench231 import (
    JEVBENCH231_REFERENCES,
    JEVBENCH_EXPECTED_SHA256,
    JEVBENCH_PINNED_COMMIT,
    NIMBLE_PUBLIC_REFERENCES,
    JevBenchSuiteSummary,
    generate_jevbench231_offline_fixture,
    load_jevbench231,
    score_jevbench231_predictions,
)
from .omniscience_proxy import OMNISCIENCE_REGIMES, generate_omniscience_worlds
from .paperclip_proxy import (
    PAPERCLIP_DOMAINS,
    generate_paperclip_150,
    solve_paperclip_from_text,
    verify_paperclip_world_with_solver,
)
from .schema import (
    EvalQuestion,
    EvalWorld,
    Provenance,
    SymmetryMetadata,
    assert_zero_parent_overlap,
    canonical_json,
    dataset_sha256,
    sha256_hex,
)
from .symmetry_v11 import SYMMETRY_FAMILIES, generate_symmetry_v11_suite
from .when2call import (
    WHEN2CALL_TAXONOMY,
    generate_when2call_offline_fixture,
    load_when2call,
)

__all__ = [
    "DECLINE_TEXT",
    "EvalQuestion",
    "EvalWorld",
    "JEVBENCH231_REFERENCES",
    "JEVBENCH_EXPECTED_SHA256",
    "JEVBENCH_PINNED_COMMIT",
    "JevBenchSuiteSummary",
    "NIMBLE_PUBLIC_REFERENCES",
    "OMNISCIENCE_REGIMES",
    "PAPERCLIP_DOMAINS",
    "Provenance",
    "SYMMETRY_FAMILIES",
    "SymmetryMetadata",
    "WHEN2CALL_TAXONOMY",
    "assert_zero_parent_overlap",
    "augment_with_randomized_decline",
    "canonical_json",
    "dataset_sha256",
    "generate_evalsafe_offline_fixture",
    "generate_hle_mc_offline_fixture",
    "generate_jevbench231_offline_fixture",
    "generate_omniscience_worlds",
    "generate_paperclip_150",
    "generate_symmetry_v11_suite",
    "generate_when2call_offline_fixture",
    "load_evalsafe_onet",
    "load_hle_mc",
    "load_jevbench231",
    "load_when2call",
    "parse_hle_mc_prompt",
    "score_jevbench231_predictions",
    "sha256_hex",
    "solve_paperclip_from_text",
    "verify_paperclip_world_with_solver",
]
