"""OpenChoice v2 Benchmark & Gate E0 Evaluation Suite.

Implements an exact local replica of the Artificial Analysis Decision Index v2.1
methodology alongside legacy JevBench-231, Nimble reference comparators, and
the Google Gemini Decisions API (`gemini-decision-1`) adapter.
"""

from .scoring import (
    AA_V21_WEIGHTS,
    PUBLISHED_REFERENCES,
    BootstrapResult,
    ItemScoreResult,
    MurphyDecomposition,
    PaperclipDocResult,
    PaperclipSuiteResult,
    SymmetryGroupResult,
    SymmetrySuiteResult,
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

__all__ = [
    "AA_V21_WEIGHTS",
    "PUBLISHED_REFERENCES",
    "BootstrapResult",
    "ItemScoreResult",
    "MurphyDecomposition",
    "PaperclipDocResult",
    "PaperclipSuiteResult",
    "SymmetryGroupResult",
    "SymmetrySuiteResult",
    "compute_aa_v21_composite",
    "murphy_decomposition",
    "paired_clustered_bootstrap",
    "score_decision_item",
    "score_decision_suite",
    "score_paperclip_document",
    "score_paperclip_suite",
    "score_symmetry_group",
    "score_symmetry_suite",
]
