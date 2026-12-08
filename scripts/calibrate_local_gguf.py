#!/usr/bin/env python3
"""Fit & attach 5-fold cross-fitted Post-GGUF scalar temperatures to any OpenChoice v2 GGUF package."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.export_local_compact_v2 import fit_and_attach_post_gguf_calibration  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Path to openchoice-gguf-v2 package directory")
    parser.add_argument("--mask-mode", default="suffix_nc", choices=["causal", "suffix_nc", "block_nc"])
    parser.add_argument("--symmetry", default="fast2", choices=["none", "fast2", "cyclic"])
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--n-ubatch", type=int, default=512)
    parser.add_argument("--diagnostics-out", type=Path, default=None)
    args = parser.parse_args(argv)

    fit_and_attach_post_gguf_calibration(
        args.package,
        mask_mode=args.mask_mode,
        symmetry=args.symmetry,
        threads=args.threads,
        max_context=args.max_context,
        n_ubatch=args.n_ubatch,
        diagnostics_out=args.diagnostics_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
