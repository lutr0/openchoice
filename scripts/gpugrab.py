#!/usr/bin/env python3
"""Entry point: ``python scripts/gpugrab.py plan --example``.

See ``gpugrab/cli.py``.  Dry run is the default; real provisioning needs
``dry_run: false`` in the spec and ``submit --yes``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpugrab.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
