#!/usr/bin/env python3
"""Save or restore headless ``google-colab-cli`` keyring OAuth credentials via Infisical.

Usage:
    python3 scripts/colab_auth_infisical.py save [--domain URL] [--project-id ID] [--env prod] [--path /openchoice]
    python3 scripts/colab_auth_infisical.py restore [--domain URL] [--project-id ID] [--env prod] [--path /openchoice]

Never prints secret material to stdout or stderr. Enforces ``0600`` permissions on
``~/.local/share/python_keyring/keyring_pass.cfg`` and ``~/.config/python_keyring/keyringrc.cfg``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_DOMAIN = ""
DEFAULT_PROJECT_ID = ""
DEFAULT_ENV = "prod"
DEFAULT_PATH = "/openchoice"
DEFAULT_SECRET_NAME = "COLAB_KEYRING_PASS"

KEYRING_CFG = Path("~/.config/python_keyring/keyringrc.cfg").expanduser()
KEYRING_FILE = Path("~/.local/share/python_keyring/keyring_pass.cfg").expanduser()
KEYRING_RC_BODY = "[backend]\ndefault-keyring=keyrings.alt.file.PlaintextKeyring\n"


def ensure_keyring_rc() -> None:
    KEYRING_CFG.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(KEYRING_CFG.parent, 0o700)
    KEYRING_CFG.write_text(KEYRING_RC_BODY, encoding="utf-8")
    os.chmod(KEYRING_CFG, 0o600)


def cmd_save(args: argparse.Namespace) -> int:
    if not KEYRING_FILE.is_file():
        print(f"ERROR: {KEYRING_FILE} does not exist. Run `colab usage` interactively first.", file=sys.stderr)
        return 1
    cmd = [
        "infisical", "secrets", "set",
        f"{args.secret_name}=@{KEYRING_FILE}",
        "--domain", args.domain,
        "--projectId", args.project_id,
        "--env", args.env,
        "--path", args.path,
    ]
    res = subprocess.run(cmd, check=False)
    return res.returncode


def cmd_restore(args: argparse.Namespace) -> int:
    ensure_keyring_rc()
    cmd = [
        "infisical", "secrets", "get", args.secret_name,
        "--domain", args.domain,
        "--projectId", args.project_id,
        "--env", args.env,
        "--path", args.path,
        "--plain",
        "--silent",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        print(f"ERROR: failed to read {args.secret_name} from Infisical (rc={res.returncode})", file=sys.stderr)
        if res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        return res.returncode or 1

    KEYRING_FILE.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(KEYRING_FILE.parent, 0o700)
    tmp = KEYRING_FILE.with_suffix(".cfg.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(res.stdout)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, KEYRING_FILE)
    print(f"Restored Colab keyring credentials to {KEYRING_FILE} (mode 0600) from Infisical {args.path}/{args.secret_name}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("save", "restore"))
    p.add_argument(
        "--domain",
        default=os.environ.get("INFISICAL_DOMAIN", DEFAULT_DOMAIN),
        help="Infisical API domain URL (or set INFISICAL_DOMAIN)",
    )
    p.add_argument(
        "--project-id",
        default=os.environ.get("INFISICAL_PROJECT_ID", DEFAULT_PROJECT_ID),
        help="Infisical project UUID (or set INFISICAL_PROJECT_ID)",
    )
    p.add_argument("--env", default=os.environ.get("INFISICAL_ENV", DEFAULT_ENV))
    p.add_argument("--path", default=DEFAULT_PATH)
    p.add_argument("--secret-name", default=DEFAULT_SECRET_NAME)
    args = p.parse_args(argv)
    if not args.domain or not args.project_id:
        p.error("Provide --domain / INFISICAL_DOMAIN and --project-id / INFISICAL_PROJECT_ID.")
    return cmd_save(args) if args.action == "save" else cmd_restore(args)


if __name__ == "__main__":
    raise SystemExit(main())
