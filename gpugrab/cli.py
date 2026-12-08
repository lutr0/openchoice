"""``gpugrab`` command line: plan | submit | status | cancel | cleanup | auth-check.

Dry run is the default everywhere.  Real provisioning requires BOTH
``dry_run: false`` in the spec AND ``submit --yes``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any

from .spec import SpecError, example_spec, load_spec

DEFAULT_STATE_DIR = Path(os.environ.get("GPUGRAB_STATE_DIR", Path.home() / ".local/state/gpugrab"))


def _json(obj: Any) -> str:
    def default(o):
        if isinstance(o, Path):
            return str(o)
        return repr(o)
    return json.dumps(_finite(obj), indent=2, default=default)


def _finite(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _print_plan(plan: dict[str, Any]) -> None:
    print(f"# gpugrab plan for job {plan['job_id']} (DRY RUN — zero mutations)")
    print(f"# owned resource name: {plan['owned_resource_name']}  owner: {plan['owner_account']}")
    b = plan["bounds"]
    print(f"# bounds: max_cu={b['max_cu']} max_usd={b['max_usd']} max_hours={b['max_hours']} "
          f"teardown_reserve_cu={b['teardown_reserve_cu']} min_vram_gib={b['min_vram_gib']} "
          f"min_ram_gib={b['min_ram_gib']}")
    print(f"# eligible providers: {', '.join(plan['eligible_providers'])}")
    for p, why in plan["ineligible_providers"].items():
        print(f"# ineligible: {p} ({why})")
    for g, why in plan["colab_gpus_filtered_out"].items():
        print(f"# colab GPU filtered: {g} ({why})")
    print(f"# order: {plan['order']}")
    for i, t in enumerate(plan["tiers"], 1):
        where = f"@{t['zone']}" if t.get("zone") else ""
        if "skipped" in t:
            print(f"\n## tier {i}: {t['provider']} {t['tier']}{where} — SKIPPED: {t['skipped']}")
            continue
        cost = f"projected {t['projected_cu']} CU" if t["provider"] == "colab" else f"projected ${t['projected_usd']}"
        print(f"\n## tier {i}: {t['provider']} {t['tier']}{where} — {t['hours']} h, {cost}")
        for note in t.get("notes", []):
            print(f"#   note: {note}")
        for c in t.get("commands", []):
            print(f"  {c}")
        if t.get("ephemeral_alternative"):
            print(f"  # one-shot alternative (auto-released by the CLI):\n  {t['ephemeral_alternative']}")
    print("\n# retry policy:")
    for k, v in plan["retry_policy"].items():
        print(f"#   {k}: {v}")
    print(f"\n# {plan['to_provision']}")


def _install_signal_cleanup() -> None:
    """Turn SIGTERM/SIGHUP into KeyboardInterrupt so the controller's
    cleanup path (stop owned session, verify absence) always runs."""
    def handler(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpugrab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    def spec_args(p, example=True):
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--spec", type=Path, help="JSON or YAML job spec")
        if example:
            g.add_argument("--example", action="store_true", help="use the built-in example spec")
        p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("plan", help="print exact commands and budget bounds (no mutation)")
    spec_args(p)
    p.add_argument("--print-spec", action="store_true", help="also print the (example) spec as JSON")
    p = sub.add_parser("submit", help="provision (requires dry_run: false in the spec AND --yes)")
    spec_args(p, example=True)
    p.add_argument("--yes", action="store_true", help="confirm real provisioning")
    p = sub.add_parser("status", help="durable state + read-only live lookup")
    spec_args(p)
    p = sub.add_parser("cancel", help="release this job's allocation")
    spec_args(p)
    p.add_argument("--yes", action="store_true")
    p = sub.add_parser("cleanup", help="release resources owned by gpugrab (label/name-prefix scoped)")
    spec_args(p)
    p.add_argument("--all-jobs", action="store_true", help="every gpugrab-owned resource, not just this job")
    p.add_argument("--yes", action="store_true")
    p = sub.add_parser("auth-check", help="non-interactive colab/gcloud auth check")
    spec_args(p)
    return parser


def main(argv: list[str] | None = None, providers=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        spec = example_spec() if getattr(args, "example", False) else load_spec(args.spec)
    except (SpecError, FileNotFoundError) as exc:
        print(f"gpugrab: {exc}", file=sys.stderr)
        return 2
    from .controller import AlreadyRunningError, Controller, NoCapacityError
    from .providers.base import ProviderError
    log = (lambda *_: None) if args.json else (lambda m: print(m, file=sys.stderr))
    ctl = Controller(spec, args.state_dir, providers, log=log)
    try:
        if args.command == "plan":
            plan = ctl.plan()
            if args.json:
                print(_json(plan))
            else:
                if args.print_spec:
                    print("# spec:\n" + _json(spec.to_dict()))
                _print_plan(plan)
            return 0
        if args.command == "submit":
            if args.yes and not spec.dry_run:
                _install_signal_cleanup()
            result = ctl.submit(confirm=args.yes)
            if not result.get("submitted") and "tiers" in result and not args.json:
                _print_plan(result)
                print(f"# NOT SUBMITTED: {result['reason']}")
            else:
                print(_json(result))
            return 0
        if args.command == "status":
            print(_json(ctl.status()))
            return 0
        if args.command == "cancel":
            print(_json(ctl.cancel(confirm=args.yes)))
            return 0
        if args.command == "cleanup":
            print(_json(ctl.cleanup(confirm=args.yes, all_jobs=args.all_jobs)))
            return 0
        if args.command == "auth-check":
            res = ctl.auth_check()
            print(_json(res))
            return 0 if all(r.get("ok") for r in res.values()) else 1
    except (AlreadyRunningError, NoCapacityError) as exc:
        print(f"gpugrab: {exc}", file=sys.stderr)
        return 3
    except ProviderError as exc:
        print(f"gpugrab: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        print("gpugrab: interrupted; owned resources were released (see status)", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
