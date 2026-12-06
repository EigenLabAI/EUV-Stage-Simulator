"""``euv-stage {run,validate,info}`` (also ``python -m euv_stage``)."""

from __future__ import annotations

import argparse
import json
import sys

import yaml


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="euv-stage", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="step-and-scan run of both stages, image motion and exports")
    r.add_argument("--config", help="YAML config (default: PID with feedforward, three fields)")
    r.add_argument("--out", default="runs/demo")
    r.add_argument("--no-plots", action="store_true")
    v = sub.add_parser("validate", help="closed-form, independent-method and constraint checks")
    v.add_argument("--group", action="append", help="run only this group (repeatable)")
    sub.add_parser("info", help="package and dependency versions")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .run import run

        cfg = yaml.safe_load(open(args.config)) if args.config else {}
        out = run(cfg, args.out, plots=not args.no_plots)
        print(json.dumps(out["metrics"], indent=1, default=float))
        print(f"wrote {args.out} in {out['elapsed_s']:.1f} s")
    elif args.cmd == "validate":
        from .validation import run as run_validation

        rows = run_validation(args.group)
        for x in rows:
            print(
                f"{'PASS' if x['pass'] else 'FAIL'}  {x['value']:.3e} {x['kind']} "
                f"{x['limit']:.1e}  {x['check']}"
            )
        bad = sum(not x["pass"] for x in rows)
        print(f"{len(rows) - bad}/{len(rows)} checks passed")
        return 1 if bad else 0
    elif args.cmd == "info":
        from .common.provenance import versions

        print(json.dumps(versions(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
