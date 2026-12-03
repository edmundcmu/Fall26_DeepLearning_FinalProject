"""python -m src.analysis suite | reproduce (see src/analysis/__init__.py)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .reproduce import FULL_RUN, RANDOM_RUNS, REPORTS, reproduce
from .runs import suite_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.analysis",
                                     description="Analysis of finished runs (checkpoint_val comparisons).")
    sub = parser.add_subparsers(dest="command", required=True)

    suite = sub.add_parser("suite", help="compare the runs of scripts/run_suite.sh suites")
    suite.add_argument("suites", nargs="+", type=Path, help="suite directories (with runs.txt)")
    suite.add_argument("--out", type=Path, required=True)
    suite.add_argument("--full", nargs="?", type=Path, const=FULL_RUN,
                       help="add the finished Full LoRA run (default experiments/full_lora/full_2250_12epochs/artifacts)")
    suite.add_argument("--random", nargs="?", type=Path, const=RANDOM_RUNS,
                       help="add the five finished Random LoRA runs (default experiments/random_lora)")
    suite.add_argument("--no-figures", action="store_true")

    again = sub.add_parser("reproduce", help="regenerate the analyses committed under experiments/ and compare")
    again.add_argument("--out", type=Path, required=True, help="new directory for the regenerated files")
    again.add_argument("--only", nargs="+", choices=list(REPORTS))
    again.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "suite":
        suite_report(args.suites, args.out, full_dir=args.full, random_dir=args.random,
                     figures=not args.no_figures)
        print(f"Written to {args.out}")
        return 0

    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    rows = reproduce(args.out, args.only, figures=not args.no_figures)
    width = max(len(f"{r[0]}/{r[1]}") for r in rows)
    for report, name, status, detail in rows:
        print(f"{report + '/' + name:{width}s}  {status:13s} {detail}")
    different = [r for r in rows if r[2] == "DIFFERENT"]
    counts = {s: sum(r[2] == s for r in rows) for s in ("identical", "rounding", "skipped", "not generated")}
    print(f"\n{len(rows)} files: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
          + (f", {len(different)} DIFFERENT" if different else ""))
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
