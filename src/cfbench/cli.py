"""cfb <noun> <verb> [flags]. Exit codes: 0 ok, 1 bad input."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="cfb", description="Credit forecasting models, scored in dollars.")
    nouns = parser.add_subparsers(dest="noun", required=True)

    board = nouns.add_parser("leaderboard", help="score models on a dataset").add_subparsers(dest="verb", required=True)
    r = board.add_parser("run", help="train, test and rank")
    r.add_argument("--dataset", default="synthetic-installment")
    r.add_argument("--model", action="append", help="repeat for several; default is all")
    r.add_argument("--approval-rate", type=float, default=0.4)
    r.add_argument("--draws", type=int, default=500, help="bootstrap draws")
    r.add_argument("--json", action="store_true")
    r.add_argument("--out", type=Path, metavar="FILE", help="also save the rows, package versions, date and seed as JSON")
    r.add_argument("--force", action="store_true", help="let --out replace an existing file")

    for noun in ("datasets", "models"):
        verbs = nouns.add_parser(noun, help=f"registered {noun}").add_subparsers(dest="verb", required=True)
        verbs.add_parser("list").add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    from .results import save
    from .run import DATASETS, MODELS, run, to_markdown

    if args.verb == "list":
        names = sorted(DATASETS if args.noun == "datasets" else MODELS)
        print(json.dumps(names) if args.json else "\n".join(names))
        return 0

    unknown = [m for m in args.model or [] if m not in MODELS]
    if args.dataset not in DATASETS or unknown:
        what = f"model '{unknown[0]}'" if unknown else f"dataset '{args.dataset}'"
        print(f"cfb: unknown {what}. Try: cfb {'models' if unknown else 'datasets'} list", file=sys.stderr)
        return 1
    if not 0 < args.approval_rate <= 1 or args.draws < 1:
        print("cfb: --approval-rate must be above 0 and at most 1, and --draws at least 1", file=sys.stderr)
        return 1
    # Checked before the run, so that nobody waits for a result that can't be saved.
    if args.out and args.out.exists() and not args.force:
        print(f"cfb: {args.out} already exists. Pass --force to replace it", file=sys.stderr)
        return 1
    if args.out and not args.out.parent.is_dir():
        print(f"cfb: folder {args.out.parent} does not exist", file=sys.stderr)
        return 1
    rows = run(args.dataset, args.model, args.approval_rate, args.draws)
    print(json.dumps(rows, indent=2) if args.json else to_markdown(rows))
    if args.out:
        try:
            save(args.out, rows, args.draws, args.force)
        except OSError as error:
            print(f"cfb: could not save {args.out}: {error.strerror}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
