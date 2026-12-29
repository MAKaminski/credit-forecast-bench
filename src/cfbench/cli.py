"""cfb <noun> <verb> [flags]. Exit codes: 0 ok, 1 bad input."""
from __future__ import annotations

import argparse
import json
import sys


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

    for noun in ("datasets", "models"):
        verbs = nouns.add_parser(noun, help=f"registered {noun}").add_subparsers(dest="verb", required=True)
        verbs.add_parser("list").add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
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
    rows = run(args.dataset, args.model, args.approval_rate, args.draws)
    print(json.dumps(rows, indent=2) if args.json else to_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
