"""Run an offline demonstration, or pass an explicit CSV and coverage calendar."""

import argparse
import json
from pathlib import Path
from .data import read, synthetic
from .model import train
from .explain import alternatives
from .evaluate import evaluate, CUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    parser.add_argument(
        "--coverage", type=Path, help="JSON with topics and missing dates"
    )
    args = parser.parse_args()
    if bool(args.csv) != bool(args.coverage):
        parser.error("Supply both --csv and --coverage or neither")
    if args.csv:
        coverage = json.loads(args.coverage.read_text(encoding="utf-8"))
        report = evaluate(
            read(args.csv), missing=coverage["missing"], topics=coverage["topics"]
        )
        report["source"] = "local aggregate"
    else:
        d = synthetic()
        report = evaluate(d, iterations=8)
        report["source"] = "synthetic"
        row = d[d.start >= CUT].iloc[0]
        cases = alternatives(train(d, CUT, 8), row)
        report["example_24h"] = dict(zip(cases.start.dt.day_name(), cases.p24))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
