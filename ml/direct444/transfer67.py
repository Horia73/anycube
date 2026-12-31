"""Extract a native 6×6 or 7×7 outer prefix, then verify matched continuations."""

import argparse
import csv
import json
from pathlib import Path


def prefix(size, row, index):
    """Fix the three native stages through inner reduction or inner edges."""
    if len(row) != 5 or int(row[0]) != index:
        raise ValueError("unmatched baseline")
    stages = json.loads(row[1])
    moves = row[4].split()
    if (
        size not in (6, 7)
        or len(stages) != size - 2
        or any(type(x) is not int or x < 0 for x in stages)
        or sum(stages) != len(moves)
        or len(moves) != int(row[2])
    ):
        raise ValueError("invalid native stage lengths")
    k = sum(stages[:3])
    if any(m[0].isdigit() for m in moves[k:]):
        raise ValueError("unexpected layer width after outer boundary")
    return " ".join(moves[:k])


def prepare(size, scrambles, baseline, destination):
    with scrambles.open() as src, baseline.open() as base, destination.open("w") as out:
        records = csv.reader(base, delimiter="\t")
        count = 0
        for index, (line, row) in enumerate(zip(src, records, strict=True)):
            print(line.strip(), prefix(size, row, index), sep="\t", file=out)
            count += 1
        if not count:
            raise ValueError("empty benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=[6, 7], required=True)
    for name in ("scrambles", "baseline", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.size, args.scrambles, args.baseline, args.out)


if __name__ == "__main__":
    main()
