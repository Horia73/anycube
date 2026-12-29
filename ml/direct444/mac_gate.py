"""Check an end-to-end Mac run against verified per-scramble OBTM lengths."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from cube import Cube


def compare(cube, reference, answers):
    expected = {}
    for row in reference:
        s, word = row["scramble"], row["solution"]
        if s in expected or int(row["moves"]) != len(word.split()):
            raise ValueError("duplicate or miscounted reference")
        cube.verify(cube.apply(s), word)
        expected[s] = len(word.split())
    if not expected:
        raise ValueError("empty reference")
    times = []
    differences = []
    seen = set()
    for row in answers:
        s = row["scramble"]
        if s in seen or s not in expected:
            raise ValueError("duplicate or unexpected scramble")
        seen.add(s)
        seconds = float(row["seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid elapsed time")
        times.append(seconds)
        word = row["solution"]
        if word is None:
            continue
        cube.verify(cube.apply(s), word)
        moves = len(word.split())
        if row["moves"] != moves:
            raise ValueError("incorrect move count")
        differences.append(moves - expected[s])
    if len(seen) != len(expected):
        raise ValueError("missing input")
    n = len(expected)
    solved = len(differences)
    total = sum(expected.values())
    elapsed = np.array(times)
    missed = int((elapsed >= 4).sum())
    worse = sum(x > 0 for x in differences)
    return {
        "cases": n,
        "solved": solved,
        "reference_mean": total / n,
        "mean": (total + sum(differences)) / n if solved == n else None,
        "longer": worse,
        "equal": differences.count(0),
        "shorter": sum(x < 0 for x in differences),
        "excess_moves": sum(differences) if solved == n else None,
        "median_seconds": float(np.median(elapsed)),
        "p95_seconds": float(np.percentile(elapsed, 95)),
        "max_seconds": max(times),
        "at_least_four_seconds": missed,
        "pass": solved == n and not worse and not missed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True, help="mac.py JSONL")
    args = parser.parse_args()
    with args.reference.open() as ref, args.answers.open() as run:
        result = compare(
            Cube(args.geometry),
            csv.DictReader(ref, delimiter="\t"),
            map(json.loads, run),
        )
    print(json.dumps(result, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
