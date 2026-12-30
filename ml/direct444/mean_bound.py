"""Upper confidence limit for mean optimal OBTM distance on uniform positions."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube


def upper_millimoves(lengths: list[int], cap: int = 55) -> int:
    """Round the fixed-sample one-sided 99% limit upward using integers."""
    if not lengths or min(lengths) < 0 or cap <= 0:
        raise ValueError("invalid distance sample or diameter cap")
    # D_i <= min(cap, L_i). For independent uniform positions,
    # E[product(cap - D_i)] = (cap - mean_distance)**n. Apply Markov.
    n = len(lengths)
    target = math.prod(1000 * max(0, cap - x) for x in lengths)
    # Largest integer k with 100 * k**n <= target.
    lo, hi = 0, cap * 1000 + 1
    while hi - lo > 1:
        k = (lo + hi) // 2
        if 100 * k**n <= target:
            lo = k
        else:
            hi = k
    return cap * 1000 - lo


def replay(cube: Cube, rows, expected_n: int) -> list[int]:
    """Accept only a complete sample with a verified solution for every draw."""
    solved = {SOLVED[frame].tobytes() for frame in cube.frames}
    lengths = []
    for i, row in enumerate(rows, 1):
        faces = row["facelets"]
        if int(row["case"]) != i or len(faces) != 96:
            raise ValueError(f"bad row {i}")
        state = np.array(["URFDLB".index(v) for v in faces], dtype=np.uint8)
        word = row["solution"]
        if cube.apply(word, state).tobytes() not in solved:
            raise ValueError(f"invalid solution {i}")
        n = len(word.split())
        if int(row["moves"]) != n:
            raise ValueError(f"bad length {i}")
        lengths.append(n)
    if len(lengths) != expected_n or not lengths:
        raise ValueError("incomplete sample")
    return lengths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    with args.sample.open() as f:
        lengths = replay(
            Cube(args.geometry), csv.DictReader(f, delimiter="\t"), args.count
        )
    print("verified", len(lengths), dict(sorted(Counter(lengths).items())))
    print("sample solution mean", sum(lengths) / len(lengths))
    print(
        "99% upper limit on population mean optimal distance",
        upper_millimoves(lengths) / 1000,
    )
