"""Count paths with a quota of late wide quarter turns and no required staging."""

import argparse
from pathlib import Path

import numpy as np
from cube import ALLOWED, Cube
from distance import estimates, generators, pair_rules, positions


def quota_counts(cube: Cube, cut: int, budget: int, depth: int) -> list[int]:
    """Upper bound on the number of endpoints via two-move rewrites only."""
    if min(cut, budget, depth) < 0:
        raise ValueError("negative cutoff, quota or depth")
    # Put the wide generator first on each axis. Sorting parallel moves
    # then only moves a wide turn earlier. Combining powers of a single
    # generator cannot increase its count of quarter turns after cut.
    moves = generators(cube, 4)[np.r_[18:27, 0:18]]
    pair_rules(moves)
    next_moves = [np.flatnonzero(row).tolist() for row in ALLOWED]
    dp = {(27, 0): 1}
    words = [1]
    for step in range(1, depth + 1):
        layer: dict[tuple[int, int], int] = {}
        for (prev, used), count in dp.items():
            for m in next_moves[prev]:
                spent = used + int(step > cut and m < 9 and m % 3 != 1)
                if spent <= budget:
                    key = (m, spent)
                    layer[key] = layer.get(key, 0) + count
        dp = layer
        words.append(sum(dp.values()))
    return words


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--cut", type=int, default=17)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    print("cut", "budget", "mean_floor", "cdf35_ceiling", sep="\t")
    for k in range(5):
        counts = quota_counts(cube, args.cut, k, 42)
        rows = list(estimates(counts, positions(4)))
        print(args.cut, k, float(rows[-1][4]), float(rows[35][3]), sep="\t")
