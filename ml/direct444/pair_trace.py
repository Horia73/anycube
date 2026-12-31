"""Check retention of earlier hybrid prefixes at the first three beam cuts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED, Cube
from pair_model import PairNet
from pair_search import Paths


class Trace:
    # Disable the terminal table. Its only effect is early termination.
    radius = 0

    def __init__(self):
        self.depth = 0
        self.targets = {}
        self.present = {}

    def __call__(self, z, y, budget):
        self.depth += 1
        if self.depth in self.targets:
            self.present[self.depth] = int(
                ((z == self.targets[self.depth]).all(1)).any()
            )
        return []


def prefix(cube, state, word):
    result = []
    for move in word.split():
        state = cube.apply(move, state)
        result.append(torch.tensor(cube.start(state)[0]))
    if not result or not np.array_equal(result[-1].numpy(), SOLVED):
        raise ValueError("invalid teacher")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--model", type=Path, default=Path("pair.npz"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cube = Cube(args.geometry)
    probe = Trace()
    worker = Paths(cube, PairNet.load(cube, args.model, "cpu"), probe, "cpu")
    with args.reference.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not 1 <= args.count <= len(rows):
        raise ValueError("invalid number of cases")
    # Forward and late have identical rules for the first 17 levels.
    with args.out.open("w") as out:
        print("case", "depth3", "depth4", "depth5", "depth6", sep="\t", file=out)
        for i, row in enumerate(rows[: args.count], 1):
            state = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
            route = prefix(cube, state, row["single_word"])
            probe.depth = -1
            probe.targets = {d: route[d - 1] for d in range(3, 7)}
            probe.present = {}
            worker.solve(state, mode="forward", width=32768, limit=6)
            print(
                i,
                *(probe.present[d] for d in range(3, 7)),
                sep="\t",
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
