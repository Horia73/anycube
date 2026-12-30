"""Measure short-outer-walk recall at fixed background selection rates."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from flex_score import SITES, FlexScore
from learn import Net


def outer_draws(cube):
    """Use one independent stream for each batch, outside all model scoring."""
    rng = np.random.default_rng(2660341)
    rows = np.vstack((ALLOWED[:18, :18].T, ALLOWED[27, :18]))
    allowed = np.stack([np.resize(np.flatnonzero(row), 180) for row in rows])

    def draw(n, length):
        x = np.broadcast_to(SOLVED, (n, 96))
        m = np.full(n, 18)
        for _ in range(length):
            m = allowed[m, rng.integers(180, size=n)]
            x = np.take_along_axis(x, cube.raw[m], axis=1)
        return x

    examples = [draw(4096, depth) for depth in range(9, 15)]
    return np.vstack([*examples, draw(32768, 80)])


@torch.inference_mode()
def measure(cube, states, model, outer):
    score = FlexScore(cube, model, "cpu")
    values = []
    start = time.monotonic()
    for j in range(0, len(states), 512):
        x = states[j : j + 512]
        if outer:
            v, q = model(torch.from_numpy(x))
            value = v - 0.3 * q[:, :18].softmax(1).amax(1)
        else:
            value = score.reduced(torch.from_numpy(x[:, SITES]))
        values.append(value.numpy())
    z = np.concatenate(values)
    elapsed = time.monotonic() - start
    threshold = np.quantile(z[-32768:], [0.001, 0.01, 0.1])
    selected = z[:-32768, None].reshape(6, 4096, 1) <= threshold
    return selected.sum(1), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    for k in ("prior", "adapted", "outer"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cube = Cube(args.geometry)
    states = outer_draws(cube)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "model",
            "steps",
            "count",
            "select_0.1pct",
            "select_1pct",
            "select_10pct",
            "seconds",
        ]
    )
    for name in ("prior", "adapted", "outer"):
        model = Net.load(getattr(args, name), "cpu", cube)
        counts, elapsed = measure(cube, states, model, name == "outer")
        for d, row in enumerate(counts, 9):
            writer.writerow([name, d, 4096, *row, round(elapsed, 4)])


if __name__ == "__main__":
    main()
