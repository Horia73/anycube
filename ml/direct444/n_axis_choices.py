"""Replay decisions at real beam cuts using exact next-face costs as held-out labels."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from n_axis_cover import Band, Geometry, indices, scores
from n_report import table


def load_pools(path):
    groups = defaultdict(list)
    with path.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            key = tuple(int(r[k]) for k in ("case", "pass", "depth"))
            groups[key].append(r)
    for (i, p, d), rows in groups.items():
        total = len(rows)
        if any(
            int(r["id"]) != j or int(r["kept"]) != int(j < 16)
            for j, r in enumerate(rows)
        ):
            raise ValueError("unexpected beam")
        xs = np.stack(
            [np.frombuffer(r["facelets"].encode("ascii"), dtype=np.uint8) for r in rows]
        )
        lookup = np.full(256, 255, dtype=np.uint8)
        lookup[np.frombuffer(b"URFDLB", dtype=np.uint8)] = np.arange(6)
        xs = lookup[xs]
        if xs.shape != (total, 2400) or (xs >= 6).any():
            raise ValueError("invalid colours")
        yield (
            (i, p, d),
            xs,
            np.array([int(r["cost"]) for r in rows]),
            np.array([int(r["future"]) for r in rows]),
        )


def benchmark(cost, future, score, rng, width=16):
    if (np.diff(cost) < 0).any() or (future < 0).any() or not np.isfinite(score).all():
        raise ValueError("invalid ranking pool")
    keep = min(width, len(cost))
    # Rank by the network only in ties. The uniform control also randomizes
    # only ties, independently of continuations. Compare the best length
    # after advancing the chosen states through exactly one more face step.
    picked = np.lexsort((np.arange(len(cost)), score, cost))[:keep]
    shuffled = np.lexsort((rng.random((512, len(cost))), np.tile(cost, (512, 1))))[
        :, :keep
    ]
    total = cost + future
    threshold = cost[keep - 1]
    return {
        "size": len(cost),
        "kept": keep,
        "tie": int((cost == threshold).sum()),
        "native": int(total[:keep].min()),
        "scored": int(total[picked].min()),
        "shuffled": float(total[shuffled].min(axis=1).mean()),
        "best_tied": int(total[cost <= threshold].min()),
        "best_pool": int(total.min()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("pools", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    g = Geometry(20)
    projected = indices(g, cycle=True)
    with np.load(args.weights, allow_pickle=False) as archive:
        model = Band.load(Geometry(8), "8", archive).eval()
    rng = np.random.default_rng(95461)
    rows = []
    for (case, p, d), xs, cost, future in load_pools(args.pools):
        if len(cost) > 16 and cost[16] == cost[15]:
            ids = cost == cost[15]
            values = np.zeros(len(xs), float)
            values[ids] = scores(g, model, projected, xs[ids])[1]
        else:
            values = np.zeros(len(xs), float)
        result = benchmark(cost, future, values, rng)
        rows.append({"case": case, "pass": p, "depth": d, **result})
        if len(rows) % 15 == 0:
            print("recorded", len(rows), "pools", flush=True)
    table(args.out, rows)
    for p in (0, 1, None):
        subset = [r for r in rows if p is None or r["pass"] == p]
        print(
            "pass", p, "cuts", len(subset), "candidates", sum(r["size"] for r in subset)
        )
        for k in ("scored", "shuffled", "best_tied", "best_pool"):
            diff = np.array([r["native"] - r[k] for r in subset])
            print(
                k,
                "mean saving",
                round(float(diff.mean()), 5),
                "shorter, equal, longer",
                (diff > 0).sum(),
                (diff == 0).sum(),
                (diff < 0).sum(),
            )


if __name__ == "__main__":
    main()
