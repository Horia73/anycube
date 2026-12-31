"""Rank 5x5x5 reductions using a frozen outer-turn network and exact subgoals."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from learn import Net


def ranked(lengths, distance, estimate, keep, seed):
    """Select the same number of endpoints per method, never looking at solutions."""
    if keep <= 0 or len(lengths) < keep:
        raise ValueError("insufficient candidates for the selected budget")
    if (
        lengths.shape != distance.shape
        or lengths.shape != estimate.shape
        or lengths.ndim != 1
    ):
        raise ValueError("expected one score per endpoint")
    rng = np.random.default_rng(seed)
    scores = {
        "prefix": lengths,
        "domino": lengths + distance,
        "frozen": lengths + estimate,
        "joint": lengths + estimate + 0.25 * distance,
        "shuffled": lengths + rng.permutation(estimate),
    }
    return {
        method: np.argsort(value, kind="stable")[:keep].tolist()
        for method, value in scores.items()
    }


@torch.inference_mode()
def score(net, cube, stickers):
    """Four orientations of the projection of each reduced 5x5x5."""
    x = np.array(
        [["URFDLB".index(v) for v in state] for state in stickers], dtype=np.uint8
    )
    estimates = []
    for hold in (0, 7, 13, 19):
        frame = np.argsort(cube.colors[hold]).astype(np.uint8)
        y = frame[x[:, cube.frames[hold]]]
        prediction, _ = net(torch.from_numpy(y))
        estimates.append(prediction.numpy())
    result = np.mean(estimates, axis=0)
    if not np.all(np.isfinite(result)):
        raise ValueError("invalid predictions")
    return result


def decode_pool(stream):
    for case, line in enumerate(stream, 1):
        index, count, micros, scramble = line.rstrip().split("\t")
        size = int(count)
        if int(index) != case or not 1 <= size <= 800000:
            raise ValueError("bad pool header")
        rows = [stream.readline().rstrip().split("\t") for _ in range(size)]
        if any(
            len(r) != 3 or len(r[0]) != 96 or not 0 <= int(r[1]) <= 20 for r in rows
        ):
            raise ValueError("bad pool or partial write")
        if len({r[0] for r in rows}) != size:
            raise ValueError("duplicate reduced position")
        yield case, scramble, int(micros), rows


def select(args):
    with args.baseline.open() as f:
        baseline = list(csv.reader(f, delimiter="\t"))
    cube = Cube(args.geometry)
    torch.set_num_threads(2)
    net = Net.load(args.weights, "cpu", cube)
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    with (
        args.pool.open() as f,
        args.order.open("w") as order,
        args.jobs.open("w") as jobs,
    ):
        seen = 0
        for case, scramble, micros, rows in decode_pool(f):
            start = time.perf_counter()
            estimate = score(net, cube, [r[0] for r in rows])
            lengths = np.array([len(r[2].split()) for r in rows])
            distance = np.array([int(r[1]) for r in rows])
            if np.any(np.diff(lengths) < 0):
                raise ValueError("unordered prefixes")
            choice = ranked(lengths, distance, estimate, args.keep, 81357 + case)
            elapsed = time.perf_counter() - start
            picks = sorted({i for v in choice.values() for i in v})
            # The incumbent is supplied only after the selections are fixed.
            if case > len(baseline):
                raise ValueError("missing incumbent")
            base = baseline[case - 1]
            if (
                len(base) != 5
                or int(base[0]) != case - 1
                or len(base[4].split()) != int(base[2])
            ):
                raise ValueError("bad incumbent")
            print(case, len(picks), scramble, base[4], sep="\t", file=jobs)
            for i in picks:
                print(rows[i][0], rows[i][2], sep="\t", file=jobs)
            print(
                json.dumps(
                    {
                        "case": case,
                        "scramble": scramble,
                        "weights": digest,
                        "generated": len(rows),
                        "gen_us": micros,
                        "ranking_us": round(elapsed * 1e6),
                        "base": base[4],
                        "baseline_ms": int(base[3]),
                        "chosen": choice,
                        "ids": picks,
                        "prefixes": [rows[i][2] for i in picks],
                        "predictions": [round(float(estimate[i]), 6) for i in picks],
                        "domino": distance[picks].tolist(),
                    }
                ),
                file=order,
            )
            seen += 1
        if not seen or seen != len(baseline):
            raise ValueError("unmatched baseline and pools")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "geometry", "pool", "baseline", "order", "jobs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--keep", type=int, default=128)
    select(parser.parse_args())


if __name__ == "__main__":
    main()
