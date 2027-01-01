"""Measure how much of a known 4x4 solution the three-turn search needs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cube import Cube
from middle_bench import guide
from middle_search import MiddleGuide
from opening_bench import checksum, digest
from opening_data import packed
from pair_model import PairNet
from pair_search import Paths

CUTS = (6, 10, 14, 18, 22)


def trace_inputs(cube, reference):
    with reference.open() as src:
        data = list(csv.DictReader(src, delimiter="\t"))
    states = np.stack([cube.apply(row["scramble"]) for row in data])
    moves = [[cube.names.index(m) for m in r["solution"].split()] for r in data]
    actions = packed(cube, states, moves, holds=1)
    if (actions[:, :15] >= 27).any():
        raise ValueError("short solution")
    x = np.stack([cube.start(s)[0] for s in states])
    targets = []
    for col in actions[:, :15].T:
        x = np.take_along_axis(x, cube.perm[col], axis=1)
        targets.append(x)
    return states, np.stack(targets, axis=1)


def examples(cube, reference):
    with reference.open() as src:
        for i, row in enumerate(csv.DictReader(src, delimiter="\t"), 1):
            x = cube.apply(row["scramble"])
            original = row["solution"]
            cube.verify(x, original)
            tokens = original.split()
            if (
                int(row["case"]) != i
                or int(row["moves"]) != len(tokens)
                or len(tokens) <= max(CUTS)
            ):
                raise ValueError("invalid reference")
            if any("w" in t and not t.endswith("2") for t in tokens[18:]):
                raise ValueError("prefix may have spent some of the late quota")
            for d in CUTS:
                prefix = " ".join(tokens[:d])
                yield i, d, cube.apply(prefix, x), len(tokens) - d, prefix


class Shift:
    def __init__(self, base, skip):
        self.base = base
        self.skip = skip
        self.through = base.through - skip

    def __call__(self, x, parity, depth, other, goal):
        return self.base(x, parity, depth + self.skip, other, goal)


def search(args, cube):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("requires CUDA")
    from cuda444.pair_bench import Bridge, check
    from cuda444.stage import sync
    from opening_bench import existing

    cases = np.load(args.inputs, allow_pickle=False)
    if cases.dtype != np.uint8 or cases.shape[1:] != (98,) or not len(cases):
        raise ValueError("need states, counts and remaining budgets")
    states = cases[:, :96]
    cfg = {
        "cuts": list(CUTS),
        "width": args.width,
        "mixed": checksum("mixed.npz"),
        "full": checksum("full.npz"),
        "panel": digest(cases),
    }
    skip = existing(args.out, states, cfg)
    engine = Paths(
        cube, PairNet.load(cube, Path("mixed.npz"), "cuda"), Bridge(cube, 1), "cuda"
    )
    check(engine)
    base = MiddleGuide(guide("full.npz"), None, 29)
    for i, x in enumerate(states):
        if i < skip:
            continue
        d, limit = map(int, cases[i, -2:])
        if d != CUTS[i % len(CUTS)] or not 1 <= limit <= 68:
            raise ValueError("bad prefix budget")
        before = engine.lookup.overflows
        start = sync()
        word, stats = engine.solve(
            x,
            mode="late",
            cut=max(0, 18 - d),
            quota=3,
            limit=limit,
            width=args.width,
            opening=Shift(base, d),
        )
        elapsed = sync() - start
        row = {
            "case": i + 1,
            "id": digest(x),
            "cut": d,
            "settings": cfg,
            "limit": limit,
            "word": word,
            "seconds": elapsed,
            "overflows": engine.lookup.overflows - before,
            **stats,
        }
        with args.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        if (i + 1) % 10 == 0:
            print("probed", i + 1, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument(
        "--prepare", type=Path, help="reference TSV used only for preparing the inputs"
    )
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument(
        "--targets", type=Path, help="prepare a trace instead of a suffix probe"
    )
    args = parser.parse_args()
    cube = Cube(args.geometry)
    if args.targets:
        if not args.prepare:
            parser.error("--targets requires --prepare")
        states, targets = trace_inputs(cube, args.prepare)
        np.save(args.inputs, states)
        np.save(args.targets, targets)
    elif args.prepare:
        np.save(
            args.inputs,
            np.stack(
                [
                    np.r_[x, np.uint8(d), np.uint8(t)]
                    for _, d, x, t, _ in examples(cube, args.prepare)
                ]
            ),
        )
    else:
        search(args, cube)


if __name__ == "__main__":
    main()
