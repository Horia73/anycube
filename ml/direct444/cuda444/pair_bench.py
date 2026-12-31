"""Direct 4x4 benchmark from stickers with a moving or fixed second endpoint."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from pair_model import PairNet
from pair_search import Paths

from cuda444.radius import CAP, Radius
from cuda444.stage import sync


class Bridge:
    """Up to two moves into a radius-seven projected index with exact checks."""

    def __init__(self, cube, extra=2):
        self.table = Radius(cube, full_cube=True, pair_goals=True)
        self.radius = 7 + extra
        self.overflows = 0

    def __call__(self, z, y, budget):
        roots, targets = cp.from_dlpack(z.contiguous()), cp.from_dlpack(y.contiguous())
        hits: list[tuple[int, list[int]]] = []
        for d in range(min(self.radius - 7, max(0, budget - 7)) + 1):
            # Even every extension matching the projected filter must fit.
            step = CAP // len(self.table.paths[d])
            for start in range(0, len(roots), step):
                group = slice(start, start + step)
                matches, n = self.table.scan(roots[group], d, targets=targets[group])
                if n and int(self.table.count[0]) > len(self.table.out):
                    self.overflows += 1
                hits.extend(
                    (start + j, path) for j, path in matches if len(path) <= budget
                )
        return hits


def check(search):
    rng = np.random.default_rng(128413)
    cube = search.cube
    for depth in range(search.lookup.radius + 1):
        for _ in range(12):
            x = SOLVED
            for m in rng.integers(27, size=18):
                x = x[cube.perm[m]]
            y = x
            prev = 27
            for _ in range(depth):
                prev = int(rng.choice(np.flatnonzero(ALLOWED[prev])))
                y = y[cube.perm[prev]]
            a = torch.tensor(x[None], device="cuda")
            b = torch.tensor(y[None], device="cuda")
            found = search.lookup(search.rel.repaint(a, b), b, depth)
            if not found:
                raise RuntimeError(f"missing bridge of length {depth}")
            for _, path in found:
                z = x
                for m in path:
                    z = z[cube.perm[m]]
                np.testing.assert_array_equal(y, z)
    a = search.rel.goal[None]
    b = a.clone()
    b[:, [5, 21]] = b[:, [21, 5]]
    if search.lookup(a, b, 0):
        raise RuntimeError("index accepted inconsistent centres")
    print("bridge checks passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument(
        "--retry", type=Path, help="optional list of missed pairs to retry after timing"
    )
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("pair.npz"))
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--extra", type=int, default=2, choices=range(3))
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=4)
    strategies = parser.add_mutually_exclusive_group()
    strategies.add_argument(
        "--modes",
        nargs="+",
        default=["forward", "paired", "late"],
        choices=("forward", "paired", "late"),
    )
    strategies.add_argument(
        "--quotas",
        nargs="+",
        type=int,
        help="rotate fixed-goal late quotas on each input",
    )
    parser.add_argument("--cut", type=int, default=18)
    parser.add_argument("--quota", type=int, default=3)
    args = parser.parse_args()
    quotas = {}
    if args.quotas is not None:
        if min(args.quotas) < 0:
            parser.error("negative quota")
        args.modes = [f"q{k}" for k in args.quotas]
        quotas = dict(zip(args.modes, args.quotas))
    if (
        not math.isfinite(args.seconds)
        or args.seconds <= 0
        or not 1 <= args.width <= 262144
    ):
        parser.error("invalid width or time")
    if (
        len(set(args.modes)) != len(args.modes)
        or min(args.cut, args.quota, args.limit) < 0
    ):
        parser.error("invalid mode list or length")
    settings = {
        "model": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "width": args.width,
        "limit": args.limit,
        "seconds": args.seconds,
        "extra": args.extra,
        "modes": args.modes,
        "cut": args.cut,
        "quota": args.quota,
    }
    cube = Cube(args.geometry)
    states = np.load(args.inputs, allow_pickle=False)
    if not len(states) or states.shape != (len(states), 96) or states.dtype != np.uint8:
        raise ValueError("invalid test positions")
    done = set()
    ids = [hashlib.sha256(x.tobytes()).hexdigest() for x in states]
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            obj = json.loads(line)
            i = obj["case"]
            if (
                not 1 <= i <= len(states)
                or obj["settings"] != settings
                or obj["id"] != ids[i - 1]
                or i in done
            ):
                raise ValueError("incompatible results")
            done.add(i)
    if len(done) == len(states) and args.retry is None:
        return
    start = time.perf_counter()
    search = Paths(
        cube, PairNet.load(cube, args.model, "cuda"), Bridge(cube, args.extra), "cuda"
    )
    check(search)
    rng = np.random.default_rng(6513)
    warm = cube.apply(" ".join(cube.names[i] for i in rng.integers(27, size=90)))
    for mode in args.modes:
        search.solve(
            warm,
            mode="late" if mode in quotas else mode,
            width=min(args.width, 8192),
            limit=39,
            cut=args.cut,
            quota=quotas.get(mode, args.quota),
        )
    print(
        "ready",
        settings,
        torch.cuda.get_device_name(),
        round(sync() - start, 3),
        flush=True,
    )
    for i, state in enumerate(states, 1):
        if i in done:
            continue
        row: dict[str, Any] = {"case": i, "id": ids[i - 1], "settings": settings}
        shift = (i - 1) % len(args.modes)
        for mode in args.modes[shift:] + args.modes[:shift]:
            before = search.lookup.overflows
            start = sync()
            word, stats = search.solve(
                state,
                mode="late" if mode in quotas else mode,
                width=args.width,
                limit=args.limit,
                cut=args.cut,
                quota=quotas.get(mode, args.quota),
                deadline=start + args.seconds,
            )
            elapsed = sync() - start
            moves = None if word is None else len(word.split())
            row[mode] = {
                "word": word,
                "moves": moves,
                "seconds": elapsed,
                "overflows": search.lookup.overflows - before,
                **stats,
            }
        with args.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            i,
            [(m, row[m]["moves"], round(row[m]["seconds"], 3)) for m in args.modes],
            flush=True,
        )

    if args.retry is not None:
        # Keep retries separate. Use only input indices, never earlier words.
        for i in json.loads(args.retry.read_text()):
            if not isinstance(i, int) or not 1 <= i <= len(states):
                raise ValueError("invalid retry index")
            for hold in (7, 13, 19, 4, 16):
                start = sync()
                word, stats = search.solve(
                    states[i - 1],
                    mode="paired",
                    width=args.width,
                    limit=args.limit,
                    hold=hold,
                    deadline=start + args.seconds,
                )
                result = {
                    "case": i,
                    "id": ids[i - 1],
                    "hold": hold,
                    "word": word,
                    "seconds": sync() - start,
                    **stats,
                }
                print("retry", json.dumps(result, allow_nan=False), flush=True)
                if word is not None:
                    break


if __name__ == "__main__":
    main()
