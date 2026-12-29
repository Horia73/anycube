"""Measure native and Metal finishes if the winning reduction were given."""

import argparse
import csv
import json
import subprocess
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
from cube import INVERSE, SOLVED, Cube
from finish import CORNERS, WINGS, Ball, Beam, Pool, unpack
from learn import Net


def last_wide(word):
    return max((i for i, t in enumerate(word.split(), 1) if "w" in t), default=0)


def outer_root(cube, state):
    """Make one zero-cost root in the physical hold, relabelling only colours."""
    colors = state[5::16]
    if not (cube.colors == colors).all(axis=1).any():
        raise ValueError("invalid centre frame")
    home = colors.argsort().astype(np.uint8)[state]
    rows = np.zeros((1, 48), np.uint8)
    corners = np.concatenate([np.roll(SOLVED[CORNERS], k, axis=1) for k in range(3)])
    for offset, pieces, slots in (
        (28, corners, CORNERS),
        (36, SOLVED[WINGS], WINGS[:12]),
    ):
        matches = (home[slots][:, None, :] == pieces[None, :, :]).all(2)
        if not (matches.sum(1) == 1).all():
            raise ValueError("invalid pieces")
        rows[0, offset : offset + len(slots)] = matches.argmax(1)
    if not np.array_equal(unpack(rows[:, 28:], False)[0], home):
        raise ValueError("not a reduced state")
    return Pool.from_rows(home, rows)


class Candidates(Pool):
    """Add one known reduction without truncating paths beyond the 27-slot format."""

    def __init__(self, cube, state, prefix, others=None):
        self.state = state
        self.prefix = prefix
        depth = len(prefix.split())
        oracle = outer_root(cube, cube.apply(prefix, state)).rows.copy()
        if depth > 255:
            raise ValueError("prefix too long")
        oracle[0, 0] = depth
        self.rows = oracle
        self.origin = 0
        self.recalled = False
        if others is not None:
            if not np.array_equal(others.state, state):
                raise ValueError("wrong scramble in reduction pool")
            rows = others.rows
            same = (rows[:, 28:] == oracle[:, 28:]).all(1)
            self.recalled = bool(np.any(same & (rows[:, 0] <= depth)))
            self.origin = int(rows[:, 0].searchsorted(depth, side="right"))
            self.rows = np.concatenate(
                (rows[: self.origin], oracle, rows[self.origin :])
            )
        lengths = self.rows[:, 0]
        self.first, self.last = int(lengths[0]), int(lengths[-1])
        self.ends = lengths.searchsorted(np.arange(self.last + 2))

    def layers(self):
        """Retry each length with its own beam, starting with the smallest tail."""
        for depth in range(self.last, self.first - 1, -1):
            lo, hi = self.ends[depth : depth + 2]
            if hi > lo:
                part = copy(self)
                part.rows = self.rows[lo:hi]
                part.origin = self.origin - int(lo)
                part.first = part.last = depth
                part.ends = np.zeros(depth + 2, dtype=int)
                part.ends[-1] = len(part.rows)
                yield part

    def word(self, cube, origin, tail, reverse):
        if origin != self.origin:
            return super().word(cube, origin, tail, reverse)
        if reverse:
            tail = [int(INVERSE[m]) for m in reversed(tail)]
        word = (self.prefix + " " + " ".join(cube.names[i] for i in tail)).strip()
        cube.verify(self.state, word)
        return word


def finish(beam, pool, width, limit, deadline, holds=1):
    """The search sees reductions and a common limit. It never sees the winning tail."""
    cap = limit
    best = None
    for hold in range(holds):
        if best is not None or time.perf_counter() >= deadline:
            break
        for reverse in (True, False):
            if cap < 0:
                break
            word = beam.solve(pool, width, reverse, cap, hold=hold, deadline=deadline)
            if word is not None:
                best = word
                cap = len(word.split()) - 1
    return best


def native_finish(cube, state, prefix, executable, ms=1800):
    """Project pairs to one edge each and verify the answer on the 4x4."""
    pool = outer_root(cube, cube.apply(prefix, state))
    colors = pool.state.reshape(6, 16)[:, [0, 1, 3, 4, 5, 7, 12, 13, 15]]
    facelets = "".join("URFDLB"[k] for k in colors.ravel())
    proc = subprocess.run(
        [executable, "solve", "--state", facelets, "--mode", "full", "--time", str(ms)],
        capture_output=True,
        text=True,
        check=True,
    )
    word = (prefix + " " + proc.stdout.strip()).strip()
    cube.verify(state, word)
    return word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--model", type=Path)
    method.add_argument("--native", type=Path, help="path to the anycube executable")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--width", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=39)
    parser.add_argument("--holds", type=int, default=1)
    parser.add_argument(
        "--pools", type=Path, help="mix in native prefix files from pool444"
    )
    parser.add_argument(
        "--retry-layers",
        action="store_true",
        help="on a mixed miss, retry each prefix depth within the original time limit",
    )
    args = parser.parse_args()
    if args.retry_layers and not args.pools:
        parser.error("separate depths require --pools")
    if args.pools and args.native:
        parser.error("mixed candidates require the neural search")
    if args.width < 1 or args.limit < 0 or not 1 <= args.holds <= 24:
        parser.error("invalid search bounds")
    if args.model and not torch.backends.mps.is_available():
        parser.error("requires PyTorch with Metal support")
    torch.set_num_threads(3)
    start = time.perf_counter()
    cube = Cube(args.geometry)
    beam = None
    if args.model:
        beam = Beam(Ball(cube, 6, "cpu"), Net.load(args.model, "mps", cube))
        torch.mps.synchronize()
    print("ready", time.perf_counter() - start, file=sys.stderr, flush=True)
    with args.inputs.open() as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            state = cube.apply(row["scramble"])
            original = row["solution"]
            cube.verify(state, original)
            k = last_wide(original)
            prefix = " ".join(original.split()[:k])
            others = Pool(args.pools / f"{i:04}.pool") if args.pools else None
            extra = {}
            start = time.perf_counter()
            if beam is None:
                word = native_finish(cube, state, prefix, args.native)
            else:
                candidates = Candidates(cube, state, prefix, others)
                if others is not None:
                    extra = {
                        "native_count": len(others.rows),
                        "recalled": candidates.recalled,
                    }
                word = finish(
                    beam,
                    candidates,
                    args.width,
                    args.limit,
                    start + 3.45,
                    args.holds,
                )
                if args.retry_layers and word is None:
                    for part in candidates.layers():
                        if time.perf_counter() >= start + 3.45:
                            break
                        word = finish(beam, part, args.width, args.limit, start + 3.45)
                        if word is not None:
                            break
                torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            result = {
                "case": int(row["case"]),
                "scramble": row["scramble"],
                "prefix": k,
                "reference": len(original.split()),
                "moves": len(word.split()) if word is not None else None,
                "solution": word,
                "seconds": round(elapsed, 6),
                **extra,
            }
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
