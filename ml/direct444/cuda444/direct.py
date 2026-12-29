"""Full 4x4 neural search with a resident, unrestricted reverse index."""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube, Finish
from learn import Net
from search import Search


def diagnostic(*args):
    print(*args, file=sys.stderr, flush=True)


class FullSearch(Search):
    """Use all 27 generators on both sides of the meet, including the final turn."""

    def __init__(self, cube, model, history, reversal):
        from cuda444.radius import Radius

        # The base beam owns the move, hold and path bookkeeping. Replace its
        # CPU finish lookup with a GPU table and exhaustive two-turn extension.
        super().__init__(
            Finish(cube, 0),
            model,
            "cuda",
            history=history,
            reversal=reversal,
            cache=True,
        )
        self.index = Radius(cube, full_cube=True)
        self.table.radius = 9

    def finish(self, states, hashed):
        import cupy as cp

        if not len(states):
            return None
        x = cp.ascontiguousarray(cp.from_dlpack(states))
        # Avoid creating thousands of equivalent cancelling detours for
        # positions already close to solved. The hash index replays every
        # candidate on all 96 stickers before passing it to the beam.
        for depth in (0, 1, 2):
            matches, _ = self.index.scan(x, depth)
            if matches:
                return min(matches, key=lambda item: len(item[1]))
        return None

    def check(self):
        rng = np.random.default_rng(952701)
        for depth in range(10):
            for _ in range(8):
                x = SOLVED
                prev = 27
                for _ in range(depth):
                    prev = int(rng.choice(np.flatnonzero(ALLOWED[prev])))
                    x = x[self.cube.perm[prev]]
                hit = self.finish(torch.as_tensor(x[None], device=self.device), None)
                if hit is None or len(hit[1]) > depth:
                    raise RuntimeError(f"full reverse lookup missed depth {depth}")
                for m in hit[1]:
                    x = x[self.cube.perm[m]]
                np.testing.assert_array_equal(x, SOLVED)
        diagnostic("full-cube checks passed")


def timed(search, scramble, width, seconds, first_width):
    """Try another independent hold only while it can improve the incumbent."""
    start = time.perf_counter()
    cube = search.cube
    state = cube.apply(scramble)
    best = None
    budget = 96
    attempts = []
    for hold in (0, 7, 13, 19, 4, 16, 22, 10):
        if time.perf_counter() - start >= seconds or budget < 0:
            break
        size = width if attempts else min(first_width, width)
        word, scored = search.solve(
            state,
            size,
            budget,
            branch=12,
            hold=hold,
            parent_value=True,
            deadline=start + seconds,
        )
        if search.device == "cuda":
            torch.cuda.synchronize()
        moves = None
        if word is not None:
            cube.verify(state, word)
            moves = len(word.split())
            if moves > budget:
                raise RuntimeError("solution exceeds the requested bound")
            best = word
            budget = moves - 1
        elapsed = time.perf_counter() - start
        attempts.append(
            {
                "hold": hold,
                "width": size,
                "moves": moves,
                "seconds": round(elapsed, 6),
                "scored": scored,
            }
        )
        if best is not None and budget < search.table.radius:
            break
    return {
        "scramble": scramble,
        "solution": best,
        "moves": None if best is None else len(best.split()),
        "seconds": round(time.perf_counter() - start, 6),
        "attempts": attempts,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("-"))
    p.add_argument("--width", type=int, default=131072)
    p.add_argument("--first-width", type=int, default=65536)
    p.add_argument("--seconds", type=float, default=3.68)
    p.add_argument("--history", type=float, default=0.65)
    p.add_argument("--reversal", type=float, default=0.5)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if (
        not 1 <= min(args.width, args.first_width)
        or args.width > 524288
        or not 0 < args.seconds <= 3.75
    ):
        p.error("positive beam widths up to 524288 and 0 < seconds <= 3.75 required")
    if not torch.cuda.is_available():
        p.error("CUDA is required for the full reverse index")
    torch.set_num_threads(2)
    start = time.perf_counter()
    cube = Cube(args.geometry)
    net = Net.load(args.model, "cuda", cube)
    search = FullSearch(cube, net, args.history, args.reversal)
    if args.check:
        search.check()
    warm = " ".join(
        cube.names[i] for i in np.random.default_rng(1354).integers(27, size=100)
    )
    timed(search, warm, args.width, args.seconds, args.first_width)
    diagnostic("ready", round(time.perf_counter() - start, 6))
    reader = nullcontext(sys.stdin) if str(args.inputs) == "-" else args.inputs.open()
    writer = nullcontext(sys.stdout) if str(args.out) == "-" else args.out.open("x")
    with reader as lines, writer as stream:
        for i, line in enumerate(lines):
            scramble = line.strip()
            row = timed(search, scramble, args.width, args.seconds, args.first_width)
            print(
                json.dumps({"case": i, **row}, allow_nan=False), file=stream, flush=True
            )
            diagnostic(i, row["moves"], row["seconds"])


if __name__ == "__main__":
    main()
