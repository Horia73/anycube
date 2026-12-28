"""Nine- or ten-move outer-turn lookups. Replay every potential hit on the actual stickers."""

from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, INVERSE, SOLVED, WEIGHTS
from cuda444.stage import U, run, sync
from finish import Ball


class Lookup(Ball):
    def __init__(self, cube, radius=9):
        if radius not in (9, 10):
            raise ValueError("expected radius nine or ten")
        super().__init__(cube, 7, "cuda")
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        self.radius = radius
        self.table = cp.zeros(1 << 28, dtype=cp.uint64)
        self.filter = cp.zeros(1 << 28, dtype=cp.uint64)
        run(
            self.mod,
            "insert7",
            len(self.keys),
            len(self.keys),
            cp.from_dlpack(self.keys),
            cp.from_dlpack(self.codes),
            self.table,
        )
        sync()
        # Split the eight-turn membership filter into two sets of four turns.
        # Hashing the end state uses the second path to permute the weights.
        x = [np.arange(96, dtype=np.uint8)[None]]
        last = np.array([27])
        for _ in range(4):
            parent, last = np.nonzero(ALLOWED[last, :18])
            x.append(x[-1][parent[:, None], cube.raw[last]])
        p = np.concatenate(x)
        weights = cp.asarray(WEIGHTS[p.argsort(1)])
        states = cp.asarray(SOLVED[p])
        run(self.mod, "filter8", len(p) ** 2, len(p), states, weights, self.filter)
        # Zero is the empty path. A second turn on the same axis
        # only needs to be considered in one canonical order.
        self.paths = [[]] + [[m] for m in range(18)]
        self.paths.extend(
            [
                [int(i), int(j)]
                for i, j in zip(*np.nonzero(ALLOWED[:18, :18]), strict=True)
            ]
        )
        self.p = cp.asarray(p[: len(self.paths)])
        self.w = cp.asarray(WEIGHTS[p[: len(self.paths)].argsort(1)])
        self.out = cp.empty((4096, 4), U)
        sync()

    def match(self, states, keys, *, depth=None):
        # At 28 moves all hits here are within the 38-move target. Explore
        # two turns into the filter before discarding any more states.
        steps = len(self.paths) if self.radius == 10 or depth == 28 else 19
        count = cp.zeros(1, U)
        run(
            self.mod,
            "probe",
            steps * len(states),
            len(states),
            steps,
            cp.from_dlpack(states),
            self.w,
            self.p,
            self.table,
            self.filter,
            count,
            self.out,
        )
        v = int(count[0])
        if not v:
            return None
        best = None
        for j, m, k, code in self.out[:v].get().tolist():
            moves = self.paths[m] + self.paths[k]
            while code:
                code, i = divmod(code, 19)
                moves.append(int(INVERSE[i - 1]))
            if best is not None and len(moves) >= len(best[1]):
                continue
            x = states[j].cpu().numpy()
            for i in moves:
                x = x[self.cube.raw[i]]
            if np.array_equal(x, SOLVED):
                best = (j, moves)
        return best
