"""Outer-turn lookups. A 9-turn filter precedes an 8-turn path table."""

import sys
from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, INVERSE, SOLVED
from finish import CORNERS, WINGS

from cuda444.stage import U, run, sync

SITES = np.r_[CORNERS.ravel(), WINGS[:12].ravel()]
CAP = 1 << 22


def perm48(cube):
    index = np.zeros(96, int)
    index[SITES] = np.arange(48)
    index[WINGS[12:, ::-1]] = index[WINGS[:12]]
    p = index[cube.raw[:18, SITES]].astype(np.uint8)
    assert (np.sort(p) == np.arange(48)).all()
    return p


class Radius:
    def __init__(self, cube):
        self.cube = cube
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        self.base = np.random.default_rng(8149).integers(
            1, 2**32, size=(2, 48), dtype=U
        )
        self.move = perm48(cube)
        paths = [np.arange(48, dtype=np.uint8)[None]]
        self.pred = [None]
        last = np.array([27])
        for d in range(5):
            row, last = np.nonzero(ALLOWED[last, :18])
            self.pred.append((row.astype(U), last.astype(np.uint8)))
            paths.append(paths[-1][row[:, None], self.move[last]])
        self.lengths = np.cumsum([len(x) for x in paths])
        self.paths = [cp.asarray(x) for x in paths]
        self.weights = [self.weights_for(x) for x in paths]
        self.w19 = self.weights_for(np.concatenate(paths[:2]))
        four = np.concatenate(paths[:5])
        five = np.concatenate(paths[:6])
        self.n = len(four)
        states = cp.asarray(SOLVED[SITES][four])
        first = np.full(self.n, 255, dtype=np.uint8)
        last = first.copy()
        k = 1
        for d in range(1, 5):
            row, move = self.pred[d]
            j = k + len(row)
            first[k:j] = move // 3 if d == 1 else first[row + k - len(paths[d - 1])]
            if d == 4:
                last[k:j] = move // 3
            k = j
        t = sync()
        # Both halves contain shorter paths. At four moves use the
        # canonical boundary between halves to keep the load factor down.
        self.table = cp.zeros(1 << 31, cp.uint64)
        run(
            self.mod,
            "make8",
            self.n**2,
            self.n,
            states,
            self.weights_for(four),
            cp.asarray(first),
            cp.asarray(last),
            self.table,
        )
        print("index8", sync() - t, flush=True, file=sys.stderr)
        self.filter = cp.zeros(1 << 32, cp.uint64)
        w5 = self.weights_for(five)
        for start in range(0, len(states), 3072):
            x = states[start : start + 3072]
            run(
                self.mod,
                "make9",
                len(x) * len(five),
                len(x),
                len(five),
                x,
                w5,
                self.filter,
            )
        self.list = cp.empty((CAP, 2), U)
        self.out = cp.empty((8192, 4), U)
        self.count = cp.empty(1, U)
        print("index9", sync() - t, flush=True, file=sys.stderr)

    def weights_for(self, p):
        return cp.asarray(
            np.ascontiguousarray(self.base[:, p.argsort(1)].transpose(0, 2, 1))
        )

    def path(self, d, index):
        moves = []
        while d > 0:
            row, last = self.pred[d]
            moves.append(int(last[index]))
            index = int(row[index])
            d -= 1
        return moves[::-1]

    def decode(self, index):
        d = int(self.lengths.searchsorted(index, side="right"))
        return self.path(d, index - (int(self.lengths[d - 1]) if d else 0))

    def scan(self, x, d):
        n = len(x)
        m = len(self.paths[d])
        assert n * m < 2**32 - 128
        self.count.fill(0)
        run(
            self.mod,
            "screen",
            n * m,
            n,
            m,
            d,
            x,
            self.weights[d],
            self.filter,
            self.count,
            self.list,
            CAP,
        )
        h = int(self.count[0])
        if h > CAP:
            raise OverflowError(h)
        self.count.fill(0)
        run(
            self.mod,
            "verify9",
            h * 19,
            h,
            d,
            self.list,
            x,
            self.paths[d],
            self.w19,
            self.table,
            self.count,
            self.out,
        )
        v = min(int(self.count[0]), len(self.out))
        answers = []
        for j, k, i, label in self.out[:v].get().tolist():
            left, right = divmod(label, self.n)
            path = (
                self.path(d, k)
                + self.decode(i)
                + [
                    int(INVERSE[z])
                    for z in reversed(self.decode(left) + self.decode(right))
                ]
            )
            y = x[j].get()
            for turn in path:
                y = y[self.move[turn]]
            if np.array_equal(y, SOLVED[SITES]):
                answers.append((j, path))
        return answers, h

    def solve(self, roots, d, limit=1 << 27):
        """Yield matches and sizes from chunks of up to limit lookups."""
        e = max(0, d - 5)
        f = d - e
        assert 0 <= e <= 5
        pre = self.paths[e]
        post = self.paths[f]
        block = max(1, limit // len(post))
        for start in range(0, len(roots) * len(pre), block):
            stop = min(start + block, len(roots) * len(pre))
            if not e:
                x = roots[start:stop]
            else:
                i = cp.arange(start, stop, dtype=U)
                x = roots[(i // len(pre))[:, None], pre[i % len(pre)]]
            matches, h = self.scan(x, f)
            yield (
                [
                    (
                        int((start + j) // len(pre)),
                        self.path(e, (start + j) % len(pre)) + tail,
                    )
                    for j, tail in matches
                ],
                len(x) * len(post),
                h,
            )
