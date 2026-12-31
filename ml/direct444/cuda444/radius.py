"""Outer or full-cube lookups using a path table and a one-turn extension filter."""

import sys
from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, INVERSE, SOLVED
from finish import CORNERS, WINGS

from cuda444.g2geom import CT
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
    def __init__(self, cube, *, full_cube=False, pair_goals=False):
        if pair_goals and not full_cube:
            raise ValueError("arbitrary goals require the full move set")
        self.pair_goals = pair_goals
        self.cube = cube
        # Full 4x4 indexes three moves from each end plus a filter for seven.
        half = 3 if full_cube else 4
        self.max_scan = half + 1
        self.fanout = 28 if full_cube else 19
        self.sites = np.arange(96) if full_cube else SITES
        width = len(self.sites)
        options: tuple[str, ...] = (
            ("--std=c++17", "-DFULL_CUBE=1") if full_cube else ("--std=c++17",)
        )
        if pair_goals:
            options += ("-DPAIR_GOALS=1",)
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=options
        )
        self.base = np.random.default_rng(8149).integers(
            1, 2**32, size=(2, width), dtype=U
        )
        # For distinct centre targets only the identifiable pieces can be
        # renamed. Omit centre contributions from the hash, then require
        # the actual requested centre pattern in the exact check below.
        if pair_goals:
            self.base[:, CT] = 0
        self.move = cube.perm if full_cube else perm48(cube)
        paths = [np.arange(width, dtype=np.uint8)[None]]
        self.pred = [(np.empty(0, U), np.empty(0, np.uint8))]
        last = np.array([27])
        for d in range(self.max_scan):
            row, last = np.nonzero(ALLOWED[last, : len(self.move)])
            self.pred.append((row.astype(U), last.astype(np.uint8)))
            paths.append(paths[-1][row[:, None], self.move[last]])
        self.lengths = np.cumsum([len(x) for x in paths])
        self.paths = [cp.asarray(x) for x in paths]
        self.weights = [self.weights_for(x) for x in paths]
        self.single = self.weights_for(np.concatenate(paths[:2]))
        left = np.concatenate(paths[: half + 1])
        right = np.concatenate(paths)
        self.pair_args: tuple = ()
        if pair_goals:
            self.pair_args = (
                cp.asarray(left),
                cp.asarray(left.argsort(1).astype(np.uint8)),
                cp.asarray(CT.astype(np.uint8)),
                len(left),
            )
        self.n = len(left)
        states = cp.asarray(SOLVED[self.sites][left])
        first = np.full(self.n, 255, dtype=np.uint8)
        last = first.copy()
        k = 1
        for d in range(1, half + 1):
            row, move = self.pred[d]
            j = k + len(row)
            first[k:j] = move // 3 if d == 1 else first[row + k - len(paths[d - 1])]
            if d == half:
                last[k:j] = move // 3
            k = j
        t = sync()
        # Both halves contain shorter paths. At full half depth use the
        # canonical boundary between halves to keep the load factor down.
        self.table = cp.zeros(1 << (28 if full_cube else 31), cp.uint64)
        run(
            self.mod,
            "make8",
            self.n**2,
            self.n,
            states,
            self.weights_for(left),
            cp.asarray(first),
            cp.asarray(last),
            self.table,
        )
        print(f"index{2 * half}", sync() - t, flush=True, file=sys.stderr)
        self.filter = cp.zeros(1 << (30 if full_cube else 32), cp.uint64)
        extension = self.weights_for(right)
        for start in range(0, len(states), 3072):
            x = states[start : start + 3072]
            run(
                self.mod,
                "make9",
                len(x) * len(right),
                len(x),
                len(right),
                x,
                extension,
                self.filter,
            )
        self.list = cp.empty((CAP, 2), U)
        self.out = cp.empty((8192, 4), U)
        self.count = cp.empty(1, U)
        print(f"index{2 * half + 1}", sync() - t, flush=True, file=sys.stderr)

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

    def scan(self, x, d, *, targets=None):
        if self.pair_goals != (targets is not None):
            raise ValueError("target mode does not match index")
        if targets is not None and targets.shape != x.shape:
            raise ValueError("one target per root required")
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
            h * self.fanout,
            h,
            d,
            self.list,
            x,
            self.paths[d],
            self.single,
            self.table,
            self.count,
            self.out,
            *((targets, *self.pair_args) if self.pair_goals else ()),
        )
        v = min(int(self.count[0]), len(self.out))
        answers: list[tuple[int, list[int]]] = []
        hits = self.out[:v].get()
        if not v:
            return answers, h
        rows = cp.asarray(hits[:, 0])
        inputs = x[rows].get()
        goals = None if targets is None else targets[rows].get()
        for row, (j, k, i, label) in enumerate(hits.tolist()):
            left, right = divmod(label, self.n)
            path = (
                self.path(d, k)
                + self.decode(i)
                + [
                    int(INVERSE[z])
                    for z in reversed(self.decode(left) + self.decode(right))
                ]
            )
            y = inputs[row]
            for turn in path:
                y = y[self.move[turn]]
            goal = SOLVED[self.sites]
            if goals is not None:
                goal[CT] = goals[row, CT]
            if np.array_equal(y, goal):
                answers.append((j, path))
        return answers, h

    def solve(self, roots, d, limit=1 << 27):
        """Yield matches and sizes from chunks of up to limit lookups."""
        e = max(0, d - self.max_scan)
        f = d - e
        assert 0 <= e <= self.max_scan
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
