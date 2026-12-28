"""Meet candidate paths with short pairing moves and replay the resulting prefixes."""

from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, INVERSE, SOLVED
from cuda444.stage import CT, U, decode, edges, maps, pieces, run, sync
from finish import CORNERS, Pool

P3 = np.array([0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 19, 22, 25], np.uint8)
P = np.arange(12, dtype=np.uint64) * np.uint64(4)


def pack(val):
    return (val.astype(np.uint64) << P).sum(1)


def words(maxd):
    a = [np.empty((1, 0), np.uint8)]
    for i in range(maxd):
        if i == 0:
            a.append(P3[:, None])
        else:
            x, m = np.nonzero(ALLOWED[a[-1][:, -1, None], P3])
            a.append(np.column_stack([a[-1][x], P3[m]]))
    return a


def padded(layers):
    return np.concatenate(
        [np.pad(w, ((0, 0), (0, 5 - w.shape[1])), constant_values=27) for w in layers]
    )


def products(cube, paths, rev, full):
    cen, wings, _ = pieces(cube)
    if rev:
        paths = paths[:, ::-1].copy()
        paths[paths < 27] = INVERSE[paths[paths < 27]]
    A = np.vstack([cen, np.arange(24)])
    B = np.vstack([wings, np.arange(24)])
    ct, ep = [np.tile(np.arange(24, dtype=np.uint8), (len(paths), 1)) for _ in range(2)]
    for m in paths.T:
        ct = np.take_along_axis(ct, A[m], axis=1)
        ep = np.take_along_axis(ep, B[m], axis=1)
    pp = np.column_stack([pack(ep[:, :12]), pack(ep[:, 12:].argsort(1))])
    par = ((paths >= 18) & (paths < 27)).sum(1).astype(U) % 2 << 24
    if full:
        table = cp.empty((len(ct), 3, 256), dtype=U)
        for i in range(0, len(ct), 16384):
            part = maps(ct[i : i + 16384], True)
            part[:, 0] |= par[i : i + len(part), None]
            table[i : i + len(part)] = cp.asarray(part)
        return pp, table
    low = np.arange(len(ct))[:, None]
    high = ep[:, 12:].argsort(1)
    sg = pack(high[low, ep[:, :12]])
    mask = ((ct % 8 < 4).astype(U) << np.arange(24, dtype=U)).sum(1).astype(U) | par
    return cp.asarray(np.column_stack([sg, mask.astype(np.uint64)]))


def perm_sign(a):
    q = np.zeros(len(a), np.uint8)
    for i in range(a.shape[1] - 1):
        q ^= (a[:, i + 1 :] < a[:, i, None]).sum(1).astype(np.uint8) & 1
    return q


def corners(states):
    val = states[:, CORNERS]
    co = np.argmax(val % 3 == 0, axis=2)
    lookup = np.full(36, 255, dtype=np.uint8)
    k = SOLVED[CORNERS[:, 1]] * 6 + SOLVED[CORNERS[:, 2]]
    lookup[k] = np.arange(8)
    x = np.arange(len(states))[:, None]
    y = np.arange(8)
    cp_ = lookup[6 * val[x, y, (co + 1) % 3] + val[x, y, (co + 2) % 3]]
    return cp_, co


class Reduce:
    def __init__(self, cube):
        self.cube = cube
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        layers = words(4)
        self.front = padded(layers)
        self.starts = np.r_[0, np.cumsum(list(map(len, layers)))]
        self.left = self.front
        self.right = padded([layers[0]] + [w[w[:, -1] >= 18] for w in layers[1:5]])
        self.rlen = (self.right != 27).sum(1)
        self.llen = (self.left != 27).sum(1)
        last = cp.asarray(((self.rlen << 16) + (self.right[:, 0] // 3)).astype(U))
        base = products(cube, self.right, True, False)
        sg, ct = products(cube, self.left, True, True)
        sg[:, 0] |= (self.left[np.arange(len(sg)), self.llen - 1] // 3).astype(
            np.uint64
        ) << np.uint64(48)
        # The table stores every canonical suffix through eight turns, ending
        # in a wide turn. The filter tells the query when to try a ninth.
        self.table = cp.zeros(1 << 29, dtype=cp.uint64)
        left, right = len(self.left), len(self.right)
        self.chain = cp.empty(left * right, dtype=cp.uint64)
        self.filter = cp.zeros(1 << 28, dtype=cp.uint64)
        first, single = products(cube, layers[1], True, True)
        run(
            self.mod,
            "build",
            left * right,
            left,
            right,
            cp.asarray(sg),
            ct,
            base,
            last,
            self.chain,
            self.table,
            self.filter,
            cp.asarray(first),
            single,
        )
        sync()
        sg, self.ct = products(cube, self.front, False, True)
        self.sg = cp.asarray(sg)
        self.out = cp.empty((1 << 20, 4), dtype=U)
        self.axes = np.array(
            [
                next(
                    i
                    for i, c in enumerate(cube.colors)
                    if c[1] == f and (c[:3] < 3).all()
                )
                for f in range(3)
            ]
        )
        self.action = np.empty((3, 28), np.uint8)
        for f, h in enumerate(self.axes):
            self.action[f, :27] = [
                18 * (m // 18) + 3 * int(cube.colors[h, m // 3 % 6]) + m % 3
                for m in range(27)
            ]
            self.action[f, 27] = 27
        self.by_axis = np.zeros(27, int)
        for i, cols in enumerate(cube.colors):
            self.by_axis[(cols[0] % 3) * 9 + (cols[2] % 3) * 3 + cols[1] % 3] = i
        self.by_col = np.full(216, -1)
        for i, cols in enumerate(cube.colors):
            self.by_col[cols[0] * 36 + cols[1] * 6 + cols[2]] = i
        self.device_frames = cp.asarray(cube.frames[self.axes])
        self.device_table = cp.asarray(
            np.vstack([cube.raw, np.arange(96, dtype=np.uint8)])
        )
        center = pieces(cube)[0][P3, 16:] - 16
        self.ok = np.zeros(256, bool)
        self.ok[[15, 240]] = True
        for i in range(10):
            m = np.flatnonzero(self.ok)
            self.ok[(((m[:, None, None] >> center) & 1) << np.arange(8)).sum(2)] = True
        self.ctr = cp.asarray(CT)
        self.frame_color = cp.asarray(cube.colors.argsort(1).astype(np.uint8))
        self.axis_color = cp.asarray(self.by_axis)
        self.ok_device = cp.asarray(self.ok)
        self.shifts = cp.arange(24, dtype=U)

    def replay(self, state, paths, frame=None):
        x = cp.broadcast_to(cp.asarray(state), (len(paths), 96))
        paths = cp.ascontiguousarray(cp.asarray(paths.T))
        for m in paths:
            x = cp.take_along_axis(x, self.device_table[m], axis=1)
        if frame is not None:
            x = cp.take_along_axis(x, self.device_frames[cp.asarray(frame)], axis=1)
        return x

    def roots(self, state, d, pairs):
        f = pairs[:, 3]
        path = decode(pairs, d)
        y = self.replay(state, path, f)
        a = y[:, self.ctr[::8]] % 3
        h = self.axis_color[a[:, 0] * 9 + a[:, 1] * 3 + a[:, 2]]
        y = self.frame_color[h[:, None], y]
        mask = ((y[:, self.ctr] < 3).astype(U) << self.shifts).sum(1)
        sel = cp.nonzero(self.ok_device[mask >> 16])[0]
        y = y[sel].get()
        mask = mask[sel].get()
        ok = sel.get()
        ep = edges(y) % 12
        loc = ep[:, 12:].argsort(1)
        sg = pack(np.take_along_axis(loc, ep[:, :12], axis=1))
        par = perm_sign(corners(y)[0]) ^ perm_sign(ep[:, 12:])
        return (
            np.column_stack([sg, mask | (par.astype(np.uint64) << np.uint64(24))]),
            path[ok],
            f[ok],
        )

    def query(self, inputs, extra):
        if not len(inputs):
            return np.empty((0, 3), np.int64)
        start = int(self.starts[extra]) if extra else 0
        n = int(self.starts[extra + 1]) - start
        cnt = cp.zeros(1, U)
        size = len(inputs) * n
        assert size < 2**32 - 128
        run(
            self.mod,
            "find",
            size,
            n,
            start,
            size,
            cp.asarray(inputs),
            self.sg,
            self.ct,
            self.table,
            self.chain,
            self.filter,
            cnt,
            self.out,
        )
        v = int(cnt[0])
        r = self.out[:v].get().astype(np.int64)
        return r

    def suffixes(self, rows):
        a, b = rows[:, 3] % len(self.left), rows[:, 3] // len(self.left)
        tail = np.column_stack(
            [
                self.front[rows[:, 1]],
                self.front[rows[:, 2], 0],
                self.left[a],
                self.right[b],
            ]
        )
        lengths = (tail != 27).sum(1)
        w = np.full((len(tail), 13), 27, dtype=np.uint8)
        i, j = np.nonzero(tail != 27)
        w[i, j - np.cumsum(tail == 27, axis=1)[i, j]] = tail[i, j]
        return w, lengths

    def pack(self, state, paths, detailed=False):
        packed = []
        for k, w in paths.items():
            row = np.full((len(w), 48), 255, np.uint8)
            row[:, 0] = k
            row[:, 1 : k + 1] = w
            x = self.replay(state, w).get()
            cols = x[:, CT[::4]]
            h = self.by_col[cols[:, 0] * 36 + cols[:, 4] * 6 + cols[:, 2]]
            valid = (
                (h >= 0)
                & (self.cube.colors[h][:, [0, 3, 2, 5, 1, 4]] == cols).all(1)
                & (x[:, CT].reshape(-1, 6, 4) == cols[:, :, None]).all((1, 2))
            )
            y = self.cube.colors.argsort(1)[h[:, None], x].astype(np.uint8)
            cp_, co = corners(y)
            ep = edges(y)
            valid &= ((ep[:, :12] % 12) == (ep[:, 12:] % 12)).all(1)
            valid &= (perm_sign(cp_) == perm_sign(ep[:, :12] % 12)) & (
                (ep[:, :12] // 12).sum(1) % 2 == 0
            )
            if detailed:
                print("reduction", k, len(w), valid.sum())
            row[:, 28:36] = cp_ + 8 * co
            row[:, 36:] = ep[:, :12]
            packed.append(row[valid])
        if not packed:
            return None
        rows = np.concatenate(packed)
        if not len(rows):
            return None
        x = np.ascontiguousarray(rows[:, 28:]).view("V20")
        ids = np.unique(x, return_index=True)[1]
        pool = Pool.from_rows(state, rows[np.sort(ids)])
        return pool

    def collect(
        self, state, pairs, through=25, verbose=False, cap=18000, deadline=None
    ):
        t = sync()
        paths = {}
        budget = 62000
        for d, p in pairs.items():
            if not len(p):
                continue
            if paths and deadline is not None and sync() >= deadline:
                break
            if len(p) > cap * 6:
                p = p[: cap * 6]
            roots, path, f = self.roots(state, d, p)
            if verbose:
                print("eligible", d, len(roots), sync() - t)
            if not len(roots):
                continue
            if len(roots) > cap:
                roots = roots[:cap]
            for extra in range(1 + min(4, through - d - 9)):
                if extra == 4:
                    roots = roots[:7000]
                width = self.starts[extra + 1] - self.starts[extra]
                pieces = max(1, int(200_000_000 / width))
                for i in range(0, len(roots), pieces):
                    if paths and deadline is not None and sync() >= deadline:
                        break
                    v = self.query(roots[i : i + pieces], extra)
                    if not len(v):
                        continue
                    # Column two is the optional ninth turn. With it the indexed
                    # suffix must have length eight. Shorter paths were already tried.
                    v = v[
                        (v[:, 2] == 0)
                        | (
                            self.rlen[v[:, 3] // len(self.left)]
                            + self.llen[v[:, 3] % len(self.left)]
                            == 8
                        )
                    ]
                    if not len(v):
                        continue
                    if len(v) > 150000:
                        v = v[:150000]
                    v[:, 0] += i
                    w, lens = self.suffixes(v)
                    idx = v[:, 0]
                    good = path[idx, -1] // 3 != self.action[f[idx], w[:, 0]] // 3
                    if extra > 0:
                        good &= ALLOWED[w[:, extra - 1], w[:, extra]]
                    which = lens > extra + 1
                    good[which] &= ALLOWED[w[which, extra], w[which, extra + 1]]
                    for n in np.unique(lens):
                        ok = (lens == n) & good
                        if ok.any():
                            chosen = np.flatnonzero(ok)
                            if d + n == 26:
                                chosen = chosen[: max(0, budget)]
                                budget -= len(chosen)
                            if len(chosen):
                                paths.setdefault(d + int(n), []).append(
                                    np.column_stack(
                                        [
                                            path[idx[chosen]],
                                            self.action[
                                                f[idx[chosen], None], w[chosen, :n]
                                            ],
                                        ]
                                    )
                                )
            if verbose:
                print("queried", d, sync() - t)
        limited = {}
        left = 90000
        for k in sorted(paths):
            limited[k] = np.concatenate(paths[k])[:left]
            left -= len(limited[k])
            if not left:
                break
        return self.pack(state, limited, verbose)
