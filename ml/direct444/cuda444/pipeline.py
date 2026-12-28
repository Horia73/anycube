"""Construct and deduplicate reduced positions in GPU memory."""

from pathlib import Path

import cupy as cp
import numpy as np
from cube import SOLVED
from finish import CORNERS, WINGS

from cuda444.radius import SITES
from cuda444.reduce import P3, Reduce, products, words
from cuda444.stage import CT, U, run, sync

B = np.uint8
CAP = 1 << 20


class Pipeline(Reduce):
    def __init__(self, cube, extra=True):
        super().__init__(cube)
        self.extra = extra
        if extra:
            self.build10(cube)
        self.pipe = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        cp_table = np.zeros(216, dtype=B)
        for j, st in enumerate(SOLVED[CORNERS]):
            for k in range(3):
                a, b, c = map(int, np.roll(st, k))
                cp_table[a * 36 + b * 6 + c] = j
        ep_table = np.zeros(36, dtype=B)
        for j, (a, b) in enumerate(SOLVED[WINGS]):
            ep_table[a * 6 + b] = j
        self.info = tuple(
            cp.asarray(v, dtype=B)
            for v in [
                cube.frames[self.axes],
                CT,
                self.by_axis,
                cube.colors.argsort(1),
                self.ok,
                WINGS,
                ep_table,
                CORNERS,
                cp_table,
            ]
        )
        self.post = tuple(
            cp.asarray(v, dtype=B)
            for v in [self.action, self.front, self.right, self.llen, self.rlen]
        )
        self.home = cp.asarray(self.by_col.astype(B))
        self.sites = cp.asarray(np.r_[SITES, [5, 21, 37, 5]].astype(B))
        p = cube.raw[:27]
        two = p[:, p].reshape(-1, 96)
        self.triple = cp.asarray(np.concatenate([two[:, p].reshape(-1, 96), p, two]))
        p = np.vstack([cube.raw[:27], np.arange(96, dtype=B)])
        two = p[:, p].reshape(-1, 96)
        self.p3 = cp.asarray(two[:, p].reshape(-1, 96))
        self.v = cp.empty((CAP, 4), U)
        self.labels = cp.empty((CAP, 16), B)
        self.rows = cp.empty(CAP, U)
        self.codes = cp.empty((CAP, 5), U)
        self.lens = cp.empty(CAP, U)
        self.count = cp.zeros(1, U)

    def build10(self, cube):
        source = (
            Path(__file__).with_name("reduce.cu").read_text()
            + "\n"
            + Path(__file__).with_name("extra.cu").read_text()
        )
        self.wide = cp.RawModule(code=source, options=("--std=c++17",))
        # Enumerate 5+5 turns, excluding trailing outer moves. A positive
        # answer still has to meet the original path table and pass replay.
        layers = words(5)
        a = layers[5]
        b = a[a[:, -1] >= 18]
        self.ten = cp.zeros(1 << 32, cp.uint64)
        first = cp.asarray(b[:, 0] // 3)
        base = products(cube, b, True, False)
        sg, ct = products(cube, a, True, True)
        sg[:, 0] |= (a[:, -1] // 3).astype(np.uint64) << np.uint64(48)
        sg = cp.asarray(sg)
        idx = np.zeros((18, 18), U)
        nums = {int(v): i + 1 for i, v in enumerate(P3)}
        for i, (l, r) in enumerate(layers[2]):
            idx[nums[l], nums[r]] = i + 18
        self.idx = cp.asarray(idx)
        for j in range(0, len(b), 4096):
            m = min(4096, len(b) - j)
            run(
                self.wide,
                "build10",
                len(a) * m,
                len(a),
                m,
                sg,
                ct,
                base[j:],
                first[j:],
                self.ten,
            )
        sync()
        self.selected = cp.empty((1 << 22, 4), U)

    def prep(self, state, pairs, d):
        n = len(pairs)
        a = cp.array(pairs, dtype=U)
        if d < 15:
            a[:, 2] &= 1023
        full = cp.empty((n, 96), B)
        run(self.pipe, "replay", 96 * n, n, d, a, cp.asarray(state), self.triple, full)
        roots = cp.empty((n, 2), cp.uint64)
        back = cp.empty(n, U)
        self.count.fill(0)
        run(self.pipe, "prepare", n, n, full, a, *self.info, roots, back, self.count)
        m = int(self.count[0])
        return a, full, roots[:m], back[:m]

    def expand(self, ctx, d, level, start, stop, through):
        pairs, full, roots, back = ctx
        idx = max(level, 0)
        k = int(self.starts[idx])
        n = int(self.starts[idx + 1]) - k
        span = (stop - start) * n
        assert span < 2**32 - 128
        self.count.fill(0)
        if level >= 0 and self.extra:
            run(
                self.wide,
                "shortlist",
                span,
                n,
                k,
                span,
                roots[start:stop],
                self.sg,
                self.ct,
                self.ten,
                self.count,
                self.selected,
                len(self.selected),
            )
            hits = int(self.count[0])
            if hits > len(self.selected):
                raise OverflowError(hits)
            self.count.fill(0)
            run(
                self.wide,
                "link10",
                hits * 17,
                hits,
                n,
                k,
                self.selected,
                self.sg,
                self.ct,
                self.filter,
                self.table,
                self.chain,
                self.idx,
                self.count,
                self.v,
            )
        else:
            run(
                self.mod,
                "find",
                span,
                n,
                k,
                span,
                roots[start:stop],
                self.sg,
                self.ct,
                self.table,
                self.chain,
                self.filter,
                self.count,
                self.v,
            )
        size = min(int(self.count[0]), CAP)
        if not size:
            return
        self.count.fill(0)
        run(
            self.pipe,
            "tails",
            size,
            size,
            d,
            start,
            len(self.left),
            self.v,
            back,
            pairs,
            *self.post,
            self.count,
            self.labels,
            self.rows,
            through,
            CAP,
        )
        n = min(int(self.count[0]), CAP)
        if not n:
            return
        run(self.pipe, "triple", n, n, self.labels, self.codes, self.lens, d)
        buf = cp.empty((n, 52), B)
        data = cp.empty((n, 48), B)
        keys = cp.empty(n, cp.uint64)
        run(
            self.pipe,
            "ending",
            n * 52,
            n,
            self.rows,
            full,
            self.codes,
            self.p3,
            self.sites,
            self.home,
            self.info[3],
            buf,
        )
        run(self.pipe, "align", n, n, buf, self.home, self.info[3], data, keys)
        return (
            self.lens[:n].copy(),
            keys,
            data,
            self.rows[:n].copy(),
            self.labels[:n].copy(),
        )

    def collect_gpu(
        self, state, groups, through=26, verbose=False, deadline=float("inf"), first=0
    ):
        out = {}
        retained = 0
        t = sync()
        # Visit short prefixes first when a deadline or memory cap binds.
        tasks = []
        for d, pairs in groups.items():
            if not len(pairs):
                continue
            ctx = self.prep(state, pairs, d)
            n = len(ctx[2])
            if verbose:
                print("eligible", d, n, sync() - t)
            if not n:
                continue
            for level in range(
                -int(self.extra), min(4, through - d - 9 - int(self.extra)) + 1
            ):
                length = d + 9 + int(self.extra) + level
                idx = max(0, level)
                width = int(self.starts[idx + 1] - self.starts[idx])
                if length >= first:
                    tasks.append((length, d, level, width, ctx))
        for length, d, level, width, ctx in sorted(tasks, key=lambda x: x[0]):
            n = len(ctx[2])
            block = (1 << 26) // width
            for start in range(0, n, block):
                if sync() >= deadline or retained >= 23000000:
                    break
                part = self.expand(ctx, d, level, start, min(start + block, n), through)
                if not part:
                    continue
                lens, keys, data, rows, paths = part
                nc = len(keys)
                retained += nc
                w = cp.empty((nc, 32), B)
                run(
                    self.pipe,
                    "word",
                    nc * 32,
                    nc,
                    d,
                    cp.arange(nc, dtype=U),
                    rows,
                    ctx[0],
                    paths,
                    w,
                )
                if level + int(self.extra) > 0:
                    out.setdefault(length, []).append((keys, data, w))
                else:
                    for z in range(max(first, d), length + 1):
                        a = cp.flatnonzero(lens == z)
                        if len(a):
                            out.setdefault(z, []).append((keys[a], data[a], w[a]))
            if verbose:
                print("scan", d, length, sync() - t)
        unique = {}
        for k, parts in sorted(out.items()):
            keys, data, words_ = [cp.concatenate(vals) for vals in zip(*parts)]
            _, keep = cp.unique(keys, return_index=True)
            unique[k] = (data[keep], words_[keep, :k])
        return unique
