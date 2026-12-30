"""Look up all outer and double-wide reductions, modulo cube symmetries."""

import sys
from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, SOLVED
from finish import CORNERS, WINGS

from cuda444.cycles import load_ranks
from cuda444.g2geom import CT, G2, M, R, V, maps, num
from cuda444.late import append_preserving
from cuda444.radius import SITES
from cuda444.stage import U, edges, pieces, run, sync

B = np.uint8
N = 85750
CAP = 1 << 22


def gpu(a, dtype=B):
    return cp.asarray(np.ascontiguousarray(a, dtype=dtype))


def words(depth):
    a = [np.empty((1, 0), B), G2[:, None]]
    for k in range(2, depth + 1):
        u, v = np.where(ALLOWED[a[-1][:, -1, None], G2])
        a.append(np.column_stack([a[-1][u], G2[v]]))
    return a


def padded(layers):
    return np.concatenate(
        [np.pad(w, ((0, 0), (0, 5 - w.shape[1])), constant_values=27) for w in layers]
    )


def products(paths, ct, wp):
    cs = np.vstack([ct, np.arange(24)]).astype(B)
    ws = np.vstack([wp, np.arange(24)]).astype(B)

    def go(tab):
        a = tab[paths[:, 0]]
        for m in paths.T[1:]:
            a = np.take_along_axis(a, tab[m], axis=1)
        return a

    return go(cs), go(ws)


def fg(cperm):
    return np.array(
        [
            R[
                (
                    ((V[None, :, None] >> (cperm[:, None, s : s + 8] % 8)) & 1)
                    << np.arange(8)
                ).sum(2)
            ]
            for s in (0, 8, 16)
        ],
        B,
    )


class Twin:
    """Index the matching of 12 wing pairs and three opposite centre masks.

    The canonical centre coordinate fixes the reference frame for the
    matching. Nine turns are addressable paths. Two larger Bloom filters
    identify candidate continuations of length 10 and 11. Up to three moves
    on the input side extend that reach to 14.
    """

    def __init__(self, cube, ranking=None, *, returns=False):
        self.cube = cube
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        D, sym, labels = maps(cube)
        amin = D.argmin(1)
        canon = D[np.arange(N), amin]
        self.core = gpu((canon * 48 + amin), U)
        self.labels = gpu(np.column_stack([labels, np.full(48, 36)]))
        self.ct, self.wp, sites = pieces(cube)
        self.ws = sites[sym[:, WINGS[:, 0]]]
        rng = np.random.default_rng(92173)
        r = rng.integers(0, 2**64 - 1, size=(24, 24), dtype=np.uint64)
        r = np.triu(r) + np.triu(r, 1).T
        self.r = gpu(r, np.uint64)
        self.compact = gpu(R)
        self.forward(canon, amin, 3 if ranking is not None else 2)
        self.shorter = cp.full(1 << 26, U(0xFFFFFFFF), dtype=U)
        self.nine = cp.full(1 << 30, U(0xFFFFFFFF), dtype=U)
        limit = 880_000_000 if returns else 830000000
        self.data = cp.empty(limit, cp.uint64)
        self.chain = cp.empty(limit, U)
        self.ten = cp.zeros(1 << 30, cp.uint64)
        self.eleven = cp.zeros(1 << 32, cp.uint64)
        self.seen = cp.zeros(1 << 29, U)
        self.layers = cp.empty((1 << 26, 32), B)
        self.next = cp.empty((CAP, 4), U)
        ids = np.flatnonzero(canon == np.arange(N))
        v = self.routes[ids, 1:22].get().flatten()
        if ranking is not None:
            seed, bins, classes, ranks = load_ranks(canon, ranking)
            self.model = (gpu(classes, U), gpu(bins), gpu([seed], np.uint64))
            self.ranks = gpu(ranks)
        order = np.argsort(v // 48)
        dest = np.repeat(ids, 21)[order]
        self.offs = gpu(np.searchsorted((v // 48)[order], np.arange(N + 1)), U)
        back = self.wp[G2][:, self.ws]
        wt = back[order % 21, v[order] % 48]
        self.prev = gpu(np.pad(wt, ((0, 0), (0, 8))))
        self.prevcenter = gpu(dest, U)
        self.hits = cp.empty((CAP, 4), U)
        self.need = cp.empty((CAP, 2), U)
        self.count = cp.empty(2, U)
        self.build()
        self.return_words = cp.empty(1, B)
        self.return_counts = []
        if returns:
            self.add_returns(limit)
        self.setup()
        self.geometry()
        del self.layers, self.seen
        cp.get_default_memory_pool().free_all_blocks()

    def forward(self, canon, amin, level):
        a = words(level)
        self.fdepths = np.r_[0, np.cumsum(list(map(len, a)))]
        p = padded(a)
        c, w = products(p, self.ct, self.wp)
        self.front = gpu(np.where(p == 27, 36, p))
        self.nf = len(p)
        self.sites = gpu(
            np.pad(np.argsort(w[:, self.ws], axis=2), ((0, 0), (0, 0), (0, 8)))
        )
        trans = fg(c)
        self.routes = cp.empty((N, len(p)), U)
        x = R[M]
        for j in range(0, len(p), 24):
            t = num(*(trans[l, j : j + 24, x[:, l]].astype(np.int32) for l in range(3)))
            self.routes[:, j : j + 24] = gpu(canon[t] * 48 + amin[t], U)

    def build(self):
        t = sync()
        a = words(5)
        left = padded(a[:5])
        right = padded([a[0]] + [w[w[:, -1] >= 18] for w in a[1:]])
        self.nl = len(left)
        # The nine-turn paths have their own heads for exact lookups.
        # Shorter layers share another table. Prepend the shortest last
        # so they stay near the front even on popular keys.
        self.right_offsets = np.searchsorted(
            (right != 27).sum(1), np.arange(7)
        ).tolist()
        self.five_start = self.right_offsets[5]
        self.left = gpu(np.where(left == 27, 36, left))
        self.right = gpu(np.where(right == 27, 36, right))
        rc, rw = products(right, self.ct, self.wp)
        # Positions on three opposing face pairs that have to contain the
        # first four centres. Solve backwards using the inverse permutation.
        rank = R[
            (((np.argsort(rc, 1).reshape(-1, 3, 8) % 8 < 4) << np.arange(8)).sum(2))
        ]
        meta = np.column_stack([rank, right[:, 0], np.sum(right != 27, 1)]).astype(U)
        info = gpu(meta @ np.array([1, 256, 65536, 1 << 24, 1 << 29], U), U)
        wing = gpu(np.pad(rw, ((0, 0), (0, 8))))
        self.count.fill(0)
        for depth, p in [(9, left), (10, a[5])]:
            c, w = products(p, self.ct, self.wp)
            self.back(gpu(c), gpu(w), p, depth, info, wing)
            sync()
            print(
                "build",
                depth,
                sync() - t,
                int(self.count[0]),
                file=sys.stderr,
                flush=True,
            )
            if int(self.count[0]) > len(self.data):
                raise OverflowError("back table")

    def back(self, c, w, p, depth, info, wing):
        n = len(p)
        steps = cp.empty((3, 70, n), B)
        run(self.mod, "centers", n * 210, n, c, gpu(V), self.compact, steps)
        last = p[np.arange(n), (p != 27).sum(1) - 1]
        tags = gpu(last + 32 * ((p != 27).sum(1) < 4))
        w = cp.ascontiguousarray(cp.pad(w, ((0, 0), (0, 8))))
        block = (1 << 30) // n
        layers = range(5, -1, -1) if depth == 9 else (5,)
        batches = (
            (j, self.right_offsets[level + 1])
            for level in layers
            for j in range(
                self.right_offsets[level], self.right_offsets[level + 1], block
            )
        )
        for j, stop in batches:
            m = min(block, stop - j)
            self.count[1] = 0
            run(
                self.mod,
                "build",
                n * m,
                n,
                m,
                j,
                depth,
                steps,
                w,
                tags,
                info,
                wing,
                self.core,
                self.r,
                self.nine,
                self.shorter,
                self.five_start,
                self.data,
                self.chain,
                self.ten,
                self.count,
                self.seen,
                self.layers,
            )
            if depth == 10:
                size = int(self.count[1])
                if size > len(self.layers):
                    raise OverflowError(size)
                run(
                    self.mod,
                    "grow",
                    size * 8,
                    size,
                    self.layers,
                    self.offs,
                    self.prev,
                    self.prevcenter,
                    self.r,
                    self.eleven,
                )

    def add_returns(self, limit):
        """Install the second set of paths and mark both extension filters."""
        from cuda444.returns import center_moves, leading, trailing

        t = sync()
        base = int(self.count[0])
        if self.nl * len(self.right) >= (1 << 35) - (1 << 29):
            raise OverflowError("overlapping pairing path labels")
        if not 0 < limit - base <= 1 << 29:
            raise OverflowError("invalid capacity for returning paths")
        self.return_words = cp.empty((limit - base, 9), B)
        moves = center_moves(self.cube)
        left, keys = leading(moves)
        left = padded([left])
        lc, lw = products(left, self.ct, self.wp)
        gl, gc, gw = gpu(left), gpu(lc), gpu(lw)
        lengths = [0] * 5

        # The hash chains have a probe budget. Add short paths last so
        # duplicate longer paths cannot displace them at popular keys.
        def batches():
            short = []
            for group in trailing(moves, keys):
                if group[0].shape[1] < 5:
                    short.append(group)
                else:
                    yield group
            yield from reversed(short)

        for right, lo, hi in batches():
            d = right.shape[1]
            right = padded([right])
            rc, rw = products(right, self.ct, self.wp)
            ends = np.cumsum(hi - lo)
            n = int(ends[-1])
            if n >= 2**32 - 128:
                raise OverflowError("return join too large")
            before = int(self.count[0])
            self.count[1] = 0
            run(
                self.mod,
                "returns",
                n,
                n,
                len(right),
                gpu(ends, U),
                gpu(lo, U),
                gl,
                gpu(right),
                gc,
                gpu(rc),
                gw,
                gpu(rw),
                self.compact,
                self.core,
                self.r,
                self.nine,
                self.shorter,
                self.data,
                self.chain,
                self.count,
                base,
                limit,
                self.return_words,
                self.layers,
            )
            size = int(self.count[1])
            after = int(self.count[0])
            if after > limit or size > len(self.layers):
                raise OverflowError(
                    f"return path buffer exhausted at {after}, layer {size}"
                )
            lengths[d - 1] += after - before
            if size:
                run(
                    self.mod,
                    "extend_returns",
                    size * 32,
                    size,
                    self.layers,
                    self.offs,
                    self.prev,
                    self.prevcenter,
                    self.r,
                    self.ten,
                    self.eleven,
                )
        self.return_counts = lengths
        print("returns", lengths, sync() - t, file=sys.stderr, flush=True)

    def setup(self):
        axis = np.zeros(27, int)
        for i, cols in enumerate(self.cube.colors):
            axis[(cols[0] % 3) * 9 + (cols[2] % 3) * 3 + cols[1] % 3] = i
        ep_table = np.zeros(36, dtype=B)
        for i, (a, b) in enumerate(SOLVED[WINGS]):
            ep_table[a * 6 + b] = i
        self.info = tuple(
            gpu(v) for v in [CT, WINGS, ep_table, axis, self.cube.colors.argsort(1)]
        )
        self.seq = cp.empty((CAP, 15), B)
        self.rows = cp.empty(CAP, U)

    def prep(self, full):
        n = len(full)
        a = cp.empty((n, 32), B)
        c = cp.empty(n, U)
        run(self.mod, "prepare", n, n, full, *self.info, self.compact, a, c)
        return a, c

    def test(self, ctx, level, stats=None):
        a, c = ctx
        n = len(c)
        start = int(self.fdepths[level])
        m = int(self.fdepths[level + 1]) - start
        assert n * m < 2**32 - 128
        self.count.fill(0)
        t = sync()
        run(
            self.mod,
            "probe",
            n * m,
            n,
            m,
            start,
            self.nf,
            a,
            c,
            self.routes,
            self.sites,
            self.r,
            self.ten,
            self.eleven,
            self.nine,
            self.shorter,
            self.data,
            self.chain,
            self.count,
            self.hits,
            self.need,
        )
        w = int(self.count[1])
        v = int(self.count[0])
        # Discard excess candidates in highly symmetric positions.
        w = min(w, CAP)
        t1 = sync()
        self.count[1] = 0
        run(
            self.mod,
            "step",
            w * 21,
            w,
            m,
            start,
            self.nf,
            self.need,
            a,
            self.routes,
            self.sites,
            self.r,
            self.ten,
            self.count,
            self.next,
        )
        nw = int(self.count[1])
        nw = min(nw, CAP)
        run(
            self.mod,
            "verify",
            nw * 21,
            nw,
            m,
            start,
            self.nf,
            self.next,
            a,
            self.routes,
            self.sites,
            self.r,
            self.nine,
            self.data,
            self.chain,
            self.count,
            self.hits,
            self.nl * self.five_start,
        )
        raw = int(self.count[0])
        self.count.fill(0)
        run(
            self.mod,
            "decode",
            min(raw, CAP),
            min(raw, CAP),
            self.nl,
            self.hits,
            self.front,
            self.left,
            self.right,
            self.labels,
            self.return_words,
            self.seq,
            self.rows,
            self.count,
        )
        b = int(self.count[0])
        if stats is not None:
            stats.append([n * m, w, nw, v, raw, b, t1 - t, sync() - t1])
        return self.rows[:b], self.seq[:b]

    def geometry(self):
        p = self.cube.raw[:27]
        two = p[:, p].reshape(-1, 96)
        self.triple = gpu(np.concatenate([two[:, p].reshape(-1, 96), p, two]))
        p = np.vstack([self.cube.raw, np.arange(96, dtype=B)])
        self.perm = gpu(p[:, p].reshape(-1, 96)[:, p].reshape(-1, 96))
        cp_table = np.zeros(216, dtype=B)
        for j, st in enumerate(SOLVED[CORNERS]):
            for k in range(3):
                a, b, c = map(int, np.roll(st, k))
                cp_table[a * 36 + b * 6 + c] = j
        home = np.full(216, 255, B)
        for i, cols in enumerate(self.cube.colors):
            home[cols[0] * 36 + cols[1] * 6 + cols[2]] = i
        self.end = gpu(np.r_[SITES, [5, 21, 37, 5]])
        self.home = gpu(home)
        self.cp = gpu(cp_table)
        self.replay = cp.RawModule(
            code=Path(__file__).with_name("pipeline.cu").read_text(),
            options=("--std=c++17",),
        )

    def compact16(self, state, p):
        return self.compact_staged(state, p, 16)

    def compact_staged(self, state, p, depth):
        if depth not in (15, 16):
            raise ValueError("compact scoring requires depth 15 or 16")
        if not hasattr(self, "blocks"):

            def blocks(tab):
                x = gpu(tab)
                y = x[:, x].reshape(729, 24)
                four = y[:, y].reshape(-1, 24)
                three = x[:, y].reshape(-1, 24)
                return cp.pad(cp.vstack((four, three)), ((0, 0), (0, 8)))

            self.blocks = cp.hstack((blocks(self.ct), blocks(self.wp)))
        n = len(p)
        pairs = cp.empty((n, 32), B)
        centers = cp.empty(n, U)
        run(
            self.mod,
            "compact16",
            n * 32,
            n,
            p,
            gpu(np.r_[state[CT], edges(state)]),
            self.blocks,
            self.info[3],
            self.info[4],
            self.compact,
            pairs,
            centers,
            depth,
        )
        return pairs, centers

    def replay_full(self, state, a, d):
        full = cp.empty((len(a), 96), B)
        run(
            self.replay,
            "replay",
            len(a) * 96,
            len(a),
            d,
            a,
            cp.asarray(state),
            self.triple,
            full,
        )
        return full

    def roots(self, state, p, d):
        a = p.copy()
        a[:, 2] &= {14: 1023, 15: 32767, 16: 1048575}[d]
        full = self.replay_full(state, a, d)
        return a, full, self.prep(full)

    def finish(self, d, parents, full, rows, paths):
        n = len(rows)
        if not n:
            return
        buf = cp.empty((n, 52), B)
        data = cp.empty((n, 48), B)
        keys = cp.empty(n, cp.uint64)
        labels = cp.empty((n, 32), B)
        lens = cp.empty(n, U)
        self.count.fill(0)
        run(self.mod, "finish", 52 * n, n, full, rows, paths, self.perm, self.end, buf)
        run(
            self.mod,
            "reduce_root",
            n,
            n,
            d,
            buf,
            self.home,
            self.info[4],
            self.cp,
            self.info[2],
            rows,
            paths,
            parents,
            data,
            keys,
            labels,
            lens,
            self.count,
        )
        m = int(self.count[0])
        if m:
            return tuple(a[:m].copy() for a in (lens, keys, data, labels))

    def entries(self, parts):
        if not parts:
            return {}
        lens, keys, data, labels = [cp.concatenate(v) for v in zip(*parts)]
        answer = {}
        for k in range(int(lens.min()), int(lens.max()) + 1):
            idx = cp.flatnonzero(lens == k)
            if len(idx):
                _, keep = cp.unique(keys[idx], return_index=True)
                choice = idx[keep]
                answer[k] = (data[choice], labels[choice, :k])
        return answer

    def select(self, ctx, level, cutoff):
        pairs, centers = ctx
        n = len(pairs)
        q = cp.empty_like(pairs)
        c = cp.empty_like(centers)
        rows = cp.empty_like(centers)
        self.count.fill(0)
        run(
            self.mod,
            "prioritize",
            n,
            n,
            pairs,
            centers,
            *self.model,
            self.ranks[level],
            cutoff,
            self.count,
            rows,
            q,
            c,
        )
        size = int(self.count[0])
        return (q[:size], c[:size]), rows[:size]

    def stream14(self, state, parents, deadline, scan_long):
        """Probe 15 pairing moves after each 14-turn staging."""
        allowed = cp.asarray(ALLOWED)
        for start in range(0, len(parents), 8_000_000):
            block = parents[start : start + 8_000_000]
            for move in G2.tolist():
                if sync() >= deadline:
                    return
                # One of the 21 preserving moves plus the existing
                # 3+2+9 matching probe. Forward each 29-turn endpoint
                # straight to the outer lookup to bound memory use.
                prefix = append_preserving(block, move, allowed)
                self.collect(
                    state,
                    {15: prefix},
                    deadline,
                    first=3,
                    through=29,
                    cutoff=1,
                    scan_long=scan_long,
                )

    def collect(
        self,
        state,
        groups,
        deadline=float("inf"),
        first=0,
        through=27,
        cutoff=256,
        scan_long=None,
        compact=False,
        stream_cutoff=1,
        selector=None,
    ):
        select = self.select if selector is None else selector
        only30 = through == 30
        if only30 and (
            set(groups) != {16}
            or not compact
            or first != 3
            or cutoff != 1
            or scan_long is None
            or len(self.fdepths) < 5
        ):
            raise ValueError(
                "the 30-turn probe needs ranked 16-turn inputs and a streaming callback"
            )
        out = []
        population = 0
        limit = 5_200_000 if through > 27 else 2_400_000
        for d, p in groups.items():
            for start in range(0, len(p), 12600000):
                if sync() >= deadline or population > limit:
                    break
                source = p[start : start + 12600000]
                screened = (
                    compact
                    and d in (15, 16)
                    and cutoff < 256
                    and (first == 0 or only30)
                )
                if screened:
                    ctx, chosen_rows = select(
                        self.compact_staged(state, source, d),
                        2 if only30 else 16 - d,
                        cutoff,
                    )
                    a = source[chosen_rows]
                    a[:, 2] &= 1048575 if d == 16 else 32767
                    full = self.replay_full(state, a, d)
                else:
                    a, full, ctx = self.roots(state, source, d)
                last = min(len(self.fdepths) - 2, through - d - 11)
                chosen, keep = ctx, None
                for level in range(first, last + 1):
                    length = d + level + 11
                    stream = length >= 29
                    if stream and (scan_long is None or cutoff == 256):
                        break
                    if sync() >= deadline:
                        break
                    # Reserve the fourteen-turn lookahead for a small
                    # fraction of inputs. Use the nearest available depth
                    # score there. The 15- and 16-turn parents are filtered
                    # before the low-cost zero- and one-turn probes.
                    if cutoff < 256:
                        if not screened and level == (0 if d >= 15 else 2):
                            chosen, keep = select(ctx, 27 - d - 11, cutoff)
                        if d + level + 11 == 28:
                            # At depth 16 this is just one forward turn.
                            score, threshold = (
                                (1, cutoff) if d == 16 else (2, max(1, cutoff // 9))
                            )
                            chosen, idx = select(chosen, score, threshold)
                            keep = idx if keep is None else keep[idx]
                        if stream and not only30:
                            chosen, idx = select(chosen, 2, stream_cutoff)
                            keep = idx if keep is None else keep[idx]
                    width = self.fdepths[level + 1] - self.fdepths[level]
                    block = min(6000000, (1 << 29) // int(width))
                    for i in range(0, len(chosen[0]), block):
                        if sync() >= deadline or population > limit:
                            break
                        rows, w = self.test(
                            tuple(v[i : i + block] for v in chosen), level
                        )
                        if keep is None:
                            part = self.finish(d, a[i:], full[i:], rows, w)
                        else:
                            part = self.finish(d, a, full, keep[i:][rows], w)
                        if part and stream:
                            # Scan this fixed-length layer before reusing the buffers.
                            scan_long(part[2], part[3][:, :length], deadline)
                        elif part:
                            out.append(part)
                            population += len(part[0])
                del a, full, ctx, chosen, keep
        return self.entries(out)
