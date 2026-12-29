"""Enumerate paths that stage opposite centre colours and separate paired wings."""

import time
from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, SOLVED
from finish import WINGS

from cuda444.late import BITS, tail_index

U = np.uint32
CT = (16 * np.array([0, 3, 2, 5, 1, 4])[:, None] + [5, 6, 10, 9]).ravel()
CAP = 122_000_000
LIM = 90_000_000


def run(mod, name, n, *args):
    if n:
        mod.get_function(name)(
            ((n + 127) // 128,),
            (128,),
            tuple(U(v) if type(v) is int else v for v in args),
        )


def sync():
    cp.cuda.get_current_stream().synchronize()
    return time.perf_counter()


def maps(src, invert):
    # m x 24 array. Turn a 24-bit set into the three byte maps for each move.
    if invert:
        src = np.argsort(src, axis=1)
    bits = U(1) << src.astype(U)
    take = np.arange(256)[:, None] >> np.arange(8) & 1
    out = np.empty((len(src), 3, 256), dtype=U)
    for k in range(3):
        out[:, k] = bits[:, 8 * k : 8 * k + 8] @ take.astype(U).T
    return out


def pieces(cube):
    ct = np.zeros(96, int)
    ct[CT] = np.arange(24)
    wing = np.zeros(96, int)
    wing[WINGS.T] = np.arange(24)
    centers = ct[cube.raw[:27, CT]]
    wings = wing[cube.raw[:27, WINGS[:, 0]]]
    assert np.all(wings == wing[cube.raw[:27, WINGS[:, 1]]])
    return centers, wings, wing


def get_axes(cube, wing):
    axes = []
    for f in range(3):
        i = next(
            i for i, c in enumerate(cube.colors) if c[1] == f and (c[:3] < 3).all()
        )
        low = wing[cube.frames[i, WINGS[:12, 0]]]
        axes.append(sum(1 << int(j) for j in low))
    return np.array(axes, dtype=U)


def edges(state):
    a = SOLVED[WINGS]
    k = a[:, 0] * 6 + a[:, 1]
    lookup = np.full(36, 255, dtype=U)
    lookup[k] = np.arange(24)
    return lookup[6 * state[..., WINGS[:, 0]] + state[..., WINGS[:, 1]]]


def parity(ep):
    return (
        int(((ep[:, None] > ep[None, :]) & np.triu(np.ones((24, 24), bool))).sum()) % 2
    )


def decode(w, d):
    z = np.empty((len(w), d), np.uint8)
    for k in range((d + 5) // 6):
        x = w[:, k].copy()
        if k == 2:
            x &= 1048575 if d == 16 else 32767 if d == 15 else 1023
        for i in reversed(range(k * 6, min(k * 6 + 6, d))):
            z[:, i] = x % 27
            x //= 27
    return z


class Stage:
    def __init__(self, cube, bits=26, cap=CAP, limit=LIM):
        if bits not in (26, 29):
            raise ValueError("use 26 bits for depth seven or 29 for depth eight")
        self.cap = cap
        self.limit = limit
        self.radius = 8 if bits > 26 else 7
        size = 1 << bits
        self.cube = cube
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", f"-DSTAGE_BITS={bits}"),
        )
        centers, wings, wing = pieces(cube)
        self.lows = cp.asarray(get_axes(cube, wing))
        self.perm = cp.asarray(maps(centers, True))
        # 3 moves in order, then shorter words of 1 or 2 moves
        two = wings[:, wings].reshape(-1, 24)
        three = two[:, wings].reshape(-1, 24)
        self.wp = cp.asarray(maps(np.concatenate([three, wings, two]), False))
        self.images = cp.empty(19683 * 3 * 28 if self.radius == 8 else 1, dtype=U)
        if self.radius == 8:
            run(
                self.mod,
                "low_images",
                len(self.images),
                self.wp,
                self.lows,
                self.images,
            )
        self.allowed = cp.asarray(ALLOWED.astype(U) @ (U(1) << np.arange(27, dtype=U)))
        self.table = cp.zeros(size, dtype=cp.uint64)
        self.down = cp.zeros(size, dtype=U)
        self.same = cp.zeros(size, dtype=U)
        key = (0xFF0000 << 24) | 255
        start = ((key ^ (key >> 19)) * 0x9E3779B97F4A7C15) >> (64 - bits) & (size - 1)
        self.table[start] = key
        # Bit 0/1 marks whether an even/odd number of wide quarter turns
        # can stage this partition along a shortest centre path.
        self.par = cp.zeros(size, dtype=U)
        self.par[start] = 1
        front = cp.array([start], dtype=U)
        for d in range(1, self.radius + 1):
            count = cp.zeros(1, dtype=U)
            nxt = cp.empty(min(size, len(front) * 27) if d < 8 else 1, dtype=U)
            run(
                self.mod,
                "expand",
                len(front) * 27,
                len(front),
                front,
                nxt,
                count,
                self.perm,
                self.table,
                self.down,
                self.same,
                d,
                self.par,
            )
            n = int(count[0])
            front = nxt[:n]
            if n != [0, 3, 54, 717, 8955, 116301, 1506114, 18693124, 195489242][d]:
                raise RuntimeError(f"Incorrect number of centre states at depth {d}")
        self.buff = [cp.empty((cap, 4), U) for i in range(2)]
        self.hits = cp.empty((limit, 4), U)
        self.pairs = cp.empty((1 << 20, 4), U)
        self.late = None

    def prepare_late(self):
        self.late = tuple(cp.asarray(x) for x in tail_index(self.cube))

    def joint(
        self,
        state,
        depth=13,
        verbose=False,
        chunk=0,
        total=1,
        gpu=False,
        lower=None,
        split=False,
    ):
        if split and (depth not in (15, 16) or not gpu):
            raise ValueError("split output requires depth 15 or 16 and GPU arrays")
        # For 16 turns, subdivide each first move into 21 ranges over
        # its legal successors. Some ranges may be empty.
        # Each frontier has a fixed capacity. Any excess branches are dropped.
        if depth not in (13, 14, 15, 16) or not 0 <= chunk < total:
            raise ValueError("invalid joint depth or partition")
        if depth == 15 and self.radius < 8:
            raise ValueError("depth 15 needs a radius-eight table")
        if depth == 16 and (total != 567 or self.radius < 8):
            raise ValueError("depth 16 needs 567 partitions and a radius-eight table")
        out = {}
        t = sync()
        ep = edges(state)
        a = state[CT] % 3
        x, y = [int((U(1) << np.flatnonzero(a == k)).sum()) for k in range(2)]
        begin = cp.asarray(maps(ep[None, :], False))
        w = cp.array(
            [
                [
                    0,
                    0,
                    (y >> 8 << 16) + (31 << 10) + (parity(ep) << 15),
                    x + ((y & 255) << 24),
                ]
            ],
            dtype=U,
        )
        for i in range(depth - self.radius):
            # The first level is one warp in ascending move order. Later
            # frontiers use atomics and can arrive in a different order each run.
            if i == 1 and depth == 16:
                w = w[chunk // 21 : chunk // 21 + 1]
            elif i == 2 and depth == 16:
                w = w[len(w) * (chunk % 21) // 21 : len(w) * (chunk % 21 + 1) // 21]
            elif i == 1 and total > 1:
                w = w[len(w) * chunk // total : len(w) * (chunk + 1) // total]
            offline = i < depth - self.radius - 1
            dst = self.buff[i % 2]
            count = cp.zeros(1, dtype=U)
            run(
                self.mod,
                "init",
                len(w) * 27,
                len(w),
                w,
                self.perm,
                self.table,
                count,
                dst,
                self.cap,
                i,
                depth - i - 1,
                int(offline),
                self.par,
            )
            n = int(count[0])
            w = dst[:n]
            if verbose:
                print("start", i + 1, n, sync() - t, flush=True)
        for i in range(depth - self.radius, depth):
            dst = self.buff[i % 2]
            count = cp.zeros(1, dtype=U)
            nh = cp.zeros(1, dtype=U)
            if split and depth == 16 and i == 12:
                if self.late is None:
                    self.prepare_late()
                run(
                    self.mod,
                    "late",
                    len(w),
                    len(w),
                    w,
                    self.table,
                    self.allowed,
                    *self.late,
                    BITS,
                    nh,
                    self.hits,
                    self.limit,
                )
                return {16: self.hits[: min(int(nh[0]), self.limit)]}
            run(
                self.mod,
                "advance",
                len(w),
                len(w),
                w,
                self.perm,
                self.table,
                self.down,
                self.same,
                self.allowed,
                count,
                dst,
                self.cap,
                i,
                depth - i,
                nh,
                self.hits,
                self.limit,
                self.par,
                int(split),
            )
            n = int(count[0])
            h = int(nh[0])
            w = dst[:n]
            d = i + 1
            if split:
                if d >= depth - 1:
                    # The last depth borrows the hit buffer until the next call.
                    paths = self.hits[: min(h, self.limit)]
                    out[d] = paths if d == depth else paths.copy()
                continue
            if h and d >= (
                lower if lower is not None else (6 if depth == 13 else depth)
            ):
                cnt = cp.zeros(1, dtype=U)
                off = {0: 0, 1: 19683, 2: 19683 + 27}[d % 3]
                radix = 27 ** min(3, max(d - 9, 0))
                run(
                    self.mod,
                    "pairable",
                    min(h, self.limit),
                    min(h, self.limit),
                    self.hits,
                    self.wp,
                    begin,
                    self.lows,
                    cnt,
                    self.pairs,
                    d,
                    off,
                    radix,
                    self.images,
                )
                out[d] = (
                    self.pairs[: int(cnt[0])].copy()
                    if gpu
                    else self.pairs[: int(cnt[0])].get()
                )
            if verbose:
                print("next", d, n, h, len(out.get(d, ())), sync() - t, flush=True)
        return out
