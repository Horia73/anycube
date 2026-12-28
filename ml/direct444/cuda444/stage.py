"""Enumerate paths that stage opposite centre colours and separate paired wings."""

import time
from pathlib import Path

import cupy as cp
import numpy as np
from cube import ALLOWED, SOLVED
from finish import WINGS

U = np.uint32
CT = (16 * np.array([0, 3, 2, 5, 1, 4])[:, None] + [5, 6, 10, 9]).ravel()
SIZE = 1 << 26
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
            x &= 1023
        for i in reversed(range(k * 6, min(k * 6 + 6, d))):
            z[:, i] = x % 27
            x //= 27
    return z


class Stage:
    def __init__(self, cube):
        self.cube = cube
        self.mod = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17",)
        )
        centers, wings, wing = pieces(cube)
        self.lows = cp.asarray(get_axes(cube, wing))
        self.perm = cp.asarray(maps(centers, True))
        # 3 moves in order, then shorter words of 1 or 2 moves
        two = wings[:, wings].reshape(-1, 24)
        three = two[:, wings].reshape(-1, 24)
        self.wp = cp.asarray(maps(np.concatenate([three, wings, two]), False))
        self.allowed = cp.asarray(ALLOWED.astype(U) @ (U(1) << np.arange(27, dtype=U)))
        self.table = cp.zeros(SIZE, dtype=cp.uint64)
        self.down = cp.zeros(SIZE, dtype=U)
        self.same = cp.zeros(SIZE, dtype=U)
        key = (0xFF0000 << 24) | 255
        start = ((key ^ (key >> 19)) * 0x9E3779B97F4A7C15) >> (64 - 26) & (SIZE - 1)
        self.table[start] = key
        front = cp.array([start], dtype=U)
        for d in range(1, 8):
            count = cp.zeros(1, dtype=U)
            nxt = cp.empty(min(SIZE, len(front) * 27), dtype=U)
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
            )
            n = int(count[0])
            front = nxt[:n]
            if n != [0, 3, 54, 717, 8955, 116301, 1506114, 18693124][d]:
                raise RuntimeError(f"Incorrect number of centre states at depth {d}")
        self.buff = [cp.empty((CAP, 4), U) for i in range(2)]
        self.hits = cp.empty((LIM, 4), U)
        self.pairs = cp.empty((1 << 20, 4), U)

    def joint(self, state, depth=13, verbose=False, chunk=0, total=1):
        # The 14-move pass works on a partition by first move.
        # Each frontier has a fixed capacity. Any excess branches are dropped.
        if depth not in (13, 14) or not 0 <= chunk < total:
            raise ValueError("invalid joint depth or partition")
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
        for i in range(depth - 7):
            # The first level is one warp in ascending move order. Later
            # frontiers use atomics and can arrive in a different order each run.
            if i == 1 and total > 1:
                w = w[len(w) * chunk // total : len(w) * (chunk + 1) // total]
            offline = i < depth - 8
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
                CAP,
                i,
                depth - i - 1,
                int(offline),
            )
            n = int(count[0])
            w = dst[:n]
            if verbose:
                print("start", i + 1, n, sync() - t, flush=True)
        for i in range(depth - 7, depth):
            dst = self.buff[i % 2]
            count = cp.zeros(1, dtype=U)
            nh = cp.zeros(1, dtype=U)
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
                CAP,
                i,
                depth - i,
                nh,
                self.hits,
                LIM,
            )
            n = int(count[0])
            h = int(nh[0])
            w = dst[:n]
            d = i + 1
            if h and (depth == 13 or d == 14):
                cnt = cp.zeros(1, dtype=U)
                off = {0: 0, 1: 19683, 2: 19683 + 27}[d % 3]
                radix = 27 ** min(3, max(d - 9, 0))
                run(
                    self.mod,
                    "pairable",
                    min(h, LIM),
                    min(h, LIM),
                    self.hits,
                    self.wp,
                    begin,
                    self.lows,
                    cnt,
                    self.pairs,
                    d,
                    off,
                    radix,
                )
                out[d] = self.pairs[: int(cnt[0])].get()
            if verbose:
                print("next", d, n, h, len(out.get(d, ())), sync() - t, flush=True)
        return out
