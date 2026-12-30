"""Canonical centre coordinates for all outer and wide half turns.

Each axis holds four centres of each opposing colour. Complementing two
of the three masks is a proper rotation. The first two 70-way indices
can therefore be folded to 35, leaving 35 * 35 * 70 cases.
"""

from itertools import combinations

import numpy as np

G2 = np.r_[np.arange(18), 19, 22, 25].astype(np.uint8)
CT = (16 * np.array([0, 3, 2, 5, 1, 4])[:, None] + [5, 6, 10, 9]).ravel()
V = np.array([sum(1 << j for j in w) for w in combinations(range(8), 4)])
R = np.zeros(256, int)
R[V] = np.arange(70)
coords = np.arange(85750)
M = np.array([V[coords % 35], V[coords // 35 % 35], V[coords // 1225]]).T


def num(a, b, c):
    f = a >= 35
    g = b >= 35
    return (
        np.where(f, 69 - a, a)
        + 35 * np.where(g, 69 - b, b)
        + 1225 * np.where(f ^ g, 69 - c, c)
    )


def symmetry_frames(c):
    """All 24 rotations and the corresponding 24 reflected frames."""
    mirror = np.arange(96).reshape(6, 4, 4)[[0, 4, 2, 3, 1, 5], :, ::-1].ravel()
    return np.concatenate([c.frames, c.frames[:, mirror]])


def maps(c):
    sym = symmetry_frames(c)
    # position of stickers when held with this change of axes
    labels = np.empty((48, 36), int)
    for j, p in enumerate(sym):
        for m in range(36):
            q = np.flatnonzero((c.raw[:, p] == p[c.raw[m]]).all(1))
            assert len(q) == 1, (j, m)
            labels[j, m] = q[0]
    key = np.zeros(96, int)
    key[CT] = np.arange(24)
    cen = key[sym[:, CT]]
    D = []
    for perm in cen:
        groups = []
        for s in perm.reshape(3, 8):
            assert np.all(s // 8 == s[0] // 8)
            idx = s[0] // 8
            m = (((M[:, idx, None] >> (s % 8)) & 1) << np.arange(8)).sum(1)
            groups.append(R[m if s[0] % 8 < 4 else 255 - m])
        D.append(num(*groups))
    D = np.stack(D, axis=1)
    return D, sym, labels
