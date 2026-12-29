"""Pair canonical halves of paths that leave and regain centre staging.

An opposite-colour class occupies eight centre slots. A valid return
preserves the three classes as sets and has even wing permutation parity.
Partway through the path there is no restriction on the classes.
"""

import numpy as np
from cube import ALLOWED, INVERSE

from cuda444.g2geom import CT

AXES = np.repeat(np.arange(3, dtype=np.uint8), 8)
POWERS = 3 ** np.arange(24, dtype=np.int64)
WIDE_QUARTER = np.array([18, 20, 21, 23, 24, 26], np.uint8)


def center_moves(cube):
    positions = np.zeros(96, np.uint8)
    positions[CT] = np.arange(24)
    return positions[cube.raw[:27, CT]]


def signatures(moves, words):
    """Collision-free base-three key, parity bit and one bit for a new path."""
    a = np.broadcast_to(AXES, (len(words), 24))
    for m in words.T:
        a = np.take_along_axis(a, moves[m], axis=1)
    n = np.isin(words, WIDE_QUARTER).sum(1)
    return (a @ POWERS) * 4 + 2 * (n & 1) + (n > 0)


def leading(moves):
    """Sort every four-turn start by its intermediate position."""
    seq = np.arange(27, dtype=np.uint8)[:, None]
    for _ in range(3):
        i, m = np.where(ALLOWED[seq[:, -1]])
        seq = np.column_stack((seq[i], m.astype(np.uint8)))
    keys = signatures(moves, seq)
    order = keys.argsort(kind="stable")
    return seq[order], keys[order]


def trailing(moves, keys, depth=5):
    """Yield the right words and their compatible ranges in the left table.

    The first four and last one to five moves are in physical order.
    Match their axes and parity at the join. Where the right word uses
    only preserving turns, require the left to have a wide quarter turn.
    The boundary ordering check runs on the device.
    """
    if not 1 <= depth <= 5:
        raise ValueError("the right half must have one to five moves")
    seq = np.arange(18, 27, dtype=np.uint8)[:, None]
    for d in range(1, depth + 1):
        for start in range(0, len(seq), 262144):
            tail = seq[start : start + 262144]
            key = signatures(moves, INVERSE[tail[:, ::-1]])
            lo = np.searchsorted(keys, key ^ 1)
            hi = np.searchsorted(keys, (key | 1) + 1)
            use = hi > lo
            if use.any():
                yield tail[use], lo[use], hi[use]
        if d < depth:
            m, i = np.where(ALLOWED[:27, seq[:, 0]])
            seq = np.column_stack((m.astype(np.uint8), seq[i]))


def count_paths(cube, depth=5):
    """Count legal joins without forming their cartesian products."""
    moves = center_moves(cube)
    left, keys = leading(moves)
    cumulative = np.zeros((len(left) + 1, 27), np.uint32)
    np.cumsum(ALLOWED[left[:, -1]], axis=0, out=cumulative[1:])
    totals = [0] * depth
    for right, lo, hi in trailing(moves, keys, depth):
        n = cumulative[hi, right[:, 0]] - cumulative[lo, right[:, 0]]
        totals[right.shape[1] - 1] += int(n.sum())
    return totals
