"""Centre paths ending in a wide quarter turn on a new axis."""

import numpy as np
from cube import ALLOWED, INVERSE

from cuda444.g2geom import CT

BITS = 17
MULT = 0x9E3779B97F4A7C15


def late_partitions(index, count):
    """Cover 27 first moves and 21 subdivisions with no repeated jobs."""
    if not 0 <= index < count:
        raise ValueError("invalid late worker index")
    # 239 is coprime to 567. Spread consecutive jobs over first moves.
    for i in range(index, 567, count):
        yield (239 * i + 71) % 567


def append_preserving(parents, move, allowed):
    """Append one legal pairing move to each packed depth-14 prefix."""
    # The first twelve moves live in x and y. The low ten bits of z
    # encode moves 13 and 14 in base 27. Ignore the metadata above them.
    last = (parents[:, 2] & 1023) % 27
    rows = parents[allowed[last, move]]
    rows[:, 2] = (rows[:, 2] & 1023) * 27 + move
    return rows


def paths():
    # If move 15 commutes with the final quarter turn, moving the
    # latter to position 15 lets the earlier search cover the path.
    seq = np.array([18, 20, 21, 23, 24, 26], np.uint8)[:, None]
    for i in range(3):
        left, right = np.where(ALLOWED[:27, seq[:, 0]])
        if i == 0:
            keep = left // 3 % 3 != seq[right, 0] // 3 % 3
            left, right = left[keep], right[keep]
        seq = np.column_stack((left.astype(np.uint8), seq[right]))
    return seq


def key(x, y, odd):
    z = 0xFFFFFF ^ x ^ y
    lo = np.minimum(np.minimum(x, y), z)
    hi = np.maximum(np.maximum(x, y), z)
    return lo | (hi << 24) | (odd << 48)


def tail_index(cube):
    """Group four-turn suffixes by centre partition and wing parity."""
    p = paths()
    pos = np.zeros(96, int)
    pos[CT] = np.arange(24)
    perm = pos[cube.raw[:27, CT]]
    a = np.broadcast_to(np.arange(24, dtype=np.uint8) // 8, (len(p), 24))
    for m in INVERSE[p[:, ::-1]].T:
        a = np.take_along_axis(a, perm[m], axis=1)
    bits = 1 << np.arange(24)
    odd = ((p >= 18) & (p % 3 != 1)).sum(1) & 1
    keys = key((a == 0) @ bits, (a == 1) @ bits, odd)
    order = np.argsort(keys)
    labels, starts = np.unique(keys[order], return_index=True)
    words = p @ (27 ** np.arange(3, -1, -1))
    # High bits give the first move for the prefix boundary test.
    codes = (words | (p[:, 0].astype(int) << 20))[order].astype(np.uint32)
    slots = np.zeros((1 << BITS, 2), np.uint64)
    if len(labels) >= len(slots):
        raise OverflowError("late suffix table full")
    for value, start, end in zip(labels, starts, [*starts[1:], len(p)]):
        i = (int(value) * MULT & ((1 << 64) - 1)) >> (64 - BITS)
        while slots[i, 0]:
            i = (i + 1) % len(slots)
        slots[i] = value, int(start) | (int(end) << 32)
    return slots, codes


def extended_partitions(index, count, quarter):
    """Enumerate canonical leading moves and nonempty 16-turn partitions.

    Count valid completions first, then unrank a permutation of the job IDs.
    The number of jobs can exceed a trillion, so never materialize them.
    """
    from math import gcd

    if not 0 <= index < count or not 17 <= quarter <= 25:
        raise ValueError("invalid extended partition")
    extra = quarter - 16
    chunks = []
    for m in range(27):
        n = int(ALLOWED[m].sum())
        chunks.append([j for j in range(21) if n * j // 21 < n * (j + 1) // 21])
    weights = np.array([len(v) for v in chunks], np.int64)
    tables = []
    for _ in range(extra + 1):
        table = (ALLOWED * weights).cumsum(axis=1)
        tables.append(table)
        weights = table[:27, -1]
    total = int(tables[-1][27, -1])
    stride = int(total * 0.6180339887498949)
    while gcd(stride, total) != 1:
        stride += 1
    for i in range(index, total, count):
        rank = (i * stride + 71) % total
        last = 27
        moves = []
        for table in reversed(tables):
            row = table[last]
            last = int(row.searchsorted(rank, side="right"))
            if last:
                rank -= int(row[last - 1])
            moves.append(last)
        yield tuple(moves[:-1]), last * 21 + chunks[last][rank]
