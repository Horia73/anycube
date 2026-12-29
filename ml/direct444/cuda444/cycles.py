"""A priority model for pairing paths with very few wide turns."""

from itertools import combinations, product

import numpy as np


def partitions(n, low=1):
    if not n:
        yield ()
        return
    for k in range(low, n + 1):
        for tail in partitions(n - k, k):
            yield (k,) + tail


def representative(cycles):
    p = np.zeros(24, np.uint8)
    i = 0
    for k in cycles:
        u = np.arange(i, i + k)
        v = np.roll(u, 1) + 12
        p[u] = v
        p[v] = u
        i += k
    return p


def signature(p):
    # p is the matching on the 24 wing locations. Together with
    # the solved matching it forms disjoint alternating cycles.
    first = p[:, :12] % 12
    second = p[:, 12:] % 12
    code = np.zeros(len(p), dtype=np.uint64)
    seen = np.zeros(len(p), dtype=np.int32)
    for i in range(12):
        rows = np.flatnonzero((seen >> i) & 1 == 0)
        prev = np.full(len(rows), i, int)
        nxt = first[rows, i]
        n = 1
        while len(rows):
            done = nxt == i
            code[rows[done]] += np.uint64(13 ** (n - 1))
            rows, prev, nxt = rows[~done], prev[~done], nxt[~done]
            seen[rows] |= 1 << nxt.astype(np.int32)
            a = first[rows, nxt]
            prev, nxt = nxt, np.where(a == prev, second[rows, nxt], a)
            n += 1
    return code


def transition():
    # A wide half turn exchanges two disjoint pairs of wings from
    # four edges. Average the effect over all choices and orientations.
    choices = np.array(list(combinations(range(12), 4)))
    choices = (
        choices[:, None, :] + 12 * np.array(list(product(range(2), repeat=4)))[None]
    )
    choices = choices.reshape(-1, 4)
    choices = choices[:, [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]]].reshape(-1, 4)
    perm = np.broadcast_to(np.arange(24, dtype=np.uint8), (len(choices), 24)).copy()
    row = np.arange(len(perm))[:, None]
    perm[row, choices] = choices[:, [1, 0, 3, 2]]
    groups = list(partitions(12))
    keys = np.array([sum(13 ** (c - 1) for c in g) for g in groups], np.uint64)
    order = np.argsort(keys)
    mat = []
    for g in groups:
        v = representative(g)
        p = perm[row, v[perm]]
        labels = order[np.searchsorted(keys[order], signature(p))]
        mat.append(np.bincount(labels, minlength=len(groups)) / len(perm))
    mat = np.array(mat)
    # size of an orbit under arbitrary relabellings of edges
    from collections import Counter
    from math import factorial

    prior = []
    for g in groups:
        v = 2 ** (12 - len(g)) * factorial(12)
        for size, count in Counter(g).items():
            v //= size**count * factorial(count)
        prior.append(v)
    prior = np.array(prior, dtype=float)
    prior /= sum(prior)
    assert np.allclose(prior @ mat, prior)
    return keys, mat, prior


def hash_table(keys):
    for seed in range(1, 1000):
        a = np.uint64((0x9E3779B97F4A7C15 * seed) & ((1 << 64) - 1))
        h = ((keys * a) >> 52).astype(int)
        if len(set(h)) == len(h):
            lut = np.full(4096, 255, np.uint8)
            lut[h] = np.arange(len(h))
            return a, lut
    raise AssertionError("no signature hash")


def load_ranks(canon, ranking):
    ids, classes = np.unique(canon, return_inverse=True)
    keys = np.array([sum(13 ** (c - 1) for c in g) for g in partitions(12)], np.uint64)
    seed, bins = hash_table(keys)
    with np.load(ranking, allow_pickle=False) as data:
        ranks = data["ranks"]
        if (
            not np.array_equal(data["centers"], ids)
            or ranks.shape != (3, len(ids) * len(keys))
            or ranks.dtype != np.uint8
        ):
            raise ValueError("invalid ranking for these centre classes")
    return seed, bins, classes, ranks
