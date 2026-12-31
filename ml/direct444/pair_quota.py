"""Necessary conditions for finishing with a bounded number of wide quarter turns."""

from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod

import numpy as np
import torch
from cube import SOLVED
from cuda444.g2geom import CT
from finish import WINGS

Q = (np.arange(27) >= 18) & (np.arange(27) % 3 != 1)


def wing_parity(state):
    solved = SOLVED[WINGS]
    ids = np.full(36, -1)
    ids[6 * solved[:, 0] + solved[:, 1]] = np.arange(24)
    p = ids[6 * state[WINGS[:, 0]] + state[WINGS[:, 1]]]
    if not np.array_equal(np.sort(p), np.arange(24)):
        raise ValueError("invalid wing permutation")
    return int(np.triu(p[:, None] > p[None, :], 1).sum()) % 2


def code(m):
    # The other five cells follow from the row and column sums of eight.
    return m[0][0] * 729 + m[0][1] * 81 + m[1][0] * 9 + m[1][1]


@lru_cache(maxsize=1)
def distances():
    """Relax geometry by exchanging any four centres on each of two axes."""
    groups = [t for t in product(range(5), repeat=3) if sum(t) == 4]

    @lru_cache(None)
    def choices(row):
        return [u for u in groups if all(a <= b for a, b in zip(u, row))]

    dist = np.full((6561, 2), 255, np.uint8)
    queue: deque[tuple[tuple[tuple[int, ...], ...], int]] = deque()
    for p in permutations(range(3)):
        m = tuple(tuple(8 * int(i == j) for j in range(3)) for i in p)
        queue.append((m, 0))
        dist[code(m), 0] = 0
    mass: Counter[int] = Counter()
    while queue:
        m, parity = queue.popleft()
        d = int(dist[code(m), parity])
        mass[d] += prod(factorial(8) // prod(factorial(x) for x in row) for row in m)
        for i, j in combinations(range(3), 2):
            for u, v in product(choices(m[i]), choices(m[j])):
                a = list(m)
                a[i] = tuple(x - y + z for x, y, z in zip(m[i], u, v))
                a[j] = tuple(x - y + z for x, y, z in zip(m[j], v, u))
                idx = code(a)
                if dist[idx, 1 - parity] == 255:
                    dist[idx, 1 - parity] = d + 1
                    queue.append((tuple(a), 1 - parity))
    if sum(mass.values()) != 2 * factorial(24) // factorial(8) ** 3:
        raise RuntimeError("incomplete relaxation")
    return dist, mass


class Quota:
    def __init__(self, cube, device):
        self.table = torch.tensor(distances()[0].astype(np.int64), device=device)
        self.q = torch.tensor(Q, device=device, dtype=torch.long)
        # Half turns and outer turns can permute axes under DBL anchoring.
        # Neither the distance nor the parity depends on the order of axes.
        # The two signs of a wide turn exchange the same centre subsets.
        self.indices = torch.tensor(
            np.vstack((CT, cube.raw[18:27:3, CT]))[:, :16].ravel(),
            device=device,
            dtype=torch.long,
        )
        self.group = torch.tensor(np.where(Q, np.arange(27) // 3 - 5, 0), device=device)
        self.cost = torch.tensor([0, 1, 1, 1], device=device)

    def needs(self, x, parity):
        a = (x.index_select(1, self.indices) % 3).view(-1, 4, 2, 8)
        pair = (a == 0).sum(3) * 9 + (a == 1).sum(3)
        key = pair[:, :, 0] * 81 + pair[:, :, 1]
        return self.table[key, parity[:, None] ^ self.cost]

    def mask(self, x, parity, remaining, free):
        # At the boundary, test all possible children before narrowing the beam.
        needs = self.needs(x, parity)
        ok = (
            needs <= remaining[:, None]
            if free
            else needs + self.cost <= remaining[:, None]
        )
        return ok.index_select(1, self.group)
