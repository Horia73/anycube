"""Necessary conditions for finishing with a bounded number of wide quarter turns."""

import argparse
import csv
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED, Cube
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


def inspect_word(cube, state, word, cut):
    """Compare the bound after the prefix with the actual physical suffix."""
    if cut < 0:
        raise ValueError("negative cut")
    moves = word.split()
    x = cube.apply(" ".join(moves[:cut]), state)
    counts = [np.bincount(row, minlength=3) for row in (x[CT] % 3).reshape(3, 8)]
    bound = int(distances()[0][code(counts), wing_parity(x)])
    suffix = [cube.names.index(t) for t in moves[cut:]]
    spent = sum(m >= 18 and m % 3 != 1 for m in suffix)
    if spent < bound or (spent - bound) % 2:
        raise ValueError("number of late turns contradicts the relaxation")
    return bound, spent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--rows", type=Path, required=True, help="verified TSV")
    parser.add_argument("--modes", nargs="+", default=["single", "forward", "late"])
    parser.add_argument("--cut", type=int, default=18)
    args = parser.parse_args()
    with args.rows.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    cube = Cube(args.geometry)
    print(
        "mode",
        "cut",
        "solved",
        "pass2",
        "pass3",
        "pass4",
        "max_spent",
        "tight",
        sep="\t",
    )
    for mode in args.modes:
        pairs = []
        for row in rows:
            if row[mode] == "":
                continue
            word = row[mode + "_word"]
            if int(row[mode]) != len(word.split()):
                raise ValueError("wrong solution length")
            state = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
            cube.verify(state, word)
            pairs.append(inspect_word(cube, state, word, args.cut))
        print(
            mode,
            args.cut,
            len(pairs),
            *(sum(b <= k for b, _ in pairs) for k in (2, 3, 4)),
            max((n for _, n in pairs), default=""),
            sum(b == n for b, n in pairs),
            sep="\t",
        )


if __name__ == "__main__":
    main()
