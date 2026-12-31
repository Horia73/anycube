"""Rigorous OBTM word-count bounds and edge-depth certificates on coloured NxN cubes."""

import argparse
import csv
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

import numpy as np

SIZES = (4, 5, 6, 7, 8, 9, 10, 12, 15, 20)
BENCH = Path(__file__).resolve().parents[2] / "bench"
# URFDLB, in standard sticker order. Each tuple is normal, right, down.
FACES = np.array(
    [
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
        [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
        [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
        [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
    ]
)


def positions(n):
    if n < 2:
        raise ValueError("cube must have at least two layers")
    f = factorial
    corners = f(8) * 3**7
    core = corners * f(12) * 2**10 if n % 2 else corners // 24
    return core * f(24) ** ((n - 2) // 2) * (f(24) // 24**6) ** ((n - 2) ** 2 // 4)


class Geometry:
    def __init__(self, n):
        if not 2 <= n <= 26:
            raise ValueError("expected size from 2 to 26")
        self.n = n
        # The sticker protrudes one unit beyond its cubie on the normal.
        row, col = np.indices((n, n)).reshape(2, -1) * 2 - (n - 1)
        self.xyz = np.vstack(
            [
                n * normal + row[:, None] * down + col[:, None] * right
                for normal, right, down in FACES
            ]
        )
        self.index = {tuple(p): i for i, p in enumerate(self.xyz)}
        self.solved = np.repeat(np.arange(6, dtype=np.uint8), n * n)
        self.turns = {}
        self.widths = [w for k in range(1, (n + 1) // 2) for w in (k, n - k)]
        if n % 2 == 0:
            self.widths.append(n // 2)
        self.generators = np.array(
            [
                self.turn(axis, w, p)
                for w in self.widths
                for axis in range(3)
                for p in (1, 2, 3)
            ]
        )

    def turn(self, face, width, power):
        key = face, width, power
        if key in self.turns:
            return self.turns[key]
        axis = FACES[face, 0]
        dest = self.xyz.copy()
        inside = dest @ axis > self.n - 1 - 2 * width
        v = dest[inside]
        for _ in range(power):
            v = (v @ axis)[:, None] * axis - np.cross(axis, v)
        dest[inside] = v
        self.turns[key] = np.argsort([self.index[tuple(p)] for p in dest])
        return self.turns[key]

    def effect(self, word):
        p = np.arange(len(self.solved))
        for letter in word:
            p = p[self.generators[letter]]
        return p


def bad_pair(a, b):
    return a // 3 % 3 == b // 3 % 3 and a // 3 >= b // 3


def discover(g, depth=5):
    """Optional one-time discovery of shortlex certificates for size four."""
    if g.n != 4:
        raise ValueError("use four layers for rule discovery")
    moves = [
        bytes(np.argsort(p).astype("uint8")) + bytes(range(96, 256))
        for p in g.generators
    ]
    symbols = [bytes([m]) for m in range(27)]
    nexts = [[m for m in range(27) if not bad_pair(a, m)] for a in range(27)] + [
        range(27)
    ]
    seen = {bytes(range(96)): b""}
    rules = {}

    def visit(prefix, perm, left, last):
        if not left:
            if perm in seen:
                rules[prefix] = seen[perm]
            else:
                seen[perm] = prefix
            return
        for m in nexts[last]:
            w = prefix + symbols[m]
            if not any(w[i:] in rules for i in range(len(w) - 2)):
                visit(w, perm.translate(moves[m]), left - 1, m)

    for d in range(1, depth + 1):
        visit(b"", bytes(range(96)), d, 27)
    return rules


def lifted(g, certificates):
    """Only keep substitutions verified on every labelled sticker at this size."""
    n = g.n
    letters = range(9 * (n - 1))
    rules = {bytes((i, j)) for i in letters for j in letters if bad_pair(i, j)}

    def add(a, b):
        if (len(a), a) <= (len(b), b) or not np.array_equal(g.effect(a), g.effect(b)):
            raise ValueError(f"invalid rewrite on {n} layers: {a.hex()} -> {b.hex()}")
        rules.add(a)

    for k in range((n - 1) // 2):
        remap = bytes(
            [18 * k + j for j in range(18)] + [9 * (n - 2) + j for j in range(9)]
        ) + bytes(range(27, 256))
        for u, v in certificates.items():
            if n % 2 and max(u + v) >= 18:
                continue
            add(u.translate(remap), v.translate(remap))
    # Extra half-turn rules involving different widths on two axes.
    blocks = [18 * k + 3 * axis + 1 for k in range((n - 1) // 2) for axis in range(3)]
    for a in blocks:
        for b in blocks:
            if a // 3 % 3 == b // 3 % 3 or a // 18 == b // 18:
                continue
            if a > b:
                add(bytes([a, a + 9, b, b + 9]), bytes([b, b + 9, a, a + 9]))
            for bit in (0, 9):
                add(
                    bytes([a + 9, b, b + 9, a + bit]), bytes([a, b, b + 9, a + 9 - bit])
                )
    # No rule ending at a given step may be a suffix of a second one.
    return {
        w
        for w in rules
        if not any(
            w[i:j] in rules
            for i in range(len(w) - 1)
            for j in range(i + 2, len(w) + 1)
            if i or j < len(w)
        )
    }


def recurrence(rules):
    """Counts ending in each proper prefix, including overlapping suffixes."""
    prefixes = sorted({b""} | {w[:j] for w in rules for j in range(1, len(w))})
    ids = {w: i for i, w in enumerate(prefixes)}
    remove = [[] for _ in prefixes]
    for w in rules:
        for k in range(1, len(w)):
            if (i := ids.get(w[k:])) is not None:
                remove[i].append(ids[w[:-1]])
    return [(ids[p[:-1]], remove[i]) for i, p in enumerate(prefixes)], [
        ids[p] for p in prefixes if len(p) == 1
    ]


def surviving(rules):
    rec, letters = recurrence(rules)
    dp = [1] + [0] * (len(rec) - 1)
    while True:
        yield dp[0]
        new = [
            dp[parent] - sum(dp[j] for j in subtract) if subtract else dp[parent]
            for parent, subtract in rec
        ]
        new[0] = sum(new[i] for i in letters)
        dp = new


def runs(n):
    words = [1]
    yield 1
    while True:
        d = len(words)
        words.append(
            sum(
                words[d - j] * (3 if j == d else 2) * comb(n - 1, j) * 3**j
                for j in range(1, min(d, n - 1) + 1)
            )
        )
        yield words[-1]


def raw(n):
    count = 1
    while True:
        yield count
        count *= 18 * (n // 2)


def bounds(words, population):
    remaining = population
    tails = []
    for count in words:
        if count < 0:
            raise ValueError("negative word count")
        remaining -= count
        if remaining <= 0:
            break
        tails.append(remaining)
    return Fraction(sum(tails), population), tails


def decimal(value, places=6):
    units = 10**places
    i = int(value * units)
    return f"{i // units}.{i % units:0{places}d}"


def summary(n, certificates):
    p = positions(n)
    g = Geometry(n)
    rules = lifted(g, certificates)
    floor, tails = bounds(surviving(rules), p)
    axis, _ = bounds(runs(n), p)
    naive, _ = bounds(raw(n), p)
    if not floor >= axis >= naive:
        raise ValueError("inconsistent word counts")
    row = {
        "n": n,
        "positions": p,
        "letters": len(g.generators),
        "rules": len(rules),
        "raw": decimal(naive),
        "parallel": decimal(axis),
        "verified": decimal(floor),
    }
    row.update(
        {
            f"q{a:02d}": sum(100 * t > (100 - a) * p for t in tails)
            for a in (1, 5, 10, 25, 50, 75, 90, 95, 99)
        }
    )
    row.update(
        d=len(tails),
        at_least_d=decimal(Fraction(100 * tails[-1], p)),
        at_least_prev=decimal(Fraction(100 * tails[-2], p)),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discover", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rules", type=Path, default=BENCH / "obtm-shortlex.tsv")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    if args.discover:
        with args.out.open("w") as out:
            for a, b in sorted(discover(Geometry(4)).items()):
                print(a.hex(), b.hex(), sep="\t", file=out)
        return
    with args.rules.open() as f:
        rules = {
            bytes.fromhex(u): bytes.fromhex(v) for u, v in csv.reader(f, delimiter="\t")
        }
    with args.out.open("w") as f:
        for i, n in enumerate(args.sizes):
            row = summary(n, rules)
            if i == 0:
                writer = csv.DictWriter(
                    f, fieldnames=row, delimiter="\t", lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                n, row["verified"], row["q50"], row["d"], row["at_least_d"], flush=True
            )


if __name__ == "__main__":
    main()
