"""Check the shortest-word counts and refusal to certify incomplete scans."""

import unittest
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import numpy as np
from cube import ANCHOR, Cube
from cuda444.bound import exclude
from distance import (
    counts,
    estimates,
    generators,
    local_rules,
    phases,
    positions,
    restricted,
)
from meet_bound import axis_words, minimum_classes, positions5
from test_cube import GEOMETRY


class DistanceTest(unittest.TestCase):
    def test_exact_short_counts(self):
        c = Cube(GEOMETRY)
        for size, expected in [
            (4, [1, 27, 567, 11742, 243152]),
            (3, [1, 18, 243, 3240, 43239]),
        ]:
            moves = generators(c, size)
            self.assertEqual(counts(local_rules(moves, 4), len(moves), 4), expected)

    def test_normalization_preserves_cutoffs(self):
        c = Cube(GEOMETRY)
        moves = {p.tobytes(): i for i, p in enumerate(c.perm)}

        def category(m):
            return 0 if m < 18 else 1 if m % 3 == 1 else 2

        for frame in c.frames:
            for i, move in enumerate(c.raw):
                q = frame[move]
                fixed = (q[c.frames[:, ANCHOR]] == ANCHOR).all(1)
                self.assertEqual(fixed.sum(), 1)
                j = moves[q[c.frames[fixed.argmax()]].tobytes()]
                self.assertEqual(category(i), category(j))

    def test_axes_only(self):
        m = generators(Cube(GEOMETRY), 4)
        w = counts(local_rules(m, 2), 27, 36)
        self.assertEqual(w[:4], [1, 27, 567, 11745])
        for i in range(4, len(w)):
            self.assertEqual(w[i], 18 * w[i - 1] + 54 * w[i - 2] + 54 * w[i - 3])
        self.assertEqual(positions(3), 43252003274489856000)
        bounds = list(estimates(w, positions(4)))
        self.assertAlmostEqual(float(bounds[-1][4]), 34.88560284091971)
        self.assertEqual(bounds[34][3], Fraction(sum(w[:35]), positions(4)))
        self.assertAlmostEqual(sum(x[5] for x in bounds), 1)

    def test_run_counts_and_table_coverage(self):
        for blocks in (3, 4):
            # Independently forbid all out-of-order pairs on the same axis.
            n = 9 * blocks
            rules = {
                bytes([i, j])
                for i in range(n)
                for j in range(n)
                if i // 3 % 3 == j // 3 % 3 and i // 3 >= j // 3
            }
            self.assertEqual(axis_words(blocks, 52), counts(rules, n, 52))
        w = axis_words(4, 52)
        self.assertEqual(w[:4], [1, 36, 1026, 28836])
        bounds = list(estimates(w, positions5()))
        self.assertLess(bounds[51][3], Fraction(3781, 10000))
        self.assertGreater(bounds[52][4], Fraction(51608, 1000))
        self.assertLess(bounds[52][4], Fraction(51609, 1000))
        prefix = 667_113_302_670_733_318_659_212
        target = Fraction(9, 10)
        num = minimum_classes(prefix, target)
        self.assertLess((num - 1) * 48 * prefix, positions(4) * target)
        self.assertGreaterEqual(num * 48 * prefix, positions(4) * target)

    def test_overlap(self):
        rules = {bytes([0, 1, 0]), bytes([1, 1]), bytes([1, 0, 0, 1])}
        for size, n in enumerate(counts(rules, 2, 9)):
            self.assertEqual(
                n,
                sum(
                    not any(b in bytes(seq) for b in rules)
                    for seq in product((0, 1), repeat=size)
                ),
            )

    def test_move_cutoffs_cover_all_endpoints(self):
        c = Cube(GEOMETRY)
        machines = phases(c, 4)
        for q, w in [(0, 0), (0, 3), (1, 2), (2, 3), (3, 3), (3, 4), (4, 4)]:
            words = restricted(machines, q, w, 4)
            cur = np.arange(96, dtype=np.uint8)[None]
            seen = [cur]
            for k in range(1, 5):
                allowed = [
                    m for m in range(27) if m < 18 or k <= q or (k <= w and m % 3 == 1)
                ]
                cur = cur[:, c.perm[allowed]].reshape(-1, 96)
                seen.append(cur)
            actual = len(np.unique(np.concatenate(seen).view("V96")))
            self.assertGreaterEqual(sum(words), actual)
            if q == w == 4:
                self.assertEqual(sum(words), actual)
        with self.assertRaises(ValueError):
            restricted(machines, 8, 6, 12)

    def test_incomplete_or_positive(self):
        r = SimpleNamespace(paths=[[0], [0, 1]], max_scan=1, count=[0], out=[0])
        r.solve = lambda roots, d, limit: [([], 1, 0)]
        self.assertEqual(exclude(r, [0], 0), 1)
        with self.assertRaises(RuntimeError):
            exclude(r, [0], 1)
        r.count = [2]
        with self.assertRaises(OverflowError):
            exclude(r, [0], 0)
        r.solve = lambda *args: [([1], 1, 0)]
        self.assertIsNone(exclude(r, [0], 0))
