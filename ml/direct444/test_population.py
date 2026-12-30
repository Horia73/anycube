import unittest
from itertools import product

import numpy as np
from cube import Cube
from distance import counts, estimates, local_rules, phases, positions, restricted
from late_budget import quota_counts
from mean_bound import replay, upper_millimoves
from test_cube import GEOMETRY


class PopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)

    def test_rounding_and_coverage(self):
        self.assertEqual(upper_millimoves([39, 39]), 53400)
        # 55 - sqrt(17 * 15 / 100) = 53.403128...
        self.assertEqual(upper_millimoves([38, 40]), 53404)
        self.assertEqual(upper_millimoves([38, 59]), 55000)
        for data in ([], [-1]):
            with self.assertRaises(ValueError):
                upper_millimoves(data)
        # Exact failure probability for a toy two-point distribution.
        for n in range(1, 10):
            failures = sum(
                upper_millimoves(list(xs), cap=2) < 1000
                for xs in product([0, 2], repeat=n)
            )
            self.assertLessEqual(100 * failures, 2**n)

    def test_independent_replay(self):
        state = self.cube.apply("Dw R")
        faces = "".join("URFDLB"[i] for i in state)
        row = {"case": "1", "facelets": faces, "moves": "2", "solution": "R' Dw'"}
        self.assertEqual(replay(self.cube, [row], 1), [2])
        for change in (
            {"case": 2},
            {"moves": 1},
            {"solution": "R' Dw"},
            {"facelets": faces[:-1]},
        ):
            with self.assertRaises(ValueError):
                replay(self.cube, [dict(row, **change)], 1)
        with self.assertRaises(ValueError):
            replay(self.cube, [row], 2)

    def test_quota_extremes(self):
        c = self.cube
        full = counts(local_rules(c.perm, 2), 27, 42)
        self.assertEqual(quota_counts(c, 17, 25, 42), full)
        self.assertEqual(
            quota_counts(c, 17, 0, 42), restricted(phases(c, 2), 17, 42, 42)
        )
        small = quota_counts(c, 17, 2, 42)
        large = quota_counts(c, 17, 3, 42)
        self.assertTrue(all(x <= y <= z for x, y, z in zip(small, large, full)))
        lower = list(estimates(small, positions(4)))[-1][4]
        self.assertGreater(lower, 35.526)
        self.assertLess(lower, 35.527)

    def test_quotas_cover_short_permutations(self):
        # Exhaustive unpruned walks with the budget applied in physical order.
        c = self.cube
        for cut, quota in [(0, 1), (1, 1), (2, 0), (2, 1)]:
            cur = np.arange(96, dtype=np.uint8)[None]
            spent = np.zeros(1, dtype=int)
            seen = [cur]
            for d in range(1, 5):
                m = np.arange(27)
                costs = spent[:, None] + ((d > cut) & (m >= 18) & (m % 3 != 1))
                i, j = np.nonzero(costs <= quota)
                spent = costs[i, j]
                cur = cur[i[:, None], c.perm[j]]
                seen.append(cur)
            actual = len(np.unique(np.concatenate(seen).view("V96")))
            self.assertGreaterEqual(sum(quota_counts(c, cut, quota, 4)), actual)
