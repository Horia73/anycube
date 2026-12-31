import io
import unittest

import numpy as np
from hybrid555 import decode_pool, ranked
from hybrid555_report import POLICIES, one_case, read_answers


class HybridFive(unittest.TestCase):
    def test_equal_budgets_and_stable_ties(self):
        lengths = np.array([4, 4, 5, 6])
        distances = np.array([9, 8, 6, 8])
        estimates = np.array([18.0, 17.0, 19.0, 14.0])
        a = ranked(lengths, distances, estimates, 2, 1)
        self.assertEqual(a["prefix"], [0, 1])
        self.assertEqual(a["domino"], [2, 1])
        self.assertEqual(a["frozen"], [3, 1])
        self.assertEqual(a["joint"], [3, 1])
        self.assertEqual(a, ranked(lengths, distances, estimates, 2, 1))
        self.assertTrue(all(len(set(picks)) == 2 for picks in a.values()))
        with self.assertRaises(ValueError):
            ranked(lengths, distances, estimates, 5, 1)

    def test_truncated_or_duplicate_pool(self):
        row = "U" * 96 + "\t8\tR2\n"
        for rows in [row, row * 2]:
            with self.assertRaises(ValueError):
                list(decode_pool(io.StringIO("1\t2\t1\tR\n" + rows)))

    def test_quick_is_independent_and_extra_keeps_the_incumbent(self):
        order = {
            "case": 1,
            "scramble": "F",
            "ids": [0, 2],
            "prefixes": ["U", "D"],
            "chosen": {policy: [2, 0] for policy in POLICIES},
            "generated": 3,
            "gen_us": 4,
            "ranking_us": 7,
            "baseline_ms": 8,
            "base": "R L F",
        }
        quick = io.StringIO("1\t2\t3\nU B\nD B R U\n")
        hits = io.StringIO("1\t2\t5\nU B\n-\n")
        verify = io.StringIO()
        row = one_case(order, hits, quick, verify, [1, 2])
        self.assertEqual(row["quick_1_joint"], 4)
        self.assertEqual(row["extra_1_joint"], 3)
        self.assertEqual(row["quick_2_joint"], row["extra_2_joint"])
        self.assertEqual(row["extra_2_joint"], 2)
        self.assertEqual(len(verify.getvalue().splitlines()), 21)
        with self.assertRaises(ValueError):
            read_answers(io.StringIO("1\t2\t5\nU B\n"), order, True)
        with self.assertRaises(ValueError):
            read_answers(io.StringIO("1\t2\t5\nD R\nU B\n"), order, True)
        with self.assertRaises(ValueError):
            read_answers(io.StringIO("1\t2\t5\nU B R\n-\n"), order, True)


if __name__ == "__main__":
    unittest.main()
