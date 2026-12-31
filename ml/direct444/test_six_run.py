import unittest

from n_geometry import Geometry
from six_run import PLANS, combine, solve
from six_select import MODES


class RunTests(unittest.TestCase):
    def test_plans(self):
        for size, runs in PLANS.items():
            self.assertEqual(len(set(runs)), 4)
            for _, mode, width, keep in runs:
                self.assertIn(mode, MODES[size])
                self.assertTrue(1 <= keep <= min(width, 65535))
            self.assertEqual(max(r[2] for r in runs), runs[-1][2])

    def test_charge_failed_search_and_verify_cancellation(self):
        g = Geometry(6)
        root = g.apply("3Uw Rw")
        failed = {
            "word": None,
            "moves": None,
            "seconds": 1.0,
            "evals": 40,
            "failed": "t",
        }
        valid = {"word": "Rw' R R' 3Uw'", "moves": 4, "seconds": 2.0, "evals": 80}
        best = combine(g, root, [failed, valid])
        self.assertEqual(
            (best["moves"], best["winner"], best["seconds"], best["evals"]),
            (2, 1, 3.0, 120),
        )
        g.verify(root, best["word"])
        self.assertIsNone(combine(g, root, [failed])["moves"])
        with self.assertRaises(ValueError):
            combine(g, root, [valid, dict(valid, word="U", moves=1)])
        with self.assertRaises(ValueError):
            combine(g, root, [dict(valid, moves=3)])
        with self.assertRaises(ValueError):
            combine(g, root, [dict(failed, failed=None)])

    def test_solved(self):
        g = Geometry(5)
        self.assertEqual(solve(None, g, g.home, PLANS[5], "cpu")["moves"], 0)


if __name__ == "__main__":
    unittest.main()
