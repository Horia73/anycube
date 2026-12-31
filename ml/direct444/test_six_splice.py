"""Directly enumerate the two-edit join and isolate the blind control."""

import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from n_geometry import Geometry
from six_polish import Solver, pack
from six_rewrite import panel
from six_splice import anchors, apply_edit, edits
from trajectory_report import by_case


class SpliceTest(unittest.TestCase):
    def test_exact_axis_and_sign_join(self):
        g = Geometry(6)
        root = g.apply("3Rw Rw'")
        seq = np.array([g.names.index(token) for token in ["Rw", "3Rw'"]])
        sites = g.grid[:, 1:-1, 1:-1].ravel()
        expected = set()
        moves = np.vstack([g.perm, np.arange(216)])
        for a, b in product(range(55), repeat=2):
            x = root[moves[a]][moves[b]]
            if not np.array_equal(x[sites] % 3, g.home[sites] % 3):
                continue
            if g.sign(x, 1) or g.sign(x, 2):
                continue
            change = tuple((j, m) for j, m in enumerate((a, b)) if seq[j] != m)
            if change:
                expected.add(change)
                simplified = apply_edit(g, seq, change)
                np.testing.assert_array_equal(x, g.apply(g.word(simplified), root))
        proposed = list(edits(g, seq))
        self.assertTrue(any(len(c) == 2 for c in expected))
        self.assertEqual(len(expected), len(proposed))
        self.assertEqual(expected, set(proposed))

    def test_all_anchors_admit_the_actual_cube(self):
        g = Geometry(6)
        record = panel(Path(__file__).resolve().parents[2] / "bench")[0]
        x = np.array(["URFDLB".index(v) for v in record["facelets"]], np.uint8)
        states, traces, cost, stats = anchors(g, record)
        self.assertGreater(stats["available"], stats["original"])
        for y, path, paid in zip(states, traces, cost, strict=True):
            self.assertEqual((path != 54).sum(), paid)
            z = g.apply(g.word(path[:paid]), x)
            self.assertTrue(any(np.array_equal(c[z], y) for c in g.colors))
            self.assertFalse(g.sign(y, 1) or g.sign(y, 2))

    def test_control_cannot_set_the_final_answer(self):
        g = Geometry(6)
        x = g.apply("R")
        solver = object.__new__(Solver)
        solver.g, solver.device = g, "cpu"
        solver.primary = solver.control = solver.lifter = solver.pool = solver.joint = (
            object()
        )

        def example(word):
            return {"word": word, "moves": len(word.split()), "seconds": 1.0}

        first = example("R' L L' U U'")
        other = example("R'")
        better = example("R' L L'")

        def check_pool(_, seed, *args):
            self.assertNotIn(other["word"], [seed["word"], *seed["other"]])
            return better

        with (
            patch("six_polish.solve_case", side_effect=[first, other]),
            patch(
                "six_polish.six_rewrite.rewrite",
                return_value={**better, "candidate_word": better["word"]},
            ),
            patch("six_polish.six_recycle.solve", side_effect=check_pool),
            patch("six_polish.six_joint_finish.solve", side_effect=check_pool),
        ):
            r = solver.solve(x, width=256)
        self.assertEqual(r["seconds"], 5)
        self.assertEqual(r["moves"], 3)
        self.assertEqual(r["steps"]["control"]["moves"], 1)
        with self.assertRaises(ValueError):
            pack(g, x, 0, ["U"])

    def test_reject_duplicate_and_incomplete_batches(self):
        with self.assertRaises(ValueError):
            by_case([{"case": 0}, {"case": 0}], 2)
        with self.assertRaises(ValueError):
            by_case([{"case": 1}], 2)


if __name__ == "__main__":
    unittest.main()
