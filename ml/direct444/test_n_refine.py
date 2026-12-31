import hashlib
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
from n_cli import Solver, parse_facelets
from n_geometry import Geometry
from n_refine_report import evaluate
from n_solve import Orbits
from n_uniform import direct, facelets, pieces


class RefineTests(unittest.TestCase):
    def test_direct_even(self):
        for n in (4, 6, 8, 20):
            g = Geometry(n)
            corners, wings, orbits = pieces(g)
            samples = direct(g, 8, 184)
            np.testing.assert_array_equal(samples, direct(g, 8, 184))
            self.assertEqual(len(set(map(facelets, samples))), len(samples))
            for root in samples:
                np.testing.assert_array_equal(parse_facelets(g, facelets(root)), root)
                for k, layer in enumerate(wings, 1):
                    self.assertIn(g.sign(root, k), (0, 1))
                    self.assertEqual(len(set(map(tuple, root[layer]))), 24)
                np.testing.assert_array_equal(
                    np.sort(root[orbits]), np.sort(g.home[orbits])
                )
                triples = root[corners]
                self.assertEqual(len(set(map(tuple, np.sort(triples)))), 8)
                # Triples start at the lowest index, so subtract the home
                # locations of the U/D stickers in these cyclic orderings.
                home = np.argmin(g.home[corners] % 3, axis=1)
                self.assertEqual((np.argmin(triples % 3, axis=1) - home).sum() % 3, 0)
        with self.assertRaises(ValueError):
            direct(Geometry(7), 1, 184)
        with self.assertRaises(ValueError):
            parse_facelets(Geometry(6), "U" * 216)

    def test_audit_miss_and_root(self):
        g = Geometry(6)
        root = g.apply("R")
        r = {
            "case": 0,
            "word": None,
            "moves": None,
            "failed": "q",
            "seconds": 1.0,
            "id": hashlib.sha256(root.tobytes()).hexdigest(),
            "config": {"variant": "axes"},
        }

        def verify(row):
            return evaluate(
                g, [("R", "", "R'")], [row], r["config"], [root], "test", "full"
            )[0]

        self.assertIsNone(verify(r)["solution"])
        with self.assertRaises(ValueError):
            verify(dict(r, id="other"))
        with self.assertRaises(ValueError):
            verify(dict(r, failed=None))
        with self.assertRaises(ValueError):
            verify(dict(r, word="U", moves=1))

    @patch("n_cli.native_from_state")
    def test_hybrid_choice(self, native):
        g = Geometry(6)
        solver = object.__new__(Solver)
        solver.g = g
        root = g.apply("U 3Rw")
        native.return_value = "3Rw' U' " + "R U R' U' " * 6
        g.verify(root, native.return_value)
        answer = {"moves": 1, "word": "U'"}
        search = SimpleNamespace(
            front=SimpleNamespace(keys="laubt"), solve=lambda *args: answer
        )
        solver.search = cast(Orbits, search)
        result = solver.solve(facelets(root), [64], hybrid="anycube", facelets=True)
        self.assertEqual(result["word"], "3Rw' U'")
        self.assertEqual(result["attempts"][0]["classical_prefix"], 1)
        self.assertEqual(result["method"], "hybrid")
        self.assertEqual(search.front.keys, "laubt")
        answer.update(moves=None, word=None, failed="t")
        result = solver.solve("U 3Rw", [64], hybrid="anycube")
        self.assertEqual(result["method"], "classical")
        self.assertIsNone(result["attempts"][0]["moves"])
        g.verify(root, result["word"])


if __name__ == "__main__":
    unittest.main()
