"""Cross-stage checks independent of the larger CUDA evaluation."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from n_geometry import Geometry
from n_uniform import facelets
from nx_hybrid import decode, prepare_roots, solve
from nx_inputs import odd, roots
from nx_orbits import apply, matched, prepare, projected, widen
from nx_report import record


class Pipeline(unittest.TestCase):
    def test_facelet_samples(self):
        for n in (5, 6, 7, 9, 15, 32):
            g = Geometry(n)
            x = roots(n, 2, 8100 + n)
            self.assertTrue(np.array_equal(x, roots(n, 2, 8100 + n)))
            self.assertTrue((np.sort(x, axis=1) == g.home).all())
            self.assertFalse(np.array_equal(*x))
            if n % 2:
                mid = g.grid[:, n // 2, n // 2]
                self.assertTrue((x[:, mid] == g.home[mid]).all())
            if n >= 8:
                size, decoded = decode(facelets(x[0]))
                self.assertEqual(size, n)
                np.testing.assert_array_equal(decoded, x[0])
        with self.assertRaises(ValueError):
            odd(Geometry(6), 1, 10)
        with self.assertRaises(ValueError):
            decode("U" * 500)

    def test_accepted_width_is_not_a_5x5_property(self):
        g = Geometry(10)
        original = g.home.copy()
        changed = original.copy()
        # A noncentral column is invisible from both relevant 5x5 views.
        i, j = g.grid[[0, 3], 1, 2]
        changed[i], changed[j] = changed[j], changed[i]
        for k in (1, 2):
            np.testing.assert_array_equal(changed[g.project(k)], original[g.project(k)])
        self.assertEqual(
            matched(g, torch.tensor(np.stack((original, changed))), 1).tolist(),
            [True, False],
        )

    def test_lifts_rewind_and_project(self):
        for n in (7, 8, 15, 32):
            g = Geometry(n)
            pad = len(g.perm)
            k = (n - 1) // 2 - 1
            # On an even cube a single central site represents two columns
            # only after the middle band and inner wings have been matched.
            if n % 2:
                x = torch.tensor(roots(n, 1, 8000 + n))
            else:
                x = torch.tensor(g.apply("U Rw2 Fw2 U2 L B Rw2 F")[None])
            all_moves = torch.tensor(np.vstack((g.perm, np.arange(len(g.home)))))
            words = torch.tensor([[1, 4, 0, 18 * k + 7, 2, 10, pad]])
            who, variant, choices = widen(words, k, 64)
            self.assertEqual(variant.tolist(), list(range(8)))
            self.assertTrue(torch.equal(choices[0], words[0]))
            lifted = apply(x[who], choices, all_moves)
            self.assertTrue(
                torch.equal(apply(lifted, choices, all_moves, True), x[who])
            )
            self.assertTrue(
                bool((lifted[:, g.project(k)] == lifted[0, g.project(k)]).all())
            )
            small = torch.tensor(np.vstack((Geometry(5).perm, np.arange(150))))
            result = apply(x[who][:, g.project(k - 1)], projected(choices, pad), small)
            self.assertTrue(torch.equal(lifted[:, g.project(k - 1)], result))

    def test_cuts_and_validation(self):
        g = Geometry(8)
        x = g.apply("Rw")
        [entry] = prepare_roots(g, [x], ["8\t0.5\tRw'"])
        self.assertEqual(entry[0], "Rw'")
        np.testing.assert_array_equal(entry[2], g.home)
        with self.assertRaises(ValueError):
            prepare_roots(g, [x], ["8\tnan\tRw'"])
        with self.assertRaises(ValueError):
            prepare_roots(g, [x], [])
        with self.assertRaises(ValueError):
            prepare_roots(g, [x], ["8\t1\tU"])
        hit = record(g, x, 0, "case", "", 0, prefix=entry[0])
        self.assertEqual(hit["moves"], 1)
        with self.assertRaises(ValueError):
            record(g, x, 0, "case", "", 0)
        self.assertIsNone(record(g, x, 0, "case", None, 0, failed="staging")["moves"])
        with self.assertRaises(ValueError):
            record(g, x, 0, "case", None, 0)
        [zero] = prepare_roots(g, [g.home], ["8\t0\t"])
        self.assertEqual(zero[0], "")
        with patch("nx_hybrid.run_stage", side_effect=AssertionError):
            row = solve(None, None, facelets(g.home), None, "broad", 1, 1, "cpu")
        self.assertEqual(row["moves"], 0)
        self.assertEqual(row["raw_moves"], 0)

    def test_simplify_and_replay_across_the_stage_boundary(self):
        g = Geometry(12)
        x = g.apply("R U2 F")
        with (
            patch(
                "nx_hybrid.run_stage", return_value=([("R'", 0, g.apply("R'", x))], "")
            ),
            patch("nx_hybrid.load_solver"),
            patch("nx_hybrid.Generic"),
            patch("nx_hybrid.configure"),
            patch("nx_hybrid.prepare") as search,
        ):
            search.return_value.solve.return_value = {"word": "R' R' R' F' U2 R'"}
            result = solve(None, "native", facelets(x), (), "broad", 1, 1, "cpu")
            self.assertEqual(result["prefix"], 1)
            self.assertEqual(result["raw_moves"], 7)
            self.assertEqual(result["moves"], 3)
            self.assertEqual(result["word"], "F' U2 R'")
            search.return_value.solve.return_value = {"word": "R"}
            with self.assertRaisesRegex(ValueError, "replay"):
                solve(None, "native", facelets(x), (), "broad", 1, 1, "cpu")

    def test_option_errors_happen_before_loading_models(self):
        for n, mode in ((7, "rim"), (8, "waves,waves"), (20, "pair"), (12, "missing")):
            with self.assertRaises(ValueError):
                prepare(
                    Path("."), Geometry(n), None, None, mode, {"inputs": f"staged{n}"}
                )
