"""Tests of replay, dataset splits and quota accounting without GPU dependencies."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from cube import Cube
from late_probe import witnesses
from n_geometry import Geometry
from nx_pairs import pairs, portfolio
from nx_trials import boundaries, checked, checked_four, collect
from opening_bench import digest
from pair_quota import inspect_word
from test_cube import GEOMETRY


class TestTrials(unittest.TestCase):
    def setUp(self):
        self.cube = Cube(GEOMETRY)

    def test_outer_tail_counts_physical_turns(self):
        self.assertEqual(boundaries("R U' F2"), (0, 3))
        self.assertEqual(boundaries("3Fw 12Rw' U Dw2 F2 B"), (2, 2))
        self.assertEqual(boundaries("U 12Fw2"), (0, 0))
        self.assertEqual(boundaries(""), (0, 0))

    def test_equal_local_turns_change_the_adjacent_view(self):
        g = Geometry(20)
        shallow = g.perm[2 * 18 : 3 * 18]
        deep = g.perm[8 * 18 : 9 * 18]
        # All six faces and all three turn powers, on both eight-layer views.
        for col, changed in ((9, 0), (8, 32)):
            layers = [0, 1, 2, col, 19 - col, 17, 18, 19]
            ix = g.grid[:, layers][:, :, layers].ravel()
            self.assertEqual(len(ix), 384)
            for moves in (shallow, deep):
                self.assertTrue(np.isin(moves[:, ix], ix).all())
            diff = (shallow[:, ix] != deep[:, ix]).sum(1)
            np.testing.assert_array_equal(diff, np.full(18, changed))

    def test_quarter_witnesses(self):
        word = "Uw2 L Rw2 F Fw2 " + "U D L " * 5
        target = self.cube.apply(word)
        x = self.cube.apply(
            " ".join(
                self.cube.names[3 * (m // 3) + 2 - m % 3]
                for m in (self.cube.names.index(t) for t in reversed(word.split()))
            )
        )
        self.assertFalse(np.array_equal(x, target))
        facelets = "".join("URFDLB"[i] for i in x)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.tsv"
            p.write_text("case\tfacelets\tsingle_word\n" + f"1\t{facelets}\t{word}\n")
            samples = list(witnesses(self.cube, p))
        self.assertEqual(len(samples), 4)
        self.assertTrue(np.array_equal(samples[0][2], x))
        self.assertEqual(len({bytes(r[2]) for r in samples}), 4)
        for k, (_, j, state, answer) in enumerate(samples):
            self.assertEqual(j, k)
            self.cube.verify(state, answer)
            self.assertEqual(inspect_word(self.cube, state, answer, 0)[1], k)
            self.assertEqual(len(answer.split()), 20)

    def test_reject_altered_mode_and_unreported_overflow(self):
        state = self.cube.apply("R")
        result = {
            "direct": "R'",
            "word": "R'",
            "moves": 1,
            "direct_late": 0,
            "word_late": 0,
            "hybrid": False,
            "overflows": 0,
        }
        cfg = {"modes": ["base"]}
        row = {"case": 1, "id": digest(state), "settings": cfg, "base": result}
        checked_four(self.cube, row, state, 0, cfg)
        for bad in (
            dict(row, case=2),
            dict(row, id="bad"),
            dict(row, extra=1),
            dict(row, base=dict(result, overflows=1)),
            dict(row, base=dict(result, hybrid=True)),
        ):
            with self.assertRaises(ValueError):
                checked_four(self.cube, bad, state, 0, cfg)
        cfg = {"modes": ["require"]}
        with self.assertRaises(ValueError):
            checked_four(
                self.cube,
                {"case": 1, "id": digest(state), "settings": cfg, "require": result},
                state,
                0,
                cfg,
            )

    def test_omissions_and_bad_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            with self.assertRaisesRegex(ValueError, "missing files"):
                collect(folder, None, None, None)
            p = folder / "x.npy"
            a = np.stack([self.cube.apply("R"), self.cube.apply("U")])
            np.save(p, a)
            checked(p, a)
            with self.assertRaises(ValueError):
                checked(p, a[::-1])
            np.save(p, a.astype(np.int16))
            with self.assertRaises(ValueError):
                checked(p, a)

    def test_matched_comparison(self):
        x = {
            "facelets": "root",
            "word": "R F",
            "failed": "",
            "prefix": "1",
            "moves": "2",
        }
        y = dict(x, word="R", moves="1")
        a = {0: x, 1: y}
        b = {0: y, 1: x}
        result = pairs(a, b, True)
        self.assertEqual((result["win"], result["loss"], result["saved"]), (1, 1, 0))
        for altered in (
            dict(x, facelets="other"),
            dict(y, word="U"),
            dict(y, failed="miss"),
        ):
            with self.assertRaises(ValueError):
                pairs(a, {0: x, 1: altered}, True)
        with self.assertRaises(ValueError):
            pairs(a, {0: x})

    def test_portfolio_checks_the_companion_solution(self):
        g = Geometry(5)
        root = "".join("URFDLB"[v] for v in g.apply("R"))
        row = {"facelets": root, "word": "R R R", "failed": "", "moves": "3"}
        other = dict(row, word="R'", moves="1")
        self.assertEqual(portfolio({0: row}, {0: other}, g)[0], other)
        with self.assertRaises(ValueError):
            portfolio({0: row}, {0: dict(other, word="F")}, g)
