"""Small CPU checks for the Mac diagnostics. No fitted weights needed."""

import unittest
from unittest.mock import patch

import numpy as np
from cube import SOLVED, Cube
from finish import Ball, Beam, Pool
from learn import Net
from mac_finish import Candidates, finish, last_wide, native_finish, outer_root
from test_cube import GEOMETRY


class MacFinishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)

    def test_colours_and_reduction_check(self):
        state = self.cube.apply("F2 R U'")
        for perm in self.cube.colors:
            x = outer_root(self.cube, perm[state])
            np.testing.assert_array_equal(x.state, state)
        with self.assertRaises(ValueError):
            outer_root(self.cube, self.cube.apply("Rw"))
        self.assertEqual(last_wide("R F Uw2 B2 Fw' U2"), 5)
        self.assertEqual(last_wide("F U'"), 0)

    def test_long_prefix_and_native_origins(self):
        c = self.cube
        state = c.apply("B2 R U Uw'")
        rows = outer_root(c, c.apply("Uw", state)).rows.copy()
        rows[0, :2] = [1, c.names.index("Uw")]
        other = Pool.from_rows(state, rows)
        prefix = "Uw" + " F F'" * 14
        pool = Candidates(c, state, prefix, other)
        self.assertTrue(pool.recalled)
        self.assertEqual((pool.first, pool.last, pool.origin), (1, 29, 1))
        tail = [c.names.index(m) for m in ["U'", "R'", "B2"]]
        self.assertEqual(pool.word(c, 0, tail, False), "Uw U' R' B2")
        beam = Beam(Ball(c, 2, "cpu"), Net(16, 1))
        long, short = pool.layers()
        self.assertEqual(
            finish(beam, long, 128, 32, float("inf")), prefix + " U' R' B2"
        )
        self.assertEqual(finish(beam, short, 128, 32, float("inf")), "Uw U' R' B2")
        only = Candidates(c, state, prefix)
        self.assertIsNone(finish(beam, only, 128, 31, float("inf")))
        answer = finish(beam, only, 128, 32, float("inf"))
        self.assertEqual(answer, prefix + " U' R' B2")
        self.assertEqual(finish(beam, pool, 128, 32, float("inf")), "Uw U' R' B2")
        with self.assertRaisesRegex(ValueError, "wrong scramble"):
            Candidates(c, SOLVED, "", other)

    def test_native_must_replay(self):
        c = self.cube
        state = c.apply("F Uw'")
        with patch("mac_finish.subprocess.run") as run:
            run.return_value.stdout = "F'\n"
            self.assertEqual(native_finish(c, state, "Uw", "anycube"), "Uw F'")
            self.assertEqual(len(run.call_args.args[0][3]), 54)
            run.return_value.stdout = "F"
            with self.assertRaisesRegex(ValueError, "sticker replay"):
                native_finish(c, state, "Uw", "anycube")


class ComparisonTest(unittest.TestCase):
    def test_strict_deadline_and_quality(self):
        from mac_gate import compare

        cube = Cube(GEOMETRY)
        row = {"scramble": "F", "solution": "F'", "moves": 1, "seconds": 3.99}
        self.assertTrue(compare(cube, [row], [row])["pass"])
        for update in [
            {"seconds": 4.0},
            {"solution": None, "moves": None},
            {"solution": "F' U U'", "moves": 3},
        ]:
            self.assertFalse(compare(cube, [row], [{**row, **update}])["pass"])
        for bad in [
            [],
            [row, row],
            [{**row, "moves": 3}],
            [{**row, "seconds": float("nan")}],
            [{**row, "solution": "U"}],
        ]:
            with self.assertRaises(ValueError):
                compare(cube, [row], bad)
