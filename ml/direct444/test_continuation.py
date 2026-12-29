"""Check the continuation policy without importing a CUDA runtime."""

import unittest
from unittest.mock import Mock, call

from continuation import improve
from cube import Cube
from test_cube import GEOMETRY


def answer(word):
    return {"solution": word, "seconds": 0.125}


class ContinuationTest(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.cube = Cube(GEOMETRY)

    def test_independent_seeds(self):
        seed = "R R R"
        self.engine.solve.side_effect = [answer("R'"), answer(seed)]
        row = improve(self.engine, "R", seed, probe30=True)
        self.assertEqual(row["moves"], 1)
        self.assertEqual(row["seconds"], 0.25)
        self.assertEqual(
            self.engine.solve.call_args_list,
            [
                call("R", 6, seed, quarter=15),
                call("R", 16, seed, pair29=True),
            ],
        )

    def test_long_branches_pass_the_shorter_verified_word(self):
        seed = "R " * 43
        late = "R " * 39
        self.engine.solve.side_effect = [
            answer(seed),
            answer(late),
            answer(late),
            answer("R'"),
        ]
        row = improve(self.engine, "R", seed, probe30=True)
        self.assertEqual(row["moves"], 1)
        self.assertEqual(row["seconds"], 0.5)
        self.assertEqual(
            self.engine.solve.call_args_list[1:],
            [
                call("R", 28, seed, pair29=True),
                call("R", 42, late, quarter=17),
                call("R", 55, late, only30=True),
            ],
        )

    def test_final_probes_have_the_same_seed(self):
        seed = "R " * 39
        self.engine.solve.side_effect = [
            answer(seed),
            answer(seed),
            answer(seed),
            answer("R R R"),
            answer("R'"),
        ]
        row = improve(self.engine, "R", seed, probe30=True, probe14=True)
        self.assertEqual(row["moves"], 1)
        self.assertEqual(
            self.engine.solve.call_args_list[-2:],
            [call("R", 55, seed, only30=True), call("R", 27, seed, quarter=14)],
        )

    def test_initial_miss_and_recovery(self):
        self.engine.solve.side_effect = [answer(None), answer(None)]
        self.assertIsNone(improve(self.engine, "R", None)["moves"])
        self.engine.solve.side_effect = [answer(None), answer("R'"), answer("R'")]
        self.assertEqual(improve(self.engine, "R", None)["moves"], 1)

    def test_final_replay_rejects_bad_word(self):
        self.engine.solve.side_effect = [answer("R'"), answer("")]
        with self.assertRaises(ValueError):
            improve(self.engine, "R", "R R R")
