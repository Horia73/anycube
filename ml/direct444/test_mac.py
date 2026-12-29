"""Check the warm Metal solver's orchestration on any CPU."""

import subprocess
import unittest
from unittest.mock import Mock, patch

from cube import Cube
from mac import MacSolver
from test_cube import GEOMETRY


class MacTest(unittest.TestCase):
    def setUp(self):
        self.engine = MacSolver.__new__(MacSolver)
        self.engine.cube = Cube(GEOMETRY)
        self.engine.beam = Mock()
        self.engine.anycube = "anycube"
        self.engine.generator = "pool444"
        self.engine.width = 32
        self.launch = patch("mac.subprocess.Popen").start()
        self.addCleanup(patch.stopall)
        self.native = self.launch.return_value.__enter__.return_value
        self.native.returncode = 0
        self.native.communicate.return_value = ("R R R\n", None)
        self.generate = patch("mac.generate", return_value=Mock(rows=[0, 1])).start()

    def test_solved(self):
        self.assertEqual(self.engine.solve("Uw Dw'")["moves"], 0)
        self.launch.assert_not_called()

    def test_pick_shorter_verified_finish(self):
        self.engine.beam.solve.side_effect = ["R R R", "R'"]
        row = self.engine.solve("R")
        self.assertEqual(row["solution"], "R'")
        self.assertEqual(row["pool"], 2)
        self.assertEqual(self.engine.beam.solve.call_args.args[3], 2)

    def test_bad_neural_result_is_rejected(self):
        self.engine.beam.solve.return_value = "R"
        with self.assertRaisesRegex(ValueError, "sticker replay"):
            self.engine.solve("R")

    def test_generator_timeout_preserves_native_answer(self):
        self.generate.side_effect = subprocess.TimeoutExpired("pool444", 2)
        row = self.engine.solve("R")
        self.assertEqual(row["solution"], "R R R")
        self.assertIsNone(row["neural"])
        self.engine.beam.solve.assert_not_called()

    def test_keep_neural_word_when_native_is_late(self):
        self.engine.beam.solve.side_effect = ["R'", None]
        self.native.returncode = -9
        self.native.communicate.side_effect = [
            subprocess.TimeoutExpired("anycube", 4),
            ("", None),
        ]
        self.assertEqual(self.engine.solve("R")["solution"], "R'")
        self.native.kill.assert_called_once()

    def test_both_miss(self):
        self.generate.return_value = None
        self.native.returncode = 1
        with self.assertRaisesRegex(RuntimeError, "no verified solution"):
            self.engine.solve("R")
