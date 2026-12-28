"""Integration boundaries of the single-cube target search."""

import argparse
import unittest
from unittest.mock import patch

from aim import solve
from test_cube import GEOMETRY


class AimTest(unittest.TestCase):
    def setUp(self) -> None:
        self.args = argparse.Namespace(
            geometry=GEOMETRY,
            state=None,
            scramble="Uw R F",
            target=38,
            native="both",
            anycube="anycube",
            generator="pool444",
            through=26,
            millions=600,
            retry=2000,
        )

    @patch("aim.generate")
    @patch("aim.subprocess.check_output", return_value="F' R' Uw'\n")
    def test_native_target_skips_expensive_passes(self, native, generate) -> None:
        self.assertEqual(solve(self.args), "F' R' Uw'")
        native.assert_called_once()
        generate.assert_not_called()

    @patch("aim.generate", return_value=None)
    def test_missing_pool_retries_then_reports_miss(self, generate) -> None:
        self.args.native = "none"
        with self.assertRaises(SystemExit):
            solve(self.args)
        self.assertEqual(
            [c.args[2:] for c in generate.call_args_list], [(26, 600), (25, 2000)]
        )

    @patch("aim.subprocess.check_output", return_value="F' R'\n")
    def test_bad_native_result_is_rejected(self, native) -> None:
        with self.assertRaisesRegex(ValueError, "sticker replay"):
            solve(self.args)

    def test_solved(self) -> None:
        self.args.scramble = "Uw Dw'"
        self.assertEqual(solve(self.args), "")


if __name__ == "__main__":
    unittest.main()
