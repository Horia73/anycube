"""Prefix search, including paths entering the beam at different depths."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from bridge import collect, compare
from cube import Cube, Finish
from hybrid import facelets
from learn import Net
from search import Search
from test_cube import GEOMETRY, rust_verify


class BridgeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(2)
        self.cube = Cube(GEOMETRY)
        self.net = Net(16, 1).eval()

    def test_alignment(self) -> None:
        s = self.cube.apply("R")
        key = facelets(s)
        rows = [key + "\tR Fw2\tR Uw2", key + "\tL R Uw2"]
        self.assertEqual(collect(s, rows, 1), ["R", "L R"])
        self.assertEqual(collect(s, rows, 0), ["R Fw2", "R Uw2", "L R Uw2"])
        with self.assertRaises(ValueError):
            collect(s, rows + [key], 1)
        with self.assertRaises(ValueError):
            collect(self.cube.apply("F"), rows, 1)
        with self.assertRaises(ValueError):
            collect(s, rows, -2)

    def test_later_start_wins(self) -> None:
        scramble = "U Fw' D' Rw2 F2"
        state = self.cube.apply(scramble)
        paths = ["R", "L", "F2 Rw2 D", "D B2 Fw2"]
        table = Finish(self.cube, 1)
        replies = []
        for cache in [False, True]:
            search = Search(table, self.net, "cpu", cache=cache, history=0.65)
            for h in (0, 7, 17, 23):
                result, _ = search.solve(
                    state, 65536, 5, hold=h, parent_value=True, prefixes=paths
                )
                assert result is not None
                self.assertTrue(result.startswith("F2 Rw2 D "))
                self.assertEqual(len(result.split()), 5)
                replies.append((scramble, result))
        rust_verify(replies)

    def test_earlier_start_wins(self) -> None:
        search = Search(Finish(self.cube, 1), self.net, "cpu")
        state = self.cube.apply("F Rw Uw' B")
        word, _ = search.solve(state, 4096, 4, prefixes=["D", "B'", "R B", "U R2 L'"])
        assert word is not None
        self.assertTrue(word.startswith("B' "))
        self.cube.verify(state, word)
        self.assertEqual(search.solve(state, 64, 3, prefixes=[]), (None, 0))
        self.assertEqual(search.solve(state, 64, 1, prefixes=["B' Uw"]), (None, 0))

    def test_incoming_path_inside_finish_radius(self) -> None:
        search = Search(Finish(self.cube, 3), self.net, "cpu", cache=True)
        state = self.cube.apply("D R Uw")
        word, _ = search.solve(state, 1, 3, prefixes=["U", "Uw' R' D'"])
        self.assertEqual(word, "Uw' R' D'")

    @patch("bridge.subprocess.check_output")
    def test_compare_verified_answers(self, solve) -> None:
        s = self.cube.apply("F Rw")
        binary = Path("anycube")
        best, long = "Rw' F'", "Rw' R R' F'"
        solve.side_effect = [long, best, long, best, "F"]
        self.assertEqual(compare(self.cube, s, long, binary, True), best)
        self.assertIn("--joint-nodes", solve.call_args.args[0])
        self.assertEqual(compare(self.cube, s, best, binary, False), best)
        self.assertEqual(compare(self.cube, s, None, binary, False), best)
        self.assertEqual(compare(self.cube, s, best, None, False), best)
        with self.assertRaises(ValueError):
            compare(self.cube, s, best, binary, False)
        with self.assertRaises(SystemExit):
            compare(self.cube, s, None, None, False)
