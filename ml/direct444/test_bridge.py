"""Prefix search, including paths entering the beam at different depths."""

import argparse
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from bridge import collect, compare, continue_paths, generate
from cube import CentreInverse, Cube, Finish
from hybrid import Frames, facelets
from learn import Net
from search import Search
from test_cube import GEOMETRY, rust_verify


class BridgeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(2)
        self.cube = Cube(GEOMETRY)
        self.net = Net(16, 1).eval()

    @patch("bridge.subprocess.check_output")
    def test_extra_pool(self, native) -> None:
        state = self.cube.apply("R")
        key = facelets(state)
        path = Path("prefix444")
        native.side_effect = [key + "\tR'\n", key + "\tR'\n", key + "\tL R'\n"]
        rows = generate(path, [state], False, True)
        self.assertEqual(collect(state, [pool[0] for pool in rows], 0), ["R'", "L R'"])
        self.assertEqual(
            [call.args[0] for call in native.call_args_list],
            [[path], [path, "--wide"], [path, "--wide", "--extra"]],
        )
        self.assertTrue(
            all(c.kwargs["input"] == key + "\n" for c in native.call_args_list)
        )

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

    def test_inverse_rotated_centres_and_rotated_finish(self) -> None:
        cube = self.cube
        inv = CentreInverse(cube)
        word = "R U2 L F D B'"
        end = "B D' F' L' U2 R'"
        for axes in cube.colors:
            s = axes[cube.apply(word)]
            np.testing.assert_array_equal(inv.invert(s), cube.apply(end))
            for rotation in ("", "Fw Bw'", "Rw' Lw Uw Dw'"):
                result = inv.recover(s, word + " " + rotation)
                cube.verify(s, result)
        with self.assertRaises(ValueError):
            inv.invert(cube.apply("Fw"))
        with self.assertRaises(ValueError):
            inv.recover(s, "R2")

    def test_inverse_beam_returns_forward_solution(self) -> None:
        scramble = "B' L R U Fw"
        s = self.cube.apply(scramble)
        search = Search(Finish(self.cube, 3), self.net, "cpu")
        inverse = CentreInverse(self.cube)
        replies = []
        for hold in (0, 3, 10, 23):
            result, _ = search.solve(
                s, 4096, 5, hold=hold, prefixes=["Fw'", "Fw' F2"], inverse=inverse
            )
            assert result is not None
            self.assertEqual(len(result.split()), 5)
            replies.append((scramble, result))
        rust_verify(replies)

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
        solve.side_effect = [long, best]
        self.assertEqual(compare(self.cube, s, long, binary, False, True), best)
        self.assertEqual(solve.call_args.args[0][-2:], ["--mode", "full"])

    def test_portfolio(self) -> None:
        state = self.cube.apply("F Rw")
        inverse = CentreInverse(self.cube)
        frames = Frames(self.cube)
        args = argparse.Namespace(
            portfolio=True,
            width=128,
            trim=1,
            budget=6,
            branch=12,
            hold=0,
            policy=0.25,
            extra_holds=0,
        )
        search = Search(Finish(self.cube, 1), self.net, "cpu")
        rows = [facelets(state) + "\tRw'\tRw' L"]
        with patch.object(search, "solve", wraps=search.solve) as solve:
            answer, _, n = continue_paths(search, frames, state, rows, args, inverse)
        self.assertEqual(n, 2)
        self.assertEqual(answer, "Rw' F'")
        self.assertEqual(
            [c.args[1] for c in solve.call_args_list], [128, 128, 512, 512]
        )
        self.assertEqual(
            [c.kwargs["inverse"] for c in solve.call_args_list],
            [inverse, None, inverse, None],
        )
        self.assertEqual(solve.call_args_list[1].kwargs["prefixes"], ["", "Rw'"])
        args.hold, args.extra_holds = 23, 2
        with patch.object(search, "solve", wraps=search.solve) as solve:
            answer, _, _ = continue_paths(search, frames, state, rows, args, inverse)
        self.assertEqual(answer, "Rw' F'")
        self.assertEqual(
            [c.args[4] for c in solve.call_args_list], [23, 23, 23, 23, 0, 0, 1, 1]
        )
        self.assertTrue(all(c.args[1] == 128 for c in solve.call_args_list[4:]))
        args.extra_holds = 0
        with patch.object(search, "solve", wraps=search.solve) as solve:
            extra = facelets(state) + "\tRw' D"
            answer, _, _ = continue_paths(
                search, frames, state, rows, args, inverse, extra
            )
        self.assertEqual(answer, "Rw' F'")
        self.assertEqual(len(solve.call_args_list), 5)
        self.assertEqual(solve.call_args_list[2].kwargs["prefixes"], ["Rw'", "Rw' L"])
        self.assertEqual(solve.call_args.args[1], 512)
        self.assertEqual(solve.call_args.kwargs["prefixes"], ["Rw'", "Rw' L", "Rw' D"])
        self.assertIs(solve.call_args.kwargs["inverse"], inverse)
