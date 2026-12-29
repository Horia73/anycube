"""Check the staged return join independently of CUDA."""

import unittest
from itertools import product

import numpy as np
from cube import ALLOWED, INVERSE, SOLVED, Cube
from cuda444.g2geom import CT
from cuda444.returns import (
    WIDE_QUARTER,
    center_moves,
    count_paths,
    leading,
    signatures,
    trailing,
)
from test_cube import GEOMETRY


class ReturnsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)
        cls.moves = center_moves(cls.cube)
        cls.left, cls.keys = leading(cls.moves)

    def test_shortest_returns_against_stickers(self):
        # A shortest return must begin and end in a wide quarter turn.
        words = np.array(
            list(product(WIDE_QUARTER, range(27), range(27), range(27), WIDE_QUARTER)),
            dtype=np.uint8,
        )
        words = words[ALLOWED[words[:, :-1], words[:, 1:]].all(1)]
        axes = np.broadcast_to(SOLVED % 3, (len(words), 96))
        for m in words.T:
            axes = np.take_along_axis(axes, self.cube.raw[m], axis=1)
        expected = words[
            (axes[:, CT] == SOLVED[CT] % 3).all(1)
            & (np.isin(words, WIDE_QUARTER).sum(1) % 2 == 0)
        ]
        result = []
        for tails, lo, hi in trailing(self.moves, self.keys, 1):
            for word, i, j in zip(tails, lo, hi):
                a = self.left[i:j]
                for prefix in a[ALLOWED[a[:, -1], word[0]]]:
                    result.append(bytes([*prefix, *word]))
        self.assertEqual(len(result), 1080)
        self.assertEqual(set(result), set(map(bytes, expected)))

    def test_intermediate_keys_and_lengths(self):
        self.assertEqual(count_paths(self.cube, 3), [1080, 33720, 730296])
        for tail, lo, hi in trailing(self.moves, self.keys, 3):
            idx = np.arange(0, len(lo), 37)
            key = signatures(self.moves, INVERSE[tail[idx, ::-1]])
            for left in [lo[idx], hi[idx] - 1]:
                np.testing.assert_array_equal(key >> 1, self.keys[left] >> 1)
                self.assertTrue(((key | self.keys[left]) & 1).all())

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            next(trailing(self.moves, self.keys, 6))


class SuffixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)

    def test_shorter_wide_finish_after_prefix(self):
        from types import SimpleNamespace

        from cuda444.reopen import finish

        c = self.cube
        seed = "U Uw'" + " R R'" * 7
        root = c.apply("Uw")
        path = [c.names.index("Uw'")]

        def solve(x, depth, _):
            np.testing.assert_array_equal(x[0], root)
            self.assertEqual(depth, 0)
            yield [(0, path)], 1, 0

        index = SimpleNamespace(cube=c, solve=solve, count=[1], out=[0])
        result = finish(index, "Uw U'", seed, device=np.asarray)
        self.assertEqual(result, {"solution": "U Uw'", "probes": 1})
        with self.assertRaises(ValueError):
            finish(index, "Uw", "R", device=np.asarray)

    def test_reject_incomplete_scan(self):
        from types import SimpleNamespace

        from cuda444.reopen import finish

        index = SimpleNamespace(
            cube=self.cube,
            solve=lambda *_: [([], 0, 0)],
            count=[1],
            out=[],
            paths=[[0]],
            max_scan=4,
        )
        with self.assertRaises(OverflowError):
            finish(index, "R", "R'", device=np.asarray)
        index.count = [0]
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            finish(index, "R", "R'", device=np.asarray)

    def test_reduction_replay(self):
        from cuda444.reopen import check_reduction
        from finish import WINGS

        check_reduction(self.cube, SOLVED, "R F2 B")
        with self.assertRaisesRegex(ValueError, "centres"):
            check_reduction(self.cube, SOLVED, "Uw")
        state = SOLVED.copy()
        state[WINGS[0]] = state[WINGS[0, ::-1]]
        with self.assertRaisesRegex(ValueError, "unpaired"):
            check_reduction(self.cube, state, "")
