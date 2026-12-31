"""Candidate routing and deterministic prefix balance."""

import unittest

import numpy as np
import torch
from cube import SOLVED, Cube
from finish import WINGS
from late_bench import Retire
from pair_search import spread
from test_cube import GEOMETRY


class LateStrategiesTest(unittest.TestCase):
    def test_routing(self):
        cube = Cube(GEOMETRY)
        swap, flip = SOLVED.copy(), SOLVED.copy()
        p = WINGS[[0, 12, 1, 13]]
        swap[p] = swap[p[[2, 3, 0, 1]]]
        flip[p[:2]] = flip[p[:2, ::-1]]
        states = torch.tensor(
            np.stack([swap, flip, cube.apply("Uw"), SOLVED, cube.apply("R")])
        )
        paths = torch.arange(5)[:, None]
        visit = Retire(cube, "cpu", cap=3)
        self.assertEqual(
            visit.grouped(states).tolist(), [True, True, False, True, True]
        )
        self.assertIsNone(visit.collect(states, paths[:, :0]))
        self.assertEqual(
            visit.collect(states, paths).tolist(), [False, False, False, True, False]
        )
        [(d, x, word)] = visit.layers
        self.assertEqual(d, 1)
        self.assertEqual(x.tolist(), [SOLVED.tolist()])
        self.assertEqual(word.tolist(), [[3]])
        self.assertIsNone(visit.collect(states[:3], paths[:3]))
        self.assertIsNone(visit.collect(states, paths.repeat(1, 32)))

    def test_soft_caps_backfill_in_original_score_order(self):
        codes = torch.tensor([5, 5, 5, 6, 6, 7, 5, 8, 2])
        self.assertEqual(spread(codes, 4).tolist(), [0, 3, 5, 7])
        self.assertEqual(spread(codes, 7).tolist(), [0, 1, 2, 3, 5, 7, 8])
        self.assertEqual(spread(codes, 10).tolist(), list(range(9)))
        self.assertEqual(spread(torch.zeros(400), 256).tolist(), list(range(256)))
