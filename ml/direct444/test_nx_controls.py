"""Intervention checks for the same pool of physically valid alternatives."""

import unittest

import torch
from nx_bands import choose_lifts, next_triples


class DepthControlTest(unittest.TestCase):
    def setUp(self):
        self.choices = torch.tensor([2, 4, 5, 6, 8])
        self.rank = torch.arange(10).float()
        self.cost = torch.zeros(10)
        self.x = torch.zeros(10, 486, dtype=torch.uint8)

    def choose(self, selector, seed=7, count=2):
        return choose_lifts(
            self.rank, self.choices, count, selector, seed, self.x, self.cost
        ).tolist()

    def test_learned_and_random(self):
        self.assertEqual(self.choose("learned"), [2, 4])
        picks = self.choose("random")
        self.rank.neg_()
        self.assertEqual(self.choose("learned"), [8, 6])
        self.assertEqual(self.choose("random"), picks)
        self.assertEqual(self.choose("random", count=4)[:2], picks)
        self.assertEqual(
            {self.choose("random", i, 1)[0] for i in range(128)},
            set(self.choices.tolist()),
        )
        with self.assertRaises(ValueError):
            self.choose("fake")

    def test_geometry_penalizes_broken_triples_and_paid_turns(self):
        self.cost[2] = 3
        cells = next_triples(self.x.device).view(-1, 3)
        for k, count in [(4, 5), (5, 3), (6, 1), (8, 0)]:
            self.x[k, cells[:count, 1:]] = 1
        self.cost[8] = 1
        for seed in range(10):
            self.assertEqual(self.choose("geometry", seed, 5), [6, 5, 8, 4, 2])
