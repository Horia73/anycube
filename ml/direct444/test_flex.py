"""CPU checks for geometry, preference labels and inference. No training."""

import unittest

import numpy as np
import torch
from cube import SOLVED, Cube
from flex_score import SITES, FlexScore
from flex_train import loss
from test_cube import GEOMETRY


class FakeNet:
    def __call__(self, x):
        return torch.zeros(len(x)), torch.arange(27, dtype=torch.float).expand(
            len(x), -1
        )


class FlexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)
        cls.score = FlexScore(cls.cube, FakeNet(), device="cpu")

    def test_paired_projection(self):
        c = self.cube
        rng = np.random.default_rng(411)
        x = SOLVED
        samples = []
        for _ in range(500):
            x = x[c.raw[rng.integers(18)]]
            samples.append(x)
        rows = np.stack(samples)
        recovered = self.score.expand(torch.from_numpy(rows[:, SITES]))
        np.testing.assert_array_equal(recovered.numpy(), rows)
        normal, _ = self.score.normalize(recovered)
        np.testing.assert_array_equal(
            normal.numpy(), np.stack([c.start(x)[0] for x in samples])
        )
        self.assertTrue(
            torch.isfinite(self.score.reduced(torch.from_numpy(rows[:, SITES]))).all()
        )

    def test_map_all_partitions(self):
        c = self.cube
        pos = c.apply("Rw Fw2 D F2 Uw' L2")
        for frame in c.frames:
            state = pos[frame]
            norm = c.start(state)[0]
            priorities = self.score.priorities(state)
            self.assertEqual(sorted(priorities), list(range(27)))
            for m, physical in zip(range(26, -1, -1), priorities):
                after = c.start(state[c.raw[physical]])[0]
                np.testing.assert_array_equal(norm[c.perm[m]], after)

    def test_multi_action_loss(self):
        value = torch.tensor([10.0, 1.0, 14.0, 16.0])
        logits = torch.zeros(4, 27)
        args = (
            torch.tensor([10]),
            torch.tensor([0]),
            torch.tensor([5]),
            torch.tensor([[14, 16]]),
        )
        logits[1, 0] = 10
        a = loss(value, logits, *args)
        logits[1, 0] = 0
        logits[1, 2] = 10
        self.assertAlmostEqual(float(a), float(loss(value, logits, *args)), places=5)
        logits[1, 2] = 0
        logits[1, 1] = 10
        self.assertGreater(float(loss(value, logits, *args)), float(a))
        self.assertGreater(
            float(loss(value[[0, 1, 3, 2]], logits, *args)),
            float(loss(value, logits, *args)),
        )
