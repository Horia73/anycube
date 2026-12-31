"""Direct checks of the physical late-turn constraint, including the final lookup."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from late_bench import Observe, audit, settings
from late_walks import Suffixes
from pair_quota import Q
from pair_search import Paths, reserve
from test_cube import GEOMETRY


class SuffixTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_reserved_groups(self):
        x = torch.arange(80, dtype=torch.float)
        lane = torch.arange(80) // 20
        x[43:] = torch.inf
        y = reserve(x, lane, 24)
        kept = torch.topk(y, 24, largest=False).indices
        self.assertEqual(torch.bincount(lane[kept]).tolist(), [17, 4, 3])
        self.assertTrue(torch.isinf(y[43:]).all())
        self.assertEqual(x[20], 20)
        self.assertTrue(torch.equal(x, reserve(x, lane, 5)))

    def test_late_constraint_under_an_uninformative_policy(self):
        from pair_model import PairNet

        class Fake:
            radius = 0

            def __call__(self, x, y, budget):
                return [(0, [])] if not budget else []

        model = PairNet(self.cube, width=8, blocks=0)
        engine = Paths(self.cube, model, Fake(), "cpu")
        # A check with an upper bound of 18 must ignore any zero-late solution.
        word, stats = engine.solve(
            self.cube.apply("F U R"),
            mode="late",
            width=56,
            limit=18,
            lanes=True,
            minimum=1,
        )
        self.assertIsNone(word)
        self.assertEqual(stats["rejected"], 1)
        with self.assertRaises(ValueError):
            engine.solve(SOLVED, mode="forward", width=64, limit=20, lanes=True)

    def test_reverse_labels(self):
        c = self.cube
        for style in ("mixed", "free", "long"):
            stream = Suffixes(c, "cpu", style=style)
            self.assertEqual(len(stream.ct), 24)
            x, goal, cost, labels = stream.batch(64, 36, 1931)
            np.testing.assert_array_equal(
                goal.numpy(), np.broadcast_to(SOLVED, (64, 96))
            )
            np.testing.assert_array_equal(cost.numpy(), np.repeat(np.arange(1, 37), 64))
            m = labels.numpy().reshape(36, 64)
            self.assertTrue(ALLOWED[m[1:], m[:-1]].all())
            self.assertTrue((Q[m[:20]].sum(0)[np.arange(64) % 8 != 7] <= 3).all())
            if style == "mixed":
                self.assertFalse(Q[m[:20]].any(0)[np.arange(64) % 8 < 3].any())
                self.assertTrue(Q[m[:20]].any(0)[np.arange(64) % 8 == 6].all())
            end = x.numpy()[-64:]
            for depth in reversed(range(36)):
                np.testing.assert_array_equal(
                    x.numpy()[64 * depth : 64 * (depth + 1)], end
                )
                end = np.take_along_axis(end, c.perm[m[depth]], axis=1)
            np.testing.assert_array_equal(end, goal)
            self.assertTrue(torch.equal(labels, stream.batch(64, 36, 1931)[3]))
        with self.assertRaises(ValueError):
            Suffixes(c, "cpu", style="wrong")

    def test_visitor_keeps_original_beam(self):
        visitor = Observe("cpu")
        self.assertIsNone(
            visitor.collect(torch.tensor(SOLVED[None]), torch.zeros((1, 1)))
        )
        self.assertEqual(len(visitor.layers), 1)
        self.assertIsNone(
            visitor.collect(torch.tensor(SOLVED[None]), torch.zeros((1, 32)))
        )
        self.assertEqual(len(visitor.layers), 1)

    def test_audit(self):
        c = self.cube
        state = c.apply("F U2")
        result = {
            "direct": "U2 F'",
            "word": "U2 F'",
            "word_late": 0,
            "direct_late": 0,
            "moves": 2,
            "hybrid": False,
        }
        audit(c, state, result)
        with self.assertRaises(ValueError):
            audit(c, state, {**result, "moves": 3})
        with self.assertRaises(ValueError):
            audit(c, state, {**result, "word_late": 2})
        w = " ".join(["R2"] * 18 + ["Rw"] * 4)
        with self.assertRaisesRegex(ValueError, "late turn mismatch"):
            audit(c, SOLVED, {**result, "direct": w, "direct_late": 4})
        with patch("late_bench.checksum", side_effect=lambda p: p.name):
            cfg = settings(Path("."), ["deep", "mix", "free"], 1024, 8192, 5, 0)
            self.assertEqual(set(cfg["weights"]), {"mixed", "free", "full"})
            cfg = settings(Path("."), ["race", "initial"], 1024, 8192, 5, 0)
            self.assertEqual(set(cfg["weights"]), {"mixed", "teacher", "full", "outer"})
