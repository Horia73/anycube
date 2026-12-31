import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from five import HOME, Five
from five_bridge import Bridge
from five_flex import Search
from five_relay import Relay
from five_search import Index
from five_solve import Outer
from five_stages import Stage
from n_geometry import Geometry
from nx_rank import exits
from nx_rank_fit import Ranker, configure, dataset, loss, outcomes, pairs, split
from six_forecast import Forecast
from six_rollouts import LIMITS, after_a, replay

# Two distinct exits from one real joint rollout. No trained weights required.
WORDS = (
    (
        "Dw2 Lw' Uw2 B' Lw Fw2 R Uw2 R U' L2 B2 L2 D' F R2 Lw' F L",
        "Uw2 Lw2 F' D2 Fw2 U' Uw2 F' U2 Lw2 U' Bw2 L2 U2 D F'",
        "U Fw2 Lw2 Bw2 D2 B2 D' R2 U2 B2 R2 Bw2 D F2 Lw2 Bw2",
        "D F' R D B' R2 F R F' R F2 R U2 L2 F R2 D2 L2 R' B2 L R2",
    ),
    (
        "Dw2 Lw' Uw2 B' Lw Fw2 R Uw2 R U' L2 B2 L2 D' F R2 Lw' F L'",
        "D' Fw2 D Rw2 U2 Dw2 B D' R2 F' U' Uw2 B",
        "Fw2 Lw2 U' L2 F2 D' Bw2 Lw2 U D Fw2 D' B2 Rw2",
        "L2 B D' F R U R2 B2 D' R D2 L D2 L2 F2 R' L2 B' L B L2 B' L2 F",
    ),
)


class RankTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    def relay(self):
        c = self.cube
        base = Relay(
            Index(c, "cpu", 0),
            {k: Stage(c, k, 16, 1).eval() for k in "ape"},
            Outer(Stage(c, "z", 16, 1).eval()),
        )
        return Search(base, {k: Bridge(c, k, 16, 1).eval() for k in "ds"}, "joint")

    def rows(self):
        ids = np.array([7, 7])
        data = {
            "n": np.array(16),
            "seed": np.array(920318),
            "ids": ids,
            "roots": after_a(16, 920318)[ids],
            "counts": np.array([36, 28, 14, 2]),
            "keep": np.array(6),
        }
        for j, key in enumerate("dpez"):
            seq = np.full((2, LIMITS[key] + (5 if key == "z" else 0)), 36, np.uint8)
            for i, words in enumerate(WORDS):
                moves = self.cube.moves(words[j])
                seq[i, : len(moves)] = moves
            data[key] = seq
        return data

    @torch.inference_mode()
    def test_multiple_independent_exits(self):
        relay = self.relay()
        roots = torch.tensor(
            np.stack((HOME, self.cube.apply("Rw"), self.cube.apply("Rw")))
        )
        ids, words, states = exits(relay, roots, 64, 3)
        self.assertTrue(states.equal(replay(relay.idx, roots[ids], words)))
        self.assertEqual(int((ids == 0).sum()), 1)
        self.assertTrue((words[ids == 0] == 36).all())
        for i in (1, 2):
            select = ids == i
            self.assertGreaterEqual(int(select.sum()), 2)
            self.assertLessEqual(int(select.sum()), 3)
            self.assertEqual(len(states[select].unique(dim=0)), int(select.sum()))
            first = words[select, 0].sort().values
            self.assertIn(self.cube.moves("Rw")[0], first)
            self.assertIn(self.cube.moves("Rw'")[0], first)

    @torch.inference_mode()
    def test_dpe_costs_and_duplicate_protection(self):
        relay = self.relay()
        data = self.rows()
        ids, f, lengths = dataset(Path("."), relay, data)
        np.testing.assert_array_equal(ids, [7, 7])
        self.assertEqual(lengths.tolist(), [[19, 16, 16, 22], [19, 13, 14, 24]])
        for key in "pez":
            self.assertEqual(f[key].shape, (2, 32))
            self.assertTrue(torch.isfinite(f[key]).all())
        bad = data["d"].copy()
        bad[1] = bad[0]
        with self.assertRaisesRegex(ValueError, "repeated"):
            dataset(Path("."), relay, {**data, "d": bad})
        invalid = data["z"].copy()
        invalid[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dataset(Path("."), relay, {**data, "z": invalid})
        with self.assertRaisesRegex(ValueError, "IDs"):
            dataset(Path("."), relay, {**data, "ids": np.array([7, 6])})

    def test_split_and_masked_objective(self):
        ids = np.array([1, 1, 1, 3, 7, 7, 8, 8, 9, 9])
        left, right = pairs(ids)
        self.assertEqual(len(left), 6)
        np.testing.assert_array_equal(ids[left], ids[right])
        rows, valid = split(ids, ids % 10 < 8, "cpu")
        self.assertEqual(valid.sum(1).tolist(), [3, 2])
        self.assertEqual(np.unique(ids[rows]).tolist(), [1, 7])
        self.assertEqual(split(ids, ids % 10 == 8, "cpu")[0].tolist(), [[6, 7]])
        self.assertEqual(split(ids, ids % 10 == 9, "cpu")[0].tolist(), [[8, 9]])
        paid = torch.tensor([[19.0, 20.0, 21.0], [18.0, 19.0, 0.0]])
        total = torch.tensor([[80.0, 75.0, 73.0], [78.0, 75.0, 0.0]])
        correct = total - paid
        bad = torch.full_like(correct, 56.0)
        self.assertLess(
            loss(correct, paid, total, valid), loss(bad, paid, total, valid)
        )
        self.assertEqual(
            outcomes(total, valid, {"paid": paid, "oracle": total}),
            {"paid": 79.0, "oracle": 74.0},
        )
        original = loss(correct, paid, total, valid)
        correct[~valid] = -1.0e3
        self.assertEqual(loss(correct, paid, total, valid), original)

    def test_chooser_retains_shortest_and_sorted_costs(self):
        ranker = Ranker(None, {})
        rows = torch.arange(5)
        cost = torch.tensor([3, 5, 4, 0, 9])
        predicted = torch.tensor([2.0, 1.0, 0.0, 12.0, 0.0])
        stats = {"evals": 0}
        with patch.object(ranker, "predict", return_value=predicted):
            picked = ranker.choose((rows, rows, rows, cost), "p", 4, stats)
            self.assertEqual(picked[0].tolist(), [3, 0, 2, 1])
            self.assertEqual(picked[-1].tolist(), [0, 3, 4, 5])
            self.assertEqual(stats["evals"], 20)
            raw = ranker.choose((rows, rows, rows, cost), "p", 2, stats, scale=0)
            self.assertEqual(raw[0].tolist(), [3, 0])
            self.assertEqual(stats["evals"], 20)

    @torch.inference_mode()
    def test_projected_installation(self):
        base = self.relay()
        with tempfile.TemporaryDirectory() as tmp:
            archive = {}
            for key in "pez":
                for name, v in Forecast().state_dict().items():
                    archive[key + "_" + name] = v.numpy()
            np.savez(Path(tmp) / "rank5.npz", **archive)
            weights: dict = {}
            base.models.pop("s").export(weights)
            np.savez(Path(tmp) / "bridge-s.npz", **weights)
            solver = configure(base, tmp)
            ranker = solver.suffix_ranker
            for n in (5, 6, 9, 20):
                g = Geometry(n)
                x = torch.tensor(g.home[g.project(1)][None])
                for key in "pez":
                    self.assertTrue(torch.isfinite(ranker.predict(x, key)).all())
            result = solver.solve(
                HOME, width=16, keep=2, frames=True, shared=True, refine=True
            )
            self.assertEqual(result["moves"], 0)
            self.assertEqual(set(result["rank"]), set("pez"))
            self.assertEqual(result["rank"]["p"], [2, 2])
            stats: dict = {"evals": 0}
            source = (
                torch.tensor(HOME).expand(6, -1),
                torch.zeros(6, dtype=torch.long),
                torch.full((6, 32), 36, dtype=torch.uint8),
                torch.zeros(6, dtype=torch.long),
            )
            picked = solver.transition(source, "d", 16, 2, 0, 8, stats)
            self.assertEqual(len(picked[0]), 2)
            self.assertEqual(stats["rank"]["p"], [6, 2])
            self.assertEqual(stats["evals"], 24)
            with self.assertRaisesRegex(ValueError, "fresh"):
                configure(solver, tmp)


if __name__ == "__main__":
    unittest.main()
