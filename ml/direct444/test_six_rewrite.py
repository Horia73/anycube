"""Small physical checks for the fixed 32-case continuation experiment."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from five import Five
from five_relay import Outer, Relay
from five_search import Index
from five_stages import ACTIONS as PHASES
from five_stages import Stage
from n_front import FullIndex
from n_geometry import Geometry
from n_joint import Together
from n_model import ACTIONS, SIGN
from n_solve import Orbits
from nx_relay import configure
from six_rewrite import Lifts, alternate, combine, decode, panel, reopen, rewrite


class RewriteTest(unittest.TestCase):
    g: Geometry
    data: list
    lifts: Lifts

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.lifts = Lifts(cls.g, "cpu")
        cls.data = panel(Path(__file__).resolve().parents[2] / "bench")

    def test_paired_incumbents_and_colour_normalisation(self):
        self.assertEqual(len(self.data), 32)
        self.assertEqual(sum(r["moves"] for r in self.data), 3183)
        for i, row in enumerate(self.data):
            self.assertEqual(row["case"], i)
            x, seq = decode(self.g, row)
            np.testing.assert_array_equal(
                self.g.apply(self.g.word(seq), x), self.g.home
            )
        with self.assertRaisesRegex(ValueError, "move count"):
            decode(self.g, {**self.data[0], "moves": 1})
        with self.assertRaisesRegex(ValueError, "replay"):
            decode(self.g, {**self.data[0], "moves": 1, "word": "F"})

    def test_same_inner_permutations_through_every_turn(self):
        g = self.g
        core = self.lifts.core
        self.assertEqual(len(core), 96)
        np.testing.assert_array_equal(g.perm[:18, core], g.perm[18:36, core])
        self.assertTrue(np.all(np.sort(g.perm[:, core], axis=1) == np.sort(core)))
        seq = torch.tensor([1, 38, 30, 3, 44, 8])
        y = alternate(seq, torch.tensor([0, 2, 3, 5]), torch.arange(16))
        self.assertEqual(y.unique(dim=0).shape, (16, 6))
        self.assertTrue((y[:, [1, 4]] == seq[[1, 4]]).all())
        states = np.tile(np.arange(216), (len(y), 1))
        for m in y.numpy().T:
            states = np.take_along_axis(states, g.perm[m], axis=1)
        self.assertTrue((states[:, core] == states[0, core]).all())
        self.assertGreater(len(np.unique(states, axis=0)), 1)

    def test_reopening_accepts_odd_outer_wings(self):
        g = self.g
        prefix = np.array([g.names.index("R")])
        c = self.lifts.batch(g.home, prefix, "c", 1, {})
        d = self.lifts.batch(g.home, prefix, "d", 1, {})
        self.assertEqual(len(c[0]), 1)
        self.assertEqual(len(d[0]), 2)
        self.assertEqual([g.sign(x, 1) for x in d[0].numpy()], [0, 1])
        self.assertTrue(d[0][1].equal(torch.tensor(g.apply("Rw"))))

    @torch.inference_mode()
    def test_predecessors_and_anchored_T_replay(self):
        g = self.g
        x, seq = decode(g, self.data[0])
        cut = int(np.flatnonzero(seq >= 36)[-1]) + 1
        face = np.arange(54) // 3
        legal = (face[:, None] % 3 != face % 3) | (face[:, None] < face)
        valid = np.vstack((legal, np.ones(54, bool))) & np.isin(
            np.arange(54), ACTIONS["q"]
        )
        net = Together(g, "t", 16, 1).eval()
        front = SimpleNamespace(
            idx=FullIndex(g, "cpu"),
            colors=torch.tensor(g.colors, dtype=torch.uint8),
            models={"t": net},
            actions={"t": ACTIONS["q"]},
            odd=torch.tensor(SIGN),
            allowed={"t": torch.tensor(valid)},
        )
        engine = SimpleNamespace(front=front, lifts=self.lifts, g=g)
        stats: dict = {"evals": 0}
        batch = reopen(engine, x, seq, cut, 11, 8, 16, 8, stats)
        self.assertIsNotNone(batch)
        self.assertGreater(stats["reopen"]["lifts"], 1)
        self.assertTrue(net.done(batch[0], torch.zeros_like(batch[2])).all())
        for end, w, cost in zip(*batch, strict=True):
            turns = w[w != 54].numpy()
            self.assertEqual(len(turns), int(cost))
            actual = g.apply(g.word(turns), x)
            self.assertTrue((g.colors[:, actual] == end.numpy()).all(1).any())
            self.assertEqual(g.sign(actual, 1), 0)
            self.assertEqual(g.sign(actual, 2), 0)
        base = self.lifts.batch(x, seq[:cut], "c", 3, {})
        merged = combine(base, batch)
        self.assertTrue((merged[2].diff() >= 0).all())
        self.assertTrue(torch.equal(merged[2], (merged[1] != 54).sum(1)))

    @torch.inference_mode()
    def test_shorter_replay_and_miss_retain_verified_solution(self):
        g = self.g
        cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )
        common = Relay(
            Index(cube, "cpu", 1),
            {k: Stage(cube, k, 16, 1).eval() for k in PHASES},
            Outer(Stage(cube, "z", 16, 1).eval()),
        )
        engine = configure(Orbits(g, common), radius=1)
        engine.lifts = self.lifts
        x = g.apply("3Rw2")
        row = {
            "case": 4,
            "facelets": "".join("URFDLB"[v] for v in x),
            "word": "3Rw2 F F'",
            "moves": 3,
        }
        result = rewrite(engine, row, 32, 4, bits=0, rewind=0)
        self.assertEqual(result["gain"], 2)
        self.assertEqual(result["moves"], 1)
        g.verify(x, result["word"])
        with patch.object(engine, "reduce", return_value=None):
            missed = rewrite(engine, row, 32, 4, bits=0, rewind=0)
        self.assertEqual(missed["gain"], 0)
        self.assertIsNone(missed["candidate"])
        self.assertEqual(missed["word"], row["word"])
        for bad in ({"bits": 23}, {"slack": -1}, {"rewind": 31}):
            with self.assertRaisesRegex(ValueError, "invalid"):
                rewrite(engine, row, 32, 4, **bad)


if __name__ == "__main__":
    unittest.main()
