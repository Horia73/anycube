import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, INVERSE, LEGAL, Five, Net5
from five_bench import check
from five_relay import Relay
from five_search import Index
from five_stage_train import Samples
from five_stages import ACTIONS, RL, SIDE, WIDE_Q, E, G, Stage, center_orbit, wing_sign
from five_train import Walk, replay


class FiveTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five("target/direct555/geometry.json")

    def test_reverse(self):
        c = self.cube
        for i, p in enumerate(c.perm):
            self.assertTrue(np.array_equal(p[c.perm[INVERSE[i]]], np.arange(150)))
        for i, j in zip(*np.where(~LEGAL), strict=True):
            self.assertTrue(np.array_equal(c.perm[i, c.perm[j]], c.perm[j, c.perm[i]]))
        word = "R U Lw2 Rw B F2 Uw' L"
        x = c.apply(word)
        for k, r in enumerate(c.rotated(word)):
            self.assertTrue(
                np.array_equal(
                    c.apply(c.word(r)), c.colors[k, x[np.argsort(c.frames[k])]]
                )
            )

    def test_replay(self):
        c = self.cube
        paths = np.array([c.moves("U Rw L Bw2 D") + [36, 36]], np.uint8)
        x, d, q, w, m = replay(c, paths, "cpu")
        self.assertEqual(d.tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(q.tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(w.tolist(), [0, 1, 2, 3, 4])
        for i, state in enumerate(x):
            c.verify(state.numpy(), c.word(m[: i + 1].flip(0)))
        paths[0, 2] = 36
        with self.assertRaises(ValueError):
            replay(c, paths, "cpu")

    def test_walk(self):
        c = self.cube
        x, d, q, w, m = Walk(c, "cpu").draw(7, torch.Generator().manual_seed(7))
        self.assertTrue(torch.all((q <= w) & (w <= d)))
        for i in range(len(x)):
            before = HOME if d[i] == 1 else x[i - 7].numpy()
            self.assertTrue(np.array_equal(x[i].numpy()[c.perm[m[i]]], before))

    def test_index(self):
        c = self.cube
        idx = Index(c, "cpu", 2)
        x = c.apply("Rw' L2")
        self.assertEqual(idx.solve(None, x, 16, 2)["moves"], 2)
        self.assertIsNone(
            idx.lookup(
                x, idx.hash(idx.home[None]), torch.empty((1, 0), dtype=torch.uint8)
            )
        )
        self.assertEqual(
            [int(v) for v in idx.progress(torch.tensor(c.apply("D B2 F U R2")[None]))],
            [0] * 3,
        )
        net = Net5(c, 32, 1).eval()
        hard = c.apply("Lw D Bw' R2 U2")
        self.assertIsNone(idx.solve(net, hard, 1, 3)["word"])
        hit = idx.solve(net, c.apply("Lw F U"), 36, 3)
        self.assertEqual(hit["moves"], 3)
        self.assertEqual(hit["gap"], 2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "net.npz"
            net.export(path)
            copy = Net5.load(c, path, "cpu")
            for a, b in zip(net(idx.home[None]), copy(idx.home[None]), strict=True):
                torch.testing.assert_close(a, b)

    def test_resume(self):
        c = self.cube
        inputs = c.apply("U")[None]
        config = {"models": {"m": "id"}, "limit": 8}
        r: dict = {
            "case": 0,
            "id": hashlib.sha256(inputs[0].tobytes()).hexdigest(),
            "results": {"m": {"word": "U'", "moves": 1}},
            "config": config,
        }
        check(r, c, inputs, 0, config)
        r["results"]["m"]["word"] = "Uw'"
        with self.assertRaises(ValueError):
            check(r, c, inputs, 0, config)


class FiveStagesTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five("target/direct555/geometry.json")

    def test_stage_goals(self):
        c = self.cube
        stream = torch.Generator().manual_seed(941)
        for k in ACTIONS:
            stage = Stage(c, k, 32, 1).eval()
            x, p, move, _ = Samples(c, k, "cpu").draw(32, stream)
            before = x[:32].gather(1, torch.tensor(c.perm, dtype=torch.long)[move[:32]])
            self.assertTrue(stage.done(before, torch.zeros(32, dtype=torch.long)).all())
            self.assertEqual(stage(x, p)[1].shape, (len(x), 36))
            weights: dict = {}
            stage.export(weights)
            twin = Stage.load(c, k, weights)
            torch.testing.assert_close(stage(x, p), twin(x, p))

    def test_parity_and_subgroups(self):
        c = self.cube
        x = HOME.copy()
        p = 0
        for m in np.random.default_rng(42).integers(36, size=100):
            x = x[c.perm[m]]
            p ^= int(WIDE_Q[m])
            self.assertEqual(p, wing_sign(x))
        self.assertEqual(len(center_orbit(c, RL, G)), 432)
        self.assertEqual(len(center_orbit(c, SIDE, E)), 36)

    def test_relay(self):
        c = self.cube
        solver = Relay(
            Index(c, "cpu", 2),
            {k: Stage(c, k, 32, 1).eval() for k in ACTIONS},
            Net5(c, 32, 1).eval(),
        )
        start = c.apply("Rw")
        result = solver.solve(start, width=128, keep=8, extra=0, cap=4, attempts=8)
        self.assertIsNotNone(result["word"])
        c.verify(start, result["word"])
