import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, INVERSE, LEGAL, Five, Net5
from five_bench import check
from five_search import Index
from five_train import Walk, replay


class FiveTest(unittest.TestCase):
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
        r = {
            "case": 0,
            "id": hashlib.sha256(inputs[0].tobytes()).hexdigest(),
            "results": {"m": {"word": "U'", "moves": 1}},
            "config": config,
        }
        check(r, c, inputs, 0, config)
        r["results"]["m"]["word"] = "Uw'"
        with self.assertRaises(ValueError):
            check(r, c, inputs, 0, config)
