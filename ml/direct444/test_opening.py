import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from opening import Bank, Opening, Stream, objective
from opening_data import facelets, key_orbits, packed, split
from pair_model import PairNet
from pair_quota import wing_parity
from test_cube import GEOMETRY


def from_solution(cube, word):
    x = SOLVED
    for move in reversed(word.split()):
        x = x[np.argsort(cube.raw[cube.names.index(move)])]
    cube.verify(x, word)
    return x


class OpeningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)
        self.words = [
            "R' U Lw F Fw2 D F2 U",
            "B2 L Dw' F U B2 Uw2 D B'",
            "Rw B U Fw' L Rw2 F R",
        ]
        self.states = np.stack([from_solution(self.cube, w) for w in self.words])
        self.moves = [
            [self.cube.names.index(m) for m in word.split()] for word in self.words
        ]

    def test_packed(self):
        c = self.cube
        a = packed(c, self.states, self.moves)
        self.assertEqual(len(a), 72)
        bank = Bank(c, a, "cpu")
        for i, row in enumerate(a):
            code = row[row < 27]
            self.assertTrue(ALLOWED[code[:-1], code[1:]].all())
            np.testing.assert_array_equal(
                bank.root[i].numpy(), c.start(self.states[i % 3], i // 3)[0]
            )
        for x, p in zip(bank.x, bank.p):
            self.assertEqual(wing_parity(x.numpy()), int(p))
        bad = a.copy()
        bad[0, 0] = 27
        with self.assertRaises(ValueError):
            Bank(c, bad, "cpu")
        with self.assertRaises(ValueError):
            packed(c, self.states[::-1], self.moves)

    def test_merge_and_cancel(self):
        c = self.cube
        words = ["R L R' U", "Dw Dw2 B", "U R R' U'"]
        paths = packed(
            c,
            np.stack([from_solution(c, w) for w in words]),
            [[c.names.index(m) for m in w.split()] for w in words],
        )
        np.testing.assert_array_equal(
            (paths < 27).sum(1).reshape(24, -1), np.tile([2, 2, 0], (24, 1))
        )

    def test_split(self):
        c = self.cube
        rows = list(zip(self.states, self.words))
        other = facelets(
            "U" * 16 + "R" * 16 + "F" * 16 + "D" * 16 + "L" * 16 + "B" * 16
        )
        train, val = split(c, rows, other[None], 1, 20)
        self.assertEqual((len(train), len(val)), (2, 1))
        rotated = c.start(self.states[1], 9)[0][c.frames[5]]
        self.assertEqual(key_orbits(c, self.states)[1], key_orbits(c, rotated[None])[0])
        with self.assertRaises(ValueError):
            split(c, rows, rotated[None], 1, 20)
        with self.assertRaises(ValueError):
            split(c, rows + [rows[0]], other[None], 1, 20)

    def test_generated_and_real_steps(self):
        c = self.cube
        bank = Bank(c, packed(c, self.states, self.moves), "cpu")
        n = 16
        gen = Stream(c, "cpu", bank)
        x, p, q, w, m, bad = gen.draw_prefixes(n, 8913)
        self.assertTrue(torch.equal(m, bad))
        self.assertTrue(torch.equal(x, gen.draw_prefixes(n, 8913)[0]))
        for i in range(28):
            part = slice(i * n, (i + 1) * n)
            self.assertTrue((q[part] == max(0, i - 11)).all())
            self.assertTrue((w[part] > q[part]).all())
            after = x[part].gather(1, gen.perm[m[part]])
            if i == 0:
                self.assertTrue((after == gen.solved).all())
            elif i == 12:
                self.assertTrue((after[1::2] == x[(i - 1) * n + 1 : i * n : 2]).all())
                for state in after[::2]:
                    self.assertTrue(((state == bank.ends).all(1)).any())
            else:
                self.assertTrue((after == x[(i - 1) * n : i * n]).all())
            for state, par in zip(x[part], p[part]):
                self.assertEqual(wing_parity(state.numpy()), int(par))

    @torch.inference_mode()
    def test_features_export_and_preferences(self):
        c = self.cube
        bank = Bank(c, packed(c, self.states, self.moves), "cpu")
        old = PairNet(c, 32, 1).eval()
        hard = bank.mine(old)
        self.assertGreater(len(hard), 0)
        x, p, q, w, m, bad = bank.examples(hard)
        self.assertTrue((bad != m).all())
        model = Opening(32, 1).eval()
        inputs = torch.tensor(np.vstack([SOLVED, c.apply("R2 D U L'"), c.apply("Uw")]))
        rep = model.features(inputs, torch.tensor([0, 0, 1]))
        self.assertTrue(torch.equal(rep[0], rep[1]))
        self.assertFalse(torch.equal(rep[1], rep[2]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            model.export(path)
            check = Opening.load(path, "cpu")
            torch.testing.assert_close(check(x, p), model(x, p))
        logits = torch.zeros(len(x), 27)
        first = objective((q, w, logits), q, w, m, bad)
        logits.scatter_(1, m[:, None], 1)
        self.assertLess(float(objective((q, w, logits), q, w, m, bad)), float(first))
