"""Verify both action directions and exact centre-sensitive closure on the CPU."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from cube import INVERSE, SOLVED, Cube
from cuda444.g2geom import CT
from finish import Ball, Pool
from four_dual import Dual, join
from middle_search import convert
from test_cube import GEOMETRY


class Zero:
    """A radius-zero full-state lookup for tiny cases."""

    radius = 0
    device = "cpu"

    def __init__(self, cube):
        self.cube = cube

    def __call__(self, z, b, budget):
        ok = z == torch.tensor(SOLVED)
        ok[:, CT] = z[:, CT] == b[:, CT]
        return [(i, []) for i in ok.all(1).nonzero().flatten().tolist()]


class Script(torch.nn.Module):
    """Provide one confident side and one flat side for each beam depth."""

    def __init__(self, history=()):
        super().__init__()
        self.calls = 0
        self.history = history

    def forward(self, z, target=None):
        step, side = divmod(self.calls, 2)
        self.calls += 1
        logits = torch.zeros(len(z), 27)
        if step < len(self.history):
            direction, move = divmod(self.history[step], 27)
            if side == direction:
                logits[:, move] = 50
        return torch.zeros(len(z)), logits


class DualTests(unittest.TestCase):
    cube: Cube

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)

    def test_interleaving_including_wide_turns_on_both_sides(self):
        history = [27 + 24, 18, 27 + 5, 7]
        path = join(history, [])
        self.assertEqual(path, [18, 7, 3, 26])
        self.assertEqual(join([-1, *history], [10]), [18, 7, 10, 3, 26])
        state = SOLVED
        for m in INVERSE[path[::-1]]:
            state = state[self.cube.perm[m]]
        dual = Dual(Zero(self.cube), Script(history), full=True, right=27)
        word = dual.full_word(state, "", width=1, limit=4)
        self.assertIsNotNone(word)
        self.cube.verify(state, word)
        self.assertEqual(dual.stats["left"], 2)
        self.assertEqual(dual.stats["right"], 2)

    def test_every_hold_and_prefix_replay(self):
        for hold in range(24):
            state = self.cube.apply("Dw Rw' L")
            dual = Dual(Zero(self.cube), Script(), full=True)
            word = dual.full_word(state, "L'", width=2304, limit=3, hold=hold)
            self.assertIsNotNone(word)
            self.assertTrue(word.startswith("L' "))
            self.cube.verify(state, word)
            self.assertIsNone(
                dual.full_word(state, "L'", width=2304, limit=2, hold=hold)
            )

    def test_unmatched_centres_cannot_close(self):
        dual = Dual(Zero(self.cube), Script(), full=True)
        pair = torch.tensor(SOLVED).expand(3, 2, -1).clone()
        i, j = CT[[0, 8]]
        pair[1, 0, [i, j]] = pair[1, 0, [j, i]]
        pair[2, 1, [i, j]] = pair[2, 1, [j, i]]
        z, keys = dual.coordinates(pair)
        self.assertEqual(len(keys.unique()), 3)
        self.assertEqual(dual.b(z, pair[:, 1], 0), [(0, [])])
        self.assertIsNone(dual.full_word(pair[1, 0].numpy(), "", 8, 0))

    def test_outer_pool_depth_and_inverse(self):
        c = self.cube
        state = c.apply("R B2 F' U")
        reduced = c.apply("U' F", state)
        idx, data = convert(c, np.stack([state, reduced]))
        self.assertEqual(idx.tolist(), [0, 1])
        rows = np.zeros((2, 48), dtype=np.uint8)
        rows[:, 28:] = data
        rows[1, :3] = [2, c.names.index("U'"), c.names.index("F")]
        pool = Pool.from_rows(state, rows)
        dual = Dual(Ball(c, 1, "cpu"), Script())
        for hold in (0, 5, 21):
            for reverse in (False, True):
                word = dual.solve(pool, width=72, limit=4, reverse=reverse, hold=hold)
                self.assertIsNotNone(word)
                self.assertEqual(len(word.split()), 4)
                c.verify(state, word)
                self.assertIsNone(
                    dual.solve(pool, 72, limit=3, reverse=reverse, hold=hold)
                )

    def test_forward_control_and_settings(self):
        dual = Dual(Zero(self.cube), Script(), full=True, right=0)
        state = self.cube.apply("Fw B")
        result = dual.full_word(state, "", 1024, 2)
        self.cube.verify(state, result)
        self.assertEqual(dual.stats["right"], 0)
        with self.assertRaises(ValueError):
            Dual(Zero(self.cube), Script(), right=27)
        with self.assertRaises(ValueError):
            Dual(Zero(self.cube), Script(), blend=2)
        with self.assertRaises(ValueError):
            dual.solve(SimpleNamespace(), width=16)


if __name__ == "__main__":
    unittest.main()
