import unittest
from types import SimpleNamespace

import numpy as np
import torch
from n_front import FullIndex
from n_geometry import Geometry
from n_model import SIGN
from six_return import rewind
from six_waves import entries, waves


class Uniform:
    def __init__(self, g):
        self.home = torch.tensor(g.home)
        self.n = len(g.perm)

    def done(self, x, sign):
        return (x == self.home).all(1)

    def __call__(self, x, sign):
        return torch.zeros(len(x)), torch.zeros(len(x), self.n)


def fixture(n, allowed):
    g = Geometry(n)
    idx = FullIndex(g, "cpu")
    pad = len(g.perm)
    idx.inv = torch.tensor([*(i // 3 * 3 + 2 - i % 3 for i in range(pad)), 0])
    mask = torch.zeros((pad + 1, pad), dtype=torch.bool)
    mask[:, allowed] = True
    eng = SimpleNamespace(
        idx=idx,
        allowed={"d": mask},
        models={"d": Uniform(g)},
        actions={"d": allowed},
        odd=torch.tensor(SIGN[:pad]),
    )
    return g, eng


def starts(g, root, paths):
    pad = len(g.perm)
    trace = torch.full((len(paths), 16), pad, dtype=torch.uint8)
    states = []
    for i, word in enumerate(paths):
        x = root
        for j, k in enumerate(word):
            x = x[g.perm[k]]
            trace[i, j] = k
        states.append(x)
        trace[i, -1] = i
    return (
        torch.tensor(np.stack(states)),
        torch.tensor(
            [g.sign(x, 1) + (2 * g.sign(x, 2) if g.n == 6 else 0) for x in states]
        ),
        trace,
        torch.tensor(list(map(len, paths))),
    )


class WaveTests(unittest.TestCase):
    def test_six_rewind(self):
        g, e = fixture(6, [2])
        root = g.apply("3Uw Rw'")
        paths = [[36, 21, 4, 0], [36, 21, 4, 1], [18], []]
        source = starts(g, root, paths)
        x, p, trace, cost = rewind(e, source, 2)
        self.assertEqual(cost.tolist(), [0, 2])
        for i, k in enumerate(cost.tolist()):
            ids = trace[i, :k].tolist()
            self.assertEqual(ids, paths[int(trace[i, -1])][:k])
            y = g.apply(g.word(ids), root)
            self.assertTrue(np.array_equal(x[i].numpy(), y))
            self.assertEqual(int(p[i]), g.sign(y, 1) + 2 * g.sign(y, 2))
            self.assertTrue((trace[i, k:-1] == 54).all())

    def test_shorter_path_precedes_ready_goal(self):
        for size in (5, 6):
            turn = 18 if size == 5 else 36
            g, e = fixture(size, [turn + 2])
            root = g.home[g.perm[turn]]
            source = starts(g, root, [[0, 2, turn + 2], [], [3]])
            self.assertEqual(list(entries(source)), [0, 1, 3])
            stats: dict = {"evals": 0}
            x, p, trace, cost = waves(e, source, "d", 16, 1, 5, 8, stats)
            self.assertEqual(cost.tolist(), [1])
            self.assertEqual(trace[0, [0, -1]].tolist(), [turn + 2, 1])
            self.assertTrue(np.array_equal(x[0].numpy(), g.home))
            self.assertEqual(p.tolist(), [0])
            self.assertEqual(stats["admitted"]["d"], [3, 2, 3])

    def test_restarts_after_empty_layer_and_preserves_input(self):
        g, e = fixture(6, [2])
        root = g.home[g.perm[36]]
        source = starts(g, root, [[0], [2, 0, 38]])
        before = [v.clone() for v in source]
        _, _, trace, cost = waves(e, source, "d", 16, 1, 0, 5, {"evals": 0})
        self.assertEqual(cost.tolist(), [3])
        self.assertEqual(trace[0, [0, 1, 2, -1]].tolist(), [2, 0, 38, 1])
        for a, b in zip(before, source, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_cap_and_seam(self):
        g, e = fixture(5, [2])
        source = starts(g, g.home, [[0], [0, 2]])
        self.assertIsNone(waves(e, source, "d", 16, 1, 1, 0, {"evals": 0}))
        self.assertIsNone(
            waves(e, tuple(v[:1] for v in source), "d", 16, 1, 1, 2, {"evals": 0})
        )


if __name__ == "__main__":
    unittest.main()
