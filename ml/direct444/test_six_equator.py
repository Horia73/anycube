"""Legality and full replay for the two choices of P target."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_bridge import Bridge
from five_relay import Relay
from five_search import Index
from five_stages import E, G, Stage
from n_geometry import Geometry
from six_equator import Dual


class EquatorTest(unittest.TestCase):
    cube: Five
    base: Relay
    split: Bridge

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g = Geometry(5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "geometry.json"
            path.write_text(
                json.dumps(
                    {
                        "names": g.names,
                        "moves": g.perm.tolist(),
                        "frames": g.frames.tolist(),
                    }
                )
            )
            cls.cube = Five(path)
        cls.split = Bridge(cls.cube, "s", 16, 1)
        models = {k: Stage(cls.cube, k, 16, 1).eval() for k in "pe"}
        cls.base = Relay(Index(cls.cube, "cpu", radius=0), models, None)

    def test_group_and_split(self):
        r = Dual(self.base, 5)
        # Each rotation preserves G but changes the following allowed E turns.
        for f in r.rotation.unique():
            self.assertEqual(set(r.forward[f, G].tolist()), set(G))
            self.assertNotEqual(set(r.forward[f, E].tolist()), set(E))
        self.assertTrue(torch.equal(r.target[r.target[r.frames]], r.frames))
        rng = np.random.default_rng(954)
        roots = torch.tensor(
            np.stack(
                [
                    self.cube.apply(self.cube.word(row))
                    for row in rng.choice(G, size=(128, 40))
                ]
            )
        )
        for f in r.rotation.unique():
            x, _ = r.reframe(roots, None, f.expand(len(roots)))
            self.assertTrue(
                self.split.done(x, torch.zeros(len(x), dtype=torch.long)).all()
            )

    def test_transform_prefix_and_origin(self):
        rng = np.random.default_rng(974)
        for n in (5, 6):
            r = Dual(self.base, n)
            g = Geometry(n)
            frames = torch.arange(24)
            # Exercise all 36 moves, padding and both bytes of the origin ID.
            seq = np.stack([rng.permutation(36) for _ in frames])
            x = torch.tensor(
                np.stack([self.cube.apply(self.cube.word(row)) for row in seq])
            )
            paths = torch.full((24, 40 + r.metadata), 36, dtype=torch.uint8)
            paths[:, -1] = frames.byte()
            if n == 6:
                paths[:, -3] = 241
                paths[:, -2] = 205 + frames.byte()
            paths[:, :36] = torch.tensor(seq, dtype=torch.uint8)
            cost = torch.full((24,), 36)
            y, flags, trace, paid = r.expand((x, frames, paths, cost))
            self.assertEqual(len(y), 48)
            self.assertTrue((paid == 36).all() and (flags == 0).all())
            self.assertTrue((trace[:, 36:40] == 36).all())
            self.assertTrue(
                torch.equal(trace[24:, -r.metadata : -1], paths[:, -r.metadata : -1])
            )
            self.assertTrue(torch.equal(trace[24:, -1].long(), r.target))
            physical, moves = r.reframe(
                y, trace[:, :36], trace[:, -1].long(), undo=True
            )
            self.assertTrue(torch.equal(moves[24:], moves[:24]))
            self.assertTrue(torch.equal(physical[24:], physical[:24]))
            for origin, ids in zip(physical, moves, strict=True):
                replay = g.apply(g.word(ids.tolist()))
                self.assertTrue(np.array_equal(replay[g.project(1)], origin.numpy()))

    def test_immediate_second_equator_and_exit(self):
        for n in (5, 6):
            r = Dual(self.base, n)
            x = torch.tensor(self.cube.apply("Uw2")[None])
            start = torch.zeros(1, dtype=torch.long)
            self.assertFalse(r.models["p"].done(x, start).item())
            paths = torch.full((1, 4 + r.metadata), 36, dtype=torch.uint8)
            paths[:, -1] = 0
            stats = {"evals": 0}
            p = r.transition((x, start, paths, start), "p", 32, 1, 0, 0, stats)
            self.assertEqual(stats["equators"], [1, 2])
            self.assertEqual(p[-1].item(), 0)
            end, _, trace, cost = r.transition(p, "e", 32, 1, 0, 1, stats)
            self.assertEqual(cost.item(), 1)
            y, m = r.reframe(end, trace[:, :1], trace[:, -1].long(), undo=True)
            self.assertTrue(np.array_equal(y[0].numpy(), HOME))
            g = Geometry(n)
            g.verify(g.apply("Uw2"), g.word(m[0].tolist()))

    def test_duplicate_cost_and_distinct_metadata(self):
        r = Dual(self.base, 6)
        root = torch.tensor(self.cube.apply("Uw2")[None])
        paths = torch.tensor([[36, 36, 221, 130, 0]], dtype=torch.uint8)
        x, _, trace, _ = r.expand((root, torch.zeros(1), paths, torch.zeros(1)))
        trace[1, -2] = 250
        costs = torch.tensor([2, 1])
        y, _, keep, paid = r.expand((x, costs, trace, costs))
        self.assertEqual(len(y), 2)
        self.assertTrue((paid == 1).all())
        self.assertTrue((keep[:, -2] == 250).all())


if __name__ == "__main__":
    unittest.main()
