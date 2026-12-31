"""Exact E distances near the goal and full sticker replay of joins."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_relay import Relay
from five_search import Index
from five_stages import E, Stage
from n_geometry import Geometry
from six_equator import Dual
from six_meet import Meet, Table


class MeetTest(unittest.TestCase):
    cube: Five
    base: Relay
    table: Table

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
        models = {k: Stage(cls.cube, k, 16, 1).eval() for k in "pe"}
        cls.base = Relay(Index(cls.cube, "cpu", radius=0), models, None)
        cls.table = Table(cls.cube, "cpu", 5)

    def test_exact_neighborhood(self):
        # Exhaustive breadth-first comparison including narrow starts,
        # inverses, and commuting duplicates. No canonical move pruning.
        table = Table(self.cube, "cpu", 3)
        layer = torch.tensor(HOME[None])
        best: dict[int, int] = {}
        for depth in range(4):
            for key in table.coordinates(layer).tolist():
                best.setdefault(key, depth)
            if depth < 3:
                layer = layer[:, self.base.idx.moves[E]].reshape(-1, 150)
        first: dict[int, int] = {}
        for key, code in zip(table.keys.tolist(), table.codes.tolist(), strict=True):
            first.setdefault(key, (code.bit_length() + 3) // 4)
        self.assertEqual(first, best)

    def test_arbitrary_outer_state_and_multiple_exits(self):
        rng = np.random.default_rng(945)
        outer = self.cube.apply(self.cube.word(rng.integers(0, 18, 30)))
        words = [self.cube.word(m) for m in rng.choice(E, size=(512, 5))]
        x, y = (
            torch.tensor(np.stack([self.cube.apply(w, start) for w in words]))
            for start in (HOME, outer)
        )
        t = self.table
        self.assertTrue(torch.equal(t.coordinates(x), t.coordinates(y)))
        mask, hit, codes = t.probe(y)
        self.assertTrue(mask.all())
        result, turns = t.replay(y[hit], codes, self.base.idx)
        self.assertTrue(self.base.models["e"].done(result, hit).all())
        self.assertTrue(((turns == 36) | torch.isin(turns, torch.tensor(E))).all())
        # Several words for the same reduction can change the final 3x3.
        different = (result[1:] != result[:-1]).any(1)
        self.assertTrue(((hit[1:] == hit[:-1]) & different).any())

    def test_forward_beam_and_total_cost(self):
        r = Meet(self.base, 6, radius=1)
        g = Geometry(6)
        root = g.apply("Rw2 U Fw2")
        x = torch.tensor(root[g.project(1)][None])
        path = torch.full((1, 6), 36, dtype=torch.uint8)
        path[0, -3:] = torch.tensor([241, 252, 0])
        zero = torch.zeros(1, dtype=torch.long)
        stats = {"evals": 0}
        y, _, trace, paid = r.endgame((x, zero, path, zero), 512, 64, 2, 3, stats)
        self.assertGreater(stats["evals"], 0)
        self.assertEqual(int(paid[0]), 3)
        self.assertTrue((trace[:, -3:] == path[:, -3:]).all())
        for end, seq, cost in zip(y, trace, paid, strict=True):
            actual = g.apply(g.word(seq[: int(cost)].tolist()), root)
            self.assertTrue(np.array_equal(actual[g.project(1)], end.numpy()))
        self.assertTrue(r.models["e"].done(y, paid).all())

    def test_later_start_beats_immediate_hit(self):
        r = Meet(self.base, 6, radius=4)
        x = torch.tensor(np.stack([self.cube.apply("Fw2 D Lw2"), HOME]))
        paths = torch.full((2, 8), 36, dtype=torch.uint8)
        paths[:, -3:] = torch.tensor([[190, 201, 0], [172, 212, 0]])
        costs = torch.tensor([0, 1])
        y, _, trace, paid = r.endgame(
            (x, costs, paths, costs), 64, 1, 0, 5, {"evals": 0}
        )
        self.assertEqual(paid.tolist(), [1])
        self.assertEqual(trace[:, -3:].tolist(), [[172, 212, 0]])
        self.assertTrue(np.array_equal(y[0].numpy(), HOME))

    def test_dual_frames_and_metadata(self):
        for n in (5, 6):
            r = Meet(Dual(self.base, n), n, radius=3)
            x = torch.tensor(self.cube.apply("Uw2")[None])
            start = torch.zeros(1, dtype=torch.long)
            paths = torch.full((1, 1 + r.metadata), 36, dtype=torch.uint8)
            paths[:, -1] = 0
            stats = {"evals": 0}
            p = r.transition((x, start, paths, start), "p", 32, 1, 0, 0, stats)
            end, _, trace, paid = r.transition(p, "e", 32, 1, 0, 1, stats)
            self.assertEqual(paid.item(), 1)
            y, moves = r.reframe(end, trace[:, :1], trace[:, -1].long(), undo=True)
            self.assertTrue(np.array_equal(y[0].numpy(), HOME))
            g = Geometry(n)
            g.verify(g.apply("Uw2"), g.word(moves[0].tolist()))

    def test_replay_rejects_invalid_projection(self):
        # Tamper with a centre not part of the compressed key. A match
        # can never substitute for checking every centre and wing.
        x = torch.tensor(HOME[None])
        x[0, 32] = 4
        r = Meet(self.base, 5, radius=2)
        paths = torch.full((1, 5), 36, dtype=torch.uint8)
        zero = torch.zeros(1, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "validation"):
            r.endgame((x, zero, paths, zero), 8, 1, 0, 3, {"evals": 0})


if __name__ == "__main__":
    unittest.main()
