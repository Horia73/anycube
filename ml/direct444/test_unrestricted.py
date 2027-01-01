import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from cuda444.quota_sweep import PLAN, eligible, partitions, sweep
from deferred_opening import Deferred
from pair_quota import Q, Quota, wing_parity
from test_cube import GEOMETRY
from unrestricted import FreeGuide, Profile, Switch


class OpeningStub:
    through = 29

    def __call__(self, x, parity, depth, other, goal):
        return torch.zeros(len(x)), torch.arange(27).float().repeat(len(x), 1) / 10


class OuterStub:
    def __call__(self, x):
        self.input = x
        return torch.ones(len(x)), torch.zeros(len(x), 27)


class FreeTests(unittest.TestCase):
    cube: Cube
    bounds: Quota

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)
        cls.bounds = Quota(cls.cube, "cpu")

    def test_partition_schedule_and_limit(self):
        for plan in PLAN.values():
            self.assertAlmostEqual(sum(fraction for _, fraction in plan), 1)
            for at, _ in plan:
                front, part = next(partitions(at, True))
                self.assertEqual(len(front), at - 16)
                self.assertIn(part, range(567))
        prefix = "Uw " * 18
        self.assertTrue(eligible(prefix + "Rw Dw Fw' Lw2 Bw2", 23))
        self.assertFalse(eligible(prefix + "Rw Dw Fw' Lw", 30))
        self.assertFalse(eligible(prefix + "Rw Dw Fw'", 20))

    def test_sweep_charges_front_moves(self):
        c = self.cube
        state = c.apply("F U'")

        def collect(x, groups, deadline, **kw):
            np.testing.assert_array_equal(x, c.apply("F"))
            return {27: (np.zeros(1), None)}

        def improve(position, entries, best, target, deadline):
            self.assertEqual(target, 37)
            return "F'"

        engine = SimpleNamespace(
            cube=c,
            stage=SimpleNamespace(joint=lambda *args, **kwargs: {}),
            twin=SimpleNamespace(collect=collect),
            improve=improve,
        )
        gate = SimpleNamespace(reset=lambda x: None, counts=[])
        with patch(
            "cuda444.quota_sweep.partitions", return_value=[((c.names.index("U"),), 42)]
        ):
            word, _, logs = sweep(engine, gate, state, 10, "retry", lambda: 0)
        self.assertEqual(word, "U F'")
        self.assertEqual(logs[0]["hit"], [1, 28, 2])

    def test_switch(self):
        left = OpeningStub()

        def right(*args):
            v, l = left(*args)
            return v + 4, l + 8

        m = Switch(left, right, 8, 0.5)
        for depth, added in ((7, 2), (8, 0)):
            x = torch.tensor(SOLVED[None])
            v, l = m(x, None, depth, None, None)
            self.assertEqual(v.item(), added)
            self.assertEqual(l[0, 0].item(), 2 * added)

    def test_schedule(self):
        n = 64
        source = Deferred(self.cube, "cpu")
        batch = source.draw_prefixes(n, 19)
        other = source.draw_prefixes(n, 19)
        for a, b in zip(batch, other, strict=True):
            torch.testing.assert_close(a, b)
        x, p, d, w, m = [a.numpy().reshape(27, n, *a.shape[1:]) for a in batch]
        np.testing.assert_array_equal(Q[m[:9]].sum(0), np.arange(n) % 4)
        self.assertTrue(((m[0] >= 18) & (m[0] % 3 == 1)).all())
        self.assertTrue(ALLOWED[m[1:], m[:-1]].all())
        self.assertTrue(Q[m[9:]].any())
        for i in range(27):
            prev = x[i - 1] if i else np.tile(SOLVED, (n, 1))
            pred = np.take_along_axis(x[i], self.cube.perm[m[i]], axis=1)
            np.testing.assert_array_equal(pred, prev)
            self.assertTrue((w[i] == i + 1).all())
            self.assertTrue((d[i] == max(0, i + 1 - 9)).all())
            self.assertEqual(p[i, 0], wing_parity(x[i, 0]))

    def test_expert_is_local_and_preserves_wide_mass(self):
        c = self.cube
        x = torch.tensor(
            np.stack((c.apply("R2 F D'"), c.apply("Uw"), SOLVED[c.frames[9]]))
        )
        p = torch.tensor([wing_parity(r.numpy()) for r in x])
        before = x.clone()
        guide = OpeningStub()
        outer = OuterStub()
        expert = FreeGuide(guide, self.bounds, outer)
        score, logits = expert(x, p, 21, None, None)
        _, baseline = guide(x, p, 21, None, None)
        torch.testing.assert_close(
            outer.input, torch.stack((x[0], torch.tensor(SOLVED)))
        )
        torch.testing.assert_close(x, before)
        torch.testing.assert_close(score, torch.tensor([0.75, 0, 0.75]))
        torch.testing.assert_close(logits[1], baseline[1])
        torch.testing.assert_close(
            logits.softmax(1)[:, 18:], baseline.softmax(1)[:, 18:]
        )
        self.assertTrue(torch.isfinite(logits).all())
        score, logits = FreeGuide(guide, self.bounds, bias=1.5)(x, p, 21, None, None)
        self.assertTrue(torch.isfinite(score).all() and torch.isfinite(logits).all())
        self.assertTrue((logits != baseline).any())

    def test_observer_does_not_prune(self):
        probe = Profile(self.bounds)
        x = torch.tensor(np.stack([SOLVED, self.cube.apply("Rw")]))
        paths = torch.zeros((2, 29), dtype=torch.uint8)
        paths[0, :18] = 18
        paths[1, 18:22] = 18
        self.assertIsNone(probe(x, paths[:, :17]))
        self.assertFalse(probe.layers)
        self.assertIsNone(probe(x, paths))
        self.assertEqual(probe.layers[29].tolist(), [2, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
