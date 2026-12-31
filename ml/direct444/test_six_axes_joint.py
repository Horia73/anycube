"""Tests for the joint 6x6 axis goal, reverse labels and solver integration."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from five_stages import Stage
from n_geometry import Geometry
from n_model import ACTIONS, Inner
from six_axes_joint import JointAxes, Walks, configure, layout


class JointAxisTests(unittest.TestCase):
    g: Geometry
    model: JointAxes

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.model = JointAxes(cls.g, "u", 32, 1).eval()

    def test_exact_axis_goal(self):
        g = self.g
        # The conjunction of old L/A/U/B checks gives all 96 centre axes.
        old_l, old_u = [Inner(g, key, 32, 1) for key in "lu"]
        old_a, old_b = [Stage(Geometry(5), key, 32, 1) for key in "ab"]
        sites = g.grid[:, 1:-1, 1:-1].ravel()
        roots = np.stack([g.home.copy() for _ in range(len(sites) + 1)])
        roots[np.arange(len(sites)), sites] = (g.home[sites] + 1) % 6
        roots = np.vstack((roots, g.home[g.perm]))
        x = torch.tensor(roots)
        v = x[:, g.project(1)]
        for p in range(4):
            parity = torch.full((len(x),), p)
            expected = (
                old_l.done(x, parity)
                & old_a.done(v, parity & 1)
                & old_u.done(x, parity)
                & old_b.done(v, parity & 1)
            )
            got = self.model.done(x, parity)
            self.assertTrue(torch.equal(expected, got))
            self.assertFalse(got[: len(sites)].any())
            self.assertEqual(got[len(sites)].item(), p == 0)

    @torch.inference_mode()
    def test_reverse_labels(self):
        g = self.g
        samples = Walks(g, "cpu")
        n = 48
        x, p, m, d = samples.draw(n, torch.Generator().manual_seed(727))
        self.assertEqual(self.model(x, p)[1].shape, (n * samples.length, 54))
        self.assertTrue(np.all(np.isin(m.numpy(), ACTIONS["u"])))
        self.assertFalse(self.model.done(x[:n], p[:n]).any())
        self.assertEqual(set(p.tolist()), {0, 1, 2, 3})
        self.assertEqual(
            p.tolist(), [g.sign(r, 1) + 2 * g.sign(r, 2) for r in x.numpy()]
        )
        before = torch.cat((samples.home[None].expand(n, -1), x[:-n]))
        self.assertTrue(torch.equal(x.gather(1, samples.moves[m]), before))
        self.assertTrue(
            torch.equal(d, torch.arange(1, samples.length + 1).repeat_interleave(n))
        )
        # Every learned inversion is in the solver's canonical ordering.
        a, b = m[n:] // 3, m[:-n] // 3
        self.assertTrue(((a % 3 != b % 3) | (a < b)).all())

    def test_target_invariance(self):
        g = self.g
        sites, left, right = layout(g)
        self.assertEqual(len(sites), 64)
        self.assertEqual(
            len(set(map(tuple, np.sort(np.column_stack((left, right)), axis=1)))), 288
        )
        rng = np.random.default_rng(998)
        x = g.home[g.perm[ACTIONS["q"]]]
        y = np.broadcast_to(g.home, x.shape)
        parity = torch.zeros(len(x), dtype=torch.long)
        self.assertTrue(self.model.done(torch.tensor(x), parity).all())
        for m in rng.choice(ACTIONS["u"], 25):
            x = x[:, g.perm[m]]
            y = y[:, g.perm[m]]
            self.assertTrue(
                torch.equal(
                    self.model.features(torch.tensor(x), parity),
                    self.model.features(torch.tensor(y), parity),
                )
            )
        identities = torch.tensor(np.broadcast_to(g.home, (4, len(g.home))).copy())
        self.assertEqual(
            self.model.features(identities, torch.arange(4)).unique(dim=0).shape,
            (4, 368),
        )

    @torch.inference_mode()
    def test_front_configuration(self):
        with tempfile.TemporaryDirectory() as td:
            archive: dict = {}
            self.model.export(archive)
            np.savez(Path(td) / "axes6.npz", **archive)
            front = SimpleNamespace(
                g=self.g,
                keys="laubt",
                actions=ACTIONS,
                idx=SimpleNamespace(device="cpu"),
                models={},
            )
            configure(front, td)
            self.assertEqual(front.keys, "laut")
            x = torch.tensor(self.g.home[None])
            p = torch.zeros(1, dtype=torch.long)
            self.assertTrue(
                torch.equal(front.models["u"](x, p)[0], self.model(x, p)[0])
            )
            with self.assertRaises(ValueError):
                configure(front, td)
        with self.assertRaises(ValueError):
            JointAxes(Geometry(7))


if __name__ == "__main__":
    unittest.main()
