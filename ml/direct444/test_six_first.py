"""Exercise the merged L+A search and symmetry-preserving handoff to U+B."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from five_stages import Stage
from n_geometry import Geometry
from n_model import ACTIONS, Inner
from n_palette import Palette
from six_axes_joint import JointAxes
from six_axes_joint import configure as configure_axes
from six_first import First, Walks, configure, layout


class FirstTests(unittest.TestCase):
    g: Geometry
    model: First

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.model = First(cls.g, "l", 32, 1).eval()

    def test_exact_merge(self):
        g = self.g
        old_l = Inner(g, "l", 32, 1)
        old_a = Stage(Geometry(5), "a", 32, 1)
        sites = g.grid[:, 1:-1, 1:-1].ravel()
        roots = np.stack([g.home.copy() for _ in sites])
        roots[np.arange(len(sites)), sites] = np.where(g.home[sites] % 3 == 1, 0, 1)
        x = torch.tensor(np.vstack((roots, g.home[g.perm], g.home)))
        y = x[:, g.project(1)]
        for sign in range(4):
            p = torch.full((len(x),), sign)
            old = old_l.done(x, p) & old_a.done(y, p & 1)
            got = self.model.done(x, p)
            self.assertTrue(torch.equal(old, got))
            self.assertFalse(got[: len(sites)].any())
            self.assertTrue(got[-1].item())

    @torch.inference_mode()
    def test_first_axis_walks(self):
        g = self.g
        samples = Walks(g, "cpu")
        self.assertEqual(len(samples.first), 16)
        n = 64
        x, p, m, d = samples.draw(n, torch.Generator().manual_seed(778))
        self.assertEqual(self.model(x, p)[1].shape, (n * samples.length, 54))
        self.assertEqual(set(m.tolist()), set(ACTIONS["l"]))
        self.assertFalse(self.model.done(x[:n], p[:n]).any())
        self.assertEqual(
            p.tolist(), [g.sign(r, 1) + 2 * g.sign(r, 2) for r in x.numpy()]
        )
        before = torch.cat((samples.home[None].expand(n, -1), x[:-n]))
        self.assertTrue(torch.equal(x.gather(1, samples.moves[m]), before))
        self.assertTrue(
            torch.equal(d, torch.arange(1, samples.length + 1).repeat_interleave(n))
        )
        a, b = m[n:] // 3, m[:-n] // 3
        self.assertTrue(((a % 3 != b % 3) | (a < b)).all())

    def test_palette_and_ring_invariance(self):
        g = self.g
        sites, left, right = layout(g)
        self.assertEqual(len(sites), 96)
        self.assertEqual(
            len(set(map(tuple, np.sort(np.column_stack((left, right)), axis=1)))), 576
        )
        x = torch.tensor(g.home[g.perm[ACTIONS["u"]]])
        self.assertTrue(self.model.done(x, torch.zeros(len(x), dtype=torch.long)).all())
        palette = Palette(g, "cpu", "factor")
        root = torch.tensor(g.apply("Rw Uw2 3Bw Lw' 3Fw2 B2 Fw2"), dtype=torch.long)
        for choice in palette.first:
            first = choice[root]
            options = palette.second[:, first.long()]
            features = self.model.features(options, torch.tensor([0, 3]))
            self.assertEqual(features.shape, (2, 672))
            self.assertTrue(torch.equal(features[0], features[1]))

    @torch.inference_mode()
    def test_chained_configuration(self):
        with tempfile.TemporaryDirectory() as td:
            for name, net in (
                ("axes6", JointAxes(self.g, "u", 32, 1)),
                ("first6", self.model),
            ):
                archive: dict = {}
                net.export(archive)
                np.savez(Path(td) / (name + ".npz"), **archive)
            palette = Palette(self.g, "cpu", "factor")
            front = SimpleNamespace(
                g=self.g,
                keys="laubt",
                actions=ACTIONS,
                idx=SimpleNamespace(device="cpu"),
                models={},
                palette=palette,
            )
            with self.assertRaises(ValueError):
                configure(front, td)
            configure_axes(front, td)
            configure(front, td)
            self.assertEqual(front.keys, "lut")
            self.assertIs(front.palette, palette)
            self.assertEqual(set(front.models), {"l", "u"})
            x = torch.tensor(self.g.home[None])
            p = torch.tensor([3])
            self.assertTrue(
                torch.equal(front.models["l"](x, p)[0], self.model(x, p)[0])
            )
            self.assertFalse(front.models["u"].done(x, p).item())
            with self.assertRaises(ValueError):
                configure(front, td)
        with self.assertRaises(ValueError):
            First(Geometry(7))


if __name__ == "__main__":
    unittest.main()
