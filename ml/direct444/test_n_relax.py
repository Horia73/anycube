import unittest

import numpy as np
import torch
from n_band import Band
from n_contacts import Contact, source
from n_front import colour_choices, same_axes
from n_generic import steps
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import Inner
from n_palette import Palette, coverage
from n_relax import configure
from n_staged import stage


class RelaxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_delayed_palettes(self):
        g = Geometry(6)
        p = Palette(g, "cpu", "factor")
        root = g.apply("3Fw 3Uw' R2 Lw B")
        source = (torch.tensor(root)[None], torch.tensor([3]))
        first = colour_choices(source, p.roots(None))
        stats: dict = {}
        second = p.choose(first, stats)
        self.assertEqual(stats["palette"], [3, 3, 0])
        self.assertEqual(coverage(second[0].numpy(), g.colors), [6, 3, 3])
        # Both specialists before U/D use only R/L membership.
        self.assertTrue(
            torch.equal(
                second[0] % 3 == 1, (first[0] % 3 == 1).repeat_interleave(2, dim=0)
            )
        )
        self.assertTrue((second[1] == 3).all())
        last, _ = colour_choices(
            second, same_axes(torch.tensor(g.colors, dtype=torch.uint8))
        )
        self.assertEqual(
            set(map(bytes, last.numpy())),
            set(map(bytes, g.colors.astype("u1")[:, root])),
        )
        for y in last.numpy():
            for k in (1, 2):
                self.assertEqual(g.sign(y, k), g.sign(root, k))
            g.verify(y, "B' Lw' R2 3Uw 3Fw'")
        obs = Palette(g, "cpu", "observe")
        self.assertIs(obs.choose(second, stats), second)
        for opts in ["factor", "axes,expand,observe"]:
            with self.assertRaises(ValueError):
                configure(None, g, opts, {}, None)
        with self.assertRaises(ValueError):
            configure(None, Geometry(7), "axes,factor", {}, None)

    @torch.inference_mode()
    def test_loose_goal(self):
        g = Geometry(6)
        model = Together(g, "t", 32, 1).eval()
        sampler = Backwards(g, "cpu")
        x, p, m, _ = sampler.draw(128, torch.Generator().manual_seed(7))
        y = x[:128].gather(1, sampler.moves[m[:128]])
        self.assertTrue(model.done(y, p[:128]).all())
        strict = Inner(g, "q", 32, 1)
        self.assertFalse(strict.done(y, p[:128]).any())
        archive: dict = {}
        model.export(archive)
        restored = Together.load(g, "t", archive)
        torch.testing.assert_close(restored(x, p), model(x, p))
        # The central 2x2 has become a single colour. Every pair of
        # inner edge stickers and each oblique strip collapse identically.
        a = g.grid
        for axis in (1, 2):
            u, v = np.take(a, [2, 3], axis=axis).swapaxes(0, axis)
            self.assertTrue(torch.equal(y[:, u.flatten()], y[:, v.flatten()]))

    @torch.inference_mode()
    def test_alternate_contacts_change_no_goal(self):
        for n in (7, 8, 9):
            g = Geometry(n)
            net = Contact(g, str(n), 32, 1)
            ref = Inner(g, "q", 32, 1) if n == 7 else Band(g, str(n), 32, 1)
            x, p, m, _ = source(g, "cpu").draw(32, torch.Generator().manual_seed(88))
            y = x[:32].gather(1, torch.tensor(g.perm, dtype=torch.long)[m[:32]])
            self.assertTrue(net.done(y, p[:32]).all())
            self.assertTrue(torch.equal(ref.done(x, p), net.done(x, p)))
            self.assertEqual(net(x, p)[1].shape, (len(x), len(g.perm)))

    def test_rotation_signs(self):
        for n in (6, 8, 10):
            g = Geometry(n)
            x = g.apply("3Fw 3Uw' R2 Lw B")
            roots = torch.tensor([x.tolist(), g.home.tolist()], dtype=torch.uint8)
            colors = torch.tensor(g.colors, dtype=torch.uint8)
            self.assertEqual(len(same_axes(colors)), 4)
            states, ids = colour_choices((roots, torch.arange(2)), colors)
            self.assertEqual(ids.tolist(), [0] * 24 + [1] * 24)
            for i, y in enumerate(states.numpy()):
                g.verify(y, "B' Lw' R2 3Uw 3Fw'" if i < 24 else "")
                for k in range(1, n // 2):
                    self.assertEqual(g.sign(y, k), g.sign(roots[ids[i]].numpy(), k))

    def test_joint_schedule(self):
        for n in (8, 9, 10, 15, 20):
            old = list(steps(n))
            new = list(steps(n, True))
            if n % 2 == 0:
                self.assertEqual(old[:-2], new[:-1])
                self.assertEqual((old[-2][0], old[-1][0]), ("q", "r"))
                self.assertEqual(new[-1], ("t", old[-1][1]))
            else:
                self.assertEqual(old, new)

    def test_early_native_cut(self):
        for n in (6, 7, 8, 9, 10):
            g = Geometry(n)
            for frame in g.colors if n % 2 == 0 else g.colors[:1]:
                root = frame[g.apply("U 3Rw")].astype("uint8")
                cut, x = stage(g, root, "3Rw' U'")
                self.assertEqual(cut, 1)
                g.verify(x, "U'")


if __name__ == "__main__":
    unittest.main()
