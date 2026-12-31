import unittest

import numpy as np
import torch
from five import HOME, Five
from five_join import Joined, Walk
from five_search import Index
from n_band import Band
from n_band import Samples as RowSamples
from n_generic import steps
from n_geometry import Geometry
from n_model import SIGN, Inner
from n_train import Samples


class NeuralNTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five("target/direct555/geometry.json")

    def test_geometry(self):
        g = Geometry(5)
        np.testing.assert_array_equal(self.cube.perm, g.perm)
        np.testing.assert_array_equal(self.cube.frames, g.frames)
        for n in (6, 7, 8, 9, 10, 12, 15, 20):
            g = Geometry(n)
            a = np.arange(len(g.perm))
            inv = a // 3 * 3 + 2 - a % 3
            np.testing.assert_array_equal(
                g.perm[a[:, None], g.perm[inv]],
                np.broadcast_to(np.arange(len(g.home)), g.perm.shape),
            )
            for k in range(1, (n - 1) // 2):
                loc = g.project(k)
                mapped = np.r_[0:18, 18 * k : 18 * k + 18]
                # Odd cubes have a fixed middle layer. On even cubes the
                # central two layers agree only after earlier reductions.
                if n % 2:
                    np.testing.assert_array_equal(
                        g.perm[mapped][:, loc], loc[self.cube.perm]
                    )
                else:
                    both = loc.reshape(6, 5, 5)[:, [0, 1, 3, 4]][
                        :, :, [0, 1, 3, 4]
                    ].ravel()
                    self.assertTrue(np.all(np.isin(g.perm[mapped][:, both], both)))
            g.verify(g.apply("3Rw Lw2 U'"), "U Lw2 3Rw'")
            sample = "3Fw 3Bw2 D2 D2 3Fw' 3Bw2 U' R Rw R2 Rw' R"
            self.assertEqual(g.simplify(sample), "U'")
            np.testing.assert_array_equal(g.apply(sample), g.apply(g.simplify(sample)))
            with self.assertRaises(ValueError):
                g.verify(g.home, "3Rw")

    def test_two_parities(self):
        for n in (6, 7):
            g = Geometry(n)
            x = g.apply("Fw U' 3Lw B2")
            base = g.sign(x, 1) + 2 * g.sign(x, 2)
            for m, p in enumerate(g.perm):
                y = x[p]
                self.assertEqual(g.sign(y, 1) + 2 * g.sign(y, 2), base ^ SIGN[m])

    def test_schedule(self):
        for n in range(6, 26):
            seq = list(steps(n))
            self.assertEqual(sum(k == "q" for k, _ in seq), n // 2 - 2)
            self.assertEqual(sum(k == "r" for k, _ in seq), int(n % 2 == 0))
            for key, which in seq:
                self.assertEqual(which, sorted(set(which)))
                self.assertEqual(which[-1], n - 1)
                self.assertIn(len(which), range(5, 10))
                if key.isdigit():
                    self.assertEqual(int(key), len(which))

    @torch.inference_mode()
    def test_training_targets(self):
        for n, keys, network in (
            (5, "jg", Joined),
            (6, "luqr", Inner),
            (7, "luq", Inner),
            (8, "8", Band),
            (9, "9", Band),
        ):
            g = self.cube if n == 5 else Geometry(n)
            for key in keys:
                model = network(g, key, 32, 1).eval()
                generator = (
                    RowSamples(g, "cpu")
                    if n >= 8
                    else Walk(g, key, "cpu")
                    if n == 5
                    else Samples(g, key, "cpu")
                )
                x, p, m, _ = generator.draw(16, torch.Generator().manual_seed(74))
                self.assertEqual(model(x, p)[1].shape, (len(x), len(g.perm)))
                y = x[:16].gather(
                    1,
                    generator.perm[m[:16]]
                    if isinstance(generator, RowSamples)
                    else generator.moves[m[:16]],
                )
                parity = (
                    p[:16]
                    if isinstance(generator, RowSamples)
                    else p[:16] ^ generator.odd[m[:16]]
                )
                self.assertTrue(model.done(y, parity).all())
                archive: dict = {}
                model.export(archive)
                copy = network.load(g, key, archive)
                torch.testing.assert_close(copy(x, p), model(x, p))

    def test_root_index_is_not_a_turn(self):
        idx = Index(self.cube, "cpu", 2)
        roots = torch.tensor(np.repeat(HOME[None], 310, axis=0))
        roots[36] = torch.tensor(self.cube.apply("F"))
        roots[309] = torch.tensor(self.cube.apply("L2"))
        ids = torch.tensor([36, 309])
        costs = torch.tensor([7, 5])
        hit = idx.solve(None, roots, 2, 2, initial=(roots[ids], ids[:, None], costs))
        self.assertEqual((hit["origin"], hit["word"], hit["moves"]), (309, "L2", 6))


if __name__ == "__main__":
    unittest.main()
