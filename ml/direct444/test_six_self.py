"""CPU-only checks of legal rollout labels, rotations and blended inference."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS, SIGN
from six_axes_joint import JointAxes, Walks
from six_self import MODELS, Samples, checked, configure, signs, weighted_loss


class SelfTests(unittest.TestCase):
    g: Geometry

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)

    def inputs(self, k):
        model = MODELS[k][0](self.g, k, 32, 1).eval()
        stream = torch.Generator().manual_seed(77892)
        source = Walks(self.g, "cpu") if k == "u" else Backwards(self.g, "cpu")
        x, p, m, t = source.draw(12, stream)
        w = torch.linspace(0.75, 1.25, len(t))
        data = {
            k + "_" + s: a.numpy() for s, a in zip("xytw", (x, m, t, w), strict=True)
        }
        arrays = checked(self.g, k, data, model)
        self.assertTrue(np.array_equal(arrays[1], p.numpy()))
        return model, data, Samples(self.g, k, arrays, "cpu")

    @torch.inference_mode()
    def test_symmetry_preserves_goals_and_moves(self):
        for k, count in (("u", 8), ("t", 24)):
            model, _, samples = self.inputs(k)
            self.assertEqual(len(samples.frames), count)
            self.assertEqual(
                set(
                    samples.actions[:, ACTIONS["u" if k == "u" else "q"]]
                    .flatten()
                    .tolist()
                ),
                set(ACTIONS["u" if k == "u" else "q"]),
            )
            ids = torch.arange(len(samples.x)).repeat_interleave(count)
            f = torch.arange(count).repeat(len(samples.x))
            x, p, y, t, w = samples.transform(ids, f)
            self.assertTrue(torch.equal(t, samples.t[ids]))
            self.assertTrue(torch.equal(w, samples.w[ids]))
            self.assertTrue(np.array_equal(p.numpy(), signs(self.g, x.numpy())))
            end = x.gather(1, torch.tensor(self.g.perm[y.numpy()], dtype=torch.long))
            one = t == 1
            self.assertTrue(
                model.done(end[one], p[one] ^ torch.tensor(SIGN[y[one].numpy()])).all()
            )
            self.assertTrue(
                torch.equal(end[~one], x[(ids[~one] - 12) * count + f[~one]])
            )
            self.assertEqual(samples.draw(33, torch.Generator())[0].shape, (33, 216))

    def test_reject_bad_labels(self):
        for k in "ut":
            model, data, _ = self.inputs(k)
            for name, bad in (
                ("t", -1),
                ("w", 0),
                ("w", np.nan),
                ("y", 54),
                ("y", 18),
                ("y", 0),
            ):
                broken = {s: v.copy() for s, v in data.items()}
                broken[k + "_" + name][0] = bad
                with self.assertRaises(ValueError):
                    checked(self.g, k, broken, model)
            data[k + "_x"][0] = self.g.apply("Uw")
            with self.assertRaises(ValueError):
                checked(self.g, k, data, model)

    def test_weighted_loss(self):
        v = torch.tensor([1.0, 4.0])
        logits = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
        moves = torch.tensor([1, 1])
        left = torch.tensor([1, 2])
        weights = torch.tensor([3.0, 1.0])
        loss = weighted_loss(v, logits, moves, left, weights)
        expected = (3 * np.log1p(np.exp(-2)) + np.log1p(np.exp(1)) + 0.35 * 1.5) / 4
        self.assertAlmostEqual(float(loss), expected, places=6)

    @torch.inference_mode()
    def test_configure_blend(self):
        g = self.g
        old_u = JointAxes(g, "u", 32, 1).eval()
        new_u = JointAxes(g, "u", 32, 1).eval()
        old_t = Together(g, "t", 32, 1).eval()
        new_t = Together(g, "t", 32, 1).eval()
        front = SimpleNamespace(g=g, keys="laut", models={"u": old_u, "t": old_t})
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            archive: dict = {}
            new_u.export(archive)
            new_t.export(archive)
            np.savez(folder / "adapted6.npz", **archive)
            configure(front, folder, blend=0.0)
            self.assertIs(front.models["u"], old_u)
            configure(front, folder, keys="u", blend=0.5)
            self.assertIs(front.models["t"], old_t)
            self.assertTrue(
                torch.allclose(
                    front.models["u"].state_dict()["body.0.weight"],
                    (
                        old_u.state_dict()["body.0.weight"]
                        + new_u.state_dict()["body.0.weight"]
                    )
                    / 2,
                )
            )
            configure(front, folder, keys="t")
            self.assertTrue(
                torch.equal(
                    front.models["t"].state_dict()["body.0.weight"],
                    new_t.state_dict()["body.0.weight"],
                )
            )
            with self.assertRaises(ValueError):
                configure(front, folder, keys="uu")
            with self.assertRaises(ValueError):
                configure(front, folder, blend=1.1)


if __name__ == "__main__":
    unittest.main()
