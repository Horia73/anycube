"""Physical witnesses for the deferred 6x6 orbit."""

import unittest

import numpy as np
import torch
from five_stages import wing_sign
from n_geometry import Geometry
from n_joint import Together
from n_model import ACTIONS, SIGN
from six_axes_joint import JointAxes
from six_jump import Deferred


class JumpTests(unittest.TestCase):
    g: Geometry
    model: JointAxes
    x: torch.Tensor
    signs: torch.Tensor

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g = cls.g = Geometry(6)
        cls.model = JointAxes(g, "u", 32, 1).eval()
        states = np.stack(
            [g.apply(w) for w in ("", "Rw' Uw2 U2 Rw", "Rw' F2 U Rw Fw2 D Rw")]
        )
        cls.x = torch.tensor(states)
        cls.signs = torch.tensor([g.sign(x, 1) + 2 * g.sign(x, 2) for x in states])

    def test_strictly_more_legal_exits(self):
        new = Deferred(self.g, self.model, "cpu")
        self.assertEqual(self.signs.tolist(), [0, 0, 1])
        self.assertEqual(
            self.model.done(self.x, self.signs).tolist(), [True, False, False]
        )
        self.assertTrue(new.done(self.x, self.signs).all())
        self.assertFalse(new.done(self.x, self.signs ^ 2).any())
        capped = Deferred(self.g, self.model, "cpu", limit=2)
        self.assertEqual(capped.done(self.x, self.signs).tolist(), [True, False, True])
        self.assertEqual(
            [wing_sign(y) for y in self.x.numpy()[:, self.g.project(1)]], [0, 0, 1]
        )

    def test_every_t_turn_preserves_the_new_target(self):
        g = self.g
        goal = Deferred(g, self.model, "cpu")
        for m in ACTIONS["q"]:
            x = self.x[:, g.perm[m]]
            self.assertTrue(goal.done(x, self.signs ^ int(SIGN[m])).all())
        for move in ("Rw", "Fw", "3Uw"):
            x = torch.tensor(g.apply(move)[None])
            self.assertFalse(goal.done(x, self.signs[:1]).item())

    @torch.inference_mode()
    def test_only_the_scorer_sees_an_artificial_orbit(self):
        jump = Deferred(self.g, self.model, "cpu", mask=True)
        snapshots = self.x.clone(), self.signs.clone()
        expected = self.model(self.x[:1], self.signs[:1])
        for a, b in zip(jump(self.x, self.signs), expected, strict=True):
            torch.testing.assert_close(a, b.expand_as(a))
        self.assertTrue(torch.equal(self.x, snapshots[0]))
        self.assertTrue(torch.equal(self.signs, snapshots[1]))
        model = Together(self.g, "t", 32, 1)
        altered = self.x.clone()
        altered[:, jump.outer] = jump.home[jump.outer]
        self.assertTrue(
            torch.equal(
                model.features(self.x, self.signs),
                model.features(altered, self.signs & 2),
            )
        )
        self.assertTrue(
            torch.equal(
                model.done(self.x, self.signs), model.done(altered, self.signs & 2)
            )
        )


if __name__ == "__main__":
    unittest.main()
