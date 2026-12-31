"""CPU checks for compact U search, inverse index, and supervised labels."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from n_geometry import Geometry
from n_model import INVERSE, SIGN
from n_uniform import pieces
from six_axes_joint import JointAxes
from six_self import checked
from six_uteacher import (
    LIMIT,
    PAD,
    Teacher,
    U,
    audit,
    generate,
    parity,
    projection,
    roots,
    rows,
)


class TeacherTests(unittest.TestCase):
    g: Geometry
    net: JointAxes

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.net = JointAxes(cls.g, "u", 32, 1).eval()

    @torch.inference_mode()
    def test_projected_turns_and_forward(self):
        g = self.g
        x = roots(g, 128, 91556)
        self.assertTrue(np.array_equal(x, roots(g, 128, 91556)))
        sites = self.net.sites.numpy()
        p = parity(g, x)
        self.assertEqual(set(p.tolist()), {0, 1, 2, 3})
        self.assertEqual(p.tolist(), [g.sign(r, 1) + 2 * g.sign(r, 2) for r in x])
        powers, moves = projection(g)
        self.assertEqual(len(set(powers.tolist())), 61)
        for orbit in pieces(g)[2]:
            self.assertTrue(
                np.all(((x[:, orbit] % 3) == 1) == (g.home[orbit] % 3 == 1))
            )
            slots = np.isin(sites, orbit)
            self.assertEqual((powers[slots] > 0).sum(), 15)
            self.assertTrue(np.all((x[:, sites[slots]] % 3 == 0).sum(1) == 8))
        for m in U:
            turned = x[:, g.perm[m]]
            self.assertTrue(np.array_equal(turned[:, sites], x[:, sites][:, moves[m]]))
            self.assertTrue(np.array_equal(parity(g, turned), p ^ SIGN[m]))
        teacher = Teacher(g, self.net, "cpu", 2)
        projected = teacher.evaluate(
            torch.tensor(x[:, sites] % 3 == 0), torch.tensor(p)
        )
        original = self.net(torch.tensor(x), torch.tensor(p))
        for v, w in zip(projected, original, strict=True):
            self.assertTrue(torch.equal(v, w))

    def test_reverse_radius_two_and_brute_distance(self):
        g = self.g
        net = self.net
        teacher = Teacher(g, net, "cpu", 2)
        # Exhaust every ordered pair of U moves, with no pruning.
        moves = g.perm[U]
        x = g.home[moves[:, moves]].reshape(-1, 216)
        p = parity(g, x)
        ids = torch.tensor(x[:, net.sites.numpy()] % 3 == 0)
        code = teacher.closing(ids, torch.tensor(p))
        self.assertTrue((code < 55**2).all())
        self.assertEqual(len(teacher.keys.unique()), 83)
        end = x.copy()
        path = teacher.decode(code).numpy()
        expected = np.full(len(x), 2)
        sites = g.grid[:, 1:-1, 1:-1].ravel()
        goal = g.home[sites] % 3
        for m in U:
            one = (x[:, g.perm[m, sites]] % 3 == goal).all(1) & (p == SIGN[m])
            expected[one] = 1
        expected[(x[:, sites] % 3 == goal).all(1) & (p == 0)] = 0
        self.assertTrue(np.array_equal(expected, (path != PAD).sum(1)))
        perm = np.vstack((g.perm, np.arange(216)))
        for m in path.T:
            end = np.take_along_axis(end, perm[m], axis=1)
        self.assertTrue(np.all(end[:, sites] % 3 == goal))
        self.assertFalse(parity(g, end).any())

    def test_teacher_data_audit_and_compatibility(self):
        g = self.g
        # A forced 2-move sample at radius one also exercises beam expansion.
        a = U[SIGN[U] != 0]
        x = g.home[g.perm[a][:, g.perm[0]]]
        with patch("six_uteacher.roots", return_value=x):
            data = generate(g, self.net, "cpu", len(x), 64, 3, 565, 1)
            self.assertEqual(len(data["ids"]), len(x))
            self.assertEqual(audit(data)["steps"], len(data["u_x"]))
            checked(g, "u", data, self.net)
            for key in ("paths", "u_x", "u_t", "u_w", "u_y", "lengths", "ids", "roots"):
                bad = data[key].copy()
                bad.flat[0] = 255 if bad.dtype == np.uint8 else -1
                with self.assertRaises((ValueError, IndexError)):
                    audit({**data, key: bad})

    def test_reject_bad_end(self):
        g = self.g
        x = g.home[g.perm[[21]]]
        words = np.full((1, LIMIT), PAD, dtype="u1")
        words[:, 0] = 0
        with self.assertRaises(ValueError):
            rows(g, x, words)
        words[:, 0] = INVERSE[21]
        self.assertEqual(rows(g, x, words)["lengths"].item(), 1)
        words[:, 2] = 0
        with self.assertRaises(ValueError):
            rows(g, x, words)
        with self.assertRaises(ValueError):
            Teacher(g, self.net, "cpu", 0)


if __name__ == "__main__":
    unittest.main()
