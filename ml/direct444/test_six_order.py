"""Symmetry checks using legal six-layer inputs and the actual stage predicates."""

import unittest

import numpy as np
import torch
from five_stages import WINGS5, H, Stage
from n_front import Projected
from n_geometry import Geometry
from n_joint import Together
from n_model import ACTIONS, Inner
from six_order import OrbitIndex, Representatives, groups


def transforms(g, x, key):
    return np.stack(
        [g.colors[c][x[g.frames[f]]] for f, choices in groups(g, key) for c in choices]
    ).astype("u1")


class SymmetryTests(unittest.TestCase):
    g: Geometry
    index: OrbitIndex

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.index = OrbitIndex(cls.g, "cpu")

    def test_complements(self):
        g = self.g
        for m in range(36, 45):
            # Same face notation power on the opposite half changes the whole
            # orientation. Check the identity on the 216 individual stickers.
            frame = g.perm[m + 9].argsort()[g.perm[m]]
            f = np.flatnonzero((g.frames == frame).all(1))
            self.assertEqual(len(f), 1)
            if m % 3 == 1:
                for k in "laubt":
                    self.assertIn(f[0], dict(groups(g, k)))
            elif m // 3 % 3 == 1:
                self.assertIn(f[0], dict(groups(g, "l")))
                self.assertNotIn(f[0], dict(groups(g, "u")))
            else:
                self.assertNotIn(f[0], dict(groups(g, "l")))

    def test_group_orders_and_legal_turns(self):
        g = self.g
        for key, total in zip("laubt", (64, 64, 16, 16, 4), strict=True):
            group = groups(g, key)
            self.assertEqual(sum(len(ids) for _, ids in group), total)
            acts = ACTIONS["q" if key == "t" else key]
            for f, _ in group:
                # A rotated turn is still available in this phase.
                p = g.frames[f]
                for m in acts:
                    moved = p.argsort()[g.perm[m][p]]
                    self.assertTrue((g.perm[acts] == moved).all(1).any())
        with self.assertRaises(ValueError):
            groups(Geometry(7), "a")

    def test_full_signature_and_ties(self):
        g = self.g
        rng = np.random.default_rng(5769)
        sites = g.project(1)[WINGS5[[0, 5, 10]]].ravel()
        for key in "lut":
            self.index.stage = key
            rep = self.index.by_stage[key]
            self.assertIsInstance(rep, Representatives)
            unique = 0
            for _ in range(18):
                root = g.apply(g.word(rng.integers(54, size=62)))
                options = transforms(g, root, key)
                data = torch.tensor(options)
                canon = rep(data).numpy()
                anchors = options[:, sites]
                best = min(map(tuple, anchors))
                self.assertTrue((canon[:, sites] == best).all())
                if (anchors == best).all(1).sum() == 1:
                    unique += 1
                    self.assertTrue((canon == canon[0]).all())
                    self.assertEqual(len(self.index.hash(data).unique()), 1)
            self.assertGreater(unique, 10)
            # Changing interior colours leaves the wing-based map identical.
            # The full state has to affect the key even in this case.
            altered = root.copy()
            sites_in = g.grid[:, 1:-1, 1:-1].ravel()
            a = sites_in[0]
            b = next(j for j in sites_in if root[j] != root[a])
            altered[[a, b]] = altered[[b, a]]
            data = torch.tensor(np.stack((root, altered)))
            self.assertTrue(all(v[0] == v[1] for v in rep.maps(data)))
            self.assertEqual(len(self.index.hash(data).unique()), 2)

    def test_goal_and_wing_parities(self):
        g = self.g
        rng = np.random.default_rng(8454)
        g5 = Geometry(5)
        model: Projected | Inner
        for key in "laubt":
            if key in "ab":
                model = Projected(
                    Stage(g5, key, 32, 1).eval(), torch.tensor(g.project(1))
                )
            elif key == "t":
                model = Together(g, "t", 32, 1).eval()
            else:
                model = Inner(g, key, 32, 1).eval()
            previous = ACTIONS["q" if key == "t" else key]
            preserve = {
                "l": ACTIONS["a"],
                "a": ACTIONS["u"],
                "u": ACTIONS["b"],
                "b": ACTIONS["q"],
                "t": H,
            }[key]
            cases = []
            for i in range(10):
                root = g.apply(
                    g.word(rng.choice(previous if i % 2 else preserve, size=29))
                )
                same = transforms(g, root, key)
                sign = np.array([g.sign(x, 1) + 2 * g.sign(x, 2) for x in same])
                self.assertTrue((sign == sign[0]).all())
                accepted = model.done(torch.tensor(same), torch.tensor(sign))
                self.assertTrue((accepted == accepted[0]).all())
                cases.append(bool(accepted[0]))
            self.assertEqual(set(cases), {False, True}, key)


if __name__ == "__main__":
    unittest.main()
