import os
import unittest
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, Five
from five_bridge import Bridge
from five_search import Index
from five_stages import WINGS5, H, wing_sign
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS
from six_deep import Deep, Walk
from six_forecast import Forecast
from six_label_check import measure
from six_rollouts import OuterTable, replay, staged
from six_select import Agreement, partitions, select


class TestSelection(unittest.TestCase):
    cube: Five
    g: Geometry

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )
        cls.g = Geometry(6)

    def test_virtual_sources(self):
        x = staged(50, 737)
        self.assertTrue(np.all(x[:, CENTRES] % 3 == HOME[CENTRES] % 3))
        self.assertTrue(np.all(np.sort(x, axis=1) == HOME))
        self.assertEqual(sum(map(wing_sign, x)), 0)
        self.assertTrue(np.array_equal(x, staged(50, 737)))

    def test_replay_lookup(self):
        idx = Index(self.cube, "cpu", radius=0)
        lookup = OuterTable(idx, 3)
        rng = np.random.default_rng(413)
        roots = torch.tensor(
            np.stack(
                [
                    self.cube.apply(self.cube.word(rng.integers(18, size=i % 4)))
                    for i in range(160)
                ]
            )
        )
        codes = lookup.closest(idx.hash(roots))
        self.assertTrue((codes < 37**3).all())
        solved = replay(idx, roots, lookup.decode(codes))
        self.assertTrue(torch.equal(solved, idx.home.expand_as(solved)))
        different = torch.tensor(self.cube.apply("Rw")[None])
        self.assertEqual(lookup.closest(idx.hash(different)).item(), 37**3)

    def test_quota_and_prefix_priority(self):
        cost = torch.tensor([5, 6, 5, 4, 8, 7, 9, 10, 9, 9, 12])
        est = torch.tensor([10, 8, 10, 10, 8, 8, 0, 1, 1, 3, 1])
        ids = select(cost, est, 4)
        self.assertEqual(set(ids.tolist()), {3, 6, 8, 7})
        self.assertTrue(torch.equal(cost[ids], cost[ids].sort().values))
        self.assertEqual(len(torch.unique(ids)), 4)
        self.assertEqual(select(cost, est, 1).item(), 3)
        self.assertEqual(len(select(cost, est, 20)), len(cost))

    @torch.inference_mode()
    def test_agreement_equals_actual_split_on_reduced_inputs(self):
        g, c = self.g, self.cube
        self.assertEqual(partitions(g).shape, (3, 12))
        base = Together(g, "t", 32, 1).eval()
        hint = Agreement(base, g, "cpu")
        rng = np.random.default_rng(923)
        roots = np.stack([g.apply(g.word(rng.choice(H, 50))) for _ in range(72)])
        x = torch.tensor(roots)
        signs = torch.zeros(len(x), dtype=torch.long)
        self.assertTrue(hint.done(x, signs).all())
        same, errors = hint.alignment(x)
        s = Bridge(c, "s", 32, 1).eval()
        counts = []
        y = roots[:, g.project(1)]
        for f in range(24):
            moved = c.colors[f][y[:, c.frames[f].argsort()]]
            codes = s.codes(torch.tensor(moved))
            yes, no = s.relations(codes)
            bad = torch.cat((~yes[:, :12].any(2), ~no[:, 12:].any(2)), 1)
            counts.append(bad.sum(1))
            self.assertTrue(torch.equal(same, s.eye_index(codes).sum(1)))
        self.assertTrue(torch.equal(errors, torch.stack(counts).min(0).values))

    def test_wide_twins_already_legal(self):
        g = self.g
        hint = Agreement(None, g, "cpu")
        rng = np.random.default_rng(858)
        root = g.apply(g.word(rng.integers(54, size=120)))
        turns = np.r_[np.arange(18), np.arange(36, 54)]
        same, _ = hint.alignment(torch.tensor(root[g.perm[turns]]))
        self.assertTrue(torch.all(same == same[0]))
        for m in range(1, 18, 3):
            self.assertIn(m + 18, ACTIONS["q"])
            self.assertNotEqual(
                int(hint.alignment(torch.tensor(g.home[g.perm[m + 18]][None]))[0][0]),
                24,
            )

    def test_depth_two_correction(self):
        size, first, all_old = measure(Backwards, 512)
        self.assertGreater(first, 0)
        self.assertEqual(first, all_old)
        self.assertEqual(measure(Walk, size), (size, 0, 0))

    @torch.inference_mode()
    def test_permutation_parity_feature(self):
        g = self.g
        old = Together(g, "t", 32, 1).eval()
        net = Deep(g, "t", 32, 1).eval()
        # Swapping two edge pairs changes edge sign while keeping the
        # appearance of every wing pairing and all centre colours.
        bad = g.home.copy()
        sites = g.project(2)[WINGS5]
        bad[sites[[0, 1, 12, 13]]] = bad[sites[[1, 0, 13, 12]]]
        x = torch.tensor(np.stack((g.home, bad)))
        p = torch.zeros(2, dtype=torch.long)
        before = old.features(x, p)
        self.assertTrue(torch.equal(before[0], before[1]))
        self.assertEqual(net.defect(x).tolist(), [False, True])
        self.assertEqual(net.done(x, p).tolist(), [True, False])
        after = net.features(x, p)
        self.assertFalse(torch.equal(after[0], after[1]))
        model: dict = {}
        net.export(model)
        clone = Deep.load(g, "t", model)
        self.assertTrue(torch.equal(net(x, p)[1], clone(x, p)[1]))

    def test_checkpoint_roundtrip(self):
        torch.manual_seed(694)
        net = Forecast().eval()
        archive = {"e_" + k: v.cpu().numpy() for k, v in net.state_dict().items()}
        copy = Forecast.load(archive, "e", "cpu")
        x = torch.randn(60, 32)
        self.assertTrue(torch.equal(net(x), copy(x)))
        self.assertTrue(torch.isfinite(copy(500 * x)).all())


if __name__ == "__main__":
    unittest.main()
