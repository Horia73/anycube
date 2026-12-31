import unittest

import numpy as np
import torch
from n_axis_choices import benchmark
from n_axis_cover import coverage, indices, invisible_pair, paired_results, wrong_axis
from n_axis_staging import paired_inputs, reached
from n_band import Band
from n_geometry import Geometry


class CoverTests(unittest.TestCase):
    def test_paired_handoff(self):
        g = Geometry(20)
        self.assertTrue(all(reached(g, g.home[p]) for p in g.frames))
        root = g.apply("Rw")
        self.assertFalse(reached(g, root))
        data = {"pools": 1, "pools_word": "Rw'", "ahead": 1, "ahead_word": "Rw"}
        start = paired_inputs(g, [root], [data])
        np.testing.assert_array_equal(start[0], g.home)
        np.testing.assert_array_equal(start[1], g.apply("Rw2"))
        with self.assertRaises(ValueError):
            paired_inputs(g, [root], [{**data, "ahead": 2, "ahead_word": "Rw U"}])

    def test_equal_cost_ties_only(self):
        length = np.array([3, 4, 4, 5])
        future = np.array([5, 6, 2, 0])
        scores = np.array([1.0, 2.0, 0.0, -10.0])
        r = benchmark(length, future, scores, np.random.default_rng(42), 2)
        self.assertEqual((r["native"], r["scored"]), (8, 6))
        self.assertEqual((r["best_tied"], r["best_pool"]), (6, 5))
        self.assertGreater(r["shuffled"], 6)
        self.assertLess(r["shuffled"], 8)
        r2 = benchmark(length, future, scores, np.random.default_rng(42))
        self.assertEqual(r2["native"], r2["scored"])
        self.assertEqual(r2["native"], r2["best_pool"])
        with self.assertRaises(ValueError):
            benchmark(length[::-1], future, scores, np.random.default_rng(42))

    def test_orbits(self):
        g = Geometry(20)
        counts, seen = coverage(g, indices(g))
        self.assertEqual(list(np.bincount(counts)), [0, 72, 0, 0, 9])
        self.assertEqual(seen.sum(), 48)
        counts2, seen2 = coverage(g, indices(g, cycle=True))
        np.testing.assert_array_equal(counts2, counts * 3)
        self.assertEqual(seen2.sum(), 72)
        self.assertTrue(np.all(seen2 == (counts == 1)))

    def test_identical_band_features(self):
        g = Geometry(20)
        select = indices(g)
        pair = np.stack(invisible_pair(g, select))
        np.testing.assert_array_equal(wrong_axis(g, pair), [0, 2])
        band = Band(Geometry(8), "8", 32, 1).eval()
        z = torch.tensor(pair[:, select])
        self.assertFalse(torch.equal(z[0], z[1]))
        p = torch.zeros(12, dtype=torch.long)
        self.assertTrue(torch.equal(band.features(z[0], p), band.features(z[1], p)))
        self.assertEqual(wrong_axis(g, g.home[g.frames]).sum(), 0)

    def test_common_depths(self):
        long = np.array([[7, 6, 5, 4]])
        short = np.array([[7, 4, 2]])
        out = list(paired_results({1: [(60, long), (39, short)]}))
        np.testing.assert_array_equal(out[0], [[-2, -3]])


if __name__ == "__main__":
    unittest.main()
