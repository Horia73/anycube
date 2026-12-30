"""Geometry and calibration of pre-pairing scores. No GPU or training."""

import unittest
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from cuda444.cycles import signature
from cuda444.g2geom import maps
from cuda444.spatial import (
    COARSE,
    CUTS,
    N_PAIRS,
    N_SHAPES,
    geometry,
    quantize,
    scores,
    shape_index,
    thresholds,
)
from cuda444.train_spatial import scramble_slots
from filter_replay import coordinates
from test_cube import GEOMETRY


def shapes(q):
    p = np.empty_like(q)
    p[np.arange(len(q))[:, None], q] = np.roll(q, 12, 1)
    seed, bins = shape_index()
    return bins[(signature(p) * seed) >> 52]


class SpatialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cube = Cube(Path(GEOMETRY))
        cls.transforms = maps(cube)[0]
        ids, code, sites, features = geometry(cube)
        rng = np.random.default_rng(42)
        base = rng.normal(size=(3, len(ids), N_SHAPES))
        residual = rng.normal(size=(len(ids), N_PAIRS + N_SHAPES))
        bias, pair = quantize(base, residual, features, 1)
        cls.tables = {"code": code, "sites": sites, "pair": pair, "bias": bias}
        cls.centers = rng.integers(len(code), size=2048)
        cls.matches = rng.random((len(cls.centers), 24)).argsort(1)
        cls.shapes = shapes(cls.matches)
        cls.values = scores(cls.tables, cls.centers, cls.matches, cls.shapes, 2)

    def test_project_real_stickers(self):
        cube = Cube(Path(GEOMETRY))
        c, q, labels = coordinates(cube, cube.apply("")[None])
        self.assertEqual(int(c[0]), 0)
        np.testing.assert_array_equal(q[0], np.arange(24))
        self.assertEqual(int(labels[0]), 0)
        x = cube.apply("Uw2 F B2 L' Rw2 F2")
        c, q, labels = coordinates(cube, cube.colors[:, x])
        vals = scores(self.tables, c, q, labels, 1)
        self.assertTrue((vals == vals[0]).all())
        with self.assertRaises(ValueError):
            coordinates(cube, cube.apply("Fw")[None])

    def test_invariant_under_full_geometry_group(self):
        for j, slot in enumerate(self.tables["sites"]):
            c = self.transforms[self.centers, j]
            q = slot[self.matches]
            v = scores(self.tables, c, q, self.shapes, 2)
            np.testing.assert_array_equal(v, self.values)

    def test_irrelevant_labels_and_presentation(self):
        q = self.matches
        swap = np.r_[np.arange(12), np.arange(12, 24)].reshape(2, 12)
        swap[:, ::2] = swap[::-1, ::2].copy()
        other = q[:, np.roll(swap, 3, 1).flatten()]
        np.testing.assert_array_equal(shapes(other), self.shapes)
        np.testing.assert_array_equal(
            scores(self.tables, self.centers, other, self.shapes, 2), self.values
        )

    def test_matched_negatives(self):
        g = torch.Generator().manual_seed(7)
        n = len(self.matches)
        q = scramble_slots(
            torch.from_numpy(self.matches),
            torch.rand(n, 12, generator=g).argsort(1),
            torch.randint(2, (n, 12), generator=g),
        ).numpy()
        np.testing.assert_array_equal(np.sort(q, axis=1), np.sort(self.matches, axis=1))
        np.testing.assert_array_equal(shapes(q), self.shapes)
        values = scores(self.tables, self.centers, q, self.shapes, 2)
        self.assertGreater(np.count_nonzero(values != self.values), n * 0.9)

    def test_calibration(self):
        old = np.arange(256, dtype=np.uint8)
        for new in (-old.astype(int), np.zeros(256, int), np.arange(256)):
            limits = thresholds(old, new)
            for cut in CUTS:
                count = np.count_nonzero((old < COARSE) & (new >= limits[cut]))
                self.assertLessEqual(count, cut)
                if np.ptp(new):
                    self.assertEqual(count, cut)
