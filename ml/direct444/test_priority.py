"""Combinatorial tests for the inputs to the wing pairing model."""

import unittest

import numpy as np
from cube import ALLOWED, INVERSE, Cube
from cuda444.cycles import hash_table, partitions, representative, signature, transition
from cuda444.g2geom import G2
from cuda444.train_rank import predecessors, probabilities
from test_cube import GEOMETRY


class PriorityTest(unittest.TestCase):
    def test_shape_space(self):
        keys, matrix, weights = transition()
        reps = np.stack([representative(p) for p in partitions(12)])
        self.assertEqual(len(reps), 77)
        np.testing.assert_array_equal(signature(reps), keys)
        seed, bins = hash_table(keys)
        np.testing.assert_array_equal(bins[(keys * seed) >> 52], np.arange(len(keys)))
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(weights[0], 1 / 316234143225, places=18)
        np.testing.assert_allclose(matrix.sum(1), 1)
        np.testing.assert_allclose(weights @ matrix, weights)
        self.assertEqual(matrix[0, np.where(keys == 8 + 2 * 13)[0][0]], 1.0)

    def test_move_probabilities(self):
        f = probabilities()
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_array_equal(f[:, :, -1], 1.0)
        weights = np.diff(f, axis=2, prepend=0.0)
        self.assertTrue((weights >= 0).all())
        np.testing.assert_array_equal(weights[0, :, :18], 0.0)
        legal = ALLOWED[np.ix_(np.r_[G2, 27], G2)]
        np.testing.assert_array_equal(
            weights[1:] != 0, np.broadcast_to(legal, weights[1:].shape)
        )

    def test_center_inversion(self):
        pred = predecessors(Cube(GEOMETRY))
        for j, move in enumerate(G2):
            k = np.flatnonzero(G2 == INVERSE[move])[0]
            np.testing.assert_array_equal(pred[pred[:, j], k], np.arange(len(pred)))
