"""Check the indexing of opposite centres without a GPU."""

import unittest

import numpy as np
from cube import Cube
from cuda444.g2geom import CT, G2, M, R, V, maps, num
from cuda444.parallel import allocation
from test_cube import GEOMETRY


class MatchingTest(unittest.TestCase):
    def test_handedness(self):
        # Exchanging two pairs of opposing colours is a rotation.
        a, b, c = R[M.T]
        expected = np.arange(35 * 35 * 70)
        for x, y, z in [
            (a, b, c),
            (69 - a, 69 - b, c),
            (69 - a, b, 69 - c),
            (a, 69 - b, 69 - c),
        ]:
            np.testing.assert_array_equal(num(x, y, z), expected)
        self.assertTrue(np.all(num(69 - a, b, c) != expected))
        np.testing.assert_array_equal(R[255 - V], 69 - R[V])

    def test_rotations_and_reflections(self):
        cube = Cube(GEOMETRY)
        index, frames, labels = maps(cube)
        self.assertEqual(len(np.unique(frames, axis=0)), 48)
        self.assertEqual(index.shape, (85750, 48))
        np.testing.assert_array_equal(index[:, 0], np.arange(len(index)))
        canon = index.min(1)
        self.assertEqual(len(np.unique(canon)), 2137)
        self.assertTrue(np.all(canon[index] == canon[:, None]))
        for p, m in zip(frames, labels):
            np.testing.assert_array_equal(cube.raw[m][:, p], p[cube.raw])

    def test_preserving_turns(self):
        cube = Cube(GEOMETRY)
        axis = CT // 16 % 3
        valid = np.flatnonzero(np.all(cube.raw[:27, CT] // 16 % 3 == axis, axis=1))
        np.testing.assert_array_equal(valid, G2)


class PartitionTest(unittest.TestCase):
    def test_partition_coverage(self):
        for count in range(9):
            groups = {}
            for device in range(8):
                mode, rank, size = allocation(device, 8, count)
                groups.setdefault(mode, []).extend(range(rank, 27, size))
            self.assertEqual(len(groups), 1 if count in (0, 8) else 2)
            for jobs in groups.values():
                self.assertEqual(sorted(jobs), list(range(27)))

    def test_invalid_assignment(self):
        for count in (-1, 9):
            with self.assertRaises(ValueError):
                allocation(0, 8, count)
