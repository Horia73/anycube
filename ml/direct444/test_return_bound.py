"""Cross-check grouped returns and the counting convolution without CUDA."""

import unittest
from itertools import permutations

import numpy as np
from cube import ALLOWED, SOLVED, Cube
from cuda444.g2geom import CT
from cuda444.returns import WIDE_QUARTER, center_moves, signatures
from distance import estimates, phases, positions, restricted
from return_bound import core_counts, in_family, with_returns
from test_cube import GEOMETRY


class CoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)
        cls.cores = core_counts(cls.cube)

    def test_normalized_with_all_stickers(self):
        # Direct 96-sticker replay, no meeting key and no canonical color labels.
        seq = WIDE_QUARTER[:, None]
        for d in range(1, 6):
            if d > 1:
                i, m = np.where(ALLOWED[seq[:, -1]])
                seq = np.column_stack((seq[i], m.astype(np.uint8)))
            words = seq[seq[:, -1] >= 18]
            words = words[np.isin(words, WIDE_QUARTER).sum(1) % 2 == 0]
            count = 0
            for batch in np.array_split(words, 8):
                axes = np.broadcast_to(SOLVED % 3, (len(batch), 96))
                for move in batch.T:
                    axes = np.take_along_axis(axes, self.cube.perm[move], axis=1)
                groups = axes[:, CT].reshape(-1, 3, 8)
                count += int(np.all(groups == groups[:, :, :1], axis=(1, 2)).sum())
            self.assertEqual(self.cores[d], count)
        self.assertEqual(self.cores[5:], [1080, 12456, 155064, 2460840, 38820600])

    def test_color_equivalence(self):
        moves = center_moves(self.cube, normalized=True)
        words = np.random.default_rng(42).integers(27, size=(5000, 5))
        keys = signatures(moves, words, unlabeled=True)
        labels = np.tile(np.arange(24, dtype=np.uint8), (6, 1))
        for row, order in zip(labels, permutations(range(3))):
            row[:] = row.reshape(3, 8)[list(order)].ravel()
        candidates = np.concatenate((moves, labels))
        for i in range(6):
            first = np.column_stack((np.full(len(words), 27 + i), words))
            k = signatures(candidates, first, unlabeled=True)
            np.testing.assert_array_equal(k, keys)

    def test_word_membership(self):
        c = self.cube
        self.assertTrue(in_family(c, "Lw U Rw2 F", 1, 3))
        self.assertFalse(in_family(c, "Lw U Rw2 F", 1, 2))
        self.assertTrue(in_family(c, "U Bw F Bw' B", 1, 4))
        self.assertFalse(in_family(c, "U Fw L Fw'", 1, 4))
        self.assertFalse(in_family(c, "U Fw L", 1, 3))
        with self.assertRaises(ValueError):
            in_family(c, "", 3, 1)

    def test_convolution(self):
        machines = phases(self.cube, 2)
        ordinary, extra = with_returns(machines, self.cores, 0, 5, 7)
        self.assertEqual(ordinary, restricted(machines, 0, 5, 7))
        self.assertEqual(
            [x - y for x, y in zip(extra, ordinary)],
            [0] * 5 + [1080, 1080 * 18, 1080 * 243],
        )
        a, b = with_returns(machines, self.cores, 15, 15, 38)
        self.assertEqual(a, b)
        a, b = with_returns(machines, self.cores, 15, 28, 44)
        self.assertTrue(all(x <= y for x, y in zip(a, b)))
        data = list(estimates(b, positions(4)))
        self.assertGreater(data[-1][4], 37)
