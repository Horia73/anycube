"""Check the depth-16 join on the physical centre and wing permutations."""

import unittest
from itertools import product

import numpy as np
from cube import ALLOWED, INVERSE, Cube
from cuda444.g2geom import G2
from cuda444.late import (
    BITS,
    CT,
    MULT,
    append_preserving,
    key,
    late_partitions,
    paths,
    tail_index,
)
from finish import WINGS
from test_cube import GEOMETRY


class LateTest(unittest.TestCase):
    def test_preserving_turns_from_fourteen(self):
        # Include every possible final pair of moves and high-bit metadata.
        pairs = np.arange(27**2, dtype=np.uint32)
        parents = np.zeros((len(pairs), 4), dtype=np.uint32)
        parents[:, 0] = pairs
        parents[:, 2] = pairs | 0xFFFFFC00
        before = parents.copy()
        for m in G2.tolist():
            result = append_preserving(parents, m, ALLOWED)
            expected = pairs[ALLOWED[pairs % 27, m]]
            np.testing.assert_array_equal(result[:, 0], expected)
            np.testing.assert_array_equal(result[:, 2], expected * 27 + m)
        np.testing.assert_array_equal(parents, before)

    def test_partition_coverage(self):
        for size in (1, 3, 4, 7, 8):
            ids = [j for i in range(size) for j in late_partitions(i, size)]
            self.assertEqual(sorted(ids), list(range(567)))
        with self.assertRaises(ValueError):
            list(late_partitions(0, 0))

    def test_complete_suffixes(self):
        a = paths()
        self.assertEqual(len(a), len(np.unique(a, axis=0)))
        self.assertTrue(ALLOWED[a[:, :-1], a[:, 1:]].all())
        self.assertTrue((a[:, 2] // 3 % 3 != a[:, 3] // 3 % 3).all())
        self.assertTrue(((a[:, 3] >= 18) & (a[:, 3] % 3 != 1)).all())
        expected = sum(
            ALLOWED[i, j] and ALLOWED[j, k] and k // 3 % 3 != m // 3 % 3
            for i, j, k, m in product(
                range(27), range(27), range(27), [18, 20, 21, 23, 24, 26]
            )
        )
        self.assertEqual(len(a), expected)

    def test_index_by_replay(self):
        cube = Cube(GEOMETRY)
        slots, codes = tail_index(cube)
        self.assertEqual(len(codes), len(paths()))
        self.assertEqual(len(np.unique(codes)), len(codes))
        for value, span in slots[slots[:, 0] != 0].tolist():
            i = ((value * MULT) % (1 << 64)) >> (64 - BITS)
            while slots[i, 0] != value:
                self.assertNotEqual(slots[i, 0], 0)
                i = (i + 1) % len(slots)
            self.assertEqual(slots[i, 1], span)
        labels = np.zeros(len(codes), np.uint64)
        for value, span in slots[slots[:, 0] != 0].tolist():
            labels[span & 0xFFFFFFFF : span >> 32] = value
        moves = ((codes[:, None] & 0xFFFFF) // (27 ** np.arange(3, -1, -1))) % 27
        np.testing.assert_array_equal(moves[:, 0], codes >> 20)
        # Reconstruct the physical permutation. Compare the inversion
        # parity of the 24 wings with the required bit in each key.
        inc = np.broadcast_to(np.arange(96, dtype=np.uint8), (len(codes), 96))
        for m in INVERSE[moves[:, ::-1]].T:
            inc = np.take_along_axis(inc, cube.raw[m], axis=1)
        axes = inc[:, CT] // 16 % 3
        loc = np.zeros(96, int)
        loc[WINGS.T] = np.arange(24)
        w = loc[inc[:, WINGS[:, 0]]]
        parity = sum((w[:, k + 1 :] < w[:, k, None]).sum(1) for k in range(23)) % 2
        bits = 1 << np.arange(24)
        np.testing.assert_array_equal(
            labels, key((axes == 0) @ bits, (axes == 1) @ bits, parity)
        )

    def test_complete_extra_turn_coverage(self):
        from cuda444.late import extended_partitions

        expected = set()
        for a, b in zip(*np.where(ALLOWED[:27])):
            n = int(ALLOWED[b].sum())
            for j in range(21):
                if n * j // 21 < n * (j + 1) // 21:
                    expected.add(((a,), 21 * b + j))
        split = [list(extended_partitions(i, 8, 17)) for i in range(8)]
        jobs = [v for part in split for v in part]
        self.assertEqual(len(jobs), len(expected))
        self.assertEqual(set(jobs), expected)
        self.assertEqual(list(extended_partitions(0, 1, 17))[::8], split[0])

    def test_extended_prefix_boundaries(self):
        from itertools import islice

        from cuda444.late import extended_partitions

        for q in range(17, 26):
            jobs = list(islice(extended_partitions(1, 4, q), 400))
            self.assertEqual(len(set(jobs)), 400)
            for front, part in jobs:
                self.assertEqual(len(front), q - 16)
                self.assertTrue(
                    all(ALLOWED[a, b] for a, b in zip(front, (*front[1:], part // 21)))
                )
        for args in [(1, 1, 17), (0, 1, 16), (0, 1, 26)]:
            with self.assertRaises(ValueError):
                next(extended_partitions(*args))

    def test_compact_permutations(self):
        # The fast path uses one position per wing. Its sticker order
        # must agree with the full physical move on every generator.
        cube = Cube(GEOMETRY)
        site = np.zeros(96, int)
        site[WINGS.T] = np.arange(24)
        w = site[cube.raw[:27, WINGS[:, 0]]]
        np.testing.assert_array_equal(WINGS[w], cube.raw[:27, WINGS])
        # Regroup the two six-move words and the final four as in compact16.
        a = np.random.default_rng(8553).integers(27, size=(1000, 16))
        x = a[:, :6] @ (27 ** np.arange(5, -1, -1))
        y = a[:, 6:12] @ (27 ** np.arange(5, -1, -1))
        np.testing.assert_array_equal(x // 729, a[:, :4] @ (27 ** np.arange(3, -1, -1)))
        np.testing.assert_array_equal(
            (x % 729) * 729 + y // 531441, a[:, 4:8] @ (27 ** np.arange(3, -1, -1))
        )
        np.testing.assert_array_equal(
            y % 531441, a[:, 8:12] @ (27 ** np.arange(3, -1, -1))
        )
