"""Check reduction equivalence, canonical coverage and path replay without a GPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from cube import ALLOWED, INVERSE, SOLVED, Cube
from cuda444.g2geom import CT, G2
from finish import CORNERS, WINGS
from middle_teacher import (
    coordinates,
    load,
    reduced,
    replay,
    transformations,
    verify,
    wing_ids,
)
from test_cube import GEOMETRY


class TeacherTest(unittest.TestCase):
    cube: Cube

    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)

    def test_reduced_signs_in_all_holds(self):
        c = self.cube
        x = c.apply("U F2 D' R B D2")
        self.assertTrue(reduced(c, x[c.frames]).all())
        flip = SOLVED.copy()
        flip[WINGS[[0, 12]]] = flip[WINGS[[12, 0]]]
        swap = SOLVED.copy()
        swap[WINGS[[0, 12, 1, 13]]] = swap[WINGS[[1, 13, 0, 12]]]
        wrong = SOLVED.copy()
        wrong[CT[:8]] = wrong[CT[np.arange(8) ^ 4]]
        twisted = SOLVED.copy()
        twisted[CORNERS[0]] = twisted[CORNERS[0, [2, 0, 1]]]
        for x in [flip, swap, wrong, twisted, c.apply("Rw2")]:
            self.assertFalse(reduced(c, x[c.frames]).any())

    def test_coverage(self):
        words, offsets, _ = transformations(self.cube, 4)
        counts = np.diff(offsets).tolist()
        self.assertEqual(counts, [1, 21, 339, 5403, 86190])
        allowed = ALLOWED[G2[:, None], G2]
        n = np.ones(21, dtype=np.int64)
        total = 1
        for d in range(1, 9):
            total += int(n[-3:].sum())
            if d <= 4:
                layer = words[offsets[d] : offsets[d + 1]]
                np.testing.assert_array_equal(
                    np.bincount(layer[:, d - 1], minlength=27)[G2], n
                )
            if d == 7:
                self.assertEqual(total, 66_052_237)
            n = n @ allowed
        self.assertEqual(total, 1_053_628_813)

    def test_suffix_and_forward_actions(self):
        c = self.cube
        rng = np.random.default_rng(108)
        words, _, transform = transformations(c, 4)
        sample = rng.integers(len(words), size=512)
        starts = c.apply("D B2 L2 U' R F2")[c.frames[rng.integers(24, size=512)]]
        paths = words[sample].copy()
        inv = np.where(paths < 27, INVERSE[np.minimum(paths, 26)], 36)[:, ::-1]
        roots = replay(c, starts, inv)
        ct, wing = np.split(transform[sample], 2, axis=1)
        # Acting on the scrambled state with each word restores the original
        # matching and centres, including the orientation of its hold.
        np.testing.assert_array_equal(
            np.take_along_axis(roots[:, CT], ct, 1), starts[:, CT]
        )
        np.testing.assert_array_equal(
            np.take_along_axis(wing_ids(roots), wing, 1), wing_ids(starts)
        )
        pairs, mask = coordinates(c, roots)
        pairs = np.take_along_axis(wing.argsort(1), pairs, 1)
        np.testing.assert_array_equal(pairs, wing_ids(starts).argsort(1))
        bits = mask[:, None] >> ct & 1
        self.assertTrue((np.ptp(bits.reshape(-1, 6, 4), axis=2) == 0).all())

    def test_verified_physical_source(self):
        c = self.cube
        x = c.apply("L D' Rw2 F' Uw")
        facelets = "".join("URFDLB"[i] for i in x)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.tsv"
            source.write_text(
                "case\tfacelets\tsingle\tsingle_word\n"
                f"1\t{facelets}\t5\tUw' F Rw2 D L'\n"
            )
            roots, q, upper = load(c, source)
            root = "".join("URFDLB"[i] for i in roots[0])
            source.write_text(f"root\tq\tword\tlower\n{root}\t1\tF Rw2\t99\n")
            again, prefix, bounds = load(c, source)
            np.testing.assert_array_equal(again, roots)
            np.testing.assert_array_equal(prefix, q)
            self.assertEqual(bounds, upper)
        self.assertEqual(q.tolist(), [1])
        self.assertEqual(upper, [[c.names.index(m) for m in ["F", "Rw2"]]])
        verify(c, roots, ["F Rw2"])
        with self.assertRaises(ValueError):
            verify(c, roots, ["F"])
        with self.assertRaises(ValueError):
            verify(c, roots, ["F Rw Rw"])
