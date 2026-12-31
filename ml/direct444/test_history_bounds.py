import tempfile
import unittest
from pathlib import Path

import numpy as np
from history_bounds import archived, fold_midpoint, invert, witness
from n_geometry import Geometry


class HistoryBoundsTest(unittest.TestCase):
    def test_commuting_and_cascaded_cancellation(self):
        g = Geometry(5)
        self.assertEqual(witness(g, "U D U'"), (1, "D'"))
        self.assertEqual(witness(g, "U Rw Lw Rw' Lw' U"), (1, "U2"))
        self.assertEqual(witness(g, "Uw Dw'")[0], 2)
        self.assertEqual(len(witness(g, "Uw Dw'")[1].split()), 2)

    def test_opposite_half_widths(self):
        g = Geometry(6)
        self.assertEqual(witness(g, "3Uw 3Dw'"), (2, ""))
        self.assertEqual(witness(g, "3Uw 3Dw"), (2, "3Uw2"))
        self.assertEqual(len(witness(g, "U Rw 3Lw 3Rw' U2 B")[1].split()), 4)

    def test_relabel_after_all_midpoint_rotations(self):
        rng = np.random.default_rng(591)
        for n in (6, 8, 10, 20):
            g = Geometry(n)
            perm = np.arange(6 * n * n)
            # Ensure every move appears, including all powers of the three
            # negative-face midpoint blocks.
            raw = rng.permutation(len(g.names)).tolist()
            inv = [invert(i) for i in reversed(raw)]
            self.assertEqual([invert(i) for i in reversed(inv)], raw)
            start = g.apply(g.word(raw), perm)
            end = g.apply(g.word(fold_midpoint(g, inv)), start)
            self.assertTrue((g.frames == end).all(1).any())

    def test_transfer_is_the_same_walk(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            header = "size\tsample\tcase\tmode\tscramble\n"
            (d / "neural-five.tsv").write_text(header)
            path = d / "neural-n.tsv"
            records = header + "6\tfirst\t1\tfull\tRw\n6\tfirst\t1\ttransfer\t"
            path.write_text(records + "Rw\n")
            self.assertEqual(archived(d), {(6, "first", 1): "Rw"})
            path.write_text(records + "Lw\n")
            with self.assertRaises(ValueError):
                archived(d)
