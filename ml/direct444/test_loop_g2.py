"""Local checks only run inference and sticker replay."""

import csv
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED, Cube
from loop_bench import finish, search
from loop_data import bank, decisions, split
from loop_g2 import Guide, loss
from loop_report import audit, read
from middle_data import project, shells
from middle_teacher import verify
from test_cube import GEOMETRY

BENCH = Path(__file__).resolve().parents[2] / "bench"


class LoopTest(unittest.TestCase):
    cube: Cube
    rows: list[dict[str, str]]

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)
        with (BENCH / "direct444-middle-labels.tsv").open() as f:
            cls.rows = list(csv.DictReader(f, delimiter="\t"))

    @torch.inference_mode()
    def test_tied_uses_the_same_block_and_first_pass(self):
        torch.manual_seed(55)
        tied = Guide(64, 4, True)
        torch.manual_seed(55)
        separate = Guide(64, 4, False)
        x = torch.tensor([[240, 240, 240, *range(12, 24), *range(12)]])
        a, d = tied(x, 1)
        b, _ = separate(x, 1)
        torch.testing.assert_close(a, b)
        self.assertEqual(len(tied.blocks), 1)
        self.assertEqual(len(separate.blocks), 4)
        self.assertEqual(a.shape, (1, 21))
        self.assertTrue(torch.isfinite(loss((a, d), torch.ones(1), torch.ones_like(a))))
        with self.assertRaises(ValueError):
            tied(x, 0)
        with self.assertRaises(ValueError):
            separate(x, 5)

    def test_replay_and_holdout(self):
        rows = self.rows[:16]
        ids, protected, (_, d, masks), parts = split(self.cube, rows, 4, 44)
        np.testing.assert_array_equal(d, [int(rows[i]["moves"]) for i in ids])
        self.assertTrue((masks > 0).all())
        x, depth, _ = bank(parts, protected)
        self.assertFalse(np.isin(x.view("V27"), protected).any())
        self.assertTrue((depth > 0).all())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            split(self.cube, [*rows, rows[0]], 2, 44)
        for words in ([0, 27, 19], [18, 19], [27, 27]):
            with self.assertRaises(ValueError):
                list(decisions(self.cube, np.array([words])))

    @torch.inference_mode()
    def test_lookup_and_beam(self):
        c = self.cube
        near = {project(SOLVED[None])[0].tobytes(): 0}
        for depth, x, mask in shells(c, 2):
            near.update(zip(project(x).tolist(), mask.tolist(), strict=True))
            for state in x:
                tail = finish(c, near, state)
                self.assertEqual(len(tail), depth)
        root = c.apply("Rw2 U")
        model = Guide(32, 1, True)
        word, _ = search(c, near, root, model, 21, 1)
        self.assertTrue(word)
        verify(c, root[None], [word])
        self.assertEqual(search(c, {}, root, model, 1, 1)[0], "")

    def test_archived_panel_and_failed_trials(self):
        src = read(BENCH / "direct444-loop-sources.tsv")
        trial = read(BENCH / "direct444-loop.tsv")
        self.assertEqual(len(audit(self.cube, self.rows, src, trial)), 456)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            audit(self.cube, self.rows, src, trial[1:])
        failed = next(r for r in trial if r["path"] == "-")
        failed["saved"] = "1"
        with self.assertRaisesRegex(ValueError, "benefit"):
            audit(self.cube, self.rows, src, trial)


if __name__ == "__main__":
    unittest.main()
