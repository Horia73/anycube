"""Small full-cube checks using synthetic walks and a CPU beam only."""

import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube, Finish
from cuda444.direct import FullSearch, timed
from learn import Net, Walks
from search import Search
from test_cube import GEOMETRY, rust_verify


class FullCubeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_varied_walks_are_reversible_and_never_switch_move_set(self):
        n = 2048
        data = Walks(self.cube, "cpu", varied=True)
        s, d, m = data.draw(n, 12, 144183)
        np.testing.assert_array_equal(d.numpy(), np.repeat(np.arange(1, 13), n))
        states = s.numpy().reshape(12, n, 96)
        actions = m.numpy().reshape(12, n)
        self.assertTrue(ALLOWED[actions[1:], actions[:-1]].all())
        special = actions[:, 1::2]
        self.assertTrue((special >= 18).any(1).all())
        self.assertTrue((special < 18).any(1).all())
        self.assertLess((special[0] >= 18).mean(), (special[-1] >= 18).mean())
        prev = np.broadcast_to(SOLVED, (n, 96))
        for x, moves in zip(states, actions):
            pred = np.take_along_axis(x, self.cube.perm[moves], axis=1)
            np.testing.assert_array_equal(pred, prev)
            prev = x
        with self.assertRaises(ValueError):
            Walks(self.cube, "cpu", varied=True, outer_start=2)
        with self.assertRaises(ValueError):
            Walks(self.cube, "cpu", varied=True, outer_only=True)

    def test_lookahead_and_full_state_on_both_sides(self):
        # Substitute a tiny full-sticker oracle for the production CUDA index.
        cube = self.cube
        table = Finish(cube, 2)

        class TinyIndex:
            def scan(self, x, d):
                answers = []
                seqs = [()]
                for _ in range(d):
                    seqs = [
                        (*seq, int(m))
                        for seq in seqs
                        for m in np.flatnonzero(ALLOWED[seq[-1] if seq else -1])
                    ]
                for seq in seqs:
                    trial = x
                    for m in seq:
                        trial = trial[:, cube.perm[m]]
                    hit = table.match(trial)
                    if hit:
                        answers.append((hit[0], [*seq, *hit[1]]))
                return answers, 0

        probe = FullSearch.__new__(FullSearch)
        probe.index = TinyIndex()
        with patch.dict(sys.modules, {"cupy": np}):
            for scramble in ("Fw2", "Rw Fw2 U", "U Rw D Fw"):
                state = cube.apply(scramble)
                x, frame = cube.start(state)
                hit = probe.finish(torch.tensor(x[None]), None)
                self.assertIsNotNone(hit)
                assert hit is not None
                word = cube.format(hit[1], frame)
                self.assertLessEqual(len(hit[1]), len(scramble.split()))
                self.assertIn("w", word)
                cube.verify(state, word)
                rust_verify([(scramble, word)])

    def test_timing_and_replay(self):
        engine = Search(
            Finish(self.cube, 2),
            Net(16, 1),
            "cpu",
            history=0.65,
            reversal=0.5,
            cache=True,
        )
        for word in ("", "Bw' R Fw2"):
            row = timed(engine, word, 2048, 1, 1024)
            self.assertEqual(row["moves"], len(word.split()))
            self.assertEqual(row["scramble"], word)
            self.assertEqual(row["attempts"][0]["width"], 1024)
            if word:
                rust_verify([(word, row["solution"])])
            else:
                self.assertEqual(row["solution"], "")
        self.assertEqual(
            engine.solve(SOLVED, 1024, 10, parent_value=True, deadline=0), (None, 0)
        )
        self.assertIsNone(timed(engine, "Rw", 1024, 0, 512)["moves"])
