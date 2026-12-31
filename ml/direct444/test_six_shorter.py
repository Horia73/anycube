"""Integrity checks for the bounded T-phase teacher, no checkpoints required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five_stages import WINGS5, H
from n_geometry import Geometry
from n_joint import Together
from six_shorter import (
    DEEP,
    MAX,
    PAD,
    Q,
    Teacher,
    audit,
    check_state,
    replay,
    rows,
    walks,
)


class ShorterTests(unittest.TestCase):
    g: Geometry
    model: Together

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        cls.model = Together(cls.g, "t", 32, 1).eval()

    def test_inverse_starts(self):
        g = self.g
        data = walks(g, 224, 789239)
        n = data["original"]
        starts = data["roots"]
        old = data["inverse"]
        actual = old != PAD
        self.assertTrue(np.all((n >= 16) & (n <= 33)))
        np.testing.assert_array_equal(actual.sum(1), n)
        self.assertTrue(np.isin(old[actual], Q).all())
        self.assertTrue(np.isin(data["background"], H).all())
        self.assertTrue(np.isin(old[np.arange(len(n)), n - 1], DEEP).all())
        targets = replay(g, starts, old)
        np.testing.assert_array_equal(
            targets,
            replay(g, np.broadcast_to(g.home, starts.shape), data["background"]),
        )
        check_state(g, starts, False)
        check_state(g, targets, True)
        signs = torch.zeros(len(targets), dtype=torch.long)
        self.assertTrue(self.model.done(torch.tensor(targets), signs).all())

    def test_strict_bound_and_closing_filter(self):
        g = self.g
        engine = Teacher(g, self.model, "cpu")
        starts = torch.tensor(g.home[g.perm[DEEP]])
        n = len(starts)
        prev = torch.full((n, MAX), PAD, dtype=torch.uint8)
        prev[:, 0] = torch.tensor(DEEP, dtype=torch.uint8)
        # Prefixes of length two have a redundant final outer action.
        prev[::2, 1] = 0
        limits = (prev != PAD).sum(1)
        result = engine.trace(starts, prev, limits, 4, 2).numpy()
        self.assertTrue((result[1::2] == PAD).all())
        np.testing.assert_array_equal(result[::2, 0], DEEP[::2])
        self.assertTrue((result[:, 1:] == PAD).all())
        check_state(g, replay(g, starts[::2].numpy(), result[::2]), True)

    def test_wing_parity_rejected(self):
        g = self.g
        for k in (1, 2):
            x = g.home.copy()
            pair = g.project(k)[WINGS5[[0, 12]]]
            x[pair] = x[pair[::-1]]
            with self.assertRaisesRegex(ValueError, "wing sign"):
                check_state(g, x[None], True)

    def test_verified_corpus_and_tamper_checks(self):
        g = self.g
        seed = 590238
        count = 128
        data = walks(g, count, seed)
        # Actual width-64 pilot paths for two independently solved roots.
        words = [
            [22, 8, 19, 5, 13, 6, 0, 7, 0, 28, 43, 46],
            [
                17,
                43,
                31,
                1,
                14,
                11,
                6,
                14,
                8,
                22,
                2,
                6,
                46,
                22,
                15,
                13,
                52,
                22,
                9,
                5,
                0,
                17,
                10,
                31,
                9,
                40,
            ],
        ]
        ids = np.array([1, 2])
        lengths = np.array(list(map(len, words)))
        paths = np.full((2, MAX - 1), PAD, dtype=np.uint8)
        for dest, word in zip(paths, words, strict=True):
            dest[: len(word)] = word
        data.update(ids=ids, paths=paths, lengths=lengths, seed=seed, count=count)
        data.update(
            rows(g, data["roots"][ids], paths, lengths, data["original"][ids] - lengths)
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "shorter.npz"
            np.savez_compressed(p, **data)
            self.assertEqual(audit(p)["steps"], sum(lengths))
        for name in (
            "ids",
            "t_x",
            "t_t",
            "t_y",
            "t_w",
            "lengths",
            "original",
            "roots",
            "paths",
        ):
            changed = data[name].copy()
            changed.flat[0] += 1
            with self.assertRaises(ValueError, msg=name):
                audit({**data, name: changed})


if __name__ == "__main__":
    unittest.main()
