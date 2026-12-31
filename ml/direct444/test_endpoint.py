import io
import unittest

import numpy as np
import torch
from cube import SOLVED, Cube
from endpoint import Rank, inputs
from endpoint_bound import checked_lengths
from endpoint_data import extract, orbit_keys
from endpoint_eval import METHODS, costs, select
from test_cube import GEOMETRY


class EndpointsTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)
        self.profile = np.full((2, 6, 8, 6), 255, np.uint8)
        self.profile[:, :, 0, :] = [8, 11, 10, 9, 2, 10]
        self.profile[0, 2, 1, :] = [8, 10, 10, 9, 1, 9]
        self.old = np.zeros(2, dtype=np.float32)

    def test_padding_and_symmetry(self):
        model = Rank(False).eval()
        z = inputs(self.profile, self.old, "cpu")
        self.assertTrue(torch.all(z[0][:, :, 2:] == 0))
        result = model(*z)
        p = self.profile[:, ::-1].copy()
        p[0, 3, :2] = p[0, 3, :2][::-1].copy()
        torch.testing.assert_close(result, model(*inputs(p, self.old, "cpu")))
        p[0, 0, 2, 4] = 0
        with self.assertRaises(ValueError):
            inputs(p, self.old, "cpu")

    def test_replay_and_selection(self):
        x = np.stack([SOLVED, self.cube.apply("R")])
        data = self.profile[0].tobytes() + b"\n" + self.profile[1].tobytes() + b"R'\n"
        actual, _ = extract(self.cube, x, io.BytesIO(data))
        np.testing.assert_array_equal(actual, self.profile)
        with self.assertRaises(ValueError):
            extract(self.cube, x, io.BytesIO(data[:-1]))
        score = costs(actual, self.old, [self.old, self.old])
        idx = METHODS.index("probe")
        np.testing.assert_array_equal(score[idx], [18, 19])
        np.testing.assert_array_equal(select(np.array([25, 24]), score)[idx], [0, 1])
        np.testing.assert_array_equal(select(np.array([25, 24]), score)[0], [1, 0])
        score[idx, 1] = np.inf
        with self.assertRaises(ValueError):
            select(np.array([25, 24]), score)

    def test_rotated_overlap(self):
        c = self.cube
        x = c.apply("U F2 L B D")
        held = np.stack(
            [
                a.argsort().astype(np.uint8)[x[f]]
                for f, a in zip(c.frames, c.colors, strict=True)
            ]
        )
        self.assertEqual(len(np.unique(orbit_keys(c, held))), 1)

    def test_bounded(self):
        pool = [("x", 0, "U"), ("y", 1, "R")]
        np.testing.assert_array_equal(
            checked_lengths(pool, "B U F", ["-", "R L"]), [3, 2]
        )
        for bad in (["-"], ["-", "B"], ["-", "R F D"]):
            with self.assertRaises(ValueError):
                checked_lengths(pool, "B U F", bad)
