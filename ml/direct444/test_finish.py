"""Small fixed-frame searches, without fitting a model."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, CentreInverse, Cube
from finish import CORNERS, WINGS, Ball, Beam, Pool, unpack
from learn import Net, Walks
from test_cube import GEOMETRY, rust_verify


class FinishTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_outer_only(self) -> None:
        with self.assertRaises(ValueError):
            Walks(self.cube, "cpu", 4, outer_only=True)
        data = Walks(self.cube, "cpu", outer_only=True)
        x, _, m = data.draw(32, 21, 877)
        states = x.numpy().reshape(21, 32, 96)
        actions = m.numpy().reshape(21, 32)
        self.assertEqual(set(m.tolist()), set(range(18)))
        self.assertTrue(ALLOWED[actions[1:], actions[:-1]].all())
        prior = np.take_along_axis(states, self.cube.raw[actions], axis=2)
        np.testing.assert_array_equal(prior[1:], states[:-1])
        np.testing.assert_array_equal(prior[0], np.tile(SOLVED, (32, 1)))

    def encode(self, word: str) -> np.ndarray:
        # Read the slots from actual sticker positions.
        state = self.cube.apply(word)
        corners = np.concatenate(
            [np.roll(SOLVED[CORNERS], k, axis=1) for k in range(3)]
        )
        edges = SOLVED[WINGS]
        return np.array(
            [
                int(np.flatnonzero((pieces == colors).all(1))[0])
                for pieces, sites in [(corners, CORNERS), (edges, WINGS[:12])]
                for colors in state[sites]
            ],
            dtype=np.uint8,
        )

    def test_decode(self) -> None:
        words = self.cube.names[:18] + ["R F B L U2 D R' U L B2"]
        pieces = np.stack([self.encode(w) for w in words])
        states = np.stack([self.cube.apply(w) for w in words])
        np.testing.assert_array_equal(unpack(pieces, False), states)
        inv = CentreInverse(self.cube)
        np.testing.assert_array_equal(
            unpack(pieces, True), np.stack([inv.invert(s) for s in states])
        )

    def test_forward_and_reverse(self) -> None:
        # Two roots at different depths. Only the longer prefix needs just one step before the table.
        scramble = "B2 R F U Uw'"
        paths = ["Uw", "Uw U'"]
        state = self.cube.apply(scramble)
        raw = bytes(b"URFDLB"[i] for i in state)
        for prefix, after in zip(paths, ["B2 R F U", "B2 R F"], strict=True):
            ids = [self.cube.names.index(n) for n in prefix.split()]
            raw += (
                bytes([len(ids), *ids] + [255] * (27 - len(ids)))
                + self.encode(after).tobytes()
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x"
            path.write_bytes(raw)
            roots = Pool(path)
            path.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                Pool(path)
        beam = Beam(Ball(self.cube, 2, "cpu"), Net(16, 1))
        from_memory = Pool.from_rows(state, roots.rows)
        np.testing.assert_array_equal(from_memory.ends, roots.ends)
        self.assertIsNone(beam.solve(from_memory, 4096, True, 5, deadline=0.0))
        self.assertIsNotNone(beam.solve(from_memory, 4096, True, 5))
        for bad in (
            roots.rows[::-1],
            roots.rows[:, :0],
            roots.rows[:0],
            roots.rows.flatten(),
        ):
            with self.assertRaises(ValueError):
                Pool.from_rows(state, bad)
        verified = []
        for reverse in [False, True]:
            for hold in [0, 3, 17]:
                self.assertIsNone(beam.solve(roots, 4096, reverse, 4, hold=hold))
                word = beam.solve(roots, 4096, reverse, 5, hold=hold)
                assert word is not None
                self.assertEqual(len(word.split()), 5)
                verified.append((scramble, word))
        rust_verify(verified)

    def test_collision_needs_replay(self) -> None:
        b = Ball(self.cube, 0, "cpu")
        self.assertIsNone(b.match(torch.tensor(self.cube.apply("R")[None]), b.keys))


if __name__ == "__main__":
    unittest.main()
