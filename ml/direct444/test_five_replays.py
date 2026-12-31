import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from five import Five
from five_bridge import Bridge
from five_replays import PAD, pack, quality, validated, wing_parity
from five_self import examples
from five_stages import Stage, wing_sign
from six_rollouts import LIMITS, after_a

# Two complete paths from a joint 16-root rollout, beam 64. Replay the fixed
# moves so that the test does not depend on network weights or search ties.
SEED = 78316805
WORDS = {
    "d": (
        "Lw' F' D B Fw2 U Uw2 Rw U B L2 F2 B2 R F2 L Lw2 D Rw2 U' Dw2 B Rw2 Lw2 F' L",
        "U Fw2 R2 Lw' Dw2 L2 B' Rw' U2 R2 Uw2 B Lw2 F' U R2 U' Lw F2 Lw2 D' B' L'",
    ),
    "p": (
        "R2 Dw2 Bw2 Uw2 Bw2 U' R2 F2 U2 F2 Bw2 U2 F2 U B2 D2 F2 Fw2 Lw2 B' Dw2 B' U2 D' B'",
        "F2 B Uw2 B Rw2 U L2 U' D2 Fw2 D Rw2 B2 Lw2 B2 D' B2 U' Lw2 U' B' Uw2 F D' F'",
    ),
    "e": (
        "F2 Fw2 Lw2 F2 D2 Lw2 D Lw2 F2 Rw2 D2 B2 U' D Rw2 U' B2 U Bw2",
        "B2 D2 L2 U' Bw2 D' B2 Fw2 R2 U2 R2 B2 U B2 U' Lw2 U' D L2 U Rw2",
    ),
    "z": (
        "L2 B2 D L' U' F2 R2 F' L' U2 R L2 F U' F' R' F2 B' D R' B' R B R D' F2",
        "B' D R2 F2 B U D' F' U2 R U2 R' U' F' L' U L2 U2 R' U' R U2 L'",
    ),
}


class ReplayTest(unittest.TestCase):
    cube: Five
    folder: Path

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.folder = Path(os.environ.get("FLEX_ROOT", "target/direct555"))
        cls.cube = Five(cls.folder / "geometry.json")

    def rows(self):
        ids = np.array([11, 14])
        data = {
            "n": np.array(16),
            "ids": ids,
            "counts": np.array([4, 2, 2, 2]),
            "roots": after_a(16, SEED)[ids],
        }
        for key, words in WORDS.items():
            seq = np.full((2, LIMITS[key] + (5 if key == "z" else 0)), PAD, np.uint8)
            for i, word in enumerate(words):
                moves = self.cube.moves(word)
                seq[i, : len(moves)] = moves
            data[key] = seq
        return data

    def test_packed_rows_match_individual_physical_moves(self):
        c = self.cube
        data = self.rows()
        roots = data["roots"].copy()
        with patch("five_replays.rust_states") as rust:
            result = pack(self.folder, data, SEED, "anycube")
        rust.assert_called_once()
        pairs = rust.call_args.args[-1]
        self.assertEqual(len(pairs), 2)
        np.testing.assert_array_equal(
            result["lengths"], [[26, 25, 19, 26], [23, 25, 21, 23]]
        )
        np.testing.assert_array_equal(data["roots"], roots)
        np.testing.assert_array_equal(wing_parity(roots), [wing_sign(r) for r in roots])
        for i, (root, word) in enumerate(pairs):
            np.testing.assert_array_equal(root, roots[i])
            self.assertEqual(word, " ".join(WORDS[k][i] for k in "dpez"))
            c.verify(root, word)
        for key in "dpe":
            model = (Bridge if key == "d" else Stage)(c, key, 16, 1)
            x, _, y, t, w = examples(result, key, c, model, "cpu")
            cursor = 0
            for i, word in enumerate(WORDS[key]):
                moves = c.moves(word)
                for j, m in enumerate(moves):
                    np.testing.assert_array_equal(x[cursor].numpy(), roots[i])
                    self.assertEqual(int(y[cursor]), m)
                    self.assertEqual(int(t[cursor]), len(moves) - j)
                    self.assertEqual(float(w[cursor]), float(w[0 if i == 0 else -1]))
                    roots[i] = roots[i, c.perm[m]]
                    cursor += 1
            self.assertEqual(cursor, len(x))
            self.assertLess(float(w[0]), float(w[-1]))
        self.assertNotIn("z_x", result)
        np.testing.assert_allclose(quality(np.array([1, 50, 100])), [3, 1, 0.35])

    def test_index_root_move_and_padding_checks(self):
        data = self.rows()
        for ids in ([14, 11], [11, 11], [-1, 14], [11, 16]):
            with self.assertRaisesRegex(ValueError, "index"):
                validated({**data, "ids": np.array(ids)}, SEED)
        with self.assertRaisesRegex(ValueError, "counts"):
            validated({**data, "counts": np.array([4, 2, 3, 2])}, SEED)
        with self.assertRaisesRegex(ValueError, "after_a"):
            validated(data, SEED + 1)
        for key, forbidden in zip("dpez", (18, 3, 6, 22), strict=True):
            for m in (forbidden, PAD):
                seq = data[key].copy()
                seq[0, 1] = m
                with self.assertRaisesRegex(ValueError, "actions or padding"):
                    validated({**data, key: seq}, SEED)

    def test_legal_corruptions_fail_each_phase_before_rust(self):
        data = self.rows()
        with patch("five_replays.rust_states") as rust:
            for key, pos, message in (
                ("d", 0, "odd wing"),
                ("d", 1, "missed d"),
                ("p", 0, "missed p"),
                ("e", 0, "missed e"),
                ("z", 0, "150 stickers"),
            ):
                seq = data[key].copy()
                seq[0, pos] = 0
                with self.assertRaisesRegex(ValueError, message):
                    pack(self.folder, {**data, key: seq}, SEED, "anycube")
            rust.assert_not_called()

    @unittest.skipUnless(
        os.environ.get("ANYCUBE"), "set ANYCUBE to run the Rust verifier"
    )
    def test_real_rust_verifier(self):
        result = pack(self.folder, self.rows(), SEED, os.environ["ANYCUBE"])
        self.assertEqual(len(result["d_x"]), 49)


if __name__ == "__main__":
    unittest.main()
