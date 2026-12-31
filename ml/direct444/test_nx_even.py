import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from nx_even import (
    Blocks,
    active,
    bridge_search,
    cube,
    reconstruct,
    recut,
    scan,
    seams,
    solve_two,
    verify,
)

BENCH = Path(__file__).resolve().parents[2] / "bench"


class EvenTests(unittest.TestCase):
    def test_exact_cuts_and_wide_turns(self):
        for n in (6, 8, 10, 20, 32):
            for k in (1, 2, n // 2 - 1):
                blocks = Blocks(n, (k, n // 2))
                # All 36 physical OBTM turns agree on every lifted site.
                np.testing.assert_array_equal(
                    blocks.repeat[blocks.g.perm[blocks.moves]],
                    cube(4).perm[:, blocks.repeat],
                )
                scramble = cube(4).apply("Rw U' Fw2 B Dw' Lw")
                x = scramble[blocks.repeat]
                self.assertEqual(active(n, x), (k, n // 2))
                answer = blocks.lift(x, "2Lw' 2Dw B' Fw2 U Rw'")
                self.assertEqual(len(answer.split()), 6)
                blocks.g.verify(x, answer)
                bad = x.copy()
                bad[n // 2 + 1] = (int(bad[n // 2 + 1]) + 1) % 6
                with self.assertRaises(ValueError):
                    blocks.project(bad)
                with self.assertRaises(ValueError):
                    blocks.lift(x, "R")
        self.assertEqual(
            Blocks(20, (1, 10)).lift(cube(20).apply("10Rw U"), "U' Rw'"), "U' 10Rw'"
        )

    def test_cut_updates(self):
        rng = np.random.default_rng(413)
        for n in (6, 8, 12, 20):
            g = cube(n)
            root = rng.integers(6, size=len(g.home))
            for d, (left, right) in enumerate(seams(n), 1):
                # Permute distinct labels to check the comparison *pairs*.
                ids = np.minimum(left, right) * len(root) + np.maximum(left, right)
                perm = np.delete(g.perm, np.s_[18 * (d - 1) : 18 * d], axis=0).astype(
                    np.int64
                )
                a, b = perm[:, left], perm[:, right]
                lifted = np.minimum(a, b) * len(root) + np.maximum(a, b)
                np.testing.assert_array_equal(
                    np.sort(lifted, axis=1), np.broadcast_to(np.sort(ids), lifted.shape)
                )
            moves = rng.integers(len(g.perm), size=30).tolist()
            x = g.apply(g.word(moves))
            inverse = [m // 3 * 3 + 2 - m % 3 for m in moves[::-1]]
            history = scan(n, x, inverse)
            expected = [(0, active(n, x))]
            for i, m in enumerate(inverse, 1):
                x = x[g.perm[m]]
                if active(n, x) != expected[-1][1]:
                    expected.append((i, active(n, x)))
            self.assertEqual(history, expected)

    def test_half_turn_blocks_only(self):
        for n in (6, 10, 20):
            g = cube(n)
            moves = (n // 2 - 1) * 18 + np.array([3, 5, 9, 16, 6, 0, 4, 13, 7])
            x = g.apply(g.word(moves))
            word = solve_two(n, x)
            self.assertLessEqual(len(word.split()), len(moves))
            self.assertTrue(
                all(g.names.index(t) // 18 + 1 == n // 2 for t in word.split())
            )
            g.verify(x, word)
            self.assertEqual(solve_two(n, g.home), "")
            with self.assertRaises(ValueError):
                solve_two(n, g.apply("U"))

    def test_recut_vs_exhaustive(self):
        g = cube(6)
        moves = [1, 19, 4, 21, 0, 25, 11, 30]
        x = g.apply(g.word([m // 3 * 3 + 2 - m % 3 for m in moves[::-1]]))
        count, hits, _ = recut(x, moves)
        expected = []
        for i, m in enumerate(moves):
            if m < 18:
                continue
            k = sum(t >= 18 for t in moves[:i])
            for choice in range(1 << k):
                bits = iter((choice >> b) & 1 for b in range(k))
                word = [t + 18 * next(bits) if t >= 18 else t for t in moves[:i]]
                y = g.apply(g.word([*word, m]), x)
                if 2 not in active(6, y):
                    expected.append((i + 1, choice, active(6, y)))
        self.assertEqual(count, 16)
        self.assertEqual(hits, expected)

    def test_bridge_index_vs_short_paths(self):
        g = cube(6)
        states = np.stack([g.apply(w) for w in ("U", "U Rw", "Rw2 B U", "Uw R Fw2")])
        _, found = bridge_search(states, 2, 4)
        expected = set()
        for i, x in enumerate(states):
            for length in (1, 2):
                for word in itertools.product(range(36), repeat=length):
                    if word[-1] >= 18:
                        continue
                    if (
                        length == 2
                        and word[0] // 3 % 3 == word[1] // 3 % 3
                        and word[0] // 3 >= word[1] // 3
                    ):
                        continue
                    y = g.apply(g.word(word), x)
                    v = y.reshape(6, 6, 6)[:, [0, 1, 4, 5]][:, :, [0, 1, 4, 5]].ravel()
                    if 1 not in active(4, v):
                        expected.add((i, word))
        self.assertEqual(set(found), expected)

    def test_full_trace_reconstruction_and_json(self):
        source = BENCH / "nxnext.tsv"
        top = BENCH / "nx-even-top32.tsv"
        inputs = np.load(top.with_suffix(".npy"), allow_pickle=False)
        panel = list(reconstruct(source, top))
        np.testing.assert_array_equal(inputs, np.stack([p[-1] for p in panel]))
        # Direct CPU inference at width 256 on the first selected bridge.
        word = "R2 D R2 D U2 F2 B2 U D' F2 B2 D U' R2 L2 U D2 F2 D2 F2 D' Uw2 L F' R' F D L B' R' U' B' U R' B2 D2 L' F2 L' D R' B' R B R D'"
        row = {
            "case": 1,
            "id": hashlib.sha256(inputs[0].tobytes()).hexdigest(),
            "mix": {"word": word, "moves": len(word.split()), "direct": word},
            "free": {"word": None, "moves": None},
        }
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "answers.jsonl"
            log.write_text(json.dumps(row))
            success, miss = verify(source, top, log, partial=True)
            self.assertIsNone(miss["total"])
            self.assertEqual(success["delta"], len(word.split()) - 19)
            cube(6).verify(panel[0][2], success["word"])
            with self.assertRaises(ValueError):
                verify(source, top, log)
            row["id"] = "wrong"
            log.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                verify(source, top, log, partial=True)


if __name__ == "__main__":
    unittest.main()
