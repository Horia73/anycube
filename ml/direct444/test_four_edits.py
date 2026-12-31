"""Independent enumeration of interleaved early edits."""

import unittest
from itertools import combinations, product

import numpy as np
from cube import SOLVED, Cube
from finish import unpack
from four_edits import (
    ID,
    apply,
    examine,
    factors,
    matches,
    neighbours,
    orbit,
    prefix,
    substitutions,
    words,
)
from middle_search import convert
from test_cube import GEOMETRY


class EditsTests(unittest.TestCase):
    cube: Cube

    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)

    def ids(self, text):
        return [self.cube.names.index(s) for s in text.split()]

    def scramble(self, text):
        m = self.ids(text)
        inv = [i // 3 * 3 + 2 - i % 3 for i in m[::-1]]
        state = apply(self.cube, SOLVED, inv)
        self.cube.verify(state, text)
        return state

    def test_edit_factor_replays_all_stickers(self):
        moves = self.ids("Uw' Bw U D Fw2 B' R Rw2")
        original = apply(self.cube, ID, moves)
        rng = np.random.default_rng(4261)
        for family, width in (("width", 2), ("power", 6), ("axis", 12), ("all", 36)):
            choices = substitutions(moves, family)
            self.assertEqual(choices.shape, (len(moves), width))
            self.assertTrue(
                all(
                    m not in row and len(set(row)) == width
                    for row, m in zip(choices, moves, strict=True)
                )
            )
            table = factors(self.cube, moves, choices)
            for _ in range(40):
                sites = np.sort(
                    rng.choice(len(moves), size=rng.integers(1, 7), replace=False)
                )
                labels = sites * width + rng.integers(0, width, len(sites))
                x = original
                for idx in labels:
                    x = x[table[idx]]
                moved = words(moves, labels, choices)
                np.testing.assert_array_equal(x, apply(self.cube, ID, moved))

    def test_meet_keeps_every_legal_edit(self):
        c = self.cube
        text = "R Rw U Uw Fw2 U' B"
        state = self.scramble(text)
        moves = self.ids(text)[:5]
        for family, max_edits in (("width", 5), ("power", 3), ("axis", 2), ("all", 2)):
            options = substitutions(moves, family)
            width = options.shape[1]
            table = factors(c, moves, options)
            for k, joined in matches(table, max_edits, width):
                expected = []
                candidates = []
                for sites in combinations(range(len(moves)), k):
                    for choices in product(range(width), repeat=k):
                        edited = moves.copy()
                        codes = []
                        for site, choice in zip(sites, choices, strict=True):
                            edited[site] = int(options[site, choice])
                            codes.append(site * width + choice)
                        expected.append(tuple(codes))
                        candidates.append(
                            apply(c, state, [m for m in edited if m >= 0])
                        )
                good, _ = convert(c, np.stack(candidates))
                valid = {expected[i] for i in good}
                actual = set(map(tuple, joined.tolist()))
                self.assertEqual(len(actual), len(joined))
                self.assertTrue(valid.issubset(actual))
                self.assertTrue(actual.issubset(set(expected)))

    def test_prefix_releases_only_outer_motion(self):
        c = self.cube
        moves = self.ids("U R L R' L' U' Uw D F")
        self.assertEqual(prefix(moves), self.ids("Uw"))
        np.testing.assert_array_equal(
            apply(c, ID, moves), apply(c, ID, self.ids("Uw D F"))
        )
        self.assertEqual(prefix(self.ids("Uw R' R Uw' B2")), [])
        self.assertEqual(prefix(self.ids("Uw R Uw2 D B'")), self.ids("Uw R Uw2"))

    def test_candidates_are_distinct_and_exact(self):
        c = self.cube
        word = "R Rw U Uw F U' B"
        state = self.scramble(word)
        original = self.ids(word)[:4]
        _, base = convert(c, apply(c, state, original)[None])
        nearby = neighbours(c, base[0])
        result = examine(c, state, word, 3, "power")
        self.assertEqual(result["paid"], 4)
        self.assertTrue(result["candidates"])
        seen: set[bytes] = set()
        for row in result["candidates"]:
            edited = original.copy()
            for site, move in row["edits"]:
                edited[site] = move
            self.assertEqual(prefix([m for m in edited if m >= 0]), row["prefix"])
            self.assertLess(len(row["prefix"]), 4)
            x = apply(c, state, row["prefix"])
            ok, packed = convert(c, x[None])
            self.assertEqual(ok.tolist(), [0])
            self.assertEqual(packed[0].tolist(), row["packed"])
            home = unpack(packed, False)[0]
            key, gap = orbit(c, home, nearby)
            self.assertEqual(gap, row["gap_capped"])
            self.assertNotIn(key, seen)
            seen.add(key)
            for i in range(24):
                rotated = c.colors[i].argsort().astype(np.uint8)[home[c.frames[i]]]
                self.assertEqual(orbit(c, rotated, nearby), (key, gap))

    def test_invalid_reference(self):
        with self.assertRaises(ValueError):
            examine(self.cube, SOLVED, "U")
        with self.assertRaises(ValueError):
            examine(self.cube, SOLVED, "U U'")


if __name__ == "__main__":
    unittest.main()
