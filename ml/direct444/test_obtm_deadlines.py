"""Cross-check deadline counts for the two OBTM puzzle sizes."""

import unittest
from itertools import accumulate, islice, pairwise, product

from n_geometry import Geometry
from obtm_bounds import decimal, positions, runs
from obtm_deadlines import (
    LIMIT,
    balls,
    escape,
    floor,
    landmarks,
    late_quarters,
    profile,
)


class DeadlineTests(unittest.TestCase):
    def test_normalize_middle_cut(self):
        g = Geometry(6)
        for f in range(3):
            for power in range(3):
                # The opposite face uses the same notation power. Its
                # physical axis points in the opposite direction already.
                a = 36 + 3 * f + power
                b = 36 + 3 * (f + 3) + power
                self.assertTrue((g.perm[a][g.frames] == g.perm[b]).all(1).any())
        # Conjugation keeps width, power and hence every segment admissible.
        for m, p in enumerate(g.perm):
            permitted = g.perm[m % 3 + 18 * (m // 18) : 18 * (1 + m // 18) : 3]
            for f in g.frames:
                self.assertTrue((permitted == f[p][f.argsort()]).all(1).any())

    def test_unrestricted_and_zero(self):
        for n in (5, 6):
            sequence = tuple(accumulate(islice(runs(n), LIMIT + 1)))
            self.assertEqual(balls((3,) * (n - 1)), sequence)
            self.assertEqual(late_quarters(n, LIMIT), sequence)
            self.assertEqual(late_quarters(n, 0), balls((3, 3) + (1,) * (n - 3)))
            self.assertEqual(
                profile(n, LIMIT), [min(c, positions(n)) for c in sequence]
            )

    def test_brute(self):
        for n in (5, 6):
            # One symbol per axis, block and allowed power. Directly test all
            # length-three sorted words, including mixed 90/180 degree runs.
            letters = range(9 * (n - 1))
            for k in range(4):
                count = 0
                for word in product(letters, repeat=3):
                    if any(
                        a // 3 % 3 == b // 3 % 3 and a // 3 >= b // 3
                        for a, b in pairwise(word)
                    ):
                        continue
                    if sum(a >= 18 and a % 3 != 1 for a in word) <= k:
                        count += 1
                values = late_quarters(n, k)
                self.assertEqual(values[3] - values[2], count)

    def test_bounds_and_exceptions(self):
        for n, q, m, goal, required in [(5, 20, 11, 55, 3), (6, 37, 13, 80, 5)]:
            p = positions(n)
            counts = profile(n, q, m)
            self.assertGreater(floor(n, counts), goal)
            self.assertTrue(all(b >= a for a, b in pairwise(counts)))
            x = escape(n, counts, goal) * p
            self.assertEqual(x.denominator, 1)
            free = balls((3,) * (n - 1))

            def remaining(y, p=p, free=free, counts=counts):
                return sum(
                    p - min(p, a, c + y) for a, c in zip(free, counts, strict=True)
                )

            self.assertGreater(remaining(int(x) - 1), goal * p)
            self.assertLessEqual(remaining(int(x)), goal * p)
            self.assertGreater(floor(n, profile(n, q, m, late=required - 1)), goal)
            self.assertLessEqual(floor(n, profile(n, q, m, late=required)), goal)
        self.assertEqual(decimal(floor(5, profile(5, 20, 11))), "56.884739")
        self.assertEqual(decimal(floor(6, profile(6, 37, 13))), "83.168030")
        self.assertEqual(landmarks("3Rw Uw' L Uw2 3Fw2 B"), (2, 5, 1))
        self.assertEqual(landmarks("B2 D'"), (0, 0, 2))
        with self.assertRaises(ValueError):
            profile(6, 37, 13, deepest=36)


if __name__ == "__main__":
    unittest.main()
