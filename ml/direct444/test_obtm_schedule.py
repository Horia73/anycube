"""Cross-check the relaxed language against the actual neural solver."""

import unittest
from itertools import product

from five_stages import ACTIONS as five
from n_band import ACTIONS as band
from n_generic import steps
from n_model import ACTIONS as inner
from obtm_bounds import bad_pair
from obtm_schedule import canonical_words, report, schedule


class Schedule(unittest.TestCase):
    def test_generic_alphabets(self):
        for n in (8, 9, 10, 12, 15, 20):
            front, rest = schedule(n)
            sequence = list(steps(n))
            expected = []
            for key, which in sequence:
                local = (
                    five[key]
                    if len(which) == 5
                    else (band if key in ("8", "9") else inner[key])
                )
                expected.append({18 * which[m // 18] + m % 18 for m in local})
            self.assertEqual(front, expected[: len(front)])
            for k in reversed(range(1, (n - 1) // 2)):
                expected.append(
                    {
                        m if m < 18 else m + 18 * (k - 1)
                        for key in "cpe"
                        for m in five[key]
                    }
                )
            expected.append(set(range(36)))
            self.assertEqual(front + rest, expected)

    def test_counts_with_overlapping_alphabets(self):
        stages = [{0, 1, 2, 4, 10}, {1, 3, 4, 5, 10, 19}, {1, 4, 7, 19}]
        letters = set.union(*stages)

        def keep(word):
            j = 0
            for i, m in enumerate(word):
                prev = j
                while j < len(stages) and m not in stages[j]:
                    j += 1
                if j == len(stages) or (i and prev == j and bad_pair(word[i - 1], m)):
                    return False
            return True

        count = canonical_words(stages)
        for d in range(5):
            self.assertEqual(next(count), sum(map(keep, product(letters, repeat=d))))

    def test_population(self):
        self.assertEqual(report(8), (8, "52.876304", "129.955547", 130))
