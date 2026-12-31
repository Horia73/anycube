import csv
import itertools
import unittest

import numpy as np
from distance import counts
from distance import positions as small_count
from meet_bound import positions5
from obtm_bounds import (
    BENCH,
    SIZES,
    Geometry,
    bad_pair,
    bounds,
    lifted,
    positions,
    runs,
    surviving,
)
from obtm_cases import centre_indices, centres, certificate, lookahead, seam_indices


class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (BENCH / "obtm-shortlex.tsv").open() as f:
            cls.rules = {
                bytes.fromhex(u): bytes.fromhex(v)
                for u, v in csv.reader(f, delimiter="\t")
            }

    def test_population_and_tails(self):
        self.assertEqual(positions(2), 3674160)
        self.assertEqual(positions(3), small_count(3))
        self.assertEqual(positions(4), small_count(4))
        self.assertEqual(positions(5), positions5())
        self.assertEqual(bounds([1, 3, 7], 10)[1], [9, 6])

    def test_run_recurrence_matches_forbidden_pairs(self):
        for n in range(2, 9):
            letters = range(9 * (n - 1))
            rules = {bytes([i, j]) for i in letters for j in letters if bad_pair(i, j)}
            self.assertEqual(
                list(itertools.islice(surviving(rules), 29)),
                list(itertools.islice(runs(n), 29)),
            )

    def test_matches_independent_automaton(self):
        for n in (3, 4, 5):
            rules = lifted(Geometry(n), self.rules)
            self.assertEqual(
                list(itertools.islice(surviving(rules), 11)),
                counts(rules, 9 * (n - 1), 10),
            )
        with (BENCH / "direct444-distance.tsv").open() as f:
            expected = [int(r["words"]) for r in csv.DictReader(f, delimiter="\t")]
        self.assertEqual(
            list(
                itertools.islice(
                    surviving(lifted(Geometry(4), self.rules)), len(expected)
                )
            ),
            expected,
        )

    def test_false_identity_rejected(self):
        with self.assertRaises(ValueError):
            lifted(Geometry(5), {bytes([0, 5, 0]): bytes([1])})

    def test_small_ball(self):
        for n in (2, 3, 4, 5):
            g = Geometry(n)
            sites = seam_indices(g)
            indices = centre_indices(g)
            words = surviving(lifted(g, self.rules))
            frontier = {g.solved.tobytes()}
            seen = set()
            for d in range(4):
                self.assertLessEqual(len(frontier), next(words))
                for x in sorted(frontier)[:20]:
                    state = np.frombuffer(x, dtype=np.uint8)
                    a = certificate(state, sites, n)
                    b = centres(state, indices, n)
                    self.assertLessEqual(
                        lookahead(g, state, sites, indices, sum(map(max, a, b))), d
                    )
                if d < 3:
                    seen.update(frontier)
                    frontier = {
                        np.frombuffer(x, dtype=np.uint8)[p].tobytes()
                        for x in frontier
                        for p in g.generators
                    } - seen


class Boundaries(unittest.TestCase):
    def test_cycle_weight(self):
        def weight(k):
            return (2 * k) // 3

        for a, b in itertools.product(range(1, 25), repeat=2):
            diff = weight(a + b) - weight(a) - weight(b)
            self.assertIn(diff, (0, 1))
        for parts in itertools.product((1, 2, 3), repeat=4):
            self.assertLessEqual(weight(sum(parts)) - sum(map(weight, parts)), 2)

    def test_every_width_and_power_after_rotations(self):
        rng = np.random.default_rng(16)
        for n in SIZES:
            g = Geometry(n)
            sites = seam_indices(g)
            indices = centre_indices(g)

            def measure(x, n=n, sites=sites, indices=indices):
                return np.array([certificate(x, sites, n), centres(x, indices, n)])

            state = g.solved
            for m in rng.integers(len(g.generators), size=30):
                state = state[g.generators[m]]
            for axis in range(3):
                orient = g.turn(axis, n, 1)
                np.testing.assert_array_equal(measure(state), measure(state[orient]))
                state = state[orient]
                for w in range(1, n // 2 + 1):
                    for power in (1, 2, 3):
                        neg = g.turn(axis + 3, w, power)
                        comp = g.turn(axis, n - w, power)
                        np.testing.assert_array_equal(neg[g.turn(axis, n, power)], comp)
                        for move in (g.turn(axis, w, power), neg):
                            after = state[move]
                            change = np.abs(measure(after) - measure(state))
                            allowed = np.zeros(n // 2, dtype=int)
                            allowed[w - 1] = 1
                            self.assertTrue((change <= allowed).all())
                            state = after


if __name__ == "__main__":
    unittest.main()
