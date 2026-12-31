import unittest

import numpy as np
import torch
from five_stages import B
from n_generic import layers
from nx_axes import configure
from nx_rim import install as install_rim
from nx_rim import inverse, replay
from nx_strip import alternatives, assignments, install, lift
from test_nx_axes import harness


def fixture(front, key, a, b, high):
    """Four valid row exits, with an arbitrary legal suffix leading to them."""
    rng = np.random.default_rng(8145)
    pool = list(range(36)) if key == "l" else B

    def move(m):
        if m < 18:
            return m
        # A half turn can mix the colours without changing the solved axes.
        return 18 * (b - 1 if m % 3 == 1 else a) + m % 18

    scramble = torch.tensor([[move(m) for m in rng.choice(pool, 48)] for _ in range(4)])
    solved = torch.tensor(front.g.home[None]).expand(4, -1)
    full = replay(solved, scramble, front.moves)
    suffix = torch.tensor(
        [
            [
                front.pad,
                18 * a + 1,
                0,
                18 * b + 3,
                18 * a + 7,
                10,
                *(18 * depth + 3 for depth in range(b + 1, high)),
                18 * high + 5,
                18 * a + 10,
                18 * a + 16,
                6,
                18 * a + (0 if key == "l" else 3),
                18 * high + 7,
                18 * b + 4,
            ]
            for _ in range(4)
        ]
    )
    suffix[0, 1] = front.pad
    back = torch.where(suffix == front.pad, front.pad, inverse(suffix)).flip(1)
    roots = replay(full, back, front.moves)
    return roots, full, suffix


class StripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_exact_orbits_against_exhaustive_full_replay(self):
        for n, a, b, high in (
            (8, 1, 3, 3),
            (9, 1, 3, 3),
            (10, 1, 3, 4),
            (11, 1, 3, 4),
            (12, 1, 3, 4),
            (15, 2, 4, 5),
            (20, 2, 6, 7),
            (20, 2, 8, 9),
            (20, 1, 3, 9),
            (23, 1, 3, 10),
        ):
            f = harness(n)
            g = f.g
            for key in "lu":
                roots, full, suffix = fixture(f, key, a, b, high)
                owner, choice, paths, projected, sign, count = alternatives(
                    f, full, suffix, key, a, b, high, 63
                )
                all_owners, all_choices, all_paths, _ = assignments(suffix, a, b, 63)
                self.assertEqual(len(all_owners), count)
                physical = replay(roots[all_owners], all_paths, f.moves)
                # Compare the exact set of distinguishable next inputs,
                # not just the centre class of the returned trajectories.
                core = g.grid[:, a + 1 : -a - 1, a + 1 : -a - 1].ravel()
                target = torch.tensor(g.home[core] % 3)
                actual = physical[:, core] % 3
                solved = (
                    (target == 1) == (actual == 1) if key == "l" else target == actual
                )
                valid = solved.all(1)
                self.assertFalse(valid.all())
                selected = layers(n, a, b - 1, middle=True)
                positions = g.grid[:, selected][:, :, selected].ravel()
                views = physical[:, positions]
                true_p = (
                    f.sign(physical, b - 1) * 2
                    if key == "u"
                    else torch.zeros_like(all_owners)
                )
                model = f.engines[7].models[key]
                check = torch.cat(
                    (all_owners[:, None], model.features(views, true_p)), 1
                )
                observed = torch.cat(
                    (owner[:, None], model.features(projected, sign)), 1
                )
                torch.testing.assert_close(
                    torch.unique(check[valid], dim=0), torch.unique(observed, dim=0)
                )
                self.assertEqual(len(observed), len(torch.unique(observed, dim=0)))
                rows = torch.searchsorted(
                    all_owners * 64 + all_choices, owner * 64 + choice
                )
                torch.testing.assert_close(paths, all_paths[rows])
                torch.testing.assert_close(sign, true_p[rows])
                torch.testing.assert_close(observed, check[rows])
                self.assertTrue(valid[rows].all())

    @torch.inference_mode()
    def test_strict_and_delayed_sign_retain_baseline(self):
        f = harness(20)
        for key in "lu":
            for a in (1, 3):
                f.delay_sign = a > 1
                roots, full, suffix = fixture(f, key, a, 7, 8)
                prefix = torch.tensor([[0, 1, 3, f.pad]]).expand(4, -1)
                ids = torch.arange(4)
                start = roots, prefix, torch.full((4,), 3), ids
                result = (
                    full,
                    torch.cat((prefix, suffix), 1),
                    3 + (suffix != f.pad).sum(1),
                    ids,
                )
                stats: dict = {"evals": 0}
                x, paths, cost, parents = lift(
                    f, start, result, key, a, 7, 8, stats, 64, 2
                )
                self.assertGreater(len(x), 4)
                self.assertLessEqual(len(x), 12)
                self.assertTrue((cost[1:] >= cost[:-1]).all())
                torch.testing.assert_close(cost, result[2][parents])
                torch.testing.assert_close(paths[:, :4], prefix[parents])
                torch.testing.assert_close(
                    x, replay(roots[parents], paths[:, 4:], f.moves)
                )
                for i in range(4):
                    self.assertTrue((paths[parents == i] == result[1][i]).all(1).any())
                self.assertEqual(stats["strip"][0][:4], [key, a, 7, 8])

    @torch.inference_mode()
    def test_pair_wrapper_runs_only_once(self):
        f = harness(12)
        configure(f)
        install_rim(f)
        install(f)
        with self.assertRaises(ValueError):
            install(f)
        for key in "lu":
            x = torch.tensor(f.g.home[f.g.perm[18 * 5 + int(key == "u") * 3]][None])
            start = (
                x,
                torch.empty(1, 0, dtype=torch.long),
                torch.tensor([0]),
                torch.tensor([0]),
            )
            stats: dict = {"evals": 0, "steps": []}
            first = f.step(start, key, layers(12, 2, 5), 128, 1, stats, 2)
            result = f.step(first, key, layers(12, 2, 4, middle=True), 128, 1, stats, 2)
            self.assertIs(result, first)
            self.assertEqual(len(stats["strip"]), 1)
            self.assertEqual(stats["strip"][0][:4], [key, 2, 4, 5])

    @torch.inference_mode()
    def test_history_resets_and_skips_second_paired_call(self):
        front = harness(20)

        def prior(source, key, which, width, keep, stats, cap):
            high = which[2]
            if high == 8:
                return source
            if high == 9:
                stats.setdefault("paired", []).append([key])
            x, paths, cost, frames = source
            moves = torch.tensor([[18 * which[1] + 1, 18 * high + 7]])
            return (
                replay(x, moves, front.moves),
                torch.cat((paths, moves), 1),
                cost + 2,
                frames,
            )

        front.__dict__.update(step=prior)
        install(front, history=2)
        source = (
            torch.tensor(front.g.home[None]),
            torch.empty((1, 0), dtype=torch.long),
            torch.tensor([0]),
            torch.tensor([0]),
        )
        stats: dict = {"evals": 0}
        for key in "lu":
            for high in (9, 8, 7, 6, 5, 4):
                source = front.step(
                    source, key, layers(20, 1, high, middle=high < 9), 64, 4, stats, 32
                )
        expected = [[8, 9], [7, 9], [6, 9], [5, 7], [4, 6]]
        self.assertEqual([x[2:4] for x in stats["strip"]], expected * 2)

    def test_long_suffix_keeps_first_and_only_changes_allowed_depths(self):
        row = torch.tensor([[18, 4, 7, 54] * 80, [18, 36, 37, 90] * 80])
        owner, choice, paths, flip = assignments(row, 1, 4, 64)
        torch.testing.assert_close(paths[choice == 0], row)
        self.assertTrue(
            ((paths == row[owner]) | ((row[owner] == 18) & (paths == 54))).all()
        )
        torch.testing.assert_close(flip, (paths != row[owner]).sum(1) % 2)
        self.assertEqual(len(paths), 130)


if __name__ == "__main__":
    unittest.main()
