import unittest

import numpy as np
import torch
from five_stages import B
from n_generic import layers
from nx_axes import configure
from nx_rim import install, replay
from test_nx_axes import harness


class RimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_short_masks_and_b_restriction(self):
        front = harness(8)
        rim = install(front, trials=16)
        row = torch.tensor([[0, front.pad, 1, 7, 39, 10, 16, 6]])
        wide = rim.assignments(row, "b")[0]
        self.assertEqual(len(torch.unique(wide, dim=0)), 16)
        for mask in wide:
            self.assertTrue(all(int(m) + 18 in B for m in row[0, mask]))
        self.assertFalse(wide[:, [0, 1, 4, 7]].any())
        with self.assertRaises(ValueError):
            install(front)

    @torch.inference_mode()
    def test_all_trials_project_to_physical_turns(self):
        rng = np.random.default_rng(35862)
        for n in (8, 9, 10, 12, 15, 20):
            f = harness(n)
            rim = install(f, trials=12)
            g = f.g
            root = torch.tensor(g.apply(g.word(rng.integers(f.pad, size=72))))[None]
            for a, (indices, protected) in rim.views.items():
                for key in "ab":
                    pool = range(36) if key == "a" else B
                    row = torch.tensor(
                        [
                            m
                            if m < 18
                            else 18 * int(rng.integers(a, rim.first + 1)) + m % 18
                            for m in rng.choice(list(pool), 32)
                        ]
                    )[None]
                    row[0, 8] = f.pad
                    full = replay(root, row, f.moves)
                    toggle = rim.assignments(row, key)
                    projected = rim.project(full[:, indices], row, toggle)
                    changed = row + 18 * (a - 1) * toggle[0].long()
                    physical = replay(root.expand(len(changed), -1), changed, f.moves)
                    torch.testing.assert_close(
                        projected, physical[:, indices[rim.strip]]
                    )
                    torch.testing.assert_close(
                        physical[:, protected],
                        full[:, protected].expand(len(changed), -1),
                    )
                    if key == "b":
                        for k in range(1, rim.first + 1):
                            old = f.sign(full, k)
                            torch.testing.assert_close(
                                f.sign(physical, k), old.expand(len(changed))
                            )

    @torch.inference_mode()
    def test_active_row_only_and_parent_budget(self):
        for key in "ab":
            f = harness(12)
            rim = install(f, trials=32, extra=6, per_parent=2)
            g = f.g
            frame = torch.arange(3)
            # All B moves preserve prior R/L staging. Half turns are
            # eligible for widening while the quarter turns stay narrow.
            prefix = torch.tensor(
                [[21, 19, 25, 30, 7, 9], [30, 25, 19, 21, 0, 9], [21, 21, 19, 30, 0, 1]]
            )
            row = (
                torch.tensor([[1, 7, 10, 16, 9, 0, 1, 16, 18 * 4 + 3, 7, 10]])
                .expand(3, -1)
                .clone()
            )
            row[0, 2] = f.pad
            paths = torch.cat((prefix, row), 1)
            home = torch.tensor(g.home[None]).expand(3, -1)
            full = replay(home, paths, f.moves)
            cost = (paths != f.pad).sum(1)
            stats: dict = {"evals": 0}
            result = rim.extend(
                (full, paths, cost, frame), key, 2, prefix.shape[1], 3, stats
            )
            states, words, length, ids = result
            self.assertGreater(len(states), 3)
            self.assertLessEqual(len(states), 9)
            self.assertTrue((length[1:] >= length[:-1]).all())
            self.assertTrue((ids.bincount() <= 3).all())
            torch.testing.assert_close(length, cost[ids])
            torch.testing.assert_close(words[:, : prefix.shape[1]], prefix[ids])
            torch.testing.assert_close(states, replay(home[ids], words, f.moves))
            for parent in range(3):
                self.assertTrue((words[ids == parent] == paths[parent]).all(1).any())
            if key == "b":
                ct = g.grid[:, 1:-1, 1:-1].ravel()
                target = torch.tensor(g.home[ct] % 3 == 1)
                self.assertTrue(((states[:, ct] % 3 == 1) == target).all())

    @torch.inference_mode()
    def test_installed_after_paired_steps(self):
        f = harness(10)
        configure(f)
        original = f.step

        def add_faces(source, key, which, width, keep, stats, cap):
            if key != "a":
                return original(source, key, which, width, keep, stats, cap)
            x, paths, cost, frames = source
            extra = torch.tensor([[0, 1, 6, 9, 10, 7, 16, 2]])
            return (
                replay(x, extra, f.moves),
                torch.cat((paths, extra), 1),
                cost + extra.shape[1],
                frames,
            )

        f.__dict__.update(step=add_faces)
        install(f)
        prefix = torch.tensor([[0, 18, 21, 24, 1, 19, 25]])
        x = replay(torch.tensor(f.g.home[None]), prefix, f.moves)
        source = x, prefix, torch.tensor([prefix.shape[1]]), torch.tensor([0])
        stats: dict = {"evals": 0, "steps": []}
        for depth in (4, 3):
            source = f.step(
                source, "l", layers(10, 2, depth, middle=depth == 3), 8, 1, stats, 3
            )
        result = f.step(source, "a", layers(10, 2, middle=True), 8, 16, stats, 3)
        self.assertEqual(len(stats["paired"]), 1)
        self.assertEqual(len(stats["rim"]), 1)
        self.assertGreater(len(result[0]), 1)
        self.assertTrue((result[1][:, : prefix.shape[1]] == prefix).all())


if __name__ == "__main__":
    unittest.main()
