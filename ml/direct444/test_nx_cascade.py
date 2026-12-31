"""Schedule, contact pricing and physical replay checks for matching exits."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from n_band import ACTIONS, Band, bands
from n_contacts import Contact
from n_generic import Rows, layers, steps
from n_geometry import Geometry
from n_model import layout
from nx_bands import lift, replay
from nx_cascade import (
    edit_tables,
    following,
    install,
    predict,
    shortlist,
    substitutions,
    vary,
)
from nx_match import Matching


class PreferAlternatives:
    """A test scorer that forces an observable change in the physical paths."""

    def __init__(self, home):
        self.home = home

    def __call__(self, x, signs):
        return -(x != self.home).float().sum(1), torch.zeros(len(x), 72)

    def done(self, x, signs):
        return torch.zeros_like(signs, dtype=torch.bool)


class CascadeTest(unittest.TestCase):
    base: Rows

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g = Geometry(9)
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / "base.npz"
            archive: dict = {}
            Band(g, "9", 16, 1).export(archive)
            np.savez(filename, **archive)
            cls.base = Rows(9, "cpu", filename)
        cls.base.models["9"] = Contact(g, "9", 16, 1).eval()

    def test_schedule(self):
        for n in range(8, 33):
            for joint in (False, True):
                plan = list(steps(n, joint))
                for i, (key, which) in enumerate(plan):
                    expected = plan[i + 1] if i + 1 < len(plan) else None
                    if key not in ("8", "9", "q") or (
                        key == "q"
                        and expected is not None
                        and expected[0] not in ("8", "9")
                    ):
                        expected = None
                    self.assertEqual(
                        following(n, key, which), expected, (n, key, which)
                    )

    def test_diverse_and_affordable(self):
        # Protect the cheapest initial parent, choose the best lift of the
        # second one, and prefer another signature over either duplicate.
        owner = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4])
        choice = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0])
        score = torch.tensor([5, 4, 9, 1, 2, 7, 3, 0])
        hashes = torch.tensor([10, 11, 12, 13, 13, 14, 15, 10])
        idx = shortlist(owner, choice, score, hashes, 3, 1)
        self.assertEqual(idx.tolist(), [0, 3, 6])
        idx = shortlist(owner, choice, score, hashes, 5, 1)
        self.assertEqual(len(torch.unique(owner[idx])), 5)
        self.assertEqual(idx[0], 0)

    @torch.inference_mode()
    def test_contact_pricing(self):
        g = Geometry(9)
        eng = Matching(self.base, 0.5, 2, 1.0)
        x = torch.tensor(np.stack((g.home, g.apply("4Uw2"), g.apply("4Fw2 R 4Lw2"))))
        costs = {"evals": 0}
        value, keys = predict(eng, "9", x, 2, costs)
        self.assertEqual(costs["evals"], 9)
        self.assertEqual(value[0], 0)
        self.assertTrue(value.isfinite().all())
        idx = eng.search.idx
        self.assertTrue(torch.equal(keys, idx.hash(x[:, idx.sites])))
        model = eng.search.models["9"]
        z = x[:, idx.sites]
        v, l = model(z, None)
        for i in [1, 2]:
            candidates = torch.tensor(ACTIONS)[l[i, ACTIONS].topk(2).indices]
            y = z[i][idx.moves[candidates]]
            next_value = model(y, None)[0].masked_fill(model.done(y, None), 0)
            expected = 0.35 * v[i] + 0.65 * (1 + next_value.min())
            self.assertAlmostEqual(float(expected), float(value[i]), places=4)

    def fixture(self, n):
        g = Geometry(n)
        engine = Matching(self.base, None, 1, 0)
        index = engine.search.idx
        engine.search.models["9"] = PreferAlternatives(
            torch.tensor(Geometry(9).home)[index.sites]
        )
        first = g.n // 2 - 1
        which = layers(n, 1, 2, first, middle=n % 2 == 1)
        pad = len(g.perm)
        moves = torch.tensor(np.vstack((g.perm, np.arange(len(g.home)))))
        # Every parent ends at a state completed for the old band. The
        # spare cut width is a legal change on the next column only.
        seq = torch.tensor(
            [
                [0, 37, 18 * first + 1, pad],
                [1, 40, 18 * first + 4, pad],
                [2, 43, 18 * first + 7, 1],
                [9, 46, 18 * first + 10, 1],
            ]
        )
        x = torch.tensor(g.home[None]).repeat(len(seq), 1)
        start = replay(x, seq, moves, pad, True)
        labels = torch.tensor([4, 3, 2, 1])
        cost = (seq != pad).sum(1)
        initial = (start, seq[:, :0], torch.zeros_like(cost), labels)

        def step(source, key, selected, width, keep, stats, cap):
            self.assertEqual((width, keep), (4, 4))
            stats["steps"].append([key, int(cost[0]), keep])
            return x, seq, cost, labels

        front = SimpleNamespace(
            g=g, pad=pad, dev="cpu", moves=moves, engines={9: engine}, step=step
        )
        return front, initial, which, seq

    @torch.inference_mode()
    def test_physical_replay_and_composition(self):
        for n in (10, 11, 12, 15, 20):
            for commit in (True, False):
                front, source, which, seq = self.fixture(n)
                install(front, children=0, commit=commit)
                key = str(len(which))
                stats: dict = {"steps": [], "evals": 0}
                result = front.step(source, key, which, 4, 2, stats, 20)
                x, trace, cost, _ = result
                self.assertEqual(len(x), 2)
                self.assertEqual(stats["steps"][0][2], 2)
                self.assertEqual(stats["cascade"][0][-2], int(commit))
                self.assertTrue(torch.equal(trace[0], seq[0]))
                self.assertTrue((cost[1:] >= cost[:-1]).all())
                ids = front.g.grid[:, which][:, :, which].ravel()
                self.assertTrue((x[:, ids] == torch.tensor(front.g.home[ids])).all())
                # The existing broad lift is still legal on these results.
                out = lift(
                    front,
                    source,
                    result,
                    key,
                    which,
                    stats,
                    variants=8,
                    copies=2,
                    history=10,
                )
                for state, word, paid, frame in zip(*out, strict=True):
                    row = 4 - int(frame)
                    actual = [m for m in word.tolist() if m != front.pad]
                    self.assertEqual(len(actual), int(paid))
                    solved = front.g.apply(front.g.word(actual), source[0][row].numpy())
                    self.assertTrue(np.array_equal(solved, state.numpy()))

    def test_all_single_edits(self):
        # Enumerate all permitted one-token substitutions independently
        # on all stickers, including different faces and interior padding.
        rng = np.random.default_rng(5768)
        for size in (8, 9):
            g = Geometry(size)
            paths = rng.choice(ACTIONS, (4, 9))
            paths[:, 3] = 72
            ends = np.stack(
                [g.apply(g.word(row)) for row in rng.choice(ACTIONS[:-6], (4, 8))]
            )
            sites, perm, undo, choices = edit_tables(size, torch.device("cpu"))
            owners, columns, codes = substitutions(
                torch.tensor(ends[:, sites]),
                torch.tensor(paths),
                perm,
                undo,
                choices,
                1000,
            )
            proposed = set(
                zip(owners.tolist(), columns.tolist(), codes.tolist(), strict=True)
            )
            valid = set()
            for row, (seq, end) in enumerate(zip(paths, ends, strict=True)):
                inverse = [m // 3 * 3 + 2 - m % 3 for m in seq[::-1] if m != 72]
                start = g.apply(g.word(inverse), end)
                for col, m in enumerate(seq):
                    if m == 72:
                        continue
                    options = [72]
                    if m % 3 == 1:
                        options.extend(
                            d + m % 18 for d in (0, 18, 36, 54) if d != m // 18 * 18
                        )
                    for replacement in options:
                        candidate = seq.copy()
                        candidate[col] = replacement
                        physical = g.apply(g.word(candidate[candidate != 72]), start)
                        strips = physical[bands(g)]
                        if (strips == strips[:, :1]).all():
                            valid.add((row, col, replacement))
            self.assertTrue(valid)
            self.assertEqual(proposed, valid)

    def test_edited_costs_and_prior_goals(self):
        front, _, _, _ = self.fixture(14)
        g = front.g
        # The second row has already joined columns five and six. Moving
        # the cut in column four must also leave the first row paired.
        which = layers(14, 2, 3, 4, middle=True)
        suffix = torch.tensor([[73, 40, 1, 55, 0, front.pad], [76, 43, 1, 58, 4, 0]])
        full = torch.tensor(g.home[None]).repeat(2, 1)
        roots = replay(full, suffix, front.moves, front.pad, True)
        labels = torch.tensor([0, 1])
        source = (roots, suffix[:, :0], labels * 0, labels)
        steps = {"steps": [["9", 5, 2]]}
        result = vary(
            front,
            source,
            (full, suffix, (suffix != front.pad).sum(1), labels),
            which,
            4,
            steps,
        )
        self.assertGreater(len(result[0]), 2)
        self.assertLess(int(result[2][0]), 5)
        self.assertEqual(steps["steps"][0][1], int(result[2][0]))
        _, strip, near = layout(Geometry(7))
        for x, path, paid, origin in zip(*result, strict=True):
            seq = path[path != front.pad].tolist()
            self.assertEqual(len(seq), int(paid))
            actual = g.apply(g.word(seq), roots[int(origin)].numpy())
            self.assertTrue(np.array_equal(actual, x.numpy()))
            for k in (3, 4, 5, 6):
                rows = [0, 1, 2, k, 11, 12, 13]
                q = actual[g.grid[:, rows][:, :, rows].ravel()]
                self.assertTrue((q[strip.ravel()] == q[near]).all())
            for k in (4, 5, 6):
                row = layers(14, 2, 3, k, middle=k < 6)
                y = actual[g.grid[:, row][:, :, row].ravel()]
                contact = y[bands(Geometry(len(row)))]
                self.assertTrue((contact == contact[:, :1]).all())

    def test_arguments_and_unrelated_steps(self):
        front, source, which, _ = self.fixture(10)
        with self.assertRaises(ValueError):
            install(front, trials=0)
        front.step = lambda *args: args
        install(front)
        args: tuple = (source, "l", which, 64, 3, {}, 40)
        self.assertEqual(front.step(*args)[1:], args[1:])
        with self.assertRaises(ValueError):
            install(front)


if __name__ == "__main__":
    unittest.main()
