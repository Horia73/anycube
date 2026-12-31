"""Lifting, orbit invariance and replay checks on even and odd cubes."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from n_band import ACTIONS, bands
from n_generic import layers
from n_geometry import Geometry
from n_model import layout
from nx_bands import project_moves, replay, transport
from nx_depth import lift, plans, prepare, projection


class ContactLoss:
    def __init__(self):
        self.sites = torch.tensor(bands(Geometry(9)))

    def __call__(self, x, sign):
        strips = x[:, self.sites]
        return (strips != strips[:, :, 1:2]).float().sum((1, 2)), None

    def done(self, x, sign):
        return self(x, sign)[0] == 0


def front_for(n):
    g = Geometry(n)
    return SimpleNamespace(
        g=g,
        pad=len(g.perm),
        dev="cpu",
        moves=torch.tensor(np.vstack((g.perm, np.arange(len(g.home))))),
        engines={9: SimpleNamespace(models={"9": ContactLoss()})},
    )


class DepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_future_orbits_under_every_matching_turn(self):
        sites, table, _ = transport("cpu")
        for n in (12, 13, 16, 20, 24, 32):
            front = front_for(n)
            b = n // 2 - 1
            for a in {1, b - 4}:
                next_sites = projection(front, a, b - 1)[sites]
                following = projection(front, a, b - 2)[sites]
                depths = [0, a, a + 1, b - 1]
                for move in ACTIONS:
                    physical = depths[move // 18] * 18 + move % 18
                    for observed in (next_sites, following):
                        self.assertTrue(
                            torch.equal(
                                front.moves[physical, observed], observed[table[move]]
                            )
                        )
                for half in range(1, 18, 3):
                    extra = (b - 2) * 18 + half
                    self.assertTrue(
                        torch.equal(
                            front.moves[extra, next_sites], next_sites[table[36 + half]]
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            front.moves[extra, following], following[table[54 + half]]
                        )
                    )

    def test_reopening_provisional_cuts(self):
        # The previous provisional column is now the next search target.
        raw = torch.tensor([[37, 91, 4, 109, 112, 180]])
        owner, choice, paths = plans(raw, 1, 6, 180, 96)
        self.assertEqual(choice.tolist(), [0, 1, 2, 3])
        self.assertEqual(len(torch.unique(paths, dim=0)), 4)
        self.assertTrue(torch.equal(paths[0], raw[0]))
        self.assertTrue(torch.equal(paths[:, 2:], raw[owner, 2:]))
        self.assertTrue((paths[1:, 1] == 37).any())

    def test_greedy_mismatch_and_pulled_back_targets(self):
        _, moves, _ = transport("cpu")
        rng = np.random.default_rng(90755)
        a, b, pad = 2, 8, 180
        legal = [
            *range(18),
            pad,
            *[d * 18 + i for d in (a, a + 1, b - 1, b, b + 1) for i in range(1, 18, 3)],
        ]
        paths = torch.tensor(rng.choice(legal, (128, 40)))
        x, z = torch.tensor(rng.integers(0, 2, (2, 128, 96), dtype=np.uint8))
        chosen, before, after, forecast = prepare(x, z, paths, a, b, pad)
        self.assertTrue((after <= before).all())
        self.assertTrue((after < before).any())
        self.assertTrue(
            (
                (paths == chosen) | ((paths // 18 == a + 1) & (chosen // 18 == b - 2))
            ).all()
        )
        original = project_moves(paths, a, b, pad)
        self.assertTrue(torch.equal(original, project_moves(chosen, a, b, pad)))
        actual = replay(z, project_moves(chosen, a, b - 1, pad), moves, 72)
        self.assertTrue(torch.equal(actual, forecast))
        self.assertTrue(
            torch.equal(after, (replay(x, original, moves, 72) != actual).sum(1))
        )

        target = z
        anchor = replay(target, original, moves, 72, True)
        changed, before, after, end = prepare(anchor, x, paths, a, b, pad, refine=True)
        self.assertTrue(
            torch.equal(before, (replay(x, original, moves, 72) != target).sum(1))
        )
        self.assertTrue((after <= before).all())
        self.assertTrue((after < before).any())
        self.assertTrue(
            torch.equal(end, replay(x, project_moves(changed, a, b, pad), moves, 72))
        )
        self.assertTrue(torch.equal(after, (end != target).sum(1)))
        frozen = ~torch.isin(paths // 18, torch.tensor([a + 1, b - 1]))
        self.assertTrue(torch.equal(paths[frozen], changed[frozen]))

    def test_full_lifts_preserve_completed_rows_and_costs(self):
        rng = np.random.default_rng(19982)
        for n in (14, 15, 20):
            front = front_for(n)
            g = front.g
            a, b = 2, n // 2 - 1
            which = layers(n, a, a + 1, b, middle=bool(n % 2))
            # The two uncompleted columns may be different. The current and
            # deeper columns, earlier row contacts and axes are already good.
            mix = [
                *range(18),
                *[
                    d * 18 + j
                    for d in (a, a + 1, b - 2, b - 1)
                    for j in range(1, 18, 3)
                ],
            ]
            full = torch.tensor(
                np.stack([g.apply(g.word(m)) for m in rng.choice(mix, (4, 42))])
            )
            tokens = [
                *range(18),
                *[d * 18 + j for d in (a, a + 1, a + 1, b) for j in range(1, 18, 3)],
            ]
            paths = torch.tensor(rng.choice(tokens, (4, 37)))
            paths[0, :3] = front.pad
            paths[1, :2] = front.pad
            paths[2, 0] = front.pad
            roots = replay(full, paths, front.moves, front.pad, True)
            labels = torch.arange(len(paths))
            source = (roots, paths[:, :0], labels * 0, labels)
            result = (full, paths, (paths != front.pad).sum(1), labels)
            for refine in (False, True):
                stats: dict = {"evals": 0}
                front.depth_refine = refine
                x, p, c, f = lift(
                    front, source, result, str(len(which)), which, stats, variants=8
                )
                self.assertGreater(len(x), len(roots))
                self.assertTrue((c[1:] >= c[:-1]).all())
                report = stats["depth_lifts"][0]
                self.assertLessEqual(report[-1], report[-2])
                _, strip, near = layout(Geometry(7))
                ids = g.grid[:, which][:, :, which].ravel()
                for state, seq, paid, origin in zip(x, p, c, f, strict=True):
                    moves = seq[seq != front.pad].tolist()
                    self.assertEqual(len(moves), int(paid))
                    physical = g.apply(g.word(moves), roots[origin].numpy())
                    self.assertTrue(np.array_equal(physical, state.numpy()))
                    self.assertTrue(torch.equal(state[ids], full[origin, ids]))
                    for col in range(3, n // 2 + 1):
                        table = [0, 1, 2, col, n - 3, n - 2, n - 1]
                        y = physical[g.grid[:, table][:, :, table].ravel()]
                        self.assertTrue((y[strip.ravel()] == y[near]).all())
                    self.assertTrue(
                        all(g.sign(physical, k) == 0 for k in range(1, n // 2))
                    )

    def test_history_and_limits(self):
        front = front_for(12)
        suffix = torch.tensor([[37, 1, 43, 91, 16]])
        x = torch.tensor(front.g.home[None])
        labels = torch.tensor([10])
        source = (x, suffix[:, :0], labels * 0, labels)
        first = (replay(x, suffix, front.moves, front.pad), suffix, labels - 5, labels)
        stats = {"evals": 0}
        lift(front, source, first, "8", layers(12, 1, 2, 5), stats)
        trace = torch.cat((suffix, torch.tensor([[4, 73]])), 1)
        second = (replay(x, trace, front.moves, front.pad), trace, labels - 3, labels)
        which = layers(12, 1, 2, 4, middle=True)
        self.assertIs(lift(front, first, second, "9", which, stats, history=0), second)
        self.assertGreater(len(lift(front, first, second, "9", which, stats)[0]), 1)
        self.assertIs(lift(front, first, second, "q", which, stats), second)
        self.assertIsNone(lift(front, first, None, "9", which, stats))
        with self.assertRaises(ValueError):
            lift(front, first, second, "9", which, stats, variants=0)


if __name__ == "__main__":
    unittest.main()
