"""Partial transfer and full replay for alternative physical band cuts."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from n_band import bands
from n_contacts import Contact
from n_generic import layers
from n_geometry import Geometry
from n_model import layout
from nx_bands import alternatives, assignments, lift, replay


def engine(n):
    g = Geometry(n)
    return SimpleNamespace(
        g=g,
        dev="cpu",
        pad=len(g.perm),
        moves=torch.tensor(np.vstack((g.perm, np.arange(len(g.home))))),
        engines={
            9: SimpleNamespace(models={"9": Contact(Geometry(9), "9", 16, 1).eval()})
        },
    )


def band(n, a, b):
    return layers(n, a, a + 1, b, middle=n % 2 == 1 or b < n // 2 - 1)


def project(g, which):
    return g.grid[:, which][:, :, which].ravel()


class BandLiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_combinations_and_long_history(self):
        for size in (0, 1, 4, 9, 87):
            raw = torch.tensor([[0, 19, *([37] * size), 90]])
            owners, choice, paths = assignments(raw, 1, 4, 90, 16)
            self.assertEqual(len(choice), min(16, 2**size))
            self.assertTrue(torch.equal(paths[0], raw[0]))
            self.assertTrue((owners == 0).all())
            self.assertTrue(((paths == raw) | ((raw == 37) & (paths == 55))).all())

    def test_transfer_on_real_orbits(self):
        rng = np.random.default_rng(6259)
        for n in (10, 11, 12, 15, 20):
            r = engine(n)
            g = r.g
            first = n // 2 - 1
            for a, b in {(1, first), (1, 4), (first - 3, first)}:
                # The past active cut might include a central even slice.
                # Exercise orientation changes with quarter and half turns.
                seq = [
                    0,
                    18 * (a + 1) + 7,
                    18 * b + 1,
                    18 * a + 4,
                    2,
                    18 * (a + 1) + 16,
                    18 * b + 10,
                    r.pad,
                ]
                paths = torch.tensor([seq])
                x = g.apply(g.word(rng.integers(0, r.pad, size=130)))
                root = torch.tensor(x[None])
                full = replay(root, paths, r.moves, r.pad)
                owners, _, lifted, predicted = alternatives(r, full, paths, a, b, 16)
                self.assertGreater(len(owners), 1)
                actual = replay(root[owners], lifted, r.moves, r.pad)
                # The changed depth cannot affect this or any deeper band.
                for k in range(b, first + 1):
                    ids = project(g, band(n, a, k))
                    self.assertTrue((actual[:, ids] == full[:, ids]).all())
                ids = project(g, band(n, a, b - 1))
                model = r.engines[9].models["9"]
                y = actual[:, ids]
                self.assertTrue(
                    torch.equal(
                        model.features(y, None), model.features(predicted, None)
                    )
                )
                self.assertTrue(
                    torch.equal(model.done(y, None), model.done(predicted, None))
                )
                # The original Band model reads only these same strips.
                cells = bands(Geometry(9)).ravel()
                self.assertTrue(torch.equal(y[:, cells], predicted[:, cells]))

    def test_old_row_pairs_and_preceding_bands(self):
        r = engine(15)
        g = r.g
        a, b = 2, 5
        paths = torch.tensor([[55, 1, 64, 37, 91, 61, 43, 7, 4, 58, 103]])
        full = torch.tensor(g.home[None])
        roots = replay(full, paths, r.moves, r.pad, reverse=True)
        owners, _, lifted = assignments(paths, a, b, r.pad, 16)
        grown = replay(roots[owners], lifted, r.moves, r.pad)
        # Previously completed matching between rows 1 and 2 must hold
        # on every column, even those not shown in the active projection.
        _, strip, near = layout(Geometry(7))
        for col in range(3, g.n // 2 + 1):
            ids = project(g, [0, 1, 2, col, 12, 13, 14])
            x = grown[:, ids]
            self.assertTrue((x[:, strip.ravel()] == x[:, near]).all())
        ct = g.grid[:, 1:-1, 1:-1].ravel()
        self.assertTrue((grown[:, ct] % 3 == full[:, ct] % 3).all())
        for x in grown.numpy():
            self.assertTrue(all(g.sign(x, k) == 0 for k in range(1, g.n // 2)))

    def test_history_reopens_only_same_row(self):
        r = engine(12)
        g = r.g
        x = torch.tensor(g.home[None])
        f = torch.tensor([7])
        paths = torch.tensor([[37, 1, 43, 91, 16]])
        source = (x, paths[:, :0], f * 0, f)
        step1 = (replay(x, paths, r.moves, r.pad), paths, torch.tensor([5]), f)
        stats = {"evals": 0}
        expanded = lift(r, source, step1, "8", band(12, 1, 5), stats, history=2)
        self.assertTrue(len(expanded[0]) > 1)
        # No shallow cut is present in the new step. All new choices have
        # to come from re-opening the first step, preserving originals.
        trace = torch.cat((paths, torch.tensor([[4, 73]])), 1)
        step2 = (replay(x, trace, r.moves, r.pad), trace, torch.tensor([7]), f)
        which = band(12, 1, 4)
        self.assertIs(lift(r, step1, step2, "9", which, stats), step2)
        y, moves, costs, frames = lift(r, step1, step2, "9", which, stats, history=2)
        self.assertTrue(len(y) > 1)
        self.assertTrue(torch.equal(moves[0], trace[0]))
        self.assertTrue((frames == f).all() and (costs == 7).all())
        for seq, result in zip(moves.tolist(), y, strict=True):
            self.assertTrue(np.array_equal(g.apply(g.word(seq)), result.numpy()))
        self.assertIs(lift(r, step1, step2, "q", which, stats), step2)
        self.assertIsNone(lift(r, step1, None, "8", which, stats))


if __name__ == "__main__":
    unittest.main()
