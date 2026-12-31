"""Small independent oracles for the projected nine-layer matching search."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from n_band import ACTIONS, Band
from n_contacts import Contact
from n_generic import Rows
from n_geometry import Geometry
from nx_match import Compact, Guidance, Look, Patterns, install


class MatchTest(unittest.TestCase):
    g: Geometry
    base: Rows
    compact: Compact
    states: torch.Tensor
    x: torch.Tensor

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        g = cls.g = Geometry(9)
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / "base.npz"
            archive: dict = {}
            Band(g, "9", 16, 1).export(archive)
            np.savez(filename, **archive)
            cls.base = Rows(9, "cpu", filename)
        cls.base.models["9"] = Contact(g, "9", 16, 1).eval()
        cls.compact = Compact(cls.base)
        rng = np.random.default_rng(2160)
        states = [g.apply(g.word(m)) for m in rng.choice(ACTIONS, (32, 25))]
        cls.states = torch.tensor(np.stack([g.home, *states]))
        cls.x = cls.states[:, cls.compact.sites]

    @torch.inference_mode()
    def test_features_hash_and_transitions(self):
        base = self.base.models["9"]
        net = Guidance(base, self.compact, None, 0)
        value, logits = net(self.x, None)
        original = base(self.states, None)
        self.assertTrue(torch.equal(value, original[0]))
        self.assertTrue(torch.equal(logits, original[1]))
        self.assertTrue(
            torch.equal(net.done(self.x, None), base.done(self.states, None))
        )
        full = self.states[:, self.base.idx.moves[ACTIONS]][:, :, self.compact.sites]
        self.assertTrue(torch.equal(full, self.x[:, self.compact.moves[ACTIONS]]))
        for i in range(6):
            flipped = self.x.clone()
            flipped[:, i * 24 : (i + 1) * 24] = (
                flipped[:, i * 24 : (i + 1) * 24] + 3
            ) % 6
            self.assertTrue(
                torch.equal(net.features(flipped, None), net.features(self.x, None))
            )
            self.assertTrue(
                torch.equal(self.compact.hash(self.x), self.compact.hash(flipped))
            )
        self.assertEqual(len(torch.unique(self.compact.hash(self.x))), len(self.x))

    def test_all_contact_counts(self):
        def wrong(x):
            z = x.unflatten(-1, (48, 3))
            return (z != z[..., :1]).any(-1).sum(-1)

        net = Look(self.compact)
        now, one, best = net.distances(self.x)
        first = self.x[:, self.compact.moves[ACTIONS]]
        self.assertTrue(torch.equal(now[:, 0], wrong(self.x)))
        self.assertTrue(torch.equal(one, wrong(first)))
        nxt = first[:, :, self.compact.moves[ACTIONS[-6:]]]
        counts = wrong(nxt).masked_fill(~net.allowed, 49)
        self.assertTrue(torch.equal(best, counts.amin(2).minimum(one)))

    def test_component_distances(self):
        t = Patterns("cpu")
        self.assertTrue((t.ranks(self.x) >= 0).all())
        self.assertEqual(int((t.distance == 0).sum()), 2 * 70)
        self.assertEqual(int(t.distance.max()), 9)
        nonterminal = t.distance > 0
        self.assertTrue(
            (t.distance[nonterminal] == t.children.amin(1)[nonterminal] + 1).all()
        )
        self.assertTrue(((t.distance[:, None] - t.children).abs() <= 1).all())
        predicted = t.children[t.coordinates(self.x)[:, :, None], t.choices]
        children = self.x[:, self.compact.moves[ACTIONS]].flatten(0, 1)
        actual = (
            t.distance[t.coordinates(children)].view(len(self.x), 36, 6).transpose(1, 2)
        )
        self.assertTrue(torch.equal(predicted, actual))

    @torch.inference_mode()
    def test_replay_preserves_offsets_and_parent(self):
        # The two local origins share the same packed parent after a restart.
        # Neither the paid prefix nor the rest of the 486 sites may be lost.
        roots = torch.tensor(np.stack([self.g.apply(s) for s in ["4Uw2", "Uw2 4Fw2"]]))
        paths = torch.full((2, 7), 72, dtype=torch.uint8)
        paths[:, -2:] = torch.tensor([248, 181])
        paths[1, :2] = torch.tensor([1, 19])
        costs = torch.tensor([0, 2])
        for strength, factor, pdb in [(None, 1, 0), (1.0, 1, 0), (0.5, 2, 1.0)]:
            front = install(
                SimpleNamespace(engines={9: self.base}), strength, factor, pdb
            )
            r = front.engines[9]
            self.assertIs(r.models["9"], self.base.models["9"])
            states, _, trace, paid = r.transition(
                (roots, torch.zeros_like(costs), paths, costs),
                "9",
                128,
                16,
                1,
                1,
                {"evals": 0},
            )
            self.assertTrue(r.models["9"].done(states, None).all())
            self.assertTrue((trace[:, -2:] == paths[0, -2:]).all())
            self.assertTrue((paid == 1).any() and (paid == 3).any())
            for y, row, cost in zip(states, trace, paid, strict=True):
                parent = int(cost > 1)
                before = int(costs[parent])
                self.assertTrue(torch.equal(row[:before], paths[parent, :before]))
                seq = row[before : int(cost)].tolist()
                replay = self.g.apply(self.g.word(seq), roots[parent].numpy())
                self.assertTrue(np.array_equal(replay, y.numpy()))
            with self.assertRaises(TypeError):
                install(front)

    def test_refuse_unbalanced_orbits(self):
        r = install(SimpleNamespace(engines={9: self.base}), pdb=1.0).engines[9]
        x = self.states[:1].clone()
        x[0, self.compact.sites[0]] = 3
        costs = torch.zeros(1, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            r.transition(
                (x, costs, torch.full((1, 6), 72, dtype=torch.uint8), costs),
                "9",
                16,
                4,
                0,
                2,
                {"evals": 0},
            )


if __name__ == "__main__":
    unittest.main()
