import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, LEGAL, Five
from five_bridge import Bridge
from five_search import Index
from five_shift import Excursions, LocalPolicy, Shift, build, reopen
from five_solve import load_solver
from five_stages import ACTIONS, E, G, Stage


class ShiftTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    @torch.inference_mode()
    def test_reverse_curriculum(self):
        c = self.cube
        model = Shift(c, "e", 32, 1).eval()
        stream = torch.Generator().manual_seed(8067)
        source = Excursions(c, "cpu", 800)
        for step in (0, 799):
            source.step = step
            n = 256
            x, parity, inverse, d = source.draw(n, stream)
            self.assertEqual(model(x, parity)[1].shape, (26 * n, 36))
            self.assertTrue(Bridge(c, "s", 32, 1).done(x, parity).all())
            self.assertTrue((parity == 0).all())
            self.assertTrue(
                Stage(c, "e", 32, 1).done(x, parity).equal(model.done(x, parity))
            )
            self.assertTrue(
                d.view(-1, n).equal(torch.arange(1, 27)[:, None].expand(-1, n))
            )
            x = x.view(26, n, 150)
            inverse = inverse.view(26, n)
            self.assertTrue(np.all(np.isin(inverse.numpy(), G)))
            self.assertTrue(np.all(LEGAL[inverse[1:].numpy(), inverse[:-1].numpy()]))
            restricted = np.isin(inverse.numpy(), E).all(0)
            self.assertTrue(restricted.any() and (~restricted).any())
            for i, turns in enumerate(inverse):
                previous = x[i].gather(1, source.moves[turns])
                goal = torch.tensor(HOME).expand_as(previous) if not i else x[i - 1]
                self.assertTrue(torch.equal(previous, goal))

    @torch.inference_mode()
    def test_offers_use_physical_turns(self):
        c = self.cube
        model = Shift(c, "e", 32, 1).eval()
        rng = np.random.default_rng(975)
        states = [c.apply(c.word(rng.choice(G, 32))) for _ in range(32)]
        x = torch.tensor(np.stack(states))
        features = model.features(x, None)
        offers = features[:, 48 + 288 + 24 + 12 : 48 + 288 + 24 + 12 + 24]
        home = model.features(torch.tensor(HOME[None]), None)
        for j, m in enumerate([i for i in G if i >= 18]):
            perm = torch.tensor(c.perm[m]).long()
            hits = model.features(x[:, perm], None)[:, 48 + 288 : 48 + 288 + 24]
            intact = model.features(torch.tensor(HOME[None])[:, perm], None)[
                :, 48 + 288 : 48 + 288 + 24
            ]
            self.assertEqual(int((~intact).sum()), 4)
            self.assertTrue(
                torch.equal(offers[:, 4 * j : 4 * j + 4], hits[:, ~intact[0]])
            )
        self.assertTrue(home[:, :48].all())

    @torch.inference_mode()
    def test_rewind_stops_at_boundary(self):
        c = self.cube
        idx = Index(c, "cpu", 0)
        first = next(m for m in range(36) if m not in G)
        prefixes = [[first, *G[:3]], [], [first], [G[1], G[4]]]
        x = torch.tensor(np.stack([c.apply(c.word(path)) for path in prefixes]))
        p = torch.tensor([0, 2, 4, 6])
        path = torch.full((4, 9), 36, dtype=torch.uint8)
        path[:, -1] = 11
        for row, seq in enumerate(prefixes):
            path[row, : len(seq)] = torch.tensor(seq, dtype=torch.uint8)
        cost = torch.tensor(list(map(len, prefixes)))
        old = (x, p, path, cost)
        saved = [a.clone() for a in old]
        self.assertIs(reopen(idx, old, 0), old)
        rows = reopen(idx, old, 4)
        self.assertEqual(rows[1].tolist(), [0, 2, 4, 6, 0, 6])
        self.assertEqual(rows[3].tolist(), [4, 0, 1, 2, 1, 0])
        for before, unchanged, extended in zip(saved, old, rows, strict=True):
            self.assertTrue(before.equal(unchanged) and before.equal(extended[:4]))
        for y, seq, n in zip(rows[0], rows[2], rows[3], strict=True):
            self.assertTrue(
                np.array_equal(c.apply(c.word(seq[:n].tolist())), y.numpy())
            )
            self.assertEqual(int(seq[-1]), 11)
            self.assertTrue((seq[n:-1] == 36).all())

    @torch.inference_mode()
    def test_local_policy(self):
        c = self.cube
        model = Shift(c, "e", 32, 1).eval()
        p, e = [Stage(c, k, 32, 1).eval() for k in "pe"]
        expert = LocalPolicy(model, p, e)
        x = torch.tensor(np.stack([HOME, c.apply("Uw2"), c.apply("Rw2")]))
        ready = p.done(x, None)
        self.assertTrue(ready.any() and (~ready).any())
        v, logits = expert(x, None)
        raw, original = model(x, None)
        expected = 0.6 * original.softmax(1) + 0.4 * e(x, None)[1].softmax(1)
        self.assertTrue(torch.allclose(logits[ready].softmax(1), expected[ready]))
        self.assertTrue(torch.equal(v[~ready], raw[~ready]))
        self.assertTrue(torch.equal(logits[~ready], original[~ready]))
        self.assertTrue(expert.done(x, None).equal(e.done(x, None)))

    @torch.inference_mode()
    def test_build_keeps_base_unchanged(self):
        c = self.cube
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "geometry.json").write_text(
                (
                    Path(os.environ.get("FLEX_ROOT", "target/direct555"))
                    / "geometry.json"
                ).read_text()
            )
            params: list[tuple[str, list[Stage]]] = [
                ("stages", [Stage(c, k, 32, 1) for k in ACTIONS]),
                ("outer", [Stage(c, "z", 32, 1)]),
                ("bridge-d", [Bridge(c, "d", 32, 1)]),
                ("shift", [Shift(c, "e", 32, 1)]),
            ]
            for file, nets in params:
                archive: dict = {}
                for net in nets:
                    net.export(archive)
                np.savez(folder / (file + ".npz"), **archive)
            common = load_solver(folder, "cpu", radius=0)
            solver = build(folder, common)
            self.assertEqual(common.actions["e"], E)
            self.assertEqual(solver.actions["e"], G)
            self.assertTrue(torch.equal(solver.allowed["e"], common.allowed["p"]))
            self.assertIsInstance(common.models["e"], Stage)
            self.assertIsInstance(solver.models["e"], LocalPolicy)
            output = solver.solve(
                HOME, width=32, keep=8, shared=True, frames=True, refine=True
            )
            self.assertEqual(output["moves"], 0)


if __name__ == "__main__":
    unittest.main()
