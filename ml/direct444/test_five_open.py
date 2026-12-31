import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, LEGAL, Five
from five_bridge import OPEN, Bridge
from five_open import DISTURB, ESCAPE, OpenD, Walk, build, rewind
from five_search import Index
from five_solve import load_solver
from five_stages import ACTIONS, WIDE_Q, Stage, wing_sign


class OpenTest(unittest.TestCase):
    cube: Five
    source: Path

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source = (
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )
        cls.cube = Five(cls.source)

    @torch.inference_mode()
    def test_features_against_physical_moves(self):
        c = self.cube
        model = OpenD(c, "d", 32, 1).eval()
        rng = np.random.default_rng(35832)
        roots = np.stack([c.apply(c.word(rng.integers(36, size=n))) for n in range(80)])
        x = torch.tensor(roots)
        parity = model.wing_signs(x)
        features = model.features(x, parity)
        self.assertEqual(model(x, parity)[1].shape, (len(x), 36))
        offered = features[:, -len(DISTURB) :] * 6
        for j, m in enumerate(DISTURB):
            moved = x[:, c.perm[m].astype(np.int64)]
            yes, no = model.relations(model.codes(moved))
            ok = yes[:, :12].any(2).sum(1) + no[:, 12:].any(2).sum(1)
            self.assertTrue(torch.allclose(offered[:, j], (2 * ok - 24).float()))
        setups = features[:, 48 * 4 + 168 : 48 * 4 + 168 + 144].bool()
        for j, m in enumerate(np.flatnonzero(WIDE_Q)):
            src = c.perm[m][CENTRES]
            target = HOME[CENTRES] % 3
            changed = target != HOME[src] % 3
            expected = (roots[:, src] % 3 == target)[:, changed]
            self.assertTrue(
                np.array_equal(setups[:, 12 * j : 12 * j + 12].numpy(), expected)
            )

    @torch.inference_mode()
    def test_reverse_curriculum(self):
        c = self.cube
        model = OpenD(c, "d", 32, 1).eval()
        a = Stage(c, "a", 32, 1)
        sampler = Walk(c, "cpu", 800)
        rng = torch.Generator().manual_seed(7744)
        for step in (0, 799):
            sampler.step = step
            x, parity, inverse, d = sampler.draw(384, rng)
            self.assertTrue(
                d.view(-1, 384).equal(torch.arange(1, 27)[:, None].expand(-1, 384))
            )
            self.assertTrue(model.wing_signs(x).equal(parity))
            self.assertTrue(
                model.done(x, parity).equal(Bridge(c, "d", 32, 1).done(x, parity))
            )
            states = x.view(26, 384, 150)
            moves = inverse.view(26, 384)
            self.assertTrue(np.all(LEGAL[moves[1:].numpy(), moves[:-1].numpy()]))
            restricted = np.isin(moves.numpy(), OPEN).all(0)
            self.assertTrue(restricted.any() and (~restricted).any())
            self.assertTrue(a.done(states[-1][restricted], None).all())
            exits = np.isin(moves.numpy(), ESCAPE)
            first = exits.argmax(0)
            rows = np.flatnonzero(exits.any(0))
            self.assertFalse(a.done(states[first[rows], rows], None).any())
            for i, m in enumerate(moves):
                before = states[i].gather(1, sampler.moves[m])
                if i == 0:
                    old = parity[:384] ^ sampler.odd[m]
                    self.assertTrue(model.done(before, old).all())
                else:
                    self.assertTrue(before.equal(states[i - 1]))

    def test_unrestricted_rewind(self):
        c = self.cube
        idx = Index(c, "cpu", 0)
        words = [
            "Uw Rw Fw' Bw2 D' Rw2 Uw' Lw2 Lw U",
            "Fw R' L",
            "Dw",
            "",
            "Uw2 Uw' F2",
            "Uw B2",
        ]
        root = c.apply("Uw")
        x = torch.tensor(np.stack([c.apply(w, root) for w in words]))
        p = torch.tensor([wing_sign(r) for r in x.numpy()])
        trace = torch.full((len(words), 24), 36, dtype=torch.uint8)
        trace[:, -1] = 11
        for i, w in enumerate(words):
            seq = c.moves(w)
            trace[i, : len(seq)] = torch.tensor(seq, dtype=torch.uint8)
        cost = torch.tensor([len(w.split()) for w in words])
        source = (x, p, trace, cost)
        saved = [v.clone() for v in source]
        for k in (1, 4, 8):
            for anchor in (False, True):
                states, signs, paths, lengths = rewind(idx, source, k, anchor)
                self.assertEqual(len(states), len(torch.unique(states, dim=0)))
                self.assertTrue((lengths[1:] >= lengths[:-1]).all())
                expected: dict[bytes, int] = {}
                for w in words:
                    seq = w.split()
                    for text in [seq[:-k]] + ([seq] if anchor else []):
                        state = c.apply(" ".join(text), root).tobytes()
                        expected[state] = min(expected.get(state, 500), len(text))
                self.assertEqual(len(states), len(expected))
                for row, s, path, n in zip(states, signs, paths, lengths, strict=True):
                    self.assertEqual(wing_sign(row.numpy()), int(s))
                    self.assertEqual(int(n), expected[row.numpy().tobytes()])
                    self.assertTrue(
                        np.array_equal(
                            row.numpy(), c.apply(c.word(path[:n].tolist()), root)
                        )
                    )
                    self.assertEqual(int(path[-1]), 11)
                    self.assertTrue((path[n:-1] == 36).all())
        self.assertTrue(all(u.equal(v) for u, v in zip(source, saved, strict=True)))

    @torch.inference_mode()
    def test_build(self):
        c = self.cube
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "geometry.json").write_text(self.source.read_text())
            params: list[tuple[str, list[Stage]]] = [
                ("stages", [Stage(c, k, 32, 1) for k in ACTIONS]),
                ("outer", [Stage(c, "z", 32, 1)]),
                ("open", [OpenD(c, "d", 32, 1)]),
                ("bridge-d", [Bridge(c, "d", 32, 1)]),
            ]
            for name, nets in params:
                weights: dict = {}
                for net in nets:
                    net.export(weights)
                np.savez(folder / (name + ".npz"), **weights)
            common = load_solver(folder, "cpu", radius=0)
            for anchor in (False, True):
                solver = build(
                    folder, common, steps=4, anchor=anchor, blend=0.35 if anchor else 0
                )
                self.assertEqual(solver.actions["d"], list(range(36)))
                self.assertTrue(torch.equal(solver.allowed["d"], solver.idx.valid))
                self.assertNotIn("d", common.actions)
                r = solver.solve(
                    c.apply("Uw"),
                    width=256,
                    keep=8,
                    shared=True,
                    frames=True,
                    refine=True,
                )
                self.assertEqual(r["moves"], 1)
                c.verify(c.apply("Uw"), r["word"])


if __name__ == "__main__":
    unittest.main()
