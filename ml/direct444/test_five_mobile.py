import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, LEGAL, Five
from five_bridge import Bridge
from five_mobile import MOBILE, WIDE, Mobile, Policy, Walk, build, entries
from five_search import Index
from five_solve import load_solver
from five_stages import ACTIONS, MID, WINGS5, E, Stage


class MobileTest(unittest.TestCase):
    cube: Five
    source: Path

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.source = (
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )
        cls.cube = Five(cls.source)

    def test_curriculum_and_alphabet(self):
        c = self.cube
        self.assertEqual(MOBILE, [*range(18), 22, 25, 31, 34])
        walks = Walk(c, "cpu", 800)
        rng = torch.Generator().manual_seed(55573)
        for step in (0, 799):
            walks.step = step
            x, parity, inverse, d = walks.draw(384, rng)
            self.assertTrue((parity == 0).all())
            self.assertTrue(
                d.view(-1, 384).equal(torch.arange(1, 26)[:, None].expand(-1, 384))
            )
            states = x.view(25, 384, 150)
            moves = inverse.view(25, 384)
            self.assertTrue(np.all(LEGAL[moves[1:].numpy(), moves[:-1].numpy()]))
            self.assertTrue(np.isin(moves.numpy(), MOBILE).all())
            self.assertTrue(np.isin(moves[0].numpy(), WIDE).all())
            ordinary = np.isin(moves.numpy(), E).all(0)
            self.assertTrue(ordinary.any() and (~ordinary).any())
            for i, m in enumerate(moves):
                before = states[i - 1] if i else torch.tensor(HOME).expand(384, -1)
                self.assertTrue(states[i].gather(1, walks.moves[m]).equal(before))

    def test_all_setup_features_match_stickers(self):
        c = self.cube
        model = Mobile(c, "e", 32, 1).eval()
        rng = np.random.default_rng(411)
        x = np.stack([c.apply(c.word(rng.choice(MOBILE, 22))) for _ in range(32)])
        f = model.features(torch.tensor(x), None)
        start = 48 + 288 + 24 + 24 + 12 + 4
        setup = f[:, start : start + 304].numpy().reshape(len(x), 4, 19, 4)
        aligned = np.vstack([MID, MID[:, ::-1]])
        for i, m in enumerate(WIDE):
            p = c.perm[m]
            affected = (HOME[p[WINGS5]] != HOME[p[aligned]]).any(1)
            for k, face in enumerate([None, *range(18)]):
                perm = p if face is None else c.perm[face][p]
                w = x[:, perm[WINGS5[affected]]]
                mid = x[:, perm[aligned[affected]]]
                expected = (w == mid).all(2).astype(int) - (w == mid[:, :, ::-1]).all(
                    2
                ).astype(int)
                self.assertTrue(np.array_equal(setup[:, i, k], expected))

    @torch.inference_mode()
    def test_c_guard_and_projected_finish(self):
        c = self.cube
        model = Mobile(c, "e", 32, 1).eval()
        p, e, z = [Stage(c, k, 32, 1).eval() for k in "pez"]
        expert = Policy(model, p, e, z, 0.5, 0.35)
        x = torch.tensor(np.stack([HOME, c.apply("Bw2 R F R'"), c.apply("Rw2")]))
        self.assertTrue(p.done(x, None).all())
        self.assertEqual(expert.ordinary(x, None).tolist(), [True, False, True])
        self.assertEqual(expert.done(x, None).tolist(), [True, False, False])
        v, logits = expert(x, None)
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(logits).all())
        # For all inputs the Z observation consists only of projected stickers.
        for m in WIDE:
            self.assertTrue(
                np.array_equal(c.perm[m][z.pieces], c.perm[m - 18][z.pieces])
            )
        bare = Policy(model, p, e, z, 0, 0)
        hinted = Policy(model, p, e, z, 0, 0.35)
        difference = hinted(x, None)[1] - bare(x, None)[1]
        for m in WIDE:
            self.assertTrue(
                torch.allclose(difference[:, m], difference[:, m - 18], atol=1e-6)
            )

    def test_rewind_cannot_cross_vertical_wide_turns(self):
        c = self.cube
        idx = Index(c, "cpu", 0)
        words = ["Uw2 R2 D'", "Dw2", "F B'", ""]
        roots = torch.tensor(np.stack([c.apply(w) for w in words]))
        path = torch.full((4, 9), 36, dtype=torch.uint8)
        path[:, -1] = 8
        for row, word in enumerate(words):
            moves = c.moves(word)
            path[row, : len(moves)] = torch.tensor(moves, dtype=torch.uint8)
        src = (
            roots,
            torch.zeros(4, dtype=torch.long),
            path,
            torch.tensor([3, 1, 2, 0]),
        )
        x, _, paths, cost = entries(idx, src, 6)
        self.assertEqual(cost.tolist(), [3, 1, 2, 0, 1, 0])
        self.assertTrue(paths[:4].equal(path))
        for y, seq, n in zip(x, paths, cost, strict=True):
            self.assertTrue(
                np.array_equal(c.apply(c.word(seq[:n].tolist())), y.numpy())
            )
            self.assertEqual(int(seq[-1]), 8)
            self.assertTrue((seq[n:-1] == 36).all())

    @torch.inference_mode()
    def test_installation(self):
        c = self.cube
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "geometry.json").write_text(self.source.read_text())
            params: list[tuple[str, list[Stage]]] = [
                ("stages", [Stage(c, k, 32, 1) for k in ACTIONS]),
                ("outer", [Stage(c, "z", 32, 1)]),
                ("bridge-d", [Bridge(c, "d", 32, 1)]),
                ("mobile", [Mobile(c, "e", 32, 1)]),
            ]
            for name, nets in params:
                weights: dict = {}
                for net in nets:
                    net.export(weights)
                np.savez(folder / (name + ".npz"), **weights)
            common = load_solver(folder, "cpu", radius=0)
            solver = build(folder, common)
            self.assertEqual(solver.actions["e"], MOBILE)
            allowed = solver.allowed["e"][-1]
            self.assertEqual(allowed.nonzero().flatten().tolist(), MOBILE)
            self.assertEqual(common.actions["e"], E)
            result = solver.solve(
                HOME, width=32, keep=8, shared=True, frames=True, refine=True
            )
            self.assertEqual(result["moves"], 0)


if __name__ == "__main__":
    unittest.main()
