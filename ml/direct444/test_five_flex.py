import os
import unittest
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, Five
from five_bridge import OPEN, Bridge, Reverse
from five_equator import WIDE_E, Equator, ReverseE
from five_flex import recipe, verify
from five_slab import HALF, Expanded, catalogue, prove, slab, transition
from five_stages import MID, WINGS5, E, G, Stage, wing_sign
from five_uniform import sample
from n_geometry import Geometry
from n_joint import Together
from six_counts import check, counts, lower, ratio
from six_flex import BACKGROUND, Flexible, Walks
from six_routes import aligned_frames


class FlexTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    def test_projection_recovers_all_three_axes(self):
        c = self.cube
        x = np.stack([c.apply(turn) for turn in ("Uw", "Rw", "Fw")])
        target = HOME[CENTRES] % 3
        _, frames = np.unique(c.colors[:, :3] % 3, axis=0, return_index=True)
        choices = aligned_frames(
            torch.tensor(x[:, CENTRES] % 3),
            torch.tensor(target),
            torch.tensor(frames),
            torch.tensor(c.colors),
        )
        self.assertEqual(choices.shape, (3, 2))
        for root, row in zip(x, choices.tolist(), strict=True):
            for f in row:
                rotated = c.colors[f][root[c.frames[f].argsort()]]
                self.assertTrue(np.array_equal(rotated[CENTRES] % 3 == 1, target == 1))
        with self.assertRaises(ValueError):
            aligned_frames(
                torch.tensor((target[None] + 1) % 3),
                torch.tensor(target),
                torch.tensor(frames),
                torch.tensor(c.colors),
            )

    def test_virtual_position_counts(self):
        c = self.cube
        self.assertEqual(check(c), 432)
        self.assertEqual(ratio(c, True) / ratio(c, False), 331273800)
        self.assertEqual(counts(False, 2), [1, 3, 36])
        self.assertEqual(counts(True, 2), [1, 5, 75])
        self.assertAlmostEqual(float(lower(c, False)), 6.857519494, places=8)
        self.assertAlmostEqual(float(lower(c, True)), 12.834019013, places=8)
        self.assertLess(lower(c, True, 4096), lower(c, True))
        with self.assertRaises(ValueError):
            lower(c, True, 0)

    def test_signed_goal_equals_enumerating_legal_labels(self):
        c = self.cube
        rng = np.random.default_rng(451)
        masks = torch.tensor([i for i in range(4096) if i.bit_count() % 2 == 0])
        a, b, old, p = [Stage(c, key, 32, 1).eval() for key in "abcp"]
        direct, complete = [Bridge(c, key, 32, 1).eval() for key in "dr"]
        roots = []
        for i in range(40):
            r = c.apply(c.word(rng.choice(E if i % 2 else G, 30)))
            # Flip a pair of wing twins and their middle on two colour pairs.
            if i % 3:
                faces = 6 * r[WINGS5[:, 0]] + r[WINGS5[:, 1]]
                for j in (0, 1):
                    colors = HOME[MID[j]]
                    lo, hi = [
                        int(np.flatnonzero(faces == k)[0])
                        for k in (6 * colors[0] + colors[1], 6 * colors[1] + colors[0])
                    ]
                    r[WINGS5[[lo, hi]]] = r[WINGS5[[hi, lo]]]
                    index = np.flatnonzero(
                        (np.sort(r[MID], axis=1) == np.sort(colors)).all(1)
                    )[0]
                    r[MID[index]] = r[MID[index, ::-1]]
            if i >= 24:
                r = c.apply(c.word(rng.choice(OPEN, 1 + i % 3)), r)
            roots.append(r)
        x = torch.tensor(np.stack(roots))
        parity = torch.tensor([wing_sign(r) for r in roots])
        self.assertTrue(torch.equal(parity, direct.wing_signs(x)))
        solutions = torch.stack(
            [old.done(row.expand(len(masks), -1), masks) for row in x]
        )
        self.assertTrue(solutions[:, 1:].any())
        legal = a.done(x, parity) & b.done(x, parity) & solutions.any(1)
        self.assertTrue(legal.any() and (~legal).any())
        self.assertTrue(torch.equal(direct.done(x, parity), legal))
        self.assertTrue(
            torch.equal(complete.done(x, parity), legal & p.done(x, parity))
        )

    @torch.inference_mode()
    def test_reverse_targets(self):
        cube = self.cube
        draws: Reverse | ReverseE
        model: Equator | Bridge
        for key in "sdre":
            if key == "e":
                draws = ReverseE(cube, "cpu")
                model = Equator(cube, key, 32, 1).eval()
            else:
                draws = Reverse(cube, key, "cpu")
                model = Bridge(cube, key, 32, 1).eval()
            x, p, m, d = (
                t[:96] for t in draws.draw(96, torch.Generator().manual_seed(483))
            )
            self.assertTrue((d == 1).all())
            self.assertEqual(model(x, p)[1].shape, (96, 36))
            targets = x.gather(1, draws.moves[m])
            self.assertTrue(model.done(targets, p ^ draws.odd[m]).all(), key)
            archive: dict = {}
            model.export(archive)
            restored = type(model).load(cube, key, archive)
            self.assertTrue(torch.equal(restored(x, p)[0], model(x, p)[0]))

    def test_wide_turns_and_belt(self):
        c = self.cube
        self.assertEqual(prove(c), (36, 110))
        p = Stage(c, "p", 32, 1)
        rng = np.random.default_rng(999)
        for alphabet, total in [(HALF, 8305), (WIDE_E, 8433)]:
            patterns, _ = catalogue(c, alphabet, 5)
            self.assertEqual(len(patterns), total)
            relaxed = Expanded(p, c, alphabet, 5)
            x = HOME.copy()
            for m in rng.choice(alphabet, 150):
                state = transition(c, int(m))(slab(x))
                x = x[c.perm[m]]
                self.assertEqual(slab(x), state)
            examples = [(pat, path) for pat, path in patterns.items() if path][::139]
            samples = []
            for pat, path in examples:
                root = c.apply(c.word(path))
                self.assertEqual(slab(root), pat)
                samples.append(root)
            a = torch.tensor(np.stack(samples))
            self.assertTrue(relaxed.done(a, None).all())
            self.assertFalse(p.done(a, None).any())
            ordinary = torch.tensor(
                np.stack([c.apply(c.word(rng.choice(E, 28))) for _ in range(128)])
            )
            self.assertTrue(relaxed.done(ordinary, None).all())
            bad = ordinary.clone()
            bad[:, 31] = 0
            self.assertFalse(relaxed.done(bad, None).any())

    def test_sampler_and_guards(self):
        g = Geometry(5)
        x = sample(g, 40, 189003217)
        self.assertTrue(np.all(np.sort(x, axis=1) == HOME))
        self.assertTrue(np.array_equal(x, sample(g, 40, 189003217)))
        self.assertEqual(set(map(wing_sign, x)), {0, 1})
        for mode in ("unknown", "reach+belt", "base+half+wide"):
            with self.assertRaises(ValueError):
                recipe(mode)
        with self.assertRaises(ValueError):
            verify({"case": 1}, {}, 0, x[0], self.cube)

    @torch.inference_mode()
    def test_inner_flip_and_six_reversal(self):
        g = Geometry(6)
        model = Flexible(g, "t", 32, 1).eval()
        original = Together(g, "t", 32, 1).eval()
        wings = g.project(2)[WINGS5]
        flipped = g.home.copy()
        flipped[wings[[0, 12]]] = flipped[wings[[12, 0]]]
        x = torch.tensor(flipped[None])
        p = torch.tensor([2 * g.sign(flipped, 2)])
        self.assertEqual(p.item(), 2)
        self.assertTrue(original.done(x, p).item())
        self.assertFalse(model.done(x, p).item())
        for m in BACKGROUND:
            r = g.home[g.perm[m]]
            self.assertTrue(
                model.done(torch.tensor(r[None]), torch.tensor([g.sign(r, 1)])).item()
            )
        walks = Walks(g, "cpu")
        x, p, m, d = (
            t[:160] for t in walks.draw(160, torch.Generator().manual_seed(88))
        )
        self.assertTrue((m >= 36).all())
        self.assertTrue((d == 1).all())
        self.assertEqual(model(x, p)[1].shape, (160, 54))
        self.assertTrue(model.done(x.gather(1, walks.moves[m]), p ^ walks.odd[m]).all())
        self.assertEqual(
            p.tolist(), [g.sign(r, 1) + 2 * g.sign(r, 2) for r in x.numpy()]
        )


if __name__ == "__main__":
    unittest.main()
