import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from opening import Bank, Opening, Stream, objective
from opening_bench import Guide, Observer, digest, existing, limits
from opening_data import facelets, key_orbits, packed, paired_data, split, subsets
from opening_fresh import separated
from opening_report import agreement_modes, combine_holds, prefixes
from pair_model import PairNet
from pair_quota import wing_parity
from pair_search import Paths
from test_cube import GEOMETRY
from test_pair_search import ExactOne


def from_solution(cube, word):
    x = SOLVED
    for move in reversed(word.split()):
        x = x[np.argsort(cube.raw[cube.names.index(move)])]
    cube.verify(x, word)
    return x


class OpeningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)
        self.words = [
            "R' U Lw F Fw2 D F2 U",
            "B2 L Dw' F U B2 Uw2 D B'",
            "Rw B U Fw' L Rw2 F R",
        ]
        self.states = np.stack([from_solution(self.cube, w) for w in self.words])
        self.moves = [
            [self.cube.names.index(m) for m in word.split()] for word in self.words
        ]

    def test_packed(self):
        c = self.cube
        a = packed(c, self.states, self.moves)
        self.assertEqual(len(a), 72)
        bank = Bank(c, a, "cpu")
        for i, row in enumerate(a):
            code = row[row < 27]
            self.assertTrue(ALLOWED[code[:-1], code[1:]].all())
            np.testing.assert_array_equal(
                bank.root[i].numpy(), c.start(self.states[i % 3], i // 3)[0]
            )
        for x, p in zip(bank.x, bank.p):
            self.assertEqual(wing_parity(x.numpy()), int(p))
        bad = a.copy()
        bad[0, 0] = 27
        with self.assertRaises(ValueError):
            Bank(c, bad, "cpu")
        with self.assertRaises(ValueError):
            packed(c, self.states[::-1], self.moves)

    def test_merge_and_cancel(self):
        c = self.cube
        words = ["R L R' U", "Dw Dw2 B", "U R R' U'"]
        paths = packed(
            c,
            np.stack([from_solution(c, w) for w in words]),
            [[c.names.index(m) for m in w.split()] for w in words],
        )
        np.testing.assert_array_equal(
            (paths < 27).sum(1).reshape(24, -1), np.tile([2, 2, 0], (24, 1))
        )

    def test_split(self):
        c = self.cube
        rows = list(zip(self.states, self.words))
        other = facelets(
            "U" * 16 + "R" * 16 + "F" * 16 + "D" * 16 + "L" * 16 + "B" * 16
        )
        train, val = split(c, rows, other[None], 1, 20)
        self.assertEqual((len(train), len(val)), (2, 1))
        rotated = c.start(self.states[1], 9)[0][c.frames[5]]
        self.assertEqual(key_orbits(c, self.states)[1], key_orbits(c, rotated[None])[0])
        with self.assertRaises(ValueError):
            split(c, rows, rotated[None], 1, 20)
        with self.assertRaises(ValueError):
            split(c, rows + [rows[0]], other[None], 1, 20)

    def test_fresh_inputs(self):
        def encode(x):
            return "".join("URFDLB"[v] for v in x)

        c = self.cube
        ref = {
            "case": 1,
            "facelets": encode(self.states[0]),
            "moves": len(self.moves[0]),
            "solution": self.words[0],
        }
        other = [{"facelets": encode(self.states[1])}]
        np.testing.assert_array_equal(separated(c, [ref], other), self.states[:1])
        rotated = c.start(self.states[0], 9)[0][c.frames[5]]
        with self.assertRaisesRegex(ValueError, "earlier position"):
            separated(c, [ref], [{"facelets": encode(rotated)}])
        with self.assertRaisesRegex(ValueError, "earlier position"):
            separated(c, [ref, dict(ref, case=2)], other)
        with self.assertRaisesRegex(ValueError, "case or length"):
            separated(c, [dict(ref, moves=3)], other)

    def test_generated_and_real_steps(self):
        c = self.cube
        bank = Bank(c, packed(c, self.states, self.moves), "cpu")
        n = 16
        gen = Stream(c, "cpu", bank)
        x, p, q, w, m, bad = gen.draw_prefixes(n, 8913)
        self.assertTrue(torch.equal(m, bad))
        self.assertTrue(torch.equal(x, gen.draw_prefixes(n, 8913)[0]))
        for i in range(28):
            part = slice(i * n, (i + 1) * n)
            self.assertTrue((q[part] == max(0, i - 11)).all())
            self.assertTrue((w[part] > q[part]).all())
            after = x[part].gather(1, gen.perm[m[part]])
            if i == 0:
                self.assertTrue((after == gen.solved).all())
            elif i == 12:
                self.assertTrue((after[1::2] == x[(i - 1) * n + 1 : i * n : 2]).all())
                for state in after[::2]:
                    self.assertTrue(((state == bank.ends).all(1)).any())
            else:
                self.assertTrue((after == x[(i - 1) * n : i * n]).all())
            for state, par in zip(x[part], p[part]):
                self.assertEqual(wing_parity(state.numpy()), int(par))

    def test_synthetic_prefixes_never_switch_trajectories(self):
        gen = Stream(self.cube, "cpu", None)
        x, p, q, w, m, bad = gen.draw_prefixes(16, 9784)
        self.assertTrue(torch.equal(m, bad))
        after = x.gather(1, gen.perm[m])
        self.assertTrue((after[:16] == gen.solved).all())
        self.assertTrue(torch.equal(after[16:], x[:-16]))
        self.assertTrue((w == torch.arange(1, 29).repeat_interleave(16)).all())
        self.assertTrue((q == (w - 12).clamp(min=0)).all())
        for state, par in zip(x, p):
            self.assertEqual(wing_parity(state.numpy()), int(par))

    @torch.inference_mode()
    def test_features_export_and_preferences(self):
        c = self.cube
        bank = Bank(c, packed(c, self.states, self.moves), "cpu")
        old = PairNet(c, 32, 1).eval()
        hard = bank.mine(old)
        self.assertGreater(len(hard), 0)
        x, p, q, w, m, bad = bank.examples(hard)
        self.assertTrue((bad != m).all())
        model = Opening(32, 1).eval()
        inputs = torch.tensor(np.vstack([SOLVED, c.apply("R2 D U L'"), c.apply("Uw")]))
        rep = model.features(inputs, torch.tensor([0, 0, 1]))
        self.assertTrue(torch.equal(rep[0], rep[1]))
        self.assertFalse(torch.equal(rep[1], rep[2]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            model.export(path)
            check = Opening.load(path, "cpu")
            torch.testing.assert_close(check(x, p), model(x, p))
        logits = torch.zeros(len(x), 27)
        first = objective((q, w, logits), q, w, m, bad)
        logits.scatter_(1, m[:, None], 1)
        self.assertLess(float(objective((q, w, logits), q, w, m, bad)), float(first))

    @torch.inference_mode()
    def test_guide_and_observer(self):
        c = self.cube
        model = PairNet(c, 32, 1).eval()
        spec = Opening(32, 1).eval()
        guide = Guide(spec, 25)
        state = c.apply("Lw B U")
        observe = Observer()
        targets = torch.tensor(
            np.stack(
                [
                    c.start(c.apply(step, state))[0]
                    for step in ("U'", "U' B'", "U' B' Lw'")
                ]
            )
        )
        observe.reset(targets)
        with self.assertRaises(ValueError):
            Paths(c, model, observe, "cpu").solve(
                state, mode="paired", width=1024, limit=3, opening=guide
            )
        probe = Paths(c, model, observe, "cpu")
        self.assertIsNone(
            probe.solve(state, mode="late", width=16384, limit=3, opening=guide)[0]
        )
        self.assertEqual(observe.depth, 4)
        self.assertTrue(observe.matches[0])
        for depth in (0, 15, 24):
            q, l = guide(targets, torch.tensor([1, 1, 0]), depth, model, targets)
            self.assertTrue(torch.isfinite(q).all() and torch.isfinite(l).all())
        path = Paths(c, model, ExactOne(c), "cpu")
        result, _ = path.solve(
            state, mode="late", cut=2, quota=1, width=1024, limit=3, opening=guide
        )
        self.assertIsNotNone(result)
        c.verify(state, result)
        result, _ = path.solve(
            state, mode="late", cut=2, quota=0, width=1024, limit=3, opening=guide
        )
        self.assertIsNone(result)

    def test_sizes_and_matched_quality(self):
        c = self.cube
        rows = list(zip(self.states, self.words))
        a = packed(c, self.states, self.moves)
        groups = subsets(a, (1, 2))
        np.testing.assert_array_equal(groups[1], groups[2][::2])
        with self.assertRaises(ValueError):
            subsets(a, (4,))
        idx, matched = paired_data(c, rows, rows, SOLVED[None], 2)
        self.assertEqual(len(idx), 2)
        np.testing.assert_array_equal(matched["shorter"], matched["longer"])
        with self.assertRaises(ValueError):
            paired_data(c, rows, rows[::-1], SOLVED[None], 2)
        with self.assertRaises(ValueError):
            paired_data(c, rows, rows, self.states, 2)

    def test_agreement_skips_reused_models_and_aggregate(self):
        modes = [
            "base",
            "full",
            "extended",
            "free",
            "synthetic",
            "synthetic25",
            "restarts",
        ]
        self.assertEqual(list(agreement_modes(modes)), ["base", "full", "synthetic"])

    def test_hold_measurements(self):
        rows: list[dict] = [{}]
        arms = ["a", "b", "c", "d"]
        for k, n in zip(arms, [43, None, 42, 45]):
            rows[0].update(
                {
                    k: n,
                    k + "_word": k,
                    k + "_seconds": 0.5,
                    k + "_timeout": int(n is None),
                    k + "_depth": 10,
                    k + "_gap": 8,
                    k + "_late": 2,
                    k + "_overflows": 0,
                }
            )
        combine_holds(rows, arms)
        self.assertEqual(rows[0]["restarts"], 42)
        self.assertEqual(rows[0]["restarts_seconds"], 2.0)
        self.assertEqual(rows[0]["restarts_timeout"], 1)
        self.assertEqual(rows[0]["restarts_word"], "c")
        self.assertEqual(limits("wide", 32768), (131072, 0))
        self.assertEqual(limits("hold13", 32768), (32768, 13))

    def test_probe_inputs_and_restart(self):
        cube = self.cube
        sample = self.states[0]
        ref = [
            {
                "facelets": "".join("URFDLB"[i] for i in sample),
                "single_word": self.words[0],
            }
        ]
        trace = prefixes(cube, ref, depth=3)
        self.assertEqual(trace.shape, (1, 3, 96))
        np.testing.assert_array_equal(
            trace[0, 0], cube.start(cube.apply("R'", sample))[0]
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "restart.jsonl"
            r = {"case": 1, "id": digest(sample), "settings": {"width": 128}}
            p.write_text(json.dumps(r) + "\n")
            self.assertEqual(existing(p, self.states, r["settings"]), 1)
            with self.assertRaises(ValueError):
                existing(p, self.states, {"width": 16})
            with self.assertRaises(ValueError):
                existing(p, self.states[::-1], r["settings"])
