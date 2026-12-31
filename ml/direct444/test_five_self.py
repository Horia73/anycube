import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, MOVES, Five
from five_bridge import Bridge, Reverse
from five_flex import Search
from five_relay import Relay
from five_search import Index
from five_self import ACTIONS, configure, examples, symmetry, transform
from five_stage_train import Samples
from five_stages import Stage


class SelfTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    def rows(self, key, count=12):
        src = (Reverse if key == "d" else Samples)(self.cube, key, "cpu")
        x, signs, y, t = src.draw(count, torch.Generator().manual_seed(941))
        w = np.linspace(0.5, 1.5, len(t), dtype=np.float32)
        data = {
            key + "_x": x.numpy(),
            key + "_y": y.numpy(),
            key + "_t": t.numpy(),
            key + "_w": w,
        }
        return src, data, signs

    def test_move_conjugation(self):
        c = self.cube
        for key, count in (("d", 16), ("p", 8), ("e", 16)):
            loc, col, moves = symmetry(c, key)
            self.assertEqual(len(np.unique(loc, axis=0)), count)
            for pos, colors, actions in zip(loc, col, moves, strict=True):
                np.testing.assert_array_equal(colors[HOME[pos]], HOME)
                np.testing.assert_array_equal(np.sort(actions), MOVES)
                np.testing.assert_array_equal(
                    np.sort(actions[ACTIONS[key]]), sorted(ACTIONS[key])
                )
                np.testing.assert_array_equal(c.perm[:, pos], pos[c.perm[actions]])

    @torch.inference_mode()
    def test_every_symmetry_preserves_entry_parity_and_terminal_labels(self):
        c = self.cube
        d = Bridge(c, "d", 32, 1).eval()
        a, p, e = [Stage(c, k, 32, 1).eval() for k in "ape"]
        for key, model in zip("dpe", (d, p, e), strict=True):
            src, data, signs = self.rows(key)
            real = examples(data, key, c, model, "cpu")
            self.assertTrue(real[1].equal(signs))
            sym = tuple(torch.tensor(q) for q in symmetry(c, key))
            n = len(sym[0])
            ids = torch.arange(len(signs)).repeat_interleave(n)
            frames = torch.arange(n).repeat(len(signs))
            x, odd, moves, t, weight = transform(real, sym, ids, frames)
            self.assertTrue(d.wing_signs(x).equal(odd))
            self.assertTrue(a.done(x, odd).all())
            if key != "d":
                self.assertTrue(d.done(x, odd).all())
            if key == "e":
                self.assertTrue(p.done(x, odd).all())
            self.assertTrue(t.equal(real[3][ids]))
            self.assertTrue(weight.equal(real[4][ids]))
            self.assertAlmostEqual(weight.mean().item(), 1, places=5)
            after = x.gather(1, src.moves[moves])
            goal = model.done(after, odd ^ src.odd[moves])
            self.assertTrue(goal[t == 1].all())
            self.assertTrue(after[t > 1].equal(x[t < src.length]))

    def test_capture_validation(self):
        c = self.cube
        _, data, _ = self.rows("e")
        model = Stage(c, "e", 32, 1)
        for field, value in (
            ("t", 0),
            ("w", float("nan")),
            ("w", -1),
            ("y", 35),
            ("x", 255),
        ):
            malformed = {k: v.copy() for k, v in data.items()}
            malformed["e_" + field][0] = value
            with self.assertRaisesRegex(ValueError, "malformed"):
                examples(malformed, "e", c, model, "cpu")
        invalid = data["e_x"].copy()
        invalid[-1] = c.apply("Rw")
        with self.assertRaisesRegex(ValueError, "outside phase"):
            examples({**data, "e_x": invalid}, "e", c, model, "cpu")
        # A legal U rotation cannot undo the initial wide half turn.
        self.assertIn(0, ACTIONS["e"])
        data["e_y"][0] = 0
        with self.assertRaisesRegex(ValueError, "terminal"):
            examples(data, "e", c, model, "cpu")

    @torch.inference_mode()
    def test_interpolation_is_isolated_on_joint_solver(self):
        c = self.cube
        base = Relay(
            Index(c, "cpu", 0), {k: Stage(c, k, 32, 1).eval() for k in "ape"}, None
        )
        d = Bridge(c, "d", 32, 1).eval()
        original = Search(base, {"d": d}, "joint")
        adapted: dict = {}
        for key in "dpe":
            original.models[key].export(adapted)
        for name, value in list(adapted.items()):
            if value.dtype == np.float32:
                adapted[name] = value + 0.125
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "adapted5.npz", **adapted)
            solver = Search(base, {"d": d}, "joint")
            self.assertIs(configure(solver, folder, blend=0), solver)
            self.assertIs(solver.models["d"], d)
            configure(solver, folder, keys="dp", blend=0.25)
            self.assertIs(solver.models["e"], base.models["e"])
            self.assertIsNot(solver.models["p"], base.models["p"])
            configure(solver, folder, keys="e", blend=1)
            for key, inc in (("d", 0.03125), ("p", 0.03125), ("e", 0.125)):
                self.assertFalse(solver.models[key].training)
                prev = original.models[key].state_dict()
                for name, param in solver.models[key].state_dict().items():
                    if param.is_floating_point():
                        torch.testing.assert_close(param, prev[name] + inc)
                    else:
                        self.assertTrue(param.equal(prev[name]))
                value, logits = solver.models[key](
                    torch.tensor(HOME[None]), torch.zeros(1, dtype=torch.long)
                )
                self.assertTrue(
                    torch.isfinite(value).all() and torch.isfinite(logits).all()
                )
            for keys, blend in (("", 1), ("pp", 1), ("a", 1), ("dp", 1.01)):
                with self.assertRaises(ValueError):
                    configure(solver, folder, keys, blend)
            solver.actions["d"] = list(range(36))
            with self.assertRaisesRegex(ValueError, "joint"):
                configure(solver, folder)


if __name__ == "__main__":
    unittest.main()
