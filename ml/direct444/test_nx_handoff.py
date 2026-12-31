"""Small inference and physical replay checks for cross-phase backups."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from five import Five
from five_bridge import Bridge, Reverse
from five_relay import Outer, Relay
from five_search import Index
from five_stage_train import Samples
from five_stages import ACTIONS, Stage
from n_geometry import Geometry
from n_solve import Orbits
from nx_handoff import Handoff, configure
from nx_relay import ACTIONS as PHASE_TURNS
from six_waves import WaveFive


class HandoffTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    def base(self, device="cpu"):
        c = self.cube
        return Relay(
            Index(c, device, 0),
            {k: Stage(c, k, 16, 1).eval().to(device) for k in ACTIONS},
            Outer(Stage(c, "z", 16, 1).eval().to(device)),
        )

    def test_bounds_and_disabled_control(self):
        r = self.base()
        for options in (
            {"weight": -1},
            {"weight": float("nan")},
            {"weight": 4},
            {"probes": 0},
            {"probes": 2.5},
            {"probes": 9},
            {"factor": 10},
        ):
            with self.assertRaises(ValueError):
                configure(r, **options)
        self.assertFalse(
            isinstance(configure(r, keys="p", weight=0).relay_beam, Handoff)
        )
        self.assertFalse(hasattr(configure(r, keys=""), "relay_beam"))
        self.assertFalse(hasattr(r, "relay_beam"))

    @torch.inference_mode()
    def test_next_turn_is_legal_and_exact_goals_win(self):
        c = self.cube
        r = self.base()
        beam = configure(r, keys="e", probes=1).relay_beam
        x = torch.tensor(np.stack([c.apply(s) for s in ("", "R", "R")]))
        last = torch.tensor([36, 36, c.moves("R2")[0]])
        seen = []

        def forced(states, labels):
            seen.append(states)
            logits = torch.zeros(len(states), 36, dtype=torch.bfloat16)
            logits[:, c.moves("R' U Rw")] = torch.tensor([3, 2, 4], dtype=logits.dtype)
            return torch.full((len(states),), 9, dtype=logits.dtype), logits

        stats: dict = {"evals": 0}
        with patch.object(r.final, "model", forced):
            value = beam.predict("e", x, last, stats)
        self.assertEqual(value.dtype, torch.float32)
        self.assertEqual(stats["evals"], 6)
        self.assertTrue(seen[1][1].equal(beam.idx.home))
        self.assertTrue(seen[1][2].equal(torch.tensor(c.apply("R U"))))
        torch.testing.assert_close(value, torch.tensor([0.0, 1.0, 9.6]))

    @torch.inference_mode()
    def test_only_verified_exits_enter_the_next_network(self):
        c = self.cube
        r = self.base()
        r.actions = dict(r.actions)
        for key in "sd":
            model = Bridge(c, key, 16, 1).eval()
            r.models[key] = model
            r.actions[key] = PHASE_TURNS[key]
        beam = configure(r, radius=0).relay_beam
        for key in "csdpe":
            with self.subTest(key=key):
                walks = (Reverse if key in "sd" else Samples)(c, key, "cpu")
                x, signs, _, _ = walks.draw(8, torch.Generator().manual_seed(798))
                guide = beam.guides[key]
                if key == "c":
                    signs[:] = 3
                if key != "e":
                    # Use the same half-precision relation matrix as CUDA.
                    guide.matrix = guide.matrix.half()
                stats: dict = {"evals": 0}
                with patch.object(beam, "predict", wraps=beam.predict) as spy:
                    value, lp, _ = beam.evaluate(key, x, signs, stats)
                self.assertTrue(value.isfinite().all() and lp.isfinite().all())
                exits = spy.call_args.args[1]
                self.assertGreater(len(exits), 0)
                self.assertEqual(stats["backups"][key], len(exits))
                self.assertEqual(stats["evals"], len(x) + 3 * len(exits))
                parity = (
                    guide.labels(exits)
                    if key == "c"
                    else r.models["d"].wing_signs(exits)
                )
                self.assertTrue(r.models[key].done(exits, parity).all())

    @torch.inference_mode()
    def test_prices_change_predecessor_order_before_pruning(self):
        c = self.cube
        r = self.base()
        beam = configure(r, keys="e", weight=1).relay_beam
        x = torch.tensor(np.stack([c.apply(s) for s in ("Rw2", "U Rw2", "U")]))
        stats: dict = {"evals": 0}
        with patch.object(beam, "predict", return_value=torch.tensor([0.0, 4.0])):
            value, _, done = beam.evaluate(
                "e", x, torch.zeros(3, dtype=torch.long), stats
            )
        self.assertEqual(done.tolist(), [False, False, True])
        self.assertEqual(stats["backups"]["e"], 2)
        torch.testing.assert_close(value[:2], torch.tensor([-0.3, 2.3]))

    @torch.inference_mode()
    def test_paid_order_quota_and_origin_bytes(self):
        c = self.cube
        r = configure(Orbits(Geometry(6), self.base()), keys="e", radius=0).relay
        states = torch.tensor(np.stack([c.apply(s) for s in ("R U", "U", "R", "")]))
        paths = torch.full((4, 6), 36, dtype=torch.uint8)
        paths[:, -3:] = torch.tensor(
            [[255, 254, 0], [1, 200, 1], [4, 4, 7], [2, 199, 6]]
        )
        paths[1, 0], paths[2, 0] = c.moves("U R")
        paths[3, :2] = torch.tensor(c.moves("F L"))
        source = (
            states,
            torch.zeros(4, dtype=torch.long),
            paths,
            torch.tensor([0, 1, 1, 2]),
        )
        stats: dict = {"evals": 0}
        with patch.object(
            r.relay_beam, "predict", return_value=torch.tensor([8.0, 4.0, 7.0, 0.0])
        ) as spy:
            result = r.transition(source, "e", 16, 2, 3, 3, stats)
        self.assertEqual(spy.call_args.args[2].tolist(), [36, *c.moves("U R L")])
        self.assertEqual(stats["handoffs"]["e"], [4, 2])
        for a, b in zip(result, source, strict=True):
            self.assertTrue(a.equal(b[[0, 3]]))

    @torch.inference_mode()
    def test_physical_replay_and_intermediate_orbits(self):
        c, r = self.cube, self.base()
        joint = WaveFive(r, {"d": Bridge(c, "d", 16, 1).eval()}, "joint")
        direct = configure(joint, radius=2)
        for scramble in ("", "R", "Fw2"):
            x = c.apply(scramble)
            result = direct.solve(
                x, width=64, keep=4, frames=True, shared=True, refine=True
            )
            c.verify(x, result["word"])
        for n in (6, 7):
            g = Geometry(n)
            projected = configure(Orbits(g, r), radius=2)
            x = g.apply("Rw2" if n == 6 else "3Rw2")
            result = projected.solve(x, 64, 4)
            g.verify(x, result["word"])
            self.assertEqual(result["moves"], 1)
            if n == 7:
                self.assertNotIn("e", result["orbits"]["2"].get("backups", {}))
                self.assertTrue(projected.relay.relay_beam.final_orbit)
        self.assertFalse(hasattr(r, "relay_beam"))


if __name__ == "__main__":
    unittest.main()
