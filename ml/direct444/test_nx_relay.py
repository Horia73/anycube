import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from five import HOME, INVERSE, Five
from five_bridge import Bridge, Reverse
from five_flex import Search
from five_relay import Outer, Relay
from five_search import Index
from five_stage_train import Samples
from five_stages import ACTIONS, Stage
from n_geometry import Geometry
from n_solve import Orbits
from nx_relay import Guidance, Tail, configure
from six_select import configuration
from six_waves import WaveFive


class RelayTest(unittest.TestCase):
    cube: Five

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Five(
            Path(os.environ.get("FLEX_ROOT", "target/direct555")) / "geometry.json"
        )

    def base(self):
        c = self.cube
        return Relay(
            Index(c, "cpu", 1),
            {k: Stage(c, k, 16, 1).eval() for k in ACTIONS},
            Outer(Stage(c, "z", 16, 1).eval()),
        )

    @patch("six_select.digest", side_effect=str)
    def test_adapted_configuration_preserves_the_student(self, _):
        for n, parent, blend in ((5, "mix", 0.55), (6, "adapt", 1.0)):
            args = Path("models"), n, Path("inputs.npy")
            options = 8192, 1024, "cpu", Path("test.npz")
            cfg = configuration(*args, "relay-adapt", *options)
            control = configuration(*args, parent, *options)
            self.assertEqual(cfg["models"], control["models"])
            self.assertEqual(cfg["models"][f"adapted{n}.npz"], "test.npz")
            self.assertEqual(cfg["parent"], parent)
            self.assertEqual(cfg["blend"], blend)
            self.assertEqual(cfg["relay"], "csdpe")
            self.assertNotIn(
                f"adapted{n}.npz", configuration(*args, "relay", *options)["models"]
            )

    @torch.inference_mode()
    def test_components_and_every_child_against_full_stickers(self):
        c = self.cube
        for key in "csdpe":
            with self.subTest(key=key):
                net = (Bridge if key in "sd" else Stage)(c, key, 16, 1).eval()
                source = (Reverse if key in "sd" else Samples)(c, key, "cpu")
                x, parity, _, _ = source.draw(5, torch.Generator().manual_seed(9413))
                guide = Guidance(c, key, "cpu")
                # Include known goals mixed with near and distant predecessors.
                x = torch.cat((x, torch.tensor(HOME[None])))
                parity = torch.cat((parity, torch.zeros(1, dtype=torch.long)))
                if key == "c":
                    parity[:] = 3
                scores = guide.scores(x, parity)
                children = x[:, source.moves[guide.choices]].flatten(0, 1)
                signs = (parity[:, None] ^ source.odd[guide.choices]).flatten()
                true_labels = guide.labels(children) if key == "c" else signs
                ok = net.done(children, true_labels)
                self.assertTrue(ok.any())
                self.assertTrue(ok.equal((scores[:, 1:] == 0).flatten()))
                replayed = guide.scores(children, signs)[:, 0]
                torch.testing.assert_close(scores[:, 1:].flatten(), replayed)
                self.assertEqual(float(scores[-1, 0]), 0.0)
                if key == "e":
                    for table in guide.relative:
                        reachable = table[table[:, 0] != 127]
                        self.assertTrue(
                            (
                                (reachable[:, 1:].int() - reachable[:, :1].int()).abs()
                                <= 1
                            ).all()
                        )

    @torch.inference_mode()
    def test_C_accepts_any_legal_naming_and_preserves_metadata(self):
        c = self.cube
        engine = configure(Orbits(Geometry(6), self.base()), keys="c", radius=0)
        strings = ["", "U R F", "L' D B2"]
        x = torch.tensor(np.stack([c.apply(w) for w in strings]))
        labels = engine.relay.relay_beam.guides["c"].labels(x)
        self.assertTrue(all(int(m).bit_count() % 2 == 0 for m in labels))
        wrong = labels ^ 3
        self.assertFalse(engine.relay.models["c"].done(x, wrong).any())
        trace = torch.full((len(x), 10), 36, dtype=torch.uint8)
        trace[:, -3:] = torch.tensor([[2, 1, 7], [1, 4, 0], [1, 5, 4]])
        result = engine.relay.transition(
            (x, wrong, trace, torch.zeros(len(x), dtype=torch.long)),
            "c",
            16,
            4,
            0,
            6,
            {"evals": 0},
        )
        self.assertTrue(result[0].equal(x))
        self.assertTrue(result[1].equal(labels))
        self.assertTrue(result[2].equal(trace))
        self.assertTrue((result[3] == 0).all())

    @torch.inference_mode()
    def test_inverse_stickers_match_reversed_outer_moves(self):
        c = self.cube
        tail = Tail(Index(c, "cpu", 0), 2, True)
        rng = np.random.default_rng(8151)
        words = [rng.integers(18, size=n) for n in range(32)]
        x = torch.tensor(np.stack([c.apply(c.word(word)) for word in words]))
        expected = torch.tensor(
            np.stack([c.apply(c.word(INVERSE[word[::-1]])) for word in words])
        )
        self.assertTrue(tail.invert(x).equal(expected))
        self.assertTrue(tail.invert(tail.invert(x)).equal(x))
        with self.assertRaisesRegex(ValueError, "fully reduced"):
            tail.invert(torch.tensor(c.apply("Rw2")[None]))

    @torch.inference_mode()
    def test_tail_restores_origin_and_direct_prefix(self):
        c = self.cube
        common = self.base()
        tail = Tail(common.idx, 2, True)
        x = torch.tensor(np.stack([c.apply("U"), c.apply("F R'")]))
        prior = torch.tensor([6, 0])
        origin = torch.arange(2)[:, None]
        result = tail.solve(
            common.final, x, 32, 8, "plain", (x, origin, prior), refine=True
        )
        self.assertEqual(result["origin"], 1)
        self.assertEqual(result["moves"], 2)
        c.verify(x[1].numpy(), result["word"])
        # Force the inverse branch to return one known exact suffix.
        root = c.apply("F R' Rw2")
        trace = torch.tensor([[*c.moves("Rw2"), 36, 36]], dtype=torch.uint8)
        expected = {
            "origin": 1,
            "word": "F R'",
            "moves": 3,
            "depth": 0,
            "gap": 2,
            "evals": 0,
        }
        with patch.object(tail.outer, "solve", return_value=expected):
            result = tail.solve(
                common.final,
                root,
                32,
                8,
                "plain",
                (x[1:], trace, torch.ones(1, dtype=torch.long)),
            )
        self.assertEqual(result["word"], "Rw2 R F'")
        c.verify(root, result["word"])

    @torch.inference_mode()
    def test_paid_entry_and_suffix_budget(self):
        # The second source has already reduced but paid four moves. The
        # first needs one move, and its three origin bytes are not moves.
        relay = configure(Orbits(Geometry(6), self.base()), keys="e", radius=0).relay
        x = torch.tensor(np.stack((self.cube.apply("Rw2"), HOME)))
        trace = torch.full((2, 9), 36, dtype=torch.uint8)
        trace[:, -3:] = torch.tensor([[2, 241, 0], [1, 1, 1]])
        source = (x, torch.zeros(2, dtype=torch.long), trace, torch.tensor([0, 4]))
        stats = {"evals": 0}
        result = relay.transition(source, "e", 16, 1, 0, 6, stats)
        self.assertEqual(result[-1].tolist(), [1])
        self.assertEqual(result[2][0, 0].item(), self.cube.moves("Rw2")[0])
        self.assertTrue(result[2][0, -3:].equal(trace[0, -3:]))
        self.assertTrue((trace[:, :-3] == 36).all())

    @torch.inference_mode()
    def test_bounded_inverse_miss_retries_original_search(self):
        common = self.base()
        tail = Tail(common.idx, 2, True)
        x = torch.tensor(HOME[None])
        initial = (x, torch.tensor([[0]]), torch.zeros(1, dtype=torch.long))
        with patch.object(
            tail.outer, "solve", return_value={"word": None, "evals": 55}
        ):
            result = tail.solve(common.final, x, 4, 4, "plain", initial)
        self.assertEqual(result["evals"], 55)
        self.assertEqual(result["moves"], 0)

    @torch.inference_mode()
    def test_projected_and_direct_installation(self):
        c = self.cube
        common = self.base()
        d = Bridge(c, "d", 16, 1).eval()
        search = Search(common, {"d": d}, "joint")
        baseline = WaveFive(search, search.models, "joint")
        engine = configure(baseline, radius=2)
        self.assertIsNot(engine.idx, baseline.idx)
        self.assertIs(common.idx, baseline.idx)
        self.assertFalse(hasattr(common, "tail"))
        for scramble in ("", "R2", "Rw2"):
            root = c.apply(scramble)
            result = engine.solve(
                root, width=64, keep=8, frames=True, shared=True, refine=True
            )
            self.assertEqual(result["moves"], len(scramble.split()))
            c.verify(root, result["word"])
        for n in (6, 7):
            g = Geometry(n)
            base = Orbits(g, common)
            projected = configure(base, radius=2)
            self.assertIsNot(projected.relay, common)
            self.assertIs(base.relay, common)
            for s in ("", "U", "Rw2" if n == 6 else "3Rw2"):
                root = g.apply(s)
                result = projected.solve(root, 64, 4)
                self.assertEqual(result["moves"], len(s.split()))
                g.verify(root, result["word"])


if __name__ == "__main__":
    unittest.main()
