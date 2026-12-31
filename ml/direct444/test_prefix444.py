import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, Cube
from middle_search import MiddleGuide
from opening import Opening
from pair_quota import Q, inspect_word, wing_parity
from prefix444 import Families, measure, objective, train
from test_cube import GEOMETRY


class FamilyTests(unittest.TestCase):
    cube: Cube
    source: Families

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)
        cls.source = Families(cls.cube, "cpu")

    @torch.inference_mode()
    def test_exact_late_counts_and_inverse_words(self):
        moves, horizon, outer = self.source.words(96, 550401)
        self.assertEqual(set(horizon.tolist()), {17, 18, 19, 20})
        for i, h in enumerate(horizon.tolist()):
            reverse = moves[: h + 18, i].numpy()
            paths = INVERSE[reverse[::-1]]
            self.assertTrue(ALLOWED[paths[:-1], paths[1:]].all())
            self.assertTrue((paths[:18] == paths[:18, :1]).all())
            self.assertTrue((paths // 3 == paths[:, :1] // 3).all())
            np.testing.assert_array_equal(Q[paths[18:]].sum(0), np.arange(4))
            t = int(outer[i])
            self.assertTrue((reverse[:t] < 18).all())
            self.assertTrue((reverse[t] >= 18).all())
            self.assertTrue((reverse[t] % 3 == 1).all())
            if i >= 6:
                continue
            for quota in range(4):
                x = SOLVED
                for m in reverse[:, quota]:
                    x = x[self.cube.perm[m]]
                word = self.cube.format(paths[:, quota].tolist(), 0)
                self.cube.verify(x, word)
                self.assertEqual(inspect_word(self.cube, x, word, 18)[1], quota)

    @torch.inference_mode()
    def test_every_label_replays_to_the_previous_state(self):
        n = 8
        reverse, horizon, outer = self.source.words(n, 834923)
        x, p, q, w, m = self.source.draw(n, 834923)
        self.assertEqual(x.shape, (n * 24, 4, 96))
        for i, h in enumerate(horizon.tolist()):
            states = np.broadcast_to(SOLVED, (4, 96))
            for age, moves in enumerate(reverse[: h + 18, i].numpy(), 1):
                prev = states
                states = np.take_along_axis(states, self.cube.perm[moves], 1)
                if age < h - 5:
                    continue
                idx = n * (age - h + 5) + i
                np.testing.assert_array_equal(x[idx].numpy(), states)
                np.testing.assert_array_equal(
                    np.take_along_axis(states, self.cube.perm[m[idx].numpy()], 1), prev
                )
                self.assertEqual(p[idx].tolist(), [wing_parity(row) for row in states])
                self.assertEqual(int(q[idx]), max(0, age - h))
                self.assertEqual(int(w[idx]), age - int(outer[i]))
        torch.testing.assert_close((x, p, q, w, m), self.source.draw(n, 834923))
        self.assertFalse(torch.equal(x, self.source.draw(n, 834924)[0]))

    @torch.inference_mode()
    def test_family_penalty_and_witness_cost(self):
        _, _, q, w, m = self.source.draw(4, 10293)
        d = q.repeat_interleave(4).float()
        wide = w.repeat_interleave(4).float()
        logits = torch.full((m.numel(), 27), -8.0)
        logits.scatter_(1, m.reshape(-1, 1), 8.0)
        perfect = d, wide, logits
        exact = objective(perfect, perfect, q, w, m, 0.27, 0.25)
        self.assertLess(float(exact), 0.0001)
        wrong = d, wide, logits.roll(1, 1)
        self.assertGreater(float(objective(wrong, perfect, q, w, m, 0.27, 0.25)), 1)
        split = d + torch.arange(4).repeat(len(q)), wide, logits
        self.assertGreater(
            float(objective(split, perfect, q, w, m, 0.27, 0.25)),
            float(objective(split, perfect, q, w, m, 0.27, 0)),
        )

    @torch.inference_mode()
    def test_checkpoint_roundtrip_and_cuda_only(self):
        model = Opening(32, 1).eval()
        valid = self.source.draw(8, 39284)
        scores = measure(model, valid)
        self.assertEqual(len(scores["opening_hits_by_quota"]), 4)
        x, p = valid[0].flatten(0, 1), valid[1].flatten()
        q, w, policy = model(x, p)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "new.npz"
            model.export(out)
            loaded = Opening.load(out, "cpu")
            guide = MiddleGuide(loaded, None, through=25)
            value, proposal = guide(x, p, 9, None, None)
            torch.testing.assert_close(value, 0.65 * q + 0.35 * w)
            torch.testing.assert_close(proposal, policy)
        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaises(SystemExit),
        ):
            train(None)


if __name__ == "__main__":
    unittest.main()
