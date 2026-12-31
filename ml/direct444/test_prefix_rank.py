"""Exercise the handoff search and label checks without fitting a model."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, Cube
from learn import Net
from middle_search import MiddleGuide
from opening import Opening
from pair_model import PairNet
from pair_quota import Q, wing_parity
from prefix444 import Families
from prefix_rank import (
    Ball,
    Ranker,
    Replay,
    candidates,
    finish,
    metrics,
    network,
    objective,
    train,
)
from test_cube import GEOMETRY


class RankTests(unittest.TestCase):
    cube: Cube
    folder: Path
    rank: Ranker
    source: Families
    ball: Ball

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)
        data = tempfile.TemporaryDirectory()
        cls.addClassCleanup(data.cleanup)
        cls.folder = Path(data.name)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15677)
            for name in ("full", "new"):
                Opening(32, 1).eval().export(cls.folder / (name + ".npz"))
            PairNet(cls.cube, 32, 1).eval().export(cls.folder / "mixed.npz")
            Net(32, 1).eval().export(cls.folder / "outer.npz")
            cls.rank = Ranker(cls.cube, cls.folder, "cpu")
            cls.rank.mean = torch.zeros(32)
            cls.rank.scale = torch.ones(32)
            cls.rank.head = network(32).eval()
        cls.source = Families(cls.cube, "cpu")
        cls.ball = Ball(cls.cube, "cpu")

    @torch.inference_mode()
    def test_radius_quota_and_collision(self):
        x = torch.tensor(np.vstack([SOLVED, SOLVED[self.cube.perm]]))
        left = torch.full((len(x),), 3)
        lengths = self.ball.check(x, left)
        self.assertEqual(lengths.tolist(), [0] + [1] * 27)
        self.assertEqual(self.ball.check(x, 0 * left)[1:].eq(-1).tolist(), Q.tolist())
        # Forged lookup key alone may never certify the wrong stickers.
        with patch.object(self.ball, "weights", torch.zeros_like(self.ball.weights)):
            self.assertTrue((self.ball.check(x, left) >= 0).sum() <= 1)

    @torch.inference_mode()
    def test_radius_eight_exact_replay(self):
        # Reconstruct the two-part label layout in cuda444.radius, including
        # identity prefix, repeated hits, quarter accounting and a false match.
        replay = Replay(self.cube, "cpu")
        paths: list[tuple[int, ...]] = [()]
        layer = paths.copy()
        for _ in range(3):
            layer = [
                p + (int(m),)
                for p in layer
                for m in np.flatnonzero(ALLOWED[p[-1] if p else 27])
            ]
            paths.extend(layer)
        self.assertEqual(len(paths), replay.n)
        rng = np.random.default_rng(97027)
        roots, rows, quota, expected = [], [], [], []
        for i in range(128):
            a, b = rng.integers(replay.n, size=2)
            m, n = rng.integers(28, size=2)
            word = (paths[a] + paths[b]) + tuple(
                INVERSE[list(paths[m] + paths[n])[::-1]]
            )
            state = SOLVED
            for turn in word:
                state = state[self.cube.perm[turn]]
            roots.append(state)
            rows.append([i, m, n, a * replay.n + b])
            quota.append(int(Q[list(word)].sum()))
            expected.append(len(word))
        x = torch.tensor(np.stack(roots))
        records = torch.tensor(np.array(rows))
        left = torch.tensor(quota)
        self.assertEqual(replay.verify(x, left, records).tolist(), expected)
        self.assertTrue((replay.verify(x, left - 1, records) == -1).all())
        fake = x.clone()
        fake[:, 5] = (fake[:, 5] + 1) % 6
        self.assertTrue((replay.verify(fake, left, records) == -1).all())
        self.assertTrue((replay.verify(x, left, records[:0]) == -1).all())

    @torch.inference_mode()
    def test_generated_competition_and_quota(self):
        for seed in range(7791, 7794):
            x, p, last, valid = candidates(self.rank, self.source, 8, seed, 6)
            states, sign, _, _, moves = self.source.draw(2, seed)
            torch.testing.assert_close(x[::6], states.view(24, 8, 96)[5])
            torch.testing.assert_close(p[::6], sign.view(24, 8)[5])
            torch.testing.assert_close(last[::6], moves.view(24, 8)[6])
            self.assertTrue(valid[:, 0].all())
            self.assertGreater(int(valid[:, 1:].sum()), 0)
            ok = valid.flatten()
            self.assertTrue((self.rank.quota.needs(x[ok], p[ok])[:, 0] <= 3).all())
            self.assertEqual(p[ok].tolist(), [wing_parity(r) for r in x[ok].numpy()])
            # Remove the last action to test that the one-ply race really
            # did start from the same verified prefix in each group.
            if seed % 3 == 0:
                root = states.view(24, 8, 96)[6].repeat_interleave(6, 0)
                recovered = x.gather(1, self.rank.moves[INVERSE[last.numpy()]])
                torch.testing.assert_close(recovered[ok], root[ok])
            for group, mask in zip(x.view(8, 6, 96), valid, strict=True):
                self.assertEqual(len(group[mask].unique(dim=0)), int(mask.sum()))

    @torch.inference_mode()
    def test_outer_frame_and_independent_finish(self):
        frames = torch.tensor(SOLVED[self.cube.frames])
        framed, votes = self.rank.framed(frames)
        torch.testing.assert_close(framed, self.rank.home.expand(len(frames), -1))
        self.assertTrue((votes == 24).all())
        x = torch.tensor(np.vstack([SOLVED, SOLVED[self.cube.perm]]))
        p = torch.tensor([0] + Q.astype(int).tolist())
        last = torch.full_like(p, 27)
        steps = finish(self.rank, self.ball, x, p, last, 5, budget=5)
        self.assertEqual(steps.tolist(), [0] + [1] * 27)

    @torch.inference_mode()
    def test_miss_censoring_and_holdout(self):
        lengths = torch.tensor([[19, 17, -1, 12], [-1, -1, -1, -1]])
        valid = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
        outputs = torch.arange(16).float().view(2, 4, 2) / 4
        loss = objective(outputs, valid, lengths)
        self.assertTrue(loss.isfinite())
        changed = lengths.masked_fill(lengths < 0, -235).masked_fill(~valid, 0)
        torch.testing.assert_close(objective(outputs, valid, changed), loss)
        outputs[~valid] = 100
        torch.testing.assert_close(objective(outputs, valid, lengths), loss)
        scores = torch.tensor([[2.0, 4.0, 1.0, 10.0], [1.0, 2.0, 3.0, 5.0]])
        result = metrics(scores, valid, lengths)
        self.assertEqual(result["hit"], 0.5)
        self.assertEqual(result["alternate_hit"], 1.0)
        self.assertEqual(result["alternate_oracle"], 1.0)
        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaises(SystemExit),
        ):
            train(None)

    @torch.inference_mode()
    def test_checkpoint_roundtrip_and_guidance(self):
        x, p, _, _ = candidates(self.rank, self.source, 4, 1981, 4)
        goal = self.rank.home[None].expand(len(x), -1)
        self.rank.save(self.folder / "rank18.npz")
        loaded = Ranker.load(self.cube, self.folder, "cpu")
        pred = self.rank.predict(x, p)
        self.assertTrue(pred.isfinite().all())
        torch.testing.assert_close(loaded.predict(x, p), pred)
        guide = MiddleGuide(loaded.orig, None, 25)
        ranked = loaded.wrap(guide)
        self.assertEqual(ranked.through, guide.through)
        for depth in (17, 18, 19):
            value, logits = guide(x, p, depth, loaded.mixed, goal)
            actual, policy = ranked(x, p, depth, loaded.mixed, goal)
            torch.testing.assert_close(policy, logits)
            if depth == 18:
                value = value - 0.65 * (pred - pred.mean()).clamp(-2, 2)
            torch.testing.assert_close(actual, value)


if __name__ == "__main__":
    unittest.main()
