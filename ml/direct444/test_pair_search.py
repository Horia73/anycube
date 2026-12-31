import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from cuda444.g2geom import CT
from pair_model import PairNet, PairWalks, Relative
from pair_quota import Q, Quota, distances, inspect_word, wing_parity
from pair_report import check_retries, summary, verified
from pair_search import Paths, eligible
from test_cube import GEOMETRY, rust_verify


class ExactOne:
    radius = 1

    def __init__(self, cube):
        self.moves = torch.tensor(
            np.vstack((np.arange(96), cube.perm)), dtype=torch.long
        )
        self.ct = torch.tensor(CT)

    def __call__(self, z, y, budget):
        goals = torch.tensor(SOLVED).expand(len(z), -1).clone()
        goals[:, self.ct] = y[:, self.ct]
        p = self.moves if budget else self.moves[:1]
        rows, k = torch.where((z[:, p] == goals[:, None]).all(2))
        return [(int(i), [int(j) - 1] if j else []) for i, j in zip(rows, k)]


class PairTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_quota_geometry(self):
        c = self.cube
        self.assertEqual(sum(distances()[1].values()), 18931023540)
        rng = np.random.default_rng(4332)
        x = SOLVED.copy()
        inputs = [x]
        for m in rng.integers(27, size=150):
            x = x[c.perm[m]]
            inputs.append(x)
        batch = np.stack(inputs)
        parity = torch.tensor([wing_parity(r) for r in batch])
        q = Quota(c, "cpu")
        pred = q.needs(torch.tensor(batch), parity)[:, q.group]
        for m in range(27):
            child = batch[:, c.perm[m]]
            after = torch.tensor([wing_parity(r) for r in child])
            torch.testing.assert_close(parity ^ int(Q[m]), after)
            torch.testing.assert_close(
                q.needs(torch.tensor(child), after)[:, 0], pred[:, m]
            )
        # Every inverse walk must survive with the precise remaining quota.
        path = rng.integers(27, size=60)
        x = SOLVED
        for i, m in enumerate(path):
            x = x[c.perm[m]]
            p = torch.tensor([wing_parity(x)])
            left = torch.tensor([int(Q[path[: i + 1]].sum())])
            valid = q.mask(torch.tensor(x[None]), p, left, False)
            self.assertTrue(valid[0, m // 3 * 3 + 2 - m % 3])

    def test_quota_on_physical_words(self):
        c = self.cube
        for move in c.names:
            x = c.apply(move)
            inverse = (
                move
                if move.endswith("2")
                else move.removesuffix("'")
                if move.endswith("'")
                else move + "'"
            )
            expected = int("w" in move and "2" not in move)
            self.assertEqual(inspect_word(c, x, inverse, 0), (expected, expected))
            self.assertEqual(inspect_word(c, x, inverse, 1), (0, 0))
        self.assertEqual(inspect_word(c, SOLVED, "Uw Uw'", 0), (0, 2))
        with self.assertRaises(ValueError):
            inspect_word(c, c.apply("Uw"), "", 0)

    def test_relative_pair(self):
        c = self.cube
        r = Relative(c, "cpu")
        rng = np.random.default_rng(792)
        x = SOLVED
        for _ in range(10):
            for m in rng.integers(27, size=15):
                x = x[c.perm[m]]
            y = x
            seq = rng.integers(27, size=9)
            for m in seq:
                y = y[c.perm[m]]
            z = r.repaint(torch.tensor(x[None]), torch.tensor(y[None]))[0].numpy()
            for m in seq:
                z = z[c.perm[m]]
            np.testing.assert_array_equal(z[r.sites.numpy()], SOLVED[r.sites.numpy()])
            np.testing.assert_array_equal(z[CT], y[CT])
        exact = ExactOne(c)
        b = torch.tensor(SOLVED[None])
        bad = b.clone()
        bad[:, [5, 21]] = bad[:, [21, 5]]
        self.assertEqual(exact(b, bad, 0), [])

    def test_walks_and_export(self):
        c = self.cube
        data = PairWalks(c, "cpu")
        x, y, d, m = data.batch(64, 36, 444)
        prev = Relative(c, "cpu").repaint(y, y)
        for i in range(36):
            sl = slice(64 * i, 64 * (i + 1))
            self.assertTrue((d[sl] == i + 1).all())
            self.assertTrue(torch.equal(x[sl].gather(1, data.perm[m[sl]]), prev))
            prev = x[sl]
        moves = m.numpy().reshape(36, 64)
        self.assertTrue(ALLOWED[moves[1:], moves[:-1]].all())
        self.assertTrue((Q[moves[:16, ::4]].sum(0) <= 3).all())
        for cross in (False, True):
            model = PairNet(c, 32, 1, cross=cross).eval()
            with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
                path = Path(tmp) / "test.npz"
                model.export(path)
                other = PairNet.load(c, path, "cpu")
                torch.testing.assert_close(model(x[:64], y), other(x[:64], y))
                if cross:
                    # All 32 pieces take exactly the same rotation as every
                    # centre on the correctly matched pair, including at a
                    # random target with nonuniform centre faces.
                    z = Relative(c, "cpu").repaint(y, y)
                    self.assertTrue(model.features(z, y)[:, -768:].all())
                    z[:, CT] = z[:, CT].roll(1, dims=0)
                    self.assertFalse(model.features(z, y)[:, -768:].all())

    def test_moving_endpoints_and_late_cut(self):
        c = self.cube
        paths = Paths(c, PairNet(c, 32, 1), ExactOne(c), "cpu")
        rows = []
        # Width covers every two-turn branch in both orders.
        for mode in ("paired", "late", "forward"):
            for hold in (0, 7, 9):
                for scramble in ("", "U", "R Fw", "Rw B Uw'"):
                    x = c.apply(scramble)
                    word, stats = paths.solve(
                        x, mode=mode, width=1024, limit=3, cut=1, quota=1, hold=hold
                    )
                    assert word is not None
                    c.verify(x, word)
                    if len(scramble.split()) == 3:
                        self.assertEqual(stats["depth"], 2)
                    if mode == "late":
                        self.assertLessEqual(stats["late"], 1)
                    if scramble:
                        rows.append((scramble, word))
        rust_verify(rows)
        word, _ = paths.solve(
            c.apply("Fw"), mode="late", width=1024, limit=1, cut=0, quota=0
        )
        self.assertIsNone(word)
        self.assertTrue(eligible([18, 0, 20], 1, 1))
        self.assertFalse(eligible([18, 0, 20], 0, 1))

    def test_strict_report_and_failure_counting(self):
        c = self.cube
        x = c.apply("Rw D Fw'")
        w = "Fw D' Rw'"
        ref = [
            {
                "case": 1,
                "facelets": "".join("URFDLB"[i] for i in x),
                "native_word": w,
                "native": 3,
                "single_word": w,
                "single": 3,
            }
        ]
        hit = {
            "word": w,
            "moves": 3,
            "gap": 1,
            "depth": 2,
            "seconds": 0.07,
            "late": 1,
            "overflows": 0,
        }
        settings = {
            "modes": ["paired", "late"],
            "model": "test",
            "cut": 1,
            "quota": 1,
            "limit": 5,
            "extra": 1,
        }
        record = {
            "case": 1,
            "id": hashlib.sha256(x.tobytes()).hexdigest(),
            "settings": settings,
            "paired": hit,
            "late": hit,
        }
        checked = verified(c, ref, [record], "test")
        self.assertEqual(summary(checked, settings["modes"])["combined"], 3)
        miss = {
            "word": None,
            "moves": None,
            "seconds": 2,
            "depth": 2,
            "overflows": 0,
            "timeout": True,
        }
        rows = verified(c, ref, [dict(record, late=miss)], "test")
        result = summary(rows, settings["modes"])["modes"]["late"]
        self.assertEqual(
            (result["solved"], result["timeouts"], result["solved_mean"]), (0, 1, None)
        )
        retry_record = dict(record, paired=miss)
        prior = verified(c, ref, [retry_record], "test")
        retry = {
            "case": 1,
            "hold": 7,
            "word": w,
            "seconds": 0.1,
            "id": record["id"],
            "depth": 2,
            "gap": 1,
        }
        rerun, info = check_retries(c, [retry_record], prior, [retry])
        self.assertEqual(
            (prior[0]["paired"], rerun[0]["retry"], info["solved"]), (None, 3, 1)
        )
        self.assertEqual(rerun[0]["paired_final"], 3)
        self.assertAlmostEqual(rerun[0]["paired_total_seconds"], 2.1)
        self.assertIsNone(rerun[0]["paired"])
        no_retries, _ = check_retries(c, [record], checked, [])
        self.assertEqual(no_retries[0]["paired_final"], 3)
        self.assertAlmostEqual(no_retries[0]["paired_total_seconds"], 0.07)
        self.assertIsNone(no_retries[0]["retry"])
        for attempts in (
            [],
            [dict(retry, word="F2")],
            [dict(retry, hold=4)],
            [retry, retry],
        ):
            with self.assertRaises(ValueError):
                check_retries(c, [retry_record], prior, attempts)
        sweep = dict(
            record, settings=dict(settings, modes=["q1", "q2"]), q1=hit, q2=miss
        )
        checked = verified(c, ref, [sweep], "test")
        self.assertEqual(checked[0]["q1"], 3)
        self.assertIsNone(checked[0]["q2"])
        for bad in (
            dict(record, settings=dict(settings, modes=["q0"]), q0=hit),
            dict(record, id="bad"),
            dict(record, late=dict(hit, late=0)),
            dict(record, settings=dict(settings, quota=0)),
            dict(record, late=dict(hit, gap=0)),
            dict(record, paired=dict(hit, word="Rw F2 Fw")),
            dict(record, late=dict(hit, word=None)),
        ):
            with self.assertRaises(ValueError):
                verified(c, ref, [bad], "test")
