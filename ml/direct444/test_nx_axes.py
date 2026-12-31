import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from five_stages import IDS, WINGS5
from n_front import FullIndex
from n_generic import Generic, layers, steps
from n_geometry import Geometry
from n_model import Inner
from nx_axes import (
    ACTIONS_PAIR,
    ALL,
    SIGNS,
    Engine,
    Pair,
    Proxy,
    Samples,
    configure,
    group,
)


def harness(n):
    """Use the real Generic.step lift with in-memory projections."""
    g = Geometry(n)
    front = Generic.__new__(Generic)
    front.g = g
    front.dev = "cpu"
    front.delay_sign = False
    front.restarts = 0
    front.moves = torch.tensor(np.vstack((g.perm, np.arange(len(g.home)))))
    front.pad = len(g.perm)
    front.read = {
        k: torch.tensor(g.project(k)[WINGS5.T.ravel()]) for k in range(1, n // 2)
    }
    front.ids = torch.tensor(IDS)
    front.tri = torch.tensor(np.stack(np.triu_indices(24, 1)))
    front.engines = {}
    for size in (6, 7, 8, 9):
        local = Geometry(size)
        idx = FullIndex(local, "cpu")
        models = {}
        if size in (6, 7):
            models = {k: Inner(local, k, 32, 1).eval() for k in "lu"}
        else:
            idx.inv = torch.tensor(np.r_[ALL // 3 * 3 + 2 - ALL % 3, 0])
        front.engines[size] = SimpleNamespace(
            idx=idx, models=models, transition=lambda source, *args: source
        )
    return front


def start(x):
    return (
        torch.tensor(x[None]),
        torch.empty((1, 0), dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
    )


class PairedAxesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_reverse_labels_and_goals(self):
        for size in (8, 9):
            g = Geometry(size)
            for key in "lu":
                net = Pair(g, key, 32, 1).eval()
                samples = Samples(g, key, "cpu")
                x, p, m, t = samples.draw(16, torch.Generator().manual_seed(74))
                self.assertEqual(net(x, p)[1].shape, (len(x), 72))
                self.assertTrue(np.isin(m.numpy(), ACTIONS_PAIR[key]).all())
                archive: dict = {}
                net.export(archive)
                torch.testing.assert_close(net(x, p), Pair.load(g, key, archive)(x, p))
                prev = x.gather(1, samples.perm[m])
                undo = p ^ samples.odd[m]
                torch.testing.assert_close(prev[16:], x[:-16])
                torch.testing.assert_close(undo[16:], p[:-16])
                self.assertFalse(net.done(x[t == 1], p[t == 1]).any())
                self.assertTrue(net.done(prev[t == 1], undo[t == 1]).all())
                # A pair goal also permits both original searches to stop.
                for depth in (3, 2):
                    selected = layers(size, 1, depth, middle=size == 9 or depth == 2)
                    idx = g.grid[:, selected][:, :, selected].ravel()
                    inner = Inner(Geometry(len(selected)), key, 32, 1)
                    self.assertTrue(inner.done(prev[:16, idx], undo[:16]).all())

    @torch.inference_mode()
    def test_physical_signs_and_proxy_moves(self):
        for size in (8, 9):
            g = Geometry(size)
            x = g.apply("3Lw F 4Rw 4Uw2 D")
            idx = FullIndex(g, "cpu")
            model = Inner(Geometry(size - 2), "u", 32, 1).eval()
            proxy = Proxy(g, "u", model)
            engine = Engine(g, "u", proxy, idx)
            y = torch.tensor(x[g.perm])
            signs = engine.signs(y)
            base = 2 * g.sign(x, 2) + 4 * g.sign(x, 3)
            np.testing.assert_array_equal(signs.numpy(), SIGNS ^ base)
            self.assertEqual(proxy(y, signs)[1].shape, (72, 72))
            for indices, route in zip(
                proxy.indices.numpy().reshape(2, -1), proxy.routes.numpy()
            ):
                np.testing.assert_array_equal(
                    g.perm[:, indices], indices[Geometry(size - 2).perm[route]]
                )
            solved = torch.tensor(g.home[None]).expand(4, -1)
            self.assertEqual(
                proxy.done(solved, torch.tensor([0, 2, 4, 6])).tolist(),
                [True, False, False, False],
            )

    def test_groups_cover_every_step_once(self):
        for n in range(8, 41):
            original = [(k, w[1], w[2]) for k, w in steps(n) if k in "lu"]
            actual = []
            for key, a, b in original:
                which = group(n, a, b)
                if which is None:
                    actual.append((key, a, b))
                elif b == which[3]:
                    self.assertEqual(which, sorted(set(which)))
                    self.assertIn(len(which), (8, 9))
                    actual.extend([(key, a, b), (key, a, b - 1)])
            self.assertEqual(actual, original)

    @torch.inference_mode()
    def test_lift_two_rows_and_replay(self):
        for n, b in ((8, 3), (9, 3), (12, 3), (15, 6), (20, 9), (20, 7)):
            f = harness(n)
            configure(f)
            g = f.g
            for key in "lu":
                move = 18 * b + 3 * int(key == "u")
                source = start(g.home[g.perm[move]])
                stats: dict = {"evals": 0, "steps": []}
                for depth in (b, b - 1):
                    which = layers(n, 1, depth, middle=n % 2 != 0 or depth < n // 2 - 1)
                    source = f.step(source, key, which, 128, 1, stats, 3)
                self.assertEqual(len(stats["steps"]), 1)
                self.assertEqual(stats["paired"][0][2], 1)
                full, path, cost, _ = source
                self.assertEqual(int(cost[0]), 1)
                word = g.word([m for m in path[0] if m != f.pad])
                replay = g.apply(word, g.home[g.perm[move]])
                np.testing.assert_array_equal(full[0].numpy(), replay)
                self.assertTrue(all(g.sign(replay, k) == 0 for k in range(1, n // 2)))

    @torch.inference_mode()
    def test_load_and_recover_original_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive: dict = {"size": np.array(8)}
            f = harness(8)
            Pair(f.g, "l", 32, 1).eval().export(archive)
            np.savez(Path(tmp) / "pair8l.npz", **archive)
            self.assertEqual(configure(f, tmp), [("l", 8)])
            with self.assertRaises(ValueError):
                configure(f, tmp)
            with patch.object(Engine, "transition", return_value=None):
                stats: dict = {"evals": 0, "steps": []}
                source = start(f.g.home)
                for b in (3, 2):
                    source = f.step(
                        source, "l", layers(8, 1, b, middle=b == 2), 16, 1, stats, 4
                    )
                self.assertEqual(len(stats["steps"]), 2)
                self.assertEqual(stats["paired"][0][2:], [None, 0])
                self.assertNotIn("failed", stats)


if __name__ == "__main__":
    unittest.main()
