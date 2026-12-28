"""Small CPU checks. No fitting and no external downloads."""

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube, Finish
from learn import Net, Relations, Walks, distance_loss, replay, train
from search import Search, mirror_view
from test_cube import GEOMETRY, rust_verify


class NetworkTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_cuda_required(self) -> None:
        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(SystemExit, "Training requires CUDA"),
        ):
            train(argparse.Namespace())

    def test_distance_bounds(self) -> None:
        estimates = torch.tensor([20.0, 40.0, 20.0, 40.0])
        labels = torch.tensor([28, 32, 28, 32])
        self.assertEqual(distance_loss(estimates, labels, 0).item(), 1)
        self.assertEqual(distance_loss(estimates, labels, 2).item(), 0.75)
        self.assertEqual(distance_loss(estimates, labels, 4).item(), 0.5)

    def test_reversal_before_move_mask(self) -> None:
        table = Finish(self.cube, 2)
        net = Net(16, 1)
        beam = Search(table, net, "cpu", reversal=1, history=0.65)
        logits = torch.zeros((4, 27))
        logits[0, 2] = logits[1, 2] = logits[3, 0] = 5
        costs = beam.reversal_penalty(
            logits.log_softmax(1), torch.tensor([0, 2, 1, 27])
        )
        self.assertGreater(float(costs[0]), 3)
        torch.testing.assert_close(costs[1:], torch.zeros(3))
        self.assertFalse(ALLOWED[0, 2])
        with self.assertRaises(ValueError):
            Search(table, net, "cpu", reversal=-1)
        with self.assertRaises(ValueError):
            beam.solve(SOLVED, 64, 5)
        scramble = "Uw B R2"
        word, _ = beam.solve(self.cube.apply(scramble), 64, 5, parent_value=True)
        assert word is not None
        rust_verify([(scramble, word)])

    def test_inverses_on_walks(self) -> None:
        data = Walks(self.cube, "cpu")
        x, d, m = data.draw(100, 14, 124)
        states = x.numpy().reshape(14, 100, 96)
        actions = m.numpy().reshape(14, 100)
        self.assertTrue(ALLOWED[actions[1:], actions[:-1]].all())
        for i in range(14):
            prior = np.take_along_axis(states[i], self.cube.perm[actions[i]], axis=1)
            np.testing.assert_array_equal(
                prior, states[i - 1] if i > 0 else np.tile(SOLVED, (100, 1))
            )
        self.assertEqual(d.tolist(), np.repeat(np.arange(1, 15), 100).tolist())

    def test_model_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            file = Path(tmp) / "weights.npz"
            model = Net(32, 1).eval()
            model.export(file)
            loaded = Net.load(file, "cpu")
            st = torch.tensor(SOLVED[None])
            expected = model(st)
            for x, y in zip(expected, loaded(st)):
                torch.testing.assert_close(x, y)

    def test_outer_walks(self) -> None:
        walks = Walks(self.cube, "cpu", outer_start=10)
        x, _, m = walks.draw(160, 20, 42)
        moves = m.numpy().reshape(20, 160)
        ordinary = np.arange(160) % 4 == 0
        self.assertTrue((moves[:10, ~ordinary] < 18).all())
        self.assertTrue((moves[:10, ordinary] >= 18).any())
        self.assertTrue((moves[10:, ~ordinary] >= 18).any())
        self.assertTrue(ALLOWED[moves[1:], moves[:-1]].all())
        states = x.numpy().reshape(20, 160, 96)
        for i in range(20):
            recovered = np.take_along_axis(states[i], self.cube.perm[moves[i]], axis=1)
            np.testing.assert_array_equal(
                recovered, states[i - 1] if i else np.tile(SOLVED, (160, 1))
            )
        with self.assertRaises(ValueError):
            walks.draw(1, 9, 0)

    def test_centre_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "weights.npz"
            net = Net(16, 1, centre_frame=self.cube).eval()
            net.export(path)
            loaded = Net.load(path, "cpu", self.cube)
            with self.assertRaises(ValueError):
                Net.load(path, "cpu")
            with self.assertRaises(ValueError):
                net.initialize(Net(16, 1))
            state = self.cube.apply("R L2 U F D")
            views = torch.tensor(self.cube.colors[:, state])
            for a, b in zip(net(views), loaded(views)):
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(a, a[:1].expand_as(a))

    def test_piece_relations(self) -> None:
        cube = self.cube
        features = Relations(cube)
        solved = torch.from_numpy(SOLVED[cube.frames])
        self.assertTrue(features(solved).all())
        self.assertEqual(features(solved).shape, (24, 1216))
        torch.testing.assert_close(
            features.rotations(solved),
            torch.arange(24, dtype=torch.uint8)[:, None].expand(-1, 32),
        )
        # A face turn moves four corners and eight wings together. A wide
        # turn also rotates four more wings. All other poses stay at home.
        rotations = features.rotations(torch.from_numpy(SOLVED[cube.raw]))
        for i, row in enumerate(rotations):
            moving = row[row != 0]
            self.assertEqual(len(moving), 12 if i < 18 else 16)
            self.assertEqual(len(moving.unique()), 1)
            self.assertLess(moving[0].item(), 24)
        state = cube.apply("Bw' R Fw2 D F2 Uw Rw' B L2")
        for held in (
            state[cube.frames],
            np.stack([cube.start(state, i)[0] for i in range(24)]),
        ):
            views = torch.from_numpy(held)
            self.assertTrue((features.rotations(views) < 24).all())
            for block in features(views).split([720, 496], dim=1):
                self.assertEqual(len(block.sum(1).unique()), 1)

    def test_relations_initialize_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = Path(tmp) / "relations.npz"
            original = Net(32, 1).eval()
            net = Net(32, 1, self.cube).eval()
            net.initialize(original)
            states = torch.from_numpy(SOLVED[self.cube.raw])
            for x, y in zip(net(states), original(states)):
                torch.testing.assert_close(x, y)
            layer = net.body[0]
            assert isinstance(layer, torch.nn.Linear)
            layer.weight[:, 576:].normal_(std=0.01)
            net.export(path)
            with self.assertRaisesRegex(ValueError, "requires the cube geometry"):
                Net.load(path, "cpu")
            loaded = Net.load(path, "cpu", self.cube)
            for x, y in zip(net(states), loaded(states)):
                torch.testing.assert_close(x, y)

    def test_average(self) -> None:
        models = Net(16, 1), Net(32, 1)
        search = Search(Finish(self.cube, 0), models[0], "cpu", (models[1],))
        x = torch.tensor(SOLVED[None])
        with torch.no_grad():
            for a, b, y in zip(models[0](x), models[1](x), search.predict(x)):
                torch.testing.assert_close(y, (a + b) * 0.5)

    def test_reflection(self) -> None:
        cube = self.cube
        src, colors, moves = mirror_view(cube)
        np.testing.assert_array_equal(src[src], np.arange(96))
        np.testing.assert_array_equal(moves[moves], np.arange(27))
        np.testing.assert_array_equal(colors[SOLVED[src]], SOLVED)
        np.testing.assert_array_equal(cube.perm[:, src], src[cube.perm[moves]])
        net = Net(32, 1, cube).eval()
        search = Search(Finish(cube, 0), net, "cpu", mirror=True)
        states = torch.from_numpy(SOLVED[cube.perm])
        with torch.no_grad():
            a, p = search.predict(states)
            b, q = search.predict(states[moves])
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(p, q[:, moves])

    def test_expand_width_and_depth(self) -> None:
        states = torch.from_numpy(SOLVED[self.cube.raw])
        with torch.no_grad():
            for geometry in (None, self.cube):
                net = Net(32, 1, geometry).eval()
                wider = Net(64, 3, self.cube).eval()
                wider.initialize(net)
                for x, y in zip(net(states), wider(states)):
                    torch.testing.assert_close(x, y)
                a, b = wider.head.weight.chunk(2, dim=1)
                torch.testing.assert_close(a + b, net.head.weight)
                self.assertFalse(torch.equal(a, b))
            for dest in (Net(32, 1), Net(48, 1, self.cube), Net(64, 0, self.cube)):
                with self.assertRaises(ValueError):
                    dest.initialize(net)

    def test_known_paths(self) -> None:
        search = Search(Finish(self.cube, 2), Net(32, 1), "cpu")
        checks = []
        for scr in ["U2 Fw L2 Uw", "D B Rw' Uw", "Bw Lw'", "Uw2 Dw2", "U"]:
            state = self.cube.apply(scr)
            for h in (0, 7, 23):
                word, _ = search.solve(state, 1000, 4, hold=h)
                assert word is not None
                self.assertLessEqual(len(word.split()), 4)
                checks.append((scr, word))
        rust_verify(checks)
        self.assertIsNone(search.solve(self.cube.apply("Rw U F"), 1000, 2)[0])
        self.assertEqual(search.solve(SOLVED, 1, 0)[0], "")
        for branch in [3, 20, 27]:
            _, looked = search.solve(
                self.cube.apply("Fw B D' Uw2 L U2"), 12, 4, branch=branch
            )
            self.assertGreater(looked, 0)

    def test_parent_value(self) -> None:
        net = Net(16, 1)
        search = Search(Finish(self.cube, 0), net, "cpu")
        # At a width of 26, the root must be scored. The second layer is
        # also scored and has one parent for each retained first turn.
        state = self.cube.apply("Fw B D' Uw2 L U2")
        with patch.object(search, "predict", wraps=search.predict) as predict:
            _, candidates = search.solve(state, 26, 2, parent_value=True)
            self.assertEqual([len(c.args[0]) for c in predict.call_args_list], [1, 26])
            self.assertGreater(candidates, 27)
        # Exact endings and replay must still work when pruning with this mode.
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.zero_()
            net.head.bias[1 + self.cube.names.index("U'")] = 10
        answer, _ = search.solve(self.cube.apply("U"), 1, 1, parent_value=True)
        self.assertEqual(answer, "U'")

    def test_bounded_visited(self) -> None:
        cube = self.cube
        net = Net(16, 1)
        search = Search(
            Finish(cube, 1), net, "cpu", mirror=True, cache=True, history=0.65
        )
        # A forced slot conflict is different from a fingerprint match.
        # Clear low bits both in search and on the radius-one lookup side.
        search.weights = (search.weights >> 24) << 24
        endings = torch.from_numpy(np.vstack((SOLVED, SOLVED[cube.perm])))
        search.finish_ids = search.hashes(endings).sort().values
        with torch.no_grad():
            word, _ = search.solve(cube.apply("Fw B D"), 1024, 3, parent_value=True)
            self.assertIsNotNone(word)
            assert word is not None
            rust_verify([("Fw B D", word)])
            word, looked = search.solve(
                cube.apply("U Fw B D R"), 16, 3, parent_value=True
            )
            self.assertIsNone(word)
            self.assertGreater(looked, 0)

    def test_discounted_paths(self) -> None:
        net = Net(16, 1)
        table = Finish(self.cube, 0)
        for bad in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                Search(table, net, "cpu", history=bad)
        search = Search(table, net, "cpu", history=0.65)
        with self.assertRaisesRegex(ValueError, "parent scoring"):
            search.solve(SOLVED, 10, 3)
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.zero_()
            net.head.bias[1 + self.cube.names.index("U'")] = 10
            net.head.bias[1 + self.cube.names.index("R'")] = 9
        word, _ = search.solve(self.cube.apply("R U"), 2, 2, parent_value=True)
        self.assertEqual(word, "U' R'")
        self.assertIsNone(
            search.solve(self.cube.apply("U R Fw D"), 30, 3, 5, parent_value=True)[0]
        )

    def test_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "train.tsv"
            file.write_text("R R' Bw F2 D\tD' F2 Bw'\nR\tR'\n")
            x, d, m = replay(self.cube, file, "cpu")
            self.assertEqual(d.tolist(), [3, 2, 1])
            after = x.gather(
                1, torch.tensor(self.cube.perm[m.numpy()], dtype=torch.long)
            )
            np.testing.assert_array_equal(after[-1].numpy(), SOLVED)
            np.testing.assert_array_equal(after[:-1].numpy(), x[1:].numpy())
            positions, steps, moves = replay(self.cube, file, "cpu", holds=24)
            self.assertEqual(steps.tolist(), [3, 2, 1] * 24)
            for h in range(24):
                state = self.cube.apply("R R' Bw F2 D")
                for j, name in enumerate(["D'", "F2", "Bw'"]):
                    i = h * 3 + j
                    np.testing.assert_array_equal(
                        positions[i].numpy(), self.cube.start(state, h)[0]
                    )
                    state = self.cube.apply(name, state)
                    np.testing.assert_array_equal(
                        positions[i].numpy()[self.cube.perm[int(moves[i].item())]],
                        self.cube.start(state, h)[0],
                    )
            for h in (0, 25):
                with self.assertRaises(ValueError):
                    replay(self.cube, file, "cpu", holds=h)
            file.write_text("R L2 D\tU\n")
            with self.assertRaises(ValueError):
                replay(self.cube, file, "cpu")
