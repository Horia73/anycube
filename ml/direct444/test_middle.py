import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import INVERSE, SOLVED, Cube
from cuda444.g2geom import G2
from finish import WINGS
from middle import Walks, exact, objective, trajectory
from middle_certified import shortest
from middle_data import project, shells
from middle_report import audit, combine, finish_costs, summary
from middle_search import Collector, MiddleGuide, Roots, convert
from opening import Opening
from opening_bench import digest
from pair_model import PairNet
from pair_search import Paths
from test_cube import GEOMETRY


class MiddleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cube = Cube(GEOMETRY)

    def test_exact_shells(self):
        c = self.cube
        x = SOLVED[None]
        seen = set(project(x).tolist())
        previous = seen.copy()
        reverse = {1: 3, 2: 36, 3: 489}
        for d, positions, mask in shells(c, 3, 512):
            if d <= 3:
                self.assertEqual(len(positions), reverse[d])
                y = x[:, c.perm[G2]].reshape(-1, 96)
                labels: dict[bytes, int] = {}
                for i, key in enumerate(project(y).tolist()):
                    if key not in seen:
                        m = int(INVERSE[G2[i % len(G2)]])
                        labels[key] = labels.get(key, 0) | 1 << m
                self.assertEqual(dict(zip(project(positions).tolist(), mask)), labels)
                x = y
            else:
                self.assertTrue(len(positions) > 0)
                self.assertFalse(seen.intersection(project(positions).tolist()))
                for m in G2:
                    occurs = mask & (1 << int(m)) != 0
                    pred = positions[occurs][:, c.perm[m]]
                    self.assertTrue(set(project(pred).tolist()).issubset(previous))
            previous = set(project(positions).tolist())
            seen.update(previous)
        with self.assertRaises(ValueError):
            project(c.apply("Uw")[None])
        starts = np.stack([SOLVED, c.apply("R2 U D2 F R'")])
        self.assertEqual(len(set(project(starts[:, c.perm[22]]).tolist())), 1)

    def test_labels(self):
        c = self.cube
        with tempfile.TemporaryDirectory() as d:
            data = {}
            for i, x, mask in shells(c, 2):
                data[f"x{i}"] = x
                data[f"m{i}"] = mask
            path = Path(d) / "shells.npz"
            np.savez(path, **data)
            x, t, mask = exact(path, "cpu")
            self.assertEqual(len(x), 39)
            targets = (mask[:, None] & (1 << torch.arange(27))) != 0
            net = Opening(32, 1).eval()
            with torch.inference_mode():
                outputs = net(x, torch.zeros_like(t))
                self.assertTrue(torch.isfinite(objective(outputs, t, targets)))
        x, t, mask = Walks(c, "cpu").draw(6)
        self.assertEqual(len(project(x.numpy())), 60)
        self.assertEqual((int(t.min()), int(t.max())), (7, 16))
        self.assertTrue(torch.all(mask != 0))
        decisions = np.array([[18, 19, 0, 25, 4, 27]], np.uint8)
        x, t, mask = trajectory(c, decisions, "cpu")
        self.assertEqual(t.tolist(), [3, 2, 1])
        self.assertEqual(mask.tolist(), [1 << 19, 1, 1 << 25])
        for state, i in zip(x.numpy(), [1, 2, 3]):
            for m in decisions[0, i:-1]:
                state = state[c.perm[m]]
            np.testing.assert_array_equal(state, SOLVED)
        for a in [[27, 1], [1], [28], [18]]:
            with self.assertRaises(ValueError):
                trajectory(c, np.array([a], np.uint8), "cpu")

    def test_witness(self):
        c = self.cube
        state = c.apply("U B R' Dw2")
        row = {
            "case": 1,
            "optimal": "1",
            "root": "".join("URFDLB"[i] for i in state),
            "lower": 1,
            "moves": 1,
            "before": 2,
            "word": "Dw2",
        }
        paths = shortest(c, [row])
        self.assertEqual(paths.shape, (24, 1))
        self.assertTrue(np.all(np.isin(paths, [19, 22, 25])))
        for bad in (
            {"word": "Lw2"},
            {"optimal": "0"},
            {"word": "Dw"},
            {"lower": 0},
        ):
            with self.assertRaises(ValueError):
                shortest(c, [dict(row, **bad)])

    def test_reduction_checks(self):
        c = self.cube
        ok = c.apply("R' F L2 U' B D2")[c.frames]
        ids, _ = convert(c, ok)
        self.assertEqual(len(ids), 24)
        swap, flip = SOLVED.copy(), SOLVED.copy()
        p = WINGS[[0, 12, 1, 13]]
        swap[p] = swap[p[[2, 3, 0, 1]]]
        flip[p[:2]] = flip[p[:2, ::-1]]
        bad = np.stack([swap, flip, c.apply("Uw"), c.apply("Rw2")])
        self.assertEqual(len(convert(c, bad)[0]), 0)

    def test_selection_preserves_the_actual_shortest_word(self):
        row = {
            "native": 3,
            "native_word": "R R R",
            "split": None,
            "split_word": None,
            "hybrid": 1,
            "hybrid_word": "R'",
            "hybrid_exact": 1,
            "hybrid_exact_word": "R'",
        }
        data = combine([row])
        self.assertEqual(row["all_four_word"], "R'")
        self.assertEqual(row["three_source"], "hybrid")
        self.assertEqual(data["all_four"]["vs_native"]["saved"], 2)
        self.assertEqual(data["native_split"]["mean"], 3)

    def test_downstream_costs(self):
        state = self.cube.apply("R Uw2")
        ref = {
            "case": "1",
            "q": "5",
            "before": "3",
            "moves": "1",
            "word": "Uw2",
            "root": "".join("URFDLB"[i] for i in state),
        }
        costs = {
            "case": "1",
            "q": "5",
            "before": "3",
            "after": "1",
            "old_middle": "U U' Uw2",
            "old_finish": "R'",
            "new_finish": "R'",
            "old_total": "9",
            "new_total": "7",
        }
        self.assertEqual(finish_costs(self.cube, [ref], [costs])["saved"], 2)
        with self.assertRaises(ValueError):
            finish_costs(self.cube, [ref], [dict(costs, new_finish="U")])

    def test_audit(self):
        state = self.cube.apply("R Uw2")
        row = {"case": 1, "facelets": "".join("URFDLB"[i] for i in state), "native": 2}
        config = {"modes": ["split"], "through": 29}
        item = {
            "word": "Uw2 R'",
            "moves": 2,
            "seconds": 0.4,
            "depth": 27,
            "first": 1,
            "grouped": 5,
            "reductions": 3,
        }
        result = {"case": 1, "id": digest(state), "settings": config, "split": item}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "file.jsonl"

            def read_one():
                path.write_text(json.dumps(result) + "\n")
                rows = [row.copy()]
                audit(self.cube, rows, state[None], path, config, {"split": "split"})
                return summary(rows, ["split"], [("native", "split")])

            self.assertEqual(read_one()["split"]["parts"], [0, 1, 1])
            for key, bad in (
                ("word", "Uw2 U"),
                ("first", 2),
                ("moves", 3),
                ("seconds", -0.1),
            ):
                result["split"] = dict(item, **{key: bad})
                with self.assertRaises(ValueError):
                    read_one()
            result["split"] = dict(item, word=None, moves=None)
            self.assertEqual(read_one()["split"]["solved"], 0)
            result["id"] = "incorrect"
            with self.assertRaises(ValueError):
                read_one()

    def test_collect_and_finish(self):
        c = self.cube
        tracker = Collector("cpu")
        net = Opening(32, 1).eval()
        guide = MiddleGuide(net, net, split=True)
        pair = Paths(c, PairNet(c, 32, 1), tracker, "cpu")
        state = c.apply("R2 F Uw2")
        _, info = pair.solve(
            state,
            mode="late",
            width=40,
            limit=1,
            opening=guide,
            collect=tracker.collect,
        )
        self.assertEqual(info["depth"], 1)
        frame = c.start(state)[1]
        roots = Roots(c, state, frame, tracker.layers)
        self.assertEqual(roots.first, 1)
        self.assertEqual(roots.word(c, 0, [8, 4], False), "Uw2 F' R2")
        self.assertEqual(roots.word(c, 0, [4, 6], True), "Uw2 F' R2")
        with self.assertRaises(ValueError):
            roots.word(c, 0, [4], True)
        with self.assertRaises(ValueError):
            pair.solve(state, mode="paired", width=1, limit=1, collect=tracker.collect)
        for f in range(24):
            s = state[c.frames[f]]
            x, frame = c.start(s)
            self.assertTrue(np.array_equal(x, state))
            other = Roots(c, s, frame, tracker.layers * 2)
            self.assertEqual(len(other.rows), len(roots.rows))
            c.verify(s, other.word(c, 0, [8, 4], False))
