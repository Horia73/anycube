"""Cross-check G moves, restored physical paths and multi-stage injection."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_bridge import Bridge
from five_relay import Relay
from five_search import Index
from five_stages import G, Stage
from n_geometry import Geometry
from six_joint_finish import AllEdges, OpenEnd, prepare, restore
from six_recycle import seeds, sources
from six_rewrite import panel


class JointFinishTest(unittest.TestCase):
    g: Geometry
    five: Five
    table: AllEdges
    data: list

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = Geometry(6)
        g = Geometry(5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "geometry.json"
            path.write_text(
                json.dumps(
                    {
                        "names": g.names,
                        "moves": g.perm.tolist(),
                        "frames": g.frames.tolist(),
                    }
                )
            )
            cls.five = Five(path)
        cls.table = AllEdges(cls.five, "cpu", 3)
        cls.data = panel(Path(__file__).resolve().parents[2] / "bench")

    def test_exact_three(self):
        # Exhaustive, independent, without any commuting or inverse pruning.
        table = self.table
        layer = torch.tensor(HOME[None])
        best: dict[int, int] = {}
        moves = torch.tensor(self.five.perm[G]).long()
        for d in range(4):
            for key in table.coordinates(layer).tolist():
                best.setdefault(key, d)
            if d < 3:
                layer = layer[:, moves].reshape(-1, 150)
        stored: dict[int, int] = {}
        for key, code in zip(table.keys.tolist(), table.codes.tolist(), strict=True):
            stored.setdefault(key, (code.bit_length() + 4) // 5)
        self.assertEqual(stored, best)

    def test_all_twelve_pairs_and_unrelated_3x3_goals(self):
        rng = np.random.default_rng(9528)
        f = self.five
        home = f.apply("F U D2 R B R2 F")
        words = [f.word(seq) for seq in rng.choice(G, (512, 3))]
        x, y = (
            torch.tensor(np.stack([f.apply(w, h) for w in words])) for h in (HOME, home)
        )
        self.assertTrue(
            torch.equal(self.table.coordinates(x), self.table.coordinates(y))
        )
        mask, hit, code = self.table.probe(y)
        self.assertTrue(mask.all())
        state, turns = self.table.replay(y[hit], code, Index(f, "cpu", radius=0))
        self.assertTrue(Stage(f, "e", 16, 1).done(state, hit).all())
        self.assertTrue(((turns == 36) | torch.isin(turns, torch.tensor(G))).all())
        self.assertTrue((turns == 19).any())

    def test_real_cases_lift_back_to_original_hold(self):
        for row in self.data:
            x = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
            starts = list(prepare(self.g, x, row["word"], 4))
            self.assertTrue(starts)
            for _, prefix, colors in (starts[0], starts[-1]):
                suffix = np.array(
                    [self.g.names.index(t) for t in row["word"].split()[len(prefix) :]]
                )
                rot = (
                    18 * (suffix // 18)
                    + 3 * colors.argsort()[suffix // 3 % 6]
                    + suffix % 3
                )
                word = restore(self.g, prefix, colors, rot)
                self.g.verify(x, word)

    def test_recycle_only_eligible_entries(self):
        f = self.five
        row = self.data[0]
        x = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
        starts = list(seeds(self.g, f, x, [row["word"]] * 2))
        self.assertEqual(sum(r[2] for r in starts), 1)
        index = Index(f, "cpu", radius=0)
        s = Bridge(f, "s", 16, 1)
        p = Stage(f, "p", 16, 1)
        relay = Relay(index, {"s": s, "p": p}, None)
        incoming, base = sources(relay, starts)
        self.assertEqual(set(incoming), set("spe"))
        for k, (y, sign, paths, cost) in incoming.items():
            ready = s.done(y, sign)
            self.assertTrue((ready == (k != "s")).all())
            if k != "s":
                self.assertTrue((p.done(y, sign) == (k == "e")).all())
            for path, paid in zip(paths, cost, strict=True):
                i = int(path[-3]) * 256 + int(path[-2])
                self.assertEqual(len(starts[i][1]), base + int(paid))
        with self.assertRaises(ValueError):
            list(seeds(self.g, f, x, ["U"]))
        net = Stage(f, "e", 16, 1).eval()
        r = OpenEnd(relay, net, radius=1)
        self.assertEqual(r.choices.tolist(), list(G))


if __name__ == "__main__":
    unittest.main()
