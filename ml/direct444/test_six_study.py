import tempfile
import unittest
from pathlib import Path

import numpy as np
from five_uniform import sample
from n_geometry import Geometry
from six_run import learned_plan
from six_select import MODES, configuration
from six_study import SETS, checked_inputs, overlaps, stitch


class StudyTests(unittest.TestCase):
    def test_splits(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "inputs"
            p.mkdir()
            g = Geometry(5)
            n, seed = SETS["blind"]
            roots = sample(g, n, seed + 5)
            f = p / "blind5.npy"
            np.save(f, roots)
            checked_inputs(p.parent, 5, "blind")
            np.save(f, roots[::-1])
            with self.assertRaises(ValueError):
                checked_inputs(p.parent, 5, "blind")
            overlaps(g, roots[:8], [roots[8:]])
            equivalent = g.colors[9][roots[1, g.frames[13]]].astype(np.uint8)
            with self.assertRaises(ValueError):
                overlaps(g, roots[:8], [equivalent[None]])
            with self.assertRaises(ValueError):
                overlaps(g, np.vstack((roots[:8], equivalent)), [])

    def test_interrupted_workers(self):
        cases = [
            {"case": i, "id": f"p{i}", "config": {"n": 5}, "moves": 30}
            for i in range(5)
        ]
        left = cases[:2]
        right = cases[:0:-1]
        revived = stitch(left, right, 5)
        self.assertEqual(revived, cases)
        # A shorter suffix from a duplicate run must never be selected.
        self.assertEqual(
            stitch(left, [dict(r, moves=20) for r in right], 5)[1]["moves"], 30
        )
        for a, b in [
            (left, right[:2]),
            (left[::-1], right),
            (left, [*right[:-1], dict(right[-1], id="changed")]),
            (left, [dict(r, config={}) for r in right]),
        ]:
            with self.assertRaises(ValueError):
                stitch(a, b, 5)

    def test_search_configs(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for k in [
                "geometry.json",
                "stages.npz",
                "outer.npz",
                "bridge-d.npz",
                "model6.npz",
                "joint6.npz",
                "axes6.npz",
                "model.npz",
                "x.npy",
            ]:
                (p / k).write_bytes(k.encode())
            for n in (5, 6):
                pair = learned_plan(n, "pair")
                self.assertEqual(learned_plan(n, "student"), pair[-1:])
                table = learned_plan(n, "student-table")
                self.assertEqual(table[0], pair[-1])
                self.assertIn(table[1][1], MODES[n])
                self.assertEqual(pair[0][2:], pair[1][2:])
                for k, mode, _, _ in pair:
                    name = "meet-dual-" + mode
                    self.assertIn(name, MODES[n])
                    config = configuration(
                        p, n, p / "x.npy", name, 8192, 128, "cuda", p / "model.npz"
                    )
                    self.assertEqual(config["mode"], name)
                    self.assertEqual(config["equators"], 2)
                    self.assertEqual(config["meet_radius"], 7)
                    self.assertEqual(
                        f"adapted{n}.npz" in config["models"], k == "student"
                    )


if __name__ == "__main__":
    unittest.main()
