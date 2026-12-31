import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from five_bridge import OPEN
from five_stages import E, G
from n_geometry import Geometry
from n_model import ACTIONS
from six_improve import mixed
from six_replay import extract, source, winners
from six_select import STUDENTS, configuration


class ReplayTest(unittest.TestCase):
    def test_extract_from_arbitrary_holds(self):
        rng = np.random.default_rng(411)
        for n in (5, 6):
            g = Geometry(n)
            legal = [OPEN, G, E] if n == 5 else [ACTIONS["u"], ACTIONS["q"]]
            for rot in g.colors:
                ids = np.concatenate(
                    [
                        rng.choice(a, 15)
                        for a in [
                            range(len(g.perm)),
                            *legal,
                            range(18 if n == 5 else 36),
                        ]
                    ]
                )
                x = g.apply(g.word(ids[::-1] // 3 * 3 + 2 - ids[::-1] % 3))
                _, bounds, states, seq = extract(g, rot[x], g.word(ids))
                self.assertEqual(len(bounds), len(legal) + 1)
                self.assertTrue(np.all(np.diff(bounds) >= 0))
                for j, a in enumerate(legal):
                    self.assertTrue(np.isin(seq[bounds[j] : bounds[j + 1]], a).all())
                np.testing.assert_array_equal(
                    np.take_along_axis(states, g.perm[seq], axis=1),
                    np.vstack([states[1:], g.home]),
                )

    def test_only_best_legal_answers(self):
        g = Geometry(5)
        x = g.apply("R")
        rows = [(x, "R'"), (x, "R R R"), (x, "R'")]
        self.assertEqual([(w, d) for _, w, d in winners(g, rows)], [("R'", 2)])
        with self.assertRaises(ValueError):
            list(winners(g, rows + [(x, "U")]))

    def test_sources(self):
        g = Geometry(6)
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.npy", Path(td) / "b.jsonl"
            x = g.apply("3Uw")
            np.save(a, x[None])
            row = {
                "case": 0,
                "id": hashlib.sha256(x.tobytes()).hexdigest(),
                "moves": 1,
                "word": "3Uw'",
                "config": {
                    "size": 6,
                    "sha": hashlib.sha256(a.read_bytes()).hexdigest(),
                },
            }
            b.write_text(json.dumps(row))
            self.assertEqual(next(source(g, a, [b]))[1], "3Uw'")
            for edit in ({"case": 1}, {"id": "lie"}, {"moves": 2}, {"failed": "t"}):
                b.write_text(json.dumps(dict(row, **edit)))
                with self.assertRaises(ValueError):
                    list(source(g, a, [b]))
            b.write_text("")
            with self.assertRaises(ValueError):
                list(source(g, a, [b]))

    def test_mix(self):
        def fake(keys, count):
            return {
                k + "_" + s: np.ones(
                    (count, 216) if s == "x" else count,
                    dtype={"x": np.uint8, "w": np.float32}.get(s, np.int64),
                )
                for k in keys
                for s in "xytw"
            }

        d = mixed(6, fake("ut", 5), [fake("u", 30), fake("t", 45)])
        self.assertEqual(len(d["u_x"]), 40)
        self.assertEqual(len(d["t_y"]), 60)
        with self.assertRaises(ValueError):
            mixed(6, fake("ut", 5), [fake("u", 30)])

    def test_checkpoint_identity(self):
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
                "adapted5.npz",
                "adapted6.npz",
                "x",
            ]:
                (p / k).write_bytes(k.encode())
            for n in [5, 6]:
                for mode, (parent, keys, blend) in STUDENTS[n].items():
                    cfg = configuration(p, n, p / "x", mode, 1024, 64, "cuda")
                    base = configuration(p, n, p / "x", parent, 1024, 64, "cuda")
                    self.assertEqual(cfg["keys"], keys)
                    self.assertEqual(cfg["blend"], blend)
                    self.assertEqual(
                        cfg["models"].keys() - base["models"].keys(),
                        {f"adapted{n}.npz"},
                    )


if __name__ == "__main__":
    unittest.main()
