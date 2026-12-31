"""CPU inference, replay and ranking tests. All optimization runs on CUDA only."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cost_data import probe, read, replay
from cost_inject import cuts
from cost_model import CostNet, features, objective, risk
from cost_pool import sample
from cost_rare import condition
from cost_report import distinct, orderings
from cost_transfer import expectation, sources, strong_sources, summary
from cost_walk import walks
from cube import SOLVED, Cube
from test_cube import GEOMETRY

BENCH = Path(__file__).resolve().parents[2] / "bench"


class CostTest(unittest.TestCase):
    cube: Cube

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cube = Cube(GEOMETRY)

    def test_sample(self):
        def draw(values, n):
            return sample(np.asarray(values), n, np.random.default_rng(128))

        self.assertEqual(draw([4, 3], 4).tolist(), [0, 1])
        lengths = [23, 23, 21, 24, 24, 22]
        ids = draw(lengths, 4)
        self.assertTrue({2, 5}.issubset(ids.tolist()))
        self.assertEqual(len(set(ids)), 4)
        np.testing.assert_array_equal(draw(lengths, 4), ids)
        self.assertRaises(ValueError, draw, [28], 1)

    def test_physical_positions(self):
        c = self.cube
        state = c.apply("F Rw")
        end = "".join("URFDLB"[x] for x in c.apply("F"))
        replay(c, state, end, "Rw'", "F'")
        with self.assertRaises(ValueError):
            replay(c, state, end, "Rw'", "R'")
        with self.assertRaises(ValueError):
            replay(c, SOLVED, end, "", "")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "raw"
            for raw in (bytes(287), bytes(288) + b"0"):
                file.write_bytes(raw)
                with self.assertRaises(ValueError):
                    list(read(file))

    def test_deduplicate_and_rank(self):
        g = np.array([0, 0, 1, 1, 1])
        key = np.array([[3], [3], [3], [1], [2]])
        paid = np.array([25, 24, 23, 23, 24])
        keep = distinct(g, key, paid)
        self.assertEqual(keep.tolist(), [1, 2, 3, 4])
        scores = {"prefix": paid[keep]}
        order = list(orderings(g[keep], scores))
        self.assertEqual(order[1][1]["prefix"].tolist(), [1, 2, 3])
        rows = summary(np.array([41, 39]), g[keep], np.array([41, 42, 38, 39]), scores)
        self.assertEqual([r["best"] for r in rows], [41, 38])
        self.assertEqual(rows[1]["prefix_1"], 42)
        self.assertEqual(rows[1]["prefix_4"], 38)

    @torch.inference_mode()
    def test_features_and_exits(self):
        z, lengths = walks(self.cube, size=6)
        self.assertTrue(((lengths >= 7) & (lengths <= 17)).all())
        np.testing.assert_array_equal(z, walks(self.cube, size=6)[0])
        x = np.full((6, 6, 8, 6), 255, np.uint8)
        x[:, :, 0, :] = [9, 11, 8, 11, 0, 11]
        x[:, :, 1, :] = [8, 9, 9, 9, 1, 8]
        self.assertEqual(probe(x).tolist(), [17] * 6)
        features1 = features(torch.from_numpy(x))
        self.assertTrue((features1[:, :, 32:] == 0).all())
        self.assertTrue((features1[:, :, 0] == -0.5).all())
        with self.assertRaises(ValueError):
            features(torch.ones((6, 6, 8, 6)))
        torch.manual_seed(7)
        for low in (0, 12):
            net = CostNet(64, 2, low).eval()
            data = features1 if low else condition(features1, torch.full((6,), 19.0))
            early = net(data, torch.from_numpy(z), early=True)
            a, b = net(data, torch.from_numpy(z))
            torch.testing.assert_close(a, early[0])
            self.assertEqual(tuple(b.shape), (6, 25 - low))
            p = torch.tensor([20, 22, 23, 23, 21, 200])
            y = torch.tensor([12, 21, 17, 13, 9, 7])
            self.assertTrue(torch.isfinite(objective(a, p, y, 2, 4)))
            torch.testing.assert_close(risk(b, p + 2), risk(b, p) + 2)
            p[4:] += 5
            first = objective(a, p, y, 2, 4)
            p[4:] += 10
            torch.testing.assert_close(first, objective(a, p, y, 2, 4))

    def test_rare_tail_scores(self):
        z = torch.full((2, 25), -80.0)
        z[:, 19] = 0
        z[0, 0] = -10
        p = torch.tensor([23, 23])
        self.assertLess(float(risk(z, p)[0]), float(risk(z, p)[1]) - 5)
        self.assertTrue(((expectation(z, p) - 42).abs() < 0.001).all())

    def test_injected_pairs(self):
        def read_table(suffix):
            with (BENCH / f"direct444-cost-inject{suffix}.tsv").open() as f:
                return list(csv.DictReader(f, delimiter="\t"))

        for base, new in zip(read_table(""), read_table("-rare"), strict=True):
            for key in base.keys() & new.keys():
                self.assertEqual(base[key], new[key])
            for key in ("mean_wide2", "mean_prior4"):
                self.assertTrue(1 <= int(new[key]) <= int(new["count"]) + 1)

    def test_verified_cost_panel(self):
        with (BENCH / "direct444-ranked.tsv").open() as f:
            cases = list(csv.DictReader(f, delimiter="\t"))
        known = list(cuts(self.cube, BENCH / "direct444-reopen.tsv"))
        self.assertEqual(len(cases), len(known))
        roots = [self.cube.apply(r["scramble"]) for r in cases]
        for x, r, (s, _, _) in zip(roots, cases, known, strict=True):
            self.cube.verify(x, r["normal_word"])
            self.assertEqual(s, "".join("URFDLB"[v] for v in x))
        counts: dict[tuple[str, str, str], set[int]] = {}
        with (BENCH / "direct444-cost.tsv").open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                i = int(r["case"]) - 1
                self.cube.verify(roots[i], r["solution"])
                self.assertEqual(int(r["normal"]), int(cases[i]["normal_moves"]))
                length = len(r["solution"].split())
                self.assertEqual(length, int(r["proposed"]))
                self.assertEqual(int(r["kept"]), min(length, int(r["normal"])))
                if r["method"] == "oracle":
                    self.assertEqual(r["limit"], "all")
                else:
                    self.assertLessEqual(int(r["spent"]), int(r["limit"]))
                key = (r["method"], r["depth"], r["limit"])
                self.assertNotIn(i, counts.setdefault(key, set()))
                counts[key].add(i)
        self.assertIn(("desktop", "12", "64"), counts)
        self.assertTrue(all(len(x) == len(roots) for x in counts.values()))

    def test_strong_sample(self):
        rows, paths = strong_sources(BENCH)
        self.assertEqual(len(rows), 128)
        self.assertEqual(sum(map(len, paths)), 406)
        for (root, word, n), group in zip(rows, paths, strict=True):
            self.assertEqual(len(word.split()), n)
            self.assertEqual(len(group), len(set(group)))
            self.assertTrue(all("w" in s.split()[-1] for s in group))
        with (
            (BENCH / "direct444-cost-strong-initial.tsv").open() as f,
            (BENCH / "direct444-cost-strong.tsv").open() as g,
        ):
            base = list(csv.DictReader(f, delimiter="\t"))
            extra = list(csv.DictReader(g, delimiter="\t"))
        for (_, _, n), a, b in zip(rows, base, extra, strict=True):
            self.assertEqual(n, int(a["normal"]))
            for key in a.keys() & b.keys():
                self.assertEqual(a[key], b[key])
            for key in ("mean_prior2", "mean_prior4", "large2", "small2"):
                row = b if "mean" in key else a
                lengths = [int(row[f"{key}_{k}"]) for k in (1, 2, 4, 8)]
                self.assertEqual(lengths, sorted(lengths, reverse=True))
                self.assertEqual(lengths[-1], int(row["best"]))

    def test_transfer(self):
        rows, paths = sources(BENCH)
        self.assertEqual(len(rows), 1000)
        self.assertEqual(sum(map(len, paths)), 10209)
        for end in ("transfer", "n", "transfer-rare", "n-rare"):
            with (BENCH / f"direct444-cost-{end}.tsv").open() as f:
                results = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual(len(results), 1000 if end.startswith("transfer") else 76)
            for r in results:
                for key in r:
                    if key.endswith("_1"):
                        method = key[:-2]
                        a = [int(r[method + "_" + n]) for n in ("1", "4", "8")]
                        self.assertTrue(a[0] >= a[1] >= a[2] >= int(r["best"]))


if __name__ == "__main__":
    unittest.main()
