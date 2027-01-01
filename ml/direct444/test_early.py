"""Data integrity, held-out replay and inference. These tests never train a model."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from early_report import audit, paired, validation
from early_train import labels, load, network, write_model


class Examples(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = self.root / "rows.bin"
        self.data = np.zeros((16, 68), dtype="<u2")
        self.data[:, 0] = np.repeat([0, 1], 8)
        self.data[:, 4] = [12, 13] * 8
        self.data[:, 2] = np.tile(np.arange(8), 2)
        self.data.tofile(self.rows)

    def test_counts_and_validation_quotas(self):
        case, features, count, near = load(self.rows)
        self.assertEqual(features.shape, (16, 64))
        self.assertEqual(int(case.sum()), 8)
        np.testing.assert_array_equal(labels(count, near)[7], [1, 7 / 16, 0])
        np.testing.assert_array_equal(
            labels(np.array([128]), np.array([9]))[0], [1, 1, 1]
        )
        logits = self.root / "scores.bin"
        pred = np.zeros((16, 3), dtype="<f4")
        pred[:, 1] = count
        pred.tofile(logits)
        val = validation(self.rows, logits, 1)
        self.assertEqual(val["12"]["tables"], [1, 0, 0, 0])
        self.assertEqual(val["12"]["early"], [1, 1, 6, 0])
        self.assertEqual(val["13"]["early"], [1, 1, 7, 0])
        bad = self.root / "bad.npy"
        np.save(bad, pred[8:] + 1)
        with self.assertRaises(ValueError):
            validation(self.rows, logits, 1, bad)

    def test_reject_broken_labelling(self):
        for col, x in [(0, 3), (2, 129), (3, 1), (4, 14)]:
            v = self.data.copy()
            v[0, col] = x
            v.tofile(self.rows)
            with self.assertRaises(ValueError):
                load(self.rows)
        self.rows.write_bytes(b"X")
        with self.assertRaises(ValueError):
            load(self.rows)

    def test_inference_layout(self):
        net = network().eval()
        dst = self.root / "net"
        write_model(dst, net, torch.zeros(64), torch.ones(64))
        data = dst.read_bytes()
        self.assertEqual(data[:4], b"ACR1")
        self.assertEqual(len(data), 25872)
        a = np.frombuffer(data[4:], dtype="<f4")
        seed = np.arange(64, dtype=np.float32) / 32
        x = (seed - a[:64]) * a[64:128]
        a = a[128:]
        for w in [64, 32, 3]:
            n = w * len(x)
            x = a[:n].reshape(w, -1) @ x + a[n : n + w]
            if w != 3:
                x = np.maximum(x, 0)
            a = a[n + w :]
        self.assertEqual(a.size, 0)
        with torch.inference_mode():
            np.testing.assert_allclose(
                x, net(torch.from_numpy(seed)).numpy(), atol=1e-6
            )


class Replay(unittest.TestCase):
    def setUp(self):
        self.cube = Cube(Path(os.getenv("GEOMETRY", "target/direct444/geometry.json")))
        self.methods = ["normal", "plain"]
        self.rows = [
            {
                "case": str(case),
                "method": arm,
                "ms": "3000",
                "stage": "0",
                "cut": "1",
                "moves": "2",
                "scramble": scramble,
                "solution": word,
            }
            for case, scramble, word in [(1, "U F", "F' U'"), (2, "Rw D", "D' Rw'")]
            for arm in self.methods
        ]

    def test_matched_comparison(self):
        self.rows[0]["ms"] = "5500"
        result = audit(self.cube, self.rows, self.methods, 1, length=2)
        self.assertEqual(result["methods"]["normal"]["maximum_ms"], 3000)
        self.assertEqual(result["savings"]["normal"]["sign_p"], 1)
        self.assertEqual(paired([1, 1, 0, 1, 1, 1])["sign_p"], 0.0625)

    def test_index_comparison_charges_full_time(self):
        rows = [
            {**r, "method": "normal_ix", "ms": "1500"} if r["method"] == "plain" else r
            for r in self.rows
        ]
        result = audit(self.cube, rows, ["normal", "normal_ix"], 1, length=2)
        ix = result["index"]["normal_ix"]
        self.assertEqual(ix["same_word"], 1)
        self.assertEqual(ix["same_length"], 1)
        self.assertEqual(ix["ms_saved"]["mean"], 1500)
        self.assertEqual(ix["time_ratio"], 0.5)

    def test_reject_partial_repeated_or_mixed_runs(self):
        for bad in [
            self.rows[:-1],
            self.rows + [self.rows[-1]],
            self.rows[:-1] + [self.rows[0]],
        ]:
            with self.assertRaises(ValueError):
                audit(self.cube, bad, self.methods, 1, length=2)
        with self.assertRaises(ValueError):
            audit(self.cube, self.rows, self.methods, 1, exclude=["Rw D"], length=2)
        for key, x in [
            ("moves", "1"),
            ("scramble", "F U"),
            ("solution", "R R"),
            ("ms", "nan"),
        ]:
            bad = [*self.rows[:-1], {**self.rows[-1], key: x}]
            with self.assertRaises(ValueError):
                audit(self.cube, bad, self.methods, 1, length=2)


if __name__ == "__main__":
    unittest.main()
