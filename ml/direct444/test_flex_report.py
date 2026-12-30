"""Refuse invalid or mismatched pilot runs before computing paired differences."""

import hashlib
import unittest

import numpy as np
from cube import Cube
from flex_report import combine, compare, rust_rows, summary, verify
from test_cube import GEOMETRY


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)
        cls.state = cls.cube.apply("Fw D Rw2")
        cls.fingerprint = hashlib.sha256(cls.state.tobytes()).hexdigest()
        cls.item = {
            "moves": 3,
            "solution": "Rw2 D' Fw'",
            "quarter": 3,
            "seconds": 2.5,
            "ranked": 81,
            "late": 14,
            "roots": 300,
            "parts": [1],
        }

    def test_paired_statistics(self):
        cost = compare([40, 41, 38], [39, 41, 39])
        self.assertEqual(cost["saved"], 0)
        self.assertEqual((cost["wins"], cost["ties"], cost["losses"]), (1, 1, 1))
        self.assertEqual(compare([40] * 3, [39] * 3)["ci95"], [1, 1])
        with self.assertRaises(ValueError):
            compare([40], [])

    def test_replay_and_checks(self):
        inputs = [
            {
                "case": 1,
                "facelets": "".join("URFDLB"[v] for v in self.state),
                "solution": self.item["solution"],
                "moves": 3,
            }
        ]
        a = {1: {"id": self.fingerprint, "seed": self.item, "reference": self.item}}
        b = {1: {"id": self.fingerprint, "guided": self.item, "control": self.item}}
        result = list(combine(self.cube, inputs, a, b))
        self.assertEqual(summary(result)["reference_to_guided"]["ties"], 1)
        replay = list(rust_rows(self.cube, result))
        self.assertEqual(len(replay), 5)
        for word in replay:
            scramble, solution = word.split("\t")
            self.cube.verify(self.cube.apply(scramble), solution)
        for change in (
            {"solution": "R R Fw'"},
            {"quarter": 0},
            {"moves": 2},
            {"seconds": np.nan},
        ):
            with self.assertRaises(ValueError):
                verify(self.cube, self.state, {**self.item, **change})
        b[1]["id"] = "other"
        with self.assertRaises(ValueError):
            list(combine(self.cube, inputs, a, b))

    def test_no_inflation_on_miss(self):
        r = {"native": 38}
        for name in ("seed", "reference", "control", "guided"):
            r[name] = None
            r[name + "_seconds"] = 3.2
        report = summary([r])
        self.assertNotIn("mean", report["guided"])
        self.assertNotIn("reference_to_guided", report)
        self.assertEqual(report["guided"]["missing"], 1)
