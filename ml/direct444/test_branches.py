"""Check the deadline, handoff and early branch selection independently of CUDA."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from branches import order, search


class TimedTest(unittest.TestCase):
    def setUp(self):
        self.seed = {"seconds": 3.2, "solution": "U " * 40, "used": [0, 3, 5]}
        self.engine = SimpleNamespace(stage=Mock(), twin=Mock(), improve=Mock())
        self.gate = Mock(counts=[[100, 4], [50, 2], [1, 0]])
        self.engine.twin.collect.return_value = {25: ([1, 2], []), 27: ([3], [])}

    def run_case(self, deadline):
        t = 0

        def clock():
            nonlocal t
            t += 0.1
            return t

        return search(
            self.engine, None, self.seed, self.gate, True, deadline, 4, 28, clock
        )

    def test_decision_before_pairing(self):
        self.assertEqual(order(self.seed)[-3:], [0, 3, 5])
        self.assertEqual(sorted(order(self.seed)), list(range(27)))
        self.engine.improve.side_effect = lambda _, x, b, d, end: "F " * d
        best, elapsed, stats = self.run_case(4.0)
        self.assertEqual(len(best.split()), 37)
        self.assertEqual(stats["parts"], [1])
        self.assertEqual(stats["reductions"][25:28], [2, 0, 1])
        self.assertEqual(stats["changes"], [[1, 25, 38], [1, 27, 37]])
        self.assertGreaterEqual(elapsed, 3.2)
        self.gate.reset.assert_called_once_with(True)
        self.assertIs(self.engine.twin.collect.call_args.kwargs["selector"], self.gate)

    def test_empty_budget_keeps_first_pass(self):
        best, elapsed, stats = self.run_case(self.seed["seconds"])
        self.assertEqual(best, self.seed["solution"])
        self.assertEqual(stats["parts"], [])
        self.engine.stage.joint.assert_not_called()
        self.assertGreaterEqual(elapsed, self.seed["seconds"])

    def test_contract_violations(self):
        self.engine.improve.return_value = None
        with self.assertRaises(ValueError):
            self.run_case(8)
        with self.assertRaises(ValueError):
            self.run_case(3.1)
        with self.assertRaises(ValueError):
            order({"used": [27]})


class ReportingTest(unittest.TestCase):
    def test_trace_checks(self):
        import hashlib
        from pathlib import Path

        from branch_report import checked, results
        from cube import Cube
        from test_cube import GEOMETRY

        cube = Cube(Path(GEOMETRY))
        x = cube.apply("Fw")
        sample = {
            "case": 1,
            "facelets": "".join("URFDLB"[v] for v in x),
            "seed_seconds": "2",
        }
        ident = hashlib.sha256(x.tobytes()).hexdigest()
        for k in ("native", "seed", "control", "guided", "reference"):
            sample[k] = 1
            sample[k + "_word"] = "Fw'"
        answer = {"solution": "Fw'", "moves": 1, "quarter": 1, "seconds": 2.0}
        # A longer valid seed lets an equally long but disallowed candidate
        # pass the length check and reach the family check.
        seed = {**answer, "solution": "Fw'" + " U U'" * 8, "moves": 17}
        sample["seed"] = seed["moves"]
        sample["seed_word"] = seed["solution"]
        one = {
            **answer,
            "gates": [[14, 3]],
            "parts": [5],
            "reductions": [1],
            "stage": 0.1,
            "outer": 0.2,
            "matching": 0.4,
            "seconds": 2.7,
        }
        pair = {"settings": {}, "id": ident, "shape": one, "location": {**one}}
        seeds = {1: {"id": ident, "seed": seed}}
        rows = list(checked(cube, [sample], seeds, {1: pair}))
        self.assertEqual(results(rows)["location"]["seen"], 14)
        self.assertEqual(results(rows)["shape_to_location"]["saved"], 0)
        for change in (
            {"seconds": 1.99},
            {"gates": [[1, 2]]},
            {"parts": [5, 5]},
            {"solution": "Fw"},
            {"solution": "U U' " * 8 + "Fw'", "moves": 17, "quarter": 17},
            {"moves": 3},
        ):
            with self.assertRaises(ValueError):
                list(
                    checked(
                        cube,
                        [sample],
                        seeds,
                        {1: {**pair, "location": {**one, **change}}},
                    )
                )
