"""Fresh search timing, fallback and streamed completion on CPU stubs."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from branches import fresh, search


class SingleSweep(unittest.TestCase):
    def setUp(self):
        self.engine = SimpleNamespace(stage=Mock(), twin=Mock(), improve=Mock())
        self.gate = Mock(counts=[[0, 0], [0, 0], [0, 0]])
        self.t = 0.0

    def clock(self):
        self.t += 0.001
        return self.t

    def test_streamed_success_and_strict_improvement(self):
        def collect(*args, **kwargs):
            if kwargs["through"] == 28:
                return {28: ([1], [1])}
            self.assertTrue(kwargs["compact"])
            self.assertEqual(kwargs["cutoff"], 2)
            kwargs["scan_long"]([0, 1], [1, 2], args[2])
            return {26: ([1], [1])}

        self.engine.twin.collect.side_effect = collect

        def improve(s, groups, old, target, deadline):
            if old is None:
                self.assertEqual(target, 39)
                return "F " * 39
            if 29 in groups:
                self.assertEqual(target, 38)
                return "R " * 38
            if 26 in groups:
                self.assertEqual(target, 37)
                return "U " * 37
            return old

        self.engine.improve.side_effect = improve
        with patch("cuda444.late.late_partitions", return_value=[71]):
            word, elapsed, stats = fresh(
                self.engine, None, self.gate, True, 8, self.clock
            )
        self.assertEqual(len(word.split()), 37)
        self.assertEqual(stats["early"]["parts"], list(range(27)))
        self.assertEqual(stats["early_word"], "F " * 39)
        self.assertEqual(stats["streamed"], 2)
        self.assertEqual(stats["parts"], [71])
        self.assertEqual(stats["changes"], [[71, 29, 38], [71, 26, 37]])
        self.assertGreater(elapsed, stats["early_seconds"])
        self.assertEqual(self.gate.reset.call_count, 2)

    def test_empty_and_invalid_budget(self):
        self.engine.twin.collect.return_value = {}
        word, elapsed, stats = fresh(
            self.engine, None, self.gate, True, 0.05, self.clock
        )
        self.assertIsNone(word)
        self.assertFalse(stats["parts"])
        self.assertLess(elapsed, 0.05)
        for t in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fresh(self.engine, None, self.gate, True, t, self.clock)

    def test_rescue_is_bounded_and_only_runs_without_incumbent(self):
        blank = {"used": [], "solution": None, "seconds": 0}
        self.engine.twin.collect.return_value = {26: (range(100000), range(100000))}

        def improve(s, groups, old, target, end):
            if target == 40:
                self.assertIsNone(old)
                self.assertEqual(len(groups[26][0]), 1024)
                self.assertLessEqual(end - self.t, 0.0451)
                return "R " * 40
            return old

        self.engine.improve.side_effect = improve
        word, _, stats = search(
            self.engine, None, blank, self.gate, True, 8, 4, 28, self.clock, rescue=True
        )
        self.assertEqual(len(word.split()), 40)
        self.assertEqual(stats["changes"], [[0, 26, 40]])
        self.assertEqual(self.engine.improve.call_count, 28)


class AuditTest(unittest.TestCase):
    def test_digest_and_coverage(self):
        import hashlib

        from cube import Cube
        from fresh_report import add_fresh, report_fresh
        from test_cube import GEOMETRY

        cube = Cube(GEOMETRY)
        state = cube.apply("U")
        row = {"case": 1, "facelets": "".join("URFDLB"[v] for v in state)}
        row.update(
            dict.fromkeys(["native", "reference", "control", "location", "shape"], 2)
        )
        one = {
            "id": hashlib.sha256(state.tobytes()).hexdigest(),
            "settings": {},
            "moves": 1,
            "solution": "U'",
            "seconds": 4.3,
            "quarter": 0,
            "early_word": None,
            "early_seconds": 4.0,
            "early": {"parts": [0, 1]},
            "parts": [71],
            "streamed": 5,
        }
        add_fresh(cube, [row], {1: one})
        stats = report_fresh([row])
        self.assertIsNone(stats["early"]["mean"])
        self.assertEqual(stats["single"]["mean"], 1)
        self.assertNotIn("early_to_single", stats)
        self.assertEqual(stats["location_to_single"]["saved"], 1)
        for override in [
            {"id": "wrong"},
            {"parts": [71, 71]},
            {"early": {"parts": [0, 0]}},
            {"early_seconds": 4.5},
            {"early_word": "U"},
            {"early_word": "U'", "solution": None, "moves": None, "quarter": None},
        ]:
            with self.assertRaises(ValueError):
                add_fresh(cube, [row.copy()], {1: {**one, **override}})
