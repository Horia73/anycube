"""Exercise the timed coordinator without a CUDA runtime."""

import unittest
from multiprocessing import Pipe
from unittest.mock import patch

from cube import Cube
from cuda444.parallel import Solver
from test_cube import GEOMETRY


class ParallelTest(unittest.TestCase):
    def setUp(self):
        self.solver = Solver.__new__(Solver)
        self.solver.cube = Cube(GEOMETRY)
        self.solver.seq = 0
        self.solver.ports = {}
        self.workers = []
        for i in range(2):
            parent, child = Pipe()
            self.solver.ports[parent] = i
            self.workers.append(child)
            self.addCleanup(child.close)
            self.addCleanup(parent.close)

    def test_shortest_verified_word_and_single_start(self):
        a, b = self.workers
        a.send((1, "R R R", {"moves": 3}))
        b.send((1, "R'", {"moves": 1}))
        row = self.solver.solve("R")
        self.assertEqual(row["moves"], 1)
        self.assertEqual(row["solution"], "R'")
        self.assertEqual(row["workers"], [{"moves": 3}, {"moves": 1}])
        self.assertEqual(a.recv(), b.recv())

    def test_drop_late_answer(self):
        a, b = self.workers
        a.send((0, "", {}))
        a.send((1, "R'", {"moves": 1}))
        b.send((1, None, {}))
        self.assertEqual(self.solver.solve("R")["solution"], "R'")

    def test_verified_answer_before_worker_deadline(self):
        self.workers[0].send((1, "R'", None))
        with patch(
            "cuda444.parallel.time.perf_counter", side_effect=[0, 0.5, 3.8, 3.8]
        ):
            row = self.solver.solve("R")
        self.assertEqual(row["solution"], "R'")
        self.assertEqual(row["workers"], [None, None])

    def test_reject_bad_word(self):
        self.workers[0].send((1, "R", {}))
        with self.assertRaisesRegex(ValueError, "sticker replay"):
            self.solver.solve("R")

    def test_identity_and_no_answer(self):
        for port in self.workers:
            port.send((1, None, {}))
            port.send((2, "", {}))
        self.assertIsNone(self.solver.solve("R")["moves"])
        self.assertEqual(self.solver.solve("")["moves"], 0)

    def test_seed_validation_and_late_dispatch(self):
        self.solver.late_ready = True
        with self.assertRaises(ValueError):
            self.solver.solve("R", 10, "U")
        with self.assertRaises(ValueError):
            self.solver.solve("R", float("inf"))
        for port in self.workers:
            self.assertFalse(port.poll())
        tag = self.solver.seq + 1
        self.workers[0].send((tag, None, {}))
        self.workers[1].send((tag, "R'", {}))
        row = self.solver.solve("R", 10, "R R R")
        self.assertEqual(row["moves"], 1)
        for port in self.workers:
            self.assertEqual(port.recv()[2:], ("R", 10, "R R R"))

    def test_seed_survives_timeout(self):
        self.solver.late_ready = True
        with patch("cuda444.parallel.time.perf_counter", side_effect=[0, 11, 11]):
            row = self.solver.solve("R", 10, "R'")
        self.assertEqual(row["solution"], "R'")
        self.assertEqual(row["workers"], [None, None])

    def test_no_seed_in_fast_mode(self):
        with self.assertRaises(ValueError):
            self.solver.solve("R", incumbent="R'")
        self.solver.late_ready = False
        with self.assertRaises(ValueError):
            self.solver.solve("R", 9)

    def test_explicit_quarter_turn(self):
        self.solver.late_ready = True
        for port in self.workers:
            port.send((1, "R'", {}))
        row = self.solver.solve("R", 10, "R R R", quarter=25)
        self.assertEqual(row["moves"], 1)
        for port in self.workers:
            self.assertEqual(port.recv()[2:], ("R", 10, "R R R", 25))
        for seconds, quarter in [(None, 18), (10, 13), (10, 26)]:
            with self.assertRaises(ValueError):
                self.solver.solve("R", seconds, quarter=quarter)

    def test_long_pairing_needs_sixteen(self):
        self.solver.late_ready = True
        for seconds, quarter in [(None, 16), (10, 17)]:
            with self.assertRaises(ValueError):
                self.solver.solve("R", seconds, quarter=quarter, pair29=True)
        for port in self.workers:
            port.send((1, "R'", {}))
        self.solver.solve("R", 10, "R R R", pair29=True)
        for port in self.workers:
            self.assertEqual(port.recv()[2:], ("R", 10, "R R R", 16, True))

    def test_short_reduction_continuation(self):
        self.solver.late_ready = True
        for i, quarter in enumerate((15, 14), 1):
            for port in self.workers:
                port.send((i, "R'", {}))
            self.solver.solve("R", 10, "R R R", quarter=quarter)
            for port in self.workers:
                self.assertEqual(port.recv()[2:], ("R", 10, "R R R", quarter))

    def test_isolated_thirty_move_layer(self):
        self.solver.late_ready = True
        for seconds, quarter, add in [
            (None, 16, False),
            (10, 17, False),
            (10, 16, True),
        ]:
            with self.assertRaises(ValueError):
                self.solver.solve(
                    "R", seconds, quarter=quarter, pair29=add, only30=True
                )
        for port in self.workers:
            port.send((1, "R'", {}))
        self.solver.solve("R", 10, "R R R", only30=True)
        for port in self.workers:
            self.assertEqual(port.recv()[2:], ("R", 10, "R R R", 16, False, True))
