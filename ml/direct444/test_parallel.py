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
