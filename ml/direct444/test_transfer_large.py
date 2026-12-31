import csv
import io
import unittest
from contextlib import redirect_stdout

from transfer_large import before_last_five, costs, inputs, jobs, replay


class LargeCubeReplay(unittest.TestCase):
    def setUp(self):
        self.base = [["0", "[1, 2, 1]", "4", "5", "3Fw2 B Uw R'"]]
        self.pool = f"1\t1\t42\tD\n{'URFDLB' * 16}\t3\t3Fw2 B\n"

    def test_generic_boundary(self):
        self.assertEqual(before_last_five("F 3Uw2 B' 10Rw Fw2 L"), "F 3Uw2 B' 10Rw")
        self.assertEqual(before_last_five("D Lw' F2"), "")
        output = io.StringIO()
        with redirect_stdout(output):
            inputs(self.base, ["D\n"])
        self.assertEqual(output.getvalue(), "D\t3Fw2\n")

    def test_rejects_mismatches(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            inputs(self.base, [])
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            jobs(self.base, io.StringIO(self.pool.replace("1\t1\t", "1\t2\t")))

    def test_empty_and_improved_bounded_results_round_trip(self):
        for hit in ("-", "3Fw2 B U'"):
            output, verify = io.StringIO(), io.StringIO()
            quick = io.StringIO("1\t1\t42\n3Fw2 B D2 R\n")
            hits = io.StringIO(f"1\t1\t42\n{hit}\n")
            with redirect_stdout(output):
                costs(self.base, io.StringIO(self.pool), quick, hits, verify)
            rows = csv.DictReader(io.StringIO(output.getvalue()), delimiter="\t")
            report = [
                {
                    "case": 1,
                    "normal_word": self.base[0][4],
                    "normal": 4,
                    "scramble": "D",
                    "generated": 1,
                }
            ]
            check = io.StringIO()
            with redirect_stdout(check):
                replay(report, rows)
            self.assertEqual(check.getvalue(), verify.getvalue())


if __name__ == "__main__":
    unittest.main()
