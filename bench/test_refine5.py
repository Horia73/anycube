import tempfile
import unittest
from pathlib import Path

from refine5 import COUNT, check_run, native_runs, originals


class RefineFive(unittest.TestCase):
    def test_paired_sources(self):
        rows = list(originals())
        self.assertEqual(len(rows), COUNT)
        self.assertTrue(all(len(scramble.split()) == 250 for _, scramble, _, _ in rows))
        self.assertEqual(len({scramble for _, scramble, _, _ in rows}), COUNT)
        self.assertTrue(
            all(len(words) == 5 and seconds > 0 for _, _, words, seconds in rows)
        )

    def test_partial_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "native.tsv"
            file.write_text("0\t[]\t1\t2\tU\n")
            with self.assertRaises(ValueError):
                native_runs(file)

    def test_search_cannot_worsen_the_incumbent(self):
        row = dict.fromkeys(
            (
                "case",
                "raw",
                "clean",
                "after_exact",
                "after_late",
                "after_edges",
                "moves",
                "tail_count",
                "ruled_out",
            ),
            "1",
        )
        row.update(word="U", exact_hits="0", aborted="0")
        check_run(row, 1, ["U"])
        with self.assertRaises(ValueError):
            check_run({**row, "moves": "2", "word": "R U"}, 1, ["U"])
        with self.assertRaises(ValueError):
            check_run({**row, "aborted": "1"}, 1, ["U"])


if __name__ == "__main__":
    unittest.main()
