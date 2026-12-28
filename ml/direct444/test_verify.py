import json
import tempfile
import unittest
from pathlib import Path

from verify import check


class ReportTest(unittest.TestCase):
    def test_partial_and_absent_answers(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "control"
            inputs = root.with_suffix(".txt")
            inputs.write_text("U R\tR' U'\nF2 B2\tB2 F2\n")
            binary = Path("target/release/anycube")

            def write(words: list[str | None]) -> dict:
                records = [
                    {
                        "case": i,
                        "length": len(w.split()) if w is not None else None,
                        "baseline": 2,
                        "solution": w,
                        "seconds": 0.1,
                    }
                    for i, w in enumerate(words)
                ]
                root.with_suffix(".jsonl").write_text(
                    "".join(json.dumps(item) + "\n" for item in records)
                )
                root.with_suffix(".tsv").write_text(
                    "".join(
                        row.split("\t")[0] + "\t" + word + "\n"
                        for row, word in zip(inputs.read_text().splitlines(), words)
                        if word is not None
                    )
                )
                return check(inputs, root, 2, binary)

            self.assertEqual(write(["R' U'", None])["solved"], 1)
            self.assertEqual(write([None, None])["with_fallback"], 2)
            with self.assertRaises(ValueError):
                write(["U R", None])
            with self.assertRaises(ValueError):
                write(["R' U'"])
            # A reference of the expected length can still be wrong.
            inputs.write_text("U R\tU R\nF2 B2\tB2 F2\n")
            with self.assertRaises(ValueError):
                write([None, None])
