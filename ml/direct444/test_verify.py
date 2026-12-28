import json
import tempfile
import unittest
from pathlib import Path

from verify import check, paired


class ReportTest(unittest.TestCase):
    def test_pairing(self) -> None:
        result = paired([None, 1, 2, 3, 4, None], [None, None, 2, 4, 2, 0])
        self.assertEqual(
            result,
            {
                "both": 3,
                "only_before": 1,
                "only_after": 1,
                "neither": 1,
                "shorter": 1,
                "same": 1,
                "longer": 1,
                "mean_change": -1 / 3,
            },
        )
        self.assertIsNone(paired([1, None], [None, 1])["mean_change"])
        with self.assertRaises(ValueError):
            paired([2], [])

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
            earlier = Path(d) / "previous"
            for ext in (".jsonl", ".tsv"):
                earlier.with_suffix(ext).write_text(root.with_suffix(ext).read_text())
            self.assertEqual(write([None, None])["with_fallback"], 2)
            result = check(inputs, root, 2, binary, earlier)
            self.assertEqual(result["before"]["solved"], 1)
            self.assertEqual(result["paired"]["only_before"], 1)
            self.assertEqual(result["paired"]["neither"], 1)
            earlier.with_suffix(".tsv").write_text("")
            with self.assertRaises(ValueError):
                check(inputs, root, 2, binary, earlier)
            with self.assertRaises(ValueError):
                write(["U R", None])
            with self.assertRaises(ValueError):
                write(["R' U'"])
            # A reference of the expected length can still be wrong.
            inputs.write_text("U R\tU R\nF2 B2\tB2 F2\n")
            with self.assertRaises(ValueError):
                write([None, None])
