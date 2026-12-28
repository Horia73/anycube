"""Small checks for spot recovery. Only inference and Rust solution replay run here."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cube import Cube, Finish
from learn import Net
from rounds import stage, sweep
from search import Search
from test_cube import GEOMETRY
from verify import check


class RoundTest(unittest.TestCase):
    def test_stage(self) -> None:
        self.assertEqual(stage("23,2048,12,.25"), (23, 2048, 12, 0.25))
        for bad in ["24,4,12,1", "0,0,1,1", "0,3,28,1", "0,1,1,nan", "0,1"]:
            with self.assertRaises(ValueError):
                stage(bad)

    def test_resume(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "short.txt"
            data.write_text("U\nFw\n")
            search = Search(Finish(Cube(GEOMETRY), 1), Net(16, 1), "cpu")
            out = Path(root) / "run"
            plan = [stage("0,32,12,.25"), stage("3,32,12,.25")]
            with patch.object(
                search,
                "solve",
                side_effect=[("U U U", 4), (None, 5), RuntimeError("preempted")],
            ), self.assertRaisesRegex(RuntimeError, "preempted"):
                sweep(search, data, out, plan, 4, "test")
            self.assertTrue((out / "01/short.jsonl").exists())
            self.assertFalse((out / "02/short.jsonl").exists())
            with patch.object(search, "solve", wraps=search.solve) as solve:
                sweep(search, data, out, plan, 4, "test")
                self.assertEqual([x.args[2] for x in solve.call_args_list], [2, 4])
                sweep(search, data, out, plan, 4, "test")
                self.assertEqual(solve.call_count, 2)
            result = check(
                data,
                out / "02/short",
                2,
                Path("target/release/anycube"),
                out / "01/short",
            )
            self.assertEqual(result["mean_solved"], 1)
            self.assertEqual(result["paired"]["only_after"], 1)
            self.assertEqual(result["paired"]["shorter"], 1)
            with self.assertRaisesRegex(ValueError, "different experiment"):
                sweep(search, data, out, plan, 4, "changed")
            records = out / "02/short.jsonl"
            lines = records.read_text().splitlines()
            first = json.loads(lines[0])
            first["solution"] = "F"
            records.write_text(json.dumps(first) + "\n" + lines[1] + "\n")
            with self.assertRaisesRegex(ValueError, "replay"):
                sweep(search, data, out, plan, 4, "test")
