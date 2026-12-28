"""Small checks for spot recovery. Only inference and Rust solution replay run here."""

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from cube import Cube, Finish
from learn import Net
from rounds import SCHEDULE, main, single, stage, sweep
from search import Search, input_state
from test_cube import GEOMETRY, rust_verify
from verify import check


class RoundTest(unittest.TestCase):
    def test_multiple_models(self) -> None:
        table = Finish(Cube(GEOMETRY), 1)
        first = Search(table, Net(16, 1), "cpu")
        second = Search(table, Net(32, 1, table.cube), "cpu")
        state = table.cube.apply("Fw")
        for stop in (True, False):
            out = io.StringIO()
            with (
                patch.object(first, "solve", return_value=("Fw Fw Fw", 7)),
                patch.object(second, "solve", return_value=("Fw'", 5)) as solve,
                redirect_stdout(out),
                redirect_stderr(io.StringIO()),
            ):
                single(first, state, SCHEDULE[:1], 6, stop, (second,))
            self.assertEqual(out.getvalue(), "Fw Fw Fw\n" if stop else "Fw'\n")
            if stop:
                solve.assert_not_called()
            else:
                self.assertEqual(solve.call_args.args[2], 2)
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "short.txt"
            data.write_text("Fw\n")
            run = Path(root) / "combined"
            args = (first, data, run, SCHEDULE[:1], 3)
            with patch.object(first, "solve", return_value=(None, 7)):
                sweep(*args, ["a", "b"], True, (second,))
            self.assertEqual((run / "01/short.tsv").read_text(), "Fw\tFw'\n")
            with self.assertRaisesRegex(ValueError, "different experiment"):
                sweep(*args, ["b", "a"], True, (second,))
            with self.assertRaisesRegex(ValueError, "one ID"):
                sweep(*args, "a", True, (second,))

    def test_first_hit(self) -> None:
        search = Search(Finish(Cube(GEOMETRY), 1), Net(16, 1), "cpu")
        state = search.cube.apply("Fw")
        out = io.StringIO()
        with (
            patch.object(search, "solve", side_effect=[(None, 5), ("Fw'", 8)]) as solve,
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            single(search, state, SCHEDULE[:3], 8, first_hit=True)
        self.assertEqual(out.getvalue(), "Fw'\n")
        self.assertEqual([x.args[2] for x in solve.call_args_list], [8, 8])
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "short.txt"
            data.write_text("U\nFw\n")
            run = Path(root) / "run"
            args = (search, data, run, SCHEDULE[:3], 4, "test")
            with patch.object(
                search, "solve", side_effect=[("U U U", 4), (None, 5), ("Fw'", 8)]
            ) as solve:
                sweep(*args, first_hit=True)
                sweep(*args, first_hit=True)
                self.assertEqual(solve.call_count, 3)
            self.assertEqual((run / "03/short.tsv").read_text(), "U\tU U U\nFw\tFw'\n")
            with self.assertRaisesRegex(ValueError, "different experiment"):
                sweep(*args)
            saved = run / "03/short.jsonl"
            lines = saved.read_text().splitlines()
            row = json.loads(lines[0])
            row.update(solution="U'", length=1)
            saved.write_text(json.dumps(row) + "\n" + lines[1] + "\n")
            with self.assertRaisesRegex(ValueError, "inconsistent round"):
                sweep(*args, first_hit=True)

    def test_single(self) -> None:
        cube = Cube(GEOMETRY)
        search = Search(Finish(cube, 1), Net(16, 1), "cpu")
        state = input_state(argparse.Namespace(scramble="Fw", state=None), cube)
        stickers = "".join("URFDLB"[s] for s in state)
        self.assertTrue(
            (input_state(argparse.Namespace(state=stickers), cube) == state).all()
        )
        with self.assertRaises(ValueError):
            input_state(argparse.Namespace(state=stickers[:-1]), cube)
        out = io.StringIO()
        with (
            patch.object(
                search, "solve", side_effect=[("Fw Fw Fw", 4), ("Fw'", 5), (None, 6)]
            ) as solve,
            redirect_stdout(out),
            redirect_stderr(io.StringIO()),
        ):
            single(search, state, SCHEDULE[:3], 8)
        self.assertEqual(
            [x.args[1:] for x in solve.call_args_list],
            [
                (65536, 8, 12, 0, 0.25, True),
                (262144, 2, 12, 0, 0.25, True),
                (262144, 0, 12, 1, 0.25, True),
            ],
        )
        self.assertEqual(out.getvalue(), "Fw'\n")
        rust_verify([("Fw", out.getvalue().strip())])
        with self.assertRaisesRegex(SystemExit, "No direct solution"):
            single(search, state, SCHEDULE[:1], 0)
        with (
            patch.object(search, "solve", return_value=("Fw'", 0)),
            self.assertRaisesRegex(ValueError, "exceeded"),
        ):
            single(search, state, SCHEDULE[:1], 0)

    def test_plan_cli(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "model.npz"
            Net(16, 1).eval().export(model)
            cli = [
                "rounds.py",
                "--geometry",
                str(GEOMETRY),
                "--model",
                str(model),
                "--device",
                "cpu",
                "--radius",
                "1",
            ]
            out = io.StringIO()
            with (
                patch("sys.argv", cli + ["--scramble", "R", "--rounds", "7"]),
                redirect_stdout(out),
                redirect_stderr(io.StringIO()),
            ):
                main()
            self.assertEqual(out.getvalue(), "R'\n")
            for args in [
                ["--rounds", "8", "--scramble", "R"],
                ["--rounds", "1", "--inputs", "batch.txt"],
                ["--rounds", "1", "--stage", "0,32,12,.25", "--state", "R"],
                ["--rounds", "1", "--scramble", "R", "--out", root],
            ]:
                with (
                    patch("sys.argv", cli + args),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as exc,
                ):
                    main()
                self.assertEqual(exc.exception.code, 2)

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
            with (
                patch.object(
                    search,
                    "solve",
                    side_effect=[("U U U", 4), (None, 5), RuntimeError("preempted")],
                ),
                self.assertRaisesRegex(RuntimeError, "preempted"),
            ):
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
            with (
                patch.object(search, "history", 0.65),
                self.assertRaisesRegex(ValueError, "different experiment"),
            ):
                sweep(search, data, out, plan, 4, "test")
            with (
                patch.object(search, "mirror", True),
                self.assertRaisesRegex(ValueError, "different experiment"),
            ):
                sweep(search, data, out, plan, 4, "test")
            with (
                patch.object(search, "cache", True),
                self.assertRaisesRegex(ValueError, "different experiment"),
            ):
                sweep(search, data, out, plan, 4, "test")
            records = out / "02/short.jsonl"
            lines = records.read_text().splitlines()
            first = json.loads(lines[0])
            first["solution"] = "F"
            records.write_text(json.dumps(first) + "\n" + lines[1] + "\n")
            with self.assertRaisesRegex(ValueError, "replay"):
                sweep(search, data, out, plan, 4, "test")
