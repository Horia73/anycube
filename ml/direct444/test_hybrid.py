import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cube import SOLVED, Cube
from hybrid import Frames, Trial, batch, facelets, random_pair, single, trials_for
from learn import Net
from test_cube import GEOMETRY, rust_verify


class HybridTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cube = Cube(GEOMETRY)
        self.frames = Frames(self.cube)
        self.scramble = "R U L' Fw Bw' D2 Rw' Uw F R2"

    def test_move_correspondence(self) -> None:
        f = self.frames
        state = self.cube.apply(self.scramble)
        self.assertEqual(len(np.unique(f.sources, axis=0)), 48)
        rows = []
        for i in range(48):
            held = f.transform(state, i)
            np.testing.assert_array_equal(f.transform(SOLVED, i), SOLVED)
            for name in self.cube.names:
                translated = f.word(name, i)
                self.assertEqual(f.word(translated, i, undo=True), name)
                np.testing.assert_array_equal(
                    self.cube.apply(translated, held),
                    f.transform(self.cube.apply(name, state), i),
                )
            solution = f.word("R2 F' Uw' Rw D2 Bw Fw' L U' R'", i)
            rows.append((f.word(self.scramble, i), solution))
        rust_verify(rows)

    def test_frame_choice(self) -> None:
        model = Net(16, 1).eval()
        scores = torch.arange(47).float()
        scores[9] = -1
        scores[46] = -2
        with patch.object(model, "forward", return_value=(scores, None)):
            self.assertEqual(
                self.frames.select(self.cube.apply(self.scramble), model), (10, 47)
            )
        rng = np.random.default_rng(42)
        for _ in range(24):
            a, b = random_pair(rng)
            self.assertIn(a, range(1, 24))
            self.assertIn(b, range(24, 48))

    def test_commuting_turns(self) -> None:
        f = self.frames
        self.assertEqual(f.compact("R' R2 L R'"), "L")
        self.assertEqual(f.compact("Uw Dw'"), "")
        self.assertEqual(f.compact("L R F B B' F' R'"), "L")
        rng = np.random.default_rng(42)
        words = [" ".join(rng.choice(self.cube.names, 100)) for _ in range(40)]
        for word in words:
            simplified = f.compact(word)
            self.assertLessEqual(len(simplified.split()), len(word.split()))
            np.testing.assert_array_equal(
                self.cube.start(self.cube.apply(word))[0],
                self.cube.start(self.cube.apply(simplified))[0],
            )

    def test_policy_actions_in_all_frames(self) -> None:
        state = self.cube.apply(self.scramble)
        f = self.frames
        inputs, index = f.policy_inputs(state)
        for i in range(48):
            np.testing.assert_array_equal(np.sort(index[i]), np.arange(27))
            for j, name in enumerate(self.cube.names[:27]):
                expected = self.cube.start(
                    f.transform(self.cube.apply(name, state), i)
                )[0]
                actual = inputs[i, self.cube.perm[index[i, j]]]
                np.testing.assert_array_equal(actual, expected)
        model = Net(16, 1).eval()
        score = f.policy(state, model)
        self.assertAlmostEqual(float(score.sum()), 1, places=5)
        for net in (model, None):
            pair = trials_for(f, state, net, np.random.default_rng(41), True)
            a, b = (self.cube.names.index(t.turn) for t in pair)
            self.assertNotEqual(a // 3 % 3, b // 3 % 3)
            if net is not None:
                self.assertEqual(a, int(np.argmax(score)))
        self.assertEqual(Trial(turn="Fw'").answer(f, self.cube.apply("Fw"), ""), "Fw'")

    def test_choose_shortest_verified_word(self) -> None:
        f = self.frames
        state = facelets(self.cube.apply("Fw"))
        args = argparse.Namespace(
            state=state,
            anycube=Path("unused"),
            openings=False,
            both=False,
            retry_above=0,
            compact=False,
        )
        out = io.StringIO()
        with (
            patch.object(f, "select", return_value=(10, 47)),
            patch(
                "subprocess.check_output",
                side_effect=["Fw Fw Fw", f.word("Fw'", 10), f.word("Fw Fw Fw", 47)],
            ),
            redirect_stdout(out),
        ):
            single(args, f, Net(16, 1))
        self.assertEqual(out.getvalue(), "Fw'\n")
        args.retry_above = 1
        with (
            patch("subprocess.check_output", return_value="Fw'") as call,
            redirect_stdout(io.StringIO()),
        ):
            single(args, f, Net(16, 1).eval())
            call.assert_called_once()
        with (
            patch("subprocess.check_output", return_value="U"),
            self.assertRaisesRegex(ValueError, "replay"),
        ):
            single(args, f, Net(16, 1).eval())

    def test_no_answers_in_batch(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "inputs.txt"
            path.write_text("R\tR'\n")
            with self.assertRaisesRegex(ValueError, "without references"):
                batch(argparse.Namespace(inputs=path), self.frames, None)
