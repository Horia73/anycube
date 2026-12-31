import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from n_band import ACTIONS, bands
from n_contacts import Contact, source
from n_geometry import Geometry
from nx_teacher import (
    PAD,
    Teacher,
    compact,
    configure,
    examples,
    lift,
    load,
    matched,
    project,
    reverse,
    staged,
    symmetries,
    transform,
)

# Completed 384-wide CPU inference trajectories from the paired root at ID 0.
WORDS = {
    4: "4Lw2 4Fw2 R2 4Uw2 B 4Lw2 U 4Fw2 L 4Uw2 L' 4Rw2 Bw2 3Fw2 3Lw2 Dw2 3Fw2 Rw2 F 4Rw2 3Uw2 4Bw2 Lw2 D' 4Fw2",
    3: "Bw2 4Fw2 U' Uw2 B' 3Bw2 R F2 D 4Bw2 D2 3Fw2 R2 L' 3Bw2 U' D' B' 4Dw2 3Lw2 B' Rw2 B Rw2 4Bw2 3Uw2 R2 Uw2 R Fw2 Lw2 3Rw2 F2 4Rw2 4Dw2 4Rw2",
}


class TeacherTest(unittest.TestCase):
    g: Geometry
    full: Geometry

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g, cls.full = Geometry(9), Geometry(11)

    def rows(self):
        data = {"count": np.array(16), "seed": np.array(813703), "cap": np.array(44)}
        for b, word in WORDS.items():
            seq = np.full((1, 44), PAD, dtype=np.uint8)
            moves = [self.g.names.index(t) for t in word.split()]
            seq[0, : len(moves)] = moves
            data[f"ids{b}"] = np.array([0])
            data[f"paths{b}"] = seq
        return data

    def test_paired_centres_are_independently_staged_and_lift_exactly(self):
        full = self.full
        states = staged(full, len(ACTIONS), 9841)
        self.assertTrue(np.all(states % 3 == full.home % 3))
        active = np.union1d(project(full, 3), project(full, 4))
        orbits = np.unique(np.sort(full.frames[:, active].T, 1), axis=0)
        self.assertEqual(len(orbits), 10)
        for orbit in orbits:
            self.assertTrue(
                np.all(np.sort(states[:, orbit], 1) == np.sort(full.home[orbit]))
            )
            self.assertGreater(len(np.unique(states[:, orbit], axis=0)), 1)
        inactive = np.setdiff1d(np.arange(len(full.home)), active)
        self.assertTrue(np.all(states[:, inactive] == full.home[inactive]))
        _, _, moves, _ = compact(self.g)
        for b in (4, 3):
            idx = project(full, b)
            paths = np.column_stack((ACTIONS, np.full(len(ACTIONS), PAD))).astype(
                np.uint8
            )
            expected = np.take_along_axis(states[:, idx], moves[ACTIONS], axis=1)
            np.testing.assert_array_equal(
                lift(full, states, b, paths)[:, idx], expected
            )

    @torch.inference_mode()
    def test_compact_contact_and_reverse_walk_match_full_projection(self):
        g = self.g
        full = Contact(g, "9", 16, 1).eval()
        archive: dict = {}
        full.export(archive)
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "contacts9.npz", **archive)
            short = load(tmp, g, "cpu")
        raw = source(g, "cpu").draw(18, torch.Generator().manual_seed(587))
        small = reverse(g, "cpu").draw(18, torch.Generator().manual_seed(587))
        self.assertTrue(raw[0][:, bands(g).ravel()].equal(small[0]))
        for old, new in zip(raw[1:], small[1:], strict=True):
            self.assertTrue(old.equal(new))
        self.assertTrue(
            full.features(raw[0], None).equal(short.features(small[0], None))
        )
        self.assertTrue(full.done(raw[0], None).equal(matched(small[0])))
        for a, b in zip(full(raw[0], None), short(small[0], None), strict=True):
            torch.testing.assert_close(a, b)

    @torch.inference_mode()
    def test_fast_closing_matches_exhaustive_search(self):
        sampler = reverse(self.g, "cpu")
        roots = sampler.draw(32, torch.Generator().manual_seed(502))[0]
        teacher = Teacher(self.g, None, "cpu")
        hit, turn = teacher.closing(roots)
        exact = torch.stack([matched(roots[:, teacher.moves[m]]) for m in ACTIONS], 1)
        unfinished = ~matched(roots)
        self.assertTrue(hit[unfinished].equal(exact[unfinished].any(1)))
        self.assertTrue(hit.any() and (~hit).any())
        self.assertTrue(matched(roots[hit].gather(1, teacher.moves[turn[hit]])).all())
        ok, words = teacher.trace(roots, 64, 1)
        self.assertTrue(ok.equal(exact.any(1)))
        self.assertTrue((words[~unfinished] == PAD).all())

    def test_labels_and_all_rotations_on_a_two_stage_teacher_path(self):
        data = self.rows()
        rows = tuple(torch.tensor(a) for a in examples(data))
        x, y, t, w = rows
        self.assertEqual(x.shape, (61, 144))
        self.assertEqual(t.tolist(), [*range(25, 0, -1), *range(36, 0, -1)])
        self.assertTrue((w == 1).all())
        state = staged(self.full, 16, 813703)[:1]
        for b, offset in ((4, 0), (3, 25)):
            np.testing.assert_array_equal(
                x[offset].numpy(), state[0, project(self.full, b)]
            )
            state = lift(self.full, state, b, data[f"paths{b}"])
        sym = tuple(torch.tensor(a) for a in symmetries(self.g))
        rotated = transform(
            rows,
            sym,
            torch.arange(len(x)).repeat_interleave(24),
            torch.arange(24).repeat(len(x)),
        )
        xx, yy, tt, _ = rotated
        end = xx.gather(1, torch.tensor(compact(self.g)[2])[yy])
        self.assertTrue(matched(end[tt == 1]).all())
        for i in range(len(x) - 1):
            if t[i] > 1:
                self.assertTrue(
                    end[i * 24 : (i + 1) * 24].equal(xx[(i + 1) * 24 : (i + 2) * 24])
                )
        self.assertTrue(np.isin(y.numpy(), ACTIONS).all())

    def test_bad_labels_are_rejected(self):
        data = self.rows()
        with self.assertRaisesRegex(ValueError, "teacher rows"):
            examples({**data, "ids3": np.array([1])})
        for m in (PAD, 18, 85):
            words = data["paths3"].copy()
            words[0, 0] = m
            with self.assertRaisesRegex(ValueError, "malformed"):
                examples({**data, "paths3": words})
        words = data["paths3"].copy()
        words[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "incomplete"):
            examples({**data, "paths3": words})

    @torch.inference_mode()
    def test_install_student_with_full_input_and_weight_blend(self):
        model = Contact(self.g, "9", 16, 1).eval()
        archive: dict = {}
        model.export(archive)
        with tempfile.TemporaryDirectory() as tmp:
            np.savez(Path(tmp) / "contacts9.npz", **archive)
            student = load(tmp, self.g, "cpu")
            student.body[0].weight.add_(0.25)
            student.export(archive)
            np.savez(Path(tmp) / "adapted9.npz", **archive)
            for ratio in (0, 0.70, 1.0):
                front = SimpleNamespace(
                    engines={9: SimpleNamespace(models={"9": model})}
                )
                configure(front, tmp, ratio)
                restored = front.engines[9].models["9"]
                self.assertTrue(restored.src.equal(model.src))
                torch.testing.assert_close(
                    restored.state_dict()["body.0.weight"],
                    model.state_dict()["body.0.weight"] + 0.25 * ratio,
                )
                self.assertTrue(
                    restored.done(torch.tensor(self.g.home[None]), None).all()
                )


if __name__ == "__main__":
    unittest.main()
