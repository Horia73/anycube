import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from certify import ball, certify
from cube import ALLOWED, INVERSE, SOLVED, Cube, Finish

GEOMETRY = Path(os.getenv("GEOMETRY", "target/direct444/geometry.json"))


def rust_verify(rows: list[tuple[str, str]]) -> None:
    with tempfile.NamedTemporaryFile(mode="w") as f:
        f.writelines(a + "\t" + b + "\n" for a, b in rows)
        f.flush()
        out = subprocess.check_output(
            ["target/release/anycube", "verify", "--size", "4", f.name], text=True
        )
        # verify reports wrong solutions in stdout, without changing its exit status.
        if not out.startswith(f"{len(rows)} of {len(rows)} solved,"):
            raise ValueError(out)


class GeometryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cube = Cube(GEOMETRY)

    def test_all_holds(self) -> None:
        c = self.cube
        rows = []
        for name in c.names:
            st = c.apply(name)
            for h in range(24):
                a, f = c.start(st, h)
                ms = np.flatnonzero((a[c.perm] == SOLVED).all(1))
                self.assertEqual(len(ms), 1)
                word = c.format(ms.tolist(), f)
                c.verify(st, word)
                rows.append((name, word))
        rust_verify(rows)

    def test_paths(self) -> None:
        rng = np.random.default_rng(42)
        c = self.cube
        rows = []
        for h in range(24):
            path = rng.integers(27, size=60).tolist()
            state = SOLVED
            for m in path:
                state = state[c.perm[m]]
            scr = c.format(path, 0)
            raw = c.apply(scr)
            norm, f = c.start(raw)
            np.testing.assert_array_equal(norm, state)
            word = c.format(INVERSE[path[::-1]].tolist(), f)
            c.verify(raw, word)
            rows.append((scr, word))
            held, frame = c.start(raw, h)
            for m in path:
                held = held[c.perm[m]]
            result = c.apply(c.format(path, frame), raw)
            np.testing.assert_array_equal(c.start(result, h)[0], held)
        rust_verify(rows)

    def test_canonical(self) -> None:
        self.assertEqual(ALLOWED[27].sum(), 27)
        self.assertEqual(ALLOWED[:27].sum(), 567)
        np.testing.assert_array_equal(
            self.cube.perm[:, [60, 76, 95]], np.tile([60, 76, 95], (27, 1))
        )
        with self.assertRaises(ValueError):
            self.cube.verify(SOLVED, "Rw")

    def test_certificate(self) -> None:
        self.assertEqual(len(ball(self.cube, SOLVED, 3)), 1 + 27 + 27**2 + 27**3)
        self.assertTrue(certify(self.cube, "R Fw U2", "U2 Fw' R'"))
        self.assertTrue(certify(self.cube, "Dw R B Uw", "Uw' B' R' Dw'"))
        self.assertTrue(certify(self.cube, "Uw Dw'", ""))
        self.assertFalse(certify(self.cube, "Fw U", "U' Fw' R R'"))
        self.assertFalse(certify(self.cube, "Uw Dw'", "Uw' Dw"))
        with self.assertRaises(ValueError):
            certify(self.cube, "R", "R")
        with self.assertRaises(ValueError):
            certify(self.cube, "R", "R " * 12)

    def test_finish(self) -> None:
        table = Finish(self.cube, 3)
        self.assertEqual(len(table.ids), 12340)  # includes equivalent words
        self.assertEqual(table.match(SOLVED[None]), (0, []))
        st, f = self.cube.start(self.cube.apply("Lw R Dw"))
        hit = table.match(st[None])
        assert hit
        self.cube.verify(self.cube.apply("Lw R Dw"), self.cube.format(hit[1], f))
        self.assertIsNone(
            table.match(self.cube.start(self.cube.apply("R U R' Fw"))[0][None])
        )
        # Even a forced hash collision must not produce a solution.
        table.codes[:] = 0
        self.assertIsNone(table.match(st[None]))
