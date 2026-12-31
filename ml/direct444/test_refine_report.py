import tempfile
import unittest
from pathlib import Path

from cube import Cube
from refine_report import ARCHIVE, archived, check, openings
from test_cube import GEOMETRY


class RefinementTest(unittest.TestCase):
    def test_select_all_shortest_without_duplicates(self):
        src = {k + "_word": "R2 D U" for k in ARCHIVE}
        src.update(facelets="root", more="U D,D U,D U")
        old, complete = archived(src)
        self.assertEqual(len(old), len(ARCHIVE))
        self.assertEqual(len(complete), 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "words.tsv"
            openings([src], path)
            self.assertEqual(path.read_text().splitlines(), ["root\tD U", "root\tU D"])

    def test_untouched_stickers_reject_wrong_word(self):
        cube = Cube(GEOMETRY)
        start = "".join("URFDLB"[i] for i in cube.apply("U Fw'"))
        check(cube, [(start, "Fw U'")])
        with self.assertRaises(ValueError):
            check(cube, [(start, "Fw U")])
