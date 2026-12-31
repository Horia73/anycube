import unittest

from transfer67 import prefix


class NativePrefix(unittest.TestCase):
    def test_outer_boundaries(self):
        for size, stages in ((6, "[1, 1, 1, 2]"), (7, "[1, 1, 1, 1, 1]")):
            row = ["0", stages, "5", "10", "U 3Fw2 B' Dw R2"]
            self.assertEqual(prefix(size, row, 0), "U 3Fw2 B'")

    def test_rejects_bad_indices_lengths_or_width(self):
        for stages, index, word in [
            ("[1, 2, 1, 1]", 0, "U R F B"),
            ("[1, 1, 1, 1]", 1, "U R F B"),
            ("[1, 1, 1, 1]", 0, "U R F 3Bw"),
            ("[0, 0, 2, 1, 1]", 0, "U R F B"),
        ]:
            with self.assertRaises(ValueError):
                prefix(6, ["0", stages, "4", "3", word], index)


if __name__ == "__main__":
    unittest.main()
