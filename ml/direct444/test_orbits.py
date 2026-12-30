"""Cross-check symmetry labels against sticker BFS and test a costly phase lock."""

import unittest

import numpy as np
from certify import certify
from cube import ANCHOR, INVERSE, SOLVED, Cube
from cuda444.g2geom import CT, G2
from orbits import Orbits, keys, replay
from test_cube import GEOMETRY


def ball(cube, state, depth, moves):
    result = {state.tobytes()}
    layer = state[None, :]
    for _ in range(depth):
        layer = layer[:, cube.perm[moves]].reshape(-1, 96)
        result.update(map(bytes, keys(layer)))
    return result


class OrbitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube = Cube(GEOMETRY)
        cls.orbits = Orbits(cls.cube)

    def test_exact_masks_and_distances(self):
        seen = set()
        expected = {SOLVED.tobytes(): 0}
        for depth, (paths, masks, sizes) in enumerate(self.orbits.layers(3)):
            self.assertEqual(len(paths), [1, 4, 29, 334][depth])
            self.assertEqual(sizes.sum(), len(expected))
            self.assertTrue(((paths != 255).sum(1) == depth).all())
            reconstructed = {}
            for s, m in self.orbits.expand(replay(self.cube, paths), masks):
                reconstructed.update(zip(map(bytes, s), m.tolist()))
            self.assertEqual(reconstructed, expected)
            if depth == 3:
                break
            seen.update(expected)
            new = {}
            for parent in expected:
                state = np.frombuffer(parent, np.uint8)
                for i, child in enumerate(state[self.cube.perm]):
                    key = child.tobytes()
                    if key not in seen:
                        new[key] = new.get(key, 0) | (1 << int(INVERSE[i]))
            expected = new

    def test_early_lock_costs_a_turn(self):
        cube = self.cube
        scramble = "Uw R2 U R2 Uw"
        solution = "Uw' R2 U' R2 Uw'"
        restricted = "U Uw2 R2 U' R2 U'"
        self.assertTrue(certify(cube, scramble, solution))
        state = cube.apply(scramble)
        np.testing.assert_array_equal(state[CT] % 3, SOLVED[CT] % 3)
        cube.verify(state, restricted)
        # G2 includes all outer turns and every wide half turn in any hold.
        allowed = {p.tobytes() for p in cube.perm[G2]}
        for frame in cube.frames:
            for m, move in enumerate(cube.raw):
                turned = frame[move]
                match = (turned[cube.frames[:, ANCHOR]] == ANCHOR).all(1)
                self.assertEqual(match.sum(), 1)
                key = turned[cube.frames[match.argmax()]].tobytes()
                self.assertEqual(key in allowed, m < 18 or m % 3 == 1)
        self.assertTrue(all(cube.names.index(m) in G2 for m in restricted.split()))
        self.assertEqual(len(restricted.split()), 6)
        start = cube.start(state)[0]
        self.assertTrue(ball(cube, start, 2, G2).isdisjoint(ball(cube, SOLVED, 3, G2)))


if __name__ == "__main__":
    unittest.main()
