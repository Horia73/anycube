"""Sample independent legal five-layer cubes in the fixed centre frame."""

import argparse
from pathlib import Path

import numpy as np
from five import CENTRES, HOME
from five_stages import MID, WINGS5
from n_geometry import Geometry
from n_uniform import facelets


def sign(perm):
    return int(np.triu(perm[:, None] > perm).sum() % 2)


def sample(g, count, seed):
    if g.n != 5:
        raise ValueError("use size 5")
    rng = np.random.default_rng(seed)
    a = g.grid
    triples = g.frames[:, [a[0, -1, -1], a[1, 0, 0], a[2, 0, -1]]]
    corners = triples[triples.argmin(1) == 0]
    orbits = np.unique(np.sort(g.frames[:, CENTRES].T, axis=1), axis=0)
    pos = np.concatenate(
        [corners.ravel(), WINGS5.ravel(), MID.ravel(), orbits.ravel(), a[:, 2, 2]]
    )
    if orbits.shape != (2, 24) or not np.array_equal(np.sort(pos), np.arange(150)):
        raise ValueError("incomplete cubie partition")
    xs = []
    for _ in range(count):
        x = HOME.copy()
        p = rng.permutation(8)
        twists = rng.integers(3, size=8)
        twists[-1] = -twists[:-1].sum() % 3
        cols = (np.arange(3)[None] + twists[:, None]) % 3
        x[corners] = HOME[corners[p[:, None], cols]]
        q = rng.permutation(12)
        if sign(p) != sign(q):
            q[[0, 1]] = q[[1, 0]]
        flips = rng.integers(2, size=12)
        flips[-1] = flips[:-1].sum() % 2
        x[MID] = HOME[MID[q[:, None], np.arange(2)[None] ^ flips[:, None]]]
        x[WINGS5] = HOME[WINGS5[rng.permutation(24)]]
        for orbit in orbits:
            x[orbit] = HOME[rng.permutation(orbit)]
        xs.append(x)
    return np.stack(xs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=189003217)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    inputs = sample(Geometry(5), args.count, args.seed)
    np.save(args.folder / "blind.npy", inputs)
    (args.folder / "states.txt").write_text("".join(facelets(x) + "\n" for x in inputs))
