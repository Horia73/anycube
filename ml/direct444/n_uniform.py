"""Sample even coloured cubes directly from cubie coordinates, without a walk."""

import argparse
from pathlib import Path

import numpy as np
from five_stages import WINGS5
from n_geometry import Geometry


def pieces(g):
    if g.n % 2:
        raise ValueError("the generator expects even N")
    # Use one cyclic ordering of the UFR stickers. Proper rotations preserve
    # its handedness. A rotation about the corner cycles the three entries.
    a = g.grid
    ufr = [a[0, -1, -1], a[1, 0, 0], a[2, 0, -1]]
    triples = g.frames[:, ufr]
    corners = triples[triples.argmin(axis=1) == 0]
    wings = np.stack([g.project(i)[WINGS5] for i in range(1, g.n // 2)])
    orbits = np.unique(np.sort(g.frames[:, a[:, 1:-1, 1:-1].ravel()].T, axis=1), axis=0)
    indices = np.concatenate([corners.ravel(), wings.ravel(), orbits.ravel()])
    if (
        corners.shape != (8, 3)
        or wings.shape != (g.n // 2 - 1, 24, 2)
        or orbits.shape != ((g.n // 2 - 1) ** 2, 24)
        or not np.array_equal(np.sort(indices), np.arange(len(g.home)))
    ):
        raise ValueError("invalid cubie partition")
    return corners, wings, orbits


def direct(g, count, seed):
    rng = np.random.default_rng(seed)
    corners, wings, orbits = pieces(g)
    samples = []
    for _ in range(count):
        x = g.home.copy()
        p = rng.permutation(8)
        twists = rng.integers(3, size=8)
        twists[-1] = -twists[:-1].sum() % 3
        cols = (np.arange(3)[None, :] + twists[:, None]) % 3
        x[corners] = g.home[corners[p[:, None], cols]]
        for layer in wings:
            x[layer] = g.home[layer[rng.permutation(24)]]
        for orbit in orbits:
            x[orbit] = g.home[orbit[rng.permutation(24)]]
        samples.append(x)
    return np.stack(samples)


def facelets(x):
    return "".join("URFDLB"[int(i)] for i in x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=823649121)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    g = Geometry(args.size)
    xs = direct(g, args.count, args.seed)
    args.folder.mkdir(exist_ok=True, parents=True)
    np.save(args.folder / f"full{g.n}.npy", xs)
    (args.folder / f"states{g.n}.txt").write_text(
        "".join(facelets(x) + "\n" for x in xs)
    )


if __name__ == "__main__":
    main()
