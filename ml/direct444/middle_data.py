"""Exact grouping distances within the 21 outer and wide-half generators.

The goal has uniform centres and paired wings. Forget corner identities,
relative centre handedness and reduced parity. These are lower bounds for
a reduction that can be solved by outer turns. A completed solution still
needs to be checked on the actual 96 stickers.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from cube import INVERSE, SOLVED, Cube
from cuda444.g2geom import CT, G2
from finish import WINGS


def coordinates(cube):
    c = np.full(96, -1)
    c[CT] = np.arange(24)
    w = np.full(96, -1)
    w[WINGS.T] = np.arange(24)
    p = cube.perm[G2]
    centers = c[p[:, CT]]
    wings = w[p[:, WINGS[:, 0]]]
    if not (
        np.all(wings == w[p[:, WINGS[:, 1]]])
        and np.all(np.sort(wings, axis=1) == np.arange(24))
        and np.all(np.sort(centers, axis=1) == np.arange(24))
        and np.all(np.ptp((centers // 8).reshape(-1, 8), axis=1) == 0)
    ):
        raise ValueError("invalid induced permutations")
    return centers, wings


def keys(c, mates):
    # The first centre of each axis names its two colours. Store the
    # partition and the entire wing matching, without a lossy fingerprint.
    bits = c.reshape(-1, 3, 8)
    masks = np.packbits(bits == bits[:, :, :1], axis=2).reshape(-1, 3)
    return np.column_stack((masks, mates)).view("V27").ravel()


def project(x):
    labels = SOLVED[WINGS]
    ids = np.full(36, 255, np.uint8)
    ids[6 * labels[:, 0] + labels[:, 1]] = np.arange(24)
    wings = ids[6 * x[:, WINGS[:, 0]] + x[:, WINGS[:, 1]]]
    c = x[:, CT]
    if np.any(np.ptp((c % 3).reshape(-1, 8), axis=1)) or not np.all(
        np.sort(wings, axis=1) == np.arange(24)
    ):
        raise ValueError("not a staged state")
    mate = np.take_along_axis(wings.argsort(1), (wings + 12) % 24, axis=1)
    return keys(c, mate.astype(np.uint8))


def expand(cube, x, coords, seen, chosen=None):
    centers, wings = coords
    inv = wings.argsort(1).astype(np.uint8)
    z = project(x).view(np.uint8).reshape(-1, 27)
    c = x[:, CT]
    mates = z[:, 3:]
    if chosen is None:
        chosen = np.arange(len(G2) * len(x))
    children = np.empty(len(chosen), dtype="V27")
    step = 131072
    for i in range(0, len(chosen), step):
        k, parent = np.divmod(chosen[i : i + step], len(x))
        other = mates[parent[:, None], wings[k]]
        after = inv[k[:, None], other]
        children[i : i + len(k)] = keys(c[parent[:, None], centers[k]], after)
    # Seen comes first, so repeated positions never get a new distance.
    layer, first, back = np.unique(
        np.concatenate([seen, children]), return_index=True, return_inverse=True
    )
    keep = first >= len(seen)
    idx = first[keep] - len(seen)
    k, parent = np.divmod(chosen[idx], len(x))
    after = x[parent[:, None], cube.perm[G2[k]]]
    if not np.array_equal(project(after), layer[keep]):
        raise RuntimeError("quotient and physical move disagree")
    labels = np.zeros(len(layer), np.uint32)
    bits = np.uint32(1) << INVERSE[G2[chosen // len(x)]].astype(np.uint32)
    np.bitwise_or.at(labels, back.ravel()[len(seen) :], bits)
    return after, labels[keep], layer


def shells(cube, depth, extra=0, seed=434752):
    if not 1 <= depth <= 7 or extra < 0:
        raise ValueError("invalid distance or sample count")
    coords = coordinates(cube)
    x = SOLVED[None]
    seen = project(x)
    for d in range(1, depth + 1):
        x, labels, seen = expand(cube, x, coords, seen)
        yield d, x, labels
    if extra:
        # Absent from all layers through d, reached from a state at d.
        # The distance is exact but a sampled row may miss other good moves.
        rng = np.random.default_rng(seed)
        idx = rng.integers(len(G2) * len(x), size=extra)
        y, labels, _ = expand(cube, x, coords, seen, idx)
        yield depth + 1, y, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--extra", type=int, default=600000)
    parser.add_argument("--out", type=Path, default=Path("shells.npz"))
    args = parser.parse_args()
    start = time.perf_counter()
    arrays = {}
    cube = Cube(args.geometry)
    for d, x, mask in shells(cube, args.depth, args.extra):
        print(
            d,
            len(x),
            int((mask & (mask - 1) != 0).sum()),
            round(time.perf_counter() - start, 3),
            flush=True,
        )
        arrays[f"x{d}"] = x
        arrays[f"m{d}"] = mask
    np.savez_compressed(args.out, **arrays)


if __name__ == "__main__":
    main()
