"""Bounds for a uniform virtual 5x5 arriving at the wing-split search on 6x6."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from five import CENTRES, HOME, Five
from five_bridge import OPEN
from five_stages import MID, RL, WINGS5, G, H, center_orbit, wing_sign


def ratio(cube, deferred):
    # Both mobile centre orbits have eight R/L stickers, four of either colour.
    # Of the 24 wing IDs, the 12 read in the direction of their middle edges
    # must occupy slots 0..11. Even sign halves both the numerator and denominator.
    orbit = center_orbit(cube, RL, G)
    split = Fraction(comb(8, 4) ** 2 * comb(24, 12), len(orbit))
    return split * (2 * comb(16, 8) ** 2 if deferred else 1)


def run_counts(moves, axis):
    # One nonempty run of commuting moves, at most one power per block.
    poly = [1]
    for width in (0, 18):
        for face in (axis, axis + 3):
            block = width + 3 * face
            choices = sum((block + p) in moves for p in range(3))
            poly = [
                a + b * choices for a, b in zip([*poly, 0], [0, *poly], strict=True)
            ]
    poly[0] = 0
    return poly


def counts(deferred, depth=30):
    """Upper bound on normal forms leaving C in at most d turns."""
    moves = OPEN if deferred else H
    polynomials = [run_counts(moves, k) for k in range(3)]
    quarters = 4 if deferred else 2
    # Reverse a shortest path from C. All non-R/L moves and all R/L
    # halves in the first run preserve C. A minus quarter is a half plus
    # a plus quarter. Thus one direction per nontrivial block suffices.
    ways = [[0] * 3 for _ in range(depth + 1)]
    total = [1]
    for d in range(1, depth + 1):
        ways[d][1] = comb(quarters, d)
        for k, runs in enumerate(polynomials):
            for j in range(1, min(d, len(runs))):
                ways[d][k] += runs[j] * (sum(ways[d - j]) - ways[d - j][k])
        total.append(total[-1] + sum(ways[d]))
    return total


def lower(cube, deferred, candidates=1):
    if candidates < 1:
        raise ValueError("the number of candidates must be positive")
    multiplier = Fraction(candidates, 1) / ratio(cube, deferred)
    return sum(
        (max(Fraction(), 1 - c * multiplier) for c in counts(deferred)), Fraction()
    )


def check(cube):
    # Verify the algebra used for the first run on the axis and wing sets.
    if not set(G).issubset(H) or not set(H).issubset(OPEN):
        raise ValueError("unexpected containment")
    if set(H) - set(G) != {3, 5, 12, 14} or set(OPEN) - set(H) != {21, 23, 30, 32}:
        raise ValueError("unexpected first layer")
    for m in set(OPEN) - set(G):
        if (m // 3) * 3 + 1 not in G:
            raise ValueError("quarter turn cannot be normalized")
    orbits = np.unique(np.sort(cube.frames[:, CENTRES].T, axis=1), axis=0)
    if orbits.shape != (2, 24) or any(
        not np.all(np.bincount(HOME[sites], minlength=6) == 4) for sites in orbits
    ):
        raise ValueError("unexpected mobile centre partition")
    for m in OPEN:
        moved = HOME[cube.perm[m]]
        src, dest = HOME[CENTRES] % 3, moved[CENTRES] % 3
        if not np.array_equal(src == 1, dest == 1):
            raise ValueError("a move changed R/L membership")
        if m in H and (not np.array_equal(src, dest) or wing_sign(moved)):
            raise ValueError("an H move broke the staged goal")

    # G preserves both halves, and every middle site in its given direction.
    for m in G:
        for sites in (WINGS5[:12], WINGS5[12:], MID):
            if set(map(tuple, cube.perm[m][sites])) != set(map(tuple, sites)):
                raise ValueError("G does not preserve the oriented piece slots")
    return len(center_orbit(cube, RL, G))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    cube = Five(parser.parse_args().geometry)
    print("R/L patterns", check(cube))
    for deferred in (False, True):
        print("deferred", deferred, "ratio", ratio(cube, deferred))
        for copies in (1, 4096):
            print(copies, float(lower(cube, deferred, copies)))
