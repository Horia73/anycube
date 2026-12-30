"""Upper counts for the branch search with one optional axis-return block."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from cube import ALLOWED, Cube
from cuda444.g2geom import CT
from cuda444.returns import WIDE_QUARTER, center_moves, count_paths, signatures
from distance import estimates, phases, positions, restricted


def in_family(cube: Cube, word: str, quarter: int, wide: int) -> bool:
    """Check a literal physical word, with no shortening or commutations."""
    if not 0 <= quarter <= wide:
        raise ValueError("invalid turn limits")
    moves = [cube.names.index(m) for m in word.split()]
    end = max((i + 1 for i, m in enumerate(moves) if m >= 18), default=0)
    if end > wide:
        return False
    quarters = [i for i, m in enumerate(moves) if m >= 18 and m % 3 != 1]
    if not quarters or quarters[-1] < quarter:
        return True
    # The return may begin before the cutoff. The prefix after the
    # cutoff, if any, must contain only outer turns and wide half turns.
    for i, at in enumerate(quarters):
        if i and quarters[i - 1] >= quarter:
            break
        if end - at > 9 or (len(quarters) - i) % 2:
            continue
        labels = np.repeat(np.arange(6) % 3, 16)
        for move in moves[at:end]:
            labels = labels[cube.raw[move]]
        sets = labels[CT].reshape(3, 8)
        if np.all(sets == sets[:, :1]):
            return True
    return False


def core_counts(cube: Cube) -> list[int]:
    """Normalized nonempty cores. Direct through four, then meet after four."""
    moves = center_moves(cube, normalized=True)
    identity = signatures(moves, np.empty((1, 0), np.uint8), unlabeled=True)[0]
    seq = WIDE_QUARTER[:, None]
    result = [0]
    for depth in range(1, 5):
        if depth > 1:
            i, m = np.where(ALLOWED[seq[:, -1]])
            seq = np.column_stack((seq[i], m.astype(np.uint8)))
        keys = signatures(moves, seq[seq[:, -1] >= 18], unlabeled=True)
        result.append(int(np.count_nonzero(keys == identity + 1)))
    return result + count_paths(cube, cores=True)


def with_returns(machines, cores, quarter, wide, depth):
    """Count a superset. Do not impose any adjacency rule across a core."""
    ordinary = restricted(machines, quarter, wide, depth)
    prefix = restricted(machines, quarter, depth, depth)
    outer = restricted(machines, 0, 0, depth)
    counts = ordinary.copy()
    for r, ways in enumerate(cores):
        if not ways:
            continue
        # A core ending at or before quarter is already in the ordinary family.
        for end in range(max(r, quarter + 1), wide + 1):
            subtotal = prefix[end - r] * ways
            for tail in range(depth + 1 - end):
                counts[end + tail] += subtotal * outer[tail]
    return ordinary, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--window", type=int, choices=range(2, 6), default=5)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    cores = core_counts(cube)
    print("Cores by length", cores, file=sys.stderr)
    machines = phases(cube, args.window)
    w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    w.writerow(
        ["quarter", "wide", "ordinary_floor", "return_floor", "cdf35", "cdf36", "cdf37"]
    )
    for q, h in (
        (14, 27),
        (15, 27),
        (15, 28),
        (15, 29),
        (16, 28),
        (16, 29),
        (17, 30),
        (18, 30),
        (20, 30),
        (22, 32),
    ):
        before, after = with_returns(machines, cores, q, h, 44)
        a = list(estimates(before, positions(4)))
        b = list(estimates(after, positions(4)))
        w.writerow(
            [q, h, float(a[-1][4]), float(b[-1][4]), *[float(x[3]) for x in b[35:38]]]
        )


if __name__ == "__main__":
    main()
