"""Per-cube lower bounds from adjacent edge layers and full sticker replays."""

import argparse
import csv
import itertools
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from obtm_bounds import BENCH, FACES, SIZES, Geometry


def potential(p):
    """Twice a lower bound for arbitrary 4-cycles and double transpositions."""
    total = 0
    unseen = set(range(len(p)))
    while unseen:
        j = unseen.pop()
        length = 1
        while p[j] in unseen:
            j = p[j]
            unseen.remove(j)
            length += 1
        total += 2 * length // 3
    return total


def seam_indices(g):
    """Two stickers at offset t along each oriented edge of the large cube."""
    n = g.n
    normals = FACES[:, 0]
    pairs = [(a, b) for a in range(6) for b in range(6) if a % 3 != b % 3]
    coords = []
    for a, b in pairs:
        u, v = normals[[a, b]]
        corner = (n - 1) * (u + v)
        axis = np.cross(u, v)
        coords.append(
            [
                (
                    g.index[tuple(corner + (n - 1 - 2 * t) * axis + u)],
                    g.index[tuple(corner + (n - 1 - 2 * t) * axis + v)],
                )
                for t in range(n // 2 + 1)
            ]
        )
    return np.array(coords).transpose(1, 0, 2)


def centre_indices(g):
    """Keep the two tangent directions separate, even at the middle plane."""
    n = g.n
    strips = []
    for i, (u, *_) in enumerate(FACES):
        for j, (v, *_) in enumerate(FACES):
            if i % 3 == j % 3:
                continue
            dv = np.cross(u, v)
            strips.append(
                [
                    [
                        g.index[
                            tuple(n * u + (n - 1 - 2 * d) * v + (n - 1 - 2 * t) * dv)
                        ]
                        for d in range(n // 2 + 1)
                    ]
                    for t in range(1, n - 1)
                ]
            )
    return np.array(strips)


def centres(state, indices, n):
    if n == 2:
        return [0]
    counts = np.count_nonzero(np.diff(state[indices], axis=2), axis=0).max(0)
    return [
        (int(value) + q - 1) // q
        for k, value in enumerate(counts, 1)
        for q in (8 if k * 2 == n else 4,)
    ]


def certificate(state, sites, n):
    labels = state[sites] @ np.array([6, 1])
    target = np.sort(labels[0])
    if len(set(target)) != 24 or not np.all(np.sort(labels, axis=1) == target):
        raise ValueError("invalid ordered edge pairs")
    layers = np.searchsorted(target, labels)
    result = []
    for width, (a, b) in enumerate(itertools.pairwise(layers), 1):
        p = np.argsort(a)[b]
        scale = 2 if 2 * width == n else 1
        result.append((potential(p) + 2 * scale - 1) // (2 * scale))
    return result


def apply(g, state, word):
    widths = Counter()
    for token in word.split():
        m = re.fullmatch(r"(\d*)([URFDLB])(w?)(2|')?", token)
        if not m:
            raise ValueError(token)
        k, face, wide, power = m.groups()
        w = int(k or (2 if wide else 1))
        if not 1 <= w <= g.n // 2 or (k and not wide):
            raise ValueError("invalid width")
        state = state[g.turn("URFDLB".index(face), w, {None: 1, "2": 2, "'": 3}[power])]
        widths[w] += 1
    return state, widths


def lookahead(g, state, sites, indices, initial):
    """Lower bound by checking the first move of every possible shortest path."""
    if np.all(state.reshape(6, -1) == state.reshape(6, -1)[:, :1]):
        return 0
    best = len(g.solved)
    for move in g.generators:
        child = state[move]
        a = certificate(child, sites, g.n)
        b = centres(child, indices, g.n)
        best = min(best, 1 + sum(map(max, a, b)))
        if best <= initial:
            break
    return max(initial, best)


def checked(g, sites, indices, scramble, word):
    if g.n == 4:
        state = np.array(["URFDLB".index(c) for c in scramble], np.uint8)
    else:
        state, _ = apply(g, g.solved, scramble)
    solved, widths = apply(g, state, word)
    faces = solved.reshape(6, -1)
    if not (faces == faces[:, :1]).all() or len(set(faces[:, 0])) != 6:
        raise ValueError("full replay failed")
    edge = certificate(state, sites, g.n)
    centre = centres(state, indices, g.n)
    lower = list(map(max, edge, centre))
    if any(v > widths[k] for k, v in enumerate(lower, 1)):
        raise ValueError("a width certificate exceeds the verified answer")
    bound = lookahead(g, state, sites, indices, sum(lower))
    if bound > len(word.split()):
        raise ValueError("lookahead exceeds verified word")
    return bound, edge, centre


def cases():
    """Compare only replayable words from the tracked files listed here."""
    by_size = {n: {} for n in SIZES}

    def add(n, x, word):
        old = by_size[n].get(x)
        if word and (old is None or len(word.split()) < len(old.split())):
            by_size[n][x] = word

    for tag in ("branches", "pair", "opening"):
        with (BENCH / f"direct444-{tag}.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                for key, word in row.items():
                    if key.endswith("_word"):
                        add(4, row["facelets"], word)
    for tag in ("five", "n"):
        with (BENCH / f"neural-{tag}.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                for key in ("native_word", "solution"):
                    add(int(row["size"]), row["scramble"], row[key])
    with (BENCH / "hybrid555-combined.tsv").open() as f:
        for x, w in csv.reader(f, delimiter="\t"):
            add(5, x, w)
    for n, tag in [(6, "67-6"), (7, "67-7"), (8, "888"), (9, "999")]:
        with (BENCH / f"transfer{tag}.tsv").open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                for key in ("normal_word", "prefix_word", "joint_word"):
                    add(n, row["scramble"], row[key])
    return by_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("w") as f:
        print(
            "n\tcase\tlower\tupper\tedges\tcentres\tscramble_or_facelets\tsolution",
            file=f,
        )
        for n, rows in cases().items():
            g = Geometry(n)
            sites = seam_indices(g)
            indices = centre_indices(g)
            values = []
            for i, (x, word) in enumerate(rows.items(), 1):
                lo, edge, centre = checked(g, sites, indices, x, word)
                hi = len(word.split())
                print(
                    n,
                    i,
                    lo,
                    hi,
                    ",".join(map(str, edge)),
                    ",".join(map(str, centre)),
                    x,
                    word,
                    sep="\t",
                    file=f,
                )
                values.append((lo, hi))
            lower, upper = zip(*values)
            print(
                n,
                len(values),
                min(lower),
                max(lower),
                mean(lower),
                mean(upper),
                flush=True,
            )


if __name__ == "__main__":
    main()
