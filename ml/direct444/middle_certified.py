"""Translate shortest reduction witnesses to 24 frames for the middle guide."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube
from middle_data import project
from middle_search import convert
from opening_data import facelets, packed


def shortest(cube, rows):
    """The guide observes only grouping, independent of the final outer permutation.

    Build representatives by rewinding from solved. Check the physical goal,
    the equivalence of the grouping at the root and every transformed length.
    The minimum itself is certified upstream by the exhaustive G2 search.
    """
    starts, ends, paths = [], [], []
    for case, row in enumerate(rows, 1):
        if int(row["case"]) != case:
            raise ValueError("unexpected row order")
        if str(row["optimal"]).lower() not in ("1", "true"):
            continue
        path = [cube.names.index(m) for m in row["word"].split()]
        n = len(path)
        if n != int(row["moves"]) or n != int(row["lower"]) or n > int(row["before"]):
            raise ValueError("inconsistent witness length")
        if not n:
            continue
        if path[-1] < 18 or any(m >= 18 and m % 3 != 1 for m in path):
            raise ValueError("invalid middle witness")
        start = facelets(row["root"])
        starts.append(start)
        ends.append(cube.apply(row["word"], start))
        paths.append(path)
    if not paths or len(convert(cube, np.stack(ends))[0]) != len(paths):
        raise ValueError("missing or invalid reductions")
    x = np.broadcast_to(SOLVED, (len(paths), 96))
    inv = np.vstack([np.argsort(cube.raw, 1), np.arange(96)])
    sizes = np.array(list(map(len, paths)))
    moves = np.full((len(paths), max(sizes)), 36)
    for i, word in enumerate(paths):
        moves[i, : len(word)] = word
    for m in moves.T[::-1]:
        x = np.take_along_axis(x, inv[m], 1)
    if not np.array_equal(project(x), project(np.stack(starts))):
        raise ValueError("grouping changed under relabeling")
    data = packed(cube, x, paths)
    if not np.all((data != 27).sum(1) == np.tile(sizes, 24)):
        raise ValueError("nonminimal witness")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("train.npy"))
    args = parser.parse_args()
    with args.labels.open() as f:
        data = shortest(Cube(args.geometry), csv.DictReader(f, delimiter="\t"))
    np.save(args.out, data)
    print(len(data) // 24, "paths,", int((data != 27).sum()), "training decisions")


if __name__ == "__main__":
    main()
