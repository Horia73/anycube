"""Pack checked 5x5 native words and create blind inputs without solutions."""

import argparse
import csv
from pathlib import Path

import numpy as np
from five import Five


def build(cube, bench, blind, folder):
    scrambles = (bench / "scrambles555-200.txt").read_text().splitlines()
    positions = np.stack([cube.apply(s) for s in scrambles])
    evals = np.stack([cube.apply(s) for s in blind.read_text().splitlines()])

    def keys(xs):
        return [
            min(
                c.argsort().astype(np.uint8)[x[f]].tobytes()
                for c, f in zip(cube.colors, cube.frames, strict=True)
            )
            for x in xs
        ]

    if len(set(keys(positions) + keys(evals))) != len(positions) + len(evals):
        raise ValueError("training and test roots must be distinct up to rotation")
    words = {}
    for file in ("normal555-results", "fast555-results", "full555-40"):
        with (bench / (file + ".tsv")).open() as f:
            for i, r in enumerate(csv.reader(f, delimiter="\t")):
                if int(r[0]) != i or int(r[2]) != len(r[4].split()):
                    raise ValueError("bad training bank")
                cube.verify(positions[i], r[4])
                words[i, r[4]] = cube.rotated(r[4])
    length = max(m.shape[1] for m in words.values())
    packed = np.full((24 * len(words), length), 36, dtype=np.uint8)
    for i, ((idx, word), a) in enumerate(words.items()):
        packed[24 * i : 24 * (i + 1), : a.shape[1]] = a
        for hold in (0, 7, 19):
            start = cube.colors[hold][positions[idx, np.argsort(cube.frames[hold])]]
            cube.verify(start, cube.word(a[hold]))
    np.save(folder / "native.npy", packed)
    np.save(folder / "roots.npy", evals)
    print(
        len(positions),
        "training positions",
        len(words),
        "paths",
        len(evals),
        "evaluation inputs",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--blind", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    a = parser.parse_args()
    build(Five(a.folder / "geometry.json"), a.bench, a.blind, a.folder)


if __name__ == "__main__":
    main()
