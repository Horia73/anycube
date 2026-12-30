"""Which of the archived reductions would pass the early filters? No CUDA."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube
from cuda444.cycles import signature
from cuda444.g2geom import CT, R, num
from cuda444.spatial import COARSE, CUTS, scores, shape_index
from finish import WINGS
from flex_report import centre_trace, phase


def coordinates(cube, states):
    """Project grouped 96-sticker inputs without using a solution suffix."""
    colors = cube.colors
    axes = {tuple(row[[0, 2, 1]] % 3): i for i, row in enumerate(colors)}
    center = states[:, CT]
    zones = center.reshape(-1, 3, 8) % 3
    if not (zones == zones[:, :, :1]).all():
        raise ValueError("centres are not staged")
    frame = [axes[tuple(z)] for z in zones[:, :, 0]]
    bits = np.take_along_axis(colors[frame].argsort(1), center, axis=1) < 3
    masks = bits.reshape(-1, 3, 8) @ (1 << np.arange(8))
    cls = num(*R[masks].T)
    keys = SOLVED[WINGS]
    pairs = np.full((6, 6), -1)
    pairs[keys[:, 0], keys[:, 1]] = np.arange(24)
    idx = states[:, WINGS]
    labels = pairs[idx[:, :, 0], idx[:, :, 1]]
    if not (np.sort(labels, 1) == np.arange(24)).all():
        raise ValueError("invalid wings")
    q = np.argsort(labels, 1)
    p = np.empty(q.shape, np.uint8)
    p[np.arange(len(q))[:, None], q] = np.roll(q, 12, 1)
    seed, bins = shape_index()
    shapes = bins[(signature(p) * seed) >> 52]
    return cls, q, shapes


def eligible(cube, bench):
    """Replay only gated paths staged at their last wide quarter turn."""
    saved = set()
    for b in ("flex", "reopen", "quarter", "late", "ranked-8"):
        fields = ["solution"]
        if b == "flex":
            fields = ["seed_word", "control_word", "guided_word", "reference_word"]
        with (bench / ("direct444-" + b + ".tsv")).open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                state = (
                    cube.apply(r["scramble"])
                    if "scramble" in r
                    else np.array(["URFDLB".index(v) for v in r["facelets"]], np.uint8)
                )
                for col in fields:
                    word = r[col]
                    cube.verify(state, word)
                    d = phase(cube, word)
                    _, departures, k = centre_trace(cube, state, word)
                    if (
                        departures
                        or d not in (14, 15)
                        or k > 28
                        or (d == 14 and k <= 26)
                    ):
                        continue
                    x = cube.apply(" ".join(word.split()[:d]), state)
                    saved.add((x.tobytes(), d, k))
    return sorted(saved)


def replay(cube, saved, ranks, tab):
    states, depths, ends = zip(*saved)
    c, q, shape = coordinates(
        cube, np.frombuffer(b"".join(states), np.uint8).reshape(-1, 96)
    )
    old = ranks[:, 77 * (tab["code"][c] // 48) + shape]
    new = np.stack([scores(tab, c, q, shape, j) for j in range(3)])
    for cut in CUTS:
        tighter = max(1, cut // 9)
        if tighter not in CUTS:
            continue
        a = np.ones(len(c), bool)
        b = a.copy()
        for active, j, t in (
            (np.array(depths) == 15, 1, cut),
            (np.array(depths) == 14, 2, cut),
            (np.array(ends) == 28, 2, tighter),
        ):
            a[active] &= old[j, active] < t
            b[active] &= (old[j, active] < COARSE) & (
                new[j, active] >= tab["limits"][j, t]
            )
        yield (
            cut,
            tighter,
            len(saved),
            int(a.sum()),
            int(b.sum()),
            int((a & ~b).sum()),
            int((~a & b).sum()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    cube = Cube(args.data / "geometry.json")
    saved = eligible(cube, args.bench)
    with np.load(args.data / "ranking.npz", allow_pickle=False) as base:
        ranks = base["ranks"]
    with np.load(args.data / "spatial.npz", allow_pickle=False) as weights:
        tab = dict(weights)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "cutoff",
            "at_28",
            "traces",
            "shape",
            "location",
            "shape_only",
            "location_only",
        ]
    )
    writer.writerows(replay(cube, saved, ranks, tab))


if __name__ == "__main__":
    main()
