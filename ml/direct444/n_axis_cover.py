"""Does the frozen 8-layer matching model actually see a full 20-layer axis cover?"""

import argparse
import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch
from n_band import Band, bands
from n_generic import layers
from n_geometry import Geometry
from n_uniform import pieces


def triples():
    """Affine lines of the 3 by 3 grid over the three-element field."""
    for x in range(3):
        yield tuple(3 * x + y + 1 for y in range(3))
    for slope in range(3):
        for intercept in range(3):
            yield tuple(3 * x + (slope * x + intercept) % 3 + 1 for x in range(3))


def indices(g, cycle=False):
    if g.n != 20:
        raise ValueError("the 12-block design needs nine depths")
    blocks = list(triples())
    pairs = [p for block in blocks for p in combinations(block, 2)]
    if sorted(pairs) != list(combinations(range(1, 10), 2)):
        raise ValueError("each pair of depths must occur once")
    selections = []
    for block in blocks:
        # Cyclic orders test the other two choices of the central depth for
        # scoring only. No turn is lifted from a reordered view.
        for offset in range(3 if cycle else 1):
            cols = layers(20, *(block[offset:] + block[:offset]))
            selections.append(g.grid[:, cols][:, :, cols].ravel())
    return np.stack(selections)


def coverage(g, projected):
    small = Geometry(8)
    orbits = pieces(g)[2]
    all_sites = projected[:, small.grid[:, 1:-1, 1:-1].ravel()]
    seen = projected[:, bands(small).ravel()]
    multiplicity = np.bincount(all_sites.ravel(), minlength=len(g.home))[orbits]
    visible = np.isin(orbits, seen)
    if (
        not (multiplicity == multiplicity[:, :1]).all()
        or not (visible == visible[:, :1]).all()
    ):
        raise ValueError("an orbit was split")
    return multiplicity[:, 0], visible[:, 0]


def invisible_pair(g, projected):
    # Swap two same-sign centre colours within a single orbit. The colours
    # differ in face axis. The band predictor receives identical features.
    x = g.home.copy()
    orbit = pieces(g)[2][np.flatnonzero(coverage(g, projected)[1])[0]]
    a, b = (int(orbit[x[orbit] == colour][0]) for colour in [0, 1])
    y = x.copy()
    y[a], y[b] = x[b], x[a]
    if not np.array_equal(x[projected] < 3, y[projected] < 3):
        raise ValueError("the sign changed")
    return x, y


def wrong_axis(g, xs):
    a = g.grid[:, 1:-1, 1:-1].ravel()
    target = g.home[a] % 3
    return np.min(
        [
            np.count_nonzero(xs[:, a] % 3 != np.array(p)[target], axis=1)
            for p in permutations(range(3))
        ],
        axis=0,
    )


@torch.inference_mode()
def scores(g, model, projected, xs):
    # Raw frozen band score and a diagnostic that recodes an axis test
    # into the input sign channel. Neither is trained for this task.
    z = torch.tensor(xs[:, projected].reshape(-1, 384))
    parity = torch.zeros(len(z), dtype=torch.long)

    def score(y):
        values = torch.cat([model(x, parity[: len(x)])[0] for x in y.split(1024)])
        return values.reshape(len(xs), -1).sum(1).numpy()

    raw = score(z)
    recoded = sum(score(((z % 3 != axis) * 3).byte()) for axis in range(3))
    return raw, recoded, wrong_axis(g, xs)


def paths(file, g):
    with file.open() as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    for row in records:
        root = np.array(["URFDLB".index(c) for c in row["facelets"]], np.uint8)
        for key, prefix in [("native", "classical_prefix"), ("full", "full_prefix")]:
            word = row[key + "_word"]
            g.verify(root, word)
            x = root
            points = [root]
            cut = int(row[prefix])
            for i, token in enumerate(word.split()[:cut], 1):
                x = g.apply(token, x)
                if i % 16 == 0:
                    points.append(x)
            yield row["case"], key, cut, np.stack(points)


def paired_results(paths):
    """Compare equal nonzero depths on the two recorded paths per input."""
    for pair in paths.values():
        (a, x), (b, y) = sorted(pair, key=lambda item: item[0])
        if a == b:
            raise ValueError("the two paths must differ in prefix length")
        n = min(x.shape[1], y.shape[1])
        yield x[:, 1:n] - y[:, 1:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    g = Geometry(20)
    projected = indices(g)
    cycled = indices(g, cycle=True)
    repeat, visible = coverage(g, projected)
    print(
        "orbit multiplicities",
        np.unique(repeat, return_counts=True),
        "seen",
        visible.sum(),
        "cycled",
        coverage(g, cycled)[1].sum(),
    )
    with np.load(args.weights, allow_pickle=False) as archive:
        model = Band.load(Geometry(8), "8", archive).eval()
    pair = np.stack(invisible_pair(g, projected))
    raw, _, err = scores(g, model, projected, pair)
    print("same score", raw, "different errors", err)
    groups = []
    pairs: dict = {}
    keys = ("frozen", "recoded", "wrong_axis", "cycled")
    with args.out.open("w") as stream:
        print("case", "path", "depth", *keys, sep="\t", file=stream)
        for i, k, cut, xs in paths(args.data, g):
            values = np.stack(
                (*scores(g, model, projected, xs), scores(g, model, cycled, xs)[1] / 3)
            )
            for j, row in enumerate(values.T):
                print(i, k, 16 * j, *(f"{v:.4f}" for v in row), sep="\t", file=stream)
            groups.append(np.diff(values, axis=1))
            pairs.setdefault(i, []).append((cut, values))
    deltas = np.concatenate(groups, axis=1)
    duels = list(paired_results(pairs))
    for label, arr in [
        ("progress", deltas),
        ("paired", np.concatenate(duels, axis=1)),
        ("first 384", np.concatenate([x[:, :24] for x in duels], axis=1)),
    ]:
        for name, d in zip(keys, arr, strict=True):
            print(
                label,
                name,
                len(d),
                int((d < 0).sum()),
                int((d == 0).sum()),
                int((d > 0).sum()),
            )


if __name__ == "__main__":
    main()
