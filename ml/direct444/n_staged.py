"""Identify the first all-axes staging in a reference, for a hybrid control."""

import argparse
from pathlib import Path

import numpy as np
from n_data import SIZES
from n_geometry import Geometry
from n_report import reference


def stage(g, root, word):
    n = g.n
    x = root
    ct = g.grid[:, 1:-1, 1:-1].reshape(6, -1)
    for i, token in enumerate(["", *word.split()]):
        if i:
            x = g.apply(token, x)
        axis = x[ct] % 3
        if not (axis == axis[:, :1]).all():
            continue
        for color in g.colors if n % 2 == 0 else g.colors[:1]:
            if (color[axis[:, 0]] % 3 != np.arange(6) % 3).any():
                continue
            y = color[x].astype(np.uint8)
            if all(g.sign(y, k) == 0 for k in range(1, n // 2)):
                return i, y
    raise ValueError("the reference contains no staging")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    for n in SIZES:
        g = Geometry(n)
        entries = reference(args.references, n, "first")
        if n < 8:
            entries += reference(args.references, n, "second")
        lengths = []
        states = []
        for start, _, word in entries:
            x = g.apply(start)
            g.verify(x, word)
            cut, y = stage(g, x, word)
            g.verify(y, " ".join(word.split()[cut:]))
            lengths.append(cut)
            states.append(y)
        np.save(args.folder / f"staged{n}.npy", np.stack(states))
        print(n, len(states), np.mean(lengths), min(lengths), max(lengths))


if __name__ == "__main__":
    main()
