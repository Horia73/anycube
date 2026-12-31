"""Make blind inputs from the endpoint-transfer reference positions."""

import argparse
import json
from pathlib import Path

import numpy as np
from five import CENTRES, HOME
from five_stages import wing_sign
from n_geometry import Geometry

SIZES = (6, 7, 8, 9, 10, 12, 15, 20)


def targets(folder, n):
    g = Geometry(n)
    data = (folder / f"candidates-{n}.tsv").read_text().splitlines()
    starts = [
        part[-1]
        for line in data
        if len(part := line.split("\t")) == 4 and part[0].isdigit()
    ]
    base = (folder / f"base-{n}.tsv").read_text().splitlines()
    inner = (n - 1) // 2 - 1
    for i, (start, line) in enumerate(zip(starts, base, strict=True)):
        index, lens, total, _, word = line.split("\t")
        solution = word.split()
        if int(index) != i or len(solution) != int(total):
            raise ValueError("case mismatch")
        root = g.apply(start)
        g.verify(root, word)
        stages = json.loads(lens)
        cut = sum(stages[: {6: 3, 7: 2}.get(n, 1)])
        cut = max(
            [cut]
            + [j + 1 for j, t in enumerate(solution) if g.names.index(t) // 18 > inner]
        )
        prefix = " ".join(solution[:cut])
        mid = g.apply(prefix, root)
        frame = mid[g.project(inner)[12::25]]
        if not (g.colors == frame).all(1).any():
            raise ValueError("invalid centre frame")
        normalized = frame.argsort()[mid].astype(np.uint8)
        x = normalized[g.project(inner)]
        if (x[CENTRES] % 3 != HOME[CENTRES] % 3).any() or wing_sign(x):
            raise ValueError(f"{n} case {i} is not staged")
        yield (start, prefix, word, root, normalized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for n in SIZES:
        starts, prefixes, words, roots, states = zip(
            *targets(args.folder, n), strict=True
        )
        if n < 8:
            np.save(args.out / f"full{n}.npy", np.stack(roots), allow_pickle=False)
        np.save(args.out / f"cut{n}.npy", np.stack(states), allow_pickle=False)
        with (args.out / f"reference{n}.tsv").open("w") as f:
            for a, b, c in zip(starts, prefixes, words, strict=True):
                print(a, b, c, sep="\t", file=f)
        print(
            n,
            len(starts),
            len(starts[0].split()),
            np.mean([len(t.split()) for t in prefixes]),
            np.mean([len(t.split()) for t in words]),
            flush=True,
        )


if __name__ == "__main__":
    main()
