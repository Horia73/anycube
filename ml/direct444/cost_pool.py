"""Sample a finite number of physical prefixes, without looking at the cost of the finish."""

import argparse
from pathlib import Path

import numpy as np
from cube import Cube


def sample(lengths, count, rng):
    n = len(lengths)
    if n == 0 or count < 1 or lengths.min() < 1 or lengths.max() > 27:
        raise ValueError("invalid number or size of reductions")
    if n <= count:
        return np.arange(n)
    # Reserve half the slots for the shortest, break ties randomly, and
    # sample the remainder uniformly without replacement.
    limit = count // 2
    border = np.partition(lengths, limit)[limit]
    short = np.flatnonzero(lengths < border)
    tied = np.flatnonzero(lengths == border)
    first = np.concatenate([short, rng.choice(tied, limit - len(short), replace=False)])
    available = np.ones(n, dtype=bool)
    available[first] = False
    extra = rng.choice(np.flatnonzero(available), count - len(first), replace=False)
    return np.sort(np.concatenate([first, extra]))


def prepare(cube, folder, count, seed, out):
    files = sorted(folder.glob("*.pool"))
    if not files:
        raise ValueError("empty pool")
    rng = np.random.default_rng(seed)
    total = 0
    kept = 0
    with out.open("w") as f:
        for path in files:
            with path.open("rb") as stream:
                root = stream.read(96).decode("ascii")
            if len(root) != 96 or set(root) != set("URFDLB"):
                raise ValueError("invalid root")
            pool = np.memmap(path, mode="r", offset=96, dtype=np.uint8).reshape(-1, 48)
            ids = sample(pool[:, 0], count, rng)
            total += len(pool)
            kept += len(ids)
            words = [root]
            for row in pool[ids]:
                n = int(row[0])
                moves = row[1 : n + 1]
                if (moves >= 36).any():
                    raise ValueError("invalid move code")
                words.append(" ".join(cube.names[i] for i in moves))
            print(*words, sep="\t", file=f, flush=True)
    print(len(files), total, kept, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--seed", type=int, default=310714)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    prepare(Cube(args.geometry), args.folder, args.count, args.seed, args.out)
