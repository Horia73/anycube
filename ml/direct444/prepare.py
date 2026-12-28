"""Write fixed eval-only positions and a paired baseline from the existing 4x4 corpus."""

import argparse
from pathlib import Path

import numpy as np
from cube import ALLOWED, SOLVED, Cube


def prepare(out: Path, n: int, seed: int) -> None:
    cube = Cube(out / "geometry.json")
    rng = np.random.default_rng(seed)
    for length in (8, 12, 16, 20, 24, 28, 32, 36):
        with (out / f"walk{length}.txt").open("w") as f:
            for _ in range(n):
                path = []
                last = 27
                for _ in range(length):
                    last = int(rng.choice(np.flatnonzero(ALLOWED[last])))
                    path.append(last)
                word = cube.format(path, 0)
                state = SOLVED
                for m in path:
                    state = state[cube.perm[m]]
                np.testing.assert_array_equal(cube.start(cube.apply(word))[0], state)
                print(word, file=f)
    scrambles = Path("bench/scrambles-1000.txt").read_text().splitlines()
    results = Path("bench/default-results.tsv").read_text().splitlines()
    if not 1 <= n <= min(len(scrambles), len(results)):
        raise ValueError("invalid case count")
    with (out / "long.txt").open("w") as f:
        for i in range(n):
            line = results[i].split("\t")
            state = cube.apply(scrambles[i])
            if (
                int(line[0]) != i
                or "".join("URFDLB"[c] for c in state) != line[-2]
                or len(line[-1].split()) != int(line[5])
            ):
                raise ValueError(f"baseline mismatch at row {i}")
            cube.verify(state, line[-1])
            print(scrambles[i], line[-1], sep="\t", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=938437)
    args = p.parse_args()
    prepare(args.out, args.count, args.seed)
