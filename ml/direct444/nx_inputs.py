"""Direct piece panels for NxN, plus the first staged state of each CPU reference."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from five_stages import MID, WINGS5
from five_uniform import sample, sign
from n_geometry import Geometry
from n_staged import stage
from n_uniform import direct, facelets

COUNTS = {
    5: 32,
    6: 32,
    7: 6,
    8: 8,
    9: 6,
    10: 8,
    12: 6,
    15: 4,
    20: 6,
    24: 2,
    28: 2,
    32: 2,
}
SEED = 89071000
CONFIRM_SEED = 90331120
CONFIRM_COUNT = 4


def odd(g, count, seed):
    """Fixed central stickers, combined corner/edge parity and legal orientations."""
    n = g.n
    if n % 2 == 0 or n < 5:
        raise ValueError("use odd N from five")
    rng = np.random.default_rng(seed)
    a = g.grid
    triples = g.frames[:, [a[0, -1, -1], a[1, 0, 0], a[2, 0, -1]]]
    corners = triples[triples.argmin(1) == 0]
    wings = np.stack([g.project(i)[WINGS5] for i in range(1, n // 2)])
    middle = g.project(1)[MID]
    fixed = a[:, n // 2, n // 2]
    centres = np.setdiff1d(a[:, 1:-1, 1:-1].ravel(), fixed)
    orbits = np.unique(np.sort(g.frames[:, centres].T, axis=1), axis=0)
    indices = np.concatenate(
        [x.ravel() for x in (corners, wings, middle, fixed, orbits)]
    )
    if not np.array_equal(np.sort(indices), np.arange(len(g.home))):
        raise ValueError("incomplete cubie partition")
    result = []
    for _ in range(count):
        x = g.home.copy()
        p = rng.permutation(8)
        twists = rng.integers(3, size=8)
        twists[-1] = -twists[:-1].sum() % 3
        cols = (np.arange(3)[None, :] + twists[:, None]) % 3
        x[corners] = g.home[corners[p[:, None], cols]]
        q = rng.permutation(12)
        if sign(p) != sign(q):
            q[[0, 1]] = q[[1, 0]]
        flips = rng.integers(2, size=12)
        flips[-1] = flips[:-1].sum() % 2
        x[middle] = g.home[middle[q[:, None], np.arange(2)[None] ^ flips[:, None]]]
        for layer in wings:
            x[layer] = g.home[layer[rng.permutation(24)]]
        for orbit in orbits:
            x[orbit] = g.home[rng.permutation(orbit)]
        result.append(x)
    return np.stack(result)


def roots(n, count, seed):
    return (direct if n % 2 == 0 else sample if n == 5 else odd)(
        Geometry(n), count, seed
    )


def prepare(folder, n, exe, confirm=False):
    g = Geometry(n)
    out = folder / f"native{n}"
    out.mkdir(exist_ok=True, parents=True)
    if confirm and n != 20:
        raise ValueError("the independent confirmation panel is size 20")
    states = (
        roots(n, CONFIRM_COUNT, CONFIRM_SEED)
        if confirm
        else roots(n, COUNTS[n], SEED + n)
    )
    np.save(folder / f"full{n}.npy", states)
    if n < 7:
        return
    cuts = []
    for i, x in enumerate(states):
        p = out / f"{i}.word"
        if not p.exists():
            rec = subprocess.run(
                [str(exe), "solve", "--size", str(n), "--state", facelets(x)],
                check=False,
                capture_output=True,
                text=True,
            )
            if rec.returncode:
                raise RuntimeError(rec.stderr[-500:])
            g.verify(x, rec.stdout)
            p.with_suffix(".time").write_text(rec.stderr)
            p.write_text(rec.stdout)
        word = p.read_text().strip()
        g.verify(x, word)
        cut, y = stage(g, x, word)
        cuts.append(y)
        print(n, i, "length", len(word.split()), "prefix", cut, flush=True)
    np.save(folder / f"staged{n}.npy", np.stack(cuts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=list(COUNTS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--confirm", action="store_true", help="four fresh 20-layer roots")
    args = ap.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(prepare, args.folder, n, args.native, args.confirm)
            for n in ([20] if args.confirm else args.sizes)
        ]
        for job in jobs:
            job.result()
