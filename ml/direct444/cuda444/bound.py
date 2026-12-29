"""Exclude short solutions on each input with a full-cube 7+7 search."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from certify import check_moves
from cube import Cube
from distance import pair_rules


def check_index(index):
    """Check that the canonical path layers and halves fit the CUDA counters."""
    if len(index.sites) != 96 or index.max_scan != 4 or index.fanout != 28:
        raise ValueError("the bound needs the unrestricted full-cube index")
    check_moves(index.cube)
    pair_rules(index.move)
    if [len(a) for a in index.paths] != [1, 27, 567, 11745, 243486]:
        raise RuntimeError("unexpected path counts")
    if index.n != 12340 or index.n**2 >= len(index.table):
        raise RuntimeError("invalid index capacity")


def exclude(index, roots, through):
    """An incomplete scan can never establish a lower bound."""
    if not 0 <= through <= 7 or len(roots) != 1:
        raise ValueError("expected one state and 0 to 7 forward turns")
    probes = 0
    for d in range(through + 1):
        checked = 0
        for matches, n, _ in index.solve(roots, d, 1 << 26):
            if matches:
                return None
            if int(index.count[0]) > len(index.out):
                raise OverflowError("truncated half-path matches")
            checked += n
        k = min(index.max_scan, d)
        expected = len(index.paths[k]) * len(index.paths[d - k])
        if checked != expected:
            raise RuntimeError("incomplete forward search")
        probes += checked
    return probes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--forward", type=int, default=7, choices=range(8))
    args = p.parse_args()
    import cupy as cp

    from cuda444.radius import Radius

    c = Cube(args.geometry)
    r = Radius(c, full_cube=True)
    check_index(r)
    rng = np.random.default_rng(21638)
    # Known paths crossing each possible join depth must never be excluded.
    for depth in range(7, 8 + args.forward):
        s = " ".join(c.names[m] for m in rng.integers(27, size=depth))
        x, _ = c.start(c.apply(s))
        if exclude(r, cp.asarray(x[None]), depth - 7) is not None:
            raise RuntimeError("positive control failed")
    print("full-cube bound checks passed", file=sys.stderr, flush=True)
    for i, line in enumerate(args.inputs.read_text().splitlines()):
        s = line.strip()
        start = time.perf_counter()
        x, _ = c.start(c.apply(s))
        probes = exclude(r, cp.asarray(x[None]), args.forward)
        bound = 0 if probes is None else 8 + args.forward
        print(
            json.dumps(
                {
                    "case": i,
                    "scramble": s,
                    "lower": bound,
                    "probes": probes,
                    "seconds": round(time.perf_counter() - start, 6),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
