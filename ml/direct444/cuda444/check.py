"""Integration checks with a real CUDA device and a Rust-exported geometry."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED
from cuda444.stage import CT, decode, edges
from cuda444.timed import Engine
from finish import unpack


def check(engine: Engine) -> None:
    cube = engine.cube
    lookup = engine.beam.b
    rng = np.random.default_rng(550911)
    assert engine.solve("")["solution"] == ""
    # Test the boundary as well as very short paths, where a lookup can
    # produce several different solutions of the same state.
    for depth in range(lookup.radius + 1):
        for _ in range(4):
            x = SOLVED.copy()
            last = 27
            for _ in range(depth):
                last = int(rng.choice(np.flatnonzero(ALLOWED[last, :18])))
                x = x[cube.raw[last]]
            batch = torch.tensor(x[None], device="cuda")
            hit = lookup.match(batch, lookup.hashes(batch))
            assert hit is not None
            row, moves = hit
            assert row == 0 and len(moves) <= depth
            for m in moves:
                x = x[cube.raw[m]]
            np.testing.assert_array_equal(x, SOLVED)

    s = " ".join(cube.names[i] for i in rng.integers(27, size=100))
    state = cube.apply(s)
    groups = engine.stage.joint(state, 13)
    # The four jobs must cover disjoint first moves.
    first: set[int] = set()
    for part in range(4):
        rows = engine.stage.joint(state, 14, chunk=part, total=4)[14]
        ids = set(decode(rows, 14)[:, 0].tolist())
        assert not first.intersection(ids)
        first.update(ids)
    assert len(first) == 27
    for d, group in groups.items():
        if not len(group):
            continue
        path = decode(group, d)
        after = engine.red.replay(state, path).get()
        assert np.all(np.ptp((after[:, CT] % 3).reshape(-1, 3, 8), axis=2) == 0)
        low = engine.stage.lows.get()[group[:, 3]]
        side = (low[:, None] >> np.arange(24)) & 1
        ordered = np.take_along_axis(side, edges(after).argsort(1), axis=1)
        assert np.all(ordered[:, :12] != ordered[:, 12:])
        assert np.all(ordered[:, 12:].sum(1) % 2 == 0)

    pool = engine.red.collect(state, groups, 25)
    assert pool is not None
    for d in np.unique(pool.rows[:, 0]):
        rows = pool.rows[pool.rows[:, 0] == d]
        after = engine.red.replay(state, rows[:, 1 : 1 + int(d)]).get()
        color_map = after[:, 5::16]
        fixed = color_map.argsort(1)[np.arange(len(rows))[:, None], after]
        np.testing.assert_array_equal(fixed, unpack(rows[:, 28:], False))
    result = engine.solve(s)
    assert result["solution"] and len(result["solution"].split()) == result["moves"]
    cube.verify(state, result["solution"])
    print("ok", lookup.radius, len(pool.rows), result["moves"], result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--radius", type=int, choices=(9, 10), default=9)
    args = p.parse_args()
    torch.set_num_threads(3)
    check(Engine(args.geometry, args.model, args.radius))
