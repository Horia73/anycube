"""Generate near-finish controls and pair each one with an observed solver cost."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cost_data import read, replay
from cost_reference import score
from cube import ALLOWED, SOLVED, Cube
from endpoint_data import orbit_keys
from learn import Net
from opening_data import facelets


def walks(cube, seed=441851, size=32768):
    rng = np.random.default_rng(seed)
    state = np.broadcast_to(SOLVED, (size, 96)).copy()
    previous = np.full(size, 27)
    target = rng.integers(7, 18, size)
    for step in range(17):
        move = (rng.random((size, 18)) * ALLOWED[previous, :18]).argmax(1)
        ids = np.flatnonzero(target > step)
        state[ids] = np.take_along_axis(state[ids], cube.raw[move[ids]], axis=1)
        previous = move
    return state, target


def collect(args, cube, states):
    raw = bytearray()
    costs = []
    for (i, state), (j, root, end, word, suffix, block) in zip(
        enumerate(states), read(args.input), strict=True
    ):
        if i != j or word or root != end or not np.array_equal(state, facelets(root)):
            raise ValueError("unmatched control position")
        replay(cube, state, end, word, suffix)
        raw.extend(block)
        costs.append(len(suffix.split()))
    keys = orbit_keys(cube, states)
    ids = np.sort(np.unique(keys, return_index=True)[1])
    protected = np.vstack(
        [
            np.load(args.data, allow_pickle=False)["ends"],
            *[np.stack([facelets(t[2]) for t in read(path)]) for path in args.exclude],
            np.stack([facelets(s) for s in args.faces.read_text().splitlines()]),
        ]
    )
    if np.isin(keys, orbit_keys(cube, protected)).any():
        raise ValueError("walk overlaps with the existing study")
    x = np.frombuffer(raw, np.uint8).reshape(-1, 6, 8, 6)[ids]
    y = np.array(costs, np.int16)[ids]
    print(
        "verified walks", len(y), "costs", np.unique(y, return_counts=True), flush=True
    )
    frozen = Net.load(args.weights, "cpu", cube)

    def hint(profiles, ends):
        return score(
            cube, frozen, profiles, np.zeros(len(ends), np.int16), ends
        ).astype(np.float32)

    with np.load(args.data, allow_pickle=False) as t:
        learn = t["split"] < 2
        data = {k: t[k][learn] for k in ("x", "p", "g", "ends", "split", "y")}
    data["hint"] = hint(data["x"], data["ends"])
    np.savez_compressed(
        args.out,
        **data,
        near=x,
        near_y=y,
        near_ends=states[ids],
        near_hint=hint(x, states[ids]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+")
    parser.add_argument("--faces", type=Path)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    states, _ = walks(cube)
    if args.prepare:
        with args.out.open("w") as f:
            for x in states:
                print("".join("URFDLB"[i] for i in x), end="\t\n", file=f)
        return
    if not all([args.input, args.data, args.weights, args.exclude, args.faces]):
        parser.error(
            "provide prices, main dataset, frozen weights and excluded test endpoints"
        )
    torch.set_num_threads(2)
    collect(args, cube, states)


if __name__ == "__main__":
    main()
