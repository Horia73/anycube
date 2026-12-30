"""One GPU 4x4 search from stickers alone, without cached first passes."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from branches import fresh
from cube import Cube
from return_bound import in_family

from cuda444.check_matching import test as check
from cuda444.flex import digest, outcome, read
from cuda444.gate import Gate
from cuda444.matching import MatchWorker
from cuda444.stage import sync


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    source.add_argument("--scramble")
    parser.add_argument("--model", type=Path, default=Path("spatial.npz"))
    parser.add_argument("--shape", action="store_true", help="use only the old gate")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("seconds must be positive and finite")
    geom = Path("geometry.json")
    if args.scramble is None:
        states = np.load(args.inputs, allow_pickle=False)
        path = args.out or Path("fresh.jsonl")
    else:
        states = Cube(geom).apply(args.scramble)[None]
        path = args.out
    if (
        states.ndim != 2
        or states.shape[1] != 96
        or states.dtype != np.uint8
        or not len(states)
    ):
        raise ValueError("need uint8 Nx96 positions")
    settings = {
        "algorithm": "single-pass-15-28-16-29",
        "location": not args.shape,
        "seconds": args.seconds,
        "model": hashlib.sha256(args.model.read_bytes()).hexdigest(),
    }
    done = read(path, states) if path else {}
    if any(item["settings"] != settings for item in done.values()):
        raise ValueError("refusing to mix settings")
    if len(done) == len(states):
        return
    engine = MatchWorker(geom, None, Path("ranking.npz"), returns=True)
    check(engine)
    gate = Gate(engine.twin, args.model)
    cube = engine.cube
    rng = np.random.default_rng(41345)
    warm = cube.apply(" ".join(cube.names[m] for m in rng.integers(27, size=90)))
    # Warm the extra late-stage index even if the first timed input uses all
    # its budget on the initial sweep.
    groups = engine.stage.joint(warm, 16, False, 71, 567, True, split=True)
    gate.reset(not args.shape)
    engine.twin.collect(
        warm,
        groups,
        sync() + 1,
        through=29,
        cutoff=2,
        compact=True,
        selector=gate,
        scan_long=lambda x, w, end: None,
    )
    del groups
    word, t, _ = fresh(engine, warm, gate, not args.shape, 1.5, sync)
    if word is not None:
        cube.verify(warm, word)
    print("ready", t, settings, flush=True)
    for i, state in enumerate(states, 1):
        if i in done:
            continue
        if (state.reshape(6, 16) == state[::16, None]).all():
            word, elapsed, stats = (
                "",
                0.0,
                {
                    "early_word": "",
                    "early_seconds": 0.0,
                    "early": {"parts": []},
                    "parts": [],
                    "changes": [],
                    "streamed": 0,
                    "gates": [],
                },
            )
        else:
            word, elapsed, stats = fresh(
                engine, state, gate, not args.shape, args.seconds, sync
            )
        if word is not None and not in_family(cube, word, 16, 29):
            raise ValueError("unexpected late path")
        row = {
            "case": i,
            "id": digest(state),
            "settings": settings,
            **stats,
            **outcome(cube, state, word, elapsed),
        }
        if path:
            with path.open("a") as f:
                print(json.dumps(row, allow_nan=False), file=f)
        print(
            "case",
            i,
            row["moves"],
            len(stats["early"]["parts"]),
            len(stats["parts"]),
            round(elapsed, 4),
            flush=True,
        )
        if args.scramble is not None:
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
