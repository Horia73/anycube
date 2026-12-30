"""Paired GPU continuation from shared saved first passes without reading later solutions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from branches import search
from flex_report import verify

from cuda444.check_matching import test as check
from cuda444.flex import digest, outcome, read
from cuda444.gate import Gate
from cuda444.matching import MatchWorker
from cuda444.reopen import check_returns
from cuda444.spatial import CUTS
from cuda444.stage import sync


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--seeds", type=Path, default=Path("seeds.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("pairs.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("spatial.npz"))
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--cutoff", type=int, choices=CUTS, default=4)
    parser.add_argument("--through", type=int, choices=(27, 28), default=28)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.through == 28 and max(1, args.cutoff // 9) not in CUTS:
        parser.error(
            "--through 28 needs a calibrated second cutoff, use --cutoff <= 24"
        )
    states = np.load(args.inputs, allow_pickle=False)
    if states.ndim != 2 or states.shape[1] != 96 or states.dtype != np.uint8:
        raise ValueError("need uint8 Nx96 positions")
    n = args.limit or len(states)
    if not 0 < n <= len(states):
        raise ValueError("wrong number of cases")
    settings = {
        "cutoff": args.cutoff,
        "through": args.through,
        "seconds": args.seconds,
        "model": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "seeds": hashlib.sha256(args.seeds.read_bytes()).hexdigest(),
    }
    done = read(args.out, states)
    if any(item["settings"] != settings for item in done.values()):
        raise ValueError("refusing to mix settings")
    if all(i in done for i in range(1, n + 1)):
        return
    seeds = read(args.seeds, states)
    if len(seeds) != len(states):
        raise ValueError("incomplete seed file")
    engine = MatchWorker(Path("geometry.json"), None, Path("ranking.npz"), returns=True)
    for i, record in seeds.items():
        verify(engine.cube, states[i - 1], record["seed"])
    check(engine)
    gate = Gate(engine.twin, args.model)
    rng = np.random.default_rng(41345)
    warm = engine.cube.apply(
        " ".join(engine.cube.names[m] for m in rng.integers(27, size=90))
    )
    groups = engine.stage.joint(warm, 15, False, 2, 27, True, split=True)
    print("gate check", gate.check(warm, groups), flush=True)
    del groups
    print("returns", check_returns(engine), flush=True)
    for spatial in (False, True):
        s = {"used": [], "solution": None, "seconds": 0}
        w, t, _ = search(
            engine, warm, s, gate, spatial, 1.6, args.cutoff, args.through, sync
        )
        if w is not None:
            engine.cube.verify(warm, w)
        print("warm", spatial, t, flush=True)
    print("ready", settings, flush=True)
    for i, state in enumerate(states[:n], 1):
        if i in done:
            continue
        row = {"case": i, "id": digest(state), "settings": settings}
        seed = seeds[i]["seed"]
        for spatial in (False, True) if i % 2 else (True, False):
            word, elapsed, stats = search(
                engine,
                state,
                seed,
                gate,
                spatial,
                args.seconds,
                args.cutoff,
                args.through,
                sync,
            )
            name = "location" if spatial else "shape"
            row[name] = {**outcome(engine.cube, state, word, elapsed), **stats}
        with args.out.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            "case",
            i,
            seed["moves"],
            row["shape"]["moves"],
            row["location"]["moves"],
            len(row["shape"]["parts"]),
            len(row["location"]["parts"]),
            flush=True,
        )
    print("complete", n, flush=True)


if __name__ == "__main__":
    main()
