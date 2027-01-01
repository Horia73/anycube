"""Spend extra time looking for a shorter word inside the three-quarter quota."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from cuda444.late import extended_partitions, late_partitions

# Starting at 16 duplicates many previous searches on the known 39s. At
# 17 skip the initial partitions used in earlier short runs. Always charge
# the leading moves, including those applied before calling the stage kernel.
PLAN = {
    "retry": ((17, 0.82), (18, 0.10), (19, 0.04), (20, 0.02), (21, 0.02)),
    "new": ((16, 0.82), (17, 0.10), (18, 0.02), (19, 0.02), (20, 0.02), (21, 0.02)),
}


def partitions(at, retry):
    if at == 16:
        # Start from the far end of the shuffled set used by the first pass.
        return (((), p) for p in reversed(tuple(late_partitions(0, 1))))
    jobs = extended_partitions(0, 1, at)
    if retry and at == 17:
        return itertools.islice(jobs, 5600, None)
    return jobs


def eligible(word, bound):
    moves = word.split()
    return (
        len(moves) <= bound
        and sum("w" in m and not m.endswith("2") for m in moves[18:]) <= 3
    )


def sweep(engine, gate, state, seconds, plan, sync):
    best = None
    stats = []
    start = end = sync()
    for at, fraction in PLAN[plan]:
        end += fraction * seconds
        gate.reset(True)
        log = {
            "at": at,
            "jobs": 0,
            "reductions": 0,
            "filtered": 0,
            "gates": gate.counts,
        }
        stats.append(log)
        for front, part in partitions(at, plan == "retry"):
            if sync() >= end or (best and len(best.split()) <= 37):
                break
            prefix = " ".join(engine.cube.names[m] for m in front)
            position = engine.cube.apply(prefix, state)
            groups = engine.stage.joint(
                position, 16, False, part, 567, True, split=True
            )
            log["jobs"] += 1

            offset = len(front)

            def scan(
                k,
                x,
                w,
                deadline,
                prefix=prefix,
                position=position,
                cost=offset,
                log=log,
            ):
                nonlocal best
                log["reductions"] += len(x)
                bound = 38 if best is None else len(best.split()) - 1
                if k + cost > bound or sync() >= deadline:
                    return
                tail = engine.improve(
                    position, {k: (x, w)}, None, bound - cost, deadline
                )
                if tail is None:
                    return
                word = (prefix + " " + tail).strip()
                engine.cube.verify(state, word)
                if not eligible(word, bound):
                    log["filtered"] += 1
                    return
                best = word
                log["hit"] = [log["jobs"], k + cost, len(word.split())]

            def long_scan(x, w, deadline, scan=scan):
                scan(29, x, w, deadline)

            # Delay the last quarter by changing the *input* to the kernel.
            # The 9-turn returns can also leave and restore the centre axes.
            entries = engine.twin.collect(
                position,
                groups,
                end,
                through=29 if at == 16 else 28 if at <= 18 else 27,
                cutoff=2,
                compact=True,
                selector=gate,
                scan_long=long_scan,
            )
            del groups
            for k in (27, 26, 28, 25, 24, 23, 22, 21, 20, 19):
                if k in entries:
                    x, w = entries[k]
                    scan(k, x, w, end)
                    del x, w
            del entries
        log["through_seconds"] = sync() - start
        if best and len(best.split()) <= 37:
            break
    return best, sync() - start, stats


def main():
    from cuda444.check_matching import test as check
    from cuda444.flex import digest, outcome, read
    from cuda444.gate import Gate
    from cuda444.matching import MatchWorker
    from cuda444.stage import sync

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--out", type=Path, default=Path("fresh.jsonl"))
    parser.add_argument("--plan", choices=PLAN, default="retry")
    parser.add_argument("--seconds", type=float, default=36)
    args = parser.parse_args()
    states = np.load(args.inputs, allow_pickle=False)
    if (
        states.ndim != 2
        or states.shape[1] != 96
        or states.dtype != np.uint8
        or not len(states)
        or not math.isfinite(args.seconds)
        or args.seconds <= 0
    ):
        parser.error("invalid positions or time")
    settings = {
        "seconds": args.seconds,
        "plan": args.plan,
        "weights": {
            name: hashlib.sha256(Path(name + ".npz").read_bytes()).hexdigest()
            for name in ("spatial", "ranking")
        },
    }
    done = read(args.out, states)
    if any(r["settings"] != settings for r in done.values()):
        raise ValueError("incompatible results")
    if len(done) == len(states):
        return
    engine = MatchWorker(Path("geometry.json"), None, Path("ranking.npz"), returns=True)
    check(engine)
    gate = Gate(engine.twin, Path("spatial.npz"))
    rng = np.random.default_rng(41345)
    warm = engine.cube.apply(
        " ".join(engine.cube.names[m] for m in rng.integers(27, size=90))
    )
    sweep(engine, gate, warm, 1.4, args.plan, sync)
    print("ready", settings, flush=True)
    for i, state in enumerate(states, 1):
        if i in done:
            continue
        word, elapsed, stats = sweep(engine, gate, state, args.seconds, args.plan, sync)
        result = outcome(engine.cube, state, word, elapsed)
        row = {
            "case": i,
            "id": digest(state),
            "settings": settings,
            "trials": stats,
            **result,
        }
        with args.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            "case",
            i,
            result["moves"],
            [(r["at"], r["jobs"], r["reductions"]) for r in stats],
            round(elapsed, 3),
            flush=True,
        )


if __name__ == "__main__":
    main()
