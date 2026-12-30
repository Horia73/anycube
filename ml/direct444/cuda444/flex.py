"""Paired pilot. All arms start with the same unassisted GPU search and timer."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from flex_score import FlexScore
from learn import Net

from cuda444.check_matching import test as check
from cuda444.matching import MatchWorker
from cuda444.reopen import check_returns
from cuda444.stage import sync


def outcome(cube, state, word, elapsed):
    if word is None:
        return {"moves": None, "solution": None, "seconds": elapsed, "quarter": None}
    cube.verify(state, word)
    moves = [cube.names.index(m) for m in word.split()]
    last = max((i for i, m in enumerate(moves, 1) if m >= 18 and m % 3 != 1), default=0)
    return {"moves": len(moves), "solution": word, "seconds": elapsed, "quarter": last}


def baseline(engine, state, seconds):
    """The existing single-worker ranked search, plus the 16-turn extension."""
    start = sync()
    seed = engine.shard(state, 0, 1, start)
    elapsed = sync() - start
    best = seed["solution"]
    joint = outcome(engine.cube, state, best, elapsed)
    joint["used"] = seed["used"]
    if best is not None and elapsed < seconds - 0.18:
        row = engine.deepen(
            state,
            0,
            1,
            start,
            None,
            seconds + 0.52,
            incumbent=best,
            quarter=16,
            pair29=True,
        )
        best = row["solution"]
    return {
        "seed": joint,
        "reference": outcome(engine.cube, state, best, sync() - start),
    }


@torch.inference_mode()
def ordered(score, x):
    device = torch.from_dlpack(x)
    values = torch.cat([score.reduced(block) for block in device.split(16384)])
    if not torch.isfinite(values).all():
        raise FloatingPointError("invalid predictions")
    return cp.from_dlpack(values.argsort())


def probe(engine, state, entries, best, deadline, score, stats):
    """Try more expensive completions first on a shortlist of promising reductions."""
    # The table handles nine final outer moves. A prefix of 24 and a
    # target of 38 leave five forward moves before the lookup.
    order = (25, 26, 24, 23, 27, 28, 22, 21, 20, 19)
    for k in order:
        if k not in entries or sync() >= deadline:
            continue
        bound = 39 if best is None else min(39, len(best.split()) - 1)
        if k > bound or bound - k > 19:
            continue
        x, w = entries[k]
        stats["roots"] += len(x)
        if score is not None and 22 <= k <= 26 and len(x) > 1:
            # Score disjoint blocks, limiting the largest model call. Retain
            # every other root behind this batch if the deadline permits.
            n = min(len(x), 98304)
            idx = ordered(score, x[:n])
            x = cp.concatenate((x[idx], x[n:]))
            w = cp.concatenate((w[idx], w[n:]))
            stats["ranked"] += n
        best = engine.improve(state, {k: (x, w)}, best, bound, deadline)
    return best


def flexible(engine, state, seed, seconds, score):
    """Return paths widen the available moves between staging and pairing."""
    start = sync()
    deadline = start + seconds - seed["seconds"] - 0.095
    best = seed["solution"]
    stats = {"parts": [], "ranked": 0, "roots": 0, "late": 0}
    order = range(27) if score is None else score.priorities(state)
    prior = set(seed["used"])
    # The standard pass has already searched most shallow continuations
    # of each visited root. Revisit those roots last for newly allowed paths.
    order = sorted(order, key=lambda p: p in prior)
    for part in order:
        if sync() > deadline - 0.077:
            break
        stats["parts"].append(part)
        groups = engine.stage.joint(state, 15, False, part, 27, True, split=True)
        # Keep the original cheap feasibility ranker in both variants.
        # The control neither scores the input with the new model nor
        # reorders the full 4x4 positions at the handoff.
        entries = engine.twin.collect(state, groups, deadline, through=27, cutoff=24)
        del groups
        for k, (_, w) in entries.items():
            if k > 17:
                last = w[:, -1]
                stats["late"] += int(cp.count_nonzero((last >= 18) & (last % 3 != 1)))
        if entries:
            best = probe(engine, state, entries, best, deadline, score, stats)
        del entries
    return dict(
        **outcome(engine.cube, state, best, seed["seconds"] + sync() - start), **stats
    )


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def read(path, states):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            item = json.loads(line)
            i = item["case"]
            if (
                not 1 <= i <= len(states)
                or i in rows
                or digest(states[i - 1]) != item["id"]
            ):
                raise ValueError("case mismatch")
            rows[i] = item
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("base", "flex"), required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--model", type=Path, default=Path("flex.npz"))
    parser.add_argument("--base", type=Path, default=Path("base.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("arms.jsonl"))
    args = parser.parse_args()
    states = np.load(args.inputs, allow_pickle=False)
    if states.ndim != 2 or states.shape[1] != 96 or states.dtype != np.uint8:
        raise ValueError("expected uint8 facelets")
    base = args.mode == "base"
    save = args.base if base else args.out
    done = read(save, states)
    if len(done) == len(states):
        return
    seeds = {} if base else read(args.base, states)
    begin = time.monotonic()
    engine = MatchWorker(
        Path("geometry.json"),
        Path("weights.npz") if base else None,
        Path("ranking.npz"),
        returns=not base,
    )
    check(engine)
    score = None
    rng = np.random.default_rng(41345)
    warm = engine.cube.apply(
        " ".join(engine.cube.names[m] for m in rng.integers(27, size=90))
    )
    if base:
        row = baseline(engine, warm, 5)
        print("warm", row["reference"]["moves"], flush=True)
    else:
        print("returns", check_returns(engine), flush=True)
        score = FlexScore(engine.cube, Net.load(args.model, "cuda", engine.cube))
        for i, record in seeds.items():
            seed = record["seed"]
            if seed["solution"] is not None:
                engine.cube.verify(states[i - 1], seed["solution"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            row = flexible(
                engine, warm, {"solution": None, "used": [], "seconds": 0}, 2.7, score
            )
        print("warm", row["moves"], row["ranked"], flush=True)
    print(
        "ready",
        args.mode,
        round(sync() - begin, 3),
        cp.cuda.runtime.memGetInfo(),
        flush=True,
    )
    for i, state in enumerate(states, 1):
        if i in done:
            continue
        record = {"case": i, "id": digest(state)}
        if base:
            record.update(baseline(engine, state, args.seconds))
            details = [record[k]["moves"] for k in ("seed", "reference")]
        else:
            seed = seeds[i]["seed"]
            for name in ("control", "guided") if i % 2 else ("guided", "control"):
                with (
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    record[name] = flexible(
                        engine,
                        state,
                        seed,
                        args.seconds,
                        score if name == "guided" else None,
                    )
            details = [
                seeds[i]["reference"]["moves"],
                record["control"]["moves"],
                record["guided"]["moves"],
                record["guided"]["ranked"],
            ]
        with save.open("a") as f:
            print(json.dumps(record, allow_nan=False), file=f)
        print(args.mode, i, *details, round(sync() - begin, 2), flush=True)
    print("complete", args.mode, flush=True)


if __name__ == "__main__":
    main()
