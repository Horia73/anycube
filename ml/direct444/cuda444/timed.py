"""Timed 4x4 solves on one CUDA GPU, including the reduction and sticker verification."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from cuda444.look import Lookup
from cuda444.reduce import Reduce
from cuda444.stage import Stage, sync
from finish import Beam, Pool
from learn import Net


class Engine:
    def __init__(self, geometry, model, radius=9):
        self.cube = Cube(geometry)
        self.stage = Stage(self.cube)
        self.red = Reduce(self.cube)
        self.beam = Beam(Lookup(self.cube, radius), Net.load(model, "cuda", self.cube))

    def solve(self, s):
        t = sync()
        state = self.cube.apply(s)
        if np.all(state.reshape(6, 16) == state[::16, None]):
            self.cube.verify(state, "")
            return {"solution": "", "moves": 0, "seconds": sync() - t}
        pairs = self.stage.joint(state, 13)
        extra = []
        for j in range(4):
            if sync() - t > 0.88:
                break
            part = self.stage.joint(state, 14, False, j, 4)
            if 14 in part:
                extra.append(part[14])
        if extra:
            pairs[14] = np.concatenate(extra)
        stage = sync() - t
        pool = self.red.collect(state, pairs, 26, False, 95000, deadline=t + 1.94)
        prep = sync() - t
        if pool is None:
            return {"solution": None, "seconds": prep}
        counts = np.bincount(pool.rows[:, 0], minlength=28).tolist()
        best = None
        steps = []
        for reverse, width, hold in [
            (True, 1048576, 0),
            (False, 1048576, 0),
            (True, 425984, 7),
        ]:
            limit = 44 if best is None else len(best.split()) - 1
            remaining = 3.56 - (sync() - t)
            if remaining < 0.24 or limit < 37:
                break
            if hold:
                if limit < 38:
                    break
                last = min(25, pool.last)
                if last < pool.first:
                    break
                pool = Pool.from_rows(pool.state, pool.rows[: pool.ends[last + 1]])
                limit = min(limit, 38)
            width = min(width, max(65536, int(remaining * 780000 // 32768) * 32768))
            word = self.beam.solve(
                pool, width, reverse, limit, hold=hold, deadline=t + 3.58
            )
            if word is not None:
                self.cube.verify(state, word)
                best = word
            steps.append(
                [
                    reverse,
                    width,
                    hold,
                    None if word is None else len(word.split()),
                    round(sync() - t, 5),
                ]
            )
        if best is not None:
            self.cube.verify(state, best)
        return {
            "solution": best,
            "moves": None if best is None else len(best.split()),
            "seconds": round(sync() - t, 6),
            "stage": round(stage, 6),
            "prep": round(prep, 6),
            "counts": counts,
            "steps": steps,
        }


def main():
    import time

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="scramble file, or - for one request per line on stdin",
    )
    p.add_argument(
        "--out", type=Path, required=True, help="new JSONL file, or - for stdout"
    )
    p.add_argument("--radius", type=int, choices=(9, 10), default=9)
    a = p.parse_args()
    torch.set_num_threads(3)
    start = time.perf_counter()
    engine = Engine(a.geometry, a.model, a.radius)
    # No input state from the timed batch participates in startup.
    warmup = " ".join(
        engine.cube.names[i] for i in np.random.default_rng(1409).integers(27, size=100)
    )
    print("loaded", sync() - start, file=sys.stderr)
    print("warmup", engine.solve(warmup), file=sys.stderr)
    print("ready", sync() - start, flush=True, file=sys.stderr)
    reader = nullcontext(sys.stdin) if str(a.inputs) == "-" else a.inputs.open()
    writer = nullcontext(sys.stdout) if str(a.out) == "-" else a.out.open("x")
    with reader as lines, writer as f:
        for i, line in enumerate(lines):
            s = line.strip()
            if any(move not in engine.cube.names for move in s.split()):
                print(
                    json.dumps({"case": i, "error": "unknown turn"}), file=f, flush=True
                )
                continue
            row = engine.solve(s)
            print(json.dumps({"case": i, "scramble": s, **row}), file=f, flush=True)
            print(
                i,
                row.get("moves"),
                round(row["seconds"], 4),
                round(row.get("prep", -1), 3),
                flush=True,
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
