"""Small-budget full-cube CUDA hybrid timing, independent of the G2 label search."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from finish import Beam
from learn import Net

from cuda444.look import Lookup
from cuda444.reduce import Reduce
from cuda444.stage import Stage, sync


class Fast:
    def __init__(self, cube, model):
        self.cube = cube
        self.stage = Stage(cube)
        self.red = Reduce(cube)
        self.beam = Beam(Lookup(cube, 9), Net.load(model, "cuda", cube))

    def solve(self, state):
        start = sync()
        attempts = []
        word = None
        for parts, bound, cap, width in [(8, 25, 512, 8192), (1, 26, 4096, 32768)]:
            now = sync()
            edges = self.stage.joint(state, 13, total=parts)
            stage = sync()
            pool = self.red.collect(state, edges, through=bound, cap=cap)
            reduced = sync()
            if pool:
                word = self.beam.solve(pool, width, True, 54)
                if word is not None:
                    self.cube.verify(state, word)
            attempts.append(
                {
                    "staging": stage - now,
                    "reducing": reduced - stage,
                    "finishing": sync() - reduced,
                    "roots": 0 if pool is None else len(pool.rows),
                }
            )
            if word is not None:
                break
        return {
            "word": word,
            "moves": None if word is None else len(word.split()),
            "seconds": sync() - start,
            "attempts": attempts,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("full.npy"))
    parser.add_argument("--model", type=Path, default=Path("weights.npz"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("full.jsonl"))
    args = parser.parse_args()
    states = np.load(args.inputs, allow_pickle=False)
    if not len(states) or states.shape != (len(states), 96) or states.dtype != np.uint8:
        parser.error("expected 96 facelets per row")
    torch.set_num_threads(2)
    start = time.perf_counter()
    cube = Cube(args.geometry)
    engine = Fast(cube, args.model)
    warmup = " ".join(
        cube.names[i] for i in np.random.default_rng(1409).integers(27, size=100)
    )
    engine.solve(cube.apply(warmup))
    ready = sync()
    print("full setup", ready - start, flush=True)
    successes = []
    with args.out.open("w") as f:
        for i, state in enumerate(states, 1):
            result = engine.solve(state)
            row = {
                "case": i,
                "id": hashlib.sha256(state.tobytes()).hexdigest(),
                **result,
            }
            print(json.dumps(row), file=f, flush=True)
            print("full case", i, row["moves"], row["seconds"], flush=True)
            if row["moves"] is not None:
                successes.append(row["moves"])
    elapsed = sync() - ready
    report = {
        "setup_s": ready - start,
        "warm_s": elapsed,
        "cases": len(states),
        "solved": len(successes),
        "mean": float(np.mean(successes)) if successes else None,
        "solved_per_second": len(successes) / elapsed,
    }
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
