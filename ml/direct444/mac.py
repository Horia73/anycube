"""Warm 4x4 solves on Apple silicon using the Metal model and native normal mode."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from aim import generate
from cube import Cube
from finish import Ball, Beam, Pool
from learn import Net


class MacSolver:
    """Keep weights and a small outer-turn index loaded across requests."""

    def __init__(
        self,
        geometry,
        model,
        anycube,
        generator,
        *,
        width=8192,
        radius=6,
        retry_layers=False,
    ):
        self.cube = Cube(geometry)
        self.anycube = anycube
        self.generator = generator
        if width < 1:
            raise ValueError("the beam width must be positive")
        self.width = width
        self.retry_layers = retry_layers
        self.beam = Beam(
            Ball(self.cube, radius, "cpu"), Net.load(model, "mps", self.cube)
        )

    def retry(self, state, pool, best, deadline):
        """Give each reduction length its own beam while there is time."""
        for depth in range(pool.last, pool.first - 1, -1):
            lo, hi = pool.ends[depth : depth + 2]
            if hi <= lo:
                continue
            part = Pool.from_rows(state, pool.rows[lo:hi])
            for reverse in (True, False):
                limit = min(40, len(best.split()) - 1) if best is not None else 40
                if time.perf_counter() >= deadline or limit < 0:
                    return best
                word = self.beam.solve(
                    part, self.width, reverse, limit, deadline=deadline
                )
                if word is not None:
                    self.cube.verify(state, word)
                    best = word
        return best

    def solve(self, scramble):
        started = time.perf_counter()
        state = self.cube.apply(scramble)
        if np.all(state.reshape(6, 16) == state[::16, None]):
            return {
                "moves": 0,
                "solution": "",
                "seconds": time.perf_counter() - started,
            }
        facelets = "".join("URFDLB"[m] for m in state)
        candidate = None
        count = 0
        # Run the two independent paths concurrently. Stop holding the
        # native process open once a valid neural answer is available
        # and the response budget has expired.
        command = [
            self.anycube,
            "solve",
            "--state",
            facelets,
            "--mode",
            "normal",
            "--time",
            "2800",
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as native:
            try:
                try:
                    pool = generate(state, self.generator, 25, 14, timeout=2.35)
                except subprocess.TimeoutExpired:
                    pool = None
                generated = time.perf_counter()
                if pool is not None:
                    count = len(pool.rows)
                    for reverse in (True, False):
                        limit = 45 if candidate is None else len(candidate.split()) - 1
                        word = self.beam.solve(
                            pool, self.width, reverse, limit, deadline=started + 3.45
                        )
                        if word is not None:
                            self.cube.verify(state, word)
                            candidate = word
                    if self.retry_layers:
                        candidate = self.retry(state, pool, candidate, started + 3.45)
                searched = time.perf_counter()
                try:
                    result = native.communicate(
                        timeout=max(0.01, started + 3.78 - searched)
                    )[0]
                except subprocess.TimeoutExpired:
                    if candidate is not None:
                        native.kill()
                    result = native.communicate()[0]
            finally:
                if native.poll() is None:
                    native.kill()
                    native.wait()
        normal = result.strip() if native.returncode == 0 else None
        if normal is not None:
            self.cube.verify(state, normal)
        words = [w for w in (normal, candidate) if w is not None]
        if not words:
            raise RuntimeError("no verified solution")
        solution = min(words, key=lambda w: len(w.split()))
        return {
            "moves": len(solution.split()),
            "solution": solution,
            "seconds": time.perf_counter() - started,
            "pool": count,
            "generation_seconds": generated - started,
            "beam_seconds": searched - generated,
            "normal": normal,
            "neural": candidate,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--anycube", type=Path, default=Path("target/release/anycube"))
    parser.add_argument(
        "--generator", type=Path, default=Path("target/release/examples/pool444")
    )
    parser.add_argument("--width", type=int, default=8192)
    parser.add_argument("--radius", type=int, default=6, choices=range(7))
    parser.add_argument(
        "--retry-layers",
        action="store_true",
        help="retry individual lengths in the remaining time",
    )
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("this experiment requires PyTorch with Metal support")
    torch.set_num_threads(3)
    start = time.perf_counter()
    solver = MacSolver(**vars(args))
    print("ready", time.perf_counter() - start, file=sys.stderr, flush=True)
    for i, line in enumerate(sys.stdin):
        row = solver.solve(line.strip())
        print(json.dumps(dict(case=i, scramble=line.strip(), **row)), flush=True)


if __name__ == "__main__":
    main()
