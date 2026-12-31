"""Solve 5x5 OBTM scrambles from stdin using the synthetic staged checkpoints."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from five import Five
from five_relay import Outer, Relay
from five_search import Index
from five_stages import ACTIONS, Stage


def load_solver(folder, device, radius=4):
    cube = Five(folder / "geometry.json")

    def load(file, keys):
        with np.load(folder / file, allow_pickle=False) as archive:
            models = {k: Stage.load(cube, k, archive).to(device) for k in keys}
        if device == "cuda":
            for model in models.values():
                model.bfloat16()
        return models

    return Relay(
        Index(cube, device, radius),
        load("stages.npz", ACTIONS),
        Outer(load("outer.npz", ["z"])["z"]),
    )


@torch.inference_mode()
def solve(solver, scramble, width, keep, refine=False):
    cube = solver.idx.cube
    x = cube.apply(scramble)
    # A long input can still be within the exact lookup radius.
    result = solver.idx.solve(solver.final, x, width, solver.idx.radius, "plain")
    if result["word"] is None:
        result = solver.solve(
            x,
            width=width,
            keep=keep,
            extra=5,
            labels=4,
            shared=True,
            frames=True,
            price=0.9,
            refine=refine,
        )
    if result["word"] is not None:
        cube.verify(x, result["word"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--width", type=int)
    parser.add_argument("--keep", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--refine",
        action="store_true",
        help="continue final paths that could improve total length",
    )
    args = parser.parse_args()
    default = 131072 if args.device == "cuda" else 2048
    width = default if args.width is None else args.width
    keep = max(1, width // 32) if args.keep is None else args.keep
    if not 1 <= keep <= width <= 524288 or args.threads < 1:
        parser.error("require 1 <= keep <= width <= 524288 and positive threads")
    torch.set_num_threads(args.threads)
    solver = load_solver(args.folder, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    for i, line in enumerate(sys.stdin, 1):
        try:
            t = time.perf_counter()
            result = solve(solver, line, width, keep, args.refine)
            if args.device == "cuda":
                torch.cuda.synchronize()
            result.update(
                seconds=time.perf_counter() - t, width=width, keep=keep, case=i
            )
        except ValueError as exc:
            result = {"case": i, "error": str(exc)}
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
