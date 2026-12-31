"""Solve a fresh 6x6, then reuse only paths generated for that same input.

The optional second conventional search is a comparator. Its word never
enters the polishing search. Record the time and answer of every pass.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import six_joint_finish
import six_recycle
import six_rewrite
import torch
from five_solve import load_solver
from n_geometry import Geometry
from n_uniform import facelets
from six_select import build, solve_case

WIDTH = 1048576


def record(g, root, log, key, word, seconds):
    if word is None:
        raise ValueError(f"{key} did not solve")
    g.verify(root, word)
    log[key] = {"word": word, "moves": len(word.split()), "seconds": seconds}


def pack(g, root, case, words):
    for word in words:
        g.verify(root, word)
    choices = sorted(dict.fromkeys(words), key=lambda w: len(w.split()))
    return {
        "case": case,
        "facelets": facelets(root),
        "moves": len(choices[0].split()),
        "word": choices[0],
        "other": choices[1:],
    }


class Solver:
    def __init__(self, folder, device="cuda", control=False):
        self.g = Geometry(6)
        self.device = device
        base = load_solver(folder, device)
        self.primary = build(folder, self.g, base, "relay-adapt")
        self.control = build(folder, self.g, base, "axes-sym") if control else None
        self.lifter = six_rewrite.build(folder, device, "c")
        self.pool = six_recycle.load(folder, device)
        self.joint = six_joint_finish.load(folder, device, 6 if device == "cuda" else 3)

    @torch.inference_mode()
    def solve(self, root, case=0, width=WIDTH):
        if not 128 <= width <= WIDTH:
            raise ValueError("use width 128..1048576")
        g = self.g
        entries: dict = {}
        result = {
            "case": case,
            "facelets": facelets(root),
            "width": width,
            "steps": entries,
        }
        run = solve_case(self.primary, 6, root, width, width // 32, self.device)
        record(g, root, entries, "initial", run["word"], run["seconds"])
        words = [run["word"]]
        seed = pack(g, root, case, words)
        for k, bits, rewind, divisor in (("wide", 17, 13, 1), ("short", 14, 11, 4)):
            w = width // divisor
            trial = six_rewrite.rewrite(
                self.lifter, seed, w, w // 32, bits=bits, rewind=rewind
            )
            word = trial["candidate_word"] or trial["word"]
            record(g, root, entries, k, word, trial["seconds"])
            words.append(word)
        pool = six_recycle.solve(
            self.pool, pack(g, root, case, words), width // 2, width // 64
        )
        record(g, root, entries, "recycle", pool["word"], pool["seconds"])
        words.append(pool["word"])
        joint = six_joint_finish.solve(
            self.joint, pack(g, root, case, words), width // 4, width // 128, 4
        )
        record(g, root, entries, "joint", joint["word"], joint["seconds"])
        result.update(
            word=joint["word"],
            moves=joint["moves"],
            seconds=sum(v["seconds"] for v in entries.values()),
        )
        if self.control is not None:
            control = solve_case(self.control, 6, root, width, width // 32, self.device)
            record(g, root, entries, "control", control["word"], control["seconds"])
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    roots = np.load(args.inputs, allow_pickle=False)
    if (
        roots.dtype != np.uint8
        or roots.shape != (len(roots), 216)
        or not np.all(np.sort(roots, axis=1) == Geometry(6).home)
    ):
        raise ValueError("expected a batch of 216 sticker positions")
    if not 0 <= args.start < len(roots) or args.count is not None and args.count <= 0:
        raise ValueError("empty input range")
    torch.set_num_threads(3)
    start = time.monotonic()
    solver = Solver(args.folder, args.device, args.control)
    print("ready", time.monotonic() - start, flush=True)
    with args.out.open("x") as stream:
        for i, x in enumerate(roots[args.start :][: args.count], args.start):
            r = solver.solve(x, i, args.width)
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            print(
                i,
                r["moves"],
                [v["moves"] for v in r["steps"].values()],
                round(r["seconds"], 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
