"""Solve a scramble with a fixed set of verified five- or six-layer searches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from five_solve import load_solver
from n_geometry import Geometry
from six_select import build, solve_case

# Group name (in trials.json), solver, width, exit pool. First is the
# standard search. The last is the widest individual search.
PLANS = {
    5: (
        ("confirm5", "base", 262144, 4096),
        ("confirm5", "waves", 262144, 4096),
        ("wave5wide", "waves", 1048576, 32768),
        ("best5", "base", 1048576, 32768),
    ),
    6: (
        ("confirm6", "axes-sym", 131072, 4096),
        ("checkdeep", "joint-sym", 131072, 4096),
        ("mid6", "joint-sym", 524288, 16384),
        ("best6", "axes-sym", 1048576, 32768),
    ),
}


def learned_plan(n, preset):
    base, student = ("waves", "mix") if n == 5 else ("axes-sym", "adapt")
    if preset == "pair":
        return (
            ("original", base, 1048576, 32768),
            ("student", student, 1048576, 32768),
        )
    if preset == "student":
        return (("student", student, 1048576, 32768),)
    if preset == "student-table":
        return (
            ("student", student, 1048576, 32768),
            ("table", "meet-dual-" + student, 1048576, 32768),
        )
    if preset == "student-small":
        return (("student", student, 8192, 256),)
    raise ValueError("unknown self-training preset")


def combine(g, root, runs):
    """Charge the full cost even if a run fails or yields a longer word."""
    if not runs:
        raise ValueError("no attempts")
    best = None
    source = None
    for i, r in enumerate(runs):
        if r["word"] is None:
            if r.get("moves") is not None or not r.get("failed"):
                raise ValueError("invalid failure")
            continue
        if r["moves"] != len(r["word"].split()):
            raise ValueError("incorrect move count")
        g.verify(root, r["word"])
        word = g.simplify(r["word"])
        g.verify(root, word)
        if best is None or len(word.split()) < len(best.split()):
            best = word
            source = i
    return {
        "word": best,
        "moves": None if best is None else len(best.split()),
        "winner": source,
        "seconds": sum(r["seconds"] for r in runs),
        "evals": sum(r["evals"] for r in runs),
        "failed": "search" if best is None else None,
    }


def solve(folder, g, root, plan, device):
    if np.array_equal(root, g.home):
        return {
            "word": "",
            "moves": 0,
            "winner": None,
            "seconds": 0.0,
            "evals": 0,
            "failed": None,
        }
    common = load_solver(folder, device)
    engines: dict = {}
    runs = []
    for _, mode, width, keep in plan:
        if mode not in engines:
            engines[mode] = build(folder, g, common, mode)
        runs.append(solve_case(engines[mode], g.n, root, width, keep, device))
    result = combine(g, root, runs)
    result["attempts"] = [
        {
            "mode": m,
            "width": w,
            "keep": k,
            "moves": r["moves"],
            "seconds": r["seconds"],
            "failed": r.get("failed"),
        }
        for (_, m, w, k), r in zip(plan, runs, strict=True)
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(5, 6), required=True)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument(
        "--preset",
        choices=(
            "standard",
            "wide",
            "all",
            "small",
            "pair",
            "student",
            "student-small",
            "student-table",
        ),
        default="standard",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("scramble")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(3)
    g = Geometry(args.size)
    bad = set(args.scramble.split()) - set(g.names)
    if bad:
        parser.error("unrecognised turns " + " ".join(sorted(bad)))
    # Only the sticker state, never the scramble history, reaches the search.
    root = g.apply(args.scramble)
    plan: tuple[tuple[str, str, int, int], ...] = PLANS[g.n]
    if args.preset == "small":
        plan = (("small", plan[0][1], 8192, 256),)
    elif args.preset == "standard":
        plan = plan[:1]
    elif args.preset == "wide":
        plan = plan[-1:]
    elif args.preset != "all":
        plan = learned_plan(g.n, args.preset)
    result = solve(args.folder, g, root, plan, args.device)
    print(json.dumps(result, allow_nan=False))
    if result["word"] is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
