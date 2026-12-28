"""Run a 4x4 beam benchmark in resumable rounds, keeping only verified improvements."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from cube import Cube, Finish
from learn import Net
from search import Search, input_state

Stage = tuple[int, int, int, float]
# Prefixes of this schedule have measured speed and length on the same inputs.
SCHEDULE: list[Stage] = [
    (0, 65536, 12, 0.25),
    (0, 262144, 12, 0.25),
    (1, 262144, 12, 0.25),
    (2, 262144, 12, 0.25),
    (3, 262144, 12, 0.25),
    (4, 524288, 12, 0.25),
    (5, 262144, 12, 0.45),
]


def stage(spec: str) -> Stage:
    """Parse hold,width,branch,policy for a single parent-scored beam."""
    hold, width, branch, weight = spec.split(",")
    h, w, k, p = int(hold), int(width), int(branch), float(weight)
    if not (0 <= h < 24 and w > 0 and 1 <= k <= 27 and math.isfinite(p) and p >= 0):
        raise ValueError(f"invalid search stage {spec}")
    return h, w, k, p


def attempt(case: int) -> dict:
    return {
        "case": case,
        "baseline": None,
        "length": None,
        "solution": None,
        "evaluated": 0,
        "seconds": 0.0,
    }


def improve(
    search: Search, state: np.ndarray, rec: dict, spec: Stage, budget: int
) -> bool:
    limit = budget if rec["length"] is None else rec["length"] - 1
    if limit < 0:
        return False
    hold, width, branch, weight = spec
    start = time.monotonic()
    word, scored = search.solve(state, width, limit, branch, hold, weight, True)
    rec["seconds"] = round(rec["seconds"] + (time.monotonic() - start), 6)
    rec["evaluated"] += scored
    if word is None:
        return False
    search.cube.verify(state, word)
    if len(word.split()) > limit:
        raise ValueError("search exceeded budget")
    rec.update(solution=word, length=len(word.split()))
    return True


def try_models(
    models: tuple[Search, ...],
    state: np.ndarray,
    rec: dict,
    spec: Stage,
    budget: int,
    first_hit: bool,
) -> bool:
    """Run separate beams. Every new model must beat the best actual path."""
    changed = False
    for model in models:
        if rec["length"] == 0 or (first_hit and rec["solution"] is not None):
            break
        if improve(model, state, rec, spec, budget):
            changed = True
    return changed


def single(
    search: Search,
    state: np.ndarray,
    stages: list[Stage],
    budget: int,
    first_hit: bool = False,
    others: tuple[Search, ...] = (),
) -> None:
    rec = attempt(0)
    for number, spec in enumerate(stages, 1):
        if try_models((search, *others), state, rec, spec, budget, first_hit):
            print(
                f"Round {number}, {rec['length']} OBTM, {rec['seconds']:.3f} s",
                file=sys.stderr,
            )
        if rec["length"] == 0 or (first_hit and rec["solution"] is not None):
            break
    if rec["solution"] is None:
        raise SystemExit("No direct solution found in budget.")
    print(rec["solution"])


def sweep(
    search: Search,
    source: Path,
    out: Path,
    stages: list[Stage],
    budget: int,
    model_id: str | list[str],
    first_hit: bool = False,
    others: tuple[Search, ...] = (),
) -> None:
    if budget < 0 or not stages:
        raise ValueError("expected a nonnegative budget and at least one stage")
    if others and (not isinstance(model_id, list) or len(model_id) != 1 + len(others)):
        raise ValueError("expected one ID per model")
    scrambles = source.read_text().splitlines()
    if not scrambles or any(not s.strip() or "\t" in s for s in scrambles):
        raise ValueError("expected one nonempty scramble per line, without answers")
    cube = search.cube
    states = [cube.apply(scramble) for scramble in scrambles]
    out.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "model": model_id,
        "geometry": hashlib.sha256(
            cube.raw.tobytes() + cube.frames.tobytes()
        ).hexdigest(),
        "inputs": hashlib.sha256(source.read_bytes()).hexdigest(),
        "budget": budget,
        "radius": search.table.radius,
        "stages": stages,
    }
    if search.history:
        metadata["history"] = search.history
    if search.mirror:
        metadata["mirror"] = True
    if search.cache:
        metadata["cache"] = True
    if first_hit:
        metadata["first_hit"] = True
    manifest = out / "settings.json"
    settings = json.dumps(metadata, sort_keys=True, indent=2) + "\n"
    if manifest.exists():
        if manifest.read_text() != settings:
            raise ValueError("different experiment already exists in this directory")
    else:
        if any(out.iterdir()):
            raise ValueError("cannot resume a directory without settings")
        manifest.with_suffix(".tmp").write_text(settings)
        manifest.with_suffix(".tmp").replace(manifest)
    rows = [attempt(i) for i in range(len(states))]
    for number, spec in enumerate(stages, 1):
        path = out / f"{number:02d}"
        path.mkdir(exist_ok=True)
        results = path / (source.stem + ".jsonl")
        words = path / (source.stem + ".tsv")
        if results.exists():
            previous = [json.loads(line) for line in results.read_text().splitlines()]
            if len(previous) != len(states):
                raise ValueError(f"incomplete round {number}")
            for i, rec in enumerate(previous):
                word = rec["solution"]
                n = len(word.split()) if word is not None else None
                bound = rows[i]["length"]
                if (
                    rec["case"] != i
                    or n != rec["length"]
                    or (n is not None and n > budget)
                    or (bound is not None and (n is None or n > bound))
                    or (first_hit and bound is not None and rec != rows[i])
                ):
                    raise ValueError(f"inconsistent round {number} at case {i}")
                if word is not None:
                    cube.verify(states[i], word)
            expected = [
                s + "\t" + r["solution"]
                for s, r in zip(scrambles, previous)
                if r["solution"] is not None
            ]
            if words.read_text().splitlines() != expected:
                raise ValueError(f"inconsistent solution file in round {number}")
            rows = previous
            continue
        improved = 0
        for i, state in enumerate(states):
            improved += try_models(
                (search, *others), state, rows[i], spec, budget, first_hit
            )
        # The JSONL file is the commit point. A preemption can cost at most one round.
        tmp = results.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
        words.write_text(
            "".join(
                s + "\t" + r["solution"] + "\n"
                for s, r in zip(scrambles, rows)
                if r["solution"] is not None
            )
        )
        tmp.replace(results)
        lengths = [r["length"] for r in rows if r["length"] is not None]
        print(
            json.dumps(
                {
                    "round": number,
                    "solved": len(lengths),
                    "improved": improved,
                    "mean_solved": mean(lengths) if lengths else None,
                    "mean_seconds": mean(r["seconds"] for r in rows),
                }
            ),
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "geometry"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--also-model",
        type=Path,
        action="append",
        default=[],
        help="try a separate beam with another model at each stage (repeatable)",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--scramble")
    source.add_argument("--state", help="96 stickers in URFDLB order")
    p.add_argument("--out", type=Path, help="directory for resumable batch runs")
    plan = p.add_mutually_exclusive_group(required=True)
    plan.add_argument(
        "--stage",
        action="append",
        type=stage,
        metavar="HOLD,WIDTH,BRANCH,POLICY",
    )
    plan.add_argument(
        "--rounds",
        type=int,
        choices=range(1, len(SCHEDULE) + 1),
        help="run the first N rounds of the benchmark schedule",
    )
    p.add_argument("--budget", type=int, default=96)
    p.add_argument(
        "--first-hit",
        action="store_true",
        help="only try later stages on positions still unsolved within the budget",
    )
    p.add_argument("--radius", type=int, default=5)
    p.add_argument(
        "--cache",
        action="store_true",
        help="use a bounded table of previously seen fingerprints",
    )
    p.add_argument(
        "--mirror",
        action="store_true",
        help="average predictions with the reflected state",
    )
    p.add_argument(
        "--history",
        type=float,
        default=0.0,
        help="discount for accumulated move penalties",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if (args.inputs is None) != (args.out is None):
        p.error("--inputs and --out must be used together")
    if args.budget < 0:
        p.error("expected a nonnegative budget")
    stages = args.stage or SCHEDULE[: args.rounds]
    torch.set_num_threads(3)
    table = Finish(Cube(args.geometry), args.radius)
    paths = [args.model, *args.also_model]
    search, *rest = (
        Search(
            table,
            Net.load(path, args.device, table.cube),
            args.device,
            history=args.history,
            mirror=args.mirror,
            cache=args.cache,
        )
        for path in paths
    )
    if args.inputs is None:
        single(
            search,
            input_state(args, search.cube),
            stages,
            args.budget,
            args.first_hit,
            tuple(rest),
        )
        return
    ids = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    sweep(
        search,
        args.inputs,
        args.out,
        stages,
        args.budget,
        ids if rest else ids[0],
        args.first_hit,
        tuple(rest),
    )


if __name__ == "__main__":
    main()
