"""Run a 4x4 beam benchmark in resumable rounds, keeping only verified improvements."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch
from cube import Cube, Finish
from learn import Net
from search import Search


def stage(spec: str) -> tuple[int, int, int, float]:
    """Parse hold,width,branch,policy for a single parent-scored beam."""
    hold, width, branch, weight = spec.split(",")
    h, w, k, p = int(hold), int(width), int(branch), float(weight)
    if not (0 <= h < 24 and w > 0 and 1 <= k <= 27 and math.isfinite(p) and p >= 0):
        raise ValueError(f"invalid search stage {spec}")
    return h, w, k, p


def sweep(
    search: Search,
    source: Path,
    out: Path,
    stages: list[tuple[int, int, int, float]],
    budget: int,
    model_id: str,
) -> None:
    if budget < 0 or not stages:
        raise ValueError("expected a nonnegative budget and at least one stage")
    scrambles = source.read_text().splitlines()
    if not scrambles or any(not s.strip() or "\t" in s for s in scrambles):
        raise ValueError("expected one nonempty scramble per line, without answers")
    cube = search.cube
    states = [cube.apply(scramble) for scramble in scrambles]
    out.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": model_id,
        "geometry": hashlib.sha256(
            cube.raw.tobytes() + cube.frames.tobytes()
        ).hexdigest(),
        "inputs": hashlib.sha256(source.read_bytes()).hexdigest(),
        "budget": budget,
        "radius": search.table.radius,
        "stages": stages,
    }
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
    rows: list[dict] = [
        {
            "case": i,
            "baseline": None,
            "length": None,
            "solution": None,
            "evaluated": 0,
            "seconds": 0.0,
        }
        for i in range(len(states))
    ]
    for number, (hold, width, branch, weight) in enumerate(stages, 1):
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
            rec = rows[i]
            limit = budget if rec["length"] is None else rec["length"] - 1
            if limit < 0:
                continue
            start = time.monotonic()
            word, scored = search.solve(state, width, limit, branch, hold, weight, True)
            rec["seconds"] = round(rec["seconds"] + (time.monotonic() - start), 6)
            rec["evaluated"] += scored
            if word is not None:
                cube.verify(state, word)
                if len(word.split()) > limit:
                    raise ValueError("search exceeded budget")
                rec.update(solution=word, length=len(word.split()))
                improved += 1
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
    for name in ("model", "geometry", "inputs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--stage",
        action="append",
        type=stage,
        required=True,
        metavar="HOLD,WIDTH,BRANCH,POLICY",
    )
    p.add_argument("--budget", type=int, default=96)
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(3)
    table = Finish(Cube(args.geometry), args.radius)
    search = Search(table, Net.load(args.model, args.device), args.device)
    sweep(
        search,
        args.inputs,
        args.out,
        args.stage,
        args.budget,
        hashlib.sha256(args.model.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
