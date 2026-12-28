"""Continue one or more pools of 4x4 prefixes in a single neural beam."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from cube import SOLVED, CentreInverse, Cube, Finish
from hybrid import Frames, facelets
from learn import Net
from search import Search, input_state


def collect(state: np.ndarray, rows: list[str], trim: int) -> list[str]:
    """Validate input identity before merging or shortening incomplete paths."""
    if trim < 0:
        raise ValueError("negative trim")
    words: dict[str, None] = {}
    for row in rows:
        key, *paths = row.split("\t")
        if key != facelets(state) or not paths:
            raise ValueError("wrong or missing prefix data")
        for path in paths:
            moves = path.split()
            stem = " ".join(moves[:-trim] if trim else moves)
            words[stem] = None
    return list(words)


def compare(
    cube: Cube, state: np.ndarray, word: str | None, binary: Path | None, wide: bool
) -> str:
    """Keep the shortest verified answer. Native calls never seed the beam."""
    answers = {}
    if binary:
        command = [str(binary), "solve", "--state", facelets(state), "--mode", "normal"]
        answers["normal"] = subprocess.check_output(command, text=True).strip()
        if wide:
            flags = ["--n2", "50000", "--k3", "50000", "--joint-nodes", "120"]
            answers["wider"] = subprocess.check_output(
                command + flags, text=True
            ).strip()
    if word is not None:
        answers["beam"] = word
    if not answers:
        raise SystemExit("No solution within the beam budget.")
    for label, answer in answers.items():
        cube.verify(state, answer)
        print(f"{label} {len(answer.split())} OBTM", file=sys.stderr)
    return min(answers.values(), key=lambda s: len(s.split()))


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(3)
    cube = Cube(args.geometry)
    frames = Frames(cube)
    inverse = CentreInverse(cube) if args.inverse else None
    if args.inputs:
        raw = args.inputs.read_text().splitlines()
        if not raw or any(not x.strip() or "\t" in x for x in raw):
            raise ValueError("expected one scramble per line")
        states = [cube.apply(s) for s in raw]
    else:
        raw = [""]
        states = [input_state(args, cube)]
        if np.array_equal(cube.start(states[0])[0], SOLVED):
            print()
            return
    pools = [p.read_text().splitlines() for p in args.prefixes]
    if args.generator:
        source = "".join(facelets(s) + "\n" for s in states)
        for opts in [[], ["--wide"]] if args.wide else [[]]:
            text = subprocess.check_output(
                [args.generator, *opts], input=source, text=True
            )
            pools.append(text.splitlines())
    if not pools or any(len(pool) != len(states) for pool in pools):
        raise ValueError("one prefix record per input required")
    search = Search(
        Finish(cube, args.radius),
        Net.load(args.model, args.device, cube),
        args.device,
        history=args.history,
        cache=True,
        mirror=args.mirror,
    )
    records: list[dict] = []
    words = []
    for i, state in enumerate(states[: args.limit]):
        t = time.monotonic()
        starts = collect(state, [pool[i] for pool in pools], args.trim)
        word, scored = search.solve(
            state,
            args.width,
            args.budget,
            args.branch,
            args.hold,
            args.policy,
            True,
            prefixes=starts,
            inverse=inverse,
        )
        if word is not None:
            word = frames.compact(word)
            cube.verify(state, word)
            words.append(raw[i] + "\t" + word + "\n")
        elapsed = round(time.monotonic() - t, 6)
        length = len(word.split()) if word is not None else None
        rec = {
            "case": i,
            "baseline": None,
            "solution": word,
            "length": length,
            "seconds": elapsed,
            "evaluated": scored,
            "prefixes": len(starts),
        }
        records.append(rec)
        print(i, len(starts), length, elapsed, file=sys.stderr, flush=True)
    if not args.inputs:
        print(compare(cube, states[0], word, args.anycube, args.wide))
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".tsv").write_text("".join(words))
    args.out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    solved = [len(w.split("\t")[1].split()) for w in words]
    print(
        json.dumps(
            {
                "cases": len(records),
                "solved": len(solved),
                "mean_solved": mean(solved) if solved else None,
                "mean_seconds": mean(float(r["seconds"]) for r in records),
            }
        )
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["geometry", "model"]:
        p.add_argument("--" + key, type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--scramble")
    source.add_argument("--state")
    p.add_argument("--out", type=Path)
    p.add_argument("--prefixes", type=Path, action="append", default=[])
    p.add_argument(
        "--generator", type=Path, help="path to the native prefix444 executable"
    )
    p.add_argument("--wide", action="store_true", help="also generate the larger pool")
    p.add_argument(
        "--anycube",
        type=Path,
        help="also try native solutions on one input and keep the shortest",
    )
    p.add_argument(
        "--trim", type=int, default=1, help="discard the last N moves of each prefix"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--hold", type=int, default=0, choices=range(24))
    p.add_argument("--width", type=int, default=65536)
    p.add_argument("--budget", type=int, default=64)
    p.add_argument("--radius", type=int, default=5)
    p.add_argument("--history", type=float, default=0.65)
    p.add_argument("--branch", type=int, default=12, choices=range(1, 28))
    p.add_argument("--policy", type=float, default=0.25)
    p.add_argument("--mirror", action="store_true")
    p.add_argument(
        "--inverse",
        action="store_true",
        help="search backwards from uniform centres with --trim 0",
    )
    args = p.parse_args()
    if bool(args.out) != bool(args.inputs):
        p.error("--inputs and --out are required together")
    if args.inputs and args.anycube:
        p.error("--anycube is only available for --scramble or --state")
    if not args.prefixes and not args.generator:
        p.error("specify --prefixes or --generator")
    if args.wide and not args.generator:
        p.error("--wide requires --generator")
    if args.inverse and args.trim:
        p.error("--inverse requires --trim 0")
    if (
        args.width < 1
        or args.budget < 0
        or args.trim < 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("invalid size, limit, trim or budget")
    run(args)


if __name__ == "__main__":
    main()
