"""Find a short verified 4x4 solution. Stop early at the requested OBTM length."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from finish import Ball, Beam, Pool
from learn import Net


def generate(
    state: np.ndarray,
    generator: Path,
    through: int,
    millions: int,
    *,
    timeout: float | None = None,
) -> Pool | None:
    with tempfile.TemporaryDirectory() as tmp:
        facelets = "".join("URFDLB"[i] for i in state)
        subprocess.run(
            [generator, tmp, str(through), str(millions)],
            input=facelets + "\n",
            timeout=timeout,
            check=True,
            text=True,
        )
        path = Path(tmp) / "0000.pool"
        if path.stat().st_size == 96:
            return None
        pool = Pool(path)
        if not np.array_equal(pool.state, state):
            raise ValueError("prefixes belong to another cube")
        return pool


def solve(args: argparse.Namespace) -> str:
    cube = Cube(args.geometry)
    if args.state is not None:
        if len(args.state) != 96 or any(args.state.count(c) != 16 for c in "URFDLB"):
            raise ValueError("expected 16 stickers per colour in URFDLB order")
        state = np.array(["URFDLB".index(c) for c in args.state], dtype=np.uint8)
    else:
        state = cube.apply(args.scramble)
    best: str | None = None

    def consider(word: str, method: str) -> None:
        nonlocal best
        cube.verify(state, word)
        n = len(word.split())
        print(f"{method} {n} OBTM", file=sys.stderr)
        if best is None or n < len(best.split()):
            best = word

    def reached() -> bool:
        return best is not None and len(best.split()) <= args.target

    if np.all(state.reshape(6, 16) == state[::16, None]):
        cube.verify(state, "")
        return ""
    if args.native != "none":
        facelets = "".join("URFDLB"[i] for i in state)
        modes = ["normal", "full"] if args.native == "both" else [args.native]
        for mode in modes:
            native = subprocess.check_output(
                [args.anycube, "solve", "--state", facelets, "--mode", mode], text=True
            )
            consider(native.strip(), mode)
            if reached():
                break
    attempts = [(args.through, args.millions)]
    if args.retry:
        # Explore more ways into a shorter reduction before adding longer paths.
        attempts.append((min(25, args.through), args.retry))
    beam = None
    for attempt, (through, millions) in enumerate(attempts):
        if reached() or (attempt and best is not None and len(best.split()) <= 39):
            break
        pool = generate(state, args.generator, through, millions)
        if pool is None:
            continue
        width = args.width or (1048576 if args.device == "cuda" else 8192)
        radius = (
            args.radius
            if args.radius is not None
            else (7 if args.device == "cuda" else 5)
        )
        if beam is None:
            net = Net.load(args.model, args.device, cube)
            beam = Beam(Ball(cube, radius, args.device), net)
        for hold in range(args.holds):
            for reverse in [True, False]:
                limit = 45 if best is None else len(best.split()) - 1
                word = beam.solve(pool, width, reverse, limit, hold=hold)
                if word is not None:
                    consider(
                        word,
                        f"pass {attempt + 1} hold {hold} {'inverse' if reverse else 'forward'}",
                    )
                if reached():
                    break
            if reached():
                break
    if best is None:
        raise SystemExit("No solution found within this search. Try --native normal.")
    return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--scramble")
    source.add_argument("--state")
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--width", type=int)
    p.add_argument("--radius", type=int, choices=range(8))
    p.add_argument(
        "--target", type=int, default=38, help="stop at or below this length"
    )
    p.add_argument("--holds", type=int, default=1)
    p.add_argument(
        "--native", choices=("none", "fast", "normal", "full", "both"), default="normal"
    )
    p.add_argument("--anycube", type=Path, default=Path("target/release/anycube"))
    p.add_argument(
        "--generator", type=Path, default=Path("target/release/examples/pool444")
    )
    p.add_argument("--through", type=int, default=26)
    p.add_argument(
        "--millions", type=int, default=600, help="joint search node budget in millions"
    )
    p.add_argument(
        "--retry",
        type=int,
        default=0,
        help="if still above 39, try this many million nodes through at most 25 moves",
    )
    args = p.parse_args()
    if not 1 <= args.through <= 27 or args.millions < 1 or args.retry < 0:
        p.error("expected a reduction length in 1..27 and positive search budgets")
    if (
        args.target < 0
        or not 1 <= args.holds <= 24
        or (args.width is not None and args.width < 1)
    ):
        p.error("expected a nonnegative target, 1..24 holds and positive width")
    torch.set_num_threads(3)
    word = solve(args)
    n = len(word.split())
    outcome = "reached" if n <= args.target else "missed"
    print(f"{n} OBTM, target {args.target} {outcome}", file=sys.stderr)
    print(word)


if __name__ == "__main__":
    main()
