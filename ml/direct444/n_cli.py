"""Solve OBTM scrambles on sizes 5 and up. Return one verified JSON record per line."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from five_solve import load_solver
from five_solve import solve as solve_five
from n_front import Front
from n_generic import Generic
from n_geometry import Geometry
from n_solve import Orbits


def native_solution(exe, n, scramble):
    """Explicit, optional classical fallback using the project's benchmark CLI."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "case.txt"
        path.write_text(scramble + "\n")
        out = Path(td) / "answer.tsv"
        options = (
            [f"bench{n}", str(path), "--mode", "normal"]
            if n < 8
            else ["benchn", str(path), "--size", str(n)]
        )
        subprocess.run(
            [str(Path(exe).resolve()), *options, "--out", str(out)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        line = out.read_text().rstrip("\n").split("\t")
        if len(line) != 5 or int(line[2]) != len(line[4].split()):
            raise ValueError("invalid native response")
        return line[4]


class Solver:
    def __init__(self, n, folder, device, restarts=6, variant=""):
        if not 5 <= n <= 100:
            raise ValueError("expected a size in 5..100")
        if variant and n == 5:
            raise ValueError("variants require six or more layers")
        self.g = Geometry(n)
        self.relay = load_solver(folder, device)
        if n > 5:
            front = (
                Front(
                    self.g, self.relay, folder / f"model{n}.npz", not variant, restarts
                )
                if n in (6, 7)
                else Generic(self.g, self.relay, folder, restarts)
            )
            if variant:
                from n_relax import configure

                configure(folder, self.g, variant, {"models": {}}, front)
            self.search = Orbits(self.g, self.relay, front)

    def solve(self, scramble, widths, first=False, native=None):
        begin = time.monotonic()
        g = self.g
        root = g.apply(scramble)
        attempts = []
        best = None
        for width in widths:
            keep = max(1, min(65535, width // 32))
            if g.n == 5:
                result = solve_five(self.relay, scramble, width, keep, refine=True)
            else:
                result = self.search.solve(root, width, keep)
            attempts.append(
                {
                    "width": width,
                    "moves": result["moves"],
                    "failed": result.get("failed"),
                    "restarts": result.get("restarts"),
                }
            )
            word = result["word"]
            if word is None:
                continue
            word = g.simplify(word)
            g.verify(root, word)
            if best is None or len(word.split()) < len(best.split()):
                best = word
            if first or not best:
                break
        method = "neural" if best is not None else "miss"
        if best is None and native is not None:
            best = native_solution(native, g.n, scramble)
            g.verify(root, best)
            method = "classical fallback"
        return {
            "size": g.n,
            "word": best,
            "moves": len(best.split()) if best is not None else None,
            "method": method,
            "attempts": attempts,
            "seconds": time.monotonic() - begin,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--widths", nargs="+", type=int)
    parser.add_argument(
        "--variant",
        default="",
        help="comma-separated experimental options, e.g. axes,joint on 6x6",
    )
    parser.add_argument("--restarts", type=int, choices=range(11), default=6)
    parser.add_argument(
        "--first", action="store_true", help="stop at the first verified word"
    )
    parser.add_argument(
        "--native",
        type=Path,
        help="optional AnyCube CLI, used only if all neural attempts fail",
    )
    args = parser.parse_args()
    widths = args.widths or (
        [131072, 262144] if args.device == "cuda" else [2048, 8192]
    )
    if min(widths) < 1:
        parser.error("beam widths must be positive")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    solver = Solver(args.size, args.folder, args.device, args.restarts, args.variant)
    misses = 0
    for line in sys.stdin:
        result = solver.solve(line.strip(), widths, args.first, args.native)
        print(json.dumps(result), flush=True)
        misses += int(result["word"] is None)
    if misses:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
