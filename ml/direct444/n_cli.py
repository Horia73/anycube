"""Solve OBTM scrambles on sizes 5 and up. Return one verified JSON record per line."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
from five_solve import load_solver
from five_solve import solve as solve_five
from n_front import Front
from n_generic import Generic
from n_geometry import Geometry
from n_solve import Orbits
from n_staged import stage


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


def native_from_state(exe, g, root):
    text = "".join("URFDLB"[int(color)] for color in root)
    word = subprocess.check_output(
        [str(Path(exe).resolve()), "solve", "--size", str(g.n), "--state", text],
        text=True,
    ).strip()
    g.verify(root, word)
    return word


def parse_facelets(g, text):
    root = np.array(["URFDLB".index(c) for c in text], dtype=np.uint8)
    if not np.array_equal(np.sort(root), g.home):
        raise ValueError("expected six faces with N² stickers of each colour")
    return root


def staged_solver(search):
    """Keep the original search reusable between full and staged attempts."""
    reduced = copy(search)
    front = reduced.front = copy(search.front)
    if isinstance(front, Generic):
        front.staged = True
    else:
        front.keys = front.keys.removeprefix("laub")
    return reduced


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

    def solve(
        self, scramble, widths, first=False, native=None, hybrid=None, facelets=False
    ):
        begin = time.monotonic()
        g = self.g
        if (facelets or hybrid) and g.n < 6:
            raise ValueError("facelet and hybrid modes need six or more layers")
        root = parse_facelets(g, scramble) if facelets else g.apply(scramble)
        attempts = []
        best = None
        method = "miss"
        cut = 0
        prefix = ""
        state = root
        search = self.search if g.n > 5 else None
        if hybrid:
            baseline = native_from_state(hybrid, g, root)
            best = g.simplify(baseline)
            g.verify(root, best)
            method = "classical"
            if best:
                cut, state = stage(g, root, baseline)
                prefix = " ".join(baseline.split()[:cut])
                search = staged_solver(search)
        for width in widths:
            if best == "":
                break
            keep = max(1, min(65535, width // 32))
            if g.n == 5:
                result = solve_five(self.relay, scramble, width, keep, refine=True)
            else:
                assert search is not None
                result = search.solve(state, width, keep)
            attempts.append(
                {
                    "width": width,
                    "moves": cut + result["moves"]
                    if result["word"] is not None
                    else None,
                    "classical_prefix": cut,
                    "failed": result.get("failed"),
                    "restarts": result.get("restarts"),
                }
            )
            word = result["word"]
            if word is None:
                continue
            word = g.simplify((prefix + " " + word).strip())
            g.verify(root, word)
            if best is None or len(word.split()) < len(best.split()):
                best = word
                method = "hybrid" if hybrid else "neural"
            if first or not best:
                break
        if best is None and native is not None:
            best = (
                native_from_state(native, g, root)
                if facelets
                else native_solution(native, g.n, scramble)
            )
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
        "--facelets",
        action="store_true",
        help="read URFDLB colours instead of moves, N ≥ 6",
    )
    classical = parser.add_mutually_exclusive_group()
    classical.add_argument(
        "--native",
        type=Path,
        help="optional AnyCube CLI, used only if all neural attempts fail",
    )
    classical.add_argument(
        "--hybrid",
        type=Path,
        help="compare a verified native solution with a neural continuation of its centre prefix, N ≥ 6",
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
        result = solver.solve(
            line.strip(), widths, args.first, args.native, args.hybrid, args.facelets
        )
        print(json.dumps(result), flush=True)
        misses += int(result["word"] is None)
    if misses:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
