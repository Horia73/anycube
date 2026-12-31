"""Solve a facelet string or prepare batched staged roots with the native row search."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from five_solve import load_solver
from n_generic import Generic
from n_geometry import Geometry
from n_relax import configure
from n_staged import stage
from n_uniform import facelets
from nx_orbits import prepare

VARIANT = "axes,delay,pool,contacts,bands,joint"


def decode(text):
    n = math.isqrt(len(text) // 6)
    if n < 8 or n > 100 or 6 * n * n != len(text):
        raise ValueError("use a complete NxN facelet string, N in 8..100")
    return n, np.array(["URFDLB".index(v) for v in text], np.uint8)


def prepare_roots(g, states, lines):
    prefixes = []
    for root, line in zip(states, lines, strict=True):
        n, seconds, word = line.rstrip("\r\n").split("\t")
        sec = float(seconds)
        if int(n) != g.n or not math.isfinite(sec) or sec < 0:
            raise ValueError("invalid native stage record")
        cut, y = stage(g, root, word)
        prefixes.append((" ".join(word.split()[:cut]), sec, y))
    return prefixes


def run_stage(exe, g, states, settings):
    cmd = [str(exe), *map(str, settings)]
    lines = subprocess.check_output(
        cmd, input="".join(facelets(x) + "\n" for x in states), text=True
    )
    return prepare_roots(g, states, lines.splitlines()), lines


def batch(folder, output, sizes, exe, settings):
    output.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        g = Geometry(n)
        states = np.load(folder / f"full{n}.npy", allow_pickle=False)
        file = output / f"{n}.tsv"
        if exe:
            starts, lines = run_stage(exe, g, states, settings)
            file.write_text(lines)
        else:
            starts = prepare_roots(g, states, file.read_text().splitlines())
        np.save(output / f"staged{n}.npy", np.stack([z[2] for z in starts]))
        print(
            n,
            len(starts),
            round(float(np.mean([len(z[0].split()) for z in starts])), 2),
            flush=True,
        )


def solve(folder, exe, text, settings, options, width, keep, device):
    n, root = decode(text)
    g = Geometry(n)
    if not options:
        if exe is None:
            options = "history,race,rim"
        else:
            options = "broad,compact" if n >= 12 else "broad"
    if any(np.array_equal(root, c[g.home]) for c in g.colors):
        return {
            "word": "",
            "moves": 0,
            "raw_moves": 0,
            "prefix": 0,
            "prefix_seconds": 0.0,
            "suffix_seconds": 0.0,
            "device": device,
            "options": options,
        }
    if device == "cpu":
        torch.set_num_threads(3)
    if exe is None:
        prefix, cpu, x = "", 0.0, root
    else:
        [(prefix, cpu, x)], _ = run_stage(exe, g, [root], settings)
    config = {"models": {}, "inputs": f"staged{n}" if exe else f"full{n}"}
    relay = load_solver(folder, device)
    front = Generic(g, relay, folder, 4)
    front.staged = exe is not None
    configure(folder, g, VARIANT, config, front)
    engine = prepare(folder, g, front, relay, options, config)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    result = engine.solve(x, width, keep)
    if device == "cuda":
        torch.cuda.synchronize()
    suffix = time.monotonic() - start
    if result["word"] is None:
        raise RuntimeError(f"search exhausted at {result['failed']}")
    raw = prefix + " " + result["word"]
    word = g.simplify(raw)
    g.verify(root, word)
    return {
        "word": word,
        "moves": len(word.split()),
        "raw_moves": len(raw.split()),
        "prefix": len(prefix.split()),
        "prefix_seconds": cpu,
        "suffix_seconds": suffix,
        "device": device,
        "options": options,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    engine = ap.add_mutually_exclusive_group()
    engine.add_argument("--native", type=Path, help="nx_stage binary")
    engine.add_argument("--direct", action="store_true", help="start from raw facelets")
    ap.add_argument(
        "--limits",
        nargs=3,
        type=int,
        default=[64, 64, 90000],
        metavar=("CUTS", "KEEP", "BEAM"),
    )
    ap.add_argument("--folder", type=Path, default=Path("."))
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--nx", help="override the default search options")
    ap.add_argument("--width", type=int, default=131072)
    ap.add_argument("--keep", type=int, default=4096)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--state")
    modes.add_argument("--sizes", nargs="+", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.state:
        if not args.native and not args.direct:
            ap.error("select either --native with the nx_stage binary or --direct")
        print(
            json.dumps(
                solve(
                    args.folder,
                    args.native,
                    args.state,
                    args.limits,
                    args.nx,
                    args.width,
                    args.keep,
                    args.device,
                )
            )
        )
    else:
        if args.direct:
            ap.error("use --direct with --state")
        if not args.out:
            ap.error(
                "specify --out, containing saved stage TSVs if --native is omitted"
            )
        batch(args.folder, args.out, args.sizes, args.native, args.limits)
