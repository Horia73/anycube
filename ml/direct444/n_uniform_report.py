"""Replay paired position-only twenty-layer searches on directly sampled pieces."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from n_geometry import Geometry
from n_refine_report import LARGE, config_for
from n_report import read, table
from n_solve import validate
from n_staged import stage
from n_uniform import direct, facelets


def rust_states(exe, g, pairs):
    # Rust's --facelets replays words from solved. Reverse each candidate and
    # compare the resulting state up to the solved hold's colour assignment.
    inverse = []
    for _, word in pairs:
        moves = [g.names.index(token) for token in reversed(word.split())]
        inverse.append(g.word(3 * (m // 3) + 2 - m % 3 for m in moves))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "inverse.txt"
        p.write_text("\n".join(inverse) + "\n")
        out = subprocess.check_output(
            [str(exe), "verify", "--size", str(g.n), str(p), "--facelets"], text=True
        )
    for (root, _), state in zip(pairs, out.splitlines(), strict=True):
        if not any(facelets(frame[root]) == state for frame in g.colors):
            raise ValueError("Rust could not reconstruct the root from the answer")


def native_rows(p, g, samples):
    if (p / "states20.txt").read_text().splitlines() != list(map(facelets, samples)):
        raise ValueError("wrong sample")
    pairs = []
    rows = []
    for i, root in enumerate(samples, 1):
        word = (p / f"solve{i}.txt").read_text().strip()
        meta = (p / f"timing{i}.txt").read_text().strip()
        m = re.fullmatch(
            r"(\d+) moves \(centres (\d+), edges (\d+), 3x3x3 (\d+)\), tables \d+ ms, search (\d+) ms",
            meta,
        )
        if not m:
            raise ValueError("unexpected native timing")
        length, centres, edges, tail, ms = map(int, m.groups())
        if centres + edges + tail != length or len(word.split()) != length:
            raise ValueError("invalid native length")
        g.verify(root, word)
        pairs.append((root, word))
        rows.append(
            {
                "case": i,
                "normal": length,
                "native_centres": centres,
                "native_edges": edges,
                "native_outer": tail,
                "native_seconds": ms / 1000,
                "facelets": facelets(root),
                "native_word": word,
            }
        )
    return rows, pairs


def run(folder, out, exe):
    g = Geometry(20)
    p = folder / "uniform"
    samples = direct(g, 3, 823649121)
    rows, pairs = native_rows(p, g, samples)
    for mode in ("full", "hybrid"):
        config, roots = config_for(folder, g, False, mode, LARGE, inputs=p)
        log = read(p / f"{mode}.jsonl")
        for i, (r, root, stored, row) in enumerate(
            zip(rows, samples, roots, log, strict=True)
        ):
            native = r["native_word"]
            cut, x = stage(g, root, native) if mode == "hybrid" else (0, root)
            if stored.dtype != np.uint8 or not np.array_equal(x, stored):
                raise ValueError("invalid inference input")
            validate(row, config, g, i, x)
            if mode == "hybrid":
                r["classical_prefix"] = cut
            word = row["word"]
            if word is not None:
                word = " ".join(native.split()[:cut] + word.split())
                g.verify(root, word)
                pairs.append((root, word))
            if mode == "full":
                r["full_prefix"] = stage(g, root, word)[0] if word is not None else None
            r[mode] = len(word.split()) if word is not None else None
            r[mode + "_failed"] = row.get("failed")
            r[mode + "_seconds"] = round(row["seconds"], 6)
            r[mode + "_word"] = word
    if exe:
        rust_states(exe, g, pairs)
    table(out, rows)
    for r in rows:
        print(
            {k: v for k, v in r.items() if not k.endswith("word") and k != "facelets"}
        )
    print(len(pairs), "verified solutions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
