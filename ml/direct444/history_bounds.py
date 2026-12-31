"""Replay upper-bound witnesses derived solely from the archived scramble history.

This is a measurement control. It never takes a solver's predicted word or a
sticker-only position as input. Do not mix its results with solver scores.
"""

import argparse
import csv
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from n_geometry import Geometry


def invert(i: int) -> int:
    return 3 * (i // 3) + (2 - i % 3)


def fold_midpoint(g, inverse):
    """Move any whole-cube rotations to the end of the word on even sizes."""
    if g.n % 2:
        return inverse
    frame = np.arange(6)
    emitted = []
    top = 18 * (g.n // 2 - 1)
    for m in inverse:
        f = int(frame[m // 3 % 6])
        physical = 18 * (m // 18) + 3 * f + m % 3
        if physical >= top + 9:
            # One negative-face half-width turn equals the same power on
            # the opposite face followed by a rotation of the whole cube.
            # Earlier emitted moves stay fixed. Rename subsequent moves
            # by the residual orientation on the right of that product.
            opposite = physical - 9
            p = g.perm[physical][g.perm[invert(opposite)]]
            rotation = p[:: g.n * g.n] // (g.n * g.n)
            frame = rotation[frame]
            physical = opposite
        emitted.append(physical)
    return emitted


def witness(g, scramble):
    raw = [invert(g.names.index(m)) for m in reversed(scramble.split())]
    literal = g.simplify(g.word(raw))
    folded = g.simplify(g.word(fold_midpoint(g, raw)))
    word = min((literal, folded), key=lambda w: len(w.split()))
    # Check the transformation even on unique stickers. A whole-cube
    # orientation is allowed. Repeated centre colours cannot hide a defect.
    labels = np.arange(6 * g.n * g.n)
    start = g.apply(scramble, labels)
    end = g.apply(word, start)
    if not (end == g.frames).all(1).any():
        raise ValueError(f"labelled replay failed on size {g.n}")
    return len(literal.split()), word


def archived(bench):
    indexed: dict[tuple[int, str, int], str] = {}
    for name in ("neural-five.tsv", "neural-n.tsv"):
        with (bench / name).open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                key = (int(r["size"]), r["sample"], int(r["case"]))
                start = r["scramble"]
                if r["mode"] == "transfer":
                    if indexed.get(key) != start:
                        raise ValueError(f"transfer root differs at {key}")
                elif key in indexed:
                    raise ValueError(f"duplicate root {key}")
                else:
                    indexed[key] = start
    return indexed


def rust_check(exe, n, rows):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "witnesses.tsv"
        path.write_text(
            "".join(f"{r['scramble']}\t{r['inverse_witness']}\n" for r in rows)
        )
        msg = subprocess.check_output(
            [exe, "verify", "--size", str(n), path], text=True
        )
        if not msg.startswith(f"{len(rows)} of {len(rows)} solved,"):
            raise ValueError(msg)
        print(n, msg.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument("--binary", type=Path, default=Path("target/release/anycube"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups: dict[int, list[dict]] = defaultdict(list)
    geometry: dict[int, Geometry] = {}
    for (n, sample, case), scramble in archived(args.bench).items():
        if n not in geometry:
            geometry[n] = Geometry(n)
        plain, word = witness(geometry[n], scramble)
        groups[n].append(
            {
                "size": n,
                "sample": sample,
                "case": case,
                "walk": len(scramble.split()),
                "commuting_only": plain,
                "history_upper": len(word.split()),
                "scramble": scramble,
                "inverse_witness": word,
            }
        )
    for n, rows in groups.items():
        rust_check(args.binary, n, rows)
    all_rows = [r for rows in groups.values() for r in rows]
    with args.out.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
