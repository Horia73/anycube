"""Verify the GPU training labels and the separate full-cube timing sample."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cube import Cube
from middle_teacher import load, verify


def facelets(x):
    return "".join("URFDLB"[m] for m in x)


def records(path, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [row["case"] for row in rows] != list(range(1, count + 1)):
        raise ValueError(f"{path} expected {count} ordered cases")
    return rows


def write_tsv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def labels(cube, geometry, source, directory, output):
    roots, q, upper = load(cube, source)
    stats = json.loads((directory / "timing.json").read_text())
    for name, path in [("geometry", geometry), ("source", source)]:
        if stats[name] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"mismatched {name}")
    rows = records(directory / "answers.jsonl", len(roots))
    verify(cube, roots, [row["word"] for row in rows])
    out = []
    for i, row in enumerate(rows):
        moves = len(row["word"].split())
        before = len(upper[i])
        optimal = moves <= stats["radius"] + 1
        lower = min(moves, stats["radius"] + 1)
        if (
            row["root"] != hashlib.sha256(roots[i].tobytes()).hexdigest()
            or row["q"] != q[i]
            or row["before"] != before
            or row["moves"] != moves
            or moves > before
            or row["optimal"] != optimal
            or row["lower"] != lower
        ):
            raise ValueError(f"invalid label {i + 1}")
        out.append(
            {
                "case": i + 1,
                "q": int(q[i]),
                "before": before,
                "lower": lower,
                "optimal": int(optimal),
                "moves": moves,
                "root": facelets(roots[i]),
                "word": row["word"],
            }
        )
    savings = Counter(r["before"] - r["moves"] for r in rows)
    if (
        stats["total"] != len(out)
        or stats["optimal"] != sum(r["optimal"] for r in rows)
        or stats["saved"] != sum(savings.elements())
        or stats["distribution"] != Counter(str(r["moves"]) for r in rows)
    ):
        raise ValueError("inconsistent aggregate")
    write_tsv(output, out)
    print("G2 savings", dict(sorted(savings.items())))
    print(
        "G2 total",
        {k: sum(row[k] for row in rows) for k in ("before", "lower", "moves")},
    )


def calibration(cube, inputs, directory, output):
    roots = np.load(inputs, allow_pickle=False)
    rows = records(directory / "full.jsonl", len(roots))
    out = []
    for i, row in enumerate(rows):
        word = row["word"]
        if row["id"] != hashlib.sha256(roots[i].tobytes()).hexdigest():
            raise ValueError(f"invalid full input {i + 1}")
        if word is not None:
            cube.verify(roots[i], word)
        if row["moves"] != (None if word is None else len(word.split())):
            raise ValueError(f"invalid full count {i + 1}")
        out.append(
            {
                "case": i + 1,
                "moves": row["moves"],
                "seconds": row["seconds"],
                "attempts": len(row["attempts"]),
                "root": facelets(roots[i]),
                "word": word,
            }
        )
    write_tsv(output, out)
    print("Full lengths", dict(Counter(r["moves"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--middle", type=Path, required=True)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, default=Path("bench"))
    args = parser.parse_args()
    if (args.full is None) != (args.inputs is None):
        parser.error("--full and --inputs must be supplied together")
    cube = Cube(args.geometry)
    args.output.mkdir(exist_ok=True, parents=True)
    labels(
        cube,
        args.geometry,
        args.source,
        args.middle,
        args.output / "direct444-middle-labels.tsv",
    )
    if args.full:
        calibration(
            cube, args.inputs, args.full, args.output / "direct444-teacher-fast.tsv"
        )


if __name__ == "__main__":
    main()
