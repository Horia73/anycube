"""Evaluate the frozen 4×4 finish scorers on real reductions from larger sizes."""

import argparse
import csv
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from cost_report import distinct
from cost_transfer import scores, summary, write
from cube import Cube
from endpoint_data import extract, orbit_keys
from opening_data import facelets

SIZES = (5, 6, 7, 8, 9, 10, 12, 15, 20)


def groups(folder):
    for n in SIZES:
        with (folder / f"rank{n}.scores").open() as f:
            entries = list(csv.DictReader(f, delimiter="\t"))
        with (folder / f"rank{n}.replay").open() as f:
            history = iter(csv.reader(f, delimiter="\t"))
            seen = set()
            j = 0
            while j < len(entries):
                case = int(entries[j]["case"])
                root, base = next(history)
                if root in seen:
                    raise ValueError("duplicate scramble")
                seen.add(root)
                choices: list[tuple[str, str]] = []
                while j < len(entries) and int(entries[j]["case"]) == case:
                    row = entries[j]
                    start, word = next(history)
                    cut = int(row["cut"])
                    path = word.split()
                    if (
                        root != start
                        or int(row["id"]) != len(choices)
                        or cut < 1
                        or cut + int(row["cost"]) != len(path)
                    ):
                        raise ValueError("unmatched physical prefix")
                    choices.append((row["facelets"], " ".join(path[:cut])))
                    j += 1
                yield n, case, root, base, choices
            if next(history, None) is not None:
                raise ValueError("unused replays")


def verify(cli, paths):
    with TemporaryDirectory() as directory:
        for n in SIZES:
            file = Path(directory) / f"{n}.txt"
            file.write_text("".join(paths[n]))
            result = subprocess.run(
                [cli, "verify", "--size", str(n), file],
                capture_output=True,
                check=True,
                text=True,
            )
            count = len(paths[n])
            if not result.stdout.startswith(f"{count} of {count} solved,"):
                raise ValueError(f"{n} verification failed")
            print(n, result.stdout.strip(), flush=True)


def evaluate(args, rows, ends):
    cube = Cube(args.geometry)
    with np.load(args.data, allow_pickle=False) as t:
        if np.isin(orbit_keys(cube, ends), orbit_keys(cube, t["ends"])).any():
            raise ValueError("endpoint contamination")
    with args.input.open("rb") as f:
        x, tails = extract(cube, ends, f)
    gids: list[int] = []
    normal, paid, totals = [], [], []
    replay: dict[int, list[str]] = {n: [] for n in SIZES}
    for i, (n, _, root, base, pool) in enumerate(rows):
        normal.append(len(base.split()))
        replay[n].append(f"{root}\t{base}\n")
        for _, prefix in pool:
            tail = tails[len(gids)]
            gids.append(i)
            paid.append(len(prefix.split()))
            totals.append(paid[-1] + len(tail.split()))
            replay[n].append(f"{root}\t{prefix} {tail}\n")
    verify(args.cli, replay)
    ids = distinct(gids, ends, paid)
    print(
        "verified",
        len(rows),
        "roots",
        len(totals),
        "paths",
        len(ids),
        "distinct",
        flush=True,
    )
    methods = scores(args, cube, x[ids], ends[ids], np.array(paid)[ids])
    results = summary(
        np.array(normal), np.array(gids)[ids], np.array(totals)[ids], methods
    )
    table = [
        {"size": n, **item, "case": case}
        for (n, case, *_), item in zip(rows, results, strict=True)
    ]
    write(args.out, table)
    for n in SIZES:
        a = [r for r in table if r["size"] == n]
        print(
            n,
            len(a),
            {
                s: round(np.mean([r[s] for r in a]), 4).item()
                for s in (
                    "normal",
                    "desktop_1",
                    *(
                        ("wide2_1", "prior2_1")
                        if args.rare
                        else ("small2_1", "large2_1")
                    ),
                    "desktop_8",
                    *(
                        ("wide2_8", "prior2_8")
                        if args.rare
                        else ("small2_8", "large2_8")
                    ),
                    "best",
                )
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("target/endpoint"))
    parser.add_argument("--rare", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--cli", type=Path, default=Path("target/release/anycube"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(groups(args.folder))
    faces = [s for *_, pool in rows for s, _ in pool]
    if args.prepare:
        args.out.write_text("\n".join(faces) + "\n")
        return
    if not all([args.input, args.data, args.models, args.geometry, args.weights]):
        parser.error("scoring needs --input --data --models --geometry --weights")
    torch.set_num_threads(2)
    evaluate(args, rows, np.stack([facelets(s) for s in faces]))


if __name__ == "__main__":
    main()
