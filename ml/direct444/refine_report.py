"""Assemble prior verified 4x4 paths and replay the CPU refinement independently."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from cube import Cube
from middle_teacher import actions, replay

ARCHIVE = (
    "single",
    "shape",
    "location",
    "control",
    "guided",
    "seed",
    "reference",
    "early",
    "native",
)
MORE = ("middle-pilot", "opening", "polish", "synthetic")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check(cube, items):
    roots = np.stack(
        [np.asarray(["URFDLB".index(v) for v in x], np.uint8) for x, _ in items]
    )
    words = actions(cube, [w for _, w in items])
    end = replay(cube, roots, words)
    if not (np.ptp(end.reshape(-1, 6, 16), axis=2) == 0).all():
        raise ValueError("unsolved physical path")


def inputs(cube, bench):
    branches = read(bench / "direct444-branches.tsv")
    table = {r["facelets"]: r for r in branches}
    if len(table) != len(branches):
        raise ValueError("duplicate branch state")
    for r in branches:
        r["more"] = []
    for source in MORE:
        rows = read(bench / f"direct444-{source}.tsv")
        for r in rows:
            x = r["facelets"]
            main = table[x]
            if r["case"] != main["case"]:
                raise ValueError("mismatched case")
            old = [main[k + "_word"] for k in ARCHIVE]
            for k, v in r.items():
                if not k.endswith("_word") or not v or v in old or v in main["more"]:
                    continue
                main["more"].append(v)
    checked: list[tuple[str, str]] = []
    for r in branches:
        words = [r[k + "_word"] for k in ARCHIVE]
        x = r["facelets"]
        checked.extend((x, w) for w in set(words + r["more"]))
        r["more"] = ",".join(r["more"])
    check(cube, checked)
    print("verified", len(checked), "input solutions")
    return branches


def write_tsv(rows, output):
    with output.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def archived(src):
    old = [src[k + "_word"] for k in ARCHIVE]
    archive = set(old + src["more"].split(","))
    archive.discard("")
    return old, archive


def openings(branches, path):
    with path.open("w") as f:
        for src in branches:
            _, archive = archived(src)
            length = min(len(w.split()) for w in archive)
            for word in sorted(archive):
                if len(word.split()) == length:
                    print(src["facelets"], word, sep="\t", file=f)


def audit(cube, branches, rows):
    if len(rows) != len(branches):
        raise ValueError("incomplete results")
    check(cube, [(r["facelets"], r["word"]) for r in rows])
    for src, r in zip(branches, rows):
        old, archive = archived(src)
        n = int(r["moves"])
        if (
            r["case"] != src["case"]
            or r["facelets"] != src["facelets"]
            or int(r["baseline"]) != len(old[0].split())
            or int(r["main"]) != min(len(w.split()) for w in old)
            or int(r["archive"]) != min(len(w.split()) for w in archive)
            or int(r["sources"]) != len(archive)
            or n != len(r["word"].split())
            or not n <= int(r["outer"]) <= int(r["archive"])
            or int(r["excluded"]) + int(r["aborted"]) > int(r["endpoints"])
        ):
            raise ValueError("mismatch on case " + src["case"])
    for k in (
        "baseline",
        "main",
        "archive",
        "outer",
        "moves",
        "sources",
        "outer_aborts",
        "matches",
        "endpoints",
        "excluded",
        "aborted",
    ):
        total = sum(int(r[k]) for r in rows)
        print(k, total, total / len(rows))
    savings = np.array([int(r["baseline"]) - int(r["moves"]) for r in rows])
    rng = np.random.default_rng(42)
    boot = rng.choice(savings, (10000, len(rows))).mean(1)
    print(
        "savings",
        np.unique(savings, return_counts=True),
        np.quantile(boot, [0.025, 0.975]),
    )
    for n in range(1, len(ARCHIVE) + 1):
        total, keys = min(
            (sum(min(int(x[m]) for m in sub) for x in branches), sub)
            for sub in combinations(ARCHIVE, n)
        )
        print("pool", n, total / len(rows), keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--audit", type=Path)
    group.add_argument("--openings", type=Path)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    rows = inputs(cube, args.bench)
    if args.out:
        write_tsv(rows, args.out)
    elif args.openings:
        openings(rows, args.openings)
    else:
        audit(cube, rows, read(args.audit))


if __name__ == "__main__":
    main()
