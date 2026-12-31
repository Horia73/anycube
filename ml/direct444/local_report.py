"""Independently replay matched local panels and measure paired savings."""

import argparse
import csv
import os
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from local_bench import FIELDS, call, report
from n_geometry import Geometry


def audit(rows):
    seen = set()
    geometry: dict[int, Geometry] = {}
    groups: dict[tuple[int, str, str], dict[str, dict]] = defaultdict(dict)
    for row in rows:
        n = int(row["size"])
        if n not in geometry:
            geometry[n] = Geometry(n)
        g = geometry[n]
        state = row["facelets"]
        key = (n, state, row["mode"])
        if key in seen or len(state) != 6 * n * n:
            raise ValueError(f"duplicate or invalid case {key}")
        seen.add(key)
        root = np.array(["URFDLB".index(x) for x in state], dtype=np.uint8)
        g.verify(root, row["solution"])
        turns = row["solution"].split()
        if len(turns) != int(row["moves"]):
            raise ValueError("inconsistent length")
        last = max((i for i, t in enumerate(turns, 1) if "w" in t), default=0)
        deep = max((i for i, t in enumerate(turns, 1) if t[0].isdigit()), default=0)
        if (deep, last) != (int(row["last_deep"]), int(row["last_wide"])):
            raise ValueError("wrong segment boundaries")
        group = groups[n, row["seed"], row["case"]]
        if row["mode"] in group:
            raise ValueError("two positions for one case and search mode")
        group[row["mode"]] = row
    if not groups:
        raise ValueError("empty input")
    for group in groups.values():
        if (
            not {"normal", "rapid"} <= group.keys()
            or len({r["facelets"] for r in group.values()}) != 1
        ):
            raise ValueError("not a matched normal/rapid panel")
    return groups


def summarize(rows):
    groups = audit(rows)
    report(rows)
    for n in sorted({k[0] for k in groups}):
        pairs = [pair for key, pair in groups.items() if key[0] == n]
        modes = set(pairs[0])
        if any(set(pair) != modes for pair in pairs):
            raise ValueError("incomplete panel")
        for mode in sorted(modes - {"rapid"}):
            saved = [
                int(pair[mode]["moves"]) - int(pair["rapid"]["moves"]) for pair in pairs
            ]
            wins = sum(d > 0 for d in saved)
            ties = saved.count(0)
            losses = sum(d < 0 for d in saved)
            rng = random.Random(42)
            bounds = sorted(
                sum(rng.choices(saved, k=len(saved))) / len(saved) for _ in range(10000)
            )
            print(
                n,
                mode,
                "minus rapid",
                round(statistics.mean(saved), 3),
                (wins, ties, losses),
                "bootstrap 95%",
                (round(bounds[249], 3), round(bounds[9749], 3)),
            )
        if n == 6:
            for mode in sorted(modes):
                samples = [
                    [int(p[mode][k]) for k in ("last_deep", "last_wide", "moves")]
                    for p in pairs
                ]
                parts = [(d, w - d, m - w) for d, w, m in samples]
                print(
                    n,
                    mode,
                    "segments",
                    [round(statistics.mean(x), 3) for x in zip(*parts)],
                )
                print(
                    n,
                    mode,
                    "below 100",
                    sum(m < 100 for _, _, m in samples),
                    "of",
                    len(samples),
                )


def prefix_control(binary, rows, output):
    # Keep the same width, model evaluation and counts of new/old probes.
    # Inside each group give the slots to the cheapest prefixes instead.
    env = dict(os.environ, ANYCUBE_NEURAL_TRACE="prefix")
    items = []
    with subprocess.Popen(
        [binary, "app", "--worker"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    ) as proc:
        try:
            for (n, seed, case), pair in audit(rows).items():
                row = call(proc, n, pair["rapid"]["facelets"], "rapid")
                row["mode"] = "prefix"
                items.append(dict(size=n, seed=seed, case=case, **row))
                print(n, case, "prefix", row["moves"], flush=True)
        finally:
            assert proc.stdin
            proc.stdin.close()
    audit(rows + items)
    with output.open("w") as f:
        writer = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", type=Path)
    parser.add_argument(
        "--prefix-control", nargs=2, type=Path, metavar=("BINARY", "OUTPUT")
    )
    parser.add_argument("--installed", nargs="+", type=Path, help="stock Normal panels")
    parser.add_argument("--save", type=Path, help="save the audited combined panel")
    args = parser.parse_args()
    rows: list[dict] = []
    for path in args.panels:
        with path.open() as f:
            rows.extend(csv.DictReader(f, delimiter="\t"))
    for path in args.installed or ():
        with path.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["mode"] != "normal":
                    parser.error("--installed expects panels from --only-normal")
                rows.append({**row, "mode": "installed"})
    if args.installed and any("installed" not in p for p in audit(rows).values()):
        parser.error("missing installed result")
    if args.prefix_control:
        binary, output = args.prefix_control
        rows.extend(prefix_control(binary, rows, output))
    summarize(rows)
    if args.save:
        order = ["installed", "normal", "rapid", "deep"]

        def sort_key(r):
            mode = r["mode"]
            return (
                int(r["size"]),
                int(r["seed"]),
                int(r["case"]),
                order.index(mode) if mode in order else len(order),
            )

        with args.save.open("w") as f:
            writer = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(rows, key=sort_key))


if __name__ == "__main__":
    main()
