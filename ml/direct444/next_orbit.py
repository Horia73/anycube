"""Evaluate the transfer of 4x4 opening scores one or more wing orbits earlier."""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED
from cuda444.g2geom import CT
from finish import WINGS
from flex_report import compare
from opening import Opening
from opening_data import facelets
from opening_report import tabulate
from pair_quota import wing_parity


def prepare(folder, n):
    d = folder / "orbits"
    starts = (d / f"starts{n}.txt").read_text().splitlines()
    with (folder / f"base-{n}.tsv").open() as f:
        rows = list(csv.reader(f, delimiter="\t"))
    with (d / f"early{n}.txt").open("w") as out:
        for i, (start, r) in enumerate(zip(starts, rows, strict=True)):
            if int(r[0]) != i or len(r[4].split()) != int(r[2]):
                raise ValueError("unmatched native solution")
            print(start, json.loads(r[1])[0], r[4], sep="\t", file=out)


@torch.inference_mode()
def scores(folder, rows):
    x = np.stack([facelets(r["projection"]) for r in rows])
    parity = torch.tensor([wing_parity(r) for r in x])
    obs = torch.tensor(x)
    cost = np.array([int(r["step"]) for r in rows])
    centers = (x[:, CT] != SOLVED[None, CT]).sum(1)
    pairs = (x[:, WINGS[:12]] != x[:, WINGS[12:, ::-1]]).any(2).sum(1)
    out = {"length": cost, "counts": cost + centers / 8 + pairs / 4}
    for model, filename in (("opening", "full.npz"), ("middle", "certified.npz")):
        _, w, _ = Opening.load(folder / filename, "cpu")(obs, parity)
        out[model] = cost + w.numpy()
    return out


def evaluate(folder, n, cli):
    d = folder / "orbits"
    with (d / f"results{n}.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    sources = [r.split("\t") for r in (d / f"early{n}.txt").read_text().splitlines()]
    groups = defaultdict(list)
    estimates = scores(folder, rows)
    replay = []
    for i, r in enumerate(rows):
        case, k = int(r["case"]), int(r["orbit"])
        start, centers, base = sources[case - 1]
        cut = int(r["cut"])
        word = r["word"].split()
        if (
            case < 1
            or cut < int(centers)
            or word[:cut] != base.split()[:cut]
            or len(word) != cut + int(r["step"]) + int(r["left"])
        ):
            raise ValueError("invalid continuation")
        groups[case, k].append(i)
        replay.append(start + "\t" + r["word"] + "\n")
    expected = {
        (c + 1, k)
        for c in range(len(sources))
        for k in range(2, (n - 1) // 2)
        if k <= 4 or k == (n - 1) // 2 - 1
    }
    if set(groups) != expected:
        raise ValueError("missing orbit")
    file = d / f"verify{n}.tsv"
    file.write_text("".join(replay))
    text = subprocess.check_output([cli, "verify", "--size", str(n), file], text=True)
    if not text.startswith(f"{len(replay)} of {len(replay)} solved,"):
        raise ValueError("full-cube replay failed")
    print(n, text.strip())
    for (case, k), ids in groups.items():
        total = [len(rows[i]["word"].split()) for i in ids]
        if [int(rows[i]["index"]) for i in ids] != list(range(1, len(ids) + 1)):
            raise ValueError("inconsistent orbit order")
        record = {
            "size": n,
            "case": case,
            "orbit": k,
            "count": len(ids),
            "native": len(sources[case - 1][2].split()),
            "cut": int(rows[ids[0]]["cut"]),
        }
        for name, value in estimates.items():
            pos = int(np.argmin(value[ids]))
            record[name] = total[pos]
            record[name + "_id"] = pos + 1
        record["best"] = min(total)
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 9, 10, 12, 15, 20])
    parser.add_argument("--cli", type=Path, default=Path("target/release/anycube"))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        for n in args.sizes:
            prepare(args.folder, n)
        return
    results = [r for n in args.sizes for r in evaluate(args.folder, n, args.cli)]
    tabulate(args.folder / "orbits.tsv", results)
    for k in (2, 3, 4):
        rows = [r for r in results if r["orbit"] == k and r["size"] <= 10]
        if not rows:
            continue

        def col(key, source=rows):
            return [r[key] for r in source]

        print(
            k,
            len(rows),
            {
                m: float(np.mean(col(m)))
                for m in ("native", "length", "counts", "opening", "middle", "best")
            },
        )
        print(
            "opening",
            compare(col("length"), col("opening")),
            "middle",
            compare(col("length"), col("middle")),
        )


if __name__ == "__main__":
    main()
