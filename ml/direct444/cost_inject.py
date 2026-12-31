"""Privileged diagnostic. Insert a known good reduction into each existing search."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from cost_data import read, replay
from cost_report import distinct
from cost_transfer import scores, write
from cube import Cube
from endpoint_data import orbit_keys
from opening_data import facelets


def cuts(cube, reference):
    with reference.open() as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t"), 1):
            root = cube.apply(row["scramble"])
            original = row["solution"]
            cube.verify(root, original)
            tokens = original.split()
            last = max(j + 1 for j, t in enumerate(tokens) if "w" in t)
            if (
                int(row["case"]) != i
                or int(row["moves"]) != len(tokens)
                or last != int(row["last_wide"])
            ):
                raise ValueError("invalid archived reference")
            yield (
                "".join("URFDLB"[v] for v in root),
                " ".join(tokens[:last]),
                len(tokens),
            )


def evaluate(args, cube, known):
    with np.load(args.data, allow_pickle=False) as t:
        test = t["split"] == 2
        g = t["g"][test]
        roots = t["roots"][np.unique(g)]
        g = g - g.min()
        ends = t["ends"][test]
        x = t["x"][test]
        paid = t["p"][test]
        other = t["ends"][~test]
    if len(known) != len(roots) or not np.array_equal(
        np.unique(g), np.arange(len(roots))
    ):
        raise ValueError("different cases")
    added, extra, original, totals, lengths = [], bytearray(), [], [], []
    for (i, s), record in zip(enumerate(known), read(args.input), strict=True):
        root, prefix, length = s
        key, source, end, word, suffix, raw = record
        if (key, source, word) != (i, root, prefix) or not np.array_equal(
            roots[i], facelets(root)
        ):
            raise ValueError("wrong injected prefix")
        replay(cube, roots[i], end, prefix, suffix)
        added.append(facelets(end))
        extra.extend(raw)
        original.append(length)
        lengths.append(len(prefix.split()))
        totals.append(lengths[-1] + len(suffix.split()))
    projected = np.stack(added)
    keys = orbit_keys(cube, projected)
    if np.isin(keys, orbit_keys(cube, other)).any():
        raise ValueError("injected endpoints overlap with training or validation")
    keep = distinct(g, ends, paid)
    n = len(keep)
    all_ends = np.vstack([ends[keep], projected])
    all_x = np.vstack([x[keep], np.frombuffer(extra, np.uint8).reshape(-1, 6, 8, 6)])
    all_paid = np.r_[paid[keep], lengths]
    # Score the whole pool with the same precision and device, without any solution labels.
    methods = scores(args, cube, all_x, all_ends, all_paid)
    old_keys = orbit_keys(cube, ends[keep])
    results = []
    for i, (_, prefix, _) in enumerate(known):
        ids = np.flatnonzero(g[keep] == i)
        row = {
            "case": i + 1,
            "original": original[i],
            "paid": lengths[i],
            "repriced": totals[i],
            "count": len(ids),
            "present": int((old_keys[ids] == keys[i]).any()),
        }
        # Break ties against the privileged endpoint, which is appended last.
        for name, val in methods.items():
            row[name] = 1 + int(np.sum(val[ids] <= val[n + i]))
        results.append(row)
    write(args.out, results)
    print(
        "known and repriced means",
        np.mean(original),
        np.mean(totals),
        "same length",
        np.sum(np.equal(totals, original)),
        "already present",
        sum(r["present"] for r in results),
    )
    for name in methods:
        ranks = np.array([r[name] for r in results])
        print(
            name,
            "ranks at 1/8/32/64",
            [(ranks <= k).sum().item() for k in (1, 8, 32, 64)],
            "median",
            np.median(ranks),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference", type=Path, default=Path("bench/direct444-reopen.tsv")
    )
    parser.add_argument("--rare", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    known = list(cuts(cube, args.reference))
    if args.prepare:
        with args.out.open("w") as f:
            for origin, prefix, _ in known:
                print(origin, prefix, sep="\t", file=f)
        return
    if not all([args.input, args.data, args.models, args.weights]):
        parser.error("scoring needs --input --data --models --weights")
    torch.set_num_threads(2)
    evaluate(args, cube, known)


if __name__ == "__main__":
    main()
