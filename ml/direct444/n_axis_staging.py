"""Verify three centre-staging policies on identical, directly sampled inputs."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from n_geometry import Geometry
from n_refine_report import LARGE, config_for
from n_report import read, table
from n_solve import validate
from n_staged import stage
from n_uniform import direct, facelets
from n_uniform_report import native_rows, rust_states

POLICIES = ("pools", "ahead")


def reached(g, state):
    centers = state[g.grid[:, 1:-1, 1:-1]].reshape(6, -1) % 3
    target = np.arange(6) % 3
    if (
        not (centers == centers[:, :1]).all()
        or not (g.colors[:, centers[:, 0]] % 3 == target).all(1).any()
    ):
        return False
    return all(g.sign(state, k) == 0 for k in range(1, g.n // 2))


def replay(folder, g, xs):
    rows = [{"case": i + 1, "facelets": facelets(x)} for i, x in enumerate(xs)]
    for name in ("pools", "wide", "ahead"):
        with (folder / f"staged-{name}.tsv").open() as stream:
            for x, row, record in zip(
                xs, rows, csv.reader(stream, delimiter="\t"), strict=True
            ):
                i, size, start, word = record
                n = len(word.split())
                if (
                    int(i) != row["case"]
                    or int(size) != n
                    or start != row["facelets"]
                    or not reached(g, g.apply(word, x))
                ):
                    raise ValueError(f"{name} case {i} failed validation")
                row[name] = n
                row[f"{name}_word"] = word
        print(name, mean(int(r[name]) for r in rows))
    return rows


def paired_inputs(g, xs, rows):
    states = []
    for root, row in zip(xs, rows, strict=True):
        for policy in POLICIES:
            cut, y = stage(g, root, row[f"{policy}_word"])
            if cut != row[policy]:
                raise ValueError("the prefix continued past an earlier handoff")
            states.append(y)
    return np.stack(states)


def full(folder, g, xs, rows, weights, exe, out):
    results, pairs = native_rows(folder, g, xs)
    for k in range(2):
        shard = folder / f"p{k + 1}"
        config, stored = config_for(weights, g, False, "hybrid", LARGE, inputs=shard)
        sub = slice(3 * k, 3 * k + 3)
        expected = paired_inputs(g, xs[sub], rows[sub])
        if stored.dtype != np.uint8 or not np.array_equal(stored, expected):
            raise ValueError("incorrect handoff input or order")
        for j, (y, rec) in enumerate(
            zip(expected, read(shard / "answers.jsonl"), strict=True)
        ):
            validate(rec, config, g, j, y)
            i = k * 3 + j // 2
            policy = POLICIES[j % 2]
            row, result = rows[i], results[i]
            word = rec["word"]
            if word is not None:
                word = " ".join(row[policy + "_word"].split() + word.split())
                g.verify(xs[i], word)
                pairs.append((xs[i], word))
            if not np.isfinite(rec["seconds"]) or rec["seconds"] < 0:
                raise ValueError("invalid inference duration")
            result[policy + "_prefix"] = row[policy]
            result[policy + "_suffix"] = rec["moves"]
            result[policy] = len(word.split()) if word is not None else None
            result[policy + "_failed"] = rec.get("failed")
            result[policy + "_seconds"] = round(rec["seconds"], 6)
            result[policy + "_word"] = word
    if exe:
        rust_states(exe, g, pairs)
    table(out, results)
    for r in results:
        print(
            {k: v for k, v in r.items() if not k.endswith("word") and k != "facelets"}
        )
    print(len(pairs), "verified solutions")


def run(folder, out, prepare=False, weights=None, exe=None):
    g = Geometry(20)
    xs = direct(g, 6, 9301872)
    rows = replay(folder, g, xs)
    if prepare:
        for k, batch in enumerate(np.split(paired_inputs(g, xs, rows), 2), 1):
            shard = folder / f"p{k}"
            shard.mkdir(exist_ok=True)
            np.save(shard / "staged20.npy", batch)
    if weights:
        full(folder, g, xs, rows, weights, exe, out)
    else:
        table(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--weights", type=Path, help="audit the full continuations")
    parser.add_argument("--verify", type=Path, help="Rust CLI to verify full solutions")
    args = parser.parse_args()
    if args.verify and not args.weights:
        parser.error("--verify needs --weights")
    run(args.folder, args.out, args.prepare, args.weights, args.verify)
