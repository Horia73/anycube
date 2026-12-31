"""Audit one fixed 3x3 ranking rule on 4x4, 5x5 and larger roots."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from endpoint import load, predict
from endpoint_data import frozen, measure, orbit_keys
from flex_report import compare
from hybrid555 import decode_pool
from learn import Net
from opening_bench import checksum
from opening_data import facelets
from opening_report import tabulate

METHODS = ("prefix", "domino", "frozen", "joint", "probe", "learned", "stacked")


def roots4(cube, bench):
    with (bench / "default-results.tsv").open() as f:
        sources = list(csv.reader(f, delimiter="\t"))
    with (bench / "direct444-choices.tsv").open() as f:
        choices = list(csv.DictReader(f, delimiter="\t"))
    by_case: dict[int, list] = {}
    for r in choices:
        by_case.setdefault(int(r["case"]), []).append(r)
    if len(sources) != len(by_case):
        raise ValueError("unmatched 4x4 inputs")
    for case, src in enumerate(sources, 1):
        if int(src[0]) != case - 1:
            raise ValueError("4x4 source order")
        x = facelets(src[7])
        original = src[8]
        cube.verify(x, original)
        full = [cube.names.index(t) for t in original.split()]
        scramble = " ".join(cube.names[i // 3 * 3 + 2 - i % 3] for i in reversed(full))
        start = original.split()[: int(src[1]) + int(src[2])]
        candidates: dict = {}
        for choice in by_case[case]:
            prefix = " ".join(start + choice["physical"].split())
            reduced = cube.apply(prefix, x)
            colors = reduced[5::16]
            if not (colors == cube.colors).all(1).any():
                raise ValueError("centre frame")
            endpoint = colors.argsort()[reduced]
            name = "".join("URFDLB"[i] for i in endpoint)
            candidates.setdefault(name, (name, -1, prefix))
        yield case, scramble, original, list(candidates.values())


def larger(folder, n):
    with (folder / f"base-{n}.tsv").open() as f:
        base = list(csv.reader(f, delimiter="\t"))
    with (folder / f"candidates-{n}.tsv").open() as f:
        for record, b in zip(decode_pool(f), base, strict=True):
            i, scramble, _, pool = record
            if int(b[0]) != i - 1 or int(b[2]) != len(b[4].split()):
                raise ValueError("invalid native baseline")
            if n == 5 and i <= 48:
                continue
            yield i, scramble, b[4], pool


def costs(profile, scores, learned):
    p = profile.astype(np.int32)
    d, h, _, _, _, child = np.moveaxis(p, -1, 0)
    # Estimate for each sampled path, strengthened by looking one step ahead.
    # A sampled path cannot give a global lower bound on the solution.
    bound = np.maximum(h.clip(max=14), np.where(h == 0, 0, child.clip(max=14) + 1))
    probe = (d + bound).min(axis=(1, 2))
    domino = d[:, ::2, 0].min(axis=1)
    return np.stack(
        (np.zeros(len(d)), domino, scores, scores + 0.25 * domino, probe, *learned)
    )


def select(prefix, values):
    if (
        values.shape != (len(METHODS), len(prefix))
        or not len(prefix)
        or not np.isfinite(values).all()
    ):
        raise ValueError("missing or invalid scores")
    return np.argsort(prefix[None, :] + values, axis=1, kind="stable")


def inspect(args, cube, rows):
    faces = [r[0] for _, _, _, pool in rows for r in pool]
    x = np.stack([facelets(s) for s in faces])
    with np.load(args.data / "bank.npz", allow_pickle=False) as bank:
        training = bank["keys"][bank["group"] <= 48]
    if np.intersect1d(training, orbit_keys(cube, x)).size:
        raise ValueError("training endpoint reused")
    net = Net.load(args.data / "weights.npz", "cpu", cube)
    models = load(args.data / "cost.npz")
    # Timing is measured over one batch for the whole sample, including
    # startup of the independent Rust probe process.
    t = time.perf_counter()
    profile, _ = measure(cube, faces, args.binary, "probe")
    t1 = time.perf_counter()
    old = frozen(cube, net, faces)
    t2 = time.perf_counter()
    learned = predict(models, profile, old)
    t3 = time.perf_counter()
    values = costs(profile, old, learned)
    source = np.array([int(r[1]) for _, _, _, pool in rows for r in pool])
    if not np.all((source < 0) | (source == values[1])):
        raise ValueError("different three-axis distance")
    lengths = np.array([len(r[2].split()) for _, _, _, pool in rows for r in pool])
    cuts = np.cumsum([len(pool) for _, _, _, pool in rows])
    blocks = list(zip(np.r_[0, cuts[:-1]], cuts, strict=True))
    orders = [select(lengths[a:b], values[:, a:b]) for a, b in blocks]
    start = time.perf_counter()
    other, tails = measure(cube, faces, args.binary, "quick")
    if not np.array_equal(profile, other):
        raise ValueError("unstable probes")
    seconds = {
        "features": t1 - t,
        "frozen": t2 - t1,
        "nets": t3 - t2,
        "all_quick": time.perf_counter() - start,
    }
    print(len(faces), "endpoints", seconds, flush=True)
    return values, blocks, orders, tails, seconds


def run(args):
    torch.set_num_threads(2)
    cube = Cube(args.data / "geometry.json")
    rows = list(
        roots4(cube, args.bench) if args.size == 4 else larger(args.data, args.size)
    )
    if not rows or len({r[1] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate roots")
    values, blocks, orders, tails, seconds = inspect(args, cube, rows)
    metrics: dict = {
        "n": len(rows),
        "endpoints": len(tails),
        "size": args.size,
        "seconds": seconds,
        "model": checksum(args.data / "cost.npz"),
        "outer": checksum(args.data / "weights.npz"),
    }
    candidates = []
    result = []
    replay = []
    for (case, scramble, base, pool), (a, b), order in zip(
        rows, blocks, orders, strict=True
    ):
        row = {
            "case": case,
            "count": len(pool),
            "scramble": scramble,
            "native": len(base.split()),
            "native_word": base,
        }
        replay.append(scramble + "\t" + base + "\n")
        lengths = []
        words = []
        for i, ((face, _, prefix), suffix) in enumerate(
            zip(pool, tails[a:b], strict=True)
        ):
            word = (prefix + " " + suffix).strip()
            words.append(word)
            lengths.append(len(word.split()))
            record = {
                "case": case,
                "id": i,
                "facelets": face,
                "cut": len(prefix.split()),
                "cost": len(suffix.split()),
            }
            record.update(
                {
                    k: round(float(v), 6)
                    for k, v in zip(METHODS[1:], values[1:, a + i], strict=True)
                }
            )
            candidates.append(record)
            replay.append(scramble + "\t" + word + "\n")
        row["best"] = min(lengths)
        for k in (1, 8, 32):
            for name, ids in zip(METHODS, order, strict=True):
                key = f"{name}_{k}"
                idx = min(ids[:k], key=lambda j: lengths[j])
                row[key] = lengths[idx]
                row[key + "_id"] = int(idx)
                if k == (1 if args.size == 4 else 8):
                    row[key + "_word"] = words[idx]
        result.append(row)
    file = args.out.with_suffix(".replay")
    file.write_text("".join(replay))
    check = subprocess.run(
        [args.cli, "verify", "--size", str(args.size), file],
        capture_output=True,
        check=True,
        text=True,
    )
    if not check.stdout.startswith(f"{len(replay)} of {len(replay)} solved,"):
        raise ValueError(check.stdout[:300])
    metrics["verified"] = len(replay)
    tabulate(args.out.with_suffix(".tsv"), result)
    tabulate(args.out.with_suffix(".scores"), candidates)
    for k in (1, 8, 32):
        lengths_by = {m: [r[f"{m}_{k}"] for r in result] for m in METHODS}
        means = {m: float(np.mean(v)) for m, v in lengths_by.items()}
        paired = {
            a + "_" + b: compare(lengths_by[a], lengths_by[b])
            for a, b in (
                ("prefix", "learned"),
                ("domino", "learned"),
                ("probe", "learned"),
                ("probe", "stacked"),
                ("frozen", "stacked"),
                ("learned", "stacked"),
            )
        }
        metrics[str(k)] = {"mean": means, "paired": paired}
        print(k, {m: round(v, 4) for m, v in means.items()})
    for key in ["native", "best"]:
        metrics[key] = float(np.mean([r[key] for r in result]))
    print(check.stdout.strip(), metrics["native"], metrics["best"])
    args.out.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument(
        "--binary", type=Path, default=Path("target/release/examples/endpoint")
    )
    parser.add_argument("--cli", type=Path, default=Path("target/release/anycube"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
