"""Independently replay full six- and five-layer searches and paired controls."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from five_bench import digest
from five_flex_report import native, record
from five_uniform import sample
from n_geometry import Geometry
from n_solve import validate
from n_uniform import direct
from n_uniform_report import rust_states
from six_select import configuration


def inputs(folder, name, size):
    g = Geometry(size)
    path = folder / "data" / (name + str(size) + ".npy")
    xs = np.load(path, allow_pickle=False)
    reference = (
        sample(g, 32, 46214893 if name == "dev" else 5713052)
        if size == 5
        else direct(g, 32, 979091849 if name == "dev" else 5713053)
    )
    if xs.dtype != np.uint8 or not np.array_equal(xs, reference):
        raise ValueError(f"{path} does not match the direct sample")
    return g, path, xs


def audit(folder, spec, rows, pairs):
    group, source, n, modes, count, width, keep, model = spec
    g, path, xs = inputs(folder, source, n)
    arms = modes.split()
    configs = []
    for arm in arms:
        cfg = configuration(folder, n, path, arm, width, keep, "cuda")
        if "forecast.npz" in cfg["models"]:
            if model == "narrow":
                cfg["models"]["forecast.npz"] = digest(folder / "narrow.npz")
            elif model != "wide":
                raise ValueError("unspecified forecast")
        configs.append(cfg)
    lines = (folder / "logs" / (group + ".jsonl")).read_text().splitlines()
    if len(lines) != count * len(arms) or len(xs) < count:
        raise ValueError(f"missing cases for {group}")
    for at, s in enumerate(lines):
        i, j = divmod(at, len(arms))
        j = (j + i) % len(arms)
        r = json.loads(s)
        validate(r, configs[j], g, i, xs[i])
        if r["word"] is not None and r.get("failed"):
            raise ValueError("success recorded as failure")
        record(rows, pairs, g, group, arms[j], width, i, xs[i], r)


def compare(a, b):
    if len(a) != len(b) or any(row["moves"] is None for row in a + b):
        return "missing"
    if [r["facelets"] for r in a] != [r["facelets"] for r in b]:
        raise ValueError("unpaired")
    d = np.array([r["moves"] - s["moves"] for r, s in zip(a, b, strict=True)])
    interval = np.quantile(
        np.random.default_rng(42).choice(d, (10000, len(d))).mean(1), [0.025, 0.975]
    )
    return f"{d.mean():+.4f} [{interval[0]:.4f}, {interval[1]:.4f}] {sum(d < 0)}/{sum(d == 0)}/{sum(d > 0)}"


def summarize(rows, comparisons):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["group"], r["mode"])].append(r)
    for keys, items in buckets.items():
        valid = [x for x in items if x["moves"] is not None]
        length = (
            np.mean([x["moves"] for x in valid]) if len(valid) == len(items) else None
        )
        stats = np.round(
            np.mean([[r["seconds"], (r["evals"] or 0) / 1e6] for r in items], 0), 4
        )
        print(*keys, len(valid), "/", len(items), length, stats)
    for x, y in comparisons:
        if tuple(x) not in buckets or tuple(y) not in buckets:
            raise ValueError("unknown comparison")
        print(*x, "vs", *y, compare(buckets[tuple(x)], buckets[tuple(y)]))


def run(folder, out, exe):
    plan = json.loads((folder / "trials.json").read_text())
    rows: list[dict] = []
    pairs: dict[int, list] = defaultdict(list)
    for n, name in [(5, "five"), (6, "six")]:
        g, _, xs = inputs(folder, "fresh", n)
        _, _, dev = inputs(folder, "dev", n)
        known = set()
        for x in np.concatenate((dev, xs)):
            signature = min(c[x[f]].tobytes() for c in g.colors for f in g.frames)
            if signature in known:
                raise ValueError("duplicate puzzle up to rotation")
            known.add(signature)
        native(rows, pairs, g, xs, folder / name, "native" + str(n))
    if len({s[0] for s in plan["runs"]}) != len(plan["runs"]):
        raise ValueError("duplicate group")
    for spec in plan["runs"]:
        audit(folder, spec, rows, pairs)
    for n, solutions in pairs.items():
        if exe:
            rust_states(exe, Geometry(n), solutions)
        print("checked", len(solutions), "size", n, "Rust" if exe else "Python")
    summarize(rows, plan["comparisons"])
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", type=Path)
    args = ap.parse_args()
    run(args.folder, args.out, args.verify)
