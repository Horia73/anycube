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
from six_run import PLANS, combine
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


def combined(folder, runs, rows, pairs):
    """Reproduce the fixed ensemble in six_run, including the cost of each try."""
    for n, plan in PLANS.items():
        g, _, xs = inputs(folder, "fresh", n)
        paths = []
        for group, mode, width, keep in plan:
            spec = next(s for s in runs if s[0] == group)
            if spec[1:3] != ["fresh", n] or spec[4:7] != [len(xs), width, keep]:
                raise ValueError("unexpected ensemble parameters")
            records = (folder / "logs" / (group + ".jsonl")).read_text().splitlines()
            arm = [r for r in map(json.loads, records) if r["config"]["mode"] == mode]
            if [r["case"] for r in arm] != list(range(len(xs))):
                raise ValueError("misaligned ensemble inputs")
            paths.append(arm)
        for i, x in enumerate(xs):
            res = combine(g, x, [arm[i] for arm in paths])
            record(rows, pairs, g, "combined" + str(n), "all", "", i, x, res)


def run(folder, out, exe, include_combined=False):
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
    if include_combined:
        combined(folder, plan["runs"], rows, pairs)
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
    ap.add_argument("--combined", action="store_true")
    args = ap.parse_args()
    run(args.folder, args.out, args.verify, args.combined)
