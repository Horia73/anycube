"""Audit the blind 5x5 and 6x6 boundary experiments, including all failed attempts."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from five import Five
from five_bench import digest
from five_flex import config, verify
from five_uniform import sample
from n_geometry import Geometry
from n_relax import configure
from n_solve import validate
from n_uniform import direct, facelets
from n_uniform_report import rust_states
from obtm_deadlines import landmarks
from six_routes import configure_bridge

WIDTH = 131072
KEEP = 4096
PILOT = {
    "a": "base split joint back4 reopen",
    "long": "base reach deep late",
    "belt": "base base+mask base+wide base+half base+belt",
}


def record(rows, pairs, g, group, mode, width, i, x, r):
    word = r["word"]
    q = t = z = late = None
    if word is not None:
        g.verify(x, word)
        pairs[g.n].append((x, word))
        q, t, z = landmarks(word)
        threshold = {5: 20, 6: 37}[g.n]
        late = sum(
            "w" in token and not token.endswith("2")
            for token in word.split()[threshold:]
        )
    if not 0 <= r["seconds"] < float("inf") or r.get("evals", 0) < 0:
        raise ValueError("invalid cost")
    rows.append(
        {
            "size": g.n,
            "group": group,
            "case": i + 1,
            "mode": mode,
            "width": width,
            "moves": r["moves"],
            "failed": r.get("failed"),
            "seconds": round(r["seconds"], 6),
            "evals": r.get("evals"),
            "last_wide_quarter": q,
            "late_quarters": late,
            "last_three": t,
            "outer_tail": z,
            "word": word,
            "facelets": facelets(x),
        }
    )


def inputs(file, xs):
    a = np.load(file, allow_pickle=False)
    if a.dtype != np.uint8 or not np.array_equal(a, xs):
        raise ValueError(f"mismatched roots in {file}")


def native(rows, pairs, g, xs, p, group="direct"):
    timing = {
        5: r"(\d+) moves \(centres (\d+) \+ (\d+), edges (\d+) \+ (\d+) \+ (\d+), 3x3x3 (\d+)\), tables \d+ ms, search (\d+) ms",
        6: r"(\d+) moves \(staging (\d+), preparing (\d+), inner reduction (\d+), outer 5x5x5 (\d+)\), tables \d+ ms, search (\d+) ms",
    }
    text = p / ("states.txt" if g.n == 5 else "states6.txt")
    if text.read_text().splitlines() != list(map(facelets, xs)):
        raise ValueError("native inputs differ")
    for i, x in enumerate(xs):
        word = (p / f"solve{i + 1}.txt").read_text().strip()
        meta = (p / f"timing{i + 1}.txt").read_text().strip()
        m = re.fullmatch(timing[g.n], meta)
        if not m:
            raise ValueError(meta)
        length, *stages, ms = map(int, m.groups())
        if sum(stages) != length or len(word.split()) != length:
            raise ValueError("inconsistent native cost")
        record(
            rows,
            pairs,
            g,
            group,
            "native",
            None,
            i,
            x,
            {"word": word, "moves": length, "seconds": ms / 1000},
        )


def audit5(folder, rows, pairs):
    cube = Five(folder / "geometry.json")
    g = Geometry(5)
    pilot = folder / "pilot"
    uniform = folder / "uniform"
    starts = (pilot / "roots.txt").read_text().splitlines()
    if len(starts) != 12:
        raise ValueError("wrong number of pilot cases")
    walks = np.stack([cube.apply(s) for s in starts])
    xs = sample(g, 32, 189003217)
    inputs(pilot / "blind.npy", walks)
    inputs(uniform / "blind.npy", xs)
    native(rows, pairs, g, xs, uniform)

    def check(p, stem, group, roots, arms, width):
        configs = [config(folder, arm, width, KEEP, p / "blind.npy") for arm in arms]
        data = (p / (stem + ".jsonl")).read_text().splitlines()
        if len(data) != len(arms) * len(roots):
            raise ValueError("incomplete trial")
        for a, s in enumerate(data):
            i, j = divmod(a, len(arms))
            k = (j + i) % len(arms)
            r = json.loads(s)
            verify(r, configs[k], i, roots[i], cube)
            record(rows, pairs, g, group, arms[k], width, i, roots[i], r)

    for stem, modes in PILOT.items():
        check(pilot, stem, stem, walks, modes.split(), WIDTH)
    check(uniform, "answers", "direct", xs, ["base", "joint"], WIDTH)
    check(uniform, "full", "direct", xs, ["joint"], 2 * WIDTH)
    check(uniform, "control", "direct", xs, ["base"], 2 * WIDTH)
    confirm = folder / "confirm"
    ys = sample(g, 32, 46214893)
    inputs(confirm / "blind.npy", ys)
    canonical = {
        min(
            c[x[f]].tobytes()
            for c, f in zip(g.colors, g.frames.argsort(1), strict=True)
        )
        for x in np.concatenate([walks, xs, ys])
    }
    if len(canonical) != len(walks) + len(xs) + len(ys):
        raise ValueError("repeated five-layer root under rotations")
    native(rows, pairs, g, ys, confirm, "confirm")
    check(confirm, "answers", "confirm", ys, ["base", "joint"], 2 * WIDTH)


SIX = {
    "factor": "axes,joint,factor",
    "reopen": "flex-reopen",
    "half": "flex-half",
    "two": "flex-two",
    "all": "flex-all",
}


def audit6(folder, rows, pairs):
    g = Geometry(6)
    xs = direct(g, 32, 979091849)
    inputs(folder / "full6.npy", xs)
    p = folder / "six"
    native(rows, pairs, g, xs, p)
    for key, mode in SIX.items():
        cfg = {
            "inputs": "full6",
            "sha": digest(folder / "full6.npy"),
            "models": {
                name: digest(folder / name)
                for name in ["geometry.json", "outer.npz", "stages.npz", "model6.npz"]
            },
            "width": WIDTH,
            "keep": KEEP,
            "device": "cuda",
            "restarts": 4,
        }
        if key == "factor":
            configure(folder, g, mode, cfg, None)
        else:
            configure_bridge(folder, g, mode, cfg, None, None)
        data = (p / (key + ".jsonl")).read_text().splitlines()
        for i, (x, s) in enumerate(zip(xs, data, strict=True)):
            r = json.loads(s)
            validate(r, cfg, g, i, x)
            record(rows, pairs, g, "direct", key, WIDTH, i, x, r)


def summaries(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["size"], r["group"], r["mode"], r["width"])].append(r)
    for k, data in buckets.items():
        a = [r for r in data if r["moves"] is not None]
        avg = np.mean([r["seconds"] for r in data])
        cost = np.mean([(r["evals"] or 0) / 1e6 for r in data])
        measures = (
            np.mean(
                [
                    [
                        r["moves"],
                        r["last_wide_quarter"],
                        r["late_quarters"],
                        r["outer_tail"],
                    ]
                    for r in a
                ],
                axis=0,
            ).round(4)
            if a
            else np.empty(0)
        )
        print(*k, len(a), "/", len(data), measures, round(avg, 4), round(cost, 3))

    def compare(size, a, w, b, z, groups=("direct",)):
        x = [r for g in groups for r in buckets[(size, g, a, w)]]
        y = [r for g in groups for r in buckets[(size, g, b, z)]]
        if (
            len(x) != 32 * len(groups)
            or len(y) != len(x)
            or any(r["moves"] is None for r in x + y)
        ):
            return
        if [r["facelets"] for r in x] != [r["facelets"] for r in y]:
            raise ValueError("unpaired comparison")
        d = np.array([i["moves"] - j["moves"] for i, j in zip(x, y, strict=True)])
        boot = np.random.default_rng(42).choice(d, (10000, len(d))).mean(1)
        print(
            size,
            "+".join(groups),
            a,
            w,
            "vs",
            b,
            z,
            d.mean(),
            np.quantile(boot, [0.025, 0.975]),
            (d < 0).sum(),
            (d == 0).sum(),
            (d > 0).sum(),
        )

    for width in [WIDTH, 2 * WIDTH]:
        compare(5, "joint", width, "base", width)
    compare(5, "joint", 2 * WIDTH, "base", WIDTH)
    compare(5, "joint", 2 * WIDTH, "native", None)
    for groups in [("confirm",), ("direct", "confirm")]:
        compare(5, "joint", 2 * WIDTH, "base", 2 * WIDTH, groups)
        compare(5, "joint", 2 * WIDTH, "native", None, groups)
    for mode in ("reopen", "half", "two", "all"):
        compare(6, mode, WIDTH, "factor", WIDTH)
        compare(6, mode, WIDTH, "native", None)


def run(folder, out, exe):
    rows: list[dict] = []
    pairs: dict[int, list] = defaultdict(list)
    audit5(folder, rows, pairs)
    audit6(folder, rows, pairs)
    for size, words in pairs.items():
        if exe:
            rust_states(exe, Geometry(size), words)
        print(
            "verified",
            size,
            len(words),
            "solutions",
            "with Rust" if exe else "with Python",
        )
    summaries(rows)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
