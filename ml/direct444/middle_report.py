"""Audit paired direct and multi-reduction searches on fixed inputs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube
from flex_report import compare, rust_rows
from middle_bench import MODES, settings
from opening_bench import existing
from opening_data import facelets
from opening_fresh import read_tsv, separated
from opening_report import read, tabulate


def lengths(cube, x, word, moves):
    path = [cube.names.index(t) for t in word.split()]
    if moves != len(path) or not np.any(
        (cube.apply(word, x) == SOLVED[cube.frames]).all(1)
    ):
        raise ValueError("invalid length or sticker replay")
    q = max((i for i, t in enumerate(path, 1) if t >= 18 and t % 3 != 1), default=0)
    w = max((i for i, t in enumerate(path, 1) if t >= 18), default=0)
    return q, w - q, len(path) - w


def audit(cube, rows, states, file, config, names):
    if (
        list(names) != config["modes"]
        or len(rows) != len(states)
        or existing(file, states, config) != len(rows)
    ):
        raise ValueError("missing cases or modes")
    for x, row, r in zip(states, rows, read(file)):
        if int(row["case"]) != r["case"] or not np.array_equal(
            x, facelets(row["facelets"])
        ):
            raise ValueError("reference mismatch")
        for mode, name in names.items():
            a = r[mode]
            if name in row or not math.isfinite(a["seconds"]) or a["seconds"] < 0:
                raise ValueError("inconsistent name or time")
            word, n = a["word"], a["moves"]
            row[name] = n
            row[name + "_word"] = word
            row[name + "_seconds"] = round(a["seconds"], 6)
            parts = (None, None, None)
            if word is not None:
                parts = lengths(cube, x, word, n)
            elif n is not None:
                raise ValueError("missing word")
            for part, value in zip(("start", "middle", "finish"), parts):
                row[name + "_" + part] = value
            if mode in ("hybrid", "split"):
                if (
                    not 0 <= a["reductions"] <= a["grouped"]
                    or a["depth"] > config["through"]
                ):
                    raise ValueError("bad reduction count")
                if word is not None and (
                    not a["reductions"]
                    or not a["first"] <= n - parts[-1] <= a["depth"]
                    or n > 52
                ):
                    raise ValueError("inconsistent reduction")
                row[name + "_reductions"] = a["reductions"]
                row[name + "_first"] = a["first"]
            elif word is not None:
                if not 0 <= a["gap"] <= 8 or a["depth"] + a["gap"] != n or n > 76:
                    raise ValueError("invalid bridge")
                if sum("w" in m and "2" not in m for m in word.split()[18:]) > 3:
                    raise ValueError("late wide quota exceeded")
                if a["overflows"]:
                    raise ValueError("bridge overflow")


def table(cube, ref, states):
    rows = []
    for i, (x, row) in enumerate(zip(states, ref), 1):
        if int(row["case"]) != i or not np.array_equal(facelets(row["facelets"]), x):
            raise ValueError("case mismatch")
        if "native" in row:
            n, word = int(row["native"]), row["native_word"]
        else:
            n, word = int(row["moves"]), row["solution"]
        lengths(cube, x, word, n)
        rows.append(
            {"case": i, "facelets": row["facelets"], "native": n, "native_word": word}
        )
    return rows


def summary(rows, names, pairs):
    report: dict = {}
    for key in ["native", *names]:
        ok = [r for r in rows if r[key] is not None]
        item: dict = {"solved": len(ok)}
        if ok:
            item.update(
                mean=float(np.mean([r[key] for r in ok])), best=min(r[key] for r in ok)
            )
        if key != "native":
            sec = [r[key + "_seconds"] for r in rows]
            item.update(
                seconds=float(np.mean(sec)),
                p95=float(np.percentile(sec, 95)),
                maximum=max(sec),
            )
            if ok:
                item["parts"] = [
                    float(np.mean([r[key + "_" + s] for r in ok]))
                    for s in ("start", "middle", "finish")
                ]
        report[key] = item
    for a, b in pairs:
        if all(r[a] is not None and r[b] is not None for r in rows):
            report[a + "_to_" + b] = compare([r[a] for r in rows], [r[b] for r in rows])
    return report


def finish_costs(cube, labels, costs):
    """Audit the outer continuations from the recorded physical G2 roots."""
    changed = [r for r in labels if int(r["moves"]) < int(r["before"])]
    if not costs or len(changed) != len(costs):
        raise ValueError("one pair per shortened G2 path required")
    old: list[int] = []
    new: list[int] = []
    for r, pair in zip(changed, costs, strict=True):
        if (
            any(pair[k] != r[k] for k in ("case", "q", "before"))
            or pair["after"] != r["moves"]
        ):
            raise ValueError("mismatched price row")
        start = facelets(r["root"])
        q = int(r["q"])
        for word, size, mode, dst in (
            (pair["old_middle"], pair["before"], "old", old),
            (r["word"], pair["after"], "new", new),
        ):
            n = int(pair[mode + "_total"])
            suffix = pair[mode + "_finish"]
            parts = lengths(cube, start, word + " " + suffix, n - q)
            if parts != (0, int(size), len(suffix.split())):
                raise ValueError("inconsistent reduction boundary")
            dst.append(n)
    return {
        "old": float(np.mean(old)),
        "new": float(np.mean(new)),
        "both": float(np.mean(np.minimum(old, new))),
        **compare(old, new),
    }


def combine(rows):
    """Keep actual words and the chosen source. These runs incur extra work."""
    data: dict = {}
    for label, choices in (
        ("native_split", ("native", "split")),
        ("three", ("split", "hybrid", "hybrid_exact")),
        ("all_four", ("native", "split", "hybrid", "hybrid_exact")),
    ):
        for r in rows:
            hit = [m for m in choices if r[m] is not None]
            which = min(hit, key=r.__getitem__) if hit else None
            r[label + "_source"] = which
            r[label] = r[which] if which else None
            r[label + "_word"] = r[which + "_word"] if which else None
        ok = [r for r in rows if r[label] is not None]
        data[label] = {"solved": len(ok)}
        if ok:
            data[label]["mean"] = float(np.mean([r[label] for r in ok]))
        if len(ok) == len(rows):
            data[label]["vs_native"] = compare(
                [r["native"] for r in rows], [r[label] for r in rows]
            )
    return data


def run(folder, out, pilot):
    cube = Cube(folder / "geometry.json")
    dev = read_tsv(folder / "reference.tsv")
    if pilot:
        states = np.load(folder / "inputs.npy", allow_pickle=False)[:64]
        rows = table(cube, dev, states)
        names = {m: m for m in MODES}
        audit(
            cube,
            rows,
            states,
            folder / "pilot.jsonl",
            settings(MODES, 32768, 131072, 29, folder),
            names,
        )
        arms = list(names)
        pairs = [("control", "adapt"), ("adapt", "long"), ("split", "hybrid")]
    else:
        new = read_tsv(folder / "new.tsv")
        other = [
            r
            for file in ("blind.tsv", "train.tsv", "quality.tsv", "valid.tsv")
            for r in read_tsv(folder / file)
        ]
        states = separated(cube, new, dev + other)
        rows = table(cube, new, states)
        arms = []
        for source, modes in [
            ("base", {"control": "control", "split": "split"}),
            ("ordinary", {"adapt": "adapt", "hybrid": "hybrid"}),
            ("certified", {"adapt": "adapt_exact", "hybrid": "hybrid_exact"}),
        ]:
            weights = "certified.npz" if source == "certified" else "middle.npz"
            cfg = settings(modes, 131072, 524288, 29, folder, weights)
            audit(cube, rows, states, folder / (source + ".jsonl"), cfg, modes)
            arms.extend(modes.values())
        pairs = [
            ("control", "adapt"),
            ("control", "adapt_exact"),
            ("adapt", "adapt_exact"),
            ("split", "hybrid"),
            ("split", "hybrid_exact"),
            ("hybrid", "hybrid_exact"),
            ("control", "split"),
            ("native", "split"),
            ("native", "hybrid_exact"),
        ]
    if len(rows) != 64:
        raise ValueError("expected 64 cases")
    result = summary(rows, arms, pairs)
    if not pilot:
        extra = combine(rows)
        result.update(extra)
        arms.extend(extra)
    tabulate(out.with_suffix(".tsv"), rows)
    out.with_suffix(".replay").write_text(
        "".join(rust_rows(cube, rows, ["native", *arms]))
    )
    if not pilot:
        result["training_endpoints"] = finish_costs(
            cube,
            read_tsv(folder / "direct444-middle-labels.tsv"),
            read_tsv(folder / "costs.tsv"),
        )
    out.with_suffix(".json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for arm in ["native", *arms]:
        print(arm, result[arm])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.folder, args.out, args.pilot)


if __name__ == "__main__":
    main()
