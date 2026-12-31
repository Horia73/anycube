"""Audit the archived 4x4 and 5x5 synthetic-control experiments on CPU."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from cube import Cube
from five import Five
from five_bench import check, digest
from flex_report import compare, rust_rows
from opening_report import read, tabulate
from pair_report import verified


def verify(cli, size, lines, dest):
    dest.write_text("".join(lines))
    text = subprocess.check_output(
        [cli, "verify", "--size", str(size), dest], text=True
    )
    if not text.startswith(f"{len(lines)} of {len(lines)} solved,"):
        raise ValueError("invalid physical solution")
    print(text.strip())


def stats(values, seconds):
    ok = [v for v in values if v is not None]
    return {
        "count": len(values),
        "solved": len(ok),
        "mean": float(np.mean(ok)) if ok else None,
        "best": min(ok, default=None),
        "worst": max(ok, default=None),
        "seconds": float(np.mean(seconds)),
        "p95": float(np.percentile(seconds, 95)),
    }


def four(folder, out, cli):
    names = ["synthetic25", "extended"]
    with (folder / "reference.tsv").open() as f:
        ref = list(csv.DictReader(f, delimiter="\t"))
    data = read(folder / "answers.jsonl")
    config = data[0]["settings"]
    if (
        config["modes"] != names
        or config["width"] != 131072
        or config["limit"] != 76
        or config["trace"] is not None
        or config["quota"] != 3
        or config["cut"] != 18
        or config["seconds"] != 5
        or config["openings"]
        != {
            k: digest(folder / p)
            for k, p in zip(names, ("synthetic.npz", "full.npz"), strict=True)
        }
    ):
        raise ValueError("invalid paired 4x4 settings")
    cube = Cube(folder / "geometry.json")
    rows = verified(
        cube,
        ref,
        data,
        digest(folder / "teacher.npz"),
        rules={m: "late" for m in names},
    )
    if len(rows) != 128 or any(r[k + "_overflows"] for r in rows for k in names):
        raise ValueError("incomplete or overflowed 4x4 search")
    verify(
        cli,
        4,
        list(rust_rows(cube, rows, ["native", "single", *names])),
        out / "replay4.tsv",
    )
    tabulate(out / "direct444-synthetic.tsv", rows)
    summary = {}
    for name in names:
        summary[name] = stats(
            [r[name] for r in rows], [r[name + "_seconds"] for r in rows]
        )
    common = [r for r in rows if all(r[m] is not None for m in names)]
    if common:
        summary["paired"] = compare(*[[r[m] for r in common] for m in names])
    return summary


def five(folder, out, cli, split):
    cube = Five(folder / "geometry.json")
    inputs = folder / (split + ".npy")
    starts = (folder / (split + ".txt")).read_text().splitlines()
    roots = np.load(inputs, allow_pickle=False)
    with (folder / (split + "-base.tsv")).open() as f:
        baseline = list(csv.reader(f, delimiter="\t"))
    records = []
    lines = []
    for i, (state, word, b) in enumerate(zip(roots, starts, baseline, strict=True)):
        if (
            int(b[0]) != i
            or int(b[2]) != len(b[4].split())
            or len(word.split()) != 250
            or not np.array_equal(cube.apply(word), state)
        ):
            raise ValueError("bad baseline")
        cube.verify(state, b[4])
        records.append(
            {"case": i + 1, "scramble": word, "native": int(b[2]), "native_word": b[4]}
        )
        lines.append(word + "\t" + b[4] + "\n")
    if len(records) != 64 or len(set(starts)) != len(starts):
        raise ValueError("incomplete split")
    summary: dict = {"native": float(np.mean([r["native"] for r in records]))}
    for path in sorted((folder / split).glob("*.jsonl")):
        data = read(path)
        config = data[0]["config"]
        if config["inputs"] != digest(inputs) or config["geometry"] != digest(
            folder / "geometry.json"
        ):
            raise ValueError("wrong roots or geometry")
        names: dict[str, str] = {}
        for arm, model in config["models"].items():
            if arm == "relay":
                expected = [
                    digest(folder / "stages.npz"),
                    digest(
                        folder / ("outer.npz" if config.get("outer") else "pure.npz")
                    ),
                ]
                name = path.stem
            else:
                expected = digest(folder / (arm + ".npz"))
                name = arm
            if model != expected or name in summary or name in names.values():
                raise ValueError("invalid checkpoint or duplicate run")
            names[arm] = name
        for i, (row, r) in enumerate(zip(data, records, strict=True)):
            check(row, cube, roots, i, config)
            for arm, name in names.items():
                res = row["results"][arm]
                if not 0 <= res["seconds"] < 1000:
                    raise ValueError("bad time")
                r[name] = res["moves"]
                r[name + "_seconds"] = round(res["seconds"], 6)
                r[name + "_word"] = res["word"]
                if res["word"] is not None:
                    lines.append(r["scramble"] + "\t" + res["word"] + "\n")
        for arm, name in names.items():
            items = [row["results"][arm] for row in data]
            lengths = [r[name] for r in records]
            summary[name] = stats(lengths, [v["seconds"] for v in items])
            if all(v is not None for v in lengths):
                summary[name]["vs_native"] = compare(
                    [r["native"] for r in records], lengths
                )
                if arm == "relay":
                    summary[name]["prefix"] = float(
                        np.mean([v["prefix"] for v in items])
                    )
                    summary[name]["steps"] = [
                        float(np.mean([v[k][2] for v in items])) for k in "abcpe"
                    ]
    if len(summary) < 2:
        raise ValueError("missing benchmark")
    if "double" in summary:
        add_portfolios(folder, split, records, cube, roots, lines, summary)
    verify(cli, 5, lines, out / ("replay-" + split + ".tsv"))
    tabulate(out / ("direct555-" + split + ".tsv"), records)
    return summary


def add_portfolios(folder, split, records, cube, roots, lines, summary):
    # The neural result is computed before either comparison solution is read.
    if split == "roots":
        with (folder / "hybrid555-combined.tsv").open() as f:
            earlier = list(csv.reader(f, delimiter="\t"))
        for r, state, (start, word) in zip(records, roots, earlier, strict=True):
            if r["scramble"] != start:
                raise ValueError("hybrid case mismatch")
            cube.verify(state, word)
            r["earlier"] = len(word.split())
            r["earlier_word"] = word
    bases = ["native", "earlier"] if split == "roots" else ["native"]
    for base in bases:
        name = base + "_plus_double"
        for state, r in zip(roots, records, strict=True):
            win = r["double"] is not None and r["double"] < r[base]
            picked = "double" if win else base
            word = r[picked + "_word"]
            cube.verify(state, word)
            r[name] = len(word.split())
            r[name + "_word"] = word
            lines.append(r["scramble"] + "\t" + word + "\n")
        before = [r[base] for r in records]
        after = [r[name] for r in records]
        summary[name] = {
            "mean": float(np.mean(after)),
            "improvement": compare(before, after),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/anycube"))
    parser.add_argument("--runs", nargs="+", default=["control4", "roots", "fresh"])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.runs:
        summary = (
            four(args.folder / "control4", args.out, args.cli)
            if name == "control4"
            else five(args.folder, args.out, args.cli, name)
        )
        print(name, json.dumps(summary, allow_nan=False))
        (args.out / (name + ".json")).write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
