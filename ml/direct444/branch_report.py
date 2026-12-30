"""Reproduce the two pre-pairing results from the saved sticker inputs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from cube import Cube
from flex_report import centre_trace, compare, phase, read, rust_rows, verify
from fresh_report import add_fresh, report_fresh
from mean_bound import upper_millimoves
from return_bound import in_family

METHODS = ("shape", "location")


def checked(cube, reference, seeds, rows):
    configs = {json.dumps(r["settings"], sort_keys=True) for r in rows.values()}
    if len(configs) != 1:
        raise ValueError("settings changed during measurement")
    for i, orig in enumerate(reference, 1):
        a = np.array(["URFDLB".index(v) for v in orig["facelets"]], np.uint8)
        ident = hashlib.sha256(a.tobytes()).hexdigest()
        if int(orig["case"]) != i or ident != seeds[i]["id"] or ident != rows[i]["id"]:
            raise ValueError("wrong position")
        seed = seeds[i]["seed"]
        verify(cube, a, seed)
        if not in_family(cube, seed["solution"], 15, 28):
            raise ValueError("unexpected first-pass path")
        if seed["solution"] != orig["seed_word"] or round(seed["seconds"], 6) != float(
            orig["seed_seconds"]
        ):
            raise ValueError("different initial search")
        ans = {"case": i, "facelets": orig["facelets"]}
        for k in ("native", "seed", "reference", "control", "guided"):
            word = orig[k + "_word"]
            cube.verify(a, word)
            if int(orig[k]) != len(word.split()):
                raise ValueError("baseline length mismatch")
            ans[k] = len(word.split())
            ans[k + "_word"] = word
        for k in METHODS:
            item = rows[i][k]
            verify(cube, a, item)
            if item["moves"] is None or item["moves"] > seed["moves"]:
                raise ValueError("lost seed answer")
            if item["seconds"] < seed["seconds"]:
                raise ValueError("missing first pass time")
            if len(set(item["parts"])) != len(item["parts"]):
                raise ValueError("repeated opening")
            for seen, kept in item["gates"]:
                if not 0 <= kept <= seen:
                    raise ValueError("inconsistent gate counts")
            word = item["solution"]
            if not in_family(cube, word, 15, 28):
                raise ValueError("path outside the counted family")
            _, departures, wide = centre_trace(cube, a, word)
            ans[k] = item["moves"]
            ans[k + "_word"] = word
            ans[k + "_seconds"] = round(item["seconds"], 6)
            ans[k + "_quarter"] = phase(cube, word)
            ans[k + "_wide"] = wide
            ans[k + "_departures"] = departures
            ans[k + "_parts"] = len(item["parts"])
            ans[k + "_seen"] = sum(s for s, _ in item["gates"])
            ans[k + "_kept"] = sum(v for _, v in item["gates"])
            ans[k + "_reductions"] = sum(item["reductions"])
            for cost in ("stage", "matching", "outer"):
                ans[k + "_" + cost] = round(item[cost], 6)
        yield ans


def results(rows):
    out = {}
    for k in METHODS:
        lengths = [x[k] for x in rows]
        seconds = [x[k + "_seconds"] for x in rows]
        info = {
            "mean": np.mean(lengths),
            "counts": dict(sorted(Counter(lengths).items())),
            "mean_s": np.mean(seconds),
            "p95_s": np.percentile(seconds, 95),
            "max_s": max(seconds),
            "over_8": sum(x >= 8 for x in seconds),
            "at_most_37": sum(x <= 37 for x in lengths),
            "reopened": sum(x[k + "_departures"] > 0 for x in rows),
        }
        for f in ("seen", "kept", "reductions", "parts", "stage", "matching", "outer"):
            info[f] = sum(x[k + "_" + f] for x in rows)
        out[k] = info
        for ref in (
            ("control", "seed") if k == "shape" else ("control", "seed", "shape")
        ):
            out[ref + "_to_" + k] = compare([x[ref] for x in rows], lengths)
    keys = ("control", "guided", "native", "reference", *METHODS)
    if "single" in rows[0]:
        out.update(report_fresh(rows))
        keys += ("single",)
    best = [min(x[k] for k in keys if x[k] is not None) for x in rows]
    out["shortest_across_listed_runs"] = {
        "mean": np.mean(best),
        "mean_optimum_upper_99": upper_millimoves(best) / 1000,
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "reference", "seeds", "rows", "save"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--rust", type=Path)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    with args.reference.open() as f:
        baseline = list(csv.DictReader(f, delimiter="\t"))
    if len(baseline) != 128:
        raise ValueError("expected 128 positions")
    pairs = read(args.rows, len(baseline))
    expected = hashlib.sha256(args.seeds.read_bytes()).hexdigest()
    if pairs[1]["settings"]["seeds"] != expected:
        raise ValueError("wrong seed file")
    rows = list(checked(cube, baseline, read(args.seeds, len(baseline)), pairs))
    methods = ("native", "seed", "reference", "control", "guided", *METHODS)
    if args.fresh:
        fresh = read(args.fresh, len(baseline))
        if fresh[1]["settings"]["model"] != pairs[1]["settings"]["model"]:
            raise ValueError("different spatial model")
        add_fresh(cube, rows, fresh)
        methods += ("early", "single")
    if args.rust:
        args.rust.write_text("".join(rust_rows(cube, rows, methods)))
    with args.save.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(results(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
