"""Recheck the pilot directly on the sampled facelets before comparing paired arms."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube
from cuda444.g2geom import CT
from mean_bound import replay, upper_millimoves

ARMS = ("seed", "reference", "control", "guided")


def compare(before, after):
    a = np.asarray(before, dtype=np.int64)
    b = np.asarray(after, dtype=np.int64)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("one result per input required")
    x = a - b
    rng = np.random.default_rng(42)
    boot = x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1)
    return {
        "saved": float(x.mean()),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "wins": int(sum(x > 0)),
        "ties": int(sum(x == 0)),
        "losses": int(sum(x < 0)),
    }


def phase(cube, word):
    moves = [cube.names.index(name) for name in word.split()]
    return max((j for j, m in enumerate(moves, 1) if m >= 18 and m % 3 != 1), default=0)


def centre_trace(cube, state, word):
    """Track actual losses of opposite-colour grouping, in any cube orientation."""
    first = None
    was_grouped = False
    departures = last_wide = 0
    for j, name in enumerate(["", *word.split()]):
        if j:
            move = cube.names.index(name)
            state = state[cube.raw[move]]
            if move >= 18:
                last_wide = j
        axes = state[CT].reshape(3, 8) % 3
        grouped = bool((axes == axes[:, :1]).all())
        if grouped and first is None:
            first = j
        if was_grouped and not grouped:
            departures += 1
        was_grouped = grouped
    if not was_grouped:
        raise ValueError("solution ends with ungrouped centres")
    return first, departures, last_wide


def verify(cube, state, item):
    elapsed = item["seconds"]
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid elapsed time")
    word = item["solution"]
    if word is None:
        if item["moves"] is not None or item["quarter"] is not None:
            raise ValueError("inconsistent miss")
        return
    if item["moves"] != len(word.split()) or item["quarter"] != phase(cube, word):
        raise ValueError("wrong length or phase")
    cube.verify(state, word)


def read(path, n):
    result = {}
    for line in path.read_text().splitlines():
        obj = json.loads(line)
        if obj["case"] in result:
            raise ValueError("duplicate case")
        result[obj["case"]] = obj
    if set(result) != set(range(1, n + 1)):
        raise ValueError(f"{path} does not cover 1..{n}")
    return result


def combine(cube, inputs, base, arms):
    replay(cube, inputs, len(inputs))
    for i, inp in enumerate(inputs, 1):
        state = np.array(["URFDLB".index(v) for v in inp["facelets"]], np.uint8)
        ident = hashlib.sha256(state.tobytes()).hexdigest()
        if not (ident == base[i]["id"] == arms[i]["id"]):
            raise ValueError("wrong position")
        row = {
            "case": i,
            "facelets": inp["facelets"],
            "native": int(inp["moves"]),
            "native_word": inp["solution"],
        }
        for k in ARMS:
            item = (base if k in ("seed", "reference") else arms)[i][k]
            verify(cube, state, item)
            if k != "seed":
                if row["seed"] is not None and (
                    item["moves"] is None or item["moves"] > row["seed"]
                ):
                    raise ValueError("dropped incumbent")
                if item["seconds"] < base[i]["seed"]["seconds"]:
                    raise ValueError("missing seed time")
            row[k] = item["moves"]
            row[k + "_word"] = item["solution"]
            row[k + "_seconds"] = round(item["seconds"], 6)
            row[k + "_quarter"] = item["quarter"]
            trace = (None, None, None)
            if item["solution"] is not None:
                trace = centre_trace(cube, state, item["solution"])
            for name, value in zip(("first_grouped", "departures", "wide"), trace):
                row[k + "_" + name] = value
        for k in ("control", "guided"):
            data = arms[i][k]
            for field in ("ranked", "roots", "late"):
                row[k + "_" + field] = data[field]
            row[k + "_parts"] = len(data["parts"])
        yield row


def summary(rows):
    report = {}
    for k in ("native", *ARMS):
        good = [r for r in rows if r[k] is not None]
        moves = [r[k] for r in good]
        data = {
            "solved": len(good),
            "missing": len(rows) - len(good),
            "counts": dict(sorted(Counter(moves).items())),
        }
        if len(good) == len(rows):
            data.update(
                mean=float(np.mean(moves)), at_most_37=sum(n <= 37 for n in moves)
            )
        if k != "native":
            elapsed = [r[k + "_seconds"] for r in rows]
            data.update(
                mean_s=float(np.mean(elapsed)),
                p95_s=float(np.percentile(elapsed, 95)),
                max_s=max(elapsed),
                over8=sum(t >= 8 for t in elapsed),
                late_winners=sum(r[k + "_quarter"] > 17 for r in good),
                reopened=sum(r[k + "_departures"] > 0 for r in good),
                outer_tail_moves=sum(r[k] - r[k + "_wide"] for r in good),
            )
        report[k] = data
    for a, b in (
        ("seed", "reference"),
        ("reference", "control"),
        ("reference", "guided"),
        ("control", "guided"),
        ("native", "guided"),
    ):
        if report[a]["missing"] == 0 and report[b]["missing"] == 0:
            report[a + "_to_" + b] = compare([r[a] for r in rows], [r[b] for r in rows])
    return report


def rust_rows(cube, rows, methods=("native", *ARMS)):
    """Use the inverse of the native word to reproduce the input up to recoloring."""
    for r in rows:
        a = np.array(["URFDLB".index(v) for v in r["facelets"]], np.uint8)
        held = cube.apply(r["native_word"], a)
        colors = held[::16]
        if not np.any((cube.colors == colors).all(axis=1)):
            raise ValueError("native solution has a nonphysical frame")
        inverse = []
        for m in r["native_word"].split()[::-1]:
            j = cube.names.index(m)
            inverse.append(cube.names[j // 3 * 3 + 2 - j % 3])
        scramble = " ".join(inverse)
        if not np.array_equal(colors[cube.apply(scramble, SOLVED)], a):
            raise ValueError("inverse scramble does not reproduce the position")
        for arm in methods:
            if r[arm] is not None:
                yield scramble + "\t" + r[arm + "_word"] + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--arms", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    parser.add_argument("--rust", type=Path)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    with args.native.open() as f:
        inputs = list(csv.DictReader(f, delimiter="\t"))
    n = len(inputs)
    if n != 128:
        raise ValueError("pilot requires 128 inputs")
    rows = list(combine(cube, inputs, read(args.base, n), read(args.arms, n)))
    report = summary(rows)
    # This combines multiple runs for a bound on the population. It is
    # never counted as a single solver invocation or an eight-second arm.
    best = [min(r[k] for k in ("native", *ARMS) if r[k] is not None) for r in rows]
    report["best_across_runs"] = {
        "mean": float(np.mean(best)),
        "counts": dict(sorted(Counter(best).items())),
        "optimal_population_mean_upper_99": upper_millimoves(best) / 1000,
    }
    with args.save.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    if args.rust:
        args.rust.write_text("".join(rust_rows(cube, rows)))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
