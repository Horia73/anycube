"""Audit the new beams against fixed reference solutions using all 96 facelets."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from cube import SOLVED, Cube
from flex_report import compare, rust_rows


def verified(cube, reference, results, model, *, rules=None):
    if not reference or len(reference) != len(results):
        raise ValueError("one result per reference position required")
    settings = results[0]["settings"]
    if settings["model"] != model:
        raise ValueError("wrong checkpoint")
    goals = {SOLVED[f].tobytes() for f in cube.frames}
    rows = []
    for i, (ref, r) in enumerate(zip(reference, results), 1):
        a = np.array(["URFDLB".index(v) for v in ref["facelets"]], np.uint8)
        if (
            int(ref["case"]) != i
            or r["case"] != i
            or hashlib.sha256(a.tobytes()).hexdigest() != r["id"]
            or r["settings"] != settings
        ):
            raise ValueError("input, settings or case mismatch")
        item = {
            "case": i,
            "facelets": ref["facelets"],
            "native_word": ref["native_word"],
        }
        for k in ("native", "single"):
            word = ref[k + "_word"]
            if (
                int(ref[k]) != len(word.split())
                or cube.apply(word, a).tobytes() not in goals
            ):
                raise ValueError("invalid reference")
            item[k] = int(ref[k])
            item[k + "_word"] = word
        for mode in settings["modes"]:
            quota = None
            rule = mode if rules is None else rules[mode]
            if rule == "late":
                quota = settings["quota"]
            elif rule.startswith("q") and rule[1:].isdigit():
                quota = int(rule[1:])
            elif rule not in ("forward", "paired"):
                raise ValueError("unknown mode")
            rec = r[mode]
            t = rec["seconds"]
            if not math.isfinite(t) or t < 0 or min(rec["depth"], rec["overflows"]) < 0:
                raise ValueError("invalid timing or counters")
            word = rec["word"]
            item[mode] = rec["moves"]
            item[mode + "_word"] = word
            item[mode + "_seconds"] = round(t, 6)
            item[mode + "_depth"] = rec["depth"]
            item[mode + "_gap"] = rec.get("gap")
            item[mode + "_late"] = rec.get("late")
            item[mode + "_timeout"] = int(rec.get("timeout", False))
            item[mode + "_overflows"] = rec["overflows"]
            if word is None:
                if any(rec.get(k) is not None for k in ("moves", "gap", "late")):
                    raise ValueError("invalid missed solution")
                continue
            if cube.apply(word, a).tobytes() not in goals:
                raise ValueError("sticker replay failed")
            turns = [cube.names.index(t) for t in word.split()]
            late = sum(m >= 18 and m % 3 != 1 for m in turns[settings["cut"] :])
            if late != rec["late"] or quota is not None and late > quota:
                raise ValueError("incorrect late budget")
            if (
                len(turns) != rec["moves"]
                or len(turns) > settings["limit"]
                or not 0 <= rec["gap"] <= 7 + settings["extra"]
                or rec["depth"] + rec["gap"] != len(turns)
            ):
                raise ValueError("invalid length or bridge")
            # Verify the claimed meeting using the absolute physical
            # turns in the original frame, independent of the CUDA index.
            n_back = rec["depth"] // 2 if rule == "paired" else 0
            split = len(turns) - n_back
            y = cube.apply(word, a)
            for m in turns[split:][::-1]:
                y = y[cube.raw[m // 3 * 3 + 2 - m % 3]]
            if not np.array_equal(cube.apply(" ".join(word.split()[:split]), a), y):
                raise ValueError("inconsistent meeting")
        rows.append(item)
    return rows


def summary(rows, modes):
    info = {}
    for mode in modes:
        solved = [x for x in rows if x[mode] is not None]
        lengths = [r[mode] for r in solved]
        times = [r[mode + "_seconds"] for r in rows]
        info[mode] = {
            "n": len(rows),
            "solved": len(solved),
            "timeouts": sum(x[mode + "_timeout"] for x in rows),
            "overflows": sum(x[mode + "_overflows"] for x in rows),
            "solved_mean": sum(lengths) / len(solved) if solved else None,
            "distribution": dict(sorted(Counter(lengths).items())),
            "late_counts": dict(
                sorted(Counter(x[mode + "_late"] for x in solved).items())
            ),
            "at_most_37": sum(d <= 37 for d in lengths),
            "mean_s": float(np.mean(times)),
            "p95_s": float(np.percentile(times, 95)),
            "max_s": max(times),
            "beat_single": sum(x[mode] < x["single"] for x in solved),
            "beat_native": sum(x[mode] < x["native"] for x in solved),
            "saved": sum(max(0, x["single"] - x[mode]) for x in solved),
        }
        if "forward" in modes and mode != "forward":
            matches = [x for x in solved if x["forward"] is not None]
            if matches:
                info[mode]["common"] = len(matches)
                info[mode]["vs_forward"] = compare(
                    [x["forward"] for x in matches], [x[mode] for x in matches]
                )
    baseline = [r["single"] for r in rows]
    best = [
        min([r["single"]] + [r[m] for m in modes if r[m] is not None]) for r in rows
    ]
    return {
        "modes": info,
        "baseline": float(np.mean(baseline)),
        "combined": float(np.mean(best)),
        "comparison": compare(baseline, best),
    }


def check_retries(cube, results, rows, extra):
    """Preserve first-pass misses, recording each new hold separately."""
    missed = [item["case"] for item in rows if item["paired"] is None]
    holds = (7, 13, 19, 4, 16)
    out = [item.copy() for item in rows]
    for item in out:
        item["attempts"] = 0
        item["retry_seconds"] = 0.0
        item["retry_word"] = None
        item["retry"] = None
    index = 0
    for case in missed:
        orig = results[case - 1]
        item = out[case - 1]
        start = np.array(["URFDLB".index(v) for v in item["facelets"]], np.uint8)
        for hold in holds:
            if index >= len(extra):
                raise ValueError("missing retry")
            row = extra[index]
            index += 1
            if row["case"] != case or row["id"] != orig["id"] or row["hold"] != hold:
                raise ValueError("retry does not match input or hold")
            t = row["seconds"]
            if not math.isfinite(t) or t < 0:
                raise ValueError("invalid retry time")
            item["attempts"] += 1
            item["retry_seconds"] += round(t, 6)
            word = row["word"]
            if word is None:
                continue
            end = cube.apply(word, start)
            if not np.any((SOLVED[cube.frames] == end).all(1)):
                raise ValueError("bad retry solution")
            n = len(word.split())
            if n > orig["settings"]["limit"] or n != row["depth"] + row["gap"]:
                raise ValueError("incorrect retry length")
            item["retry_word"] = word
            item["retry"] = n
            break
    if index != len(extra):
        raise ValueError("unexpected additional retry")
    for item in out:
        item["paired_final"] = (
            item["paired"] if item["paired"] is not None else item["retry"]
        )
        item["paired_total_seconds"] = round(
            item["paired_seconds"] + item["retry_seconds"], 6
        )
    counts = [r["paired_final"] for r in out if r["paired_final"] is not None]
    return out, {
        "missed": missed,
        "additional_attempts": len(extra),
        "solved": len(counts),
        "mean_solved": sum(counts) / len(counts) if counts else None,
        "mean_s": float(np.mean([r["paired_total_seconds"] for r in out])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--model", type=Path, default=Path("pair.npz"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--rows", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retries", type=Path)
    parser.add_argument("--rust", type=Path, required=True)
    args = parser.parse_args()
    with args.reference.open() as f:
        ref = list(csv.DictReader(f, delimiter="\t"))
    results = [json.loads(line) for line in args.rows.read_text().splitlines()]
    cube = Cube(args.geometry)
    model = hashlib.sha256(args.model.read_bytes()).hexdigest()
    rows = verified(cube, ref, results, model)
    modes = results[0]["settings"]["modes"]
    report = summary(rows, modes)
    if args.retries is not None:
        extra = [json.loads(line) for line in args.retries.read_text().splitlines()]
        rows, report["retries"] = check_retries(cube, results, rows, extra)
        modes = [*modes, "retry"]
    with args.out.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    args.rust.write_text("".join(rust_rows(cube, rows, ["native", "single", *modes])))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
