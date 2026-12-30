"""Audit an unseeded run and its intermediate answers on the branch benchmark."""

import hashlib
import json
import math
from collections import Counter

import numpy as np
from cuda444.late import late_partitions
from flex_report import centre_trace, compare, phase, verify
from return_bound import in_family


def add_fresh(cube, rows, records):
    if len({json.dumps(x["settings"], sort_keys=True) for x in records.values()}) != 1:
        raise ValueError("inconsistent fresh settings")
    schedule = list(late_partitions(0, 1))
    for row in rows:
        rec = records[row["case"]]
        state = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
        if rec["id"] != hashlib.sha256(state.tobytes()).hexdigest():
            raise ValueError("wrong fresh input")
        verify(cube, state, rec)
        early = rec["early"]
        if (
            early["parts"] != list(range(len(early["parts"])))
            or len(early["parts"]) > 27
            or rec["parts"] != schedule[: len(rec["parts"])]
        ):
            raise ValueError("invalid or repeated fresh opening")
        if not 0 <= rec["early_seconds"] <= rec["seconds"] or not math.isfinite(
            rec["seconds"]
        ):
            raise ValueError("missing first sweep time")
        row["early_parts"] = len(early["parts"])
        row["single_parts"] = len(rec["parts"])
        row["single_streamed"] = rec["streamed"]
        for key, word, time, q, w in (
            ("early", rec["early_word"], rec["early_seconds"], 15, 28),
            ("single", rec["solution"], rec["seconds"], 16, 29),
        ):
            row[key] = None
            row[key + "_word"] = word
            row[key + "_seconds"] = round(time, 6)
            row[key + "_quarter"] = row[key + "_departures"] = row[key + "_wide"] = None
            if word is None:
                continue
            cube.verify(state, word)
            if not in_family(cube, word, q, w):
                raise ValueError("outside fresh path family")
            row[key] = len(word.split())
            row[key + "_quarter"] = phase(cube, word)
            _, row[key + "_departures"], row[key + "_wide"] = centre_trace(
                cube, state, word
            )
        if row["early"] is not None and (
            row["single"] is None or row["single"] > row["early"]
        ):
            raise ValueError("dropped early solution")


def report_fresh(rows):
    out = {}
    for key in ("early", "single"):
        lengths = [x[key] for x in rows if x[key] is not None]
        seconds = [x[key + "_seconds"] for x in rows]
        complete = len(lengths) == len(rows)
        out[key] = {
            "solved": len(lengths),
            "missing": len(rows) - len(lengths),
            "mean": np.mean(lengths) if complete else None,
            "counts": dict(sorted(Counter(lengths).items())),
            "mean_s": np.mean(seconds),
            "p95_s": np.percentile(seconds, 95),
            "max_s": max(seconds),
            "over_8": sum(x >= 8 for x in seconds),
            "at_most_37": sum(x <= 37 for x in lengths),
            "reopened": sum(bool(x[key + "_departures"]) for x in rows),
            "parts": sum(x[key + "_parts"] for x in rows),
        }
        if complete:
            for ref in ("native", "reference", "control", "shape", "location", "early"):
                if ref != key and all(x[ref] is not None for x in rows):
                    out[ref + "_to_" + key] = compare([x[ref] for x in rows], lengths)
    return out
