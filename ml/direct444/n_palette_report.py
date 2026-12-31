"""Audit the colour-choice ablation with paired end-to-end comparisons on 6x6."""

import argparse
from pathlib import Path

import numpy as np
from n_geometry import Geometry
from n_refine_report import config_for, evaluate, rust_verify, starts
from n_report import read, table

MODES = ("observe", "factor", "expand")


def report(rows, tag):
    print(tag)
    modes = {m: [r for r in rows if r["mode"] == m] for m in MODES}
    for mode, subset in modes.items():
        valid = [r for r in subset if r["moves"] is not None]
        print(mode, "solved", len(valid), "/", len(subset))
        for k in ("retained", "distinct", "both", "a", "b", "t", "moves", "seconds"):
            values = [r[k] for r in valid if r[k] is not None]
            print(k, round(float(np.mean(values)), 5) if values else None, end=" ")
        print()
        if mode == "observe":
            continue
        paired = []
        for a, b in zip(modes["observe"], subset, strict=True):
            if a["scramble"] != b["scramble"]:
                raise ValueError("unpaired comparison")
            if a["moves"] is not None and b["moves"] is not None:
                paired.append((a, b))
        if paired:
            diff = np.array([b["moves"] - a["moves"] for a, b in paired])
            lo, hi = np.quantile(
                np.random.default_rng(42).choice(diff, (10000, len(diff))).mean(1),
                [0.025, 0.975],
            )
            print(
                "delta",
                diff.mean(),
                "shorter, equal, longer",
                (diff < 0).sum(),
                (diff == 0).sum(),
                (diff > 0).sum(),
                "interval",
                round(lo, 5),
                round(hi, 5),
            )
            print(
                "same length at a and same coverage",
                sum(
                    all(a[k] == b[k] for k in ("a", "retained", "distinct", "both"))
                    for a, b in paired
                ),
            )


def run(folder, out, exe):
    g = Geometry(6)
    rows = []
    pairs = []
    for fresh, sample in enumerate(("original", "fresh")):
        cases = starts(folder, 6, bool(fresh))
        group = []
        for mode in MODES:
            variant = "axes,joint," + mode
            config, roots = config_for(folder, g, bool(fresh), "full", variant)
            log = read(folder / "palettes" / sample / (mode + ".jsonl"))
            base = evaluate(g, cases, log, config, roots, sample, "full")
            for r, record in zip(base, log, strict=True):
                count = record.get("palette")
                if count is not None:
                    total, unique, both = count
                    if not (
                        0 <= both <= unique <= total <= config["keep"]
                        and both + unique <= total
                        and record["a"][0] == total
                    ):
                        raise ValueError("inconsistent colour counts")
                elif record.get("failed") not in ("l", "a"):
                    raise ValueError("missing colour counts")
                steps = {k: record.get(k, [None] * 3)[2] for k in "laubt"}
                if r["solution"] is not None:
                    if any(
                        steps[k] is None or not 0 <= steps[k] <= r["moves"]
                        for k in steps
                    ):
                        raise ValueError("inconsistent prefix lengths")
                    pairs.append((r["scramble"], r["solution"]))
                group.append(
                    {
                        "sample": sample,
                        "case": r["case"],
                        "mode": mode,
                        "normal": r["normal"],
                        "moves": r["moves"],
                        "failed": r["failed"],
                        "seconds": r["seconds"],
                        "restarts": r["restarts"],
                        **dict(
                            zip(
                                ("retained", "distinct", "both"),
                                count or [None] * 3,
                                strict=True,
                            )
                        ),
                        **steps,
                        "scramble": r["scramble"],
                        "solution": r["solution"],
                    }
                )
        report(group, sample)
        rows += group
    report(rows, "combined")
    if len({r["scramble"] for r in rows}) != 64:
        raise ValueError("unexpected duplicate starts")
    rust_verify(exe, 6, pairs)
    table(out, rows)
    print(len(pairs), "verified solutions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
