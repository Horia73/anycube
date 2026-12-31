"""Confirm delayed colour selection on independently sampled legal six-layer positions."""

import argparse
import re
from pathlib import Path

import numpy as np
from n_geometry import Geometry
from n_refine_report import config_for
from n_report import read, table
from n_solve import validate
from n_uniform import direct, facelets
from n_uniform_report import rust_states


def run(folder, out, exe):
    p = folder / "palettes" / "uniform"
    g = Geometry(6)
    xs = direct(g, 32, 979091849)
    if list(map(facelets, xs)) != (p / "states6.txt").read_text().splitlines():
        raise ValueError("unmatched legal positions")
    previous = np.concatenate(
        [
            np.load(q / "full6.npy", allow_pickle=False)
            for q in (folder, folder / "check")
        ]
    )
    known = set()
    for x in np.concatenate([previous, xs]):
        key = min(
            c[x[f]].astype(np.uint8).tobytes() for c in g.colors for f in g.frames
        )
        if key in known:
            raise ValueError("repeated input under rotations")
        known.add(key)
    records = []
    pairs = []
    for i, x in enumerate(xs, 1):
        word = (p / f"solve{i}.txt").read_text().strip()
        meta = (p / f"timing{i}.txt").read_text().strip()
        m = re.fullmatch(
            r"(\d+) moves \(staging (\d+), preparing (\d+), inner reduction (\d+), outer 5x5x5 (\d+)\), tables \d+ ms, search (\d+) ms",
            meta,
        )
        if m is None:
            raise ValueError("unrecognised 6x6 timing")
        length, *phases, ms = map(int, m.groups())
        if sum(phases) != length or len(word.split()) != length:
            raise ValueError("invalid native length")
        g.verify(x, word)
        pairs.append((x, word))
        records.append(
            {
                "case": i,
                "facelets": facelets(x),
                "normal": length,
                "native_seconds": ms / 1000,
                "native_word": word,
            }
        )
    for mode in ("observe", "factor"):
        config, roots = config_for(
            folder, g, False, "full", "axes,joint," + mode, inputs=p
        )
        if roots.dtype != np.uint8 or not np.array_equal(xs, roots):
            raise ValueError("invalid GPU roots")
        for i, (x, r, log) in enumerate(
            zip(xs, records, read(p / (mode + ".jsonl")), strict=True)
        ):
            validate(log, config, g, i, x)
            if log["word"] is not None:
                pairs.append((x, log["word"]))
            if not np.isfinite(log["seconds"]) or log["seconds"] < 0:
                raise ValueError("invalid timings")
            r[mode] = log["moves"]
            r[mode + "_failed"] = log.get("failed")
            r[mode + "_seconds"] = round(log["seconds"], 6)
            r[mode + "_word"] = log["word"]
    if exe:
        rust_states(exe, g, pairs)
    table(out, records)
    for k in ("normal", "observe", "factor"):
        valid = [r for r in records if r[k] is not None]
        if valid:
            timekey = ("native" if k == "normal" else k) + "_seconds"
            print(
                k,
                len(valid),
                "/",
                len(records),
                "mean",
                np.mean([r[k] for r in valid]),
                "seconds",
                np.mean([r[timekey] for r in valid]),
            )
    for k, b in (("factor", "observe"), ("factor", "normal"), ("observe", "normal")):
        d0 = np.array(
            [r[k] - r[b] for r in records if r[k] is not None and r[b] is not None]
        )
        if len(d0):
            ci = np.quantile(
                np.random.default_rng(42).choice(d0, (10000, len(d0))).mean(1),
                [0.025, 0.975],
            )
            print(
                k,
                "minus",
                b,
                d0.mean(),
                "shorter, equal, longer",
                (d0 < 0).sum(),
                (d0 == 0).sum(),
                (d0 > 0).sum(),
                "interval",
                ci,
            )
    print(len(pairs), "verified solutions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
