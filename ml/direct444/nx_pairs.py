"""Compare runs on identical stickers and report uncertainty across positions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from n_geometry import Geometry
from n_report import table

# Each entry has one reference and a list of new runs. A reference can
# be an earlier entry from this study, including the direct part of a run.
CONTRASTS = [
    (4, "fresh", "base", ("deep", "reserve", "require", "wide-direct")),
    (4, "fresh", "deep", ("race", "wide-direct")),
    (4, "fresh", "native", ("race", "wide-race")),
    (4, "fresh", "wide-direct", ("wide-race",)),
    (5, "main", "waves", ("relay",)),
    (6, "main", "axes-sym", ("relay",)),
    (7, "main", "full", ("relay", "wide")),
    (7, "main", "native", ("wide",)),
    (7, "main", "relay", ("wide",)),
    (12, "main", "fixed", ("compact",)),
    (12, "main", "compact", ("cascade", "expand")),
    (12, "main", "native", ("expand",)),
    (20, "main", "fixed", ("compact",)),
    (20, "main", "compact", ("cascade", "expand")),
    (20, "confirm", "compact", ("expand",)),
    (20, "all", "compact", ("expand",)),
    (20, "all", "native", ("expand",)),
    (5, "self", "two5", ("two-relay",)),
    (6, "self", "pair6", ("two-relay",)),
    *[
        (n, "self", base + str(n), ("relay-adapt",))
        for n in (5, 6)
        for base in ("native", "student", "two" if n == 5 else "pair")
    ],
]


def interval(delta):
    a = np.array(delta)
    samples = np.random.default_rng(42).choice(a, size=(10000, len(a)))
    return np.quantile(samples.mean(1), [0.025, 0.975])


def pairs(left, right, check_prefix=False):
    if not left or set(left) != set(right):
        raise ValueError("unmatched cases")
    a: list[int] = []
    b: list[int] = []
    for i, x in sorted(left.items()):
        y = right[i]
        if x["facelets"] != y["facelets"]:
            raise ValueError("different initial positions")
        if check_prefix:
            k = int(x["prefix"])
            if int(y["prefix"]) != k or x["word"].split()[:k] != y["word"].split()[:k]:
                raise ValueError("different starting prefix")
        for r, target in [(x, a), (y, b)]:
            if r["failed"] or int(r["moves"]) != len(r["word"].split()):
                raise ValueError("cannot compute a complete paired mean")
            target.append(int(r["moves"]))
    d = np.subtract(a, b)
    lo, hi = interval(d)
    return {
        "cases": len(a),
        "before": float(np.mean(a)),
        "after": float(np.mean(b)),
        "saved": float(d.mean()),
        "win": int((d > 0).sum()),
        "tie": int((d == 0).sum()),
        "loss": int((d < 0).sum()),
        "low": round(float(lo), 5),
        "high": round(float(hi), 5),
    }


def portfolio(primary, other, g):
    """Replace only the student in the previously measured pair of solvers."""
    pairs(primary, other)
    chosen = {}
    for i, a in primary.items():
        b = other[i]
        x = np.array(["URFDLB".index(v) for v in b["facelets"]], np.uint8)
        g.verify(x, b["word"])
        chosen[i] = min((a, b), key=lambda row: int(row["moves"]))
    return chosen


def compare(folder, path, out, partial=False):
    groups: dict[tuple[int, str, str], dict[int, dict]] = defaultdict(dict)
    for source in (folder / "self.tsv", folder / "nxnext.tsv", path):
        with source.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if source.name == "self.tsv":
                    if not r["group"].startswith(
                        ("student", "pair", "two", "native", "finish5", "orig6")
                    ):
                        continue
                    n, group, name, index = (
                        int(r["size"]),
                        "self",
                        r["group"],
                        int(r["case"]) - 1,
                    )
                else:
                    n, group, name, index = (
                        int(r["n"]),
                        r["panel"],
                        r["method"],
                        int(r["case"]),
                    )
                for key in [group, "all"] if n == 20 else [group]:
                    obj = groups[n, key, name]
                    if index in obj:
                        raise ValueError("duplicate key")
                    obj[index] = r
    for n, companion in ((5, "finish5"), (6, "orig6")):
        primary = groups[n, "self", "relay-adapt"]
        other = groups[n, "self", companion]
        if not partial or (primary and primary.keys() == other.keys()):
            groups[n, "self", "two-relay"] = portfolio(primary, other, Geometry(n))
    results = []
    for n, group, base, names in CONTRASTS:
        left = groups[n, group, base]
        for name in names:
            right = groups[n, group, name]
            if partial and (not left or set(left) != set(right)):
                continue
            report = pairs(
                left, right, n >= 12 and (base == "fixed" or name == "cascade")
            )
            results.append(
                {"n": n, "panel": group, "reference": base, "method": name, **report}
            )
    table(out, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bench", type=Path)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    compare(args.bench, args.rows, args.out, args.partial)
