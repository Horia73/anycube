"""Audit timed 4×4 experiments and the separate validation set for pairing."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from cube import Cube
from opening_data import key_orbits


def paired(gain):
    gain = np.asarray(gain, dtype=float)
    if gain.ndim != 1 or not gain.size or not np.isfinite(gain).all():
        raise ValueError("invalid paired sample")
    rng = np.random.default_rng(451702)
    boot = rng.choice(gain, size=(10000, len(gain))).mean(axis=1)
    w, l = int((gain > 0).sum()), int((gain < 0).sum())
    n = w + l
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n)
    return {
        "mean": float(gain.mean()),
        "total": float(gain.sum()),
        "wins": w,
        "ties": len(gain) - n,
        "losses": l,
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "sign_p": p,
    }


def audit(cube, rows, methods, expected, exclude=(), length=112):
    """Case 1 is a separate warm-up in every mode. Keep it in the raw log."""
    if expected < 1 or len(methods) != len(set(methods)) or len(methods) < 2:
        raise ValueError("invalid protocol")
    items = {}
    answers = {}
    scrambles: dict[int, str] = {}
    for row in rows:
        i = int(row["case"])
        arm = row["method"]
        word = row["solution"]
        start = row["scramble"]
        if (i, arm) in items or arm not in methods or not 1 <= i <= expected + 1:
            raise ValueError("unexpected case or method")
        if scrambles.setdefault(i, start) != start:
            raise ValueError("mismatched scrambles")
        if i > 1 and len(start.split()) != length:
            raise ValueError("wrong scramble length")
        ms = float(row["ms"])
        moves = int(row["moves"])
        if not math.isfinite(ms) or ms <= 0 or moves != len(word.split()):
            raise ValueError("invalid length or time")
        if not 0 <= int(row["stage"]) <= int(row["cut"]) <= moves:
            raise ValueError("inconsistent prefix")
        cube.verify(cube.apply(start), word)
        items[i, arm] = (moves, ms)
        answers[i, arm] = word
    if len(items) != (expected + 1) * len(methods):
        raise ValueError("incomplete matched cohort")
    words = [*scrambles.values(), *exclude]
    keys = key_orbits(cube, np.stack([cube.apply(x) for x in words]))
    if len(set(keys)) != len(keys):
        raise ValueError("repeated cube or training overlap")
    scores = {}
    lengths = {}
    for name in methods:
        v = np.asarray([items[i, name] for i in range(2, expected + 2)])
        x, ms = v.T
        lengths[name] = x
        scores[name] = {
            "moves": float(x.mean()),
            "histogram": dict(sorted(Counter(map(int, x)).items())),
            "mean_ms": float(ms.mean()),
            "median_ms": float(np.median(ms)),
            "p95_ms": float(np.sort(ms)[math.ceil(0.95 * len(ms)) - 1]),
            "maximum_ms": float(ms.max()),
            "under4": int((ms < 4000).sum()),
        }
    comparisons = {}
    for arm in methods:
        source = arm.removesuffix("_ix")
        if source != arm and source in methods:
            cases = range(2, expected + 2)
            v = np.asarray([[items[i, k][1] for k in (source, arm)] for i in cases])
            comparisons[arm] = {
                "same_word": sum(answers[i, source] == answers[i, arm] for i in cases),
                "same_length": int((lengths[arm] == lengths[source]).sum()),
                "time_ratio": float(v[:, 1].mean() / v[:, 0].mean()),
                "ms_saved": paired(v[:, 0] - v[:, 1]),
            }
    target = methods[-1]
    return {
        "verified": len(items),
        "excluded": len(exclude),
        "n": expected,
        "methods": scores,
        "index": comparisons,
        "candidate": target,
        "savings": {a: paired(lengths[a] - lengths[target]) for a in methods[:-1]},
    }


def validation(data, logits, split, reference=None):
    """Compare equal per-case quotas. Counts are distinct within one branch only."""
    a = np.fromfile(data, dtype="<u2").reshape(-1, 68)
    z = np.fromfile(logits, dtype="<f4").reshape(-1, 3)
    if (
        len(a) != len(z)
        or not np.isfinite(z).all()
        or np.any(a[:, 3] > a[:, 2])
        or np.any(a[:, 2] > 128)
    ):
        raise ValueError("invalid data")
    mask = a[:, 0] >= split
    if not mask.any() or mask.all():
        raise ValueError("empty split")
    v, z = a[mask], z[mask]
    rank = (1 / (1 + np.exp(-z.astype(float)))) @ [1, 8, 2]
    result: dict[str, object] = {"train": int((~mask).sum()), "validation": len(v)}
    if reference is not None:
        gpu = np.load(reference, allow_pickle=False)
        if z.shape != gpu.shape or not np.allclose(z, gpu, rtol=1e-5, atol=1e-5):
            raise ValueError("inference disagrees with exported model")
        result["max_abs_error"] = float(np.abs(z - gpu).max())

    def summarize(x):
        return [
            len(x),
            int(np.count_nonzero(x[:, 2])),
            int(x[:, 2].sum()),
            int(x[:, 3].sum()),
        ]

    for depth in (12, 13):
        is_depth = v[:, 4] == depth
        stats = {"all": summarize(v[is_depth])}
        for name, cost in (("tables", np.maximum(v[:, 5], v[:, 6])), ("early", -rank)):
            chosen: list[int] = []
            for case in np.unique(v[:, 0]):
                ix = np.flatnonzero(is_depth & (v[:, 0] == case))
                chosen.extend(ix[np.argsort(cost[ix], kind="stable")[: len(ix) // 4]])
            stats[name] = summarize(v[np.asarray(chosen, dtype=np.intp)])
        result[str(depth)] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--methods", default="normal,rapid,plain", help="candidate is last"
    )
    parser.add_argument("--expected", type=int, default=64)
    parser.add_argument("--exclude", nargs="*", type=Path, default=[])
    parser.add_argument(
        "--validation", type=Path, nargs=3, metavar=("ROWS", "PREDICTIONS", "GPU")
    )
    parser.add_argument("--split", type=int, default=42)
    args = parser.parse_args()
    with args.results.open() as f:
        out = audit(
            Cube(args.geometry),
            csv.DictReader(f, delimiter="\t"),
            args.methods.split(","),
            args.expected,
            [line for p in args.exclude for line in p.read_text().splitlines()],
        )
    if args.validation is not None:
        data, logits, ref = args.validation
        out["validation"] = validation(data, logits, args.split, ref)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
