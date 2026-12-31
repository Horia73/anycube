"""Audit a frozen 4x4 reranking panel and prepare a matched, deeper continuation test."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cost_data import probe, read, replay
from cube import Cube
from opening_data import facelets


def distinct(g, endpoints, paid):
    # This decision is independent of every suffix and every learned score.
    best: dict[tuple[int, bytes], int] = {}
    for j, (group, x) in enumerate(zip(g, endpoints, strict=True)):
        key = (int(group), x.tobytes())
        if key not in best or paid[j] < paid[best[key]]:
            best[key] = j
    return np.array(sorted(best.values()))


def panel(data, folder, reference, cube, extra=None):
    with np.load(data, allow_pickle=False) as t:
        test = t["split"] == 2
        g = t["g"][test]
        paid = t["p"][test]
        baseline = paid + t["y"][test]
        x = t["x"][test]
        endpoints = t["ends"][test]
        roots = t["roots"]
    with data.with_suffix(".tsv").open() as f:
        words = [
            r for r in csv.DictReader(f, delimiter="\t") if int(r["case"]) >= g.min()
        ]
    with reference.open() as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    groups = np.unique(g)
    if len(cases) != len(groups) or len(words) != len(g):
        raise ValueError("unmatched test inputs")
    for key, case in zip(groups, cases, strict=True):
        if not np.array_equal(cube.apply(case["scramble"]), roots[key]):
            raise ValueError("mismatched archived input")
        cube.verify(roots[key], case["normal_word"])
        if int(case["normal_moves"]) != len(case["normal_word"].split()):
            raise ValueError("incorrect reference length")
    for j, w in enumerate(words):
        if (
            int(w["case"]) != g[j]
            or len(w["prefix"].split()) != paid[j]
            or len(w["finish"].split()) + paid[j] != baseline[j]
        ):
            raise ValueError("mismatched word")
        cube.verify(roots[g[j]], w["prefix"] + " " + w["finish"])
    methods = {
        "prefix": paid,
        "probe": paid + probe(x),
        "desktop": np.load(folder / "desktop.npy", allow_pickle=False),
    }
    for arm in ("small", "large"):
        early, full = np.load(folder / (arm + ".npy"), allow_pickle=False)
        methods[arm + "2"] = early
        methods[arm + "4"] = full
    if extra:
        with np.load(extra, allow_pickle=False) as t:
            for name in ("prefix", "desktop", "probe"):
                if not np.allclose(t[name], methods[name], rtol=0, atol=1e-4):
                    raise ValueError("unmatched control scores")
            for name in ("wide2", "wide4", "prior2", "prior4"):
                methods[name] = t[name]
                methods["mean_" + name] = t["mean_" + name]
    if not all(
        score.shape == (len(g),) and np.isfinite(score).all()
        for score in methods.values()
    ):
        raise ValueError("bad predictions")
    keep = distinct(g, endpoints, paid)
    return (
        cases,
        g[keep],
        roots,
        endpoints[keep],
        [words[j] for j in keep],
        baseline[keep],
        {k: v[keep] for k, v in methods.items()},
    )


def orderings(groups, methods):
    for key in np.unique(groups):
        ids = np.flatnonzero(groups == key)
        yield (
            key,
            {
                name: ids[np.argsort(score[ids], kind="stable")]
                for name, score in methods.items()
            },
        )


def plan(path, groups, roots, methods, words, k):
    with path.open("w") as f:
        for i, order in orderings(groups, methods):
            active = sorted({int(j) for idx in order.values() for j in idx[:k]})
            root = "".join("URFDLB"[v] for v in roots[i])
            print(root, *(words[j]["prefix"] for j in active), sep="\t", file=f)


def alternatives(file, cube, groups, roots, endpoints, words, all_rows):
    pending = {
        (int(i), r["prefix"]): j
        for j, (i, r) in enumerate(zip(groups, words, strict=True))
    }
    source = {"".join("URFDLB"[v] for v in roots[i]): int(i) for i in np.unique(groups)}
    answers = {}
    for _, root, end, prefix, suffix, _ in read(file):
        if root not in source:
            if all_rows:
                continue
            raise ValueError("unexpected source")
        i = source[root]
        if all_rows and (i, prefix) not in pending:
            # The full depth-12 file also contains the discarded duplicate routes.
            continue
        j = pending.pop((i, prefix))
        if not np.array_equal(facelets(end), endpoints[j]):
            raise ValueError("endpoint changed")
        replay(cube, roots[i], end, prefix, suffix)
        answers[j] = suffix
    if all_rows and pending:
        raise ValueError("missing alternatives")
    return answers


def tabulate(cases, g, roots, words, methods, suffixes, slots, depth, cube, out):
    normal = np.array([int(r["normal_moves"]) for r in cases])
    y = np.full(len(g), 1000, dtype=np.int32)
    for j, suffix in suffixes.items():
        y[j] = len(words[j]["prefix"].split()) + len(suffix.split())
    if len(suffixes) == len(g):
        methods = {**methods, "oracle": y}
    for name in methods:
        scores = []
        for case, (key, orders) in enumerate(orderings(g, {name: methods[name]})):
            idx = orders[name]
            curve = []
            for budget in [None] if name == "oracle" else slots:
                ids = idx[:budget]
                if (y[ids] == 1000).any():
                    raise ValueError("probe missing from matched plan")
                j = ids[y[ids].argmin()]
                word = words[j]["prefix"] + " " + suffixes[j]
                cube.verify(roots[key], word)
                if len(word.split()) != y[j]:
                    raise ValueError("bad proposed length")
                curve.append(y[j])
                out.writerow(
                    [
                        case + 1,
                        name,
                        depth,
                        budget if budget is not None else "all",
                        len(ids),
                        normal[case],
                        y[j],
                        min(normal[case], y[j]),
                        word,
                    ]
                )
            scores.append(curve)
        a = np.array(scores)
        win = np.minimum(a, normal[:, None])
        print(
            depth,
            name,
            "raw",
            a.mean(0),
            "with normal",
            win.mean(0),
            "wins",
            (a < normal[:, None]).sum(0),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("bench/direct444-ranked.tsv"))
    p.add_argument("--extra", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--deep", type=Path)
    p.add_argument("--shortlist", type=Path)
    args = p.parse_args()
    cube = Cube(args.geometry)
    cases, g, roots, ends, words, _, methods = panel(
        args.data, args.models, args.reference, cube, args.extra
    )
    if args.plan:
        plan(args.plan, g, roots, methods, words, 8)
    with args.out.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "case",
                "method",
                "depth",
                "limit",
                "spent",
                "normal",
                "proposed",
                "kept",
                "solution",
            ]
        )
        for depth, file, slots in [
            (11, None, [1, 8, 32, 64]),
            (12, args.deep, [1, 8, 32, 64]),
            (13, args.shortlist, [1, 8]),
        ]:
            if depth == 11:
                suffixes = {j: w["finish"] for j, w in enumerate(words)}
            elif file:
                suffixes = alternatives(file, cube, g, roots, ends, words, depth == 12)
            else:
                continue
            tabulate(
                cases, g, roots, words, methods, suffixes, slots, depth, cube, writer
            )


if __name__ == "__main__":
    main()
