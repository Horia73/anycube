"""Reprice fixed 4×4 phase-three choices and test both supervised exits on new roots."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from cost_data import probe, read, replay
from cost_model import features, load, risk
from cost_reference import score
from cost_report import distinct, orderings
from cube import Cube
from endpoint_data import orbit_keys
from learn import Net
from opening_data import facelets, key_orbits


def sources(bench):
    with (bench / "default-results.tsv").open() as f:
        rows = list(csv.reader(f, delimiter="\t"))
    starts = [r[8].split()[: int(r[1]) + int(r[2])] for r in rows]
    paths: list[list[str]] = [[] for _ in rows]
    with (bench / "direct444-choices.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            i = int(r["case"]) - 1
            if i < 0 or i >= len(rows):
                raise ValueError("unmatched phase-three case")
            paths[i].append(" ".join(starts[i] + r["physical"].split()))
    if any(int(r[0]) != i or not paths[i] for i, r in enumerate(rows)):
        raise ValueError("incomplete or unordered inputs")
    return rows, paths


def panel(cube, data, rows, paths, file):
    roots = np.stack([facelets(r[7]) for r in rows])
    normal = np.array([int(r[5]) for r in rows])
    for i, r in enumerate(rows):
        cube.verify(roots[i], r[8])
        if len(r[8].split()) != normal[i]:
            raise ValueError("incorrect reference length")
    entries = ((i, prefix) for i, group in enumerate(paths) for prefix in group)
    raw = bytearray()
    g, p, y, states = [], [], [], []
    for (i, word), (key, root, end, prefix, suffix, x) in zip(
        entries, read(file), strict=True
    ):
        if (key, root, prefix) != (i, rows[i][7], word):
            raise ValueError("mismatched price")
        replay(cube, roots[i], end, prefix, suffix)
        raw.extend(x)
        states.append(facelets(end))
        g.append(i)
        p.append(len(word.split()))
        y.append(p[-1] + len(suffix.split()))
    ends = np.stack(states)
    orbits = set(key_orbits(cube, roots))
    with np.load(data, allow_pickle=False) as t:
        if len(orbits) != len(rows) or orbits.intersection(
            key_orbits(cube, t["roots"])
        ):
            raise ValueError("source cube contamination")
        if np.isin(orbit_keys(cube, ends), orbit_keys(cube, t["ends"])).any():
            raise ValueError("endpoint contamination")
    ids = distinct(g, ends, p)
    print(
        "verified",
        len(rows),
        "roots",
        len(y),
        "paths",
        len(ids),
        "distinct",
        flush=True,
    )
    profile = np.frombuffer(raw, np.uint8).reshape(-1, 6, 8, 6)
    return (
        normal,
        np.array(g)[ids],
        np.array(p)[ids],
        np.array(y)[ids],
        ends[ids],
        profile[ids],
    )


@torch.inference_mode()
def predict(folder, name, device, x, ends, paid):
    dtype = torch.float16 if device == "mps" else torch.float32
    model = load(folder, name).to(device=device, dtype=dtype)
    state = torch.as_tensor(ends, device=device)
    inputs = features(torch.from_numpy(x)).to(device=device, dtype=dtype)
    p = torch.as_tensor(paid, device=device, dtype=torch.float32)

    def batch(a, b, early=False):
        logits = model(inputs[a:b], state[a:b], early=early)
        return torch.stack([risk(z, p[a:b]) for z in logits]).cpu().numpy()

    # Preloaded features, including synchronization by reading back scores.
    for early in (True, False):
        batch(0, 64, early)
        times = []
        for _ in range(9):
            start = time.perf_counter()
            batch(0, 64, early)
            times.append((time.perf_counter() - start) * 1000)
        print(
            device,
            name,
            2 if early else 4,
            "passes",
            "median ms /",
            min(64, len(p)),
            round(np.median(times), 3),
            flush=True,
        )
    scores = np.concatenate([batch(j, j + 128) for j in range(0, len(p), 128)], axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("invalid test predictions")
    return scores


def scores(args, cube, x, ends, p):
    methods = {
        "prefix": p,
        "probe": p + probe(x),
        "desktop": score(cube, Net.load(args.weights, "cpu", cube), x, p, ends),
    }
    for arm in ("small", "large"):
        early, full = predict(args.models, arm, args.device, x, ends, p)
        methods[arm + "2"] = early
        methods[arm + "4"] = full
    return methods


def summary(normal, g, y, methods):
    results = []
    for i, orders in orderings(g, methods):
        ids = orders["prefix"]
        row = {
            "case": i + 1,
            "normal": normal[i],
            "count": len(ids),
            "best": y[ids].min(),
        }
        for name, idx in orders.items():
            for k in (1, 4, 8):
                row[f"{name}_{k}"] = y[idx[:k]].min()
        results.append(row)
    return results


def write(out, results):
    with out.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


def report(results, normal):
    for name in results[0]:
        if name in ("case", "count"):
            continue
        a = np.array([r[name] for r in results])
        print(
            name,
            a.mean(),
            "with normal",
            np.minimum(normal, a).mean(),
            "wins",
            (a < normal).sum(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, paths = sources(args.bench)
    if args.prepare:
        with args.out.open("w") as f:
            for r, group in zip(rows, paths, strict=True):
                print(r[7], *group, sep="\t", file=f)
        return
    if not all([args.input, args.data, args.models, args.geometry, args.weights]):
        parser.error("scoring needs --input --data --models --geometry --weights")
    torch.set_num_threads(2)
    cube = Cube(args.geometry)
    normal, g, p, y, ends, x = panel(cube, args.data, rows, paths, args.input)
    results = summary(normal, g, y, scores(args, cube, x, ends, p))
    write(args.out, results)
    report(results, normal)


if __name__ == "__main__":
    main()
