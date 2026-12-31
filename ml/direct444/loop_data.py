"""Split verified G2 witnesses before augmentation and build a compact training bank."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cube import INVERSE, SOLVED, Cube
from cuda444.g2geom import G2
from middle_certified import shortest
from middle_data import project
from opening_data import facelets, key_orbits


def decisions(cube, words):
    """All suffixes of a shortest witness, grouped by the original source index."""
    if words.ndim != 2 or not len(words) or not np.isin(words, [*G2, 27]).all():
        raise ValueError("invalid G2 path")
    if np.any((words[:, :-1] == 27) & (words[:, 1:] != 27)):
        raise ValueError("interior padding")
    lengths = (words < 27).sum(1)
    if not lengths.min():
        raise ValueError("empty witness")
    inv = np.vstack([cube.perm[INVERSE], np.arange(96)])
    state = np.broadcast_to(SOLVED, (len(words), 96))
    for k in reversed(range(words.shape[1])):
        move = words[:, k]
        state = np.take_along_axis(state, inv[move], axis=1)
        keep = np.flatnonzero(move < 27)
        if len(keep):
            yield (
                k,
                keep,
                project(state[keep]),
                lengths[keep] - k,
                1 << move[keep].astype(np.uint32),
            )


def split(cube, rows, valid, seed):
    if not 0 < valid < len(rows):
        raise ValueError("need both training and evaluation inputs")
    origins = np.stack([facelets(row["root"]) for row in rows])
    if len(set(key_orbits(cube, origins))) != len(rows):
        raise ValueError("duplicate source orbit")
    paths = shortest(cube, rows)
    if len(paths) != 24 * len(rows):
        raise ValueError("require one certified positive-length witness per root")
    ids = np.sort(np.random.default_rng(seed).permutation(len(rows))[:valid])
    held = np.zeros(len(rows), dtype=bool)
    held[ids] = True
    train, test = [], None
    for k, keep, x, d, masks in decisions(cube, paths):
        source = keep % len(rows)
        take = ~held[source]
        train.append((x[take], d[take], masks[take]))
        if k == 0:
            protected = np.unique(x[~take])
            test = (x[ids], d[ids], masks[ids])
    if test is None:
        raise ValueError("no test roots")
    # Verify the held-out set also in the physical frames used by search.
    physical = origins[ids][:, cube.frames].reshape(-1, 96)
    if not np.array_equal(np.unique(project(physical)), protected):
        raise ValueError("unprotected test orientation")
    return ids, protected, test, train


def bank(parts, protected):
    x, d, masks = (np.concatenate(t) for t in zip(*parts, strict=True))
    if x.dtype != np.dtype("V27") or not len(x) or not np.all(masks):
        raise ValueError("missing grouping labels")
    keep = ~np.isin(x, protected)
    x, d, masks = x[keep], d[keep], masks[keep]
    if not len(x):
        raise ValueError("empty training bank")
    return x.view(np.uint8).reshape(-1, 27), d.astype(np.uint8), masks.astype(np.uint32)


def make(cube, labels, shells, valid, seed, out):
    with labels.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ids, protected, test, train = split(cube, rows, valid, seed)
    parts = []
    with np.load(shells, allow_pickle=False) as data:
        for i in range(1, len(data.files) // 2 + 1):
            # Layer seven is a partial expansion. Only use complete layers.
            if i > 6:
                break
            states, masks = data[f"x{i}"], data[f"m{i}"]
            for j in range(0, len(states), 16384):
                x = project(states[j : j + 16384])
                parts.append((x, np.full(len(x), i), masks[j : j + len(x)]))
    a, b = bank(train, protected), bank(parts, protected)
    x, d, m = test
    c = x.view(np.uint8).reshape(-1, 27), d.astype(np.uint8), m
    unique = np.unique(np.concatenate([v[0] for v in (a, b)]).view("V27"))
    if np.isin(protected, unique).any() or len(protected) < len(ids):
        raise ValueError("train/test overlap")
    excluded = set(ids.tolist())
    stats = {
        "seed": seed,
        "training_roots": len(rows) - valid,
        "evaluation_roots": valid,
        "original_decisions": sum(
            int(r["moves"]) for i, r in enumerate(rows) if i not in excluded
        ),
        "rotated_decisions": len(a[0]),
        "near_decisions": len(b[0]),
        "distinct_train_inputs": len(unique),
        "protected_views": len(protected),
    }
    arrays = {
        f"{name}_{field}": arr
        for name, group in zip(("real", "near", "test"), (a, b, c), strict=True)
        for field, arr in zip(("x", "d", "m"), group, strict=True)
    }
    np.savez(out, **arrays, ids=ids, actions=G2)
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--shells", type=Path, required=True)
    p.add_argument("--valid", type=int, default=456)
    p.add_argument("--seed", type=int, default=481707)
    p.add_argument("--out", type=Path, default=Path("bank.npz"))
    args = p.parse_args()
    make(Cube(args.geometry), args.labels, args.shells, args.valid, args.seed, args.out)
