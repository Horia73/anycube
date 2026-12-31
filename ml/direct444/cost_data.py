"""Audit priced reductions and prepare a 4x4 cost-ranking dataset split by physical root."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cube import Cube
from endpoint_data import orbit_keys
from opening_data import facelets, key_orbits


def read(path):
    with path.open("rb") as f:
        while raw := f.read(288):
            if len(raw) != 288:
                raise ValueError("truncated probes")
            line = f.readline()
            if not line.endswith(b"\n"):
                raise ValueError("missing replay")
            case, root, end, prefix, suffix = line[:-1].decode("ascii").split("\t")
            yield int(case), root, end, prefix, suffix, raw


def probe(x):
    p = x.astype(np.int16)
    d, h, _, _, _, child = np.moveaxis(p, -1, 0)
    bound = np.maximum(h.clip(max=14), np.where(h == 0, 0, child.clip(max=14) + 1))
    return (d + bound).min(axis=(1, 2))


def replay(cube, root, end, before, after):
    reduced = cube.apply(before, root)
    colors = reduced[5::16]
    if not (colors == cube.colors).all(1).any():
        raise ValueError("centre orientation")
    actual = colors.argsort()[reduced]
    if not np.array_equal(actual, facelets(end)):
        raise ValueError("wrong endpoint")
    cube.verify(reduced, after)


def build(cube, source, out, train, dev):
    roots: list[str] = []
    features = bytearray()
    groups = []
    endpoints = []
    spent = []
    costs = []
    refs = []
    for i, origin, end, prefix, suffix, raw in read(source):
        if i == len(roots):
            roots.append(origin)
            root = facelets(origin)
        if i < 0 or i != len(roots) - 1 or roots[i] != origin:
            raise ValueError("overlapping or unordered roots")
        replay(cube, root, end, prefix, suffix)
        groups.append(i)
        endpoints.append(end)
        spent.append(len(prefix.split()))
        costs.append(len(suffix.split()))
        features.extend(raw)
        refs.append((i, prefix, suffix))
    if not 0 < train <= dev < len(roots):
        raise ValueError("bad split")
    states = np.stack([facelets(x) for x in roots])
    if len(set(key_orbits(cube, states))) != len(roots):
        raise ValueError("repeated source orbit")
    g = np.array(groups, np.int32)
    split = np.where(g < train, 0, np.where(g < dev, 1, 2)).astype(np.uint8)
    ends = np.stack([facelets(x) for x in endpoints])
    keys = orbit_keys(cube, ends)
    for s in (1, 2):
        if np.isin(keys[split == s], keys[split < s]).any():
            raise ValueError("overlap of reduced endpoints")
    p = np.array(spent, np.int16)
    y = np.array(costs, np.int16)
    x = np.frombuffer(features, dtype=np.uint8).reshape(-1, 6, 8, 6)
    if np.any(x[:, :, 0, 0] == 255) or np.any(x[x[:, :, :, 0] == 255] != 255):
        raise ValueError("invalid probe padding")
    np.savez_compressed(out, x=x, y=y, p=p, g=g, split=split, ends=ends, roots=states)
    with out.with_suffix(".tsv").open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["case", "prefix", "finish"])
        w.writerows(refs)
    print(
        "verified",
        len(g),
        "distinct projections",
        len(np.unique(keys)),
        "roots",
        len(roots),
    )
    print("suffix lengths", np.unique(y, return_counts=True))
    method = probe(x) + p
    for s in (0, 1, 2):
        values = []
        for i in np.unique(g[split == s]):
            a = np.flatnonzero(g == i)
            b = a[np.argsort(method[a], kind="stable")]
            vals = (p + y)[b]
            values.append([vals[:k].min() for k in (1, 8, 32, 64, 1024, len(vals))])
        if values:
            print("split", s, len(values), "probe", np.mean(values, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=90)
    parser.add_argument("--dev", type=int, default=100)
    args = parser.parse_args()
    build(Cube(args.geometry), args.input, args.out, args.train, args.dev)
