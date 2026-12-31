"""Matched 20-turn witnesses with 0..3 wide quarter turns. Never send labels to the GPU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cube import Cube
from opening_bench import checksum, digest, existing
from pair_model import PairNet
from pair_quota import inspect_word
from pair_search import Paths

MODELS = ("teacher", "mixed", "free")


def witnesses(cube, reference):
    rng = np.random.default_rng(37588)
    with reference.open() as src:
        for record in csv.DictReader(src, delimiter="\t"):
            original = record["single_word"]
            tokens = original.split()[-20:]
            turns = [i for i, t in enumerate(tokens[:8]) if t.endswith("w2")]
            if len(turns) < 3:
                continue
            root = np.array(["URFDLB".index(v) for v in record["facelets"]], np.uint8)
            cube.verify(root, original)
            target = cube.apply(original, root)
            rng.shuffle(turns)
            for k in range(4):
                if k:
                    j = turns[k - 1]
                    tokens[j] = tokens[j][:-1] + ("'" if rng.integers(2) else "")
                word = " ".join(tokens)
                x = target
                for token in reversed(tokens):
                    m = cube.names.index(token)
                    x = x[cube.raw[3 * (m // 3) + 2 - m % 3]]
                cube.verify(x, word)
                if inspect_word(cube, x, word, 0)[1] != k or (
                    not k
                    and not np.array_equal(
                        x, cube.apply(" ".join(original.split()[:-20]), root)
                    )
                ):
                    raise ValueError("invalid witness")
                yield int(record["case"]), k, x, word


def config(home):
    return {
        "width": 131072,
        "limit": 20,
        "quota": 3,
        "cut": 0,
        "weights": {s: checksum(home / (s + ".npz")) for s in MODELS},
    }


def run(home, output):
    import torch
    from cuda444.pair_bench import Bridge, check
    from cuda444.stage import sync

    if not torch.cuda.is_available():
        raise ValueError("CUDA only")
    cfg = config(home)
    cube = Cube(home / "geometry.json")
    xs = np.load(home / "probe.npy", allow_pickle=False)
    skip = existing(output, xs, cfg)
    bridge = Bridge(cube, 1)
    engines = {
        s: Paths(cube, PairNet.load(cube, home / (s + ".npz"), "cuda"), bridge, "cuda")
        for s in MODELS
    }
    check(engines["mixed"])
    print("ready", flush=True)
    for i, x in enumerate(xs):
        if i < skip:
            continue
        row = {"settings": cfg, "case": i + 1, "id": digest(x)}
        j = i % len(MODELS)
        for key in MODELS[j:] + MODELS[:j]:
            t = sync()
            word, stats = engines[key].solve(
                x, mode="late", width=cfg["width"], cut=0, quota=3, limit=20
            )
            sec = sync() - t
            if bridge.overflows:
                raise RuntimeError("bridge overflow")
            row[key] = {
                "word": word,
                "seconds": sec,
                "depth": stats["depth"],
                "evals": stats["evals"],
            }
        with output.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            i,
            [
                None if row[key]["word"] is None else len(row[key]["word"].split())
                for key in MODELS
            ],
            flush=True,
        )


def audit(home, reference, path, output, exe):
    from n_geometry import Geometry
    from n_report import read, table
    from n_uniform import facelets
    from n_uniform_report import rust_states

    cube = Cube(home / "geometry.json")
    cfg = config(home)
    xs = np.load(home / "probe.npy", allow_pickle=False)
    if xs.dtype != np.uint8 or xs.shape != (128, 96) or len(set(map(bytes, xs))) != 128:
        raise ValueError("bad probe panel")
    g = Geometry(4)
    rows, pairs = [], []
    for i, ((case, k, x, known), y, result) in enumerate(
        zip(witnesses(cube, reference), xs, read(path), strict=True)
    ):
        if (
            result["settings"] != cfg
            or result["id"] != digest(x)
            or result["case"] != i + 1
            or not np.array_equal(x, y)
            or len(known.split()) != 20
        ):
            raise ValueError("incorrect probe")
        pairs.append((x, known))
        for mode in MODELS:
            item = result[mode]
            word = item["word"]
            if word is not None:
                g.verify(x, word)
                if len(word.split()) > 20 or inspect_word(cube, x, word, 0)[1] > 3:
                    raise ValueError("ineligible answer")
                pairs.append((x, word))
            elif item["depth"] != 12:
                raise ValueError("unexpected truncation")
            rows.append(
                {
                    "case": case,
                    "quarters": k,
                    "model": mode,
                    "hit": int(word is not None),
                    "moves": None if word is None else len(word.split()),
                    "seconds": item["seconds"],
                    "evals": item["evals"],
                    "facelets": facelets(x),
                    "witness": known,
                    "word": word,
                }
            )
    rust_states(exe, g, pairs)
    table(output, rows)
    for name in MODELS:
        print(
            name,
            [
                sum(r["hit"] for r in rows if r["model"] == name and r["quarters"] == i)
                for i in range(4)
            ],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("make", "search", "verify"))
    ap.add_argument("--home", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--exe", type=Path)
    a = ap.parse_args()
    if a.action == "make":
        c = Cube(a.home / "geometry.json")
        panel = np.stack([r[2] for r in witnesses(c, a.reference)])
        print(panel.shape)
        np.save(a.home / "probe.npy", panel)
    elif a.action == "search":
        run(a.home, a.out)
    else:
        audit(a.home, a.reference, a.rows, a.out, a.exe)
