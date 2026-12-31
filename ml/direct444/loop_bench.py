"""Evaluate the learned G2 policy one real position at a time, with a six-move grouping table."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, Cube
from cuda444.g2geom import G2
from loop_g2 import Guide
from middle_data import project
from middle_teacher import reduced, verify
from opening_data import facelets


def table(file):
    near = {project(SOLVED[None])[0].tobytes(): 0}
    with np.load(file, allow_pickle=False) as data:
        for i in range(1, 7):
            x, masks = data[f"x{i}"], data[f"m{i}"]
            for j in range(0, len(x), 16384):
                keys = project(x[j : j + 16384])
                near.update(
                    zip(keys.tolist(), masks[j : j + len(keys)].tolist(), strict=True)
                )
    return near


def finish(cube, near, state):
    """Choose one shortest grouping tail. It must also permit a legal outer solution."""
    path: list[int] = []
    for _ in range(7):
        moves = near[project(state[None])[0].tobytes()]
        if moves == 0:
            return path if reduced(cube, state[None])[0] else None
        m = (moves & -moves).bit_length() - 1
        path.append(m)
        state = state[cube.perm[m]]
    raise ValueError("tail table is not decreasing")


def load(folder):
    result = []
    with (folder / "answers.jsonl").open() as f:
        for line in f:
            spec = json.loads(line)
            if spec["passes"] != spec["trained_passes"]:
                continue
            model = Guide(spec["width"], spec["passes"], spec["tied"])
            with np.load(folder / (spec["arm"] + ".npz"), allow_pickle=False) as data:
                model.load_state_dict({k: torch.from_numpy(v) for k, v in data.items()})
            if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
                raise ValueError("bad weight count")
            result.append((spec["seed"], spec["arm"], model.eval()))
    if len(result) != 4:
        raise ValueError("missing comparison arm")
    return result


@torch.inference_mode()
def search(cube, near, root, model, width, limit):
    """Policy beam with a distance penalty. The certified answer is never passed in."""
    x, frame = cube.start(root)
    states = x[None]
    last = np.array([27])
    scores = np.zeros(1)
    paths = np.empty((1, 0), dtype=np.int64)
    keys = project(states)
    evaluated = 0
    best = None
    for depth in range(1, limit + 1):
        inputs = torch.from_numpy(keys.view(np.uint8).reshape(-1, 27))
        logits, values = model(inputs)
        evaluated += len(inputs)
        history = scores[:, None] + logits.log_softmax(1).numpy()
        priority = history - 0.5 * values.numpy()[:, None]
        priority[~ALLOWED[last[:, None], G2]] = -np.inf
        order = np.argsort(-priority.ravel(), kind="stable")[:width]
        parent, child = np.divmod(order, len(G2))
        keep = np.isfinite(priority[parent, child])
        parent, child = parent[keep], child[keep]
        last = G2[child]
        states = states[parent[:, None], cube.perm[last]]
        scores = history[parent, child]
        paths = np.column_stack((paths[parent], last))
        keys = project(states)
        for i, key in enumerate(keys.tolist()):
            if key not in near:
                continue
            tail = finish(cube, near, states[i])
            if tail is not None and (best is None or depth + len(tail) < len(best)):
                best = paths[i].tolist() + tail
        if best is not None:
            word = cube.format(best, frame)
            verify(cube, root[None], [word])
            return word, evaluated
    return "", evaluated


def run(args):
    torch.set_num_threads(1)
    cube = Cube(args.geometry)
    near = table(args.shells)
    with args.labels.open() as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    with np.load(args.data, allow_pickle=False) as data:
        ids = data["ids"]
        if not np.array_equal(data["test_d"], [int(labels[i]["moves"]) for i in ids]):
            raise ValueError("wrong evaluation split")
    models = [item for folder in args.models for item in load(folder)]
    if len({(s, n) for s, n, _ in models}) != len(models):
        raise ValueError("duplicate trained model")
    # Warm up on another source and rotate model order within the timed panel.
    warm = facelets(next(row["root"] for i, row in enumerate(labels) if i not in ids))
    for _, _, model in models:
        search(cube, near, warm, model, args.width, 3)
    with args.output.open("w") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(
            ["case", "seed", "model", "optimum", "length", "states", "ms", "path"]
        )
        for j, i in enumerate(ids[: args.count]):
            row = labels[i]
            root = facelets(row["root"])
            offset = j % len(models)
            for seed, name, model in models[offset:] + models[:offset]:
                start = time.perf_counter()
                word, states = search(cube, near, root, model, args.width, args.limit)
                ms = (time.perf_counter() - start) * 1000
                length = len(word.split())
                if word and length < int(row["moves"]):
                    raise ValueError("contradiction with certified distance")
                w.writerow(
                    [
                        i + 1,
                        seed,
                        name,
                        row["moves"],
                        length,
                        states,
                        round(ms, 4),
                        word or "-",
                    ]
                )
            if (j + 1) % 32 == 0 or j + 1 == len(ids):
                f.flush()
                print(j + 1, "cases", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    p.add_argument("--data", type=Path, default=Path("bank.npz"))
    p.add_argument("--shells", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--models", nargs="+", type=Path, required=True)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--count", type=int, default=None)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.width < 1 or args.limit < 1 or (args.count is not None and args.count < 1):
        p.error("use positive search limits")
    run(args)
