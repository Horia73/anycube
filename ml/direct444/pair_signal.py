"""Evaluate the effect of disturbing centres and replay a fixed set of verified paths."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED, Cube
from cuda444.g2geom import CT
from pair_model import PairNet, Relative


def observations(cube, reference):
    for row in reference:
        x = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
        route = [cube.start(x)[0]]
        for turn in row["single_word"].split():
            x = cube.apply(turn, x)
            route.append(cube.start(x)[0])
        if not np.array_equal(route[-1], SOLVED):
            raise ValueError("invalid reference")
        length = len(route) - 1
        for gap in (8, 12, 16, 20, 24, 28, 32, 36):
            if gap > length:
                continue
            used = length - gap
            for paired in (False, True):
                i, j = (used, length)
                if paired:
                    i = (used + 1) // 2
                    j = length - used // 2
                    if used % 2:
                        i, j = j, i
                a, b = route[i], route[j]
                target = route[i + int(np.sign(j - i))]
                labels = np.flatnonzero((a[cube.perm] == target).all(1))
                if len(labels) != 1:
                    raise ValueError("ambiguous action")
                yield gap, paired, a, b, int(labels[0])


@torch.inference_mode()
def measure(cube, model, records):
    gaps, paired, x, y, labels = zip(*records)
    rel = Relative(cube, "cpu")
    b = torch.tensor(np.stack(y))
    z = rel.repaint(torch.tensor(np.stack(x)), b)
    # Randomly permute the 24 centres. The labelled move is scored only
    # on the actual reference route. The changed copy tests sensitivity.
    rng = np.random.default_rng(86623)
    disturbed = z.clone()
    disturbed[:, CT] = torch.tensor(rng.permuted(z[:, CT].numpy(), axis=1))
    value, p = model(z, b)
    delta = model(disturbed, b)[0] - value
    rank = (p > p[torch.arange(len(p)), torch.tensor(labels)][:, None]).sum(1) + 1
    for moving in (False, True):
        for d in sorted(set(gaps)):
            take = torch.tensor((np.array(paired) == moving) & (np.array(gaps) == d))
            if take.any():
                yield {
                    "goal": "moving" if moving else "fixed",
                    "gap": d,
                    "n": int(take.sum()),
                    "first": int((rank[take] == 1).sum()),
                    "top3": int((rank[take] <= 3).sum()),
                    "value": round(float(value[take].mean()), 5),
                    "centre_penalty": round(float(delta[take].mean()), 5),
                    "increased": int((delta[take] > 0).sum()),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--models", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cube = Cube(args.geometry)
    with args.reference.open() as f:
        samples = list(observations(cube, csv.DictReader(f, delimiter="\t")))
    rows: list[dict] = []
    for i, model in enumerate(args.models, 1):
        net = PairNet.load(cube, model, "cpu")
        rows.extend({"model": i, **row} for row in measure(cube, net, samples))
    with args.out.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
