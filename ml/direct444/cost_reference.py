"""Evaluate the desktop formula in the physical frames of the archived reductions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cube import CentreInverse, Cube
from learn import Net


@torch.inference_mode()
def score(cube, net, x, p, ends):
    inverse = CentreInverse(cube)
    out = []
    for j in range(0, len(p), 512):
        a = ends[j : j + 512]
        paired = np.stack((a, np.stack([inverse.invert(state) for state in a])), axis=1)
        estimate, _ = net(torch.from_numpy(paired.reshape(-1, 96)))
        out.append(estimate.view(-1, 2).mean(1).numpy())
    d = x[:, ::2, 0, 0].min(axis=1).clip(max=11)
    result = p + np.concatenate(out) + 0.25 * d
    if not np.isfinite(result).all():
        raise ValueError("invalid reference")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    c = Cube(args.geometry)
    model = Net.load(args.weights, "cpu", c)
    with np.load(args.data, allow_pickle=False) as t:
        test = t["split"] == 2
        scores = score(c, model, t["x"][test], t["p"][test], t["ends"][test])
        print(len(scores), scores.min(), scores.mean())
    np.save(args.out, scores)
