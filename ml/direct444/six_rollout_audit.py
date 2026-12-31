"""Audit indexed training starts, legal actions, full solutions and held-out forecasts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_flex import make_search
from five_solve import load_solver
from n_geometry import Geometry
from n_uniform_report import rust_states
from six_forecast import STAGES, Forecast, dataset
from six_rollouts import LIMITS, staged


@torch.inference_mode()
def audit(folder, exe=None):
    torch.set_num_threads(3)
    relay = make_search(folder, load_solver(folder, "cpu", radius=0), "split")
    cube = Five(folder / "geometry.json")
    g = Geometry(5)
    previous: set[bytes] = set()
    for label, n, seed, checkpoint in (
        ("narrow", 32768, 834561, "narrow.npz"),
        ("wide", 16384, 15927361, "forecast.npz"),
    ):
        with np.load(folder / "train" / (label + ".npz"), allow_pickle=False) as data:
            roots = data["roots"]
            ids = data["ids"]
            counts = data["counts"]
            if (
                int(data["n"]) != n
                or len(ids) != len(roots)
                or not np.array_equal(np.unique(ids), ids)
                or (ids < 0).any()
                or (ids >= n).any()
                or counts[-1] != len(ids)
                or not (np.diff(np.r_[n, counts]) <= 0).all()
            ):
                raise ValueError("invalid curriculum index")
            if (
                not np.array_equal(staged(n, seed)[ids], roots)
                or roots.dtype != np.uint8
            ):
                raise ValueError("rollout starts differ")
            previous.update(x.tobytes() for x in roots)
            parts = []
            for key in STAGES:
                actions = list(range(18)) if key == "z" else relay.actions[key]
                seq = data[key]
                if (
                    seq.shape != (len(roots), LIMITS[key] + (5 if key == "z" else 0))
                    or seq.dtype != np.uint8
                    or not np.isin(seq, [*actions, 36]).all()
                    or ((seq[:, :-1] == 36) & (seq[:, 1:] != 36)).any()
                ):
                    raise ValueError("invalid action or padding")
                parts.append(seq)
            pairs = []
            for x, row in zip(roots, np.concatenate(parts, axis=1), strict=True):
                word = cube.word(row[row != 36])
                if not np.array_equal(g.apply(word, x), HOME):
                    raise ValueError("invalid training path")
                pairs.append((x, word))
            if exe:
                rust_states(exe, g, pairs)
            features = dataset(relay, data)
            print(
                label,
                "complete",
                len(pairs),
                "/",
                n,
                "stages",
                counts.tolist(),
                flush=True,
            )
            test = torch.tensor(ids % 10 == 9)
            train = torch.tensor(ids % 10 < 8)
            with np.load(folder / checkpoint, allow_pickle=False) as weights:
                for k, (features_k, cost) in features.items():
                    net = Forecast.load(weights, k, "cpu")
                    y = cost[test]
                    pred = net(features_k[test])
                    if not torch.isfinite(pred).all():
                        raise ValueError("nonfinite predictions")
                    rmse = (pred - y).square().mean().sqrt()
                    cross = (cost[train].mean() - y).square().mean().sqrt()
                    r = torch.corrcoef(torch.stack((pred, y)))[0, 1]
                    print(
                        k,
                        len(y),
                        *(
                            round(float(a), 4)
                            for a in [
                                y.mean(),
                                cross,
                                rmse,
                                r,
                                y[pred.argsort()[: len(y) // 10]].mean(),
                            ]
                        ),
                    )
    print("unique training-pipeline starts", len(previous), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    audit(args.folder, args.verify)
