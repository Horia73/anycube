"""Calibrate small neural forecasts of complete remaining cost on verified paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from five import CENTRES
from five_flex import make_search
from five_solve import load_solver
from five_stages import H
from six_rollouts import replay
from torch import nn
from torch.nn import functional as F

STAGES = "spez"


class Inputs:
    """Summaries shared across colours. Evaluate all four frozen experts."""

    def __init__(self, relay):
        self.relay = relay
        self.nets = {k: relay.models[k] for k in "spe"}
        self.nets["z"] = relay.final.model
        self.ct = torch.tensor(CENTRES, device=relay.idx.device)
        self.eq = torch.tensor(np.r_[8:12, 20:24], device=relay.idx.device)
        self.half = torch.tensor(np.r_[0:8, 12:20], device=relay.idx.device)
        self.moves = {
            k: torch.tensor(a, device=relay.idx.device)
            for k, a in [
                ("s", H),
                ("p", relay.actions["p"]),
                ("e", relay.actions["e"]),
                ("z", list(range(18))),
            ]
        }

    def __call__(self, x):
        p = torch.zeros(len(x), dtype=torch.long, device=x.device)
        cols = []
        for k, net in self.nets.items():
            value, logits = net(x, p)
            logp = logits.index_select(1, self.moves[k]).log_softmax(1)
            top = logp.topk(3).values
            cols.extend(
                [value, -(logp.exp() * logp).sum(1), top[:, 0], top[:, 1], top[:, 2]]
            )
        s = self.nets["s"]
        code = s.codes(x)
        yes, no = s.relations(code)
        oriented = torch.cat((yes[:, :12].any(2), no[:, 12:].any(2)), 1)
        matched = s.eye_index(code)
        for group in (self.half, self.eq):
            cols.extend([oriented[:, group].sum(1), matched[:, group].sum(1)])
        c = x.index_select(1, self.ct)
        goal = self.relay.idx.home
        centers = (c == goal[self.ct]).view(len(x), 6, 8)
        cols.extend([centers[:, j::3].sum((1, 2)) for j in range(3)])
        cols.extend(
            [
                (x == goal).sum(1),
                (matched[:, :12] & matched[:, 12:]).sum(1),
                (centers.all(2)).sum(1),
                oriented.sum(1),
                matched.sum(1),
            ]
        )
        return torch.stack(cols, 1).float()


class Forecast(nn.Module):
    """One regressor per stage. Predict the total moves from its entrance."""

    center: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(32))
        self.register_buffer("scale", torch.ones(32))
        self.register_buffer("offset", torch.zeros(()))
        self.layers = nn.Sequential(
            nn.Linear(32, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-5, 5)
        return self.layers(z).flatten() + self.offset

    @classmethod
    def load(cls, archive, k, device):
        net = cls()
        net.load_state_dict(
            {key: torch.tensor(archive[k + "_" + key]) for key in net.state_dict()}
        )
        return net.to(device).eval()


def fit(features, labels, archive, key, steps):
    # Split by original puzzle ID before looking at any target costs.
    train, valid, test = features
    y, v, t = labels
    model = Forecast().to(train.device)
    model.center.copy_(train.mean(0))
    model.scale.copy_(train.std(0).clamp_min(0.10))
    model.offset.copy_(y.mean())
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    best = float("inf")
    for step in range(steps):
        ids = torch.randint(len(y), (512,), device=y.device)
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(model(train[ids]), y[ids], beta=2.0)
        loss.backward()
        opt.step()
        if (step + 1) % 50 == 0 or step + 1 == steps:
            model.eval()
            with torch.no_grad():
                error = float((model(valid) - v).square().mean())
                if error < best:
                    best = error
                    for name, val in model.state_dict().items():
                        archive[key + "_" + name] = val.detach().cpu().numpy().copy()
            model.train()
    with torch.no_grad():
        pred = Forecast.load(archive, key, t.device)(test)
        single = test[:, 5 * STAGES.index(key)]
        print(
            json.dumps(
                {
                    "stage": key,
                    "training": len(train),
                    "validation": len(v),
                    "test": len(t),
                    "mean": float(t.mean()),
                    "rmse_mean": float((t - y.mean()).square().mean().sqrt()),
                    "rmse_full": float((pred - t).square().mean().sqrt()),
                    "r_full": float(torch.corrcoef(torch.stack([pred, t]))[0, 1]),
                    "r_stage": float(torch.corrcoef(torch.stack([single, t]))[0, 1]),
                    "low_decile": float(
                        t[pred.argsort()[: max(1, len(t) // 10)]].mean()
                    ),
                }
            ),
            flush=True,
        )


def dataset(relay, data):
    dev = relay.idx.device
    x = torch.tensor(data["roots"], device=dev)
    zero = torch.zeros(len(x), device=dev, dtype=torch.long)
    inputs = Inputs(relay)
    moves = {k: torch.tensor(data[k], device=dev) for k in STAGES}
    cost = torch.stack([(a != 36).sum(1) for a in moves.values()]).sum(0).float()
    result = {}
    for k in STAGES:
        feats = torch.cat([inputs(b) for b in x.split(8192)])
        result[k] = (feats, cost)
        x = replay(relay.idx, x, moves[k])
        if k != "z" and not bool(relay.models[k].done(x, zero).all()):
            raise ValueError(f"stage {k} did not finish")
        cost = cost - (moves[k] != 36).sum(1)
    if not bool((x == relay.idx.home).all() and (cost == 0).all()):
        raise ValueError("incomplete rollouts")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.steps < 1:
        raise SystemExit("use CUDA with a positive training budget")
    torch.manual_seed(485)
    path = Path(".")
    relay = make_search(path, load_solver(path, "cuda", radius=0), "split")
    with np.load(path / "rollouts.npz", allow_pickle=False) as data, torch.no_grad():
        features = dataset(relay, data)
        part = torch.tensor(data["ids"] % 10, device="cuda")
    split = [part < 8, part == 8, part == 9]
    archive: dict = {}
    for k, (x, y) in features.items():
        fit([x[q] for q in split], [y[q] for q in split], archive, k, args.steps)
    np.savez("forecast.npz", **archive)


if __name__ == "__main__":
    main()
