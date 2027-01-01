"""Learn which staged 4×4 positions will give distinct reductions at a chosen depth."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load(file):
    raw = np.fromfile(file, dtype="<u2").reshape(-1, 68)
    case, _, count, near = raw[:, :4].T
    if (
        not len(raw)
        or np.any(near > count)
        or count.max() > 128
        or not np.all((raw[:, 4] >= 9) & (raw[:, 4] <= 13))
    ):
        raise ValueError("invalid branch labels")
    if not np.array_equal(np.unique(case), np.arange(int(case.max()) + 1)):
        raise ValueError("missing source cubes")
    return case, raw[:, 4:].astype(np.float32), count, near


def labels(count, near):
    # Expected number of distinct finishes, with a cap to avoid rewarding
    # repeated opportunities from one unusually productive staged position.
    return np.stack((count > 0, np.minimum(count, 16) / 16, near > 0), axis=1).astype(
        np.float32
    )


def write_model(file, net, center, scale):
    with file.open("wb") as stream:
        stream.write(b"ACR1")
        for a in (center, scale, *net.parameters()):
            stream.write(a.detach().cpu().numpy().astype("<f4").tobytes())


def network():
    return nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("train.bin"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--split", type=int, default=112)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=448170)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA required for training")
    case, features, count, near = load(args.data)
    if not 0 < args.split <= case.max():
        parser.error("need both training and validation cubes")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    net = network().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00015)
    train = torch.as_tensor(case < args.split, device="cuda")
    data = torch.as_tensor(features, device="cuda")
    center = data[train].mean(0)
    scale = data[train].std(0).clamp_min(0.1).reciprocal()
    data = (data - center) * scale
    y = torch.as_tensor(labels(count, near), device="cuda")
    x_train, t_train = data[train], y[train]
    x_val, t_val = data[~train], y[~train]
    best = float("inf")
    print(
        torch.cuda.get_device_name(),
        len(x_train),
        len(x_val),
        sum(x.numel() for x in net.parameters()),
        flush=True,
    )
    with (args.out / "trace.jsonl").open("w") as stream:
        for i in range(1, args.steps + 1):
            ids = torch.randint(len(x_train), (2048,), device="cuda")
            logits = net(x_train[ids])
            loss = F.binary_cross_entropy_with_logits(logits, t_train[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if i % 256 == 0 or i in (1, 64, args.steps):
                with torch.inference_mode():
                    v = net(x_val)
                    metrics = F.binary_cross_entropy_with_logits(
                        v, t_val, reduction="none"
                    ).mean(0)
                    q = float(metrics.mean())
                    if not np.isfinite(q):
                        raise ValueError("nonfinite validation")
                    row = {
                        "step": i,
                        "train": float(loss.detach()),
                        "validation": metrics.tolist(),
                        "mean": q,
                    }
                    print(json.dumps(row), file=stream, flush=True)
                    print(json.dumps(row), flush=True)
                    if q < best:
                        best = q
                        write_model(args.out / "early.bin", net, center, scale)
                        (args.out / "best.json").write_text(json.dumps(row) + "\n")
                        np.save(args.out / "predictions.npy", v.cpu().numpy())


if __name__ == "__main__":
    main()
