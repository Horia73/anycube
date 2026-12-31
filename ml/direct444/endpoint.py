"""Predict the cost of the same capped two-phase finish, from partial probes."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (7151, 7152, 7153)


def inputs(profile, frozen, device):
    if (
        profile.ndim != 4
        or profile.shape[1:] != (6, 8, 6)
        or profile.dtype != np.uint8
        or frozen.shape != (len(profile),)
        or not np.isfinite(frozen).all()
    ):
        raise ValueError("invalid ranking data")
    valid = profile[..., 0] != 255
    if (
        not valid[:, :, 0].all()
        or np.any(profile[valid] > 20)
        or np.any(profile[~valid] != 255)
    ):
        raise ValueError("bad domino probes")
    x = torch.tensor(profile, device=device, dtype=torch.float32)
    d, h, c, u, n, b = x.unbind(-1)
    mask = (d != 255).float().unsqueeze(-1)
    # The table entry 15 also covers distances beyond its stored radius.
    total = d + h.clamp_max(14)
    child = d + 1 + b.clamp_max(14)
    z = torch.stack(
        [
            (d - 9) / 2,
            (h - 12) / 2,
            (c - 10) / 3,
            (u - 9) / 3,
            n / 5,
            (b - 11) / 2,
            (total - 20) / 2,
            (child - 20) / 2,
            (total <= 19).float(),
            (total <= 18).float(),
            (n == 0).float(),
            (d <= 10).float(),
            (h <= 12).float(),
            (c == h).float(),
            (u == h).float(),
            torch.ones_like(d),
        ],
        dim=-1,
    )
    aux = torch.tensor(frozen, device=device, dtype=torch.float32).reshape(-1, 1)
    return z * mask, mask, aux


def pool(x, dim):
    return torch.cat((x.mean(dim), x.amax(dim)), dim=-1)


class Rank(nn.Module):
    """Same map for every way, and again for every axis and direction."""

    def __init__(self, stacked):
        super().__init__()
        self.stacked = stacked
        self.way = nn.Sequential(
            nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.axis = nn.Sequential(
            nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.head = nn.Sequential(
            nn.Linear(64 + int(stacked), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 11),
        )
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("scale", torch.ones(1))

    def forward(self, x, mask, extra):
        ways = self.way(x) * mask
        axis = self.axis(pool(ways, 2))
        info = pool(axis, 1)
        if self.stacked:
            info = torch.cat((info, (extra - self.mean) / self.scale), dim=1)
        return self.head(info)


def train(model, features, y, seed, epochs=24):
    if not y.is_cuda:
        raise ValueError("training requires CUDA")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01, fused=True)
    model.mean.copy_(features[-1].mean())
    model.scale.copy_(features[-1].std().clamp_min(0.01))
    target = y.clamp(14, 24) - 14
    axis = torch.arange(11, device=y.device, dtype=torch.float32)
    generator = torch.Generator(device=y.device).manual_seed(seed)
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.003 * (
            0.05 + 0.95 * math.cos(epoch * math.pi / (2 * epochs)) ** 2
        )
        for i in torch.randperm(len(y), device=y.device, generator=generator).split(
            768
        ):
            opt.zero_grad(set_to_none=True)
            logits = model(*(f[i] for f in features))
            loss = F.cross_entropy(logits, target[i]) + 0.2 * F.smooth_l1_loss(
                logits.softmax(1) @ axis, target[i].float()
            )
            loss.backward()
            opt.step()
    return float(loss.detach())


def export(models, path):
    arrays = {
        str(j) + "_" + k: v.detach().cpu().numpy()
        for j, m in enumerate(models)
        for k, v in m.state_dict().items()
    }
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite model")
    np.savez(path, **arrays)


def load(path):
    models = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(len(SEEDS) * 2):
            model = Rank(i >= len(SEEDS))
            model.load_state_dict(
                {
                    k: torch.from_numpy(data[str(i) + "_" + k])
                    for k in model.state_dict()
                }
            )
            models.append(model.eval())
    return models


@torch.inference_mode()
def predict(models, profile, frozen):
    if len(models) != 2 * len(SEEDS):
        raise ValueError("wrong ensemble size")
    parts = []
    for start in range(0, len(profile), 512):
        sl = slice(start, start + 512)
        data = inputs(profile[sl], frozen[sl], "cpu")
        p = torch.stack([model(*data).softmax(1) for model in models])
        parts.append(p.reshape(2, len(SEEDS), -1, 11).mean(1).numpy())
    probs = np.concatenate(parts, axis=1)
    if not np.isfinite(probs).all():
        raise ValueError("nonfinite ranking")
    return probs @ np.arange(14, 25)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA to train")
    torch.set_float32_matmul_precision("high")
    with np.load("train.npz", allow_pickle=False) as a:
        data = inputs(a["profile"], a["frozen"], "cuda")
        y = torch.as_tensor(a["target"], device="cuda", dtype=torch.long)
    start = time.monotonic()
    models = []
    for stacked in [False, True]:
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = Rank(stacked).cuda()
            loss = train(m, data, y, seed)
            print(
                json.dumps(
                    {
                        "gpu": torch.cuda.get_device_name(),
                        "n": len(y),
                        "seed": seed,
                        "stacked": stacked,
                        "params": sum(p.numel() for p in m.parameters()),
                        "seconds": time.monotonic() - start,
                        "last_loss": loss,
                    }
                ),
                flush=True,
            )
            models.append(m)
    export(models, Path("cost.npz"))


if __name__ == "__main__":
    main()
