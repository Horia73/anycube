"""Estimate the total cost of sibling 4x4 reductions with two supervised exits."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from loop_g2 import Block
from torch import nn
from torch.nn import functional as F


def features(profile):
    """Six frames. Sort the available shortest domino paths by their cheap bound."""
    if profile.shape[1:] != (6, 8, 6) or profile.dtype != torch.uint8:
        raise ValueError("invalid probe tensor")
    d, h, c, u, n, b = profile.float().unbind(-1)
    valid = d != 255
    a = d + torch.maximum(h.clamp_max(14), torch.where(h == 0, 0, b.clamp_max(14) + 1))
    v = torch.stack(
        (
            (d - 9) / 2,
            (h - 12) / 2,
            (c - 10) / 3,
            (u - 9) / 3,
            n / 5,
            (b - 11) / 2,
            (a - 20) / 2,
            (d + h - 20) / 2,
            (a <= 19).float(),
            (a <= 18).float(),
            (n == 0).float(),
            (d <= 10).float(),
            (h <= 12).float(),
            (c == h).float(),
            (u == h).float(),
            torch.ones_like(d),
        ),
        dim=-1,
    )
    v = v * valid[..., None]
    order = a.argsort(dim=2, stable=True)
    return v.gather(2, order[..., None].expand_as(v)).flatten(2)


class CostNet(nn.Module):
    """Each pass reuses all blocks. Both exits estimate the distribution of suffix costs."""

    eye: torch.Tensor

    def __init__(self, width=128, blocks=2, minimum=12):
        super().__init__()
        self.probe = nn.Linear(128, width)
        self.position = nn.Linear(96 * 6, width)
        self.summary = nn.Parameter(torch.randn(1, 1, width) * 0.12)
        self.layers = nn.Sequential(*(Block(width) for _ in range(blocks)))
        self.exits = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 25 - minimum))
            for _ in range(2)
        )
        self.register_buffer("eye", torch.eye(6), persistent=False)

    def forward(self, x, state, early=False):
        a = self.probe(x)
        b = self.position(self.eye[state.long()].flatten(1))
        z = torch.cat(
            (self.summary.to(a.dtype).expand(len(x), 1, -1), b[:, None], a), 1
        )
        outputs = []
        for i in range(2 if early else 4):
            z = self.layers(z)
            if i % 2 == 1:
                outputs.append(self.exits[i // 2](z[:, 0]).float())
        return outputs


def risk(logits, paid, temperature=0.8):
    # A lower score favours short usable tails even when their mean is similar.
    lengths = torch.arange(
        25 - logits.shape[-1], 25, device=logits.device, dtype=torch.float32
    )
    return paid.float() - temperature * torch.logsumexp(
        logits.log_softmax(-1) - lengths / temperature, dim=-1
    )


def cost_loss(logits, y):
    low = 25 - logits.shape[-1]
    return F.cross_entropy(logits, y.long().clamp(low, 24) - low)


def objective(logits, paid, y, siblings, real=None):
    ce = cost_loss(logits, y)
    # Independent short walks only supervise cost, never sibling preferences.
    logits, paid, y = logits[:real], paid[:real], y[:real]
    target = (-(paid + y).float().view(-1, siblings) / 0.8).softmax(-1)
    score = -risk(logits, paid).view(-1, siblings) / 0.8
    return ce + 0.65 * F.cross_entropy(score, target)


@torch.inference_mode()
def evaluate(model, x, state, p, y, batch=512):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        results = [
            model(x[j : j + batch], state[j : j + batch])
            for j in range(0, len(x), batch)
        ]
    exits = [torch.cat(items) for items in zip(*results, strict=True)]
    return [float(cost_loss(a, y)) for a in exits], torch.stack(
        [risk(a, p) for a in exits]
    )


def prepare(data, device):
    with np.load(data, allow_pickle=False) as t:
        ids = t["split"]
        g = t["g"]
        take = ids == 0
        if not (take.any() and (ids == 1).any() and np.all(g[take] >= 0)):
            raise ValueError("missing train or validation rows")
        counts = np.unique(g[take], return_counts=True)[1]
        if counts.min() != counts.max() or not np.array_equal(
            g[take], np.repeat(np.unique(g[take]), counts)
        ):
            raise ValueError("fixed-size training pools required")
        p, y = t["p"], t["y"]
        if np.any((p < 1) | (p > 27) | (y < 0) | (y > 30)):
            raise ValueError("invalid observed lengths")

        def subset(s):
            arrays = [
                torch.tensor(t[name][ids == s], device=device)
                for name in ("x", "ends", "p", "y")
            ]
            arrays[0] = features(arrays[0])
            return arrays

        return subset(0), subset(1), len(counts), int(counts.min())


def train(args, data, name, width, blocks, minimum=12, extra=0):
    xval, valid, nroots, size = data
    x, state, paid, y = xval
    torch.manual_seed(args.seed)
    net = CostNet(width, blocks, minimum).cuda()
    nparams = sum(a.numel() for a in net.parameters())
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    batch = args.batch
    siblings = 16
    mixgen = torch.Generator(device="cuda").manual_seed(args.seed + 2)
    ix = torch.zeros(batch + extra, dtype=torch.long, device="cuda")
    rate = torch.tensor(0.0, device="cuda")
    opt = torch.optim.AdamW(
        net.parameters(), lr=rate, weight_decay=0.05, fused=True, capturable=True
    )
    graph = torch.cuda.CUDAGraph()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            first, last = net(x[ix], state[ix])
            loss = 0.5 * objective(first, paid[ix], y[ix], siblings, batch) + objective(
                last, paid[ix], y[ix], siblings, batch
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    t0 = time.monotonic()
    best = math.inf
    for i in range(1, args.steps + 1):
        parent = torch.randint(
            nroots, (batch // siblings, 1), device="cuda", generator=gen
        )
        pick = torch.randint(
            size, (batch // siblings, siblings), device="cuda", generator=gen
        )
        ix[:batch].copy_((parent * size + pick).flatten())
        if extra:
            ix[batch:].copy_(
                torch.randint(
                    nroots * size, len(x), (extra,), device="cuda", generator=mixgen
                )
            )
        lr = 0.00055 if width < 512 else 0.000105
        rate.fill_(
            lr * min(i / 144, 1) * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
        )
        if i <= 8:
            step()
        else:
            if i == 9:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    step()
            graph.replay()
        if i in (16, 128, args.steps) or i % 512 == 0:
            metrics, _ = evaluate(net.eval(), *valid)
            if not all(math.isfinite(z) for z in metrics):
                raise FloatingPointError("validation diverged")
            row = {
                "name": name,
                "width": width,
                "blocks": blocks,
                "params": nparams,
                "step": i,
                "draws": i * (batch + extra),
                "minimum": minimum,
                "nll": metrics,
                "seconds": round(time.monotonic() - t0, 3),
            }
            print(json.dumps(row), flush=True)
            with (args.out / "trace.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            if sum(metrics) < best:
                best = sum(metrics)
                np.savez(
                    args.out / (name + ".npz"),
                    **{
                        k: v.detach().half().cpu().numpy()
                        for k, v in net.state_dict().items()
                    },
                )
                (args.out / (name + ".json")).write_text(json.dumps(row) + "\n")
            net.train()


def load(folder, name):
    spec = json.loads((folder / (name + ".json")).read_text())
    model = CostNet(spec["width"], spec["blocks"], spec.get("minimum", 12))
    with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
        model.load_state_dict({k: torch.from_numpy(a) for k, a in data.items()})
    if sum(p.numel() for p in model.parameters()) != spec["params"]:
        raise ValueError("parameter mismatch")
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("bank.npz"))
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--seed", type=int, default=184004)
    p.add_argument("--steps", type=int, default=3072)
    p.add_argument("--batch", type=int, default=256)
    args = p.parse_args()
    if args.batch < 16 or args.batch % 16 or args.steps < 16:
        p.error("use batches divisible by 16 and at least 16 updates")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("CUDA with BF16 required for training")
    args.out.mkdir(exist_ok=True, parents=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        bank = prepare(args.data, "cuda")
        train(args, bank, "small", 128, 2)
        train(args, bank, "large", 1024, 4)
    torch.cuda.synchronize()
