"""Adapt the opening guide to the middle of the 4x4 search on CUDA."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, Cube
from cuda444.g2geom import G2
from opening import Opening
from torch.nn import functional as F


def trajectory(cube, a, device):
    """Read decisions strictly after the last wide quarter, through the last wide turn."""
    if a.ndim != 2 or not a.size or a.dtype != np.uint8 or a.max() > 27:
        raise ValueError("invalid packed paths")
    if np.any((a[:, :-1] == 27) & (a[:, 1:] != 27)):
        raise ValueError("padding before the end")
    m = torch.tensor(a, device=device, dtype=torch.long)
    t = torch.arange(1, m.shape[1] + 1, device=device)
    wide = (m >= 18) & (m < 27)
    end = (t * wide).amax(1)
    first = (t * (wide & (m % 3 != 1))).amax(1)
    r, k = torch.where((first[:, None] < t) & (end[:, None] >= t))
    if not len(r):
        raise ValueError("no middle decisions")
    moves = np.vstack([cube.perm[INVERSE], np.arange(96)])
    inv = torch.as_tensor(moves, dtype=torch.long, device=device)
    state = torch.as_tensor(SOLVED, device=device).expand(len(a), -1)
    frames = []
    for move in reversed(m.unbind(1)):
        state = state.gather(1, inv[move])
        frames.append(state)
    return torch.stack(frames[::-1], dim=1)[r, k], end[r] - k, 1 << m[r, k]


def exact(file, device):
    data = []
    with np.load(file, allow_pickle=False) as arrays:
        for i in range(1, len(arrays.files) // 2 + 1):
            x, masks = arrays[f"x{i}"], arrays[f"m{i}"]
            if (
                not len(x)
                or x.shape != (len(masks), 96)
                or x.dtype != np.uint8
                or masks.dtype != np.uint32
                or not np.all(masks)
                or x.max() > 5
                or np.any(masks.astype(np.int64) & ~sum(1 << int(m) for m in G2))
            ):
                raise ValueError("invalid grouping shell")
            data.append(
                (
                    torch.tensor(x, device=device),
                    torch.full((len(x),), i, device=device),
                    torch.tensor(masks.astype(np.int64), device=device),
                )
            )
    return tuple(torch.cat(t) for t in zip(*data))


class Walks:
    """Longer labels are upper bounds. The first turn out of the goal is wide."""

    def __init__(self, cube, device):
        self.home = torch.tensor(SOLVED, device=device)
        self.inverse = torch.tensor(INVERSE, device=device)
        self.perm = torch.tensor(cube.perm, dtype=torch.long, device=device)
        rev = np.vstack([ALLOWED[:27].T, ALLOWED[-1]])
        picks = np.stack([np.resize(G2[row[G2]], 1008) for row in rev])
        picks[-1] = np.resize(G2[-3:], 1008)
        self.picks = torch.tensor(picks, dtype=torch.long, device=device)

    def draw(self, n):
        picks = torch.randint(1008, (16, n), device=self.home.device)
        last = torch.full((n,), 27, device=self.home.device)
        state = self.home.expand(n, -1)
        result = []
        for i, v in enumerate(picks, 1):
            last = self.picks[last, v]
            state = state.gather(1, self.perm[last])
            if i >= 7:
                result.append(
                    (state, torch.full_like(last, i), 1 << self.inverse[last])
                )
        return tuple(torch.cat(t) for t in zip(*result))


def objective(outputs, d, targets):
    _, w, logits = outputs
    # All shortest first turns in a complete shell receive equal weight.
    soft = targets.float() / targets.sum(1, keepdim=True)
    return F.smooth_l1_loss(w, d.float(), beta=1.5) * 0.45 + F.cross_entropy(
        logits, soft
    )


@torch.inference_mode()
def evaluate(model, data):
    x, d, mask = data
    _, w, l = model(x, torch.zeros_like(d))
    ok = ((1 << l.argmax(1)) & mask) != 0
    return {
        "mae": float((w - d).abs().mean()),
        "match": float(ok.float().mean()),
        "far": int((ok & (d >= 8)).sum()),
        "far_n": int((d >= 8).sum()),
    }


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    torch.manual_seed(args.seed)
    start = time.monotonic()
    device = "cuda"
    cube = Cube(args.geometry)
    model = Opening.load(args.opening, device).train()
    exact_data = exact(args.shells, device)
    bank, valid = [
        trajectory(cube, np.load(f, allow_pickle=False), device)
        for f in (args.train, args.valid)
    ]
    walks = Walks(cube, device)
    rate = torch.tensor(0.0004, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, fused=True, capturable=True)
    b = args.batch
    live = torch.empty((b, 96), dtype=torch.uint8, device=device)
    depth = torch.empty(b, dtype=torch.long, device=device)
    labels = torch.empty((b, 27), dtype=torch.bool, device=device)
    zero = torch.zeros_like(depth)
    bits = 1 << torch.arange(27, device=device)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device,
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_bf16_supported(),
        ):
            loss = objective(model(live, zero), depth, labels)
        loss.backward()
        opt.step()

    graph = torch.cuda.CUDAGraph()
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "config": vars(args),
                "exact": len(exact_data[0]),
                "teacher": len(bank[0]),
                "validation": len(valid[0]),
                "initial": evaluate(model.eval(), valid),
            },
            default=str,
        ),
        flush=True,
    )
    model.train()
    ne, nr = b // 4, b // 8
    ns = b - ne - nr
    for step in range(1, args.steps + 1):
        offset = (step - 1) % 10
        if offset == 0:
            samples = walks.draw(ns)
            perm = torch.randperm(ns * 10, device=device).view(10, ns)
        ie = torch.randint(len(exact_data[0]), (ne,), device=device)
        ir = torch.randint(len(bank[0]), (nr,), device=device)
        part = perm[offset]
        x, d, masks = [
            torch.cat((a[ie], c[ir], s[part]))
            for a, c, s in zip(exact_data, bank, samples)
        ]
        live.copy_(x)
        depth.copy_(d)
        labels.copy_((masks[:, None] & bits) != 0)
        rate.fill_(
            0.00055
            * min(1.0, step / 256)
            * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        )
        if step <= 10:
            update()
        else:
            if step == 11:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if step % 4096 == 0 or step == args.steps:
            metrics = evaluate(model.eval(), valid)
            if not all(math.isfinite(x) for x in metrics.values()):
                raise FloatingPointError("invalid validation metric")
            model.export(args.out)
            print(
                json.dumps(
                    dict(step=step, seconds=time.monotonic() - start, **metrics)
                ),
                flush=True,
            )
            model.train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, file in (
        ("geometry", "geometry.json"),
        ("opening", "full.npz"),
        ("train", "train.npy"),
        ("valid", "valid.npy"),
        ("shells", "shells.npz"),
        ("out", "middle.npz"),
    ):
        parser.add_argument("--" + name, default=Path(file), type=Path)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=516410)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 8 or args.batch % 8:
        parser.error("need positive steps and batch multiple of eight")
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
