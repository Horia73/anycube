"""Train full-state 5x5 cost and policy heads on CUDA. Native replay is optional."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from five import HOME, INVERSE, LEGAL, MOVES, Five, Net5
from torch.nn import functional as F


class Walk:
    def __init__(self, cube, device):
        self.home = torch.tensor(HOME, device=device)
        self.perm = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        rev = np.vstack([LEGAL[:36].T, LEGAL[36]])
        modes = [
            MOVES < 18,
            (MOVES < 18) | (MOVES % 3 == 1),
            MOVES < 36,
            (MOVES >= 18) & (MOVES % 3 == 1),
            (MOVES >= 18) & (MOVES % 3 != 1),
        ]
        a = np.stack(
            [
                [np.resize(np.flatnonzero(row & kind), 1440) for row in rev]
                for kind in modes
            ]
        )
        if not (a[3:] >= 18).all():
            raise ValueError("unavailable wide choice")
        self.pick = torch.tensor(a, device=device)

    def draw(self, n, generator):
        dev = self.home.device

        def rand(a, b) -> torch.Tensor:
            return torch.randint(a, b, (n,), generator=generator, device=dev)

        idx = torch.arange(n, device=dev)
        direct = idx % 5 == 0
        outer = rand(8, 21)
        end = outer + rand(12, 31)
        # Some walks have no initial block of outer turns.
        end = torch.where(idx % 5 == 1, end - outer, end)
        outer = torch.where(idx % 5 == 1, 0, outer)
        last = torch.full_like(idx, 36)
        x = self.home.expand(n, -1)
        d = torch.zeros_like(idx)
        q = torch.zeros_like(idx)
        w = torch.zeros_like(idx)
        random = torch.randint(1440, (60, n), generator=generator, device=dev)
        out = []
        for i, k in enumerate(random):
            if i and i % 20 == 0:
                x = torch.where(direct[:, None], self.home, x)
                last = torch.where(direct, 36, last)
                d = torch.where(direct, 0, d)
                w = torch.where(direct, 0, w)
                q = torch.where(direct, 0, q)
            kind = torch.where(
                i < outer,
                0,
                torch.where(
                    outer == i, 3, torch.where(i < end, 1, torch.where(end == i, 4, 2))
                ),
            )
            kind = torch.where(direct, 2, kind)
            last = self.pick[kind, last, k]
            x = x.gather(1, self.perm[last])
            d = d + 1
            q = q + ((q > 0) | ((last >= 18) & (last % 3 != 1)))
            w = w + ((w > 0) | (last >= 18))
            out.append((x, d, q, w, self.inv[last]))
        return tuple(torch.cat(t) for t in zip(*out))


def replay(cube, paths, device):
    if (
        paths.ndim != 2
        or paths.dtype != np.uint8
        or paths.max() > 36
        or np.any((paths[:, :-1] == 36) & (paths[:, 1:] != 36))
    ):
        raise ValueError("invalid native training examples")
    moves = torch.tensor(paths, dtype=torch.long, device=device)
    inv = torch.tensor(
        np.vstack([cube.perm[INVERSE], np.arange(150)]), device=device, dtype=torch.long
    )
    x = torch.tensor(HOME, device=device).expand(len(paths), -1)
    d = torch.zeros(len(paths), device=device, dtype=torch.long)
    w = torch.zeros_like(d)
    q = torch.zeros_like(d)
    out = []
    for m in moves.flip(1).unbind(1):
        x = x.gather(1, inv[m])
        d = d + (m < 36)
        wide = (m >= 18) & (m < 36)
        w = w + ((w > 0) | wide)
        q = q + ((q > 0) | (wide & (m % 3 != 1)))
        out.append((x, d, q, w, m))
    all_rows = tuple(torch.cat(t) for t in zip(*out))
    return tuple(t[all_rows[-1] < 36] for t in all_rows)


def objective(result, labels):
    d, q, w, logits = result
    diffs = [
        F.smooth_l1_loss(a, b.float(), beta=2.0)
        for a, b in zip((d, q, w), labels[:3], strict=True)
    ]
    return (
        F.cross_entropy(logits, labels[3])
        + 0.16 * diffs[0]
        + 0.12 * diffs[1]
        + 0.12 * diffs[2]
    )


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA")
    begin = time.monotonic()
    torch.manual_seed(924852)
    cube = Five("geometry.json")
    model = Net5(cube).cuda().train()
    walks = Walk(cube, "cuda")
    bank = (
        replay(cube, np.load(args.native, allow_pickle=False), "cuda")
        if args.native
        else None
    )
    b = 6144
    portion = b // 16 if bank else 0
    data = [torch.empty((b, 150), device="cuda", dtype=torch.uint8)]
    data.extend(torch.empty(b, device="cuda", dtype=torch.long) for _ in range(4))
    lr = torch.tensor(0.0004, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, capturable=True)
    stats = torch.zeros(2, device="cuda")
    stream = torch.Generator(device="cuda").manual_seed(941305)

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            result = model(data[0])
            loss = objective(result, data[1:])
        loss.backward()
        opt.step()
        stats[0] = loss.detach()
        stats[1] = (result[-1].detach().argmax(1) == data[-1]).float().mean()

    graph = torch.cuda.CUDAGraph()
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "parameters": sum(p.numel() for p in model.parameters()),
                "replay": 0 if bank is None else len(bank[0]),
                "steps": args.steps,
                "batch": b,
            }
        ),
        flush=True,
    )
    for step in range(1, args.steps + 1):
        off = (step - 1) % 20
        if not off:
            samples = walks.draw(b // 3, stream)
            order = torch.randperm(20 * b, device="cuda", generator=stream).view(20, b)
        active = order[off, : b - portion]
        for dst, source in zip(data, samples, strict=True):
            dst[: b - portion].copy_(source[active])
        if bank is not None:
            pick = torch.randint(len(bank[0]), (portion,), device="cuda")
            for dst, src in zip(data, bank, strict=True):
                dst[-portion:].copy_(src[pick])
        lr.fill_(
            0.0012
            * min(1.0, step / 500)
            * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        )
        if step <= 10:
            update()
        else:
            if step == 11:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if step % 2048 == 0 or step == args.steps:
            loss, acc = stats.tolist()
            if not math.isfinite(loss):
                raise FloatingPointError("training diverged")
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": loss,
                        "batch_acc": acc,
                        "seconds": time.monotonic() - begin,
                    }
                ),
                flush=True,
            )
            model.export(Path("model.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    if args.steps <= 0 or not torch.cuda.is_available():
        raise SystemExit("use CUDA with a positive update count")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
