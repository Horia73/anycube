"""Train subgoal estimators from reverse walks only. Requires CUDA to fit."""

import argparse
import json
import math
import time

import numpy as np
import torch
from five import HOME, INVERSE, LEGAL, Five
from five_stages import ACTIONS, STEPS, WIDE_Q, B, E, G, H, Stage
from torch.nn import functional as F


class Samples:
    def __init__(self, cube, key, device):
        self.home = torch.tensor(HOME, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        self.odd = torch.tensor(WIDE_Q, dtype=torch.long, device=device)
        self.key = key
        self.length = 21 if key == "z" else STEPS[key]
        actions = np.arange(18) if key == "z" else np.array(ACTIONS[key])
        smaller = {
            "a": B + [3, 4, 5, 12, 13, 14],
            "b": H,
            "c": G,
            "p": E,
            "e": list(range(18)),
            "z": [],
        }[key]
        exits = np.setdiff1d(actions, smaller)
        self.first = torch.tensor(exits, device=device)
        self.table = torch.tensor(
            np.stack([np.resize(actions[col[actions]], 720) for col in LEGAL[:36].T]),
            device=device,
        )
        self.background = torch.tensor(
            {"c": G, "p": E}.get(key, []), device=device, dtype=torch.long
        )

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        if len(self.background):
            for m in self.background[rand(len(self.background), 36)]:
                x = x.gather(1, self.moves[m])
        last = self.first[rand(len(self.first), 1)[0]]
        parity = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = self.table[last, k]
            x = x.gather(1, self.moves[last])
            parity = parity ^ self.odd[last]
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def train(cube, key, args, archive):
    torch.manual_seed(9431 + ord(key))
    width = 768 if key in "pez" else 512
    net = Stage(cube, key, width, 4 if key == "z" else 3).cuda().train()
    source = Samples(cube, key, "cuda")
    optimize(net, source, key, args, archive, 150)


def optimize(net, source, key, args, archive, stickers, snapshot=None):
    start = time.monotonic()
    gen = torch.Generator(device="cuda").manual_seed(751925 + ord(key))
    b = args.batch
    live = [torch.empty((b, stickers), device="cuda", dtype=torch.uint8)]
    live.extend(torch.empty(b, device="cuda", dtype=torch.long) for _ in range(3))
    rate = torch.tensor(0.001, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, fused=True, capturable=True)
    stats = torch.zeros(3, device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            val, logits = net(*live[:2])
            loss = F.cross_entropy(logits, live[2]) + 0.35 * F.smooth_l1_loss(
                val, live[3].float()
            )
        loss.backward()
        opt.step()
        stats[0] = loss.detach()
        stats[1] = (logits.detach().argmax(1) == live[2]).float().mean()
        stats[2] = (val.detach() - live[3]).abs().mean()

    graph = torch.cuda.CUDAGraph()
    span = source.length
    print(key, "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    for i in range(args.steps):
        if i % span == 0:
            samples = source.draw(b, gen)
            order = torch.randperm(span * b, generator=gen, device="cuda").view(span, b)
        index = order[i % span]
        for dst, src in zip(live, samples, strict=True):
            dst.copy_(src[index])
        rate.fill_(
            0.0015
            * min(1.0, (i + 1) / 300)
            * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
        )
        if i < 10:
            update()
        else:
            if i == 10:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if (i + 1) % 4096 == 0 or i + 1 == args.steps:
            loss, acc, err = stats.tolist()
            if not math.isfinite(loss):
                raise FloatingPointError("training diverged")
            print(
                json.dumps(
                    {
                        "stage": key,
                        "step": i + 1,
                        "seconds": time.monotonic() - start,
                        "loss": loss,
                        "acc": acc,
                        "mae": err,
                    }
                ),
                flush=True,
            )
            if snapshot is not None and i + 1 < args.steps:
                snapshot(net, i + 1)
    net.export(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--stages", default="abcpe")
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in args.stages:
            train(cube, k, args, archive)
            np.savez("stages.npz", **archive)


if __name__ == "__main__":
    main()
