"""Adapt the opening guide to move 18 of an intended 37-turn solution."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from cube import Cube
from opening import Opening, Stream, objective


class Deferred(Stream):
    """Sample a 27-turn route to a position with an outer-only finish.

    Generate from the solved end. The invariant features of Opening ignore
    all outer moves made at that end, so the ten-turn outer part is implicit.
    Of the remaining nine moves after the cut, the last is a wide half turn.
    Up to three of the other eight are wide quarters. The first 18 moves
    are unrestricted. Length labels are witness costs, not optimal distances.
    """

    def __init__(self, cube, device):
        super().__init__(cube, device, None)

    def draw_prefixes(self, n, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        draws = torch.randint(self.period, (27, n), generator=gen, device=self.device)
        priority = torch.rand((8, n), generator=gen, device=self.device)
        number = torch.arange(n, device=self.device) % 4
        quarter = priority.argsort(0).argsort(0) < number[None]
        kinds = torch.cat((torch.ones_like(number[None]), 2 * quarter.long()))
        x = self.solved.expand(n, -1)
        last = torch.full((n,), 27, device=self.device)
        p = torch.zeros_like(last)
        rows = []
        for i, pick in enumerate(draws.unbind()):
            if i < 9:
                last = self.choices[kinds[i], last, pick]
            else:
                last = self.next[last, pick]
            x = x.gather(1, self.perm[last])
            p = p ^ self.q[last]
            # The first head learns the distance to the chosen cut, even if
            # the last quarter turn occurs much later than this point.
            cut = torch.full_like(last, max(0, i + 1 - 9))
            width = torch.full_like(last, i + 1)
            rows.append((x, p, cut, width, self.inverse[last]))
        return tuple(torch.cat(t) for t in zip(*rows, strict=True))


@torch.inference_mode()
def measure(model, batch):
    x, p, d, w, m = batch
    q, v, l = model(x, p)
    return {
        "cut_error": (q - d).abs().mean().item(),
        "wide_error": (v - w).abs().mean().item(),
        "accuracy": (l.argmax(1) == m).float().mean().item(),
    }


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("adaptation requires CUDA")
    torch.manual_seed(args.seed)
    cube = Cube(args.geometry)
    source = Deferred(cube, "cuda")
    net = Opening.load(args.initial, "cuda")
    rate = torch.tensor(args.rate, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, fused=True, capturable=True)
    b = args.batch
    live = [torch.empty(b, 96, dtype=torch.uint8, device="cuda")] + [
        torch.empty(b, dtype=torch.long, device="cuda") for _ in range(4)
    ]
    amp = torch.cuda.is_bf16_supported()

    def update():
        opt.zero_grad(set_to_none=True)
        x, p, q, w, m = live
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            loss = objective(net(x, p), q, w, m, m)
        loss.backward()
        opt.step()

    valid = source.draw_prefixes(512, args.seed - 1)
    start = time.monotonic()

    def log(step):
        row = measure(net.eval(), valid)
        if not all(math.isfinite(x) for x in row.values()):
            raise FloatingPointError("invalid validation result")
        row.update(
            steps=step, examples=step * b, seconds=round(time.monotonic() - start, 3)
        )
        print(json.dumps(row), flush=True)
        net.train()

    print("deferred", torch.cuda.get_device_name(), vars(args), flush=True)
    log(0)
    graph = torch.cuda.CUDAGraph()
    chunk = 9
    for step in range(1, args.steps + 1):
        offset = (step - 1) % chunk
        if not offset:
            data = source.draw_prefixes(math.ceil(b * chunk / 27), args.seed + step)
            order = torch.randperm(len(data[0]), device="cuda")
        sel = order[offset * b : (offset + 1) * b]
        for batch, items in zip(live, data, strict=True):
            batch.copy_(items[sel])
        rate.fill_(
            args.rate
            * min(1.0, step / 128)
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
            log(step)
            net.export(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--initial", type=Path, default=Path("full.npz"))
    parser.add_argument("--out", type=Path, default=Path("deferred.npz"))
    parser.add_argument("--steps", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--rate", type=float, default=0.00045)
    parser.add_argument("--seed", type=int, default=840027)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 2 or not 0 < args.rate < 1:
        parser.error("invalid training settings")
    if not torch.cuda.is_available():
        parser.error("training is CUDA only")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
