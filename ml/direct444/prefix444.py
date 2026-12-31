"""Adapt the 4x4 opening to matched legal continuations with 0..3 late quarters."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, Cube
from opening import Opening


class Families:
    """Only independent synthetic trajectories. No panel or solution file is read.

    Draw one reverse word for a 17..20-turn finish and 18 opening moves.
    At three random wide half turns within the finish, change just the
    power to construct four quota classes. Faces and widths are common.
    All four take exactly the same 18 legal forward decisions to reach
    a finish of the same witnessed length. These are upper bounds.
    """

    span = 24
    length = 38

    def __init__(self, cube, device):
        self.device = device
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.home = torch.tensor(SOLVED, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        rows = np.vstack((ALLOWED[:27].T, ALLOWED[-1]))
        m = np.arange(27)
        masks = [m < 18, (m >= 18) & (m % 3 == 1), (m < 18) | (m % 3 == 1), m < 27]
        self.pool = torch.tensor(
            np.stack(
                [
                    [np.resize(np.flatnonzero(row & mask), 7560) for row in rows]
                    for mask in masks
                ]
            ),
            device=device,
        )

    def words(self, n, seed):
        """Return moves from solved, suffix lengths and outer-only lengths."""
        dev = self.device
        rng = torch.Generator(device=dev).manual_seed(seed)

        def rand(high, *size):
            return torch.randint(high, size, generator=rng, device=dev)

        t = torch.arange(self.length, device=dev)[:, None]
        horizon = 17 + rand(4, n)
        outer = torch.minimum(7 + rand(8, n), horizon - 6)
        priority = torch.rand((self.length, n), generator=rng, device=dev)
        priority.masked_fill_((t <= outer) | (t >= horizon), 2)
        rank = priority.argsort(0).argsort(0)
        # One initial half turn fixes the distance to the final wide turn.
        # Three more distinct wide turns can change angle independently.
        kind = torch.where(t < outer, 0, torch.where((t == outer) | (rank < 3), 1, 2))
        kind = torch.where(t >= horizon, 3, kind)
        last = torch.full((n,), 27, dtype=torch.long, device=dev)
        path = []
        for k, r in zip(kind, rand(7560, self.length, n), strict=True):
            last = self.pool[k, last, r]
            path.append(last)
        change = rank[:, :, None] < torch.arange(4, device=dev)
        turn = 2 * rand(2, self.length, n, 1) - 1
        return torch.stack(path)[:, :, None] + change * turn, horizon, outer

    def draw(self, n, seed):
        m, horizon, outer = self.words(n, seed)
        dev = self.device
        x = self.home.expand(4 * n, -1)
        states = []
        for step in m.flatten(1):
            x = x.gather(1, self.moves[step])
            states.append(x.view(n, 4, 96))
        quarter = (m >= 18) & (m % 3 != 1)
        parity = quarter.long().cumsum(0) % 2
        # Include the handoff and five moves beyond it. The principal
        # target is steps to this chosen short finish, *not* how long
        # one would need to eliminate every remaining wide quarter.
        offset = torch.arange(-5, 19, device=dev)[:, None]
        age = horizon + offset
        col = torch.arange(n, device=dev)
        k = age - 1, col
        return (
            torch.stack(states)[k].flatten(0, 1),
            parity[k].flatten(0, 1),
            offset.clamp_min(0).expand(-1, n).flatten(),
            (age - outer).flatten(),
            self.inv[m[k]].flatten(0, 1),
        )


def objective(output, frozen, q, w, m, anchor, paired):
    """Match witnessed actions and costs while retaining the old prior."""
    qhat, what, logits = output
    oq, ow, policy = frozen
    labels = q.repeat_interleave(4)
    d = labels.float()
    target = w.repeat_interleave(4).float()
    cost = ((qhat - d) / 5).square() + 0.45 * ((what - target) / 8).square()
    logp = logits.log_softmax(1)
    action = -logp.gather(1, m.reshape(-1, 1)).squeeze(1)
    soft = -(policy.softmax(1) * logp).sum(1)
    trust = ((qhat - oq) / 5).square() + 0.45 * ((what - ow) / 8).square() + 0.32 * soft
    # The opening policy has a common witness for every sibling. Balance
    # the value used by MiddleGuide before it starts mixing checkpoints.
    score = (0.65 * qhat + 0.35 * what).view(-1, 4)
    spread = ((score - score.mean(1, keepdim=True)) / 5).square()
    return (
        (1 - anchor) * (cost + 0.32 * action) + anchor * trust
    ).mean() + paired * spread.mean()


@torch.inference_mode()
def measure(model, valid):
    x, p, d, w, m = valid
    qhat, what, logits = model(x.flatten(0, 1), p.flatten())
    picked = logits.argmax(1).view(-1, 4) == m
    score = (0.65 * qhat + 0.35 * what).view(-1, 4)
    return {
        "opening_hits_by_quota": picked[d > 0].float().mean(0).tolist(),
        "final_six_hits_by_quota": picked[d == 0].float().mean(0).tolist(),
        "q_mae": float((qhat.view(-1, 4) - d[:, None]).abs().mean()),
        "w_mae": float((what.view(-1, 4) - w[:, None]).abs().mean()),
        "handoff_value_by_quota": score[d == 0].mean(0).tolist(),
    }


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit("fine-tuning requires CUDA")
    begin = time.monotonic()
    torch.manual_seed(args.seed)
    source = Families(Cube(args.geometry), "cuda")
    original = Opening.load(args.initial, "cuda").requires_grad_(False)
    model = Opening.load(args.initial, "cuda").train()
    batch = args.batch
    groups = batch // 4
    valid = source.draw(256, args.seed + 10_000_000)

    def report(step, loss):
        metrics = measure(model.eval(), valid)
        print(
            json.dumps(
                dict(
                    step=step,
                    seconds=round(time.monotonic() - begin, 3),
                    examples=batch * step,
                    loss=loss,
                    **metrics,
                ),
                allow_nan=False,
            ),
            flush=True,
        )
        if step:
            model.export(args.out)
        model.train()

    report(0, None)
    rate = torch.tensor(args.peak, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=rate, fused=True, capturable=True)
    live = [
        torch.empty((groups, *v.shape[1:]), dtype=v.dtype, device="cuda") for v in valid
    ]
    amp = torch.cuda.is_bf16_supported()
    last = torch.zeros((), device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        states, parity, d, w, m = live
        x, p = states.flatten(0, 1), parity.flatten()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            frozen = original(x, p)
            loss = objective(model(x, p), frozen, d, w, m, args.anchor, args.paired)
        loss.backward()
        opt.step()
        last.copy_(loss.detach())

    graph = torch.cuda.CUDAGraph()
    for step in range(1, args.steps + 1):
        offset = (step - 1) % source.span
        if not offset:
            chunk = source.draw(groups, args.seed + step)
            order = torch.randperm(groups * source.span, device="cuda").view(
                source.span, groups
            )
        for dst, src in zip(live, chunk, strict=True):
            dst.copy_(src[order[offset]])
        rate.fill_(
            args.peak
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
        stop = time.monotonic() - begin >= args.seconds
        if stop or step == args.steps or step % args.every == 0:
            report(step, float(last))
            if stop:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=Path("full.npz"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("new.npz"))
    parser.add_argument("--peak", type=float, default=0.00016)
    parser.add_argument("--anchor", type=float, default=0.27)
    parser.add_argument("--paired", type=float, default=0.25)
    for k, v in {
        "batch": 8192,
        "steps": 12288,
        "seconds": 360,
        "every": 2048,
        "seed": 835107,
    }.items():
        parser.add_argument("--" + k, type=int, default=v)
    args = parser.parse_args()
    if (
        args.batch % 4
        or min(args.batch, args.steps, args.every, args.seconds) < 1
        or not 0 < args.peak <= 0.005
        or not 0 <= args.anchor < 1
        or not 0 <= args.paired <= 3
        or args.initial.resolve() == args.out.resolve()
    ):
        parser.error("check output path, batch multiple of four and training budget")
    if not torch.cuda.is_available():
        parser.error("use CUDA")
    print(torch.cuda.get_device_name(), vars(args), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
