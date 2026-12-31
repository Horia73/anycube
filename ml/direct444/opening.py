"""An opening specialist trained on verified solutions and resampled prefixes."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, Cube
from cuda444.g2geom import CT
from finish import WINGS
from learn import Block, Walks
from pair_model import PairNet
from torch import Tensor, nn
from torch.nn import functional as F


class Opening(nn.Module):
    """The opening is invariant to corner identities and names of wing pairs."""

    read: Tensor
    ids: Tensor
    pairs: Tensor

    def __init__(self, width=768, blocks=4):
        super().__init__()
        self.width = width
        self.blocks = blocks
        self.register_buffer(
            "read", torch.tensor(np.r_[CT, WINGS.T.ravel()]), persistent=False
        )
        wing = np.full(36, 255, np.uint8)
        colors = SOLVED[WINGS]
        wing[6 * colors[:, 0] + colors[:, 1]] = np.arange(24) % 12
        self.register_buffer("ids", torch.tensor(wing), persistent=False)
        i, j = np.triu_indices(24, 1)
        self.register_buffer(
            "pairs",
            torch.tensor(np.array([np.r_[v, v + 24, v + 48] for v in (i, j)])),
            persistent=False,
        )
        self.body = nn.Sequential(
            nn.Linear(832, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Block(width) for _ in range(blocks)),
            nn.Linear(width, 29),
        )

    def features(self, x, parity):
        c, a, b = x.index_select(1, self.read).chunk(3, dim=1)
        wing = self.ids[(a * 6 + b).long()]
        labels = torch.cat((c % 3, c, wing), dim=1)
        i, j = self.pairs
        same = labels.index_select(1, i) == labels.index_select(1, j)
        return torch.cat((same, parity.bool()[:, None].expand(-1, 4)), dim=1)

    def forward(self, x, parity):
        out = self.body(self.features(x, parity).to(self.body[0].weight.dtype)).float()
        return out[:, 0] * 5 + 6, out[:, 1] * 8 + 14, out[:, 2:]

    def export(self, path):
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                width=self.width,
                blocks=self.blocks,
                **{k: v.cpu().numpy() for k, v in self.state_dict().items()},
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path, device):
        with np.load(path, allow_pickle=False) as arrays:
            width, blocks = int(arrays["width"]), int(arrays["blocks"])
            if not (1 <= width <= 4096 and 0 <= blocks <= 16):
                raise ValueError("invalid opening network size")
            model = cls(width, blocks)
            model.load_state_dict(
                {k: torch.from_numpy(arrays[k]) for k in model.state_dict()}
            )
        return model.eval().to(device)


class Bank:
    """Lengths count steps through the last wide quarter and the last wide turn."""

    def __init__(self, cube, paths, device):
        if (
            paths.ndim != 2
            or paths.dtype != np.uint8
            or not len(paths)
            or paths.max() > 27
        ):
            raise ValueError("expected an array of padded paths")
        if ((paths[:, :-1] == 27) & (paths[:, 1:] != 27)).any():
            raise ValueError("move after padding")
        n = len(paths)
        m = torch.tensor(paths, dtype=torch.long, device=device)
        wide = (m >= 18) & (m < 27)
        quarter = wide & (m % 3 != 1)
        index = torch.arange(1, m.shape[1] + 1, device=device)
        q = (quarter * index).amax(1)
        w = (wide * index).amax(1)
        perm = torch.tensor(
            np.vstack([cube.perm[INVERSE], np.arange(96)]),
            device=device,
            dtype=torch.long,
        )
        x = torch.tensor(SOLVED, device=device).expand(n, 96)
        self.ends = torch.zeros_like(x)
        states = []
        parity = []
        p = torch.zeros_like(q)
        for pos in reversed(range(m.shape[1])):
            self.ends = torch.where((q == pos + 1)[:, None], x, self.ends)
            p = p ^ quarter[:, pos].long()
            x = x.gather(1, perm[m[:, pos]])
            states.append(x)
            parity.append(p)
        self.root = x
        use = (q > 0) & (w > q)
        if not use.any():
            raise ValueError("no path has a separate half-turn suffix")
        self.tail = (w - q)[use]
        self.ends = self.ends[use]
        r, t = torch.where((index[None, :] <= q[:, None]) & use[:, None])
        self.x = torch.stack(states[::-1], dim=1)[r, t]
        self.p = torch.stack(parity[::-1], dim=1)[r, t]
        self.dq = q[r] - t
        self.dw = w[r] - t
        self.move = m[r, t]
        self.row = r
        self.step = t
        self.bad = self.move.clone()

    @torch.inference_mode()
    def mine(self, old):
        """Keep disagreements with the old network, with no claim of optimality."""
        bad = []
        goal = torch.tensor(SOLVED, device=self.x.device)
        for x in self.x.split(8192):
            bad.append(old(x, goal.expand(len(x), -1))[1].argmax(1))
        self.bad = torch.cat(bad)
        return (self.bad != self.move).nonzero().flatten()

    def examples(self, k):
        return tuple(
            v[k] for v in (self.x, self.p, self.dq, self.dw, self.move, self.bad)
        )


class Stream(Walks):
    """Run the inverse of a hybrid solution with interchangeable prefixes."""

    def __init__(self, cube, device, bank):
        super().__init__(cube, device)
        self.bank = bank
        rev = np.vstack((ALLOWED[:27].T, ALLOWED[-1]))
        m = np.arange(27)
        masks = [
            (m < 18) | (m % 3 == 1),
            (m >= 18) & (m % 3 == 1),
            (m >= 18) & (m % 3 != 1),
        ]
        self.choices = torch.tensor(
            np.stack(
                [
                    [np.resize(np.flatnonzero(a & mask), 1512) for a in rev]
                    for mask in masks
                ]
            ),
            device=device,
        )
        self.q = torch.tensor((m >= 18) & (m % 3 != 1), device=device, dtype=torch.long)

    def draw_prefixes(self, n, seed):
        gen = torch.Generator(device=self.device).manual_seed(seed)
        rand = torch.randint(1512, (28, n), generator=gen, device=self.device)
        # Twelve turns back from a reduction. The embedding is unchanged
        # by any legal outer finish on the far side of that reduction.
        x = self.solved.expand(n, -1)
        last = torch.full((n,), 27, device=self.device)
        p = torch.zeros_like(last)
        examples = []
        tail = torch.full_like(last, 12)
        for i, pick in enumerate(rand.unbind()):
            if i == 12 and self.bank is not None:
                # Half of the openings use a real solved suffix. The other
                # half continue the generated route through the middle.
                idx = torch.arange(n, device=self.device)
                take = torch.randint(
                    len(self.bank.ends), (n,), generator=gen, device=self.device
                )
                x = torch.where((idx % 2 == 0)[:, None], self.bank.ends[take], x)
                tail = torch.where(idx % 2 == 0, self.bank.tail[take], tail)
                last = torch.where(idx % 2 == 0, 27, last)
            if i < 13:
                kind = 1 if i == 0 else 2 if i == 12 else 0
                last = self.choices[kind, last, pick]
            else:
                last = self.next[last, pick]
            x = x.gather(1, self.perm[last])
            p = p ^ self.q[last]
            dq = torch.full_like(last, max(0, i - 11))
            dw = tail + i - 11
            move = self.inverse[last]
            examples.append((x, p, dq, dw, move, move))
        return tuple(torch.cat(v) for v in zip(*examples))


def objective(result, dq, dw, move, bad):
    q, w, logits = result
    regression = ((q - dq) / 5).square().mean() + 0.45 * ((w - dw) / 8).square().mean()
    margin = logits.gather(1, bad[:, None]) - logits.gather(1, move[:, None])
    # A preference for the verified move over the old top prediction.
    # Other examples have identical indices and zero ranking gradient.
    preference = (F.softplus(margin.squeeze(1)) * (bad != move)).mean()
    return regression + 0.32 * F.cross_entropy(logits, move) + 0.25 * preference


@torch.inference_mode()
def measure(model, bank):
    q, w, l = model(bank.x, bank.p)
    picked = l.argmax(1) == bank.move
    hard = bank.bad != bank.move
    stats = {
        "first": picked.float().mean().item(),
        "mae_q": (q - bank.dq).abs().mean().item(),
        "mae_w": (w - bank.dw).abs().mean().item(),
        "recovered": int((hard & picked).sum()),
    }
    for lo, hi in ((0, 3), (3, 6), (6, 10), (10, 15)):
        mask = (bank.step >= lo) & (bank.step < hi)
        if mask.any():
            stats["top_" + str(lo)] = int(picked[mask].sum())
    return stats


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    start = time.monotonic()
    torch.manual_seed(args.seed)
    cube = Cube(args.geometry)
    valid = Bank(cube, np.load(args.valid, allow_pickle=False), "cuda")
    bank = (
        None
        if args.synthetic
        else Bank(cube, np.load(args.train, allow_pickle=False), "cuda")
    )
    old = PairNet.load(cube, args.teacher, "cuda")
    hard = bank.mine(old) if bank is not None else []
    valid.mine(old)
    if bank is not None and not len(hard):
        raise ValueError("no mismatched moves for replay")
    del old
    source = Stream(cube, "cuda", bank)
    net = Opening(args.width, args.blocks).cuda()
    rate = torch.tensor(0.001, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, fused=True, capturable=True)
    b = args.batch
    live = [torch.empty(b, 96, dtype=torch.uint8, device="cuda")] + [
        torch.empty(b, dtype=torch.long, device="cuda") for _ in range(5)
    ]
    amp = torch.cuda.is_bf16_supported()

    def update():
        opt.zero_grad(set_to_none=True)
        x, p, q, w, m, bad = live
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            loss = objective(net(x, p), q, w, m, bad)
        loss.backward()
        opt.step()

    graph = torch.cuda.CUDAGraph()
    replay = b // 32 if bank is not None else 0
    chunk = 14
    size = math.ceil(chunk * (b - replay) / 28)
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "parameters": sum(v.numel() for v in net.parameters()),
                "replay": len(bank.x) if bank is not None else 0,
                "synthetic": args.synthetic,
                "disagreements": len(hard),
                "valid_moves": len(valid.x),
                "valid_disagreements": int((valid.move != valid.bad).sum()),
                "seed": args.seed,
                "batch": b,
                "steps": args.steps,
                "replay_per_step": replay,
            }
        ),
        flush=True,
    )
    for step in range(1, args.steps + 1):
        offset = (step - 1) % chunk
        if not offset:
            features = source.draw_prefixes(size, args.seed + step)
            order = torch.randperm(len(features[0]), device="cuda")
        sel = order[offset * (b - replay) : (offset + 1) * (b - replay)]
        if bank is not None:
            examples = bank.examples(
                hard[torch.randint(len(hard), (replay,), device="cuda")]
            )
            for batch, extra in zip(live, examples):
                batch[:replay].copy_(extra)
        for batch, items in zip(live, features):
            batch[replay:].copy_(items[sel])
        rate.fill_(
            0.0016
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
        stop = time.monotonic() - start >= args.seconds or step == args.stop
        if step % args.every == 0 or step == args.steps or stop:
            row = measure(net.eval(), valid)
            if not all(math.isfinite(x) for x in row.values()):
                raise FloatingPointError("invalid validation result")
            row.update(
                step=step, seconds=round(time.monotonic() - start, 3), examples=step * b
            )
            print(json.dumps(row), flush=True)
            net.export(args.out)
            if args.snapshot and step == 32768:
                net.export(args.snapshot)
            net.train()
            if stop:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry.json", "train.npy", "valid.npy", "teacher.npz", "out.npz"):
        parser.add_argument("--" + name.split(".")[0], type=Path, default=Path(name))
    for k, v in {
        "width": 768,
        "blocks": 4,
        "batch": 8192,
        "steps": 65536,
        "seconds": 540,
        "every": 4096,
        "seed": 713629,
    }.items():
        parser.add_argument("--" + k, type=int, default=v)
    parser.add_argument(
        "--stop",
        type=int,
        default=0,
        help="stop early with the original learning rate schedule",
    )
    parser.add_argument(
        "--snapshot", type=Path, help="also save the fixed 32,768-step model"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="disable both real suffixes and replay"
    )
    args = parser.parse_args()
    if (
        min(args.width, args.every, args.batch // 32, args.steps, args.seconds) < 1
        or args.blocks < 0
    ):
        parser.error("invalid training configuration")
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
