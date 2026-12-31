"""CUDA-only training experiment. Compare shared and independent attention blocks on identical 4x4 positions."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        n, tokens, width = x.shape
        qkv = self.qkv(self.norm(x)).reshape(n, tokens, 3, width // 32, 32)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        update = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(update.transpose(1, 2).reshape(n, tokens, width))
        return x + self.ff(x)


class Guide(nn.Module):
    """Three centre partitions, twelve edges with two wing partners each, and a summary token."""

    offset: torch.Tensor

    def __init__(self, width=128, passes=4, tied=True):
        super().__init__()
        if width < 32 or width % 32 or passes < 1:
            raise ValueError("invalid width or depth")
        self.passes = passes
        self.tied = tied
        offset = torch.cat((torch.arange(3) * 256, 768 + torch.arange(24) * 24))
        self.register_buffer("offset", offset, persistent=False)
        self.embed = nn.Embedding(768 + 24 * 24, width)
        self.summary = nn.Parameter(torch.randn(1, 1, width))
        self.head = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 16),
            nn.Flatten(),
            nn.Linear(16 * 16, 128),
            nn.GELU(),
            nn.Linear(128, 22),
        )
        self.blocks = nn.ModuleList(Block(width) for _ in range(1 if tied else passes))

    def forward(self, x, passes=None):
        count = self.passes if passes is None else passes
        if count < 1 or (not self.tied and count > self.passes):
            raise ValueError("invalid unroll count")
        y = self.embed(x.long() + self.offset)
        edges = (y[:, 3:15] + y[:, 15:]) * (2**-0.5)
        h = torch.cat([self.summary.expand(len(y), -1, -1), y[:, :3], edges], dim=1)
        for i in range(count):
            h = self.blocks[0 if self.tied else i](h)
        z = self.head(h).float()
        return z[:, :21], z[:, 21] + 8.0


def loss(outputs, d, masks):
    logits, length = outputs
    target = masks.float() / masks.sum(1, keepdim=True)
    return F.cross_entropy(logits, target) + 0.35 * F.smooth_l1_loss(length, d.float())


@torch.inference_mode()
def metrics(model, data, passes=None):
    x, d, mask = data
    logits, length = model(x, passes)
    score = mask.gather(1, logits.argsort(1, descending=True))
    hit = score[:, 0].float().mean()
    top3 = score[:, :3].any(1).float().mean()
    values = {
        "first": hit,
        "top3": top3,
        "mae": (length - d).abs().mean(),
        "nll": F.cross_entropy(logits, mask.float() / mask.sum(1, keepdim=True)),
    }
    result = {k: float(v) for k, v in values.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("invalid evaluation")
    return result


def read(file, device):
    banks = []
    with np.load(file, allow_pickle=False) as data:
        actions = data["actions"].astype(np.int64)
        if not np.array_equal(actions, [*range(18), 19, 22, 25]):
            raise ValueError("unexpected move vocabulary")
        for group in ("real", "near", "test"):
            x, d, m = (data[f"{group}_{k}"] for k in ("x", "d", "m"))
            if (
                x.dtype != np.uint8
                or x.shape != (len(d), 27)
                or m.shape != d.shape
                or not len(x)
                or x[:, 3:].max() >= 24
            ):
                raise ValueError("invalid records")
            mask = (m[:, None] & (1 << actions)) != 0
            if (mask.sum(1) == 0).any() or d.min() <= 0:
                raise ValueError("missing target")
            banks.append(tuple(torch.as_tensor(a, device=device) for a in (x, d, mask)))
    return banks


def train(args, banks, name, passes, tied):
    real, near, test = banks
    torch.manual_seed(args.seed)
    model = Guide(args.width, passes, tied).cuda()
    # Initial embeddings, head and first block have the same weights across arms.
    # A separate generator gives each arm precisely the same rows in the same order.
    rng = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    rate = torch.tensor(0.0, device="cuda")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=rate, fused=True, capturable=True
    )
    live = [torch.empty_like(col[: args.batch]) for col in real]
    if min(len(real[0]), len(near[0])) < args.batch:
        raise ValueError("batch too large for bank")
    graph = torch.cuda.CUDAGraph()

    def update():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            objective = loss(model(live[0]), live[1], live[2])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    start = time.monotonic()
    size = sum(p.numel() for p in model.parameters())
    for step in range(1, args.steps + 1):
        half = args.batch // 2
        a = torch.randint(len(real[0]), (half,), device="cuda", generator=rng)
        b = torch.randint(len(near[0]), (half,), device="cuda", generator=rng)
        for buf, real_col, near_col in zip(live, real, near, strict=True):
            buf[:half].copy_(real_col[a])
            buf[half:].copy_(near_col[b])
        rate.fill_(
            0.0007
            * min(1.0, step / 144)
            * (0.55 + 0.45 * math.cos(math.pi * step / args.steps))
        )
        if step <= 8:
            update()
        else:
            if step == 9:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if step in (args.steps // 4, args.steps // 2, args.steps) or step % 2048 == 0:
            val = metrics(model, test)
            row = {
                "arm": name,
                "step": step,
                "parameters": size,
                "presentations": step * args.batch,
                "seconds": round(time.monotonic() - start, 3),
                **val,
            }
            print(json.dumps(row), flush=True)
            with (args.out / "trace.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
    results = [
        {
            "arm": name,
            "passes": k,
            "parameters": size,
            "trained_passes": passes,
            "tied": tied,
            "seed": args.seed,
            "width": args.width,
            "steps": args.steps,
            "batch": args.batch,
            **metrics(model, test, k),
        }
        for k in ((1, 2, 4) if tied and passes == 4 else (passes,))
    ]
    np.savez(
        args.out / f"{name}.npz",
        **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("bank.npz"))
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--steps", type=int, default=6144)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=173109)
    args = p.parse_args()
    if args.steps < 16 or args.batch < 2 or args.batch % 2:
        p.error("need at least 16 steps and an even batch size")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("training needs a CUDA GPU with BF16")
    args.out.mkdir(exist_ok=True, parents=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        banks = read(args.data, "cuda")
        with (args.out / "answers.jsonl").open("w") as f:
            for name, passes, tied in (
                ("one", 1, True),
                ("loop2", 2, True),
                ("loop4", 4, True),
                ("independent4", 4, False),
            ):
                for row in train(args, banks, name, passes, tied):
                    print(json.dumps(row), file=f, flush=True)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
