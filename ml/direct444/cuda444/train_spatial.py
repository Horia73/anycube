"""Learn a likelihood correction for the locations of the 12 matched wing pairs."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from torch import nn
from torch.nn import functional as F

from cuda444.g2geom import G2
from cuda444.spatial import (
    COARSE,
    CUTS,
    N_PAIRS,
    N_SHAPES,
    bits,
    geometry,
    quantize,
    scores,
    shape_index,
    teacher,
    thresholds,
)
from cuda444.train_rank import predecessors, probabilities


def scramble_slots(q, order, flips):
    """Permute edge slots together with their partners, with optional swaps."""
    first = order + 12 * flips
    second = order + 12 * (1 - flips)
    return torch.cat((first, second), 1).gather(1, q.long())


class Examples:
    def __init__(self, cube):
        import cupy as cp

        from cuda444.stage import pieces, run

        self.cp = cp
        self.run = run
        root = Path(__file__).parent
        text = "\n".join(
            (root / f).read_text()
            for f in ("twin.cu", "train_rank.cu", "train_spatial.cu")
        )
        self.mod = cp.RawModule(code=text, options=("--std=c++17",))
        self.inputs = (
            cp.asarray(probabilities()),
            cp.asarray(pieces(cube)[1][G2], dtype=cp.uint8),
            cp.asarray(predecessors(cube), dtype=cp.uint32),
        )
        seed, bins = shape_index()
        self.index = (cp.asarray(bins), cp.asarray([seed], dtype=cp.uint64))

    def draw(self, n, seed, length):
        cp = self.cp
        q = cp.empty((n, 24), dtype=cp.uint8)
        c = cp.empty(n, dtype=cp.uint32)
        self.run(self.mod, "examples", n, n, seed, length, *self.inputs, q, c)
        return torch.from_dlpack(c).long(), torch.from_dlpack(q)

    def shape(self, q):
        cp = self.cp
        x = cp.from_dlpack(q.contiguous())
        out = cp.empty(len(x), cp.uint8)
        self.run(self.mod, "shapes", len(x), len(x), x, *self.index, out)
        return torch.from_dlpack(out).long()

    def holdout(self, n, seed, length=0):
        if length:
            c, q = self.draw(n, seed, length)
        else:
            rng = torch.Generator(device="cuda").manual_seed(seed)
            c = torch.randint(85750, (n,), device="cuda", generator=rng)
            q = torch.rand(n, 24, device="cuda", generator=rng).argsort(1).byte()
        shape = self.shape(q)
        if int(shape.max()) >= N_SHAPES:
            raise RuntimeError("unrecognized wing cycles")
        return c.cpu().numpy(), q.cpu().numpy(), shape.cpu().numpy()


def fit(gen, geo, seed, steps, batch, log):
    centers, code, sites, features = geo
    slots = torch.tensor(sites, device="cuda", dtype=torch.long)
    tags = torch.tensor(code, device="cuda", dtype=torch.long)
    ids = torch.tensor(features, device="cuda", dtype=torch.long)
    x = torch.tensor(bits(centers), device="cuda")
    model = nn.Sequential(
        nn.Linear(24, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, N_PAIRS + N_SHAPES),
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00006
    )
    log(parameters=sum(p.numel() for p in model.parameters()))
    window = []
    for step in range(steps):
        c, q = gen.draw(batch, seed + step, 11 + step % 3)
        shape = gen.shape(q)
        # Within each (centre, cycle) class the negatives sample the uniform
        # matching distribution. The orbit is transitive with equal stabilizers.
        order = torch.rand(batch, 12, device="cuda").argsort(1)
        flips = torch.randint(2, (batch, 12), device="cuda")
        other = scramble_slots(q, order, flips)
        cls, frame = tags[c] // 48, tags[c] % 48
        y = torch.cat((q, other), 1)
        locations = slots[frame[:, None], y].view(batch, 2, 24)
        fid = ids[cls[:, None, None], locations[:, :, :12], locations[:, :, 12:]]
        optimizer.zero_grad(set_to_none=True)
        weights = model(x)
        bias = weights[cls, shape + N_PAIRS]
        logits = weights[cls[:, None, None], fid].sum(2) + bias[:, None]
        loss = (F.softplus(-logits[:, 0]) + F.softplus(logits[:, 1])).mean() * 0.5
        loss.backward()
        optimizer.step()
        schedule.step()
        window.append(loss.detach())
        if (step + 1) % 512 == 0 or step + 1 == steps:
            value = float(torch.stack(window).mean())
            if not math.isfinite(value):
                raise ValueError("nonfinite loss")
            log(step=step + 1, pairs=batch * (step + 1), loss=value)
            window.clear()
    with torch.inference_mode():
        return model(x).cpu().numpy(), {
            name: value.cpu().numpy() for name, value in model.state_dict().items()
        }


def compare(tables, reference, sample, level):
    c, q, shape = sample
    cls = tables["code"][c] // 48
    old = reference[level, N_SHAPES * cls + shape]
    new = scores(tables, c, q, shape, level)
    return old, new


def evaluate(tables, reference, sample, level):
    old, new = compare(tables, reference, sample, level)
    kept = old < COARSE
    return [
        [
            int((old < cut).sum()),
            int((kept & (new >= tables["limits"][level, cut])).sum()),
        ]
        for cut in CUTS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--prior", type=Path, default=Path("ranking.npz"))
    parser.add_argument("--out", type=Path, default=Path("spatial.npz"))
    parser.add_argument("--seed", type=int, default=472003)
    parser.add_argument("--steps", type=int, default=6144)
    parser.add_argument("--batch", type=int, default=8192)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1 or args.steps >= 100000:
        raise ValueError("invalid training length")
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    begin = time.monotonic()

    def log(**data):
        print(
            json.dumps(dict(seconds=round(time.monotonic() - begin, 3), **data)),
            flush=True,
        )

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cube = Cube(args.geometry)
    geo = geometry(cube)
    centers, code, sites, features = geo
    with np.load(args.prior, allow_pickle=False) as w:
        reference, prior = w["ranks"], teacher(w, centers)
    log(device=torch.cuda.get_device_name(), cuts=CUTS, seed=args.seed)
    gen = Examples(cube)
    residual, weights = fit(gen, geo, args.seed, args.steps, args.batch, log)
    calibration = gen.holdout(1 << 20, args.seed + 120001)
    background = gen.holdout(1 << 20, args.seed + 120002)
    positives = [gen.holdout(1 << 19, args.seed + 120003 + j, 11 + j) for j in range(3)]
    gain = 1.0
    bias, pair = quantize(prior, residual, features, gain)
    tables = {"code": code, "sites": sites, "bias": bias, "pair": pair}
    tables["limits"] = np.stack(
        [thresholds(*compare(tables, reference, calibration, j)) for j in range(3)]
    )
    for j in range(3):
        log(
            depth=11 + j,
            background=len(background[0]),
            positives=len(positives[j][0]),
            selected=evaluate(tables, reference, background, j),
            recall=evaluate(tables, reference, positives[j], j),
        )
    np.savez_compressed(
        args.out,
        **tables,
        **weights,
        residual=residual,
        centers=centers,
        seed=args.seed,
        steps=args.steps,
        batch=args.batch,
        gain=gain,
    )
    log(done=True)


if __name__ == "__main__":
    main()
