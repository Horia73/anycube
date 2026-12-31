"""Adapt the U and T specialists to successful solutions, retaining reverse walks."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from five_stages import IDS, WINGS5
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS, SIGN
from six_anchor import anchored, frozen
from six_axes_joint import JointAxes, Walks
from torch.nn import functional as F

MODELS = {"u": (JointAxes, "axes6.npz"), "t": (Together, "joint6.npz")}


def check_keys(keys):
    if not keys or len(set(keys)) != len(keys) or set(keys) - MODELS.keys():
        raise ValueError("specify u, t or ut")


def symmetries(g, k):
    """Use matched location and colour rotations that also map every allowed action."""
    if g.n != 6 or k not in MODELS:
        raise ValueError("expected six-layer u or t")
    # U must retain the R/L axis. T only distinguishes the inner depth,
    # and preserves its paired-edge and centre goals under every rotation.
    ids = np.flatnonzero(g.colors[:, 1] % 3 == 1) if k == "u" else np.arange(24)
    frames = g.frames[ids].astype(np.int64)
    colors = g.colors[ids].argsort(1)
    moves = np.arange(54)
    actions = 18 * (moves // 18) + 3 * colors[:, moves // 3 % 6] + moves % 3
    pool = ACTIONS["u" if k == "u" else "q"]
    if (
        not np.isin(actions[:, pool], pool).all()
        or not np.all(SIGN[actions] == SIGN)
        or not np.array_equal(
            np.take_along_axis(frames[:, None, :], g.perm[actions], axis=2),
            g.perm[:, frames].transpose(1, 0, 2),
        )
    ):
        raise ValueError("invalid action conjugation")
    return frames, colors.astype(np.uint8), actions


def signs(g, x):
    bits = np.zeros(len(x), dtype=np.int64)
    for k in (1, 2):
        a, b = g.project(k)[WINGS5].T
        w = IDS[6 * x[:, a] + x[:, b]]
        if not np.all(np.sort(w, axis=1) == np.arange(24)):
            raise ValueError("invalid physical wing orbit")
        odd = sum((w[:, i, None] > w[:, i + 1 :]).sum(1) for i in range(23))
        bits += (odd % 2) << (k - 1)
    return bits


def checked(g, k, data, model):
    """Validate labels, exact stage prerequisites and each one-step target on CPU."""
    x, y, t, w = (data[k + "_" + name] for name in "xytw")
    n = len(x)
    if (
        not n
        or x.shape != (n, 216)
        or x.dtype != np.uint8
        or any(v.shape != (n,) for v in (y, t, w))
        or y.dtype != np.int64
        or t.dtype != np.int64
        or w.dtype != np.float32
        or not np.isfinite(w).all()
        or np.any(w <= 0)
        or np.any((t < 1) | (t > 216))
        or not np.any(t == 1)
        or not np.isin(y, ACTIONS["u" if k == "u" else "q"]).all()
        or not np.all(np.sort(x, axis=1) == g.home)
    ):
        raise ValueError(f"invalid {k} samples")
    p = signs(g, x)
    sites = g.grid[:, 1:-1, 1:-1].ravel()
    axes = x[:, sites] % 3
    target = g.home[sites] % 3
    if not np.all((axes == 1) == (target == 1)) or (
        k == "t" and (np.any(p != 0) or not np.all(axes == target))
    ):
        raise ValueError(f"violated prerequisites at {k}")
    last = t == 1
    end = np.take_along_axis(x[last], g.perm[y[last]], axis=1)
    if not bool(
        model.done(
            torch.from_numpy(end), torch.from_numpy(p[last] ^ SIGN[y[last]])
        ).all()
    ):
        raise ValueError(f"incorrect terminal move at {k}")
    return x, p, y, t, np.clip(w / w.mean(), 0.25, 4.0)


class Samples:
    def __init__(self, g, k, arrays, device):
        self.x, self.p, self.y, self.t, self.w = [
            torch.tensor(a, device=device) for a in arrays
        ]
        self.frames, self.colors, self.actions = [
            torch.tensor(a, device=device) for a in symmetries(g, k)
        ]

    def transform(self, ids, f):
        placed = self.x[ids].gather(1, self.frames[f])
        x = self.colors[f].gather(1, placed.long())
        return x, self.p[ids], self.actions[f, self.y[ids]], self.t[ids], self.w[ids]

    def draw(self, n, stream):
        def rand(high):
            return torch.randint(high, (n,), generator=stream, device=self.x.device)

        return self.transform(rand(len(self.x)), rand(len(self.frames)))


def weighted_loss(value, logits, moves, remaining, weights):
    ce = F.cross_entropy(logits, moves, reduction="none")
    reg = F.smooth_l1_loss(value, remaining.float(), reduction="none")
    return ((ce + 0.35 * reg) * weights).sum() / weights.sum()


def adapt(net, samples, walks, k, args):
    start = time.monotonic()
    reference = frozen(net) if args.anchor else None
    n = args.batch
    live = [torch.empty((n, 216), device="cuda", dtype=torch.uint8)]
    live.extend(torch.empty(n, device="cuda", dtype=torch.long) for _ in range(3))
    live.append(torch.ones(n, device="cuda"))
    real = round(n * args.mix)
    synth = n - real
    gen = torch.Generator(device="cuda").manual_seed(args.seed + ord(k))
    lr = torch.tensor(args.lr, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=True, capturable=True)
    stats = torch.empty(5, device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            val, logits = net(*live[:2])
            if reference is None:
                loss = weighted_loss(val, logits, *live[2:])
            else:
                loss = anchored(reference, live, val, logits, real)
        loss.backward()
        opt.step()
        correct = (logits.detach().argmax(1) == live[2]).float()
        err = (val.detach() - live[3]).abs()
        stats.copy_(
            torch.stack(
                (
                    loss.detach(),
                    correct[:real].mean(),
                    err[:real].mean(),
                    correct[real:].mean(),
                    err[real:].mean(),
                )
            )
        )

    graph = torch.cuda.CUDAGraph()
    for i in range(args.steps):
        if i % walks.length == 0:
            pool = walks.draw(synth, gen)
            order = torch.randperm(
                synth * walks.length, generator=gen, device="cuda"
            ).view(walks.length, synth)
        ids = order[i % walks.length]
        for dst, src in zip(live, samples.draw(real, gen), strict=True):
            dst[:real].copy_(src)
        for dst, src in zip(live[:4], pool, strict=True):
            dst[real:].copy_(src[ids])
        lr.fill_(
            args.lr
            * min(1.0, (i + 1) / 50)
            * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
        )
        if i < 10:
            update()
        else:
            if i == 10:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if (i + 1) % 256 == 0 or i + 1 == args.steps:
            loss, acc, mae, sim_acc, sim_mae = stats.tolist()
            if not math.isfinite(loss):
                raise FloatingPointError("adaptation diverged")
            print(
                json.dumps(
                    {
                        "stage": k,
                        "step": i + 1,
                        "seconds": time.monotonic() - start,
                        "loss": loss,
                        "real_acc": acc,
                        "real_mae": mae,
                        "reverse_acc": sim_acc,
                        "reverse_mae": sim_mae,
                    }
                ),
                flush=True,
            )


def configure(front, folder, keys="ut", blend=1.0):
    """Interpolate checkpoint weights once, including floating BN statistics."""
    check_keys(keys)
    if (
        front.g.n != 6
        or not 0 <= blend <= 1
        or any(
            k not in front.keys or not isinstance(front.models[k], MODELS[k][0])
            for k in keys
        )
    ):
        raise ValueError("apply to the configured U+B and T front with 0 <= blend <= 1")
    if blend == 0:
        return
    replacements = {}
    with np.load(Path(folder) / "adapted6.npz", allow_pickle=False) as archive:
        for k in keys:
            original = front.models[k]
            cls = MODELS[k][0]
            net = cls.load(front.g, k, archive)
            if blend < 1:
                old = original.state_dict()
                for name, value in net.state_dict().items():
                    if value.is_floating_point():
                        value.lerp_(old[name].cpu().float(), 1 - blend)
            replacements[k] = net.to(next(original.parameters()))
    front.models.update(replacements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--anchor", action="store_true")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--keys", default="ut")
    parser.add_argument("--mix", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=205901)
    args = parser.parse_args()
    check_keys(args.keys)
    if (
        not torch.cuda.is_available()
        or args.steps < 1
        or not 0 < round(args.batch * args.mix) < args.batch
        or not 0 < args.lr < 1
    ):
        raise SystemExit("use CUDA with a positive learning rate and a mixed batch")
    print(torch.cuda.get_device_name(), args, flush=True)
    g = Geometry(6)
    archive: dict = {}
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    with (
        np.load(args.data, allow_pickle=False) as data,
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for k in args.keys:
            cls, file = MODELS[k]
            with np.load(file, allow_pickle=False) as weights:
                net = cls.load(g, k, weights)
            samples = Samples(g, k, checked(g, k, data, net), "cuda")
            print(
                k,
                "real rows",
                len(samples.x),
                "rotations",
                len(samples.frames),
                flush=True,
            )
            walks = Walks(g, "cuda") if k == "u" else Backwards(g, "cuda")
            adapt(net.cuda().train(), samples, walks, k, args)
            net.export(archive)
            np.savez("adapted6.npz", **archive)


if __name__ == "__main__":
    main()
