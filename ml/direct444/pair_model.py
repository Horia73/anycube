"""A distance and first-turn estimator between two anchored 4x4 positions."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, CentreInverse, Cube
from cuda444.g2geom import CT
from learn import Block, Relations, Walks
from torch import Tensor, nn
from torch.nn import functional as F


class Relative:
    """Rename only identifiable pieces. Preserve both sets of centre colours."""

    def __init__(self, cube, device):
        inverse = CentreInverse(cube)
        self.sites = torch.tensor(inverse.sites, device=device)
        self.neighbours = torch.tensor(inverse.neighbours, device=device)
        self.offset = torch.arange(72, device=device) * 36
        self.source = torch.tensor(inverse.source.ravel(), device=device)
        self.goal = torch.tensor(SOLVED, device=device)

    def identities(self, x):
        a = x.index_select(1, self.sites)
        b = x.index_select(1, self.neighbours)
        return self.source[self.offset + 6 * a + b]

    def repaint(self, x, y):
        # If x[p] = y, repaint(x,y)[p] agrees with SOLVED on non-centres.
        # This holds for every p, including when both inputs are scrambled.
        palette = self.goal.repeat(len(x), 1)
        palette.scatter_(
            1, self.identities(y).long(), self.goal[self.sites].expand(len(x), -1)
        )
        z = x.clone()
        z[:, self.sites] = palette.gather(1, self.identities(x).long())
        return z


class PairNet(nn.Module):
    """For each piece indicate which of 24 rotations align it to its goal."""

    ct: Tensor
    targets: Tensor
    eye: Tensor

    def __init__(self, cube, width=1024, blocks=4, *, cross=False):
        super().__init__()
        self.width = width
        self.blocks = blocks
        self.cross = cross
        self.rot = Relations(cube)
        self.register_buffer("ct", torch.tensor(CT), persistent=False)
        # Relations compares to a rotated SOLVED at each source site.
        self.register_buffer(
            "targets",
            torch.tensor(cube.frames[:, CT].T.ravel(), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("eye", torch.eye(24), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(56 * 24 + 496 + (768 if cross else 0), width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Block(width) for _ in range(blocks)),
            nn.Linear(width, 28),
        )

    def features(self, z: Tensor, y: Tensor) -> Tensor:
        r = self.rot.rotations(z)
        i, j = self.rot.pairs[:, -496:] - 96
        agreement = r.index_select(1, i) == r.index_select(1, j)
        target = y.index_select(1, self.targets).view(-1, 24, 24)
        centres = z.index_select(1, self.ct)[:, :, None] == target
        inputs = [self.eye[r.long()].flatten(1), centres.flatten(1), agreement]
        if self.cross:
            # For each centre and each uniquely identifiable piece, can
            # one rotation take both to matching slots in the other state?
            aligned = centres.gather(2, r[:, None, :].long().expand(-1, 24, -1))
            inputs.append(aligned.flatten(1))
        return torch.cat(inputs, 1)

    def forward(self, z: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.body(self.features(z, y)).float()
        return logits[:, 0] * 8 + 16, logits[:, 1:]

    def export(self, file):
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(
                out,
                width=self.width,
                blocks=self.blocks,
                cross=self.cross,
                **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()},
            )
        tmp.replace(file)

    @classmethod
    def load(cls, cube, path, device):
        with np.load(path, allow_pickle=False) as data:
            width, blocks = int(data["width"]), int(data["blocks"])
            if not (1 <= width <= 4096 and 0 <= blocks <= 16):
                raise ValueError("invalid pair network")
            model = cls(cube, width, blocks, cross=bool(data.get("cross", False)))
            model.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in model.state_dict()}
            )
        return model.to(device).eval()


class PairWalks(Walks):
    """Produce walks from several goals, directly in relative coordinates."""

    def __init__(self, cube, device):
        super().__init__(cube, device)
        self.ct = torch.tensor(CT, device=device)
        self.q = torch.tensor(
            [m >= 18 and m % 3 != 1 for m in range(27)], device=device
        )
        rows = np.vstack((ALLOWED[:27].T, ALLOWED[-1]))
        normal = (np.arange(27) < 18) | (np.arange(27) % 3 == 1)
        self.normal = torch.tensor(
            np.stack([np.resize(np.flatnonzero(row & normal), 1512) for row in rows]),
            device=device,
        )

    def batch(self, n, depth, seed):
        dev = self.device
        g = torch.Generator(device=dev).manual_seed(seed)
        idx = torch.arange(n, device=dev)
        goal = self.solved.repeat(n, 1)
        # Half of the paths target a partially scrambled opposite beam.
        # Its permutation of wings/corners vanishes under the repaint.
        lengths = torch.randint(1, 23, (n,), generator=g, device=dev)
        lengths[::2] = 0
        scramble = torch.randint(27, (22, n), generator=g, device=dev)
        for i, t in enumerate(scramble):
            goal = torch.where(
                (lengths > i)[:, None], goal.gather(1, self.perm[t]), goal
            )
        x = self.solved.repeat(n, 1)
        x[:, self.ct] = goal[:, self.ct]
        picks = torch.randint(1512, (depth, n), generator=g, device=dev)
        m = torch.full((n,), 27, device=dev)
        used = torch.zeros_like(m)
        # Every fourth walk specializes in endings with up to three wide
        # quarter turns. The other walks are unconstrained.
        horizon = torch.randint(16, 25, (n,), generator=g, device=dev)
        horizon[idx % 4 != 0] = 0
        examples, labels = [], []
        for i, pick in enumerate(picks):
            m = torch.where(
                (i < horizon) & (used >= 3), self.normal[m, pick], self.next[m, pick]
            )
            used = used + self.q[m]
            x = x.gather(1, self.perm[m])
            examples.append(x)
            labels.append(self.inverse[m])
        d = torch.arange(1, depth + 1, device=dev).repeat_interleave(n)
        return torch.cat(examples), goal, d, torch.cat(labels)


def train(args, *, stream=PairWalks, initial=None, peak=0.00125):
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    cube = Cube(args.geometry)
    torch.manual_seed(args.seed)
    data = stream(cube, "cuda")
    if initial is None:
        model = PairNet(cube, args.width, args.blocks, cross=args.cross).cuda()
    else:
        model = PairNet.load(cube, initial, "cuda").train()
        if model.cross != args.cross:
            raise ValueError("the training objective must match the initial model")
    validation = data.batch(512, 36, args.seed + 10000003)
    rate = torch.tensor(0.001, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=rate, fused=True, capturable=True)
    b = args.batch
    z = torch.empty((b, 96), dtype=torch.uint8, device="cuda")
    y = torch.empty_like(z)
    d = torch.empty(b, dtype=torch.long, device="cuda")
    m = torch.empty_like(d)
    graph = torch.cuda.CUDAGraph()
    amp = torch.cuda.is_bf16_supported()

    # Optional counterexamples keep attractive corner/wing matches
    # from hiding unrelated centres. Their target is a ranking penalty,
    # not a lower bound. No turn is labelled for these examples.
    affected = b // 8 if args.cross else 0

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            value, logits = model(z, y)
            loss = (
                (value[affected:] - d[affected:]) / 8
            ).square().mean() + 0.25 * F.cross_entropy(logits[affected:], m[affected:])
            if affected:
                loss = (
                    loss + 0.075 * ((22 - value[:affected]).relu() / 8).square().mean()
                )
        loss.backward()
        opt.step()

    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "cross": args.cross,
                "params": sum(p.numel() for p in model.parameters()),
                "seed": args.seed,
                "steps": args.steps,
                "batch": b,
            }
        ),
        flush=True,
    )
    start = time.monotonic()
    chunk = 12
    size = math.ceil(chunk * b / 36)
    for step in range(1, args.steps + 1):
        offset = (step - 1) % chunk
        if not offset:
            xs, goals, ds, ms = data.batch(size, 36, args.seed + step)
            order = torch.randperm(len(xs), device="cuda")
        sel = order[offset * b : (offset + 1) * b]
        z.copy_(xs[sel])
        y.copy_(goals[sel % size])
        d.copy_(ds[sel])
        m.copy_(ms[sel])
        if affected:
            z[:affected, data.ct] = z[affected : 2 * affected, data.ct]
        rate.fill_(
            peak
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
        stop = time.monotonic() - start >= args.seconds
        if step % args.every == 0 or step == args.steps or stop:
            model.eval()
            with torch.inference_mode():
                vx, vy, vd, vm = validation
                value, logits = model(vx, vy.repeat(36, 1))
                acc = (logits.argmax(1) == vm).float().view(36, 512)
                mae = (value - vd).abs().mean().item()
                if not math.isfinite(mae):
                    raise FloatingPointError("invalid validation loss")
                print(
                    json.dumps(
                        {
                            "step": step,
                            "examples": step * b,
                            "seconds": round(time.monotonic() - start, 3),
                            "mae": mae,
                            "top1": acc.mean().item(),
                            "goal20": acc[19, ::2].mean().item(),
                            "pair20": acc[19, 1::2].mean().item(),
                        }
                    ),
                    flush=True,
                )
            model.export(args.out)
            model.train()
            if stop:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("pair.npz"))
    for name, value in {
        "width": 1024,
        "blocks": 4,
        "batch": 8192,
        "steps": 32768,
        "seconds": 560,
        "every": 4096,
        "seed": 18943,
    }.items():
        parser.add_argument("--" + name, type=int, default=value)
    args = parser.parse_args()
    if (
        min(args.width, args.batch, args.steps, args.every, args.seconds) < 1
        or args.batch < 2
        or args.blocks < 0
    ):
        parser.error("invalid training settings")
    if not torch.cuda.is_available():
        parser.error("training requires CUDA")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)


if __name__ == "__main__":
    main()
