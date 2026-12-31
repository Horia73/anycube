"""A larger T network with permutation parity and less ambiguous walk labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five_stage_train import optimize
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS
from torch import nn


class Deep(Together):
    order: torch.Tensor

    def __init__(self, cube, key="t", width=1536, blocks=5):
        super().__init__(cube, key, width, blocks)
        first = self.body[0]
        if not isinstance(first, nn.Linear):
            raise TypeError("expected first layer to be linear")
        self.body[0] = nn.Linear(first.in_features + 8, width, bias=False)
        self.register_buffer("order", torch.arange(24), persistent=False)

    def defect(self, x):
        # The sign of a permutation and its inverse are equal. When all pairs
        # are made, first occurrence gives the inverse edge permutation. Before
        # then this is only an additional feature and never a rejection rule.
        corners = x.index_select(1, self.corners).view(-1, 8, 3)
        cp = self.rank[(1 << corners).sum(2)]
        w = self.wings(x).long()
        first = torch.full((len(x), 12), 24, dtype=torch.long, device=x.device)
        first.scatter_reduce_(1, w, self.order.expand_as(w), "amin")
        a, b = self.corner_pairs
        i, j = self.edge_pairs
        return (
            ((cp[:, a] > cp[:, b]).sum(1) + (first[:, i] > first[:, j]).sum(1)) % 2
        ).bool()

    def features(self, x, parity):
        return torch.cat(
            (super().features(x, parity), self.defect(x)[:, None].expand(-1, 8)), 1
        )


class Walk(Backwards):
    def __init__(self, cube, device):
        super().__init__(cube, device)
        # A lower-width turn on the same axis as the first deep half can be
        # slid through it and absorbed into a different start in the T goal.
        pool = np.array(ACTIONS["q"])
        self.second = torch.tensor(
            np.stack(
                [np.resize(pool[pool // 3 % 3 != m // 3 % 3], 720) for m in range(54)]
            ),
            device=device,
        )

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        for turn in self.background[rand(len(self.background), 42)]:
            x = x.gather(1, self.moves[turn])
        last = self.first[rand(len(self.first), 1)[0]]
        parity = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = (self.second if i == 1 else self.table)[last, k]
            x = x.gather(1, self.moves[last])
            parity = parity ^ self.odd[last]
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def configure(front, folder, variant="deep"):
    dev = front.idx.device
    cls = Together if variant == "walk" else Deep
    with np.load(Path(folder) / (variant + "6.npz"), allow_pickle=False) as archive:
        model = cls.load(front.g, "t", archive).to(dev)
    front.models["t"] = model.bfloat16() if dev == "cuda" else model


def snapshot(model, step):
    if step % 32768 == 0:
        weights: dict = {}
        model.export(weights)
        tmp = Path("saving.npz")
        np.savez(tmp, **weights)
        tmp.replace(Path(f"deep-{step}.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=98304)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--width", type=int, default=1536)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument(
        "--variant", choices=("deep", "walk", "parity", "fixed"), default="deep"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    g = Geometry(6)
    archive: dict = {}
    torch.manual_seed(86237)
    with torch.cuda.stream(torch.cuda.Stream()):
        cls = Together if args.variant == "walk" else Deep
        sampler = Backwards if args.variant == "parity" else Walk
        model = cls(g, width=args.width, blocks=args.blocks).cuda().train()
        optimize(model, sampler(g, "cuda"), "t", args, archive, 216, snapshot=snapshot)
        np.savez(args.variant + "6.npz", **archive)


if __name__ == "__main__":
    main()
