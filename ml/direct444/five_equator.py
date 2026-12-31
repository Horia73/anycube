"""An alternative last reduction that can still turn two layers by 90 degrees."""

import argparse

import numpy as np
import torch
from five import CENTRES, Five
from five_bridge import Bridge, successors
from five_stage_train import Samples, optimize
from five_stages import E, Stage
from torch import nn

EXTRA = [18, 19, 20, 27, 28, 29]
WIDE_E = sorted(E + EXTRA)


class Equator(Stage):
    colors: torch.Tensor

    def __init__(self, cube, key="e", width=1024, blocks=4):
        if key != "e":
            raise ValueError("use this scorer for the last reduction")
        super().__init__(cube, key, width, blocks)
        self.register_buffer("colors", torch.eye(6, dtype=torch.int8), persistent=False)
        self.body[0] = nn.Linear(6 * len(CENTRES) + 24 * 12 + 24, width, bias=False)

    def features(self, x, parity):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()]
        yes, no = Bridge.relations(codes)
        pair = yes.to(torch.int8) - no.to(torch.int8)
        return torch.cat(
            (
                self.colors[x.index_select(1, self.sites).long()].flatten(1),
                pair.flatten(1),
                Bridge.eye_index(codes),
            ),
            1,
        )


class ReverseE(Samples):
    def __init__(self, cube, device):
        super().__init__(cube, "e", device)
        self.broad = torch.tensor(successors(WIDE_E), device=device)
        self.exits = torch.tensor([m for m in WIDE_E if m >= 18], device=device)
        self.length = 26

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        # 40% standard, 40% open, 20% interleaved walks with a standard tail.
        mode = rand(5)[0]
        span = torch.where(
            mode < 2, self.length, torch.where(mode == 2, rand(14)[0], 0)
        )
        last = torch.where(
            span > 0,
            self.first[rand(len(self.first))[0]],
            self.exits[rand(len(self.exits))[0]],
        )
        p = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = torch.where(i < span, self.table[last, k], self.broad[last, k])
            x = x.gather(1, self.moves[last])
            p = p ^ self.odd[last]
            batch.append((x, p, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=49152)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    torch.manual_seed(43121)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Equator(cube).cuda().train()
        optimize(model, ReverseE(cube, "cuda"), "e", args, archive, 150)
        np.savez("equator.npz", **archive)


if __name__ == "__main__":
    main()
