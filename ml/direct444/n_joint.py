"""Directly pair obliques and inner wings on six layers, without a ring match."""

import argparse

import numpy as np
import torch
from five_stage_train import optimize
from five_stages import H
from n_geometry import Geometry
from n_model import ACTIONS, Inner, layout
from n_train import Samples
from torch import nn


class Together(Inner):
    near_a: torch.Tensor
    near_b: torch.Tensor

    def __init__(self, cube, key="t", width=1024, blocks=4):
        if cube.n != 6 or key != "t":
            raise ValueError("the joint reduction expects six layers")
        super().__init__(cube, "r", width, blocks)
        self.key = key
        # A two-layer half turn moves both obliques together. A three-layer
        # half turn changes which positions are partners. Include every such pair.
        _, strips, _ = layout(cube)
        pairs = np.unique(
            np.sort(
                np.vstack(
                    [strips, *[cube.perm[m][strips] for m in ACTIONS["r"] if m >= 36]]
                ),
                axis=1,
            ),
            axis=0,
        )
        self.register_buffer("near_a", torch.tensor(pairs[:, 0]), persistent=False)
        self.register_buffer("near_b", torch.tensor(pairs[:, 1]), persistent=False)
        self.body[0] = nn.Linear(312 + 48 + 24 + len(pairs), width, bias=False)

    def features(self, x, parity):
        r = super().features(x, parity)
        sites = x.index_select(1, self.strips)
        ready = sites[:, ::2] == sites[:, 1::2]
        setup = x.index_select(1, self.near_a) == x.index_select(1, self.near_b)
        return torch.cat((r, sites < 3, ready, setup), 1)

    def done(self, x, parity):
        sites = x.index_select(1, self.strips)
        return super().done(x, parity) & (sites[:, ::2] == sites[:, 1::2]).all(1)


class Backwards(Samples):
    def __init__(self, cube, device):
        super().__init__(cube, "r", device)
        self.length = 30
        # Mix the allowed final patterns instead of tying their colours to
        # the already solved X centres. All moves here keep inner wings paired.
        self.background = torch.tensor(H, device=device)
        pool = np.array(ACTIONS["q"])
        self.table = torch.tensor(
            np.stack(
                [
                    np.resize(
                        pool[(pool // 3 % 3 != m // 3 % 3) | (pool // 3 < m // 3)], 720
                    )
                    for m in range(54)
                ]
            ),
            device=device,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=49152)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Geometry(6)
    archive: dict = {}
    torch.manual_seed(86237)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Together(cube).cuda().train()
        optimize(model, Backwards(cube, "cuda"), "t", args, archive, len(cube.home))
        np.savez("joint6.npz", **archive)


if __name__ == "__main__":
    main()
