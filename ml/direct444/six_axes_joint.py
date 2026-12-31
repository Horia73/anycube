"""Learn the joint U+B axis target on six layers, from an exact R/L staging."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import Residual
from five_stage_train import optimize
from five_stages import Stage
from n_geometry import Geometry
from n_model import ACTIONS, INVERSE, SIGN
from torch import nn


def layout(cube):
    if cube.n != 6:
        raise ValueError("the joint axis stage requires six layers")
    grid = cube.grid[[0, 2, 3, 5], 1:-1, 1:-1]
    sites = grid.ravel()
    if any(
        not np.array_equal(np.sort(p[sites]), sites) for p in cube.perm[ACTIONS["u"]]
    ):
        raise ValueError("move changes the R/L centre axis")
    # Column and row agreements predict the effect of rotating a face before
    # a wide turn. The four stickers on each R/L ring can also move together.
    row = grid.reshape(-1, 4)
    col = grid.transpose(0, 2, 1).reshape(-1, 4)
    spin = cube.perm[39][cube.perm[50]]  # 3Rw 3Lw'
    cell = sites[:16]
    rings = np.stack((cell, spin[cell], spin[spin[cell]], spin[spin[spin[cell]]]), 1)
    if not np.array_equal(np.sort(rings.ravel()), sites):
        raise ValueError("bad R/L partition")
    lines = np.vstack((row, col, rings))
    a, b = np.triu_indices(4, 1)
    return (
        sites,
        np.searchsorted(sites, lines[:, a].ravel()),
        np.searchsorted(sites, lines[:, b].ravel()),
    )


class JointAxes(Stage):
    """Observe exactly the 64 U/D vs F/B choices and both wing signs."""

    centers: torch.Tensor
    target: torch.Tensor
    sites: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    signs: torch.Tensor

    def __init__(self, cube, key="u", width=1280, blocks=4):
        if key != "u":
            raise ValueError("use this scorer for the U+B search")
        nn.Module.__init__(self)
        self.width, self.blocks, self.key = width, blocks, key
        sites, left, right = layout(cube)
        centers = cube.grid[:, 1:-1, 1:-1].ravel()
        for name, value in (
            ("sites", sites),
            ("left", left),
            ("right", right),
            ("centers", centers),
            ("target", cube.home[centers] % 3),
            ("signs", np.repeat([1, 2], 8)),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(len(sites) + len(left) + 16, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 55),
        )

    def features(self, x, parity):
        ud = x.index_select(1, self.sites) % 3 == 0
        pairs = ud.index_select(1, self.left) == ud.index_select(1, self.right)
        odd = (parity[:, None] & self.signs) != 0
        return torch.cat((ud, pairs, odd), 1)

    def done(self, x, parity):
        return (parity == 0) & (x.index_select(1, self.centers) % 3 == self.target).all(
            1
        )


class Walks:
    """Reverse walks from the joint target. Suppress invisible turns on short paths."""

    def __init__(self, cube, device):
        sites, _, _ = layout(cube)
        self.length = 22
        self.home = torch.tensor(cube.home, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.sites = torch.tensor(sites, device=device)
        self.odd = torch.tensor(SIGN, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        pool = np.array(ACTIONS["u"])
        self.first = torch.tensor(pool[SIGN[pool] != 0], device=device)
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

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows):
            return torch.randint(high, (rows, n), device=dev, generator=stream)

        # Any state with the correct centre axes and signs has the same
        # features, even after an arbitrary sequence of permitted turns.
        x = self.home[None].expand(n, -1)
        p = torch.zeros(n, device=dev, dtype=torch.long)
        last = self.first[rand(len(self.first), 1)[0]]
        batch = []
        for i, k in enumerate(rand(720, 2 * self.length).view(self.length, 2, n)):
            if i:
                a, b = self.table[last, k[0]], self.table[last, k[1]]
                # Skip a proposed half or outer turn when it moves only
                # interchangeable colours and leaves both wing signs alone.
                mask = x.index_select(1, self.sites) % 3
                moved = x.gather(1, self.moves[a].index_select(1, self.sites)) % 3
                invisible = (self.odd[a] == 0) & (moved == mask).all(1)
                last = torch.where(invisible, b, a)
            x = x.gather(1, self.moves[last])
            p = p ^ self.odd[last]
            batch.append((x, p, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def configure(front, folder):
    """Install after axes,joint,factor. Keep its palette and the U action set."""
    if front.g.n != 6 or front.keys != "laubt" or front.actions["u"] != ACTIONS["u"]:
        raise ValueError("expected the six-layer axes,joint,factor front")
    dev = front.idx.device
    with np.load(Path(folder) / "axes6.npz", allow_pickle=False) as archive:
        net = JointAxes.load(front.g, "u", archive).to(dev)
    front.models["u"] = net.bfloat16() if torch.device(dev).type == "cuda" else net
    front.keys = "laut"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()
    if (
        not torch.cuda.is_available()
        or min(args.steps, args.batch) < 1
        or not 16 <= args.width <= 2048
    ):
        raise SystemExit(
            "use CUDA with a positive training budget and width 16 to 2048"
        )
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Geometry(6)
    torch.manual_seed(270601)
    archive: dict = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        model = JointAxes(cube, width=args.width).cuda().train()
        optimize(model, Walks(cube, "cuda"), "u", args, archive, 216)
        np.savez("axes6.npz", **archive)


if __name__ == "__main__":
    main()
