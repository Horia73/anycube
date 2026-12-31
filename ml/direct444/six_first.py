"""Learn the complete first R/L axis on a six-layer cube without a subgoal."""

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
        raise ValueError("the first-axis model requires six layers")
    grid = cube.grid[:, 1:-1, 1:-1]
    sites = grid.ravel()
    lines = [grid.reshape(-1, 4), grid.transpose(0, 2, 1).reshape(-1, 4)]
    # For each physical axis, follow the 16 orbits around the four side
    # faces under a whole-cube quarter turn. Each ring contains four sites.
    for axis in range(3):
        m = 36 + 3 * axis
        spin = cube.perm[m][cube.perm[m + 11]]
        cell = grid[(axis + 1) % 3].ravel()
        ring = np.stack([cell, spin[cell], spin[spin[cell]], spin[spin[spin[cell]]]], 1)
        if not np.array_equal(
            np.sort(ring.ravel()), grid[np.arange(6) % 3 != axis].ravel()
        ):
            raise ValueError("bad axis ring")
        lines.append(ring)
    a, b = np.triu_indices(4, 1)
    pairs = np.vstack(lines)
    return (
        sites,
        np.searchsorted(sites, pairs[:, a].ravel()),
        np.searchsorted(sites, pairs[:, b].ravel()),
    )


class First(Stage):
    """Use R/L membership and every row, column and ring agreement."""

    sites: torch.Tensor
    target: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    def __init__(self, cube, key="l", width=1280, blocks=4):
        if key != "l":
            raise ValueError("the first axis replaces L and A")
        nn.Module.__init__(self)
        self.width, self.blocks, self.key = width, blocks, key
        sites, left, right = layout(cube)
        for name, value in (
            ("sites", sites),
            ("target", cube.home[sites] % 3 == 1),
            ("left", left),
            ("right", right),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(len(sites) + len(left), width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 55),
        )

    def features(self, x, parity):
        rl = x.index_select(1, self.sites) % 3 == 1
        eq = rl.index_select(1, self.left) == rl.index_select(1, self.right)
        return torch.cat((rl, eq), 1)

    def done(self, x, parity):
        rl = x.index_select(1, self.sites) % 3 == 1
        return (rl == self.target).all(1)


class Walks:
    """Reverse demonstrations in all 54 moves, tracking both signs for U."""

    def __init__(self, cube, device):
        sites, _, _ = layout(cube)
        self.length = 26
        self.home = torch.tensor(cube.home, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.sites = torch.tensor(sites, device=device)
        self.read = self.moves.index_select(1, self.sites)
        self.odd = torch.tensor(SIGN, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        pool = np.array(ACTIONS["l"])
        rl = cube.home % 3 == 1
        exits = (rl[cube.perm[pool][:, sites]] != rl[sites]).any(1)
        self.first = torch.tensor(pool[exits], device=device)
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

        x = self.home[None].expand(n, -1)
        p = torch.zeros(n, device=dev, dtype=torch.long)
        last = self.first[rand(len(self.first), 1)[0]]
        batch = []
        mask = x.index_select(1, self.sites) % 3 == 1
        prev = mask
        for i, k in enumerate(rand(720, 3 * self.length).view(self.length, 3, n)):
            if i:
                # Take the first of three canonical proposals that changes
                # membership and does not undo the preceding projected step.
                # If none qualifies, keep the last legal proposal.
                a, b, c = (
                    self.table[last, k[0]],
                    self.table[last, k[1]],
                    self.table[last, k[2]],
                )
                ma = x.gather(1, self.read[a]) % 3 == 1
                mb = x.gather(1, self.read[b]) % 3 == 1
                good_a = (ma != mask).any(1) & (ma != prev).any(1)
                good_b = (mb != mask).any(1) & (mb != prev).any(1)
                last = torch.where(good_a, a, torch.where(good_b, b, c))
            x = x.gather(1, self.moves[last])
            p = p ^ self.odd[last]
            prev, mask = mask, x.index_select(1, self.sites) % 3 == 1
            batch.append((x, p, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def configure(front, folder):
    """Install after six_axes_joint.configure and preserve the palette."""
    if front.g.n != 6 or front.keys != "laut" or front.actions["l"] != ACTIONS["l"]:
        raise ValueError("expected the six-layer joint U+B front")
    dev = front.idx.device
    with np.load(Path(folder) / "first6.npz", allow_pickle=False) as archive:
        net = First.load(front.g, "l", archive).to(dev)
    front.models["l"] = net.bfloat16() if torch.device(dev).type == "cuda" else net
    front.keys = "lut"


def snapshot(net, step):
    if step % 16384 == 0:
        weights: dict = {}
        net.export(weights)
        tmp = Path("saving.npz")
        np.savez(tmp, **weights)
        tmp.replace(Path(f"first-{step}.npz"))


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
    torch.manual_seed(270614)
    archive: dict = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        model = First(cube, width=args.width).cuda().train()
        optimize(model, Walks(cube, "cuda"), "l", args, archive, 216, snapshot)
        np.savez("first6.npz", **archive)


if __name__ == "__main__":
    main()
