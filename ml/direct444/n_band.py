"""Make the middle columns on two adjacent rows agree within each row."""

import argparse

import numpy as np
import torch
from five import Residual
from five_stage_train import optimize
from five_stages import Stage
from n_geometry import Geometry
from torch import nn

ACTIONS = [*range(18), *range(19, 72, 3)]


def bands(g):
    n = g.n
    if n not in (8, 9):
        raise ValueError("use a two-row projection")
    return np.array(
        [
            [g.grid[f].T[i, j] if v else g.grid[f, i, j] for i in range(3, n - 3)]
            for r in (1, 2)
            for f in (0, 3, 1, 4, 2, 5)
            for v in range(2)
            for j in (r, n - 1 - r)
        ]
    )


class Band(Stage):
    cells: torch.Tensor

    def __init__(self, cube, key, width=1024, blocks=4):
        nn.Module.__init__(self)
        self.width, self.blocks, self.key = width, blocks, key
        self.span = cube.n - 6
        sites = bands(cube)
        self.register_buffer("cells", torch.tensor(sites.ravel()), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(sites.size * 3, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 73),
        )

    def features(self, x, parity):
        b = (x.index_select(1, self.cells) < 3).view(-1, 2, 24, self.span)
        along = b == b.roll(1, 3)
        across = b[:, 0] == b[:, 1]
        return torch.cat(
            (
                b.flatten(1),
                along.flatten(1),
                across.flatten(1),
                (across == across.roll(1, 2)).flatten(1),
            ),
            1,
        )

    def done(self, x, parity):
        b = x.index_select(1, self.cells).view(-1, 48, self.span)
        return (b == b[:, :, :1]).all((1, 2))


class Samples:
    def __init__(self, cube, device):
        self.home = torch.tensor(cube.home, device=device)
        self.perm = torch.tensor(cube.perm, device=device, dtype=torch.long)
        self.length = 26 if cube.n == 8 else 36
        actions = np.array(ACTIONS)
        self.pool = torch.tensor(actions, device=device)
        self.table = torch.tensor(
            np.stack(
                [
                    np.resize(
                        actions[
                            (actions // 3 % 3 != i // 3 % 3) | (actions // 3 < i // 3)
                        ],
                        720,
                    )
                    for i in range(72)
                ]
            ),
            device=device,
        )

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        for m in self.pool[rand(len(self.pool) - 6, 48)]:
            x = x.gather(1, self.perm[m])
        last = self.pool[rand(6, 1)[0] - 6]
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = self.table[last, k]
            x = x.gather(1, self.perm[last])
            batch.append(
                (
                    x,
                    torch.zeros_like(last),
                    last // 3 * 3 + 2 - last % 3,
                    torch.full_like(last, i + 1),
                )
            )
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    archive: dict = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8, 9):
            cube = Geometry(n)
            torch.manual_seed(4138 + n)
            net = Band(cube, str(n)).cuda().train()
            optimize(net, Samples(cube, "cuda"), str(n), args, archive, len(cube.home))
            np.savez("bands.npz", **archive)


if __name__ == "__main__":
    main()
