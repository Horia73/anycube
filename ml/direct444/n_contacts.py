"""Learn alignment with sticker comparisons reachable after legal half turns."""

import argparse

import numpy as np
import torch
from five import Residual
from five_stage_train import optimize
from five_stages import Stage
from n_band import ACTIONS as ROWS
from n_band import Samples as RowSamples
from n_band import bands
from n_geometry import Geometry
from n_model import ACTIONS, layout
from n_train import Samples
from torch import nn


def contacts(g):
    if g.n == 7:
        _, strip, near = layout(g)
        pairs = np.stack((strip.ravel(), near), 1)
        cuts = list(range(19, 36, 3))
    else:
        strip = bands(g)
        a, b = np.triu_indices(g.n - 6, 1)
        pairs = np.stack((strip[:, a].ravel(), strip[:, b].ravel()), 1)
        cuts = list(range(55, 72, 3))
    # Compare each contacting pair to the alternative attainable by a
    # single cut, and learn the effects of setup turns on this pattern.
    alternatives = np.unique(
        np.sort(np.concatenate([g.perm[m][pairs] for m in cuts]), axis=1), axis=0
    )
    present = {tuple(sorted(p)) for p in pairs.tolist()}
    extra = np.array([p for p in alternatives if tuple(p) not in present])
    return pairs, extra


class Contact(Stage):
    src: torch.Tensor
    dst: torch.Tensor

    def __init__(self, cube, key, width=1024, blocks=4):
        nn.Module.__init__(self)
        n = cube.n
        self.key = key
        self.width = width
        self.blocks = blocks
        self.match = n == 7
        pairs, extra = contacts(cube)
        self.count = len(pairs)
        # Another pair of features tells whether opposite positions are
        # interchangeable, on either side of the cut.
        related: set[tuple[int, int]] = set()
        both = np.vstack((pairs, extra))
        for idx in np.unique(both):
            items = both[(both == idx).any(1)].ravel()
            others = np.unique(items[items != idx])
            related.update((i, j) for i in others for j in others if i < j)
        tables = np.vstack((both, np.array(sorted(related))))
        self.register_buffer("src", torch.tensor(tables[:, 0]), persistent=False)
        self.register_buffer("dst", torch.tensor(tables[:, 1]), persistent=False)
        dim = len(tables) + self.count
        self.body = nn.Sequential(
            nn.Linear(dim, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 1 + len(cube.perm)),
        )

    def done(self, x, parity):
        ok = x.index_select(1, self.src[: self.count]) == x.index_select(
            1, self.dst[: self.count]
        )
        if self.match:
            t = ok.view(-1, 3, self.count // 3)
            return (t == t[:, :, :1]).all((1, 2))
        return ok.all(1)

    def features(self, x, parity):
        eq = x.index_select(1, self.src) == x.index_select(1, self.dst)
        t = eq[:, : self.count].view(-1, 3, self.count // 3)
        if self.match:
            t = t == (t.sum(2, keepdim=True) * 2 >= t.shape[2])
        else:
            t = t == eq[:, : self.count].roll(self.count // 2, 1).view(
                -1, 3, self.count // 3
            )
        return torch.cat((eq, t.flatten(1)), 1)


def source(cube, dev):
    sampler: Samples | RowSamples
    if cube.n == 7:
        sampler = Samples(cube, "q", dev)
        actions = np.array(ACTIONS["q"])
        weights = np.where(actions < 18, 2, 4)
        sampler.length = 26
    else:
        sampler = RowSamples(cube, dev)
        actions = np.array(ROWS)
        weights = np.select([actions >= 54, actions >= 18], [6, 3], default=2)
        sampler.length = 32 if cube.n == 9 else 21
    pool = np.repeat(actions, weights)
    sampler.table = torch.tensor(
        np.stack(
            [
                np.resize(
                    pool[(pool // 3 % 3 != m // 3 % 3) | (pool // 3 < m // 3)], 720
                )
                for m in range(len(cube.perm))
            ]
        ),
        device=dev,
    )
    return sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=49152)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--size", type=int, required=True, choices=(7, 8, 9))
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Geometry(args.size)
    archive: dict = {}
    torch.manual_seed(512387 + args.size)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Contact(cube, str(args.size)).cuda().train()
        optimize(
            model, source(cube, "cuda"), str(args.size), args, archive, len(cube.home)
        )
        np.savez("contacts.npz", **archive)


if __name__ == "__main__":
    main()
