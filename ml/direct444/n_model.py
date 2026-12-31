"""Learned subgoals for two wing orbits on 6x6 and 7x7."""

import numpy as np
import torch
from five import Residual
from five_stages import IDS, WINGS5, B, H, Stage
from torch import nn

DEEP = [m if m < 18 else m + 18 for m in H]
ALL = np.arange(54)
INVERSE = ALL // 3 * 3 + 2 - ALL % 3
SIGN = np.where(ALL % 3 == 1, 0, np.choose(ALL // 18, [0, 1, 3]))
ACTIONS = {
    "l": list(range(54)),
    "a": list(range(36)),
    "u": B + [m + 18 for m in B if m >= 18],
    "b": B,
    "q": H + DEEP[18:],
    "r": DEEP,
}


def layout(cube):
    n = cube.n
    if n not in (6, 7):
        raise ValueError("two wing orbits required")
    grid = cube.grid
    inner = np.array(
        [
            grid[f, i, j]
            for f in range(6)
            for i in range(2, n - 2)
            for j in range(2, n - 2)
            if not (n == 7 and i == j == 3)
        ]
    )
    blocks = np.array(
        [
            [grid[f].T[i, j] if v else grid[f, i, j] for i in range(2, n - 2)]
            for f in (0, 3, 1, 4, 2, 5)
            for v in range(2)
            for j in (1, n - 2)
        ]
    )
    f, i, j = np.unravel_index(blocks.ravel(), grid.shape)
    near = grid[f, i.clip(2, n - 3), j.clip(2, n - 3)]
    return inner, blocks, near


def corners(cube):
    active = cube.perm[::3].T != np.arange(len(cube.home))[:, None]
    _, group, count = np.unique(active, axis=0, return_inverse=True, return_counts=True)
    triples = np.stack(
        [np.flatnonzero(group.ravel() == i) for i in np.flatnonzero(count == 3)]
    )
    if triples.shape != (8, 3):
        raise ValueError("corner membership")
    rank = np.full(64, 255, np.uint8)
    rank[(1 << cube.home[triples]).sum(1)] = np.arange(8)
    return triples, rank


class Inner(Stage):
    """Estimate distance and next turn. Goals checked on actual stickers."""

    inner: torch.Tensor
    strips: torch.Tensor
    near: torch.Tensor
    corners: torch.Tensor
    rank: torch.Tensor
    edge_pairs: torch.Tensor
    corner_pairs: torch.Tensor

    def __init__(self, cube, key, width=768, blocks=3):
        nn.Module.__init__(self)
        self.width, self.blocks, self.key = width, blocks, key
        inner, strips, near = layout(cube)
        triples, rank = corners(cube)
        for name, value in (
            ("inner", inner),
            ("target", cube.home[inner]),
            ("strips", strips.ravel()),
            ("near", near),
            ("ids", IDS),
            ("read", cube.project(2)[WINGS5.T.ravel()]),
            ("pair", np.stack(np.triu_indices(24, 1))),
            ("corner_pairs", np.stack(np.triu_indices(8, 1))),
            ("edge_pairs", np.stack(np.triu_indices(12, 1))),
            ("corners", triples.ravel()),
            ("rank", rank),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        dim = {
            "l": len(inner) + 2 * strips.size - 24 + 8,
            "u": len(inner) + 2 * strips.size - 24 + 8,
            "q": strips.size * 4,
            "r": 312,
        }[key]
        self.body = nn.Sequential(
            nn.Linear(dim, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 55),
        )

    def wings(self, x):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        return self.ids[(6 * a + b).long()] % 12

    def features(self, x, parity):
        if self.key in "lu":
            axis = int(self.key == "l")
            a = x.index_select(1, self.inner) % 3 == axis
            b = x.index_select(1, self.strips) % 3 == axis
            c = b.view(-1, 24, len(self.strips) // 24)
            eq = c[:, :, 1:] == c[:, :, :1]
            odd = ((parity >> 1) & 1).bool() if self.key == "u" else parity < 0
            return torch.cat((a, b, eq.flatten(1), odd[:, None].expand(-1, 8)), 1)
        if self.key == "q":
            a = x.index_select(1, self.strips) < 3
            b = x.index_select(1, self.near) < 3
            eq = a == b
            adjacent = eq.view(-1, 3, len(self.strips) // 3)
            return torch.cat(
                (a, b, eq, (adjacent == adjacent.roll(1, 2)).flatten(1)), 1
            )
        w = self.wings(x)
        pairs = w.index_select(1, self.pair[0]) == w.index_select(1, self.pair[1])
        return torch.cat(
            (x.index_select(1, self.inner) < 3, pairs, w[:, :12] == w[:, 12:]), 1
        )

    def done(self, x, parity):
        if self.key in "lu":
            axis = int(self.key == "l")
            inner = (x.index_select(1, self.inner) % 3 == axis) == (
                self.target % 3 == axis
            )
            strips = (x.index_select(1, self.strips) % 3 == axis).view(
                -1, 24, len(self.strips) // 24
            )
            ok = inner.all(1) & (strips == strips[:, :, :1]).all((1, 2))
            return ok if axis else ok & ((parity & 2) == 0)
        if self.key == "q":
            eq = (x.index_select(1, self.strips) == x.index_select(1, self.near)).view(
                -1, 3, len(self.strips) // 3
            )
            return (eq == eq[:, :, :1]).all((1, 2))
        w = self.wings(x)
        ok = (x.index_select(1, self.inner) == self.target).all(1) & (
            w[:, :12] == w[:, 12:]
        ).all(1)
        # Even wings rule out a single flipped pair. The paired permutation
        # must also have the same sign as the eight corners.
        rows = ok.nonzero().flatten()
        if len(rows):
            col = x[rows].index_select(1, self.corners).view(-1, 8, 3)
            cp = self.rank[(1 << col).sum(2)]
            ep = w[rows, :12]
            a, b = self.corner_pairs
            i, j = self.edge_pairs
            ok[rows] = ((cp[:, a] > cp[:, b]).sum(1) % 2) == (
                (ep[:, i] > ep[:, j]).sum(1) % 2
            )
        return ok
