"""Direct OBTM search on all 150 stickers. The six fixed centres define the frame."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

HOME = np.repeat(np.arange(6, dtype=np.uint8), 25)
MOVES = np.arange(36)
INVERSE = MOVES // 3 * 3 + 2 - MOVES % 3
FACE = MOVES // 3
LEGAL = np.vstack(
    ((FACE[:, None] % 3 != FACE % 3) | (FACE[:, None] < FACE), np.ones(36, bool))
)
CENTRES = np.flatnonzero(np.isin(np.arange(150) % 25, [6, 7, 8, 11, 13, 16, 17, 18]))


class Five:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.names = data["names"]
        self.perm = np.array(data["moves"], np.uint8)
        self.frames = np.array(data["frames"], np.uint8)
        if (
            self.perm.shape != (36, 150)
            or self.frames.shape != (24, 150)
            or not (
                self.perm[MOVES[:, None], self.perm[INVERSE]] == np.arange(150)
            ).all()
            or not (self.perm[:, 12::25] == np.arange(12, 150, 25)).all()
        ):
            raise ValueError("invalid 5x5 geometry")
        self.colors = self.frames[:, ::25] // 25
        membership = self.perm[::3].T != np.arange(150)[:, None]
        _, ids, cnt = np.unique(
            membership, axis=0, return_inverse=True, return_counts=True
        )
        self.edges = np.array(
            [np.flatnonzero(ids.ravel() == i) for i in np.flatnonzero(cnt == 2)]
        )
        if self.edges.shape != (36, 2):
            raise ValueError("expected 36 edge cubies")

    def moves(self, word):
        return [self.names.index(t) for t in word.split()]

    def apply(self, word, state=HOME):
        for m in self.moves(word):
            state = state[self.perm[m]]
        return state

    def verify(self, state, word):
        if not np.array_equal(self.apply(word, state), HOME):
            raise ValueError("failed 150-sticker replay")

    def word(self, moves):
        return " ".join(self.names[int(i)] for i in moves)

    def rotated(self, word):
        m = np.array(self.moves(word), dtype=np.int64)
        return (18 * (m // 18) + 3 * self.colors[:, m // 3 % 6] + m % 3).astype(
            np.uint8
        )


class Residual(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(w, w, bias=False),
            nn.BatchNorm1d(w),
            nn.ReLU(),
            nn.Linear(w, w, bias=False),
            nn.BatchNorm1d(w),
        )

    def forward(self, x):
        return (self.layers(x) + x).relu()


class Net5(nn.Module):
    """Cost and move estimates from colours, centre axes and edge grouping."""

    eye: torch.Tensor
    slots: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor
    axes: torch.Tensor

    def __init__(self, cube, width=768, blocks=4):
        super().__init__()
        self.width = width
        self.blocks = blocks
        self.register_buffer("eye", torch.eye(6), persistent=False)
        self.register_buffer(
            "slots",
            torch.tensor(np.r_[CENTRES, cube.edges.T.ravel()]),
            persistent=False,
        )
        for key, v in zip(("i", "j"), np.triu_indices(36, 1), strict=True):
            self.register_buffer(key, torch.tensor(v), persistent=False)
        self.register_buffer("axes", torch.tensor(HOME[CENTRES] % 3), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(1578, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 39),
        )

    def forward(self, x):
        ct, a, b = x.index_select(1, self.slots).split([48, 36, 36], dim=1)
        edge = 6 * torch.minimum(a, b) + torch.maximum(a, b)
        pairs = edge.index_select(1, self.i) == edge.index_select(1, self.j)
        stickers = self.eye[x.long()].flatten(1)
        z = torch.cat((stickers, ct % 3 == self.axes, pairs), dim=1)
        raw = self.body(z).float()
        return raw[:, 0] * 22 + 27, raw[:, 1] * 13 + 9, raw[:, 2] * 19 + 16, raw[:, 3:]

    def export(self, path):
        with Path(path).open("wb") as f:
            np.savez(
                f,
                width=self.width,
                blocks=self.blocks,
                **{k: v.detach().cpu().numpy() for k, v in self.state_dict().items()},
            )

    @classmethod
    def load(cls, cube, path, device):
        with np.load(path, allow_pickle=False) as data:
            w, b = int(data["width"]), int(data["blocks"])
            if not 0 < w <= 2048 or not 1 <= b <= 12:
                raise ValueError("invalid dimensions")
            model = cls(cube, w, b)
            model.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in model.state_dict()}
            )
        return model.eval().to(device)
