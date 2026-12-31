"""Neural 5x5 subgoals. Each network uses only the pieces relevant to its task."""

import numpy as np
import torch
from five import CENTRES, HOME, MOVES, Residual
from torch import nn

# Direction of each wing. Reading the two colours in this order identifies
# all 24 pieces uniquely. Consecutive sets of 12 are the two wing halves.
WINGS5 = np.array(
    [
        [21, 51],
        [5, 101],
        [3, 126],
        [19, 26],
        [96, 148],
        [80, 123],
        [78, 73],
        [94, 48],
        [119, 65],
        [105, 134],
        [44, 140],
        [30, 59],
        [53, 23],
        [103, 15],
        [128, 1],
        [28, 9],
        [146, 98],
        [121, 90],
        [71, 76],
        [46, 84],
        [55, 109],
        [144, 115],
        [130, 34],
        [69, 40],
    ]
)
MID = (WINGS5[:12] + WINGS5[12:, ::-1]) // 2
READ = np.concatenate((WINGS5, MID)).T.ravel()
IDS = np.full(36, 255, np.uint8)
IDS[6 * HOME[WINGS5[:, 0]] + HOME[WINGS5[:, 1]]] = np.arange(24)
RL = CENTRES[HOME[CENTRES] % 3 == 1]
SIDE = CENTRES[HOME[CENTRES] % 3 != 0]
UD = CENTRES[HOME[CENTRES] % 3 == 0]
WIDE_Q = (MOVES >= 18) & (MOVES % 3 != 1)
B = [0, 1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17, 19, 25, 28, 34, 21, 22, 23, 30, 31, 32]
H = [*range(18), 19, 22, 25, 28, 31, 34]
G = [0, 1, 2, 6, 7, 8, 9, 10, 11, 15, 16, 17, 4, 13, 19, 22, 25, 28, 31, 34]
E = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16, 22, 25, 31, 34]
ACTIONS = {"a": list(range(36)), "b": B, "c": H, "p": G, "e": E}
STEPS = {"a": 16, "b": 16, "c": 18, "p": 23, "e": 24}
SITES = {
    "a": CENTRES,
    "b": np.sort(np.r_[UD, CENTRES[HOME[CENTRES] % 3 == 2]]),
    "c": RL,
    "p": SIDE,
    "e": CENTRES,
    "z": CENTRES,
}
DIM = {"a": 48, "b": 40, "c": 56, "p": 344, "e": 208, "z": 672}


def wing_sign(x):
    a, b = x[WINGS5].T
    perm = IDS[6 * a + b]
    if not np.array_equal(np.sort(perm), np.arange(24)):
        raise ValueError("invalid wing permutation")
    return int(np.triu(perm[:, None] > perm, 1).sum() % 2)


def center_orbit(cube, sites, actions):
    perm = cube.perm[actions][:, sites]
    indices = np.searchsorted(sites, perm)
    if not np.array_equal(sites[indices], perm):
        raise ValueError("moves leave centre subset")
    seen = {tuple(HOME[sites])}
    todo = list(seen)
    while todo:
        for x in np.array(todo.pop())[indices]:
            key = tuple(x)
            if key not in seen:
                seen.add(key)
                todo.append(key)
    return np.array(sorted(seen), np.uint8)


class Stage(nn.Module):
    sites: torch.Tensor
    ids: torch.Tensor
    read: torch.Tensor
    target: torch.Tensor
    weights: torch.Tensor
    accept: torch.Tensor
    pieces: torch.Tensor
    turns: torch.Tensor
    pair: torch.Tensor
    eye: torch.Tensor

    def __init__(self, cube, key, width=512, blocks=3):
        super().__init__()
        self.key = key
        self.width = width
        self.blocks = blocks
        sites = SITES[key]
        for name, value in (
            ("wings", WINGS5.ravel()),
            ("mids", np.r_[MID, MID[:, ::-1]].ravel()),
            ("read", READ),
            ("ids", IDS),
            ("sites", sites),
            ("target", HOME[sites]),
            ("weights", 1 << np.arange(len(sites))),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        if key in ("c", "p"):
            states = center_orbit(cube, sites, G if key == "c" else E)
            mask = ((states < 3) * (1 << np.arange(len(sites)))).sum(1)
            self.register_buffer(
                "accept", torch.tensor(np.unique(mask)), persistent=False
            )
        if key == "z":
            active = cube.perm[::3].T != np.arange(150)[:, None]
            _, group, count = np.unique(
                active, axis=0, return_inverse=True, return_counts=True
            )
            corners = np.stack(
                [
                    np.flatnonzero(group.ravel() == i)[:2]
                    for i in np.flatnonzero(count == 3)
                ]
            )
            pieces = np.concatenate((MID, corners))
            colors = HOME[cube.frames[:, pieces]]
            codes = 6 * colors[:, :, 0] + colors[:, :, 1]
            table = np.full((20, 36), 24, dtype=np.uint8)
            table[np.arange(20), codes] = np.arange(24)[:, None]
            if ((table < 24).sum(1) != 24).any():
                raise ValueError("ambiguous piece frame")
            self.register_buffer(
                "pieces", torch.tensor(pieces.T.ravel()), persistent=False
            )
            self.register_buffer("turns", torch.tensor(table), persistent=False)
            self.register_buffer(
                "pair", torch.tensor(np.stack(np.triu_indices(20, 1))), persistent=False
            )
            self.register_buffer(
                "eye", torch.eye(24, dtype=torch.bool), persistent=False
            )
        self.body = nn.Sequential(
            nn.Linear(DIM[key], width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 37),
        )

    @staticmethod
    def assigned_low(codes, labels):
        # A bit swaps both wings and the middle-edge orientation of one
        # colour pair. An even number of swaps preserves both parities.
        swap = ((labels[:, None] >> (codes.long() % 12)) & 1).bool()
        return (codes < 12) ^ swap

    def features(self, x, parity):
        if self.key == "z":
            a, b = x.index_select(1, self.pieces).chunk(2, 1)
            rot = self.turns.gather(1, (6 * a + b).long().T).T
            pairs = rot.index_select(1, self.pair[0]) == rot.index_select(
                1, self.pair[1]
            )
            return torch.cat(
                (self.eye[rot.long()].flatten(1), pairs, pairs[:, :2] & False), dim=1
            )
        ct = x.index_select(1, self.sites)
        if self.key == "a":
            return ct % 3 == 1
        if self.key == "b":
            return torch.cat((ct % 3 == 0, parity[:, None].bool().expand(-1, 8)), dim=1)
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()]
        if self.key == "c":
            low = self.assigned_low(codes, parity)
            return torch.cat((ct < 3, low, low[:, :4] & False), 1)
        first, other, mid = (codes % 12).chunk(3, 1)
        w = torch.cat((first, other), 1)
        proper = w == mid.repeat(1, 2)
        if self.key == "e":
            w = torch.cat((first[:, :8], other[:, :8]), 1)
            mid = mid[:, :8]
            proper = torch.cat((proper, proper[:, :8] & False), 1)
        pairs = w[:, :, None] == mid[:, None, :]
        return torch.cat((ct < 3, pairs.flatten(1), proper), 1)

    def done(self, x, parity):
        if self.key == "z":
            raise ValueError("check every sticker for the final search")
        ct = x.index_select(1, self.sites)
        if self.key == "a":
            return ((ct % 3 == 1) == (self.target % 3 == 1)).all(1)
        if self.key == "b":
            return (ct % 3 == self.target % 3).all(1) & (parity == 0)
        if self.key == "e":
            return (ct == self.target).all(1) & (
                x.index_select(1, self.wings) == x.index_select(1, self.mids)
            ).all(1)
        mask = ((ct < 3) * self.weights).sum(1)
        ok = (
            self.accept[
                torch.searchsorted(self.accept, mask).clamp_max_(len(self.accept) - 1)
            ]
            == mask
        )
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()]
        low, high, mid = codes.chunk(3, 1)
        if self.key == "c":
            lo, hi, md = self.assigned_low(codes, parity).chunk(3, 1)
            return ok & lo.all(1) & (~hi).all(1) & md.all(1)
        return (
            ok
            & (low[:, 8:] == mid[:, 8:]).all(1)
            & (high[:, 8:] == (mid[:, 8:] + 12) % 24).all(1)
        )

    def forward(self, x, parity):
        z = self.features(x, parity)
        raw = self.body(z.to(dtype=self.body[0].weight.dtype)).float()
        return raw[:, 0] * 6 + 8, raw[:, 1:]

    def export(self, archive):
        archive[self.key + "_dimensions"] = np.array([self.width, self.blocks])
        for k, v in self.state_dict().items():
            archive[self.key + "_" + k] = v.detach().cpu().numpy()

    @classmethod
    def load(cls, cube, key, archive):
        w, b = map(int, archive[key + "_dimensions"])
        if not (16 <= w <= 2048 and 1 <= b <= 8):
            raise ValueError("bad dimensions")
        model = cls(cube, key, w, b)
        model.load_state_dict(
            {k: torch.from_numpy(archive[key + "_" + k]) for k in model.state_dict()}
        )
        return model.eval()
