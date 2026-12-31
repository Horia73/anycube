"""Neural 4x4 prefixes with an optional specialist and a shared outer search."""

import numpy as np
import torch
from cube import INVERSE, SOLVED
from cuda444.g2geom import CT
from finish import CORNERS, WINGS, Pool, unpack


class MiddleGuide:
    """Apply the middle guide only on its training domain."""

    def __init__(self, opening, middle, through=25, split=False):
        self.opening = opening
        self.middle = middle
        self.through = through
        self.split = split
        self.centres = torch.tensor(CT, device=next(opening.parameters()).device)

    def __call__(self, x, parity, depth, other, goal):
        q, w, policy = self.opening(x, parity)
        if self.middle is not None and depth >= 10:
            c = (x.index_select(1, self.centres) % 3).reshape(-1, 3, 8)
            ready = ((c == c[:, :, :1]).all((1, 2))) & (parity == 0)
            _, d, turns = self.middle(x, parity)
            w = torch.where(ready, d, w)
            policy = torch.where(ready[:, None], turns, policy)
        if depth < 15:
            return 0.65 * q + 0.35 * w, policy
        value = 0.35 * q + 0.65 * w
        if self.split:
            # At this stage the goal is a reduction. The next solver
            # charges its full prefix length before doing any outer work.
            return value, policy
        ratio = (depth - 14) / (self.through - 13)
        v, l = other(x, goal)
        return (1 - ratio) * value + ratio * v, (1 - ratio) * policy + ratio * l


class Collector:
    """Transfer compact candidates for full reduction and parity checks."""

    radius = 0

    def __init__(self, device, cap=8192):
        self.ct = torch.tensor(CT, device=device)
        self.w0 = torch.tensor(WINGS[:12].ravel(), device=device)
        self.w1 = torch.tensor(WINGS[12:, ::-1].ravel(), device=device)
        self.cap = cap
        self.layers = []

    def __call__(self, z, y, budget):
        return []

    def grouped(self, x):
        c = x.index_select(1, self.ct).reshape(-1, 6, 4)
        paired = (x.index_select(1, self.w0) == x.index_select(1, self.w1)).all(1)
        return (c == c[:, :, :1]).all((1, 2)) & paired

    def collect(self, x, paths):
        depth = paths.shape[1]
        grouped = self.grouped(x)
        ids = grouped.nonzero().flatten()[: self.cap]
        if len(ids):
            self.layers.append((depth, x[ids], paths[ids]))
        # Retire grouping hits here. The parity check below may reject a
        # grouping that needs more wide turns. The search is incomplete.
        return grouped


def parity(a):
    i, j = np.triu_indices(a.shape[1], 1)
    return ((a[:, i] > a[:, j]).sum(1) % 2).astype(np.uint8)


def convert(cube, x):
    """Check all six centre colours, oriented pieces and both 3x3 parities."""
    colors = x[:, 5::16]
    choice = (colors[:, None, :] == cube.colors[None]).all(2)
    ok = choice.any(1)
    home = np.take_along_axis(colors.argsort(1), x, axis=1).astype(np.uint8)
    lut = np.full(216, 255, np.uint8)
    corners = np.concatenate([np.roll(SOLVED[CORNERS], k, axis=1) for k in range(3)])
    lut[corners @ np.array([36, 6, 1])] = np.arange(24)
    cp = lut[home[:, CORNERS] @ np.array([36, 6, 1])]
    lut = np.full(36, 255, np.uint8)
    lut[SOLVED[WINGS] @ np.array([6, 1])] = np.arange(24)
    ep = lut[home[:, WINGS[:12]] @ np.array([6, 1])]
    ok &= (cp < 24).all(1) & (ep < 24).all(1)
    ok &= (np.sort(cp % 8, axis=1) == np.arange(8)).all(1)
    ok &= (np.sort(ep % 12, axis=1) == np.arange(12)).all(1)
    ok &= (parity(cp % 8) == parity(ep % 12)) & (((ep // 12).sum(1) % 2) == 0)
    ok &= ((cp // 8).sum(1) % 3) == 0
    packed = np.column_stack([cp, ep])
    ids = np.flatnonzero(ok)
    keep = (unpack(packed[ids], False) == home[ids]).all(1)
    return ids[keep], packed[ids[keep]]


class Roots(Pool):
    """Keep anchored paths and map the external solver's turns back to the input."""

    def __init__(self, cube, state, frame, layers, *, layer_frames=None):
        self.state = state
        self.frame = frame
        rows = []
        paths = []
        frames = []
        if not layers:
            raise ValueError("empty layers")
        if layer_frames is None:
            layer_frames = [frame] * len(layers)
        last = layers[-1][0]
        for (depth, x, word), origin_frame in zip(layers, layer_frames, strict=True):
            take, data = convert(cube, x.cpu().numpy())
            if not len(take):
                continue
            row = np.zeros((len(data), 48), np.uint8)
            row[:, 0] = depth
            row[:, 28:] = data
            rows.append(row)
            frames.append(np.full(len(data), origin_frame, np.uint8))
            path = np.zeros((len(data), last), np.uint8)
            path[:, :depth] = word.cpu().numpy()[take]
            paths.append(path)
        if not rows:
            raise ValueError("no valid reductions")
        arr = np.concatenate(rows)
        ids = np.unique(
            np.ascontiguousarray(arr[:, 28:]).view("V20"), return_index=True
        )[1]
        ids.sort()
        self.rows = arr[ids]
        self.paths = np.concatenate(paths)[ids]
        self.origin_frames = np.concatenate(frames)[ids]
        lengths = self.rows[:, 0]
        if np.any(lengths[1:] < lengths[:-1]):
            raise ValueError("unsorted lengths")
        self.first, self.last = int(lengths[0]), int(lengths[-1])
        self.ends = lengths.searchsorted(np.arange(self.last + 2))

    def word(self, cube, origin, tail, reverse):
        if reverse:
            tail = [int(INVERSE[m]) for m in reversed(tail)]
        frame = int(self.origin_frames[origin])
        path = self.paths[origin, : self.rows[origin, 0]]
        prefix = cube.format(path, frame)
        for move in path:
            frame = int(cube.compose[frame, cube.correction[move]])
        end = " ".join(
            cube.names[int(cube.colors[frame, m // 3]) * 3 + m % 3] for m in tail
        )
        result = (prefix + " " + end).strip()
        cube.verify(self.state, result)
        return result
