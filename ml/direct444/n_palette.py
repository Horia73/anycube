"""On 6x6, select U/D versus F/B after R/L placement. Experimental variants only."""

import numpy as np
import torch
from n_front import colour_choices


def palettes(colors):
    """Three ways to choose R/L, then two ways to choose U/D, all proper."""
    first = []
    for axis in range(3):
        first.append(np.flatnonzero(colors[:, axis] % 3 == 1)[0])
    identity = np.flatnonzero((colors == np.arange(6)).all(1))[0]
    swap = np.flatnonzero((colors[:, 1] == 1) & (colors[:, 0] % 3 == 2))[0]
    return np.array(first), np.array([identity, swap])


def coverage(x, colors):
    """Count distinct full states modulo rotations fixing the R/L axis."""
    group = colors[colors[:, 1] % 3 == 1].astype(np.uint8)
    both: dict[bytes, set[bytes]] = {}
    for y in x:
        key = min(row.tobytes() for row in group[:, y])
        both.setdefault(key, set()).add(np.packbits(y % 3 == 0).tobytes())
    return [len(x), len(both), sum(len(a) == 2 for a in both.values())]


class Palette:
    def __init__(self, g, dev, mode):
        if g.n != 6 or mode not in ("observe", "expand", "factor"):
            raise ValueError("the palette probe expects a six-layer search")
        self.colors, self.mode = g.colors, mode
        one, two = palettes(g.colors)
        self.first, self.second = (
            torch.tensor(g.colors[ids], dtype=torch.uint8, device=dev)
            for ids in (one, two)
        )

    def roots(self, default):
        return self.first if self.mode == "factor" else default

    def choose(self, source, stats):
        stats["palette"] = coverage(source[0].cpu().numpy(), self.colors)
        if self.mode == "observe":
            return source
        return colour_choices(source, self.second)
