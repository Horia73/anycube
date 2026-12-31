"""Identify six-layer beam duplicates under stage-preserving spatial and colour rotations.

The retained state, trace, frame, last turn and signs are never rewritten. Quotient
keys affect beam pruning only. The final result is still replayed on all 216 sites.
"""

import numpy as np
import torch
from five_stages import WINGS5
from n_front import Front, FullIndex
from n_relax import configure
from n_solve import Orbits


def groups(g, key):
    """Pairs (location gather, permitted colour maps) preserving this target."""
    if g.n != 6 or key not in ("l", "a", "u", "b", "t"):
        raise ValueError("expected one of the five six-layer subgoals")
    # Before U we can still exchange the two non-R/L axes. U and B distinguish
    # all axes. T fixes centre colours and therefore couples the two rotations.
    if key in ("l", "a"):
        free = np.flatnonzero(g.colors[:, 1] % 3 == 1)
    else:
        free = np.flatnonzero((g.colors % 3 == np.arange(6) % 3).all(1))
    if key != "t":
        return [(int(f), free) for f in free]
    inverse = {tuple(c): j for j, c in enumerate(g.colors)}
    return [(int(f), np.array([inverse[tuple(g.colors[f].argsort())]])) for f in free]


class Representatives:
    """Choose one orientation by three ordered wing colours, hash every sticker.

    Equal anchor triples can break ties differently on equivalent inputs.
    This only misses an opportunity to merge them, because the anchor code
    itself is never used for duplicate elimination.
    """

    def __init__(self, g, key, device):
        options = groups(g, key)
        self.count = len(options)
        self.frames = torch.tensor(g.frames, device=device, dtype=torch.long)
        self.colors = torch.tensor(g.colors, device=device, dtype=torch.uint8)
        # One directed wing on each of three distinct edge slots. Ordered
        # colour pairs identify physical wings, so colour-map ties are rare.
        sites = g.project(1)[WINGS5[[0, 5, 10]]].ravel()
        read = [g.frames[f, sites] for f, _ in options]
        self.read = torch.tensor(np.concatenate(read), device=device, dtype=torch.long)
        self.offset = torch.arange(self.count, device=device, dtype=torch.int32) * 6**6

        # A table of 6^6 possible inputs, computed once per permitted frame.
        # The high bits encode the recoloured anchor and the low ten bits
        # carry location and colour-map indices through a single reduction.
        powers = 6 ** np.arange(5, -1, -1)
        raw = np.arange(6**6)[:, None] // powers % 6
        cache: dict[tuple[int, ...], np.ndarray] = {}
        rows = []
        for f, choices in options:
            ids = tuple(choices.tolist())
            if ids not in cache:
                cache[ids] = np.minimum.reduce(
                    [(g.colors[c][raw] @ powers) * 1024 + c for c in ids]
                )
            rows.append(cache[ids] + 32 * f)
        self.select = torch.tensor(
            np.concatenate(rows), dtype=torch.int32, device=device
        )

    def maps(self, x):
        a, b, c, d, e, f = (
            x.index_select(1, self.read).view(len(x), self.count, 6).unbind(2)
        )
        # Every two-digit piece fits in a byte; the full base-six index does not.
        i = (
            (6 * a + b).int() * 1296
            + (6 * c + d).int() * 36
            + (6 * e + f)
            + self.offset
        )
        code = self.select[i].amin(1)
        return (code >> 5) & 31, code & 31

    def __call__(self, x):
        f, c = self.maps(x)
        placed = x.gather(1, self.frames[f])
        return self.colors[c].gather(1, placed.long())


class OrbitIndex(FullIndex):
    def __init__(self, g, device):
        super().__init__(g, device)
        self.by_stage = {k: Representatives(g, k, device) for k in ("l", "u", "t")}
        self.by_stage.update(a=self.by_stage["l"], b=self.by_stage["u"])
        self.stage = "l"

    def hash(self, states):
        return super().hash(self.by_stage[self.stage](states))


class Reduced(Front):
    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        self.idx.stage = key
        return super().transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )


def build(folder, g, common, factory=Reduced):
    """Reproduce the factor control with orbit-aware duplicate rejection."""
    if g.n != 6:
        raise ValueError("use six layers")
    front = factory(g, common, folder / "model6.npz", restarts=4)
    configure(folder, g, "axes,joint,factor", {"models": {}}, front)
    front.idx = OrbitIndex(g, common.idx.device)
    return Orbits(g, common, front)
