"""Offer both equators to a single P search after five-layer D or projected C.

The split fixes R/L, but either of the remaining axes can become U/D.
A spatial reframe interchanges their roles, preserves the split and conjugates
G onto G. It changes which four edges must be paired before entering E. No
turn is inserted and each E exit is restored to the original frame before Z.
"""

import numpy as np
import torch
from five_relay import Relay


def alternatives(colors):
    """For each original frame return a new frame and the intervening rotation."""
    axes = colors[:, :3] % 3
    # Match the representatives used by Relay.frames. This also makes two
    # equivalent D exits in different incoming frames coincide after expansion.
    targets = (axes[:, None] == (2 - axes[None])).all(2).argmax(1)
    composed = np.take_along_axis(colors[targets], colors.argsort(1), axis=1)
    rotations = (composed[:, None] == colors[None]).all(2).argmax(1)
    if not (
        np.array_equal(axes[targets], 2 - axes)
        and np.array_equal(colors[rotations], composed)
    ):
        raise ValueError("incomplete frame group")
    return targets, rotations


class FramedRelay(Relay):
    """These transitions require origin metadata and recorded spatial frames."""

    metadata: int

    def solve(
        self,
        root,
        width=8192,
        keep=256,
        extra=3,
        cap=36,
        attempts=2,
        labels=0,
        shared=False,
        frames=True,
        price=0.55,
        refine=False,
        handoff=0.0,
    ):
        if not frames or self.metadata != 1:
            raise ValueError("use a framed five-layer search or call through Orbits")
        return super().solve(
            root,
            width,
            keep,
            extra,
            cap,
            attempts,
            labels,
            shared,
            frames,
            price,
            refine,
            handoff,
        )


class Dual(FramedRelay):
    """Wrap a framed five-layer solver or the relay passed to six-layer Orbits."""

    def __init__(self, base, n):
        if n not in (5, 6):
            raise ValueError("expected five or six layers")
        super().__init__(base.idx, base.models, base.final)
        self.base = base
        self.actions = base.actions
        # The six-layer projection records two origin bytes before its frame.
        self.metadata = 1 if n == 5 else 3
        dev = self.idx.device
        targets, rotations = alternatives(self.idx.cube.colors)
        self.target = torch.tensor(targets, device=dev)
        self.rotation = torch.tensor(rotations, device=dev)
        self.locations = self.stickers.argsort(1)
        self.forward = self.unmove.long().argsort(1).byte()

    def expand(self, source):
        x, labels, paths, cost = source
        before = paths[:, -1].long()
        change = self.rotation[before]
        moved = x.gather(1, self.locations[change])
        alt = self.colors[change].gather(1, moved.long())
        trace = paths.clone()
        trace[:, : -self.metadata] = self.forward[change].gather(
            1, paths[:, : -self.metadata].long()
        )
        trace[:, -1] = self.target[before].byte()

        # Deduplicate identical stickers at minimum total cost. A hash tie alone
        # does not suppress a candidate. Keep the original first on cost ties.
        x = torch.cat((x, alt))
        paths = torch.cat((paths, trace))
        cost = cost.repeat(2)
        order = cost.argsort(stable=True)
        rows = order[self.idx.hash(x)[order].argsort(stable=True)]
        take = torch.ones_like(rows, dtype=torch.bool)
        take[1:] = (x[rows[1:]] != x[rows[:-1]]).any(1)
        use = torch.zeros_like(take)
        use[rows] = take
        keep = order[use[order]]
        # C's orientation labels are local to the old frame. P/E read actual
        # sticker relations, and all split exits have even wing permutation.
        return x[keep], labels.new_zeros(len(keep)), paths[keep], cost[keep]

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "p":
            count = len(source[0])
            source = self.expand(source)
            stats["equators"] = [count, len(source[0])]
        return self.base.transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )
