"""Defer the outer X-centre orbit and outer-wing parity from U to projected D.

A 6x6 has four centre orbits. U fixes both oblique orbits and the inner X
centres on their axes, and keeps R/L everywhere. All T actions preserve this
weaker condition. The T network never reads the outer X or the outer wings.
After the actual inner reduction, the projected 5x5 D network can move those
remaining pieces while also choosing the first edge partition.
"""

from copy import copy

import numpy as np
import torch
from five_flex import make_search
from n_model import ACTIONS, layout
from n_solve import Orbits
from six_axes_joint import JointAxes


class Deferred:
    """Test the reduced goal on physical states, with an optional masked heuristic."""

    def __init__(self, g, model, device, limit=16, mask=False):
        if g.n != 6 or not 0 <= limit <= 16:
            raise ValueError("use a 6x6 and an outer X error budget from 0 to 16")
        self.model, self.limit, self.masked = model, limit, mask
        inner, strips, _ = layout(g)
        fixed = np.r_[inner, strips.ravel()]
        outer = g.grid[:, [1, 4]][:, :, [1, 4]].ravel()
        # Verify the missing orbit really is closed under every physical move.
        if not np.all(np.sort(g.perm[:, outer], axis=1) == outer):
            raise ValueError("outer X centres must form a closed orbit")
        self.fixed = torch.tensor(fixed, device=device)
        self.outer = torch.tensor(outer, device=device)
        self.target = torch.tensor(g.home[fixed] % 3, device=device)
        self.axes = torch.tensor(g.home[outer] % 3, device=device)
        self.home = torch.tensor(g.home, device=device)
        self.mask = torch.tensor(np.isin(np.arange(len(g.home)), outer), device=device)

    def done(self, x, parity):
        core = x.index_select(1, self.fixed) % 3
        axes = x.index_select(1, self.outer) % 3
        rl = ((axes == 1) == (self.axes == 1)).all(1)
        good = (core == self.target).all(1) & rl & ((parity & 2) == 0)
        if self.limit < 16:
            good &= (axes != self.axes).sum(1) <= self.limit
        return good

    def __call__(self, x, parity):
        if not self.masked:
            return self.model(x, parity)
        # The model accepts a synthetic solved orbit. Preserve the actual wing
        # sign in the beam and recompute it on the real projection before D.
        clean = torch.where(self.mask, self.home, x)
        return self.model(clean, parity & 2)


def configure(engine, folder, limit=16, mask=False):
    """Return a separate 6x6 solver from an axes-sym or adapted U/T engine."""
    front = copy(engine.front)
    if (
        engine.g.n != 6
        or engine.bridge is not None
        or front.keys != "laut"
        or not isinstance(front.models["u"], JointAxes)
        or front.actions["t"] != ACTIONS["q"]
    ):
        raise ValueError("jump needs the six-layer joint U and regular T search")
    front.idx = copy(front.idx)
    u = Deferred(engine.g, front.models["u"], front.idx.device, limit, mask)
    front.models = {**front.models, "u": u}
    bridge = make_search(folder, engine.relay, "joint")
    # Orbits.reduce chooses an R/L-aligned frame, reads the actual projected
    # outer-wing sign and uses D,P,E rather than labelling an unstaged C root.
    return Orbits(engine.g, engine.relay, front, bridge)
