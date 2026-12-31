"""Cross the former L/A boundary with all 54 actions and a partial L prefix."""

import torch
from six_order import Reduced


def rewind(engine, source, steps):
    x, signs, paths, cost = source
    paths = paths.clone()
    rows = torch.arange(len(cost), device=cost.device)
    for _ in range(steps):
        alive = cost > 0
        col = (cost - 1).clamp_min(0)
        last = paths[rows, col].long()
        inv = engine.idx.inv[last]
        x = torch.where(alive[:, None], x.gather(1, engine.idx.moves[inv]), x)
        signs = signs ^ (engine.odd[inv] * alive.long())
        paths[rows, col] = 54
        cost = cost - alive.long()
    # Many L exits share the same prefix. Keep a shortest path for each
    # actual state. The associated frame must stay with that path.
    _, ids = torch.unique(x, dim=0, return_inverse=True)
    order = cost.argsort(stable=True)
    first = torch.full_like(cost, len(x))
    first.scatter_reduce_(0, ids[order], rows, "amin")
    use = order[first[first < len(x)].sort().values]
    return tuple(v[use] for v in (x, signs, paths, cost))


class Return(Reduced):
    def install(self, initial, steps):
        if self.keys != "lut":
            raise ValueError("the joint first-axis model must be loaded first")
        self.models["a"] = self.models["l"]
        self.models["l"] = initial
        self.actions = {**self.actions, "a": self.actions["l"]}
        self.allowed["a"] = self.allowed["l"]
        self.keys = "laut"
        self.steps = steps

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "a" and self.steps and price >= 0.5:
            source = rewind(self, source, self.steps)
            stats["rewound"] = len(source[0])
        return super().transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )
