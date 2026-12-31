"""Audit how many label-two examples already admit a T reduction in one turn."""

import torch
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS
from six_deep import Walk


@torch.inference_mode()
def measure(cls, count=16384):
    g = Geometry(6)
    net = Together(g, "t", 32, 1).eval()
    sampler = cls(g, "cpu")
    sampler.length = 2
    x, p, m, d = sampler.draw(count, torch.Generator().manual_seed(932325))
    if not bool((d[count:] == 2).all()):
        raise ValueError("unexpected depth labels")
    pairs = m.view(2, -1)
    trivial = (pairs[1] < 36) & (pairs[0] // 3 % 3 == pairs[1] // 3 % 3)
    x, p = x[count:], p[count:]
    hit = net.done(x, p)
    for k in ACTIONS["q"]:
        if k >= 36:
            hit |= net.done(x[:, sampler.moves[k]], p)
    if not bool(hit[trivial].all()):
        raise ValueError("the commuting shortcut failed")
    return count, int(trivial.sum()), int(hit.sum())


if __name__ == "__main__":
    torch.set_num_threads(2)
    for model in (Backwards, Walk):
        print(model.__name__, measure(model), flush=True)
