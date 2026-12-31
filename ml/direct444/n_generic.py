"""Neural centre preparation for arbitrary sizes, via nested layer selections."""

from copy import copy

import numpy as np
import torch
from five_relay import Relay
from five_stages import IDS, WINGS5
from n_band import ACTIONS, Band
from n_front import Front, FullIndex, colour_choices, diversify, same_axes
from n_geometry import Geometry


def layers(n, *positions, middle=False):
    a = [0, *positions]
    return a + ([(n - 1) // 2] if middle else []) + [n - 1 - i for i in reversed(a)]


def steps(n, joint=False):
    """First the two axis passes, then matching from the rim inwards."""
    first = n // 2 - 1
    for axis in (0, 1):
        for a in range(first - 1, 0, -1):
            for b in range(first, a, -1):
                odd = n % 2 == 1 or b < first
                key = "u" if axis else "l"
                yield key, layers(n, a, b, middle=odd)
            yield "b" if axis else "a", layers(n, a, middle=True)
    for a in range(1, first):
        if joint and n % 2 == 0 and a == first - 1:
            yield "t", layers(n, a, a + 1)
            return
        for b in range(first, a + 1, -1):
            odd = n % 2 == 1 or b < first
            which = layers(n, a, a + 1, b, middle=odd)
            yield str(len(which)), which
        yield "q", layers(n, a, a + 1, middle=n % 2 == 1 or a + 1 < first)
    if n % 2 == 0:
        yield "r", layers(n, first - 1, first)


class Rows(Relay):
    def __init__(self, n, dev, file):
        g = Geometry(n)
        self.idx = FullIndex(g, dev)
        key = str(n)
        with np.load(file, allow_pickle=False) as archive:
            model = Band.load(g, key, archive).to(dev)
        self.models = {key: model.bfloat16() if dev == "cuda" else model}
        self.actions = {key: ACTIONS}
        self.odd = torch.zeros(72, dtype=torch.long, device=dev)
        moves = np.arange(72)
        self.idx.inv = torch.tensor(
            np.r_[moves // 3 * 3 + 2 - moves % 3, 0], device=dev
        )
        face = moves // 3
        legal = np.vstack(
            (
                (face[:, None] % 3 != face % 3) | (face[:, None] < face),
                np.ones(72, bool),
            )
        )
        self.allowed = {
            key: torch.tensor(legal & np.isin(moves, ACTIONS)[None], device=dev)
        }


class FreeSign:
    """An inner orbit can change sign again during the next outer row."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x, parity):
        return self.model(x, parity)

    def done(self, x, parity):
        return self.model.done(x, torch.zeros_like(parity))


class Generic:
    waves = False
    progress = False
    lift_seed = 5171401

    def __init__(self, g, relay, folder, restarts=0):
        self.restarts = restarts
        self.free_axes = False
        self.delay_sign = False
        self.pool = 512
        self.joint = False
        self.staged = False
        n = g.n
        self.g = g
        self.dev = dev = relay.idx.device
        self.frames = relay.frames
        self.engines = {5: relay}
        self.engines.update(
            {i: Front(Geometry(i), relay, folder / f"model{i}.npz") for i in (6, 7)}
        )
        self.engines.update({i: Rows(i, dev, folder / "bands.npz") for i in (8, 9)})
        self.pad = len(g.perm)
        self.moves = torch.tensor(
            np.vstack((g.perm, np.arange(len(g.home)))), device=dev
        )
        self.stickers = torch.tensor(g.frames, device=dev)
        self.colors = torch.tensor(g.colors, device=dev)
        m = np.arange(self.pad)
        rot = 18 * (m // 18) + 3 * g.colors[:, m // 3 % 6] + m % 3
        self.undo = torch.tensor(
            np.column_stack((rot.argsort(1), np.full(24, self.pad))), device=dev
        )
        self.read = {
            k: torch.tensor(g.project(k)[WINGS5.T.ravel()], device=dev)
            for k in range(1, n // 2)
        }
        self.ids = torch.tensor(IDS, device=dev)
        self.tri = torch.tensor(np.stack(np.triu_indices(24, 1)), device=dev)
        self.centres = torch.tensor(g.grid[:, 1:-1, 1:-1].ravel(), device=dev)
        self.target = torch.tensor(g.home, device=dev)[self.centres] % 3

    def sign(self, x, k):
        a, b = x.index_select(1, self.read[k]).chunk(2, 1)
        w = self.ids[(6 * a + b).long()]
        return (w.index_select(1, self.tri[0]) > w.index_select(1, self.tri[1])).sum(
            1
        ) % 2

    def step(self, source, key, which, width, keep, stats, cap):
        n = len(which)
        eng = self.engines[n]
        if self.delay_sign and key in ("b", "u") and which[1] > 1:
            eng = copy(eng)
            eng.models = {**eng.models, key: FreeSign(eng.models[key])}
        dev = self.dev
        full, paths, cost, frames = source
        indices = torch.tensor(self.g.grid[:, which][:, :, which].ravel(), device=dev)
        x = full.index_select(1, indices)
        parity = torch.zeros_like(cost)
        if key == "u":
            parity = self.sign(full, which[2]) * 2
        if key == "b":
            parity = self.sign(full, which[1])
        pad = len(eng.idx.moves)
        start = cost[0]
        offset = cost - start
        trace = torch.full(
            (len(cost), int(offset.max()) + cap + 2), pad, dtype=torch.uint8, device=dev
        )
        ids = torch.arange(len(cost), device=dev)
        trace[:, -2] = (ids // 256).byte()
        trace[:, -1] = ids.byte()
        label = key + ":" + str(which[1 : n // 2])
        local = {"evals": 0}
        init = (x, parity, trace, offset)
        if self.waves:
            from six_waves import waves

            result = waves(eng, init, key, width, keep, 4, cap, local)
        else:
            result = eng.transition(init, key, width, keep, 4, cap, local, 0.9)
        if result is None:
            stats.setdefault("retried", []).append(label)
            result = eng.transition(
                init, key, min(262144, width * 2), keep, 4, cap, local, 0.12
            )
        if result is None and self.restarts:
            result = diversify(eng, init, key, width, keep, cap, local, self.restarts)
            stats.setdefault("restarts", {})[label] = local["restarts"]
        stats["evals"] += local["evals"]
        if result is None:
            stats["failed"] = label
            return None
        x, _, trace, cost = result
        ids = 256 * trace[:, -2].long() + trace[:, -1].long()
        moves = trace[:, : int(cost.max())].long()
        depth = torch.tensor([*which[: n // 2], self.pad // 18], device=dev)
        moves = 18 * depth[moves // 18] + moves % 18
        full = full[ids]
        for m in moves.T:
            full = full.gather(1, self.moves[m])
        # Only the selected central column may be one side of an even
        # middle band. It must agree in the colours used by this stage.
        projected = full.index_select(1, indices)
        if key in "ablu":
            axis = 1 if key in "al" else 0
            same = (x % 3 == axis) == (projected % 3 == axis)
        else:
            same = x == projected
        if n % 2 and self.g.n % 2 == 0:
            # The projection's middle edges and centres need not be
            # identical until their own reduction. Compare active sites.
            relevant = torch.ones((6, n, n), dtype=torch.bool, device=dev)
            mid = n // 2
            relevant[:, mid, :] = False
            relevant[:, :, mid] = False
            same = same[:, relevant.flatten()]
        if not bool(same.all()):
            raise ValueError(f"lift mismatch at {label}")
        stats["steps"].append([label, int(start + cost[0]), len(x)])
        return full, torch.cat((paths[ids], moves), 1), cost + start, frames[ids]

    def prepare(self, root, width, keep, stats, cap=46):
        stats["steps"] = []
        dev = self.dev
        frames = self.frames
        x = torch.tensor(root, device=dev)
        x = self.colors[frames].gather(1, x[self.stickers[frames].argsort(1)].long())
        source: tuple = (
            x,
            torch.empty((len(x), 0), device=dev, dtype=torch.long),
            torch.zeros_like(frames),
            frames,
        )
        staged = False
        if self.free_axes and self.g.n % 2 == 0 and not self.staged:
            source = colour_choices(source, self.colors[self.frames])
        for key, which in steps(self.g.n, self.joint):
            if self.staged and key in "laub":
                continue
            if self.free_axes and key in ("r", "t"):
                source = colour_choices(source, same_axes(self.colors))
            if key not in "laub" and not staged:
                staged = True
                full = source[0]
                axes = (full.index_select(1, self.centres) % 3 == self.target).all(1)
                for k in self.read:
                    axes &= self.sign(full, k) == 0
                good = axes.nonzero().flatten()
                if not len(good):
                    stats["failed"] = "staging"
                    return None
                source = tuple(v[good] for v in source)
            source = self.step(
                source, key, which, width, min(keep, self.pool), stats, cap
            )
            if self.progress and key in ("a", "b", "q"):
                print("row", key, which[1], "evaluations", stats["evals"], flush=True)
            if source is None:
                return None
        x, paths, cost, frames = source
        colors = self.colors[frames].argsort(1).byte()
        x = colors.gather(1, x.gather(1, self.stickers[frames]).long())
        paths = self.undo[frames].gather(1, paths)
        return x, paths, cost
