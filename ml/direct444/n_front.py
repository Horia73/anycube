"""Neural preparation of the two wing orbits on 6x6 and 7x7."""

import math

import numpy as np
import torch
from five_relay import Relay
from five_search import Index
from n_model import ACTIONS, ALL, INVERSE, SIGN, Inner


def colour_choices(source, palette):
    """Relabel colours by proper rotations while keeping coordinates fixed.

    Only valid for even cubes. The final replay accepts any proper solved
    orientation. The moves need no change under a colour permutation.
    """
    x, *rest = source
    rows = len(palette)
    colors = palette.repeat(len(x), 1)
    states = colors.gather(1, x.repeat_interleave(rows, dim=0).long())
    return (states, *(a.repeat_interleave(rows, dim=0) for a in rest))


def same_axes(colors):
    return colors[(colors % 3 == torch.arange(6, device=colors.device) % 3).all(1)]


def diversify(eng, source, key, width, keep, cap, stats, rounds):
    """Re-enter a failed search from several legal continuations per root.

    Every extra turn is written to the returned path and charged to its cost.
    """
    initial, signs, paths, costs = source
    dev = initial.device
    rng = torch.Generator(device=dev).manual_seed(88736 + ord(key) + len(initial))
    allowed = torch.tensor(eng.actions[key], device=dev)
    count = max(4096, len(initial))
    ids = torch.arange(count, device=dev) % len(initial)
    for restart in range(rounds):
        x, p, trace, cost = initial[ids], signs[ids], paths[ids], costs[ids]
        turns = min(cap - 1, 2 + restart)
        choices = torch.randint(len(allowed), (turns, count), generator=rng, device=dev)
        for m in allowed[choices]:
            x = x.gather(1, eng.idx.moves[m])
            p = p ^ eng.odd[m]
            trace.scatter_(1, cost[:, None], m.byte()[:, None])
            cost = cost + 1
        stats["restarts"] = restart + 1
        result = eng.transition(
            (x, p, trace, cost), key, width, keep, 4, cap - turns, stats, 0.22
        )
        if result is not None:
            return result
    return None


class FullIndex(Index):
    def __init__(self, g, device):
        self.device = device
        self.moves = torch.tensor(g.perm, device=device, dtype=torch.long)
        self.inv = torch.tensor(np.r_[INVERSE, 0], device=device)
        self.weights = torch.tensor(
            np.random.default_rng(625).integers(
                1, 2**61, size=len(g.home), dtype=np.int64
            ),
            device=device,
        )


class Projected:
    def __init__(self, model, select):
        self.model = model
        self.select = select

    def __call__(self, x, parity):
        d, p = self.model(x.index_select(1, self.select), parity & 1)
        return d, torch.nn.functional.pad(p, (0, 18), value=-math.inf)

    def done(self, x, parity):
        return self.model.done(x.index_select(1, self.select), parity & 1)


class Front(Relay):
    def __init__(self, g, relay, file, rescue=False, restarts=0):
        self.restarts = restarts
        self.rescue = rescue
        self.free_axes = False
        self.palette = None
        dev = relay.idx.device
        self.g = g
        self.idx = FullIndex(g, dev)
        self.actions = ACTIONS
        self.frames = relay.frames
        self.colors = relay.colors
        if not np.array_equal(g.colors, relay.idx.cube.colors):
            raise ValueError("inconsistent rotations")
        self.stickers = torch.tensor(g.frames, device=dev)
        moves = 18 * (ALL // 18) + 3 * g.colors[:, ALL // 3 % 6] + ALL % 3
        self.unmove = torch.tensor(
            np.column_stack((moves.argsort(1), np.full(24, 54))),
            device=dev,
            dtype=torch.uint8,
        )
        self.odd = torch.tensor(SIGN, device=dev)
        face = ALL // 3
        legal = np.vstack(
            (
                (face[:, None] % 3 != face % 3) | (face[:, None] < face),
                np.ones(54, bool),
            )
        )
        self.allowed = {
            k: torch.tensor(legal & np.isin(ALL, v)[None], device=dev)
            for k, v in ACTIONS.items()
        }
        self.keys = "laubqr" if g.n == 6 else "laubq"
        self.models = {}
        with np.load(file, allow_pickle=False) as archive:
            if int(archive["size"]) != g.n:
                raise ValueError("wrong checkpoint size")
            for key in self.keys:
                if key in "ab":
                    select = torch.tensor(g.project(1), device=dev)
                    self.models[key] = Projected(relay.models[key], select)
                else:
                    model = Inner.load(g, key, archive).to(dev)
                    self.models[key] = model.bfloat16() if dev == "cuda" else model

    def prepare(self, root, width, keep, stats, cap=40):
        dev = self.idx.device
        p = self.g.sign(root, 1) + 2 * self.g.sign(root, 2)
        frames = self.frames
        x = torch.tensor(root, device=dev)[None].expand(len(frames), -1)
        paths = torch.full(
            (len(frames), len(self.keys) * cap + 1), 54, device=dev, dtype=torch.uint8
        )
        paths[:, -1] = frames.byte()
        x, paths = self.reframe(x, paths, frames)
        source = (x, torch.full_like(frames, p), paths, torch.zeros_like(frames))
        if self.free_axes and self.g.n % 2 == 0:
            choices = self.colors[self.frames]
            if self.palette is not None:
                choices = self.palette.roots(choices)
            source = colour_choices(source, choices)
        for key in self.keys:
            if key == "u" and self.palette is not None:
                source = self.palette.choose(source, stats)
            if self.free_axes and key in ("r", "t"):
                source = colour_choices(source, same_axes(self.colors))
            before = source
            source = self.transition(source, key, width, keep, 5, cap, stats, 0.88)
            if source is None and self.rescue:
                stats.setdefault("retried", []).append(key)
                source = self.transition(before, key, width, keep, 5, cap, stats, 0.12)
            if source is None and self.restarts:
                source = diversify(
                    self, before, key, width, keep, cap, stats, self.restarts
                )
            if source is None:
                stats["failed"] = key
                return None
        x, _, paths, cost = source
        x, paths = self.reframe(x, paths[:, :-1], paths[:, -1].long(), undo=True)
        return x, paths.long(), cost
