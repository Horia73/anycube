"""Join two consecutive centre-row stages on an 8/9-layer projection."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch
from five import Residual
from five_relay import Relay
from five_stage_train import optimize
from five_stages import IDS, WINGS5, Stage
from n_generic import Generic, layers
from n_geometry import Geometry
from n_model import ACTIONS
from torch import nn

ALL = np.arange(72)
ACTIONS_PAIR = {
    "l": ALL,
    "u": np.array(ACTIONS["u"] + [m + 18 for m in ACTIONS["u"] if m >= 36]),
}
# A quarter turn of three layers changes the middle wing sign. A turn
# of four changes both. The outer wing is handled by the next face step.
SIGNS = np.where(ALL % 3 == 1, 0, np.choose(ALL // 18, [0, 0, 2, 6]))


def layout(g):
    if g.n not in (8, 9):
        raise ValueError("use a three-orbit projection")
    grid = g.grid[:, 1:-1, 1:-1]
    core = grid[:, 1:-1, 1:-1].ravel()
    if g.n == 9:
        core = core[~np.isin(core, grid[:, 3, 3])]
    strips = np.vstack(
        [x[:, j, 1:-1] for x in (grid, grid.transpose(0, 2, 1)) for j in (0, -1)]
    )
    # Compare every pair on each strip and adjacent cells within each face.
    i, j = np.triu_indices(strips.shape[1], 1)
    pairs = [np.stack((strips[:, i].ravel(), strips[:, j].ravel()))]
    for view in (grid, grid.transpose(0, 2, 1)):
        pairs.append(np.stack((view[:, :-1].ravel(), view[:, 1:].ravel())))
    return core, strips, np.hstack(pairs)


class Goal(Stage):
    """Learn a simultaneous row goal, including the two inner wing signs."""

    core: torch.Tensor
    strips: torch.Tensor
    target: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    signs: torch.Tensor

    def __init__(self, cube, key):
        nn.Module.__init__(self)
        if key not in ACTIONS_PAIR:
            raise ValueError("choose l or u for staging")
        self.key = key
        self.axis = int(key == "l")
        core, strips, (left, right) = layout(cube)
        for name, value in (
            ("core", core),
            ("strips", strips.ravel()),
            ("target", cube.home[core] % 3 == self.axis),
            ("left", left),
            ("right", right),
            ("signs", np.repeat([2, 4], 8)),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        self.dim = len(core) + strips.size + len(left) + 16

    def done(self, x, parity):
        inner = x.index_select(1, self.core) % 3 == self.axis
        strips = (x.index_select(1, self.strips) % 3 == self.axis).view(
            -1, 24, len(self.strips) // 24
        )
        ok = (inner == self.target).all(1) & (strips == strips[:, :, :1]).all((1, 2))
        return ok if self.axis else ok & ((parity & 6) == 0)


class Pair(Goal):
    def __init__(self, cube, key, width=1024, blocks=4):
        super().__init__(cube, key)
        self.width, self.blocks = width, blocks
        self.body = nn.Sequential(
            nn.Linear(self.dim, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Residual(width) for _ in range(blocks)),
            nn.Linear(width, 73),
        )

    def features(self, x, parity):
        a = x % 3 == self.axis
        core = a.index_select(1, self.core)
        strips = a.index_select(1, self.strips)
        eq = a.index_select(1, self.left) == a.index_select(1, self.right)
        odd = (parity[:, None] & self.signs) != 0
        return torch.cat((core, strips, eq, odd), 1)


class Samples:
    """Reverse walks from random endings in the row-preserving subgroup."""

    def __init__(self, g, key, device):
        layout(g)
        self.length = (29 if key == "l" else 26) + (g.n - 8) * 5
        self.home = torch.tensor(g.home, device=device)
        self.perm = torch.tensor(g.perm, dtype=torch.long, device=device)
        self.odd = torch.tensor(SIGNS if key == "u" else ALL * 0, device=device)
        self.inv = torch.tensor(ALL // 3 * 3 + 2 - ALL % 3, device=device)
        pool = ACTIONS_PAIR[key]
        self.background = torch.tensor(pool[pool < 36], device=device)
        # Start by displacing the inner axis with a three- or four-layer
        # quarter turn. Subsequent turns include moves of any legal depth.
        exits = pool[
            (pool >= 36) & (pool % 3 != 1) & (pool // 3 % 3 != int(key == "l"))
        ]
        self.first = torch.tensor(exits, device=device)
        self.table = torch.tensor(
            np.stack(
                [
                    np.resize(
                        pool[(pool // 3 % 3 != m // 3 % 3) | (pool // 3 < m // 3)], 1440
                    )
                    for m in ALL
                ]
            ),
            device=device,
        )

    def draw(self, n, stream):
        def rand(high, rows):
            return torch.randint(
                high, (rows, n), generator=stream, device=self.home.device
            )

        x = self.home[None].expand(n, -1)
        for m in self.background[rand(len(self.background), 48)]:
            x = x.gather(1, self.perm[m])
        last = self.first[rand(len(self.first), 1)[0]]
        parity = torch.zeros_like(last)
        batch = []
        for i, k in enumerate(rand(1440, self.length)):
            if i:
                last = self.table[last, k]
            x = x.gather(1, self.perm[last])
            parity = parity ^ self.odd[last]
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(8, 9), required=True)
    parser.add_argument("--keys", choices=("l", "u", "lu"), default="lu")
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    g = Geometry(args.size)
    with torch.cuda.stream(torch.cuda.Stream()):
        for key in args.keys:
            torch.manual_seed(61319 + ord(key) + g.n)
            model = Pair(g, key).cuda().train()
            archive: dict = {"size": np.array(g.n)}
            optimize(model, Samples(g, key, "cuda"), key, args, archive, len(g.home))
            np.savez(f"pair{g.n}{key}.npz", **archive)


class Proxy(Goal):
    """Use two smaller row policies when no pair checkpoint is requested."""

    indices: torch.Tensor
    routes: torch.Tensor
    model: nn.Module

    def __init__(self, g, key, model):
        super().__init__(g, key)
        self.model = model
        # A turn at a missing depth projects to the preceding selected
        # depth. Apply the same rule to the two views' action logits.
        indices, routes = [], []
        for b in (2, 3):
            selected = layers(g.n, 1, b, middle=g.n == 9)
            indices.append(g.grid[:, selected][:, :, selected].ravel())
            routes.append(
                ALL % 18 + 18 * np.searchsorted([1, b], ALL // 18, side="right")
            )
        self.register_buffer("indices", torch.tensor(np.concatenate(indices)))
        self.register_buffer("routes", torch.tensor(np.stack(routes)))

    def forward(self, x, parity):
        rows = x.index_select(1, self.indices).view(-1, len(self.indices) // 2)
        p = torch.stack((parity & 2, (parity >> 1) & 2), 1).flatten()
        value, logits = self.model(rows, p)
        value = value.view(-1, 2)
        policy = logits.view(-1, 2, 54).gather(2, self.routes.expand(len(x), -1, -1))
        # Prefer recommendations of the more distant projection, rewarding
        # turns both views like. Check *all* strips and the core separately.
        weight = (value * 0.32).softmax(1)
        policy = (weight.unsqueeze(2) * policy.log_softmax(2)).sum(1)
        core = (x.index_select(1, self.core) % 3 == self.axis) != self.target
        strips = (x.index_select(1, self.strips) % 3 == self.axis).view(len(x), 24, -1)
        count = strips.sum(2)
        off = torch.minimum(count, strips.shape[2] - count).sum(1)
        return (value * weight).sum(1) + 0.055 * (core.sum(1) + off), policy


class Engine(Relay):
    """Reuse the projected moves and the relay beam, with two parity bits."""

    def __init__(self, g, key, model, idx):
        self.idx = idx
        dev = idx.device
        self.models = {key: model}
        self.actions = {key: ACTIONS_PAIR[key].tolist()}
        self.odd = torch.tensor(SIGNS if key == "u" else ALL * 0, device=dev)
        face = ALL // 3
        legal = np.vstack(
            (
                (face[:, None] % 3 != face % 3) | (face[:, None] < face),
                np.ones(72, bool),
            )
        )
        self.allowed = {
            key: torch.tensor(legal & np.isin(ALL, ACTIONS_PAIR[key])[None], device=dev)
        }
        self.sites = torch.tensor(
            np.concatenate([g.project(i)[WINGS5.T.ravel()] for i in (2, 3)]), device=dev
        )
        self.ids = torch.tensor(IDS, device=dev)
        self.tri = torch.tensor(np.stack(np.triu_indices(24, 1)), device=dev)

    def signs(self, x):
        a, b = x.index_select(1, self.sites).view(len(x), 2, 2, 24).unbind(2)
        w = self.ids[(6 * a + b).long()]
        sign = (w.index_select(2, self.tri[0]) > w.index_select(2, self.tri[1])).sum(
            2
        ) % 2
        return 2 * sign[:, 0] + 4 * sign[:, 1]

    def transition(self, source, key, *args, **kwargs):
        if key == "u":
            x, _, paths, cost = source
            source = x, self.signs(x), paths, cost
        return super().transition(source, key, *args, **kwargs)


def group(n, a, b):
    """Pair from the deepest available layer, leaving an odd last step."""
    first = n // 2 - 1
    deep = b + (first - b) % 2
    if deep - 1 <= a:
        return None
    return layers(n, a, deep - 1, deep, middle=n % 2 == 1 or deep < first)


def configure(front, folder=None, keys="lu", *, sizes=(8, 9), compete=False):
    """Install after n_relax.configure. No folder selects the frozen proxy.

    With a folder, only installed pair checkpoints change the schedule.
    Missing checkpoints and failed searches use both original steps.
    With compete=True the two schedules race on the same incoming states.
    """
    if (
        not isinstance(front, Generic)
        or front.g.n < 8
        or getattr(front, "paired", False)
    ):
        raise ValueError("use an unmodified Generic front of size 8 or larger")
    if keys not in ("l", "u", "lu") or not set(sizes) <= {8, 9}:
        raise ValueError("choose l, u or lu and projection sizes 8 or 9")
    n, dev = front.g.n, front.dev
    routes = {}
    for key in keys:
        branch = copy(front)
        branch.restarts = 0
        branch.engines = {}
        for size in sizes:
            if size > n or (size == 8 and n % 2):
                continue
            g = Geometry(size)
            if folder is None:
                model = Proxy(g, key, front.engines[size - 2].models[key]).to(dev)
            else:
                file = Path(folder) / f"pair{size}{key}.npz"
                if not file.exists():
                    continue
                with np.load(file, allow_pickle=False) as archive:
                    if int(archive["size"]) != size:
                        raise ValueError("wrong projection size")
                    model = Pair.load(g, key, archive).to(dev)
                if torch.device(dev).type == "cuda":
                    model.bfloat16()
            branch.engines[size] = Engine(g, key, model, front.engines[size].idx)
            routes[key, size] = branch
    if not routes:
        raise ValueError("no applicable pair models")
    original = front.step
    routes_keys = {k for k, _ in routes}

    def step(source, key, which, width, keep, stats, cap):
        combined = (
            group(n, which[1], which[2])
            if key in routes_keys and len(which) in (6, 7)
            else None
        )
        if not combined or (key, len(combined)) not in routes:
            return original(source, key, which, width, keep, stats, cap)
        if which[2] == combined[2]:
            # Both steps were performed on the first call.
            return source
        branch = routes[key, len(combined)]
        branch.delay_sign = front.delay_sign
        local: dict = {"steps": [], "evals": 0}
        result = branch.step(
            source,
            key,
            combined,
            width,
            keep,
            local,
            min(cap, 25 if len(combined) == 8 else 32),
        )
        stats["evals"] += local["evals"] * (2 if folder is None else 1)
        label = f"{key}:{combined[1:4]}"
        entry = [
            label,
            int(source[2][0]),
            None if result is None else int(result[2][0]),
            None,
        ]
        stats.setdefault("paired", []).append(entry)
        if result is None or compete:
            other: dict = {"steps": [], "evals": 0}
            split = original(source, key, which, width, keep, other, cap)
            if split is not None:
                following = layers(n, combined[1], combined[2], middle=True)
                split = original(split, key, following, width, keep, other, cap)
            stats["evals"] += other["evals"]
            if split is not None:
                entry[3] = int(split[2][0])
            if result is None or (
                split is not None and int(split[2][0]) < int(result[2][0])
            ):
                result, local = split, other
        stats["steps"].extend(local["steps"])
        if "retried" in local:
            stats.setdefault("retried", []).extend(local["retried"])
        if "restarts" in local:
            stats.setdefault("restarts", {}).update(local["restarts"])
        if result is None:
            stats["failed"] = local["failed"]
        return result

    front.__dict__.update(step=step, paired=True)
    return sorted(routes)


if __name__ == "__main__":
    main()
