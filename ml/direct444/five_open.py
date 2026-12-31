"""Cross the first centre-axis checkpoint during the joint five-layer search."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, MOVES, Five
from five_bridge import OPEN, Bridge, Reverse, successors
from five_stage_train import optimize
from five_stages import MID, WIDE_Q, WINGS5, G
from torch import nn

ESCAPE = np.setdiff1d(MOVES, OPEN)
DISTURB = np.setdiff1d(MOVES, G)


def wing_weights(cube):
    """Signed score for correct split after one action, indexed by source slots."""
    wings = {tuple(v): i for i, v in enumerate(WINGS5)}
    mid = {tuple(v): i for i, v in enumerate(np.vstack((MID, MID[:, ::-1])))}
    columns = []
    for move in DISTURB:
        p = cube.perm[move]
        src_w = np.array([wings[tuple(p[v])] for v in WINGS5])
        src_m = np.array([mid[tuple(p[v])] for v in MID])
        # Each old wing now needs a direct match if it lands in the first
        # half. A flipped middle piece reverses that requirement.
        half = np.where(src_w.argsort() < 12, 1, -1)
        reversed_m = src_m[(src_m % 12).argsort()] >= 12
        columns.append(np.outer(half, np.where(reversed_m, -1, 1)).ravel())
    return np.stack(columns, axis=1).astype(np.float32)


class OpenD(Bridge):
    """Recognize the same exact D goal even when all three axes can change."""

    axis_codes: torch.Tensor
    within: torch.Tensor
    changed: torch.Tensor
    expected: torch.Tensor
    split: torch.Tensor

    def __init__(self, cube, key="d", width=1536, blocks=4):
        if key != "d":
            raise ValueError("the unrestricted policy targets D")
        super().__init__(cube, key, width, blocks)
        pair = np.stack(np.triu_indices(8, 1))
        within = np.hstack([pair + 8 * i for i in range(6)])
        outer = cube.perm[WIDE_Q][:, CENTRES]
        axes = HOME[CENTRES] % 3
        moved = HOME[outer] % 3 != axes
        if not (moved.sum(1) == 12).all():
            raise ValueError("unexpected centre strips")
        for name, value in (
            ("axis_codes", np.eye(3, dtype=np.int8)),
            ("within", within),
            ("changed", outer[moved].astype(np.int64)),
            ("expected", np.broadcast_to(axes, outer.shape)[moved]),
            ("split", wing_weights(cube)),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        dims = (
            48 * 3
            + 48
            + within.shape[1]
            + int(moved.sum())
            + 288
            + 24
            + 24
            + 8
            + len(DISTURB)
        )
        self.body[0] = nn.Linear(dims, width, bias=False)

    def features(self, x, packed):
        centers = x.index_select(1, self.all_sites)
        axis = centers % 3
        colors = self.axis_codes[axis.long()].flatten(1)
        polarity = (centers == 1).to(torch.int8) - (centers == 4).to(torch.int8)
        i, j = self.within
        same = axis.index_select(1, i) == axis.index_select(1, j)
        setup = x.index_select(1, self.changed) % 3 == self.expected
        codes = self.codes(x)
        yes, no = self.relations(codes)
        pair = (yes.to(torch.int8) - no.to(torch.int8)).flatten(1)
        scores = (pair.to(self.split.dtype) @ self.split) / 6
        odd = (packed[:, None] & 1).bool().expand(-1, 8)
        return torch.cat(
            (
                colors,
                polarity,
                same,
                setup,
                pair,
                yes.any(2),
                self.eye_index(codes),
                odd,
                scores,
            ),
            1,
        )


class Walk(Reverse):
    """Begin with the existing D distribution and progressively lift its limit."""

    def __init__(self, cube, device, steps):
        super().__init__(cube, "d", device)
        self.length = 26
        self.step = 0
        self.steps = steps
        self.full = torch.tensor(successors(MOVES), device=device)
        self.leave = torch.tensor(successors(ESCAPE), device=device)
        self.exit_moves = torch.tensor(ESCAPE, device=device)
        self.outside_g = torch.tensor(np.setdiff1d(OPEN, G), device=device)

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        for m in self.background[rand(len(self.background), 40)]:
            x = x.gather(1, self.moves[m])
        warm = min(1.0, self.step / max(1, 0.4 * self.steps))
        self.step += self.length
        mode = rand(100)[0]
        # At full strength 25% stay in D, 45% escape after 10..18 turns,
        # 24% after 1..10 turns, and 6% can escape immediately.
        boundary = 10 + rand(9)[0]
        boundary = torch.where(mode >= 70, 1 + rand(10)[0], boundary)
        boundary = torch.where(mode >= 94, 0, boundary)
        boundary = torch.where(mode < int(90 - 65 * warm), self.length, boundary)
        span = rand(16)[0].clamp(max=12)
        last = torch.where(
            span > 0,
            self.first[rand(len(self.first))[0]],
            self.outside_g[rand(len(self.outside_g))[0]],
        )
        last = torch.where(
            boundary.eq(0), self.exit_moves[rand(len(self.exit_moves))[0]], last
        )
        parity = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                restricted = torch.where(
                    span > i, self.table[last, k], self.open[last, k]
                )
                last = torch.where(
                    boundary.eq(i),
                    self.leave[last, k],
                    torch.where(boundary < i, self.full[last, k], restricted),
                )
            x = x.gather(1, self.moves[last])
            parity = parity ^ self.odd[last]
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def rewind(idx, source, steps, anchor=False):
    """Undo arbitrary turns and preserve the original frame byte, if present."""
    if steps == 0:
        return source
    x, p, paths, cost = source
    rows = torch.arange(len(cost), device=cost.device)
    paths = paths.clone()
    odd = torch.tensor(WIDE_Q, dtype=torch.long, device=cost.device)
    for _ in range(steps):
        col = (cost - 1).clamp_min(0)
        last = paths[rows, col].long()
        active = cost > 0
        inv = idx.inv[last]
        x = torch.where(active[:, None], x.gather(1, idx.moves[inv]), x)
        p = p ^ (active.long() * odd[inv])
        paths[rows, col] = torch.where(active, 36, last).byte()
        cost = cost - active.long()
    batch: tuple[torch.Tensor, ...] = (x, p, paths, cost)
    if anchor:
        batch = tuple(
            torch.cat((before, after))
            for before, after in zip(source, batch, strict=True)
        )
    # Many A solutions share the same prefix. Starting the open search
    # with thousands of identical rows would waste its first expansions.
    order = batch[3].argsort(stable=True)
    unique, inverse = torch.unique(batch[0][order], dim=0, return_inverse=True)
    first = torch.full((len(unique),), len(order), device=cost.device, dtype=torch.long)
    first.scatter_reduce_(
        0, inverse, torch.arange(len(order), device=cost.device), "amin"
    )
    keep = order[first.sort().values]
    return tuple(v[keep] for v in batch)


class Blend:
    """Optional original D expert, consulted only on the axis it understands."""

    def __init__(self, model, prior, a, amount):
        self.model = model
        self.prior = prior
        self.a = a
        self.amount = amount

    def done(self, x, parity):
        return self.model.done(x, parity)

    def __call__(self, x, parity):
        value, logits = self.model(x, parity)
        ready = self.a.done(x, parity)
        v, policy = self.prior(x, parity)
        mixed = torch.logaddexp(
            logits.log_softmax(1) + np.log1p(-self.amount),
            policy.log_softmax(1) + np.log(self.amount),
        )
        return torch.where(
            ready, (1 - self.amount) * value + self.amount * v, value
        ), torch.where(ready[:, None], mixed, logits)


def build(folder, common, steps=4, anchor=False, blend=0.0):
    """Search to the exact D goal with all 36 turns from rewound A endpoints."""
    from five_flex import Search

    class Unrestricted(Search):
        def transition(
            self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
        ):
            if key == "d":
                source = rewind(self.idx, source, steps, anchor)
                stats["entry_count"] = len(source[0])
                stats["entry_min"] = int(source[3][0])
                stats["entry_on_axis"] = int(
                    self.models["a"].done(source[0], source[1]).sum()
                )
            count = stats["evals"]
            result = super().transition(
                source, key, width, keep, extra, cap, stats, price, handoff
            )
            if key == "d" and blend:
                stats["evals"] += stats["evals"] - count
            return result

    if not 0 <= steps <= 16 or not 0 <= blend < 1:
        raise ValueError("invalid open search schedule")
    dev = common.idx.device
    cube = common.idx.cube

    def load(cls, filename):
        with np.load(Path(folder) / filename, allow_pickle=False) as archive:
            model = cls.load(cube, "d", archive).to(dev)
        return model.bfloat16() if dev == "cuda" else model

    model = load(OpenD, "open.npz")
    if blend:
        model = Blend(model, load(Bridge, "bridge-d.npz"), common.models["a"], blend)
    solver = Unrestricted(common, {"d": model}, "joint")
    solver.actions["d"] = list(range(36))
    solver.allowed["d"] = solver.idx.valid
    return solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    torch.manual_seed(512457)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = OpenD(cube).cuda().train()
        optimize(model, Walk(cube, "cuda", args.steps), "d", args, archive, 150)
        np.savez("open.npz", **archive)


if __name__ == "__main__":
    main()
