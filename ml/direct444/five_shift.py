"""An overlapping equator and final reduction search for the five-layer cube.

Back up a few G turns from each P entrance. Search to exact reduction in
G without requiring a second visit to P. The synthetic training curriculum
focuses on short excursions out of the usual E subgroup.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import LEGAL, Five
from five_stage_train import Samples, optimize
from five_stages import MID, WINGS5, E, G, Stage
from torch import nn


class Shift(Stage):
    """The upper and lower wings, the equator and centre blocks move together."""

    neighbors: torch.Tensor
    offers: torch.Tensor

    def __init__(self, cube, key="e", width=1280, blocks=4):
        if key != "e":
            raise ValueError("the specialist finishes the reduction")
        super().__init__(cube, key, width, blocks)
        # Each directed wing is assigned to one of two sets by the C goal.
        # G preserves these sets and the orientation of all middle slots.
        # Gather the alignments that one wide half turn would create.
        wing_index = {tuple(s): i for i, s in enumerate(WINGS5)}
        middle_index = {tuple(s): i for i, s in enumerate(MID)}
        offers = []
        for m in G:
            p = cube.perm[m]
            w = np.array([wing_index[tuple(p[s])] for s in WINGS5])
            mid = np.array([middle_index[tuple(p[s])] for s in MID])
            if not np.all(w // 12 == np.arange(24) // 12):
                raise ValueError("unexpected orientation change")
            changed = w % 12 != np.tile(mid, 2)
            if m >= 18:
                match = w * 12 + np.tile(mid, 2)
                offers.extend(match[changed])
            elif changed.any():
                raise ValueError("an outer turn tore an edge apart")
        self.register_buffer(
            "offers", torch.tensor(offers, dtype=torch.long), persistent=False
        )
        pair = np.stack(np.triu_indices(8, 1))
        neighbors = np.hstack([pair + 8 * i for i in range(6)])
        self.register_buffer("neighbors", torch.tensor(neighbors), persistent=False)
        dims = 48 + 288 + 24 + 12 + len(offers) + neighbors.shape[1]
        self.body[0] = nn.Linear(dims, width, bias=False)

    def features(self, x, parity):
        ct = x.index_select(1, self.sites)
        left, right = self.neighbors
        blocks = ct.index_select(1, left) == ct.index_select(1, right)
        a, b = x.index_select(1, self.read).chunk(2, 1)
        w1, w2, mid = (self.ids[(6 * a + b).long()] % 12).chunk(3, 1)
        wings = torch.cat((w1, w2), 1)
        incidence = (wings[:, :, None] == mid[:, None, :]).flatten(1)
        return torch.cat(
            (
                ct == self.target,
                incidence,
                wings == mid.repeat(1, 2),
                w1 == w2,
                incidence.index_select(1, self.offers),
                blocks,
            ),
            1,
        )


class Excursions(Samples):
    """Reverse E paths, with a growing G interval and optional E continuation."""

    def __init__(self, cube, device, steps):
        super().__init__(cube, "e", device)
        self.length = 26
        self.step = 0
        self.steps = steps
        self.open = self.successors(G, device)
        self.wide = torch.tensor([m for m in G if m >= 18], device=device)
        self.escape = self.successors(sorted(set(G) - set(E)), device, backup=G)

    @staticmethod
    def successors(moves, device, backup=()):
        primary = np.array(moves)
        secondary = np.array(backup, dtype=np.int64)
        rows = []
        for legal in LEGAL[:36].T:
            options = primary[legal[primary]]
            if not len(options):
                options = secondary[legal[secondary]]
            if not len(options):
                raise ValueError("no canonical successor")
            rows.append(np.resize(options, 720))
        return torch.tensor(np.stack(rows), device=device)

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        # Early updates emphasise exact E. The final mixture retains a quarter
        # of those walks. Most others use 2..9 open turns after an E prefix.
        warm = min(1.0, self.step / max(1, 0.35 * self.steps))
        self.step += self.length
        mode = rand(100)[0]
        pure = mode < int(70 - 45 * warm)
        begin = rand(14)[0] + 7
        begin = torch.where(mode >= 94, torch.zeros_like(begin), begin)
        begin = torch.where(pure, self.length, begin)
        stop = begin + 2 + rand(2 + int(6 * warm))[0]
        stop = torch.where(mode >= 80, self.length, stop)
        last = torch.where(
            begin > 0,
            self.first[rand(len(self.first))[0]],
            self.wide[rand(len(self.wide))[0]],
        )
        x = self.home[None].expand(n, -1)
        parity = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = torch.where(
                    begin.eq(i),
                    self.escape[last, k],
                    torch.where(
                        (begin < i) & (stop > i),
                        self.open[last, k],
                        self.table[last, k],
                    ),
                )
            x = x.gather(1, self.moves[last])
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def reopen(idx, source, steps):
    """Keep regular P entries alongside predecessors that are still inside C."""
    if steps == 0:
        return source
    x, p, paths, cost = source
    rows = torch.arange(len(cost), device=cost.device)
    allowed = torch.tensor(np.isin(np.arange(37), G), device=cost.device)
    paths = paths.clone()
    moved = torch.zeros_like(cost, dtype=torch.bool)
    for _ in range(steps):
        col = (cost - 1).clamp_min(0)
        last = paths[rows, col].long()
        active = (cost > 0) & allowed[last]
        inv = idx.inv[last]
        x = torch.where(active[:, None], x.gather(1, idx.moves[inv]), x)
        paths[rows, col] = torch.where(active, 36, last).byte()
        cost = cost - active.long()
        moved |= active
    return tuple(
        torch.cat((orig, rewound[moved]))
        for orig, rewound in zip(source, (x, p, paths, cost), strict=True)
    )


class LocalPolicy:
    """On exact P inputs mix the regular E specialist with the G specialist."""

    def __init__(self, model, p, e):
        self.model = model
        self.p = p
        self.e = e

    def done(self, x, parity):
        return self.model.done(x, parity)

    def __call__(self, x, parity):
        score, logits = self.model(x, parity)
        ready = self.p.done(x, parity)
        v, policy = self.e(x, parity)
        combined = torch.logaddexp(
            logits.log_softmax(1) + np.log(0.60), policy.log_softmax(1) + np.log(0.40)
        )
        return torch.where(ready, 0.60 * score + 0.40 * v, score), torch.where(
            ready[:, None], combined, logits
        )


def build(folder, common, steps=4, blend=True):
    """Use the label-free D route before an overlapping P/E search."""
    from five_flex import Search, make_search

    class Overlap(Search):
        def transition(
            self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
        ):
            if key == "e":
                source = reopen(self.idx, source, steps)
                stats["entry_count"] = len(source[0])
            start_count = stats["evals"]
            result = super().transition(
                source, key, width, keep, extra, cap, stats, price, handoff
            )
            if key == "e" and blend:
                # The additional E policy evaluates every expanded row.
                stats["evals"] += stats["evals"] - start_count
            return result

    base = make_search(Path(folder), common, "joint")
    if not 0 <= steps <= 12:
        raise ValueError("choose a rewind of up to 12 G turns")
    solver = Overlap(base, {}, "joint")
    dev = common.idx.device
    with np.load(Path(folder) / "shift.npz", allow_pickle=False) as archive:
        model = Shift.load(common.idx.cube, "e", archive).to(dev)
    if dev == "cuda":
        model = model.bfloat16()
    solver.models["e"] = (
        LocalPolicy(model, solver.models["p"], solver.models["e"]) if blend else model
    )
    solver.actions["e"] = G
    solver.allowed["e"] = solver.allowed["p"]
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
    torch.manual_seed(127249)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Shift(cube).cuda().train()
        optimize(model, Excursions(cube, "cuda", args.steps), "e", args, archive, 150)
        np.savez("shift.npz", **archive)


if __name__ == "__main__":
    main()
