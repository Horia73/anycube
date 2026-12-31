"""Mobile belt specialist. Permit every outer turn during final pairing."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import Five
from five_bridge import Bridge
from five_shift import Excursions
from five_stage_train import optimize
from five_stages import MID, WINGS5, E, Stage
from torch import nn

WIDE = [m for m in E if m >= 18]
MOBILE = [*range(18), *WIDE]
EXITS = sorted(set(MOBILE) - set(E))


def offers(cube):
    """Where each of four disturbed wings and its middle will come from."""
    wings = {tuple(v): i for i, v in enumerate(WINGS5)}
    oriented = np.vstack((MID, MID[:, ::-1]))
    middles = {tuple(v): i for i, v in enumerate(oriented)}
    reads = []
    for move in WIDE:
        p = cube.perm[move]
        touched = [
            i
            for i, v in enumerate(WINGS5)
            if wings[tuple(p[v])] % 12 != middles[tuple(p[MID[i % 12]])] % 12
        ]
        if len(touched) != 4:
            raise ValueError("unexpected number of affected wings")
        for before in [None, *range(18)]:
            q = p if before is None else cube.perm[before][p]
            for i in touched:
                w = wings[tuple(q[WINGS5[i]])]
                m = middles[tuple(q[oriented[i]])]
                reads.append((12 * w + m % 12, 1 if m < 12 else -1))
    return np.array(reads).T


class Mobile(Stage):
    """Include the changing orientation of every wing relative to every middle."""

    neighbors: torch.Tensor
    offer_ids: torch.Tensor
    sign: torch.Tensor

    def __init__(self, cube, key="e", width=1152, blocks=4):
        if key != "e":
            raise ValueError("only the final reduction is mobile")
        super().__init__(cube, key, width, blocks)
        ids, sign = offers(cube)
        self.register_buffer("offer_ids", torch.tensor(ids), persistent=False)
        self.register_buffer(
            "sign", torch.tensor(sign, dtype=torch.int8), persistent=False
        )
        pair = np.stack(np.triu_indices(8, 1))
        within = np.hstack([pair + 8 * i for i in range(6)])
        self.register_buffer("neighbors", torch.tensor(within), persistent=False)
        dims = 48 + 288 + 24 + 24 + 12 + 4 + len(ids) + within.shape[1]
        self.body[0] = nn.Linear(dims, width, bias=False)

    def features(self, x, parity):
        ct = x.index_select(1, self.sites)
        i, j = self.neighbors
        blocks = ct.index_select(1, i) == ct.index_select(1, j)
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()]
        yes, no = Bridge.relations(codes)
        pair = (yes.to(torch.int8) - no.to(torch.int8)).flatten(1)
        setup = pair.index_select(1, self.offer_ids) * self.sign
        side = torch.cat((yes[:, :12].any(2), no[:, 12:].any(2)), 1)
        aligned = Bridge.eye_index(codes)
        twins = codes[:, :12] == (codes[:, 12:24] + 12) % 24
        belt = aligned[:, 8:12] & aligned[:, 20:24]
        return torch.cat(
            (ct == self.target, pair, side, aligned, twins, belt, setup, blocks), 1
        )


class Walk(Excursions):
    def __init__(self, cube, device, steps):
        super().__init__(cube, device, steps)
        self.length = 25
        self.open = self.successors(MOBILE, device)
        self.escape = self.successors(EXITS, device, backup=MOBILE)

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        warm = min(1.0, self.step / max(1, 0.4 * self.steps))
        self.step += self.length
        mode = rand(100)[0]
        # Every walk begins with a side-wide half. A minority of walks allow
        # any face turn almost immediately. Half remain within E throughout.
        begin = rand(16)[0] + 3
        begin = torch.where(mode >= 91, 1, begin)
        begin = torch.where(mode < int(78 - 28 * warm), self.length, begin)
        stop = begin + 1 + rand(2 + int(4 * warm))[0]
        stop = torch.where(mode >= 84, self.length, stop)
        last = self.first[rand(len(self.first))[0]]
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


def entries(idx, source, steps):
    """Preserve P endpoints. Only rewind turns the mobile search can replay."""
    if steps == 0:
        return source
    x, p, paths, cost = source
    rows = torch.arange(len(cost), device=cost.device)
    allowed = torch.tensor(np.isin(np.arange(37), MOBILE), device=cost.device)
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


class Policy:
    def __init__(self, model, p, e, z, blend, finish):
        self.model = model
        self.p = p
        self.e = e
        self.z = z
        self.blend = blend
        self.finish = finish

    def done(self, x, parity):
        return self.model.done(x, parity)

    def ordinary(self, x, parity):
        # The P predicate alone assumes an intact C. Outer R/L quarters
        # can break its wing split. Check it before consulting the E expert.
        a, b = x.index_select(1, self.model.read).chunk(2, 1)
        yes, no = Bridge.relations(self.model.ids[(6 * a + b).long()])
        oriented = yes[:, :12].any(2).all(1) & no[:, 12:].any(2).all(1)
        return self.p.done(x, parity) & oriented

    def __call__(self, x, parity):
        score, logits = self.model(x, parity)
        if self.blend:
            ready = self.ordinary(x, parity)
            v, policy = self.e(x, parity)
            combined = torch.logaddexp(
                logits.log_softmax(1) + np.log1p(-self.blend),
                policy.log_softmax(1) + np.log(self.blend),
            )
            score = torch.where(ready, (1 - self.blend) * score + self.blend * v, score)
            logits = torch.where(ready[:, None], combined, logits)
        if self.finish:
            # Z reads only corners and middle edges. A wide half turn on
            # those pieces is exactly the same as the corresponding face turn.
            distance, policy = self.z(x, parity)
            gate = self.finish * torch.sigmoid((7 - score) * 0.8)
            bias = (policy[:, :18].log_softmax(1) + np.log(18)).clamp(-2, 2)
            score = score + gate * (distance - 18).clamp(-5, 5)
            logits = logits + 0.35 * gate[:, None] * bias.repeat(1, 2)
        return score, logits


def build(folder, common, steps=3, blend=0.5, finish=0.35):
    """Install mobile reduction after D and P, without changing the base solver."""
    from five_flex import Search, make_search

    class SearchMobile(Search):
        def transition(
            self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
        ):
            if key == "e":
                source = entries(self.idx, source, steps)
                stats["entry_count"] = len(source[0])
                # Policy applies the final hint to every equivalent width.
                handoff = 0.0
            count = stats["evals"]
            result = super().transition(
                source, key, width, keep, extra, cap, stats, price, handoff
            )
            if key == "e":
                stats["evals"] += (int(bool(blend)) + int(bool(finish))) * (
                    stats["evals"] - count
                )
            return result

    if not 0 <= steps <= 12 or not 0 <= blend < 1 or not 0 <= finish <= 1:
        raise ValueError("invalid mobile schedule")
    base = make_search(Path(folder), common, "joint")
    solver = SearchMobile(base, {}, "joint")
    dev = common.idx.device
    with np.load(Path(folder) / "mobile.npz", allow_pickle=False) as archive:
        model = Mobile.load(common.idx.cube, "e", archive).to(dev)
    if dev == "cuda":
        model = model.bfloat16()
    solver.models["e"] = Policy(
        model, solver.models["p"], solver.models["e"], solver.final.model, blend, finish
    )
    solver.actions["e"] = MOBILE
    solver.allowed["e"] = (
        solver.idx.valid
        & torch.tensor(np.isin(np.arange(36), MOBILE), device=dev)[None]
    )
    return solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=49152)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    torch.manual_seed(517283)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Mobile(cube).cuda().train()
        optimize(model, Walk(cube, "cuda", args.steps), "e", args, archive, 150)
        np.savez("mobile.npz", **archive)


if __name__ == "__main__":
    main()
