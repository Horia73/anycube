"""Spend otherwise unused widths of half turns on the next wing orbit."""

from copy import copy

import numpy as np
import torch
from five_bench import digest
from five_bridge import Bridge
from n_solve import Orbits


def widen(words, k, copies):
    """Sample width assignments. Select consecutive masks on short words."""
    if k < 2 or not 1 <= copies <= 256:
        raise ValueError("invalid width search")
    free = (words < 18) & (words % 3 == 1)
    count = free.sum(1)
    code = torch.arange(copies, device=words.device)
    owner, index = ((1 << count.clamp_max(9)[:, None]) > code).nonzero(as_tuple=True)
    # Include the unchanged path and one all-wide choice on long paths.
    gen = torch.Generator(device=words.device).manual_seed(8745 + k)
    draw = torch.rand((len(index), words.shape[1]), generator=gen, device=words.device)
    short = (1 << count[owner].clamp_max(9)) <= copies
    digits = (free.cumsum(1) - 1).clamp(0, 7)
    change = torch.where(
        short[:, None],
        ((index[:, None] >> digits[owner]) & 1).bool(),
        torch.where(
            index[:, None] <= 15,
            (
                (
                    index[:, None]
                    >> (count[owner, None] - 1 - (free.cumsum(1)[owner] - 1)).clamp(
                        0, 4
                    )
                )
                & 1
            ).bool(),
            (index[:, None] == 16) | (draw < 0.5),
        ),
    )
    return owner, index, words[owner] + 18 * (k - 1) * (free[owner] & change).long()


def apply(x, words, moves, reverse=False):
    if reverse:
        pad = len(moves) - 1
        words = torch.where(words == pad, pad, words // 3 * 3 + 2 - words % 3).flip(1)
    for m in words.T:
        x = x.gather(1, moves[m])
    return x


def projected(words, pad):
    return torch.where(words == pad, 36, words % 18 + 18 * (words >= 18).long())


def matched(g, full, a):
    """A 5-layer projection hides the other cells in a matched strip."""
    square = full.view(-1, 6, g.n, g.n)
    span = slice(a + 1, g.n - a - 1)
    sides = [view[:, :, [a, -a - 1], span] for view in (square, square.transpose(2, 3))]
    rows = torch.cat(sides, 2)
    return (rows == rows[:, :, :, :1]).all((1, 2, 3))


class Flexible(Orbits):
    """Keep the original arrivals alongside prospective cheaper continuations."""

    def __init__(
        self, g, relay, front, folder, *, flex=False, rank=False, history=False
    ):
        super().__init__(g, relay, front)
        self.scorer = None
        self.ranked = None
        self.history = history
        if flex:
            with np.load(folder / "bridge-s.npz", allow_pickle=False) as archive:
                self.scorer = Bridge.load(relay.idx.cube, "s", archive).to(
                    next(relay.models["p"].parameters())
                )
            self.small = torch.cat(
                (relay.idx.moves, torch.arange(150, device=self.device)[None])
            )
        if rank:
            from nx_rank_fit import configure

            self.ranked = configure(copy(relay), folder)

    def reduce(self, batch, k, width, keep, stats, cap=40):
        # The outer 3x3 prediction is only relevant at the final hand-off.
        original = self.relay
        if k == 1 and self.ranked is not None:
            self.relay = self.ranked
        try:
            result = super().reduce(batch, k, width, keep, stats, cap)
        finally:
            self.relay = original
        if result is None or self.scorer is None:
            return result
        if k == max(self.projections) or not self.history:
            self.offset = batch[1].shape[1]
        return self.expand(result, k, stats)

    def expand(self, result, k, stats):
        if self.scorer is None:
            raise ValueError("the width search needs a next-orbit predictor")
        full, paths, costs = result
        words = paths[:, self.offset :]
        sel = self.projections[k - 1]
        source = apply(
            full.index_select(1, sel), projected(words, self.pad), self.small, True
        )
        owner, idx, changed = widen(words, k, 64)
        x = apply(source[owner], projected(changed, self.pad), self.small)
        r = self.relay
        # A 5x5 state reached at a lower cost dominates for the next projection.
        # Always keep the physical paths already found, regardless of ties.
        keys, perm = r.idx.hash(x).sort(stable=True)
        mask = torch.ones_like(keys, dtype=torch.bool)
        mask[1:] = keys[1:] != keys[:-1]
        take = perm[mask]
        take = take[idx[take] != 0]
        if not len(take):
            return result
        score = torch.full((len(take),), torch.inf, device=self.device)
        frames = r.frames[:3]
        for frame in frames:
            rotated, _ = r.reframe(x[take], None, frame.expand(len(take)))
            rating = torch.cat(
                [
                    self.scorer(
                        b, torch.zeros(len(b), dtype=torch.long, device=self.device)
                    )[0]
                    for b in rotated.split(8192)
                ]
            )
            score = torch.minimum(score, rating.float())
        stats["evals"] += len(take) * len(frames)
        price = score + costs[owner[take]]
        select = take[price.argsort(stable=True)[: min(1536, len(full) * 6)]]
        ids = owner[select]
        add = apply(full[ids], words[ids], self.moves, True)
        add = apply(add, changed[select], self.moves)
        if not torch.equal(add.index_select(1, sel), x[select]):
            raise ValueError("next wing prediction disagrees with physical replay")
        if not torch.equal(
            add.index_select(1, self.projections[k]),
            full[ids].index_select(1, self.projections[k]),
        ):
            raise ValueError("widening changed a solved wing")
        # A wider half-turn before the last k-wide turn can split two
        # off-diagonal cells while leaving the projected middle unchanged.
        # Earlier relationships pair rows that always move together here.
        good = matched(self.g, add, k - 1)
        stats.setdefault("widened", {})[str(k)] = [len(take), len(ids), int(good.sum())]
        add, ids, select = add[good], ids[good], select[good]
        newcost = torch.cat((costs, costs[ids]))
        order = newcost.argsort(stable=True)
        traces = torch.cat((paths[ids, : self.offset], changed[select]), 1)
        return (
            torch.cat((full, add))[order],
            torch.cat((paths, traces))[order],
            newcost[order],
        )


def prepare(folder, g, front, relay, options, config):
    flags = set(options.split(","))
    allowed = {
        "flex",
        "rank",
        "long",
        "bands",
        "history",
        "pair",
        "race",
        "rim",
        "strip",
        "broad",
        "random",
        "geometry",
        "depth",
        "student",
        "compact",
        "cascade",
        "relay",
        "handoff",
        "tail",
        "waves",
    }
    if g.n < 7 or flags - allowed or len(flags) != len(options.split(",")):
        raise ValueError("unknown or duplicate NxN option")
    if g.n == 7 and flags - {"rank", "flex", "long", "relay", "tail", "handoff"}:
        raise ValueError("only orbit options apply on size 7")
    if len(flags & {"relay", "tail", "rank", "handoff"}) > 1:
        raise ValueError("select a single relay or ranking option")
    policies = flags & {"random", "geometry", "depth"}
    if policies and (len(policies) != 1 or "broad" not in flags or g.n < 10):
        raise ValueError("choose a single broad depth policy for N >= 10")
    if policies & {"random", "geometry"}:
        config["lift_seed"] = 5171401
    if "cascade" in flags and ("compact" not in flags or "waves" in flags or g.n < 9):
        raise ValueError("cascade needs a compact band search on at least 9 layers")
    if flags & {"pair", "race", "rim", "strip"} and config["inputs"].startswith(
        "staged"
    ):
        raise ValueError("axis search needs a full root")
    config["nx"] = options
    names = []
    if flags & {"flex", "rank", "long"}:
        names.append("bridge-s.npz")
    if "rank" in flags:
        names.append("rank5.npz")
    if "student" in flags:
        if g.n < 9:
            raise ValueError("the contact student requires a 9-layer view")
        names.append("adapted9.npz")
    sizes = [8] if g.n == 8 else [9] if g.n % 2 else [8, 9]
    if flags & {"pair", "race"}:
        names.extend(f"pair{n}{k}.npz" for n in sizes for k in "lu")
    for name in names:
        config["models"][name] = digest(folder / name)
    if front is None:
        return
    if "student" in flags:
        from nx_teacher import configure as teacher

        teacher(front, folder)
    if "compact" in flags:
        from nx_match import install as compact

        if "waves" in flags or g.n < 9:
            raise ValueError("use compact on a 9-layer view with standard transitions")
        compact(front, strength=0.5, factor=2, pdb=1)
    # Pair creates its own copies of the primitive step for larger projections.
    # Install before any wrapper that captures a bound step of the main engine.
    if flags & {"pair", "race"}:
        from nx_axes import configure as paired

        paired(front, folder, sizes=sizes, compete="race" in flags)
    if "cascade" in flags:
        from nx_cascade import install as cascade

        cascade(front)
    if "waves" in flags:
        front.waves = True
    if flags & {"bands", "history", "broad"}:
        from nx_bands import lift

        previous = front.step

        def step(source, key, which, width, keep, stats, cap):
            result = previous(source, key, which, width, keep, stats, cap)
            if "broad" in flags:
                if "depth" in flags:
                    from nx_depth import lift as deep_lift

                    return deep_lift(
                        front,
                        source,
                        result,
                        key,
                        which,
                        stats,
                        variants=96,
                        copies=4,
                        history=10,
                    )
                return lift(
                    front,
                    source,
                    result,
                    key,
                    which,
                    stats,
                    variants=96,
                    copies=4,
                    history=10,
                    selector=next(iter(policies), "learned"),
                )
            return lift(
                front,
                source,
                result,
                key,
                which,
                stats,
                history=3 if "history" in flags else 0,
            )

        front.step = step
    if "rim" in flags:
        from nx_rim import install

        install(front)
    if "strip" in flags:
        from nx_strip import install as strip

        strip(front, history=1)
    engine = Flexible(
        g,
        relay,
        front,
        folder,
        flex=bool(flags & {"flex", "long"}),
        rank="rank" in flags,
        history="long" in flags,
    )
    if "handoff" in flags:
        from nx_handoff import configure as handoff

        return handoff(engine)
    if flags & {"relay", "tail"}:
        from nx_relay import configure

        return configure(engine, keys="csdpe" if "relay" in flags else "")
    return engine
