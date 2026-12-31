"""Look through exact phase exits, backing up the cost of the next search.

Use configure on the same plain engine as nx_relay.configure. The additional
work is confined to verified exits and their one-step predecessors.
"""

import math

import torch
from nx_relay import PAD, Beam
from nx_relay import configure as relay_configure

NEXT = {"c": "p", "s": "p", "d": "p", "p": "e", "e": "z"}


class Handoff(Beam):
    def __init__(self, beam, weight, probes):
        self.__dict__.update(vars(beam))
        self.weight = weight
        self.probes = probes
        self.final_orbit = True
        self.turns = {
            k: torch.tensor(a, device=self.idx.device, dtype=torch.long)
            for k, a in {
                "p": self.base.actions["p"],
                "e": self.base.actions["e"],
                "z": range(18),
            }.items()
        }

    def predict(self, key, x, last, stats):
        """One-step Bellman estimate, conditioned on the last paid turn."""
        nxt = NEXT[key]
        actions = self.turns[nxt]
        net = self.base.final.model if nxt == "z" else self.base.models[nxt]

        def run(states):
            # P, E and Z need neither a wing parity nor a naming mask.
            labels = torch.zeros(len(states), device=x.device, dtype=torch.long)
            value, logits = net(states, labels)
            done = (
                (states == self.idx.home).all(1)
                if nxt == "z"
                else net.done(states, labels)
            )
            stats["evals"] += len(states)
            return value.float().clamp_min(1).masked_fill(done, 0), logits

        pieces = []
        for xx, mm in zip(x.split(4096), last.split(4096), strict=True):
            value, logits = run(xx)
            possible = actions[None] // 3 != mm[:, None] // 3
            logp = logits.index_select(1, actions).masked_fill(~possible, -math.inf)
            choice = actions[logp.topk(self.probes, 1).indices]
            after = (
                xx[:, None, :]
                .expand(-1, self.probes, -1)
                .gather(2, self.idx.moves[choice])
            )
            child, _ = run(after.flatten(0, 1))
            cost = 1 + child.view(len(xx), self.probes).amin(1)
            blend = 0.4 * value + 0.6 * cost
            pieces.append(
                torch.where(
                    (cost == 1) | (value == 0), torch.minimum(cost, value), blend
                )
            )
        return torch.cat(pieces)

    def back_up(self, key, guide, x, signs, done, closing, score, lp, stats):
        rows, cols = (closing & ~done[:, None]).nonzero(as_tuple=True)
        if not len(rows):
            return
        moves = guide.choices[cols]
        y = x[rows[:, None], self.idx.moves[moves]]
        labels = guide.labels(y) if key == "c" else signs[rows] ^ self.base.odd[moves]
        # Never pass off-manifold stickers to the next model, even if a
        # component test gets relaxed in a later revision.
        ok = self.base.models[key].done(y, labels)
        rows, moves, y = rows[ok], moves[ok], y[ok]
        if not len(rows):
            return
        costs = self.predict(key, y, moves, stats)
        # Compare siblings within this layer. A shift in the next value
        # function's calibration should not delay a whole phase.
        shift = (costs - costs.mean()).clamp(-4, 2) * self.weight
        lp[rows, moves] -= 0.85 * shift
        best = torch.full_like(score, math.inf)
        best.scatter_reduce_(0, rows, shift, "amin")
        score.add_(0.65 * best.masked_fill(~best.isfinite(), 0))
        counts = stats.setdefault("backups", {})
        counts[key] = counts.get(key, 0) + len(rows)

    def evaluate(self, key, x, signs, stats):
        if key == "e" and not self.final_orbit:
            return super().evaluate(key, x, signs, stats)
        guide = self.guides[key]
        model = self.base.models[key]
        stats["evals"] += len(x)
        chunks = []
        for xx, ss in zip(x.split(32768), signs.split(32768), strict=True):
            value, logits = model(xx, ss)
            score, lp = value.float(), logits.float().log_softmax(1)
            done = model.done(xx, guide.labels(xx) if key == "c" else ss)
            # Same prior as Guidance.adjust, retaining its exact closing
            # mask for the backup before the child beam is pruned.
            d = guide.scores(xx, ss)
            now, after = d[:, :1], d[:, 1:]
            closing = after == 0
            gain = (now - after).clamp(-5, 5)
            delta = (0.22 if key == "e" else 0.35) * self.strength * gain
            lp[:, guide.choices] += delta + 12.0 * closing
            score += self.strength * (0.055 if key == "e" else 0.08) * now.flatten()
            score.masked_fill_(closing.any(1), 1.0)
            self.back_up(key, guide, xx, ss, done, closing, score, lp, stats)
            chunks.append((score, lp, done))
        return tuple(torch.cat(t) for t in zip(*chunks, strict=True))

    def search(self, source, key, width, keep, extra, cap, stats):
        if key == "e" and not self.final_orbit:
            return super().search(source, key, width, keep, extra, cap, stats)
        # Harvest additional exits inside the same depth and beam limits.
        pool = max(keep, min(width, 3 * keep, 65535))
        result = super().search(source, key, width, pool, extra, cap, stats)
        if result is None or len(result[0]) <= keep:
            return result
        x, _, paths, cost = result
        last = paths.gather(1, (cost - 1).clamp_min(0)[:, None]).flatten().long()
        last.masked_fill_(cost == 0, PAD)
        remaining = self.predict(key, x, last, stats)
        rank = cost + self.weight * remaining
        # Protect the shortest prefixes. Spend the rest of the pool on
        # promising continuations, retaining nondecreasing paid order.
        rank[: max(1, keep // 4)] = -math.inf
        take = rank.argsort(stable=True)[:keep].sort().values
        stats.setdefault("handoffs", {})[key] = [len(cost), keep]
        stats[key][0] = keep
        return tuple(v[take] for v in result)


def configure(
    engine,
    factor=2.0,
    *,
    keys="csdpe",
    strength=1.0,
    pool=8,
    radius=None,
    inverse=True,
    weight=0.85,
    probes=2,
):
    """Return a separate configured engine. No extra weights required."""
    if (
        not math.isfinite(weight)
        or not 0 <= weight <= 3
        or not isinstance(probes, int)
        or not 1 <= probes <= 8
    ):
        raise ValueError("use weight 0..3 and 1..8 probes")
    result = relay_configure(
        engine,
        factor,
        keys=keys,
        strength=strength,
        pool=pool,
        radius=radius,
        inverse=inverse,
    )
    if not keys or not weight:
        return result
    projected = hasattr(result, "projections")
    relay = (
        result
        if not projected
        else (result.bridge if result.bridge is not None else result.relay)
    )
    beam = Handoff(relay.relay_beam, weight, probes)
    relay.relay_beam = beam
    relay.transition = beam.transition
    if projected and len(result.projections) > 1:
        original = result.reduce

        def reduce(batch, k, width, keep, stats, cap=40):
            # On intermediate orbits E leads to another projection, not Z.
            beam.final_orbit = k == 1
            try:
                return original(batch, k, width, keep, stats, cap)
            finally:
                beam.final_orbit = True

        result.reduce = reduce
    return result
