"""Spend each phase's beam at equal total cost, including the incoming path."""

import math

import torch
from five_flex import Search
from six_order import Reduced


def entries(source):
    """Sort once, grouping newly available roots by the number of moves paid."""
    cost = source[-1]
    order = cost.argsort(stable=True)
    lengths, counts = cost[order].unique_consecutive(return_counts=True)
    start = 0
    groups = {}
    for length, count in zip(lengths.tolist(), counts.tolist(), strict=True):
        groups[length] = order[start : start + count]
        start += count
    return groups


def advance(engine, key, layer, step, width, goal, visited, stats):
    """All candidates have equal cost. Only compare within the current phase."""
    x, signs, paths, last, debt = layer
    idx = engine.idx
    pad = len(idx.moves)
    value, logits = engine.models[key](x, signs)
    stats["evals"] += len(x)
    logp = logits.log_softmax(1)
    back = (
        logp.gather(1, idx.inv[last, None]).flatten()
        + math.log(len(engine.actions[key]))
    ).clamp_min(0)
    seam = last == pad
    back.masked_fill_(seam, 0)
    penalty = (0.60 * debt + 0.35 * back)[:, None] - logp
    valid = engine.allowed[key][last]
    if step:
        # Never combine two turns of the same block across a boundary.
        # Do not impose the full commuting order across different move sets.
        block = paths[:, step - 1].long() // 3
        valid &= (~seam[:, None]) | (
            block[:, None] != torch.arange(pad, device=x.device) // 3
        )
    score = (
        (value[:, None] + 0.26 * penalty)
        .masked_fill(~valid | goal[:, None], math.inf)
        .flatten()
    )
    scores, best = score.topk(min(width * 2, len(score)), largest=False)
    best = best[scores.isfinite()]
    if not len(best):
        return None
    parent, moves = best // pad, best % pad
    children = x[parent[:, None], idx.moves[moves]]
    keys = idx.hash(children)
    ordered, at = keys.sort(stable=True)
    mask = len(visited) - 1
    take = visited[ordered & mask] != ordered
    take[1:] &= ordered[1:] != ordered[:-1]
    rows = at[take].sort().values[:width]
    if not len(rows):
        return None
    kept = keys[rows]
    visited.scatter_reduce_(0, kept & mask, kept, "amax", include_self=False)
    move = moves[rows]
    chosen = parent[rows]
    trace = paths[chosen]
    trace[:, step] = move.byte()
    return (
        children[rows],
        signs[chosen] ^ engine.odd[move],
        trace,
        move,
        penalty.flatten()[best[rows]],
    )


def waves(engine, source, key, width, keep, extra, cap, stats):
    """Sequential implementation of phase mixing by total move count.

    A transition is one-way. Storing exits by cost then streaming them into
    the next phase has the same effect as running the two queues in tandem
    with independent beam and exit limits. No borrowing between phases.
    """
    starts = entries(source)
    slots = 1 << (width * 64 - 1).bit_length()
    dev = source[0].device
    visited = torch.zeros(slots, device=dev, dtype=torch.long)
    start = min(starts)
    stop = min(start + cap, source[2].shape[1] - 1)
    layer: tuple[torch.Tensor, ...] | None = None
    found = []
    count = 0
    injected = 0
    for step in range(start, stop + 1):
        ids = starts.get(step)
        if ids is not None:
            injected += len(ids)
            # Give late arrivals the median accumulated policy debt, so they
            # have no systematic advantage over already explored paths.
            debt = (
                torch.zeros(len(ids), device=dev)
                if layer is None
                else layer[4].median().expand(len(ids))
            )
            new = (
                source[0][ids],
                source[1][ids],
                source[2][ids],
                torch.full_like(ids, len(engine.idx.moves)),
                debt,
            )
            layer = (
                new
                if layer is None
                else tuple(torch.cat(t) for t in zip(layer, new, strict=True))
            )
        if layer is None:
            if step >= max(starts) or step >= stop:
                break
            continue
        x, signs, paths, _, _ = layer
        goal = engine.models[key].done(x, signs)
        hit = goal.nonzero().flatten()[: keep - count]
        if len(hit):
            if count == 0:
                stop = min(stop, step + extra)
            count += len(hit)
            found.append((x[hit], signs[hit], paths[hit], torch.full_like(hit, step)))
        if step >= stop or count >= keep:
            break
        layer = advance(engine, key, layer, step, width, goal, visited, stats)
    stats.setdefault("admitted", {})[key] = [len(source[0]), injected, len(starts)]
    if not count:
        stats[key] = [0, step - start, None]
        return None
    batch = tuple(torch.cat(a) for a in zip(*found, strict=True))
    stats[key] = [count, step - start, int(batch[3][0])]
    return batch


class WaveFront(Reduced):
    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        # Keep the original search as a rescue for diversified restarts.
        limit = keep if key == "t" else min(width, keep * 8, 65535)
        if key == "l" or price < 0.5:
            return super().transition(
                source, key, width, limit, extra, cap, stats, price, handoff
            )
        self.idx.stage = key
        return waves(self, source, key, width, limit, extra, cap, stats)


class WaveFive(Search):
    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        limit = keep if key == "e" else min(width, keep * 8, 65535)
        if key == "a":
            return super().transition(
                source, key, width, limit, extra, cap, stats, price, handoff
            )
        result = waves(self, source, key, width, limit, extra, cap, stats)
        if result is None:
            stats["failed"] = key
        return result


class OpenWaves(WaveFive):
    """Reinsert real A exits at their own price in an unrestricted D search."""

    def __init__(self, base, steps):
        super().__init__(base, base.models, "joint")
        self.steps = steps
        self.actions["d"] = list(range(36))
        self.allowed["d"] = self.idx.valid

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "d":
            from five_open import rewind

            source = rewind(self.idx, source, self.steps, anchor=True)
        count = stats["evals"]
        result = super().transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )
        if key == "d":
            # The mixture evaluates both networks on the current rows.
            stats["evals"] += stats["evals"] - count
        return result
