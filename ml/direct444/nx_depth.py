"""Plan legal widths for the next two matching bands.

After matching column b in rows a and a+1, the cuts a+1 .. b-1 are
interchangeable on every completed projection in this row. The next
search sees only whether a cut reaches b-1. An intermediate cut at b-2
can also prepare the following column without changing that decision.

Under the ordinary turns used to match b-1, the 96 off-centre contacts
of b-1 and b-2 undergo identical permutations. Their disagreement count
is therefore conserved until the next opportunity to choose widths. A
greedy extra cut is accepted only if it strictly decreases that count.
"""

from functools import lru_cache

import torch
from n_generic import layers
from nx_bands import assignments, project_moves, replay, transport


def plans(paths, a, b, pad, variants):
    """Allow an earlier provisional b-1 cut to become shallow again."""
    extra = 18 * (b - a - 2)
    high = paths // 18 == b - 1
    low = paths - high.long() * extra
    owner, choice, proposed = assignments(low, a, b, pad, variants)
    # A set bit toggles the existing decision, so mask zero always replays
    # the exact incoming path, including any previous provisional cuts.
    toggled = torch.where(high[owner], 2 * low[owner] + extra - proposed, proposed)
    return owner, choice, toggled


def projection(front, a, column):
    which = layers(front.g.n, a, a + 1, column, middle=True)
    return torch.tensor(front.g.grid[:, which][:, :, which].ravel(), device=front.dev)


@lru_cache(maxsize=4)
def exchanges(device):
    """Only sixteen of the 96 cells change when one extra slice turns."""
    _, moves, _ = transport(device)
    shallow = moves[36:54]
    wide = moves[54:72]
    changed = (shallow != wide).nonzero()[:, 1].view(18, 16)
    swapped = shallow.argsort(1).gather(1, wide.gather(1, changed))
    loc = torch.arange(16, device=device).repeat(len(moves), 1)
    alt = loc.clone()
    loc[36:54], alt[36:54] = changed, swapped
    return loc, alt


def prepare(next_start, later_start, paths, a, b, pad, *, refine=False):
    """Sweep cut decisions. In refine mode, track the pulled-back middle."""
    if b < a + (3 if refine else 4):
        raise ValueError("two pending columns are required")
    dev = paths.device
    _, moves, _ = transport(dev)
    loc, alt = exchanges(dev)
    projected = project_moves(paths, a, b, pad)
    y, z = next_start, later_start
    before = (y != z).sum(1)
    out = paths.clone()
    if refine:
        # The depth-two and depth-three half turns commute. Their relative
        # action is the same involution in either direction. A deeper fixed
        # physical cut must not be changed, even though it also projects to 3.
        physical = paths // 18
        high = physical == b - 1
        check = torch.where(
            high, projected - 18, torch.where(physical == a + 1, projected, 72)
        )
        delta = (1 - 2 * high.long()) * (18 * (b - a - 2))
    else:
        check = projected
    for col, m in enumerate(projected.T):
        both = moves[m]
        y = y.gather(1, both)
        z = z.gather(1, both)
        # Compare only the affected cells. loc == alt for all other turns.
        positions = loc[check[:, col]]
        target = y.gather(1, positions)
        old = z.gather(1, positions)
        new = z.gather(1, alt[check[:, col]])
        take = (target != new).sum(1) < (target != old).sum(1)
        z.scatter_(1, positions, torch.where(take[:, None], new, old))
        out[:, col] += take.long() * (delta[:, col] if refine else 18 * (b - a - 3))
    return out, before, (y != z).sum(1), z


def candidates(front, full, suffix, a, b, variants):
    dev = full.device
    sites, moves, weights = transport(dev)
    x = full.index_select(1, projection(front, a, b - 1))
    start = replay(
        x.index_select(1, sites),
        project_moves(suffix, a, b, front.pad),
        moves,
        72,
        True,
    )
    owner, choice, paths = plans(suffix, a, b, front.pad, variants)
    y = replay(start[owner], project_moves(paths, a, b, front.pad), moves, 72)
    keys = (y * weights).sum(1) + owner * 0x1DB49F3A993
    ordered, at = keys.sort(stable=True)
    unique = torch.ones_like(ordered, dtype=torch.bool)
    unique[1:] = (ordered[1:] != ordered[:-1]) | (owner[at[1:]] != owner[at[:-1]])
    use = at[unique].sort().values
    projected = x[owner[use]]
    projected[:, sites] = y[use]
    return owner[use], choice[use], paths[use], projected, start, keys[use]


def score(model, projected, stats):
    values = []
    for part in projected.split(32768):
        zeros = torch.zeros(len(part), dtype=torch.long, device=part.device)
        value, _ = model(part, zeros)
        values.append(value.masked_fill(model.done(part, zeros), 0.0))
    stats["evals"] += len(projected)
    return torch.cat(values)


def refine_primary(
    front, a, b, owner, proposed, projected, start, hashes, idx, value, stats
):
    """Optimize exact terminal mismatch, then require a better policy score."""
    sites, moves, weights = transport(start.device)
    middle = ((sites[::2] + sites[1::2]) // 2).repeat_interleave(2)
    target = projected[idx].index_select(1, middle)
    paths = proposed[idx]
    parents = owner[idx]
    anchor = replay(target, project_moves(paths, a, b, front.pad), moves, 72, True)
    paths, before, after, z = prepare(
        anchor, start[parents], paths, a, b, front.pad, refine=True
    )
    # Retain novel projected states only. The original pool already tested
    # every combination on short histories, where this cannot add anything.
    keys = (z * weights).sum(1) + parents * 0x1DB49F3A993
    ordered, at = keys.sort(stable=True)
    use = (after[at] < before[at]) & ~torch.isin(ordered, hashes)
    use[1:] &= ordered[1:] != ordered[:-1]
    fresh = at[use]
    if not len(fresh):
        return
    candidate = projected[idx[fresh]]
    candidate[:, sites] = z[fresh]
    cost = score(front.engines[9].models["9"], candidate, stats)
    improve = cost < value[idx[fresh]]
    ids = idx[fresh[improve]]
    proposed[ids] = paths[fresh[improve]]
    projected[ids] = candidate[improve]
    value[ids] = cost[improve]
    stats.setdefault("depth_refine", []).append([a, b, len(idx), len(fresh), len(ids)])


def lift(front, source, result, key, which, stats, variants=96, copies=4, history=10):
    """Drop-in alternative to nx_bands.lift. Keep original paths in the pool."""
    if result is None or key not in ("8", "9"):
        return result
    a, _, b = which[1:4]
    if b < a + 3 or copies < 1:
        return result
    if history < 0 or not 1 <= variants <= 256:
        raise ValueError("expected nonnegative history and 1..256 assignments")
    full, paths, cost, frames = result
    first = source[1].shape[1]
    if history:
        old_a, old_b, starts = getattr(front, "_depth_history", (None, None, []))
        if old_a != a or old_b != b + 1:
            starts = []
        starts = [*starts[-history:], first]
        front._depth_history = a, b, starts
        first = starts[0]
    suffix = paths[:, first:]
    owner, choice, proposed, projected, start, hashes = candidates(
        front, full, suffix, a, b, variants
    )
    choices = (choice > 0).nonzero().flatten()
    size = min(copies * len(cost), len(choices), 65535 - len(cost))
    if size <= 0:
        return result
    value = score(front.engines[9].models["9"], projected, stats)
    baseline = value[choice == 0]
    rank = value + 0.9 * (cost[owner] - cost[0]) - 0.15 * (baseline[owner] - value)
    budget = min(2 * size, len(choices)) if b >= a + 4 else size
    use = choices[rank[choices].topk(budget, largest=False).indices]
    if getattr(front, "depth_refine", False):
        refine_primary(
            front, a, b, owner, proposed, projected, start, hashes, use, value, stats
        )
        rank = value + 0.9 * (cost[owner] - cost[0]) - 0.15 * (baseline[owner] - value)
        use = choices[rank[choices].topk(budget, largest=False).indices]
    parent, moves = owner[use], proposed[use]
    if b >= a + 4:
        sites, table, _ = transport(full.device)
        future = projection(front, a, b - 2).index_select(0, sites)
        future_start = replay(
            full.index_select(1, future),
            project_moves(suffix, a, b - 1, front.pad),
            table,
            72,
            True,
        )
        moves, before, after, _ = prepare(
            start[parent], future_start[parent], moves, a, b, front.pad
        )
        # Preserve half the immediate favourites. Use the rest to improve
        # the pending column, paying attention to the actual inherited cost.
        reserve = size // 2
        adjusted = rank[use] + 0.13 * after.float()
        adjusted[:reserve] = -torch.inf
        pick = adjusted.topk(size, largest=False).indices
        parent, moves, use = parent[pick], moves[pick], use[pick]
        stats.setdefault("depth_lifts", []).append(
            [
                a,
                b,
                size,
                float(before[pick].float().mean()),
                float(after[pick].float().mean()),
            ]
        )
    roots = replay(full, suffix, front.moves, front.pad, True)
    grown = replay(roots[parent], moves, front.moves, front.pad)
    trace = torch.cat((paths[parent, :first], moves), 1)
    active = torch.tensor(
        front.g.grid[:, which][:, :, which].ravel(), device=full.device
    )
    if not torch.equal(
        grown.index_select(1, active), full.index_select(1, active)[parent]
    ):
        raise ValueError("lift changed the completed band")
    # Verify both the intended immediate assignment and the tertiary decision.
    cells, _, _ = transport(full.device)
    immediate = projection(front, a, b - 1).index_select(0, cells)
    actual = grown.index_select(1, immediate)
    if not torch.equal(actual, projected[use].index_select(1, cells)):
        raise ValueError("lift changed the predicted next contacts")
    if b >= a + 4 and not torch.equal(
        (actual != grown.index_select(1, future)).sum(1), after[pick]
    ):
        raise ValueError("lift changed the predicted disagreement count")
    stats.setdefault("band_lifts", []).append(
        [a, b, len(cost), len(owner), size, float(baseline.min() - value.min())]
    )
    costs = torch.cat((cost, cost[parent]))
    order = costs.argsort(stable=True)
    return (
        torch.cat((full, grown))[order],
        torch.cat((paths, trace))[order],
        costs[order],
        torch.cat((frames, frames[parent]))[order],
    )
