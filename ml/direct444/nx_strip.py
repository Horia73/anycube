"""Choose spare cut depths inside one centre row, preserving earlier axes."""

from functools import lru_cache

import numpy as np
import torch
from n_generic import Generic, layers
from n_geometry import Geometry
from n_model import layout
from nx_rim import inverse, replay


@lru_cache(maxsize=12)
def transport(size, device):
    """Orbits touching the next depth, represented by local depth two.

    All unprocessed depths between a and b experience exactly the same
    cut pattern. For the inner-axis check they can be represented by
    b-1, including on the diagonal. Any depths beyond the deepest cut are
    likewise indistinguishable and collapse to a middle layer. Physical
    candidates are still checked on every inner site before handoff.
    """
    g = Geometry(size)
    seven = Geometry(7)
    # Of the 24 three-cell strips of the next search only the two ends
    # are affected. These 48 locations form two complete oblique orbits.
    ends = layout(seven)[1][:, (0, 2)].ravel()
    which = layers(size, 1, 2, middle=True)
    visible = g.grid[:, which][:, :, which].ravel()[ends]
    axis = np.arange(size)
    depth = np.minimum(axis, size - 1 - axis)
    core = (depth[:, None] >= 2) & (depth >= 2)
    touches = (depth[:, None] == 2) | (depth == 2)
    protected = g.grid[:, core & touches].ravel()
    sites = np.r_[visible, protected]
    lookup = np.full(len(g.home), -1)
    lookup[sites] = np.arange(len(sites))
    perm = lookup[g.perm[:, sites]]
    if (perm < 0).any() or len(np.unique(sites)) != len(sites):
        raise ValueError("the next strip and its protected orbits must be closed")
    return (
        sites,
        torch.tensor(ends, device=device),
        torch.tensor(np.vstack((perm, np.arange(len(sites)))), device=device),
        torch.tensor(1 << np.arange(48), device=device),
    )


def assignments(suffix, a, b, trials):
    """All short masks, then single cuts and deterministic combinations."""
    flexible = suffix // 18 == a
    count = flexible.sum(1)
    slot = flexible.cumsum(1) - 1 - (count - 60).clamp_min(0)[:, None]
    flexible &= slot >= 0
    count = count.clamp_max(60)
    number = torch.arange(trials + 1, device=suffix.device)
    owner, choice = (number[None] < (1 << count[:, None])).nonzero(as_tuple=True)
    k = count[owner]
    large = (1 << k) > trials + 1
    mix = (choice * 0x4F1BBCDC9E3779B1 + owner * 0x1DB49F3A045D9F3B) & ((1 << k) - 1)
    alt = torch.where(choice <= k, 1 << (choice - 1).clamp(0, 59), mix)
    mask = torch.where(large & (choice != 0), alt, choice)
    change = ((mask[:, None] >> slot[owner].clamp_min(0)) & 1).bool() & flexible[owner]
    changed = suffix[owner] + 18 * (b - 1 - a) * change.long()
    flip = (change & (suffix[owner] % 3 != 1)).sum(1) % 2
    return owner, choice, changed, flip


def route(path, a, b, high, pad):
    """Map all selected physical cuts, including both halves of a race."""
    depth = path // 18
    projected = (depth >= a).long() + (depth >= b - 1).long()
    projected += (depth - b + 1).clamp(0, high - b + 1)
    return torch.where(path == pad, 72 + 18 * (high - b), 18 * projected + path % 18)


def alternatives(front, full, suffix, key, a, b, high, trials):
    g = front.g
    n = g.n
    axes = layers(
        n, a, b - 1, *range(b, high + 1), middle=n % 2 == 1 or high < n // 2 - 1
    )
    sites, ends, moves, weights = transport(len(axes), front.dev)
    select = torch.tensor(g.grid[:, axes][:, :, axes].ravel()[sites], device=front.dev)
    old = full.index_select(1, select)
    back = torch.where(suffix == front.pad, front.pad, inverse(suffix)).flip(1)
    root = replay(old, route(back, a, b, high, front.pad), moves)
    owner, choice, changed, flip = assignments(suffix, a, b, trials)
    new = replay(root[owner], route(changed, a, b, high, front.pad), moves)
    axis = int(key == "l")
    inner = new[:, 48:] % 3
    target = old[owner, 48:] % 3
    same = (inner == 1) == (target == 1) if axis else inner == target
    feasible = same.all(1)
    parity = (
        torch.zeros_like(owner) if axis else 2 * (front.sign(full, b - 1)[owner] ^ flip)
    )
    # Stable sorting keeps the unmodified path for its own signature.
    signature = ((new[:, :48] % 3 == axis) * weights).sum(1) + (parity << 47)
    rows = feasible.nonzero().flatten()
    codes, order = signature[rows].sort(stable=True)
    rows = rows[order]
    parents = owner[rows]
    unique = torch.ones_like(rows, dtype=torch.bool)
    unique[1:] = (codes[1:] != codes[:-1]) | (parents[1:] != parents[:-1])
    use = rows[unique].sort().values
    which = layers(n, a, b - 1, middle=True)
    read = torch.tensor(g.grid[:, which][:, :, which].ravel(), device=front.dev)
    x = full.index_select(1, read)[owner[use]]
    x[:, ends] = new[use, :48]
    return owner[use], choice[use], changed[use], x, parity[use], len(owner)


def lift(front, source, result, key, a, b, high, stats, trials, copies, start=None):
    full, paths, cost, frames = result
    if start is None:
        start = source[1].shape[1]
    suffix = paths[:, start:]
    if b <= a + 1 or not suffix.shape[1]:
        return result
    owner, choice, moved, x, parity, total = alternatives(
        front, full, suffix, key, a, b, high, trials
    )
    entry = [key, a, b, high, len(full), total, len(owner), 0, 0.0]
    stats.setdefault("strip", []).append(entry)
    if len(owner) <= len(full):
        return result
    model = front.engines[7].models[key]
    values = []
    for batch, p in zip(x.split(32768), parity.split(32768)):
        value, logits = model(batch, p)
        if front.delay_sign and a > 1:
            p = torch.zeros_like(p)
        distance = (value - 0.18 * logits.log_softmax(1).amax(1)).clamp_min(0.5)
        values.append(distance.masked_fill(model.done(batch, p), 0))
    stats["evals"] += len(owner)
    value = torch.cat(values)
    baseline = value[choice == 0]
    rank = value + 0.9 * (cost[owner] - cost[0]) - 0.15 * (baseline[owner] - value)
    variants = (choice != 0).nonzero().flatten()
    size = min(copies * len(full), len(variants), 65536 - len(full))
    if size <= 0:
        return result
    use = variants[rank[variants].topk(size, largest=False).indices]
    parent = owner[use]
    turns = moved[use]
    back = torch.where(suffix == front.pad, front.pad, inverse(suffix)).flip(1)
    roots = replay(full, back, front.moves)
    after = replay(roots[parent], turns, front.moves)
    # All cells outside the changed depth interval must be identical.
    # Within it, previous inner axes must still be correct, even where
    # the small cube used only one representative of an entire band.
    g = front.g
    i = np.arange(g.n)
    d = np.minimum(i, g.n - 1 - i)
    fixed = np.flatnonzero((d <= a) | (d >= b))
    sites = torch.tensor(g.grid[:, fixed][:, :, fixed].ravel(), device=front.dev)
    if not torch.equal(
        after.index_select(1, sites), full[parent].index_select(1, sites)
    ):
        raise ValueError("a spare cut changed an already processed strip")
    inner = g.grid[:, a + 1 : -a - 1, a + 1 : -a - 1].ravel()
    target = torch.tensor(g.home[inner] % 3, device=front.dev)
    actual = after.index_select(1, torch.tensor(inner, device=front.dev)) % 3
    valid = (actual == 1) == (target == 1) if key == "l" else actual == target
    if not bool(valid.all()):
        raise ValueError("a spare cut disturbed a protected inner axis")
    if key == "u" and not torch.equal(front.sign(after, b - 1) * 2, parity[use]):
        raise ValueError("inconsistent next wing sign")
    entry[7] = size
    entry[8] = float(baseline.min() - value.min())
    trace = torch.cat((paths[parent, :start], turns), 1)
    extra = (after, trace, cost[parent], frames[parent])
    grown = tuple(torch.cat((v, w), 0) for v, w in zip(result, extra))
    order = grown[2].argsort(stable=True)
    return tuple(v[order] for v in grown)


def install(front, trials=64, copies=2, *, keys="lu", history=0):
    """Install after nx_axes and nx_rim. Original exits always survive.

    History reconsiders earlier segments of this same row. The previous
    shifts of a cut reached depth b or deeper, so all earlier physical
    depths still have a representative in the expanded projection.
    """
    if not isinstance(front, Generic) or front.g.n < 8 or hasattr(front, "strip_lift"):
        raise ValueError("install once on a Generic front of size 8 or larger")
    if (
        keys not in ("l", "u", "lu")
        or not 1 <= trials <= 256
        or copies < 1
        or not 0 <= history <= 3
    ):
        raise ValueError("invalid strip trial budget or phases")
    original = front.step
    previous = None
    starts: list[tuple[int, int]] = []

    @torch.inference_mode()
    def step(source, key, which, width, keep, stats, cap):
        nonlocal previous
        paired = len(stats.get("paired", ()))
        result = original(source, key, which, width, keep, stats, cap)
        if result is None or result is source or key not in keys:
            return result
        a, high = which[1:3]
        # The paired wrapper performs both stages on the first call,
        # including a split winner. Its second call returns source itself.
        b = high - int(len(stats.get("paired", ())) > paired)
        if previous != (key, a, high + 1):
            starts.clear()
        starts.append((high, source[1].shape[1]))
        del starts[: -(history + 1)]
        previous = (key, a, b)
        deepest, start = starts[0]
        return lift(
            front, source, result, key, a, b, deepest, stats, trials, copies, start
        )

    front.__dict__.update(step=step, strip_lift=True)
