"""Search projected nine-layer bands by comparing only their active contacts.

Each of the two rows has eight contact triples per axis. After axis staging,
each of these six sets has two possible colours. Swapping both colours in
any one set preserves the goal, the action of every allowed turn and the
contact model's features. Keep the actual colours for replay and quotient
only the duplicate key.
"""

import math
from copy import copy
from functools import lru_cache

import numpy as np
import torch
from n_band import ACTIONS, bands
from n_contacts import Contact
from n_generic import Rows
from n_geometry import Geometry


class Compact:
    def __init__(self, base):
        g = Geometry(9)
        self.device = dev = base.idx.device
        sites = bands(g).ravel()
        inverse = np.full(len(g.home), -1)
        inverse[sites] = np.arange(len(sites))
        perm = inverse[g.perm[:, sites]]
        groups = np.arange(len(sites)) // 24
        if not (perm >= 0).all() or not (perm[ACTIONS] // 24 == groups).all():
            raise ValueError("the six contact sets must be closed")
        self.sites = torch.tensor(sites, device=dev)
        self.inverse = torch.tensor(inverse, device=dev)
        self.moves = torch.tensor(perm, device=dev)
        self.inv = base.idx.inv
        self.weights = torch.tensor(
            np.random.default_rng(81527).integers(
                1, 2**61, size=len(sites), dtype=np.int64
            ),
            device=dev,
        )
        self.total = self.weights.view(6, 24).sum(1)
        self.perm = perm

    def hash(self, states):
        # Each component has two possible names for each of its two colours.
        # Negating a signed sum leaves its absolute value unchanged.
        h = ((states < 3) * self.weights).view(-1, 6, 24).sum(2)
        return (2 * h - self.total).abs().sum(1)


class Look:
    """Exact counts of unmatched triples after a turn and one more deep cut."""

    def __init__(self, compact):
        perm = compact.perm[ACTIONS]
        cut = perm[-6:]
        # Every binary triple has either zero or two disagreeing pairs.
        triples = np.arange(144).reshape(-1, 3)
        i, j = np.triu_indices(3, 1)
        edges = np.stack((triples[:, i], triples[:, j]), 2).reshape(-1, 2)
        # Only the six deepest half turns can break up a triple.
        lines = np.vstack((np.arange(144), cut, perm[:, cut].reshape(-1, 144)))
        pairs = np.sort(lines[:, edges], axis=2)
        read, ids = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
        dense = np.zeros((len(read), len(lines)), dtype=np.float32)
        dense[ids.reshape(len(lines), -1), np.arange(len(lines))[:, None]] = 0.5
        dev = compact.device
        self.i, self.j = torch.tensor(read.T.copy(), device=dev)
        self.weight = torch.tensor(
            dense,
            dtype=torch.float16 if dev == "cuda" else torch.float32,
            device=dev,
        )
        self.actions = torch.tensor(ACTIONS, device=dev)
        self.first = torch.tensor([0] * 30 + list(range(1, 7)), device=dev)
        m = np.array(ACTIONS) // 3
        allowed = (m[:, None] % 3 != m[-6:] % 3) | (m[:, None] < m[-6:])
        self.allowed = torch.tensor(allowed, device=dev)

    def distances(self, x):
        neq = x.index_select(1, self.i) != x.index_select(1, self.j)
        counts = neq.to(self.weight.dtype) @ self.weight
        now = counts[:, :1]
        one = counts.index_select(1, self.first)
        two = counts[:, 7:].view(-1, 36, 6)
        best = two.masked_fill(~self.allowed, 49).amin(2).minimum(one)
        return now, one, best

    def score(self, x, value, logits, strength):
        now, one, best = self.distances(x)
        adjust = (0.20 * (now - one) + 0.18 * (now - best)).clamp(-1.8, 2.2)
        adjust = strength * adjust + (best == 0) * 9.0 + (one == 0) * 10.0
        logits[:, self.actions] += adjust.float()
        value = torch.where((best == 0).any(1), value.clamp_max(2.0), value)
        return value, logits


def distance_table(moves, sets, rank, patterns):
    """Breadth-first search in a single axis/row, ignoring the other five."""
    locations = np.empty(24, np.int32)
    locations[sets] = np.arange(8)
    if not (np.sort(moves[:, sets], axis=2) == sets).all():
        raise ValueError("the independent cell orbits changed")
    changed = patterns[:, locations[moves[:, sets]]]
    lookup = rank[(changed * (1 << np.arange(8))).sum(3)].astype(np.int32)
    codes = np.arange(70**3, dtype=np.int32)
    graph = lookup[codes // 4900, :, 0] * 4900
    graph += lookup[(codes // 70) % 70, :, 1] * 70
    graph += lookup[codes % 70, :, 2]
    dist = np.full(len(codes), 127, dtype=np.int8)
    layer = np.arange(70) * 4971
    dist[layer] = 0
    depth = 0
    while len(layer):
        depth += 1
        children = graph[layer].ravel()
        layer = np.unique(children[dist[children] == 127])
        dist[layer] = depth
    if (dist == 127).any():
        raise ValueError("unreachable band component")
    return dist, dist[graph]


@lru_cache(maxsize=1)
def pattern_tables():
    g = Geometry(9)
    sites = bands(g).ravel()
    inverse = np.full(len(g.home), -1)
    inverse[sites] = np.arange(len(sites))
    moves = inverse[g.perm[ACTIONS][:, sites]].reshape(-1, 6, 24) % 24
    # Each orbit takes exactly one sticker from each of the eight triples.
    # Close under arbitrary compositions, not just immediate moves.
    groups = []
    for j in range(3):
        at = np.array([j])
        while len(at) < 8:
            nxt = np.unique(moves[:, :, at])
            if len(nxt) <= len(at):
                raise ValueError("invalid contact component")
            at = nxt
        groups.append(at)
    sets = np.stack(groups)
    if not (sets // 3 == np.arange(8)).all():
        raise ValueError("expected one member of each triple")
    rank = np.full(256, -1, dtype=np.int32)
    masks = np.array([i for i in range(256) if i.bit_count() == 4])
    rank[masks] = np.arange(70)
    patterns = masks[:, None] >> np.arange(8) & 1
    ids, offsets, cache = [], [], {}
    tables: list[tuple] = []
    for k in range(6):
        distinct, rows = np.unique(moves[:, k], axis=0, return_inverse=True)
        signature = distinct.tobytes()
        if signature not in cache:
            cache[signature] = len(tables)
            tables.append(distance_table(distinct, sets, rank, patterns))
        ids.append(rows.ravel())
        offsets.append(cache[signature] * 70**3)
    distance, children = (np.concatenate(cols) for cols in zip(*tables, strict=True))
    return sets, rank, np.stack(ids), np.array(offsets), distance, children


class Patterns:
    """Exact cost in each independent projection, shared among equivalent axes."""

    def __init__(self, dev):
        sets, rank, choices, offsets, distance, children = pattern_tables()
        self.select = torch.tensor(
            (sets + 24 * np.arange(6)[:, None, None]).ravel(), device=dev
        )
        self.bits = 1 << torch.arange(8, device=dev)
        self.rank = torch.tensor(rank, device=dev)
        self.choices = torch.tensor(choices, device=dev)
        self.offset = torch.tensor(offsets, device=dev)
        self.distance = torch.tensor(distance, device=dev)
        self.children = torch.tensor(children, device=dev)
        self.actions = torch.tensor(ACTIONS, device=dev)

    def ranks(self, x):
        p = x.index_select(1, self.select).view(-1, 6, 3, 8) < 3
        return self.rank[(p * self.bits).sum(3)]

    def coordinates(self, x):
        a, b, c = self.ranks(x).unbind(2)
        return self.offset + 4900 * a + 70 * b + c

    def score(self, x, value, logits, strength):
        code = self.coordinates(x)
        here = self.distance[code].float()
        nearby = self.children[code[:, :, None], self.choices]
        gain = here.sum(1, keepdim=True) - nearby.sum(1, dtype=torch.float32)
        logits[:, self.actions] += strength * 0.28 * gain
        value = value + strength * 0.055 * here.sum(1)
        return value, logits


class Guidance(Contact):
    """Reuse the original network on the compact state with remapped indices."""

    def __init__(self, model, compact, strength, pdb):
        torch.nn.Module.__init__(self)
        self.count = model.count
        self.match = False
        self.body = model.body
        self.src = compact.inverse[model.src]
        self.dst = compact.inverse[model.dst]
        if bool(((self.src < 0) | (self.dst < 0)).any()):
            raise ValueError("non-contact model inputs")
        self.look = Look(compact)
        self.strength = strength
        self.patterns = Patterns(compact.device) if pdb else None
        self.pdb = pdb

    def forward(self, x, parity):
        value, logits = super().forward(x, parity)
        if self.patterns is not None:
            value, logits = self.patterns.score(x, value, logits, self.pdb)
        if self.strength is None:
            return value, logits
        # Bound temporary lookahead memory even for very wide beams.
        for begin in range(0, len(x), 65536):
            s = slice(begin, begin + 65536)
            value[s], logits[s] = self.look.score(
                x[s], value[s], logits[s], self.strength
            )
        return value, logits


class Children(Rows):
    """Prune after scoring a wider set of unique child states. Carry their
    logits into the next beam so each retained state is evaluated only once.
    """

    def __init__(self, base, factor):
        self.odd = base.odd
        self.actions = base.actions
        self.allowed = base.allowed
        self.factor = factor

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        idx = self.idx
        model = self.models[key]
        x, signs, paths, cost = source
        dev = x.device
        pad = len(idx.moves)
        last = torch.full_like(cost, pad)
        slots = 1 << (width * 64 - 1).bit_length()
        visited = torch.zeros(slots, device=dev, dtype=torch.long)
        value, logits = model(x, signs)
        stats["evals"] += len(x)
        logp = logits.log_softmax(1)
        debt = torch.zeros_like(value)
        goal = model.done(x, signs)
        found = []
        count = 0
        stop = cap
        budget = int(self.factor * width)
        for depth in range(cap + 1):
            ids = goal.nonzero().flatten()
            if len(ids):
                if not count:
                    stop = min(cap, depth + extra)
                count += len(ids)
                found.append((x[ids], signs[ids], paths[ids], cost[ids]))
            if depth >= stop or count >= keep:
                break
            valid = self.allowed[key][last] & ~goal[:, None]
            back = (
                logp.gather(1, idx.inv[last, None]).flatten() + math.log(len(ACTIONS))
            ).clamp_min(0)
            back.masked_fill_(last == pad, 0)
            penalty = (0.60 * debt + 0.35 * back)[:, None] - logp
            score = (
                ((value + price * cost)[:, None] + 0.26 * penalty)
                .masked_fill(~valid, math.inf)
                .flatten()
            )
            scores, best = score.topk(min(2 * budget, len(score)), largest=False)
            best = best[scores.isfinite()]
            if not len(best):
                break
            parent, m = best // pad, best % pad
            y = x[parent[:, None], idx.moves[m]]
            keys = idx.hash(y)
            ordered, at = keys.sort(stable=True)
            take = visited[ordered & (slots - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            rows = at[take].sort().values[:budget]
            if not len(rows):
                break
            child = y[rows]
            parent = parent[rows]
            m = m[rows]
            debt = penalty.flatten()[best[rows]]
            values, logits = model(child, signs[parent])
            stats["evals"] += len(child)
            lp = logits.log_softmax(1)
            undo = (
                lp.gather(1, idx.inv[m, None]).flatten() + math.log(len(ACTIONS))
            ).clamp(0, 3.5)
            complete = model.done(child, signs[parent])
            rank = values + price * cost[parent] + 0.17 * debt + 0.31 * undo
            rank = torch.where(complete, cost[parent] - 1000, rank)
            pick = rank.topk(min(len(rows), width), largest=False).indices
            new_keys = keys[rows[pick]]
            visited.scatter_reduce_(
                0, new_keys & (slots - 1), new_keys, "amax", include_self=False
            )
            x, value, logp = child[pick], values[pick], lp[pick]
            goal, debt, last = complete[pick], debt[pick], m[pick]
            chosen = parent[pick]
            signs, cost, paths = signs[chosen], cost[chosen], paths[chosen]
            paths.scatter_(1, cost[:, None], last[:, None].byte())
            cost = cost + 1
        if not found:
            stats[key] = [0, depth, None]
            return None
        batch = tuple(torch.cat(t) for t in zip(*found, strict=True))
        use = batch[3].argsort(stable=True)[:keep]
        stats[key] = [len(use), depth, int(batch[3][use[0]])]
        return tuple(v[use] for v in batch)


class Matching(Rows):
    """Keep the caller's full input format for history lifts and restarts."""

    def __init__(self, base, strength, factor, pdb):
        self.idx, self.odd = base.idx, base.odd
        self.models, self.actions, self.allowed = (
            base.models,
            base.actions,
            base.allowed,
        )
        self.search = copy(base) if factor == 1 else Children(base, factor)
        compact = Compact(base)
        self.search.idx = compact
        self.search.models = {"9": Guidance(self.models["9"], compact, strength, pdb)}
        self.moves = torch.cat(
            (self.idx.moves, torch.arange(486, device=self.idx.device)[None])
        )

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        x, parity, paths, cost = source
        if len(x) > 65535:
            raise ValueError("too many band starts")
        ids = torch.arange(len(x), device=x.device)
        # A diversified restart may have several starts with the same original
        # parent. Store the exact local origin until full replay is complete.
        trace = torch.cat((paths, (ids[:, None] // 256).byte(), ids[:, None].byte()), 1)
        sites = self.search.idx.sites
        active = x.index_select(1, sites)
        patterns = self.search.models[key].patterns
        if patterns is not None and bool((patterns.ranks(active) < 0).any()):
            raise ValueError("unbalanced contact orbit")
        result = self.search.transition(
            (active, parity, trace, cost),
            key,
            width,
            keep,
            extra,
            cap,
            stats,
            price,
            handoff,
        )
        if result is None:
            return None
        active, signs, trace, paid = result
        ids = trace[:, -2].long() * 256 + trace[:, -1].long()
        trace = trace[:, :-2]
        stop = int(paid.max())
        columns = torch.arange(stop, device=x.device)
        new = (columns >= cost[ids, None]) & (columns < paid[:, None])
        seq = torch.where(new, trace[:, :stop].long(), 72)
        full = x[ids]
        for m in seq.T:
            full = full.gather(1, self.moves[m])
        if not torch.equal(full.index_select(1, sites), active):
            raise ValueError("compact band replay mismatch")
        return full, signs, trace, paid


def install(front, strength=1.0, factor=1, pdb=0.0):
    """Install after n_relax.configure with the bands option.

    strength=None suppresses the two-step contact score. factor>1 evaluates
    extra children and pdb>0 adds estimated progress on the exact component
    tables. Only the six individual distances are exact, not their sum.
    """
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("child evaluation factor must be at least one")
    if not math.isfinite(pdb) or (strength is not None and not math.isfinite(strength)):
        raise ValueError("expected finite score weights")
    base = front.engines[9]
    if isinstance(base, Matching) or not isinstance(base.models["9"], Contact):
        raise TypeError("expected an unmodified nine-layer contact engine")
    front.engines[9] = Matching(base, strength, factor, pdb)
    return front
