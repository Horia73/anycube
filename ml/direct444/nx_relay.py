"""Neural search with exact one-turn tests and small projected distance tables.

Apply configure(engine) to a fresh five-layer search or to an Orbits engine.
Only ranking and beam pruning use the projections. All actual moves, costs,
frame metadata and final replay stay in the original sticker coordinates.
"""

import math
from copy import copy
from functools import lru_cache
from itertools import permutations

import numpy as np
import torch
from five import CENTRES, HOME
from five_bridge import OPEN
from five_stages import IDS, MID, READ, WIDE_Q, WINGS5, E, G, H, center_orbit

ACTIONS = {"c": H, "s": H, "d": OPEN, "p": G, "e": E}
PAD = 36


def lookup(graph, goals):
    """Distances in an inverse-closed action graph, including every child."""
    d = np.full(len(graph), 127, np.uint8)
    layer = np.asarray(goals, dtype=np.int64)
    depth = 0
    while len(layer):
        d[layer] = depth
        depth += 1
        children = graph[layer].ravel()
        layer = np.unique(children[d[children] == 127])
    return np.column_stack((d, d[graph]))


def center_table(cube, sites, actions, terminal, axis):
    """Distances on a 16-site centre component with balanced binary labels."""
    pieces = np.searchsorted(sites, cube.perm[actions][:, sites])
    if not np.array_equal(sites[pieces], cube.perm[actions][:, sites]):
        raise ValueError("centre component is not closed")
    bits = 1 << np.arange(16)
    if axis:
        targets = HOME[sites][None] % 3 == 0
    elif terminal:
        targets = center_orbit(cube, sites, terminal) < 3
    else:
        targets = HOME[sites][None] < 3
    # Compute only the reachable part. Rotation constraints reduce it to
    # as few as six rows for the R/L and F/B components of E.
    start = targets @ bits
    distance = np.full(65536, 127, np.uint8)
    graph = np.zeros((65536, len(actions)), np.int32)
    depth = 0
    while len(start):
        distance[start] = depth
        raw = (start[:, None] & bits) != 0
        nxt = raw[:, pieces] @ bits
        graph[start] = nxt
        start = np.unique(nxt[distance[nxt] == 127])
        depth += 1
    return np.column_stack((distance, distance[graph]))


def transfers(cube, actions):
    slots = np.vstack((WINGS5, MID))
    a, b = HOME[cube.perm[actions][:, slots]].transpose(2, 0, 1)
    code = IDS[6 * a + b].astype(np.int64)
    return code[:, :24], code[:, 24:]


def split_matrix(cube, key):
    """Exact wing and midge mismatches for the current state and every move."""
    wings, mid = transfers(cube, ACTIONS[key])
    wings = np.vstack((np.arange(24), wings))
    mid = np.vstack((np.arange(12), mid))
    low = wings.argsort(1) < 12
    upright = np.take_along_axis(mid, (mid % 12).argsort(1), axis=1) < 12
    if key == "p":
        # Each of the four equator slots requires both wings to name the
        # corresponding middle. In G, neither wing half changes orientation.
        if not (low == low[:1]).all() or not upright.all():
            raise ValueError("P changed the split convention")
        matrix = np.zeros((len(wings), 24, 12), np.float32)
        row = np.arange(len(wings))[:, None]
        for offset in (0, 12):
            matrix[row, wings[:, 8 + offset : 12 + offset], mid[:, 8:]] = 1
        return matrix.reshape(len(wings), -1).T
    # At C, D and S, a wing is named by its current middle slot and signed
    # relative to its orientation. Each legal move permutes both sets of
    # slots, and can flip a middle, but cannot flip a directed wing.
    agree = low[:, :, None] == upright[:, None, :]
    return (2 * agree.reshape(len(low), -1).astype(np.float32) - 1).T


@lru_cache(maxsize=1)
def permutations8():
    states = np.array(list(permutations(range(8))), dtype=np.uint8)
    powers = 1 << (3 * np.arange(7))
    rank = np.full(1 << 21, -1, np.int32)
    rank[states[:, :7] @ powers] = np.arange(len(states))
    return states, powers, rank


def relative_table(take, names):
    """Distance to equal permutations of two eight-piece lists under E."""
    states, powers, rank = permutations8()
    graph = np.empty((len(states), len(take)), np.int32)
    for i, (slots, rename) in enumerate(zip(take, names, strict=True)):
        child = rename.argsort()[states[:, slots[:7]]]
        graph[:, i] = rank[child @ powers]
    return lookup(graph, [0])


class Guidance:
    """Exact component distances and immediate goals for the entire action set."""

    def __init__(self, cube, key, device):
        self.key = key
        self.actions = ACTIONS[key]

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.read = tensor(READ)
        self.ids = tensor(IDS)
        self.bits = tensor(1 << np.arange(16))
        axes = [CENTRES[HOME[CENTRES] % 3 == i] for i in range(3)]
        self.centers = []
        if key in "csd":
            goals = [(axes[1], G, False)]
            if key == "d":
                # R/L remains fixed, but U/D and F/B can exchange colours
                # independently in the two 16-site orbits.
                remaining = np.sort(np.r_[axes[0], axes[2]])
                orbits = np.unique(np.sort(cube.frames[:, CENTRES].T, axis=1), axis=0)
                goals.extend(
                    (np.intersect1d(remaining, orbit), [], True) for orbit in orbits
                )
        elif key == "p":
            goals = [(s, E, False) for s in axes[1:]]
        else:
            goals = [(s, [], False) for s in axes]
        for sites, terminal, axis in goals:
            table = center_table(cube, sites, self.actions, terminal, axis)
            self.centers.append((tensor(sites), tensor(table), axis))
        if key == "e":
            w, m = transfers(cube, E)
            low, high, mid = w[:, :8], w[:, 12:20] - 12, m[:, :8]
            if any(
                not (np.sort(a, axis=1) == np.arange(8)).all() for a in (low, high, mid)
            ):
                raise ValueError("E must preserve the eight-edge subset")
            _, powers, rank = permutations8()
            self.powers, self.rank = tensor(powers), tensor(rank)
            self.relative = [
                tensor(relative_table(a, b))
                for a, b in ((low, mid), (high, mid), (low, high))
            ]
            self.index = tensor(np.arange(8))
        else:
            dtype = (
                torch.float16 if torch.device(device).type == "cuda" else torch.float32
            )
            self.matrix = tensor(split_matrix(cube, key)).to(dtype)
            self.odd = tensor(np.r_[False, WIDE_Q[self.actions]].astype(np.int64))
        self.choices = tensor(np.array(self.actions))

    def scores(self, x, sign):
        result = None
        for sites, table, axis in self.centers:
            values = x.index_select(1, sites)
            bits = values % 3 == 0 if axis else values < 3
            here = table[(bits * self.bits).sum(1)].float()
            result = here if result is None else result + here
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()]
        key = self.key
        if key == "e":
            # Pair positions, ignoring absolute names and the solved belt.
            low, high, mid = (v[:, :8].long() % 12 for v in codes.chunk(3, 1))
            slots = torch.zeros((len(x), 12), dtype=torch.long, device=x.device)
            for i, (a, b) in enumerate(((low, mid), (high, mid), (low, high))):
                slots.scatter_(1, b, self.index.expand(len(x), -1))
                relative = slots.gather(1, a[:, :7])
                rank = self.rank[(relative * self.powers).sum(1)]
                result = result + self.relative[i][rank]
            return result
        wing, mid = codes[:, :24, None], codes[:, None, 24:]
        direct = wing == mid
        if key == "p":
            pairs = direct | ((wing + 12) % 24 == mid)
            return (
                result
                + (8 - pairs.flatten(1).to(self.matrix.dtype) @ self.matrix) * 0.55
            )
        reverse = (wing + 12) % 24 == mid
        signed = (direct.to(torch.int8) - reverse.to(torch.int8)).flatten(1)
        errors = (24 - signed.to(self.matrix.dtype) @ self.matrix) * 0.5
        if key == "c":
            # The incoming mask guides the C policy, but all label choices
            # describe the same physical goal. The staged wings are even.
            return result + 0.5 * errors
        return result + 0.5 * errors + ((sign[:, None] & 1) ^ self.odd)

    def labels(self, x):
        # To be a goal every midge must be assigned low. This uniquely fixes
        # all twelve label bits, even when the beam started in a different
        # one of the 2048 legal masks. The following P/E nets use no labels.
        a, b = x.index_select(1, self.read).chunk(2, 1)
        mid = self.ids[(6 * a[:, 24:] + b[:, 24:]).long()].long()
        return ((mid >= 12).long() << (mid % 12)).sum(1)

    def adjust(self, x, signs, value, logp, strength):
        # Bound the size of temporary relation tensors for wide GPU beams.
        for start in range(0, len(x), 65536):
            s = slice(start, start + 65536)
            d = self.scores(x[s], signs[s])
            now, children = d[:, :1], d[:, 1:]
            gain = (now - children).clamp(-5, 5)
            delta = (0.22 if self.key == "e" else 0.35) * strength * gain
            logp[s, self.choices] += delta + 12.0 * (children == 0)
            value[s] += strength * (0.055 if self.key == "e" else 0.08) * now.flatten()
            value[s].masked_fill_((children == 0).any(1), 1.0)
        return value, logp


def together(a, b):
    if a is None:
        return b
    return tuple(torch.cat(t) for t in zip(a, b, strict=True))


class Beam:
    """Compare equal-paid layers, pruning twice and carrying child evaluations."""

    def __init__(self, relay, keys, factor, strength, pool, projected):
        self.base = relay
        self.idx = relay.idx
        self.guides = {}
        self.factor = factor
        self.strength = strength
        self.pool = pool
        self.projected = projected
        for key in keys:
            if key in relay.actions:
                if set(relay.actions[key]) != set(ACTIONS[key]):
                    raise ValueError(f"{key} requires the standard action set")
                self.guides[key] = Guidance(self.idx.cube, key, self.idx.device)

    def evaluate(self, key, x, signs, stats):
        model = self.base.models[key]
        stats["evals"] += len(x)
        chunks = []
        for xx, ss in zip(x.split(65536), signs.split(65536), strict=True):
            value, logits = model(xx, ss)
            score, lp = self.guides[key].adjust(
                xx, ss, value, logits.log_softmax(1), self.strength
            )
            goal_labels = self.guides[key].labels(xx) if key == "c" else ss
            chunks.append((score, lp, model.done(xx, goal_labels)))
        return tuple(torch.cat(t) for t in zip(*chunks, strict=True))

    def advance(self, layer, key, step, width, visited, stats):
        x, signs, paths, last, debt, value, lp, goal = layer
        idx = self.idx
        guide = self.guides[key]
        choices = guide.choices
        legal = self.base.allowed[key][last[:, None], choices]
        if step:
            block = paths[:, step - 1].long() // 3
            legal &= (last[:, None] != PAD) | (block[:, None] != choices // 3)
        count = len(choices)
        back = (lp.gather(1, idx.inv[last, None]).flatten() + math.log(count)).clamp(
            0, 3.5
        )
        back.masked_fill_(last == PAD, 0)
        penalty = (0.60 * debt + 0.35 * back)[:, None] - lp.index_select(1, choices)
        score = (value[:, None] + 0.26 * penalty).masked_fill(
            ~legal | goal[:, None], math.inf
        )
        budget = math.ceil(width * self.factor)
        scores, best = score.flatten().topk(
            min(2 * budget, score.numel()), largest=False
        )
        best = best[scores.isfinite()]
        if not len(best):
            return None
        parent = best // count
        move = choices[best % count]
        y = x[parent[:, None], idx.moves[move]]
        keys = idx.hash(y)
        if key == "c":
            # C explores many possible low/high namings on the same stickers.
            keys = keys + signs[parent] * 0x1DB49F3A993
        ordered, at = keys.sort(stable=True)
        mask = len(visited) - 1
        take = visited[ordered & mask] != ordered
        take[1:] &= ordered[1:] != ordered[:-1]
        rows = at[take].sort().values[:budget]
        if not len(rows):
            return None
        child = y[rows]
        owner = parent[rows]
        m = move[rows]
        aux = signs[owner] ^ self.base.odd[m]
        debt = penalty.flatten()[best[rows]]
        del y, score, penalty, legal
        values, policy, done = self.evaluate(key, child, aux, stats)
        # Keep distinct physical exits, even when both satisfy the same
        # reduction coordinate. Their outer-turn suffixes can be different.
        undo = (policy.gather(1, idx.inv[m, None]).flatten() + math.log(count)).clamp(
            0, 3.5
        )
        rank = values + 0.15 * debt + 0.27 * undo + 0.08 * value[owner]
        rank = rank.masked_fill(done, -1000.0)
        use = rank.topk(min(width, len(rank)), largest=False).indices
        accepted = keys[rows[use]]
        visited.scatter_reduce_(
            0, accepted & mask, accepted, "amax", include_self=False
        )
        trace = paths[owner[use]]
        trace[:, step] = m[use].byte()
        return (
            child[use],
            aux[use],
            trace,
            m[use],
            debt[use],
            values[use],
            policy[use],
            done[use],
        )

    def search(self, source, key, width, keep, extra, cap, stats):
        x, signs, paths, cost = source
        order = cost.argsort(stable=True)
        lengths, counts = cost[order].unique_consecutive(return_counts=True)
        entries = dict(zip(lengths.tolist(), order.split(counts.tolist()), strict=True))
        first = min(entries)
        # Orbits keeps a two-byte original index and a one-byte orientation
        # at the right edge, whereas the direct solver has a single frame.
        room = paths.shape[1] - (3 if self.projected else 1)
        stop = min(first + cap, room)
        if stop < first:
            return None
        seen = torch.zeros(
            1 << (width * 64 - 1).bit_length(), device=x.device, dtype=torch.long
        )
        layer = None
        count = admitted = 0
        output = None
        for step in range(first, stop + 1):
            ids = entries.get(step)
            if ids is not None:
                admitted += len(ids)
                xx, ss = x[ids], signs[ids]
                value, lp, done = self.evaluate(key, xx, ss, stats)
                debt = (
                    torch.zeros_like(value)
                    if layer is None
                    else layer[4].median().expand(len(ids))
                )
                incoming = (
                    xx,
                    ss,
                    paths[ids],
                    torch.full_like(ids, PAD),
                    debt,
                    value,
                    lp,
                    done,
                )
                layer = together(layer, incoming)
                del incoming, xx, ss, value, lp, done, debt
            if layer is None:
                if step >= max(entries) or step >= stop:
                    break
                continue
            hits = layer[-1].nonzero().flatten()
            if key == "c" and len(hits):
                # Multiple labels can reach identical physical exits.
                hashed, at = self.idx.hash(layer[0][hits]).sort(stable=True)
                unique = torch.ones_like(at, dtype=torch.bool)
                unique[1:] = hashed[1:] != hashed[:-1]
                hits = hits[at[unique].sort().values]
            hits = hits[: keep - count]
            if len(hits):
                if not count:
                    stop = min(stop, step + extra)
                count += len(hits)
                part = tuple(v[hits] for v in layer[:3]) + (
                    torch.full_like(hits, step),
                )
                if key == "c":
                    part = (part[0], self.guides[key].labels(part[0]), part[2], part[3])
                output = together(output, part)
            if count >= keep or step >= stop:
                break
            layer = self.advance(layer, key, step, width, seen, stats)
        stats.setdefault("admitted", {})[key] = [len(cost), admitted, len(entries)]
        if output is not None:
            stats[key] = [count, step - first, int(output[3][0])]
        return output

    @torch.inference_mode()
    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key in self.guides:
            limit = keep if key == "e" else min(width, keep * self.pool, 65535)
            result = self.search(source, key, width, limit, extra, cap, stats)
            if result is not None:
                return result
            stats.setdefault("relay_retry", []).append(key)
        return self.base.transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )


def outer_sites(cube):
    active = cube.perm[::3].T != np.arange(150)[:, None]
    _, group, count = np.unique(active, axis=0, return_inverse=True, return_counts=True)
    corners = np.stack(
        [np.flatnonzero(group.ravel() == i) for i in np.flatnonzero(count == 3)]
    )
    core = np.concatenate((MID.ravel(), corners.ravel()))
    return core, corners


def outer_index(index, radius, sites):
    """Outer moves never leave a reduction. Index just its 48 moving facelets."""
    dev = index.device
    cube = index.cube
    inv = np.full(150, -1)
    inv[sites] = np.arange(len(sites))
    perm = inv[cube.perm[:18, sites]]
    if (perm < 0).any():
        raise ValueError("the reduced core is not closed under outer moves")
    other = copy(index)
    other.radius = radius
    other.valid = index.valid.clone()
    other.valid[:, 18:] = False
    ids = torch.tensor(sites, device=dev)
    other.weights = torch.zeros_like(index.weights)
    weights = index.weights[ids]
    other.weights[ids] = weights
    moves = torch.tensor(perm, device=dev)
    current = index.home[ids][None]
    code = torch.zeros(1, dtype=torch.long, device=dev)
    last = torch.full_like(code, PAD)
    hashes = [(current * weights).sum(1)]
    words = [code]
    for depth in range(radius):
        parent, turn = other.valid[last, :18].nonzero(as_tuple=True)
        code = 37 * code[parent] + turn + 1
        words.append(code)
        following = []
        for a, b in zip(parent.split(131072), turn.split(131072), strict=True):
            child = current[a[:, None], moves[b]]
            hashes.append((child * weights).sum(1))
            if depth + 1 < radius:
                following.append(child)
        if following:
            current = torch.cat(following)
        last = turn
    other.keys, order = torch.cat(hashes).sort(stable=True)
    other.codes = torch.cat(words)[order]
    return other


class Tail:
    """Let every reduced root compete with the inverse of its 3x3 permutation."""

    def __init__(self, index, radius, inverse):
        self.base = index
        self.inverse = inverse
        core, corners = outer_sites(index.cube)
        self.outer = outer_index(index, radius, core)
        dev = index.device
        self.core = torch.tensor(core, device=dev)
        self.wings = torch.tensor(WINGS5.ravel(), device=dev)
        self.mids = torch.tensor(np.r_[MID, MID[:, ::-1]].ravel(), device=dev)
        self.centers = torch.tensor(CENTRES, device=dev)
        self.grid = torch.tensor(
            np.vstack([np.column_stack((MID, MID[:, 0])), corners]), device=dev
        )
        self.counts = torch.tensor([2] * 12 + [3] * 8, device=dev)
        self.piece = torch.arange(20, device=dev).repeat_interleave(self.counts)
        # The set of colours identifies each piece. Its individual colour
        # then identifies a unique source sticker on the solved cube.
        palette = np.full((64, 6), -1)
        for group in (MID, corners):
            mask = (1 << HOME[group]).sum(1)
            palette[mask[:, None], HOME[group]] = group
        self.palette = torch.tensor(palette, device=dev)

    def invert(self, x):
        if not bool(
            (x[:, self.centers] == self.base.home[self.centers]).all()
            and (x[:, self.wings] == x[:, self.mids]).all()
        ):
            raise ValueError("inverse search requires a fully reduced five-layer state")
        bits = 1 << x[:, self.grid].long()
        mask = bits[:, :, 0] | bits[:, :, 1] | bits[:, :, 2]
        src = self.palette[mask[:, self.piece], x[:, self.core].long()]
        inv = self.base.home.expand(len(x), -1).clone()
        inv.scatter_(1, src, self.base.home[self.core].expand(len(x), -1))
        inv[:, self.wings] = inv[:, self.mids]
        return inv

    @torch.inference_mode()
    def solve(
        self,
        model,
        root,
        width,
        limit,
        style="blend",
        initial=None,
        price=0.7,
        refine=False,
    ):
        if initial is None or style != "plain" or limit < self.outer.radius:
            return self.base.solve(
                model, root, width, limit, style, initial, price, refine
            )
        if not self.inverse:
            return self.outer.solve(
                model, root, width, limit, style, initial, price, refine
            )
        x, paths, cost = initial
        batch = torch.cat((x, self.invert(x)))
        origin = torch.arange(len(batch), device=x.device)[:, None]
        result = self.outer.solve(
            model,
            batch,
            width,
            limit,
            style,
            (batch, origin, cost.repeat(2)),
            price,
            refine,
        )
        if result["word"] is None:
            # The inverse search shares the width with the direct roots.
            # Restore the original search budget on a miss.
            retry = self.base.solve(
                model, root, width, limit, style, initial, price, refine
            )
            retry["evals"] += result["evals"]
            return retry
        winner = result.pop("origin")
        row = winner % len(x)
        cube = self.base.cube
        moves = cube.moves(result["word"])
        if winner >= len(x):
            moves = [m // 3 * 3 + 2 - m % 3 for m in reversed(moves)]
        word = cube.word(moves)
        cube.verify(x[row].cpu().numpy(), word)
        prefix = paths[row].tolist()
        start = root
        if root.ndim == 2:
            index = prefix.pop(0)
            result["origin"] = index
            start = root[index]
        if torch.is_tensor(start):
            start = start.cpu().numpy()
        result["word"] = cube.word([m for m in prefix if m != PAD] + moves)
        cube.verify(start, result["word"])
        return result


def configure(
    engine, factor=2.0, *, keys="csdpe", strength=1.0, pool=8, radius=None, inverse=True
):
    """Return a separate configured Search or Orbits, sharing frozen weights.

    radius=0 leaves the original outer search in place. keys="" selects only
    the new outer finish. The supported inputs are ordinary 5x5 joint/split
    searches and the 5x5 projections in 6x6 and larger Orbits searches.
    """
    if (
        not math.isfinite(factor)
        or not 1 <= factor <= 8
        or not isinstance(pool, int)
        or pool < 1
        or not math.isfinite(strength)
        or strength < 0
        or set(keys) - ACTIONS.keys()
    ):
        raise ValueError("invalid relay configuration")
    result = copy(engine)
    projected = hasattr(engine, "projections")
    attr = "bridge" if projected and engine.bridge is not None else "relay"
    relay = getattr(engine, attr) if projected else engine
    active = copy(relay) if projected else result
    if projected:
        setattr(result, attr, active)
    if radius is None:
        radius = (
            6
            if torch.device(relay.idx.device).type == "cuda"
            else min(4, relay.idx.radius)
        )
    if not isinstance(radius, int) or not 0 <= radius <= 6:
        raise ValueError("use outer radius 0..6")
    if radius:
        active.idx = copy(relay.idx)
        active.tail = Tail(relay.idx, radius, inverse)
        active.idx.solve = active.tail.solve
    if keys:
        active.relay_beam = Beam(relay, keys, factor, strength, pool, projected)
        active.transition = active.relay_beam.transition
    return result
