"""Meet a shared 5/6 E beam with exact continuations to a paired 3x3.

P has paired the equatorial triples, split the other wings consistently
and put centres on their axes. Under E, each remaining wing half permutes
independently, as do the eight midges. A wing is named by the current slot
of its midge. The result forgets absolute edge names, corners and the final
3x3, but determines E completion. Always replay matches on the full input.
"""

import math
import time

import numpy as np
import torch
from five import CENTRES, HOME, INVERSE, LEGAL
from five_relay import Relay
from five_stages import IDS, MID, SIDE, UD, WINGS5, E, center_orbit

# These six side bits distinguish all 36 E centre patterns. U/D contribute
# sixteen more. Each wing half is a permutation, so omit its last slot.
SIDE_BITS = [0, 2, 8, 10, 16, 24]
BITS = np.r_[UD, SIDE[SIDE_BITS]]
READ = np.concatenate((WINGS5[:7], WINGS5[12:19], MID[:8])).T.ravel()


class Table:
    def __init__(self, cube, device, radius=7, branches=3):
        if not 1 <= radius <= 7 or not 1 <= branches <= 8:
            raise ValueError("use radius 1..7 and branches 1..8")
        self.radius = radius
        self.branches = branches
        self.device = device

        def tensor(x):
            return torch.as_tensor(x, device=device)

        side = center_orbit(cube, SIDE, E)
        if len(np.unique(side[:, SIDE_BITS], axis=0)) != len(side):
            raise ValueError("insufficient E centre bits")
        turns = cube.perm[E]
        pieces = np.concatenate((WINGS5[:8], WINGS5[12:20], MID[:8]))
        a, b = HOME[turns[:, pieces]].transpose(2, 0, 1)
        low, high, mid = np.split(IDS[6 * a + b].astype(np.int64), 3, 1)
        if not all(
            (np.sort(p, axis=1) == np.arange(8)).all() for p in (low, high - 12, mid)
        ):
            raise ValueError("E does not preserve the two split halves")
        centres = np.searchsorted(CENTRES, turns[:, CENTRES])
        self.take = tensor(np.c_[centres, 48 + low, 56 + high - 12])
        self.rename = tensor(mid.argsort(1).astype(np.uint8))
        self.legal = tensor(LEGAL[np.ix_(E, E)])
        self.undo = tensor(np.r_[36, INVERSE[E]])
        self.read = tensor(READ)
        self.bits = tensor(BITS)
        self.ids = tensor(IDS)
        self.pick = tensor(np.r_[np.searchsorted(CENTRES, BITS), 48:55, 56:63])
        self.weights = tensor(1 << np.r_[0:22, 22:64:3])
        self.keys, self.codes = self.build()

    def pack(self, states):
        return (states.index_select(1, self.pick) * self.weights).sum(1)

    def coordinates(self, x):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        names = (self.ids[(6 * a + b).long()] % 12).long()
        # P guarantees that each half uses exactly the eight remaining names.
        slots = torch.zeros((len(x), 12), dtype=torch.uint8, device=x.device)
        slots.scatter_(
            1,
            names[:, 14:],
            torch.arange(8, device=x.device, dtype=torch.uint8)[None].expand(
                len(x), -1
            ),
        )
        cols = torch.cat(
            (x.index_select(1, self.bits) < 3, slots.gather(1, names[:, :14])), 1
        )
        return (cols * self.weights).sum(1)

    def step(self, states, parent, moves):
        y = states[parent[:, None], self.take[moves]]
        y[:, 48:] = self.rename[moves[:, None], y[:, 48:].long()]
        return y

    def build(self):
        # The last turn of a minimal reduction is wide: every narrow turn
        # preserves the paired goal and can instead start the final search.
        dev = self.device
        home = np.r_[(HOME[CENTRES] < 3), 0:8, 0:8].astype(np.uint8)
        x = torch.tensor(home[None], device=dev)
        word = torch.zeros(1, device=dev, dtype=torch.int32)
        keys = [self.pack(x)]
        codes = [word]
        last = torch.tensor(np.flatnonzero(np.array(E) >= 18), device=dev)
        parent = torch.zeros_like(last)
        for depth in range(1, self.radius + 1):
            if depth > 1:
                parent, last = self.legal[last].nonzero(as_tuple=True)
            nxt = []
            for p, m in zip(parent.split(131072), last.split(131072), strict=True):
                y = self.step(x, p, m)
                keys.append(self.pack(y))
                if depth < self.radius:
                    nxt.append(y)
            word = (word[parent] << 4) + last.int() + 1
            codes.append(word)
            if nxt:
                x = torch.cat(nxt)
        # Stable by depth. Keep several endings per key as they may leave
        # different 3x3 positions, even at the same reduction length.
        ordered, rows = torch.cat(keys).sort(stable=True)
        words = torch.cat(codes)[rows]
        k = self.branches
        use = torch.ones_like(ordered, dtype=torch.bool)
        use[k:] = ordered[k:] != ordered[:-k]
        return ordered[use], words[use]

    def probe(self, x):
        keys = self.coordinates(x)
        rows = torch.searchsorted(self.keys, keys).clamp_max_(len(self.keys) - 1)
        mask = self.keys[rows] == keys
        hit = mask.nonzero().flatten()
        if not len(hit):
            return mask, hit, self.codes[:0]
        offsets = torch.arange(self.branches, device=x.device)
        matches = rows[hit, None] + offsets
        valid = (matches < len(self.keys)) & (
            self.keys[matches.clamp_max(len(self.keys) - 1)] == keys[hit, None]
        )
        src, col = valid.nonzero(as_tuple=True)
        return mask, hit[src], self.codes[matches[src, col]]

    def replay(self, x, codes, idx):
        # Reverse words were appended in base 16. The least significant
        # nibble thus gives the first move of the forward suffix.
        shifts = 4 * torch.arange(self.radius, device=x.device, dtype=torch.int32)
        moves = self.undo[(codes[:, None] >> shifts & 15).long()]
        for m in moves.T:
            x = torch.where(
                (m < 36)[:, None], x.gather(1, idx.moves[m.clamp_max(35)]), x
            )
        return x, moves


class Meet(Relay):
    """Wrap WaveFive or a projected Relay, with an optional inner Dual wrapper."""

    def __init__(self, base, n, radius=7, branches=3):
        if n not in (5, 6) or set(base.actions["e"]) != set(E):
            raise ValueError("the E table requires standard five- or six-layer E")
        super().__init__(base.idx, base.models, base.final)
        self.base = base
        self.actions = base.actions
        self.metadata = 1 if n == 5 else 3
        self.choices = torch.tensor(E, device=self.idx.device)
        self.legal = self.allowed["e"][:, self.choices]
        start = time.monotonic()
        self.table = Table(self.idx.cube, self.idx.device, radius, branches)
        self.build_seconds = time.monotonic() - start
        self.sizes = torch.tensor(
            [16**i for i in range(radius)], device=self.idx.device, dtype=torch.int32
        )

    def advance(self, layer, step, width, goal, visited, stats):
        x, signs, paths, last, debt = layer
        idx = self.idx
        value, logits = self.models["e"](x, signs)
        stats["evals"] += len(x)
        logp = logits.log_softmax(1)
        undo = logp.gather(1, idx.inv[last, None]).flatten()
        back = (undo + math.log(len(E))).clamp_min(0).masked_fill(last == 36, 0)
        penalty = (0.60 * debt + 0.35 * back)[:, None] - logp[:, self.choices]
        valid = self.legal[last]
        if step:
            valid &= (last[:, None] != 36) | (
                paths[:, step - 1, None] // 3 != self.choices // 3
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
        parent, moves = best // len(E), self.choices[best % len(E)]
        y = x[parent[:, None], idx.moves[moves]]
        keys = idx.hash(y)
        ordered, at = keys.sort(stable=True)
        mask = len(visited) - 1
        take = visited[ordered & mask] != ordered
        take[1:] &= ordered[1:] != ordered[:-1]
        rows = at[take].sort().values[:width]
        if not len(rows):
            return None
        kept = keys[rows]
        visited.scatter_reduce_(0, kept & mask, kept, "amax", include_self=False)
        selected = parent[rows]
        trace = paths[selected]
        trace[:, step] = moves[rows].byte()
        return (
            y[rows],
            signs[selected],
            trace,
            moves[rows],
            penalty.flatten()[best[rows]],
        )

    def exits(self, layer, hit, codes, step, limit, keep, pool):
        x, signs, paths = layer[:3]
        costs = step + torch.searchsorted(self.sizes, codes, right=True)
        use = (costs <= limit).nonzero().flatten()
        if not len(use):
            return pool
        # Bound replay on dense layers; ties prefer the beam's existing order.
        if len(use) > 4 * keep:
            use = use[costs[use].argsort(stable=True)[: 4 * keep]]
        ids = hit[use]
        y, moves = self.table.replay(x[ids], codes[use], self.idx)
        if not bool(self.models["e"].done(y, signs[ids]).all()):
            raise ValueError("reverse E continuation failed full sticker validation")
        trace = paths[ids]
        room = min(limit - step, self.table.radius)
        trace[:, step : step + room] = moves[:, :room].byte()
        result = (y, signs[ids], trace, costs[use])
        if pool is not None:
            result = tuple(torch.cat(t) for t in zip(pool, result, strict=True))
        order = result[3].argsort(stable=True)
        keys = self.idx.hash(result[0])[order]
        hashes, at = keys.sort(stable=True)
        unique = torch.ones_like(at, dtype=torch.bool)
        unique[1:] = hashes[1:] != hashes[:-1]
        selected = order[at[unique].sort().values[:keep]]
        return tuple(v[selected] for v in result)

    def endgame(self, source, width, keep, extra, cap, stats):
        costs = source[3]
        order = costs.argsort(stable=True)
        lengths, counts = costs[order].unique_consecutive(return_counts=True)
        starts = dict(zip(lengths.tolist(), order.split(counts.tolist()), strict=True))
        start = min(starts)
        limit = min(start + cap, source[2].shape[1] - self.metadata)
        if limit < start:
            raise ValueError("incoming E path exceeds its allotted move columns")
        dev = source[0].device
        visited = torch.zeros(
            1 << (width * 64 - 1).bit_length(), device=dev, dtype=torch.long
        )
        layer = pool = None
        matched = probed = 0
        radius = self.table.radius
        for step in range(start, limit + 1):
            ids = starts.get(step)
            if ids is not None:
                debt = (
                    torch.zeros(len(ids), device=dev)
                    if layer is None
                    else layer[4].median().expand(len(ids))
                )
                new = (
                    source[0][ids],
                    source[1][ids],
                    source[2][ids],
                    torch.full_like(ids, 36),
                    debt,
                )
                layer = (
                    new
                    if layer is None
                    else tuple(torch.cat(t) for t in zip(layer, new, strict=True))
                )
            if layer is None:
                if step >= max(starts):
                    break
                continue
            mask, hit, codes = self.table.probe(layer[0])
            probed += len(mask)
            matched += len(hit)
            if len(hit):
                pool = self.exits(layer, hit, codes, step, limit, keep, pool)
            # Every unmatched state is at least radius+1 moves from E.
            # Later incoming roots have not been probed yet.
            if pool is not None and step >= max(starts):
                bound = int(pool[3][0]) + extra
                if len(pool[0]) >= keep:
                    bound = min(bound, int(pool[3][-1]) - 1)
                if step + radius >= bound:
                    break
            if step >= limit:
                break
            layer = self.advance(layer, step, width, mask, visited, stats)
        stats["meet"] = [radius, len(self.table.keys), probed, matched]
        if pool is None:
            stats["e"] = [0, step - start, None]
            stats["failed"] = "e"
            return None
        stats["e"] = [len(pool[0]), step - start, int(pool[3][0])]
        return pool

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "e":
            return self.endgame(source, width, keep, extra, cap, stats)
        return self.base.transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )

    def solve(self, root, *, frames=True, **kwargs):
        if not frames or self.metadata != 1:
            raise ValueError("use a framed five-layer search or call through Orbits")
        return super().solve(root, frames=True, **kwargs)
