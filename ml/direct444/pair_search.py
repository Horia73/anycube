"""Neural search with two moving endpoints, or a quota of late wide turns."""

import math
import time

import numpy as np
import torch
from cube import ALLOWED, INVERSE, WEIGHTS
from pair_model import Relative
from pair_quota import Q, Quota, wing_parity


def stitch(history, middle, paired):
    left = history[::2] if paired else history
    right = history[1::2] if paired else []
    return left + middle + [int(INVERSE[m]) for m in reversed(right)]


def eligible(path, cut, quota):
    return sum(int(Q[m]) for m in path[cut:]) <= quota


def reserve(scores, lanes, width):
    """Reserve up to half of the beam for nonzero predicted late usage.

    The three groups have a disjoint lower bound on eventual quarters spent.
    All candidates still compete for unreserved positions on original score.
    No bonus enters the accumulated path cost.
    """
    count = min(width // 6, len(scores))
    if count == 0:
        return scores
    result = scores.clone()
    for k in (1, 2, 3):
        masked = scores.masked_fill(lanes != k, math.inf)
        values, at = masked.topk(count, largest=False)
        result[at] = torch.where(values.isfinite(), values - 1000, result[at])
    return result


def spread(codes, width):
    """Prefer up to 1/128 of the beam per two-turn start, then backfill by score."""
    at = torch.arange(len(codes), device=codes.device)
    if len(codes) <= width:
        return at
    order = codes.argsort(stable=True)
    ordered = codes[order]
    first = torch.ones_like(ordered, dtype=torch.bool)
    first[1:] = ordered[1:] != ordered[:-1]
    rank = at - at.masked_fill(~first, 0).cummax(0).values
    extra = torch.zeros_like(at)
    extra[order] = (rank >= max(1, width // 128)).long()
    # Keep the original ranking within the selection for tie resolution.
    return extra.argsort(stable=True)[:width].sort().values


class Paths:
    def __init__(self, cube, model, lookup, device):
        self.cube = cube
        self.model = model.eval()
        self.lookup = lookup
        self.device = device
        self.rel = Relative(cube, device)
        self.quota = Quota(cube, device)
        self.allowed = torch.tensor(ALLOWED, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.weights = torch.tensor(WEIGHTS, device=device)
        self.other = self.weights.roll(13)
        self.inv = torch.tensor(np.append(INVERSE, 0), device=device)
        if device == "cuda" and torch.cuda.is_bf16_supported():
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.bfloat16()
            self.model.eye = self.model.eye.bfloat16()

    @torch.inference_mode()
    def solve(
        self,
        state,
        *,
        mode,
        width,
        limit,
        cut=18,
        quota=3,
        hold=0,
        deadline=math.inf,
        opening=None,
        collect=None,
        lanes=False,
        minimum=0,
        diverse=False,
        opening_width=None,
    ):
        if mode not in ("paired", "late", "forward"):
            raise ValueError("invalid search mode")
        if min(limit, cut, quota) < 0 or width < 1:
            raise ValueError("invalid bounds")
        paired = mode == "paired"
        late = mode == "late"
        if (lanes or minimum) and (not late or quota != 3 or not 0 <= minimum <= 3):
            raise ValueError("reserved groups require a fixed target with quota three")
        if minimum and collect is not None:
            raise ValueError("minimum usage applies only to full-cube search")
        if paired and opening is not None:
            raise ValueError("the opening specialist requires a fixed target")
        if paired and collect is not None:
            raise ValueError("reduction collection requires a fixed target")
        root, frame = self.cube.start(state, hold)
        a = torch.tensor(root[None], device=self.device)
        b = self.rel.goal[None]
        last = torch.full((1, 2), 27, device=self.device)
        parity = torch.full((1,), wing_parity(root), device=self.device)
        left = torch.full_like(parity, quota)
        debt = torch.zeros(1, device=self.device)
        paths = torch.empty((1, 0), device=self.device, dtype=torch.uint8)
        # A larger frontier through move eight can preserve alternatives
        # before the opening guide has enough information to rank them.
        steady = width
        early = steady if opening_width is None else opening_width
        if early < steady:
            raise ValueError("opening width must be at least the steady width")
        slots = 1 << (early * 64 - 1).bit_length()
        visited = torch.zeros(slots, device=self.device, dtype=torch.long)
        stats = {"evals": 0, "checks": 0, "bridges": 0, "rejected": 0, "depth": 0}
        for depth in range(limit + 1):
            if time.perf_counter() >= deadline:
                stats["timeout"] = True
                break
            width = early if depth < 8 else steady
            stats["depth"] = depth
            # Repaint before joining. The remaining centre patterns must
            # still match exactly, even on a hit in the projected index.
            z = self.rel.repaint(a, b) if paired else a
            done = collect(z, paths) if collect is not None else None
            hits = self.lookup(z, b, limit - depth)
            stats["checks"] += len(a)
            stats["bridges"] += len(hits)
            for row, middle in sorted(hits, key=lambda entry: len(entry[1])):
                if len(middle) + depth > limit:
                    continue
                path = stitch(paths[row].tolist(), middle, paired)
                if late and not minimum <= int(Q[path[cut:]].sum()) <= quota:
                    stats["rejected"] += 1
                    continue
                word = self.cube.format(path, frame)
                self.cube.verify(state, word)
                stats["gap"] = len(middle)
                stats["late"] = int(Q[path[cut:]].sum())
                return word, stats
            if depth == limit or depth + self.lookup.radius >= limit:
                break
            side = depth % 2 if paired else 0
            x, y = (b, a) if side else (a, b)
            if side:
                z = self.rel.repaint(x, y)
            valid = self.allowed[last[:, side]]
            if done is not None:
                valid = valid & ~done[:, None]
            groups = None
            if lanes and cut - 5 <= depth + 1 <= cut + 10:
                # Align the four different exchanges with all 27 children.
                residual = self.quota.needs(a, parity)
                if depth + 1 > cut:
                    residual = residual + self.quota.cost + (quota - left[:, None])
                groups = residual.index_select(1, self.quota.group)
                if depth + 1 >= cut:
                    valid = valid & (groups <= quota)
            elif late and depth + 1 >= cut:
                valid = valid & self.quota.mask(a, parity, left, depth + 1 == cut)
            if minimum and depth + 1 >= cut + 6:
                valid = valid & ((quota - left[:, None] + self.quota.q) >= minimum)
            if opening is not None and depth < opening.through:
                value, logits = opening(z, parity, depth, self.model, y)
            else:
                value, logits = self.model(z, y)
            stats["evals"] += len(x)
            logp = logits.log_softmax(1)
            undo = self.inv[last[:, side]]
            back = (logp.gather(1, undo[:, None]).flatten() + math.log(27)).clamp_min(0)
            back.masked_fill_(last[:, side] == 27, 0)
            penalty = (0.65 * debt + 0.5 * back)[:, None] - logp
            merit = (
                (value[:, None] + 0.25 * penalty)
                .masked_fill(~valid, math.inf)
                .flatten()
            )
            if groups is not None:
                merit = reserve(merit, groups.flatten(), width)
            scores, idx = merit.topk(min(width * 2, len(merit)), largest=False)
            idx = idx[scores.isfinite()]
            if not len(idx):
                break
            parent, m = idx // 27, idx % 27
            children = x[parent[:, None], self.moves[m]]
            stay = y[parent]
            new_left = left[parent]
            if late and depth + 1 > cut:
                new_left = new_left - self.quota.q[m]
            # Do not equate different goals or quota balances. Hashes are
            # only for suppressing revisits, never for accepting a solution.
            aa, bb = (stay, children) if side else (children, stay)
            keys = (aa * self.weights).sum(1)
            if paired:
                keys = keys + 3 * (bb * self.other).sum(1)
            if late:
                keys = keys + new_left * 0x3D207DB7
            ordered, at = keys.sort(stable=True)
            take = visited[ordered & (slots - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            survivors = at[take].sort().values
            if diverse and 6 <= depth + 1 <= 16:
                first = paths[parent[survivors], :2].long()
                keep = survivors[spread(first[:, 0] * 27 + first[:, 1], width)]
            else:
                keep = survivors[:width]
            if not len(keep):
                break
            a, b = aa[keep], bb[keep]
            keys = keys[keep]
            visited.scatter_reduce_(0, keys & (slots - 1), keys, "amax")
            parent, m = parent[keep], m[keep]
            parity = parity[parent] ^ self.quota.q[m]
            left = new_left[keep]
            last = last[parent]
            last[:, side] = m
            debt = penalty.flatten()[idx[keep]]
            paths = torch.cat((paths[parent], m[:, None].byte()), 1)
        return None, stats
