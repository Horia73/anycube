"""Direct 5x5 beam with an optional small reverse index in the same move set."""

import math

import numpy as np
import torch
from five import CENTRES, HOME, INVERSE, LEGAL


class Index:
    def __init__(self, cube, device, radius=4):
        if not 0 <= radius <= 4:
            raise ValueError("supported radii 0..4")
        self.device = device
        self.cube = cube
        self.radius = radius
        self.moves = torch.tensor(cube.perm, device=device, dtype=torch.long)
        self.valid = torch.tensor(LEGAL, device=device)
        self.inv = torch.tensor(np.r_[INVERSE, 0], device=device)
        self.home = torch.tensor(HOME, device=device)
        self.weights = torch.tensor(
            np.random.default_rng(535).integers(1, 2**61, size=150, dtype=np.int64),
            device=device,
        )
        self.ct = torch.tensor(CENTRES, device=device)
        groups: dict[tuple, list] = {}
        for edge in cube.edges:
            groups.setdefault(tuple(HOME[edge]), []).append(edge)
        # Compare wings to the middle sticker on the same pair of faces, in order.
        edges = np.array([sorted(v, key=lambda a: a[0]) for v in groups.values()])
        if edges.shape != (12, 3, 2):
            raise ValueError("invalid edge grouping")
        self.wings = torch.tensor(edges[:, ::2].reshape(-1), device=device)
        self.mids = torch.tensor(edges[:, [1, 1]].reshape(-1), device=device)
        x = self.home[None]
        code = torch.zeros(1, device=device, dtype=torch.long)
        last = torch.full_like(code, 36)
        keys, codes = [self.hash(x)], [code]
        for _ in range(radius):
            parent, m = self.valid[last].nonzero(as_tuple=True)
            x = x[parent[:, None], self.moves[m]]
            code = 37 * code[parent] + m + 1
            keys.append(self.hash(x))
            codes.append(code)
            last = m
        # First equal code after stable sorting comes from minimum radius.
        self.keys, order = torch.cat(keys).sort(stable=True)
        self.codes = torch.cat(codes)[order]

    def hash(self, states):
        return (states * self.weights).sum(1)

    def decode(self, code):
        suffix = []
        while code:
            code, r = divmod(code, 37)
            suffix.append(int(INVERSE[r - 1]))
        return suffix

    def lookup(self, root, hashes, paths, costs=None):
        i = torch.searchsorted(self.keys, hashes).clamp_max_(len(self.keys) - 1)
        hits = (self.keys[i] == hashes).nonzero().flatten()
        if not len(hits):
            return None
        order = self.codes[i[hits]]
        if costs is not None:
            lengths = sum((order >= 37**k).long() for k in range(self.radius))
            order = lengths + costs[hits]
        for row in hits[order.argsort()].tolist():
            suffix = self.decode(int(self.codes[i[row]]))
            # With several reduced roots, the first column identifies the
            # originating row, even when its value is also a turn or padding.
            seq = paths[row].tolist()
            origin = seq.pop(0) if root.ndim == 2 else None
            start = root if origin is None else root[origin]
            if torch.is_tensor(start):
                start = start.cpu().numpy()
            word = self.cube.word([m for m in seq if m != 36] + suffix)
            # A matching hash never constitutes proof of a solution.
            if np.array_equal(self.cube.apply(word, start), HOME):
                offset = 0 if origin is None else int(costs[row])
                return word, len(suffix), origin, offset + len(word.split())
        return None

    def progress(self, x):
        ct = x.index_select(1, self.ct)
        goal = self.home[self.ct]
        axes = (ct % 3 != goal % 3).sum(1)
        wrong = (ct != goal).sum(1)
        split = (
            (x.index_select(1, self.wings) != x.index_select(1, self.mids))
            .view(-1, 24, 2)
            .any(2)
            .sum(1)
        )
        return axes, wrong, split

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
        if (
            width < 1
            or limit < self.radius
            or style not in ("blend", "plain", "guided")
        ):
            raise ValueError("bad search options")
        dev = self.device
        visited_size = 1 << (width * 64 - 1).bit_length()
        visited = torch.zeros(visited_size, dtype=torch.long, device=dev)
        costs = None
        if initial is None:
            x = torch.tensor(root[None], device=dev)
            paths = torch.empty((1, 0), dtype=torch.uint8, device=dev)
        else:
            x, paths, costs = initial
        hashes = self.hash(x)
        last = torch.full((len(x),), 36, device=dev)
        debt = torch.zeros(len(x), device=dev)
        best = torch.full((5,), 151, device=dev)
        stats: dict = {"evals": 0, "word": None, "moves": None}
        for depth in range(limit - self.radius + 1):
            if stats["moves"] is None:
                stats["depth"] = depth
            hit = self.lookup(root, hashes, paths, costs)
            if hit is not None:
                word, gap, origin, total = hit
                if stats["moves"] is None or total < stats["moves"]:
                    stats.update(word=word, gap=gap, moves=total, depth=depth)
                    if origin is not None:
                        stats["origin"] = origin
                if not refine or costs is None:
                    break
            # A different prefix can be shorter even if it takes more
            # steps from its reduction. Continue only the competitive rows.
            if refine and stats["moves"] is not None and costs is not None:
                viable = costs + depth + self.radius + 1 < stats["moves"]
                if not bool(viable.any()):
                    break
                x, last, costs, paths, debt = (
                    v[viable] for v in (x, last, costs, paths, debt)
                )
            if depth == limit - self.radius:
                break
            d, q, w, logits = model(x)
            stats["evals"] += len(x)
            axes, wrong, split = self.progress(x)
            best = torch.minimum(
                best,
                torch.stack(
                    [
                        axes.min(),
                        wrong.min(),
                        split.min(),
                        (wrong + split).min(),
                        (x != self.home).sum(1).min(),
                    ]
                ),
            )
            if style == "plain":
                value = d
            else:
                value = (
                    0.50 * q + 0.35 * w + 0.15 * d
                    if depth < 24
                    else 0.6 * w + 0.4 * d
                    if depth < 50
                    else d
                )
                if style == "guided":
                    value = value + 0.24 * axes + 0.08 * wrong + 0.16 * split
            if costs is not None:
                value = value + price * costs
            p = logits.log_softmax(1)
            back = (
                p.gather(1, self.inv[last, None]).flatten() + math.log(36)
            ).clamp_min(0)
            back.masked_fill_(last == 36, 0)
            penalty = (0.65 * debt + 0.5 * back)[:, None] - p
            score = (
                (value[:, None] + 0.25 * penalty)
                .masked_fill(~self.valid[last], math.inf)
                .flatten()
            )
            scores, idx = score.topk(min(width * 2, len(score)), largest=False)
            idx = idx[scores.isfinite()]
            parent, m = idx // 36, idx % 36
            children = x[parent[:, None], self.moves[m]]
            keys = self.hash(children)
            ordered, at = keys.sort(stable=True)
            take = visited[ordered & (visited_size - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            keep = at[take].sort().values[:width]
            if not len(keep):
                break
            x, hashes = children[keep], keys[keep]
            visited.scatter_reduce_(
                0, hashes & (visited_size - 1), hashes, "amax", include_self=False
            )
            last, parent = m[keep], parent[keep]
            if costs is not None:
                costs = costs[parent]
            paths = torch.cat((paths[parent], last[:, None].byte()), 1)
            debt = penalty.flatten()[idx[keep]]
        if stats["evals"]:
            for name, count in zip(
                ("axes", "centres", "split", "combined", "stickers"),
                best.tolist(),
                strict=True,
            ):
                stats[name] = count
        return stats
