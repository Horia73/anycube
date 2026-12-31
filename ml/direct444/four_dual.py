"""Grow a 4x4 solution from either end at each beam node, with exact centre targets.

For a pair of reached positions (a,b), the left side chooses the next move
of the solution. A right move instead fixes its last move, inverted. Equal
colours on centres prevent treating a scrambled 4x4 as a group element.
Only uniquely identifiable stickers are renamed when querying either net.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cube import ALLOWED, INVERSE, WEIGHTS, Cube
from cuda444.g2geom import CT
from finish import Ball, Pool, unpack
from learn import Net
from pair_model import PairNet, Relative


def join(history, middle):
    left = [m for m in history if 0 <= m < 27]
    right = [int(INVERSE[m - 27]) for m in reversed(history) if m >= 27]
    return left + middle + right


class Dual:
    def __init__(self, ball, net, *, full=False, right=18, blend=0.5):
        self.b = ball
        self.net = net.eval()
        self.cube = ball.cube
        self.device = ball.device
        self.full = full
        self.left = 27 if full else 18
        if not 0 <= blend <= 1 or right not in (0, 18, self.left):
            raise ValueError("invalid right action set or weight")
        self.right = right
        self.blend = blend
        self.rel = Relative(self.cube, self.device)
        self.allowed = torch.tensor(ALLOWED, device=self.device)
        perms = self.cube.perm if full else self.cube.raw[:18]
        self.moves = torch.tensor(perms, dtype=torch.long, device=self.device)
        self.weights = torch.tensor(WEIGHTS, device=self.device)
        self.ct = torch.tensor(CT, device=self.device)
        self.other = self.weights.roll(13)[self.ct]
        self.amp = self.device == "cuda" and torch.cuda.is_bf16_supported()
        self.stats: dict[str, int] = {}

    def evaluate(self, z, target):
        chunks = []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp):
            for batch, other in zip(z.split(32768), target.split(32768), strict=True):
                value, policy = self.net(batch, other) if self.full else self.net(batch)
                chunks.append((value, policy[:, : self.left]))
        v, p = zip(*chunks, strict=True)
        return torch.cat(v), torch.cat(p).log_softmax(1)

    def coordinates(self, x):
        a, b = x.unbind(1)
        z = self.rel.repaint(a, b)
        keys = (z * self.weights).sum(1)
        if self.full:
            keys = keys + (b.index_select(1, self.ct) * self.other).sum(1)
        return z, keys

    def choose(self, x, z, last, cost, width, policy, history):
        a, b = x.unbind(1)
        vf, pf = self.evaluate(z, b)
        if self.right:
            vr, pr = self.evaluate(self.rel.repaint(b, a), a)
            value = (1 - self.blend) * vf + self.blend * vr
            pr = pr[:, : self.right].masked_fill(
                ~self.allowed[last[:, 1], : self.right], -torch.inf
            )
        else:
            value = vf
            pr = pf[:, :0]
        pf = pf.masked_fill(~self.allowed[last[:, 0], : self.left], -torch.inf)
        penalties = history * cost[:, None] - torch.cat((pf, pr), 1)
        scores = value[:, None] + policy * penalties
        # Interleaving the two sides can generate the same node twice.
        # Overselect, then deduplicate by the relative position.
        score, k = scores.flatten().topk(min(3 * width, scores.numel()), largest=False)
        k = k[score.isfinite()]
        parent, action = k // scores.shape[1], k % scores.shape[1]
        side = (action >= self.left).long()
        move = action - side * self.left
        return parent, side, move, penalties.flatten()[k]

    def match(self, x, z, keys, depth, limit):
        if self.full:
            hits = self.b(z, x[:, 1], limit - depth)
            return min(hits, key=lambda r: len(r[1]), default=None)
        return self.b.match(z, keys, depth=depth)

    @torch.inference_mode()
    def search(self, roots, layers, width, limit, policy, history, deadline):
        if width < 1 or limit < 0 or policy <= 0 or not len(roots):
            raise ValueError("invalid search settings")
        first, final = int(layers[0]), int(layers[-1])
        dev = self.device
        x = self.rel.goal.new_empty((0, 2, 96))
        last = self.weights.new_empty((0, 2))
        trace = torch.empty((0, 0), dtype=torch.int8, device=dev)
        cost = torch.empty(0, device=dev)
        origin = self.weights.new_empty(0)
        slots = 1 << (width * 64 - 1).bit_length()
        visited = self.weights.new_zeros(slots)
        best = None
        self.stats = {"states": 0, "depth": first}
        for depth in range(first, limit + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            lo, hi = layers.searchsorted([depth, depth + 1])
            n = int(hi - lo)
            if n:
                start = torch.as_tensor(roots[lo:hi], device=dev)
                pair = torch.stack((start, self.rel.goal.expand(len(start), -1)), 1)
                x = torch.cat((x, pair))
                trace = torch.cat((trace, trace.new_full((n, depth - first), -1)))
                origin = torch.cat((origin, torch.arange(int(lo), int(hi), device=dev)))
                last = torch.cat((last, last.new_full((n, 2), 27)))
                cost = torch.cat((cost, cost.new_zeros(n)))
            if not len(x):
                if depth >= final:
                    break
                trace = trace.new_empty((0, depth + 1 - first))
                continue
            self.stats["states"] += len(x)
            self.stats["depth"] = depth
            z, keys = self.coordinates(x)
            visited.scatter_reduce_(0, keys & (slots - 1), keys, "amax")
            hit = self.match(x, z, keys, depth, limit)
            if hit is not None:
                i, middle = hit
                if depth + len(middle) <= limit:
                    log = trace[i].tolist()
                    best = int(origin[i]), join(log, middle)
                    self.stats.update(
                        left=sum(0 <= m < 27 for m in log),
                        right=sum(m >= 27 for m in log),
                        gap=len(middle),
                    )
                    limit = depth + len(middle) - 1
            if depth >= limit or (depth >= final and depth + self.b.radius >= limit):
                break
            parent, side, move, penalty = self.choose(
                x, z, last, cost, width, policy, history
            )
            child = x[parent]
            rows = torch.arange(len(child), device=dev)
            child[rows, side] = child[rows, side].gather(1, self.moves[move])
            _, fp = self.coordinates(child)
            ordered, at = fp.sort(stable=True)
            take = visited[ordered & (slots - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            keep = at[take].sort().values[:width]
            x, cost = child[keep], penalty[keep]
            parent, side, move = parent[keep], side[keep], move[keep]
            last = last[parent].scatter_(1, side[:, None], move[:, None])
            trace = torch.cat(
                (trace[parent], (move + side * 27).to(torch.int8)[:, None]), 1
            )
            origin = origin[parent]
        return best

    def solve(
        self,
        pool,
        width,
        reverse=False,
        limit=38,
        policy=0.28,
        history=0.55,
        hold=0,
        deadline=None,
    ):
        if self.full or not 0 <= hold < 24:
            raise ValueError("expected an outer search and a valid hold")
        roots = unpack(pool.rows[:, 28:], reverse)
        c = self.cube
        if hold:
            roots = np.argsort(c.colors[hold]).astype(np.uint8)[
                roots[:, c.frames[hold]]
            ]
        result = self.search(
            roots, pool.rows[:, 0], width, limit, policy, history, deadline
        )
        if result is None:
            return None
        i, actions = result
        if hold:
            actions = [int(c.colors[hold, m // 3]) * 3 + m % 3 for m in actions]
        return pool.word(c, i, actions, reverse)

    def full_word(self, state, prefix, width, limit, hold=0):
        if not self.full:
            raise ValueError("expected full-cube search")
        c = self.cube
        start, frame = c.start(c.apply(prefix, state), hold)
        paid = len(prefix.split())
        result = self.search(
            start[None], np.array([paid]), width, limit, 0.25, 0.6, None
        )
        if result is None:
            return None
        word = (prefix + " " + c.format(result[1], frame)).strip()
        c.verify(state, word)
        return word


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--pools", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--width", type=int, default=65536)
    parser.add_argument("--radius", type=int)
    parser.add_argument("--cut", type=int, default=20)
    parser.add_argument(
        "--tail", type=int, help="retain this many moves after the probe entry"
    )
    parser.add_argument(
        "--delta", type=int, default=-1, help="length budget relative to the reference"
    )
    parser.add_argument("--count", type=int)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--hold", type=int, default=0)
    parser.add_argument("--limit", type=int, default=38)
    parser.add_argument("--right", type=int, choices=(0, 18, 27), default=18)
    parser.add_argument("--blend", type=float, default=0.5)
    parser.add_argument("--model", default="mixed.npz")
    args = parser.parse_args()
    if (
        args.start < 1
        or args.cut < 0
        or (args.tail is not None and args.tail < 0)
        or not 0 <= args.hold < 24
        or (args.reference is None and args.pools is None)
    ):
        parser.error("specify reference or pools and check start and cut")
    torch.set_num_threads(3)
    cube = Cube(args.folder / "geometry.json")
    refs = []
    if args.reference:
        with args.reference.open() as f:
            refs = list(csv.DictReader(f, delimiter="\t"))
    full = args.pools is None
    ball: Any
    if full:
        if args.device != "cuda":
            parser.error("full-state lookup requires CUDA")
        from cuda444.pair_bench import Bridge

        ball = Bridge(cube, 1)
        ball.device, ball.cube = "cuda", cube
        net = PairNet.load(cube, args.folder / args.model, args.device)
    else:
        radius = args.radius or (9 if args.device == "cuda" else 4)
        if radius >= 9:
            from cuda444.look import Lookup

            ball = Lookup(cube, radius)
        else:
            ball = Ball(cube, radius, args.device)
        net = Net.load(args.folder / "outer.npz", args.device, cube)
    solver = Dual(ball, net, full=full, right=args.right, blend=args.blend)
    files = sorted(args.pools.glob("*.pool")) if not full else []
    count = len(refs) if full else len(files)
    with args.out.open("x") as out:
        for i in range(
            args.start - 1, min(count, args.start - 1 + (args.count or count))
        ):
            ref = refs[i] if refs else None
            limit = int(ref["moves"]) + args.delta if ref else args.limit
            cut = args.cut
            before = time.perf_counter()
            if full:
                assert ref is not None
                state = cube.apply(ref["scramble"])
                if args.tail is not None:
                    cut = max(0, int(ref["moves"]) - args.tail)
                prefix = " ".join(ref["solution"].split()[:cut])
                word = solver.full_word(state, prefix, args.width, limit, args.hold)
            else:
                pool = Pool(files[i])
                if ref and not np.array_equal(pool.state, cube.apply(ref["scramble"])):
                    raise ValueError("wrong reference for pool")
                state = pool.state
                word = solver.solve(pool, args.width, limit=limit, hold=args.hold)
            if word is not None:
                cube.verify(state, word)
                if len(word.split()) > limit:
                    raise RuntimeError("length mismatch")
            row = {
                "case": i + 1,
                "word": word,
                "moves": None if word is None else len(word.split()),
                "limit": limit,
                "cut": cut if full else None,
                "model": args.model if full else "outer.npz",
                "right": args.right,
                "width": args.width,
                "hold": args.hold,
                "blend": args.blend,
                "stats": solver.stats,
                "seconds": time.perf_counter() - before,
            }
            print(json.dumps(row), flush=True)
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
