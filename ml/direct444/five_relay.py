"""Neural search through staged subgoals, ending with a full-state network."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from five import HOME, MOVES, Five, Net5
from five_bench import check, digest
from five_search import Index
from five_stages import ACTIONS, WIDE_Q, Stage, wing_sign


class Relay:
    def __init__(self, index, models, final):
        self.idx = index
        self.models = models
        self.final = final
        dev = index.device
        self.odd = torch.tensor(WIDE_Q, dtype=torch.long, device=dev)
        self.allowed = {
            k: index.valid & torch.tensor(np.isin(MOVES, v), device=dev)[None]
            for k, v in ACTIONS.items()
        }

    def transition(self, source, key, width, keep, extra, cap, stats):
        idx = self.idx
        dev = idx.device
        x, parity, paths, cost = source
        last = torch.full_like(cost, 36)
        debt = torch.zeros(len(x), device=dev)
        slots = 1 << (width * 64 - 1).bit_length()
        visited = torch.zeros(slots, device=dev, dtype=torch.long)
        model = self.models[key]
        found = []
        count = 0
        stop = cap
        for depth in range(cap + 1):
            valid = self.allowed[key][last]
            goal = model.done(x, parity)
            ids = goal.nonzero().flatten()
            if len(ids):
                if not count:
                    stop = min(cap, depth + extra)
                count += len(ids)
                found.append((x[ids], parity[ids], paths[ids], cost[ids]))
                if count >= keep:
                    break
            if depth >= stop:
                break
            value, logits = model(x, parity)
            stats["evals"] += len(x)
            logp = logits.log_softmax(1)
            back = (
                logp.gather(1, idx.inv[last, None]).flatten()
                + math.log(len(ACTIONS[key]))
            ).clamp_min(0)
            back.masked_fill_(last == 36, 0)
            penalty = (0.60 * debt + 0.35 * back)[:, None] - logp
            score = (
                ((value + 0.55 * cost)[:, None] + 0.26 * penalty)
                .masked_fill(~valid | goal[:, None], math.inf)
                .flatten()
            )
            scores, best = score.topk(min(width * 2, len(score)), largest=False)
            best = best[scores.isfinite()]
            if not len(best):
                break
            parent, m = best // 36, best % 36
            children = x[parent[:, None], idx.moves[m]]
            keys = idx.hash(children)
            ordered, at = keys.sort(stable=True)
            take = visited[ordered & (slots - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            rows = at[take].sort().values[:width]
            if not len(rows):
                break
            x, keys = children[rows], keys[rows]
            visited.scatter_reduce_(
                0, keys & (slots - 1), keys, "amax", include_self=False
            )
            last, parent = m[rows], parent[rows]
            parity = parity[parent] ^ self.odd[last]
            debt = penalty.flatten()[best[rows]]
            cost = cost[parent]
            paths = paths[parent]
            paths.scatter_(1, cost[:, None], last[:, None].byte())
            cost = cost + 1
        if not found:
            stats[key] = [0, depth, None]
            return None
        batch = tuple(torch.cat(a) for a in zip(*found))
        use = batch[3].argsort(stable=True)[:keep]
        stats[key] = [len(use), depth, int(batch[3][use[0]])]
        return tuple(v[use] for v in batch)

    @torch.inference_mode()
    def solve(self, root, width=8192, keep=256, extra=3, cap=36, attempts=2):
        dev = self.idx.device
        source = (
            torch.tensor(root[None], device=dev),
            torch.tensor([wing_sign(root)], device=dev),
            torch.full((1, len(ACTIONS) * cap), 36, device=dev, dtype=torch.uint8),
            torch.zeros(1, device=dev, dtype=torch.long),
        )
        stats = {"evals": 0, "word": None, "moves": None}
        for key in ACTIONS:
            source = self.transition(source, key, width, keep, extra, cap, stats)
            if source is None:
                return stats
        x, _, paths, cost = source
        for i in range(min(attempts, len(x))):
            if stats["moves"] is not None and int(cost[i]) + 15 >= stats["moves"]:
                break
            start = x[i].cpu().numpy()
            seq = paths[i, : int(cost[i])].tolist()
            if not np.array_equal(
                self.idx.cube.apply(self.idx.cube.word(seq), root), start
            ):
                raise ValueError("invalid prefix")
            result = self.idx.solve(self.final, start, width, 42, "plain")
            stats["evals"] += result["evals"]
            if result["word"] is not None:
                full = self.idx.cube.word(seq + self.idx.cube.moves(result["word"]))
                self.idx.cube.verify(root, full)
                if stats["moves"] is None or len(full.split()) < stats["moves"]:
                    stats.update(
                        word=full,
                        moves=len(full.split()),
                        prefix=len(seq),
                        gap=result["gap"],
                    )
        return stats


def run(args):
    cube = Five("geometry.json")
    roots = np.load(args.inputs, allow_pickle=False)
    if (
        roots.dtype != np.uint8
        or roots.shape != (len(roots), 150)
        or (roots[:, 12::25] != HOME[12::25]).any()
        or not (np.sort(roots, axis=1) == HOME).all()
    ):
        raise ValueError("invalid roots")
    config = {
        "models": {"relay": [digest("stages.npz"), digest(args.model)]},
        "geometry": digest("geometry.json"),
        "inputs": digest(args.inputs),
        "limit": args.cap * 5 + 42,
        "width": args.width,
        "keep": args.keep,
        "extra": args.extra,
        "attempts": args.attempts,
    }
    start = 0
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            check(json.loads(line), cube, roots, start, config)
            start += 1
    if args.audit:
        if start != len(roots):
            raise ValueError("incomplete audit")
        print("verified", start)
        return
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA")
    begin = time.monotonic()
    index = Index(cube, "cuda")
    with np.load("stages.npz", allow_pickle=False) as archive:
        models = {k: Stage.load(cube, k, archive).cuda().bfloat16() for k in ACTIONS}
    solver = Relay(index, models, Net5.load(cube, args.model, "cuda").bfloat16())
    torch.cuda.synchronize()
    print(
        torch.cuda.get_device_name(),
        "setup",
        time.monotonic() - begin,
        config,
        flush=True,
    )
    with args.out.open("a") as out:
        for i in range(start, len(roots)):
            t = time.monotonic()
            stats = solver.solve(
                roots[i], args.width, args.keep, args.extra, args.cap, args.attempts
            )
            torch.cuda.synchronize()
            stats["seconds"] = time.monotonic() - t
            row = {
                "case": i,
                "id": hashlib.sha256(roots[i].tobytes()).hexdigest(),
                "config": config,
                "results": {"relay": stats},
            }
            check(row, cube, roots, i, config)
            print(json.dumps(row), file=out, flush=True)
            print(
                i,
                stats["moves"],
                round(stats["seconds"], 3),
                *[stats.get(k) for k in ACTIONS],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="pure.npz")
    parser.add_argument("--inputs", type=Path, default=Path("roots.npy"))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--width", type=int, default=16384)
    parser.add_argument("--extra", type=int, default=3)
    parser.add_argument("--keep", type=int, default=512)
    parser.add_argument("--cap", type=int, default=36)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if min(args.width, args.keep, args.cap, args.attempts) < 1 or args.extra < 0:
        raise ValueError("bad bounds")
    run(args)


if __name__ == "__main__":
    main()
