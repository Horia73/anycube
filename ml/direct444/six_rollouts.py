"""Batched independent rollouts from axis-staged 5x5s, with full replay."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, INVERSE
from five_flex import make_search
from five_solve import load_solver
from five_stages import WINGS5, wing_sign
from five_uniform import sample
from n_geometry import Geometry

LIMITS = {"s": 20, "d": 28, "p": 25, "e": 28, "z": 24}


def after_a(count, seed):
    """Keep only the R/L membership goal on both centre orbits."""
    g = Geometry(5)
    roots = sample(g, count, seed)
    rng = np.random.default_rng(seed + 1)
    for orbit in np.unique(np.sort(g.frames[:, CENTRES].T, axis=1), axis=0):
        for flag in (False, True):
            ids = orbit[(HOME[orbit] % 3 == 1) == flag]
            roots[:, ids] = HOME[ids][rng.random((count, len(ids))).argsort(1)]
    return roots


def staged(count, seed):
    """Sample a single fixed frame. All centre axes are right, wing sign even."""
    g = Geometry(5)
    x = sample(g, count, seed)
    orbits = np.unique(np.sort(g.frames[:, CENTRES].T, axis=1), axis=0)
    rng = np.random.default_rng(seed + 1)
    for orbit in orbits:
        for i in range(3):
            select = orbit[HOME[orbit] % 3 == i]
            x[:, select] = HOME[select][rng.random((count, 8)).argsort(1)]
    for row in x:
        if wing_sign(row):
            row[WINGS5[:2]] = row[WINGS5[1::-1]]
    return x


class OuterTable:
    """Recover the last five face turns on the GPU. Every answer is replayed."""

    def __init__(self, index, depth):
        self.depth = depth
        self.inv = torch.tensor(np.r_[INVERSE, 36], device=index.device)
        x = index.home[None]
        code = torch.zeros(1, device=x.device, dtype=torch.long)
        last = torch.full_like(code, 36)
        keys, codes = [index.hash(x)], [code]
        for _ in range(depth):
            parent, m = index.valid[last, :18].nonzero(as_tuple=True)
            x = x[parent[:, None], index.moves[m]]
            code = code[parent] * 37 + m + 1
            keys.append(index.hash(x))
            codes.append(code)
            last = m
        self.keys, order = torch.cat(keys).sort(stable=True)
        self.codes = torch.cat(codes)[order]

    def closest(self, hashes):
        ids = torch.searchsorted(self.keys, hashes).clamp_max(len(self.keys) - 1)
        return torch.where(self.keys[ids] == hashes, self.codes[ids], 37**self.depth)

    def decode(self, codes):
        word = []
        for _ in range(self.depth):
            word.append(self.inv[(codes % 37 - 1) % 37])
            codes = codes // 37
        return torch.stack(word, 1).byte()


def trace(solver, table, root, key, width):
    """One bounded search per row. Different roots never share a beam."""
    idx = solver.idx
    final = key == "z"
    net = solver.final.model if final else solver.models[key]
    actions = list(range(18)) if final else solver.actions[key]
    allowed = idx.valid.clone()
    allowed[:, [a for a in range(36) if a not in actions]] = False
    device = root.device
    n = len(root)
    x = root
    size = 1
    last = torch.full((n,), 36, device=device)
    debt = torch.zeros(n, device=device)
    bad = torch.zeros(n, device=device, dtype=torch.bool)
    paths = torch.full(
        (n, LIMITS[key] + (table.depth if final else 0)),
        36,
        dtype=torch.uint8,
        device=device,
    )
    answer = paths.clone()
    solved = bad.clone()
    target = root.clone()
    rows = torch.arange(n, device=device)
    aux = net.wing_signs(root) if key == "d" else torch.zeros_like(last)
    for depth in range(LIMITS[key] + 1):
        if final:
            codes = table.closest(idx.hash(x))
            sentinel = 37**table.depth
            best, at = codes.masked_fill(bad, sentinel).view(n, size).min(1)
            success = best != sentinel
        else:
            hit = (net.done(x, aux) & ~bad).view(n, size)
            success, at = hit.long().max(1)
            success = success.bool()
        selected = at + rows * size
        add = success & ~solved
        saved = paths[selected]
        if final:
            saved[:, depth : depth + table.depth] = table.decode(best)
        answer = torch.where(add[:, None], saved, answer)
        target = torch.where(add[:, None], x[selected], target)
        solved = solved | success
        if depth == LIMITS[key] or (
            depth >= 7 and depth % 3 == 1 and bool(solved.all())
        ):
            break
        value, logits = net(x, aux)
        lp = logits.log_softmax(1)
        back = (
            lp.gather(1, idx.inv[last, None]).flatten() + math.log(len(actions))
        ).clamp_min(0)
        back.masked_fill_(last == 36, 0)
        penalty = (0.60 * debt + 0.35 * back)[:, None] - lp
        score = (value[:, None] + 0.26 * penalty).masked_fill(
            ~allowed[last] | bad[:, None], math.inf
        )
        take = min(size * len(actions), 2 * width)
        vals, choice = score.view(n, -1).topk(take, largest=False)
        parent = (choice // 36 + size * rows[:, None]).flatten()
        move = (choice % 36).flatten()
        children = x[parent[:, None], idx.moves[move]]
        hashes = idx.hash(children).view(n, take)
        ordered, order = torch.sort(hashes, dim=1, stable=True)
        dup = torch.zeros_like(order, dtype=torch.bool)
        dup.scatter_(1, order[:, 1:], ordered[:, 1:] == ordered[:, :-1])
        size = min(width, take)
        vals, select = vals.masked_fill(dup, math.inf).topk(size, largest=False)
        winners = (select + rows[:, None] * take).flatten()
        bad = ~vals.flatten().isfinite()
        x = children[winners]
        parent = parent[winners]
        last = move[winners]
        aux = aux[parent] ^ solver.odd[last] if key == "d" else torch.zeros_like(last)
        debt = penalty[parent, last]
        paths = paths[parent]
        paths[:, depth] = last.byte()
    return solved, answer, target


def replay(idx, x, words):
    perm = torch.cat((idx.moves, torch.arange(150, device=x.device)[None]))
    for m in words.T:
        x = x.gather(1, perm[m.long()])
    return x


@torch.inference_mode()
def generate(folder, roots, device, width, batch, radius=5, joint=False):
    solver = make_search(
        folder, load_solver(folder, device, radius=0), "joint" if joint else "split"
    )
    idx = solver.idx
    table = OuterTable(idx, radius)
    start = time.monotonic()
    blocks = []
    counts = np.zeros(4, dtype=int)
    for i, arr in enumerate(torch.tensor(roots, device=device).split(batch)):
        x = arr
        ids = torch.arange(len(x), device=device) + i * batch
        block: dict[str, torch.Tensor] = {}
        for j, k in enumerate("dpez" if joint else "spez"):
            if not len(x):
                break
            ok, moves, goal = trace(solver, table, x, k, width)
            ids = ids[ok]
            block = {a: v[ok] for a, v in block.items()}
            block[k] = moves[ok]
            counts[j] += len(ids)
            x = replay(idx, x[ok], block[k])
            if not torch.equal(x, idx.home.expand_as(x) if k == "z" else goal[ok]):
                raise ValueError(f"{k} replay failed")
            if k == "d" and bool(solver.models[k].wing_signs(x).any()):
                raise ValueError("D left an odd wing permutation")
        if len(x):
            block["ids"] = ids
            blocks.append({k: v.cpu().numpy() for k, v in block.items()})
        if i % 4 == 0 or (i + 1) * batch >= len(roots):
            print(
                "rollouts",
                min((i + 1) * batch, len(roots)),
                counts.tolist(),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    if not blocks:
        raise ValueError("no finished path")
    data = {name: np.concatenate([b[name] for b in blocks]) for name in blocks[0]}
    data.update(roots=roots[data["ids"]], counts=counts, n=np.array(len(roots)))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--seed", type=int, default=834561)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(3)
    print(args, flush=True)
    roots = (after_a if args.joint else staged)(args.count, args.seed)
    data = generate(
        Path("."), roots, args.device, args.width, args.batch, joint=args.joint
    )
    np.savez_compressed("rollouts.npz", **data)
    print(
        "mean",
        np.mean(
            [
                np.count_nonzero(data[k] != 36, axis=1).mean()
                for k in ("dpez" if args.joint else "spez")
            ]
        )
        * 4,
    )
