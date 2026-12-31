"""Generate verified competing D exits for the same puzzle and rank their suffixes."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from five_flex import make_search
from five_solve import load_solver
from six_rollouts import LIMITS, OuterTable, after_a, replay, trace


def exits(solver, root, width, keep):
    """Beam per input. Stop expanding any D goal and keep distinct first hits."""
    idx, net = solver.idx, solver.models["d"]
    device = root.device
    n = len(root)
    rows = torch.arange(n, device=device)
    x = root
    parity = net.wing_signs(root)
    last = torch.full((n,), 36, device=device)
    debt = torch.zeros(n, device=device)
    bad = torch.zeros(n, dtype=torch.bool, device=device)
    cap = LIMITS["d"]
    paths = torch.full((n, cap), 36, dtype=torch.uint8, device=device)
    answer = paths.new_full((n, keep, cap), 36)
    keys = rows.new_zeros(n, keep)
    slots = torch.arange(keep, device=device)
    count = torch.zeros_like(rows)
    size = 1
    actions = len(solver.actions["d"])
    for depth in range(cap + 1):
        goal = net.done(x, parity)
        hashes = idx.hash(x).view(n, size)
        seen = (
            (hashes[:, :, None] == keys[:, None, :])
            & (slots < count[:, None])[:, None, :]
        ).any(2)
        hit = (goal & ~bad).view(n, size) & ~seen
        target = count[:, None] + hit.cumsum(1) - 1
        a, b = (hit & (target < keep)).nonzero(as_tuple=True)
        dst = target[a, b]
        answer[a, dst] = paths[a * size + b]
        keys[a, dst] = hashes[a, b]
        count = (count + hit.sum(1)).clamp_max(keep)
        if depth == cap or (
            depth >= 10 and depth % 4 == 0 and bool((count == keep).all())
        ):
            break
        value, logits = net(x, parity)
        lp = logits.log_softmax(1)
        back = (
            lp.gather(1, idx.inv[last, None]).flatten() + math.log(actions)
        ).clamp_min(0)
        back.masked_fill_(last == 36, 0)
        penalty = (0.60 * debt + 0.35 * back)[:, None] - lp
        score = (value[:, None] + 0.26 * penalty).masked_fill(
            ~solver.allowed["d"][last] | (bad | goal)[:, None], math.inf
        )
        take = min(2 * width, size * actions)
        vals, choice = score.view(n, -1).topk(take, largest=False)
        parent = (choice // 36 + size * rows[:, None]).flatten()
        move = (choice % 36).flatten()
        children = x[parent[:, None], idx.moves[move]]
        ordered, order = idx.hash(children).view(n, take).sort(dim=1, stable=True)
        dup = torch.zeros_like(order, dtype=torch.bool)
        dup.scatter_(1, order[:, 1:], ordered[:, 1:] == ordered[:, :-1])
        size = min(width, take)
        vals, select = vals.masked_fill(dup, math.inf).topk(size, largest=False)
        winners = (select + rows[:, None] * take).flatten()
        bad = ~vals.flatten().isfinite()
        x = children[winners]
        parent = parent[winners]
        last = move[winners]
        parity = parity[parent] ^ solver.odd[last]
        debt = penalty[parent, last]
        paths = paths[parent]
        paths[:, depth] = last.byte()
    which, at = (slots < count[:, None]).nonzero(as_tuple=True)
    words = answer[which, at]
    states = replay(idx, root[which], words)
    if len(states) and (
        not net.done(states, net.wing_signs(states)).all()
        or not torch.equal(idx.hash(states), keys[which, at])
    ):
        raise ValueError("invalid D exit")
    return which, words, states


@torch.inference_mode()
def generate(folder, count, seed, device, width, batch, keep, suffix_width):
    relay = make_search(folder, load_solver(folder, device, radius=0), "joint")
    table = OuterTable(relay.idx, 5)
    roots = after_a(count, seed)
    blocks = []
    counts = np.zeros(4, dtype=np.int64)
    grouped = 0
    start = time.monotonic()
    # Limit concurrent beam rows to roughly the size of one D layer.
    chunk = max(1, batch * width // suffix_width)
    for i, arr in enumerate(torch.tensor(roots, device=device).split(batch)):
        ids, d, states = exits(relay, arr, width, keep)
        counts[0] += len(ids)
        success = []
        for j in range(0, len(ids), chunk):
            block = {"ids": ids[j : j + chunk] + i * batch, "d": d[j : j + chunk]}
            x = states[j : j + chunk]
            for at, key in enumerate("pez", 1):
                ok, path, goal = trace(relay, table, x, key, suffix_width)
                block = {k: v[ok] for k, v in block.items()}
                block[key] = path[ok]
                counts[at] += len(block[key])
                x = replay(relay.idx, x[ok], block[key])
                if not len(x):
                    break
                expected = relay.idx.home.expand_as(x) if key == "z" else goal[ok]
                if not torch.equal(x, expected):
                    raise ValueError(f"{key} replay failed")
            if len(x):
                saved = {k: v.cpu().numpy() for k, v in block.items()}
                blocks.append(saved)
                success.append(saved["ids"])
        if success:
            grouped += int(
                (np.unique(np.concatenate(success), return_counts=True)[1] >= 2).sum()
            )
        if i % 4 == 0 or (i + 1) * batch >= count:
            print(
                "roots",
                min((i + 1) * batch, count),
                "DPEZ",
                counts.tolist(),
                "competing roots",
                grouped,
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    if not blocks:
        raise ValueError("no finished DPEZ paths")
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    data.update(
        n=np.array(count),
        seed=np.array(seed),
        counts=counts,
        roots=roots[data["ids"]],
        keep=np.array(keep),
        width=np.array(width),
        suffix_width=np.array(suffix_width),
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "train", "audit"))
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=920318)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--keep", type=int, default=6)
    parser.add_argument("--suffix-width", type=int, default=192)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data", type=Path, default=Path("rank_rows.npz"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.device == "cpu" or args.mode == "audit":
        torch.set_num_threads(2)
    if (
        min(args.width, args.batch, args.count, args.steps, args.suffix_width) < 1
        or args.keep < 2
    ):
        raise SystemExit("use positive budgets and at least two alternatives")
    print(args, flush=True)
    if args.mode == "generate":
        rows = generate(
            args.folder,
            args.count,
            args.seed,
            args.device,
            args.width,
            args.batch,
            args.keep,
            args.suffix_width,
        )
        np.savez_compressed(args.out or "rank_rows.npz", **rows)
    elif args.mode == "audit":
        from nx_rank_fit import audit

        if not args.verify:
            raise SystemExit("use --verify path/to/anycube")
        with np.load(args.data, allow_pickle=False) as data:
            audit(args.folder, data, args.verify)
    else:
        from nx_rank_fit import train

        train(args)


if __name__ == "__main__":
    main()
