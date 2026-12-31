"""Shorten synthetic six-layer T walks using independent teacher beams.

Each root starts at a legal T endpoint followed by a 16..33 turn q walk.
The inverse walk supplies a strict upper bound. One reserved beam slot tracks
its prefix so the teacher can recover from a miss by improving a suffix.
Only strictly shorter, replayed paths are eligible for supervision.
"""

import argparse
import hashlib
import math
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from five_stages import IDS, WINGS5, H
from n_geometry import Geometry
from n_joint import Together
from n_model import ACTIONS, INVERSE, SIGN, corners, layout

Q = np.array(ACTIONS["q"])
DEEP = Q[Q >= 36]
PAD = 54
MAX = 33


def replay(g, x, paths):
    perm = np.vstack([g.perm, np.arange(216)])
    for m in paths.T:
        x = np.take_along_axis(x, perm[m], 1)
    return x


def walks(g, count, seed):
    rng = np.random.default_rng(seed)
    background = rng.choice(H, (count, 42)).astype("u1")
    original = rng.integers(16, MAX + 1, count)
    moves = np.full((count, MAX), PAD, "u1")
    moves[:, 0] = rng.choice(DEEP, count)
    faces = Q // 3
    for i in range(1, MAX):
        prev = moves[:, i - 1, None] // 3
        valid = faces % 3 != prev % 3
        if i > 1:
            valid |= faces < prev
        chosen = np.where(valid, rng.random(valid.shape), -1.0).argmax(1)
        moves[:, i] = np.where(i < original, Q[chosen], PAD)
    goal = replay(g, np.broadcast_to(g.home, (count, 216)), background)
    roots = replay(g, goal, moves)
    backward = np.take_along_axis(moves, original[:, None] - 1 - np.arange(MAX), axis=1)
    inverse = np.r_[INVERSE, PAD][backward].astype("u1")
    return {
        "roots": roots,
        "original": original,
        "inverse": inverse,
        "background": background,
    }


class Teacher:
    def __init__(self, g, net, device):
        self.net = net
        self.moves = torch.tensor(g.perm, device=device, dtype=torch.long)
        self.inv = torch.tensor(np.r_[INVERSE, 0], device=device)
        self.deep = torch.tensor(DEEP, device=device)
        faces = np.arange(54) // 3
        ok = (faces[:, None] % 3 != faces % 3) | (faces[:, None] < faces)
        self.legal = torch.tensor(
            np.vstack((ok, np.ones(54, bool))) & np.isin(np.arange(54), Q),
            device=device,
        )
        self.weights = torch.tensor(
            np.random.default_rng(625).integers(1, 2**61, 216, dtype=np.int64),
            device=device,
        )
        # Every non-deep q turn preserves the full T target. Its last useful
        # turn is therefore one of six deep half turns. Each has a different
        # precursor on the inner centres. Use this as a filter, then test T.
        self.powers = 1 << torch.arange(24, device=device)
        home = torch.tensor(g.home, device=device)
        self.masks = self.mask(home[self.moves[self.deep]])
        if len(self.masks.unique()) != 6:
            raise ValueError("ambiguous last turn")

    def mask(self, x):
        return ((x.index_select(1, self.net.inner) < 3) * self.powers).sum(1)

    def closing(self, x, bad, n, size):
        match = self.mask(x)[:, None] == self.masks
        possible = (match.any(1) & ~bad).nonzero().flatten()
        best = torch.full((n,), len(x), device=x.device)
        if not len(possible):
            return best, best
        turns = self.deep[match[possible].long().argmax(1)]
        child = x[possible[:, None], self.moves[turns]]
        good = self.net.done(child, torch.zeros_like(turns))
        best.scatter_reduce_(
            0, possible // size, torch.where(good, possible, len(x)), "amin"
        )
        return best, self.deep[match[best.clamp_max(len(x) - 1)].long().argmax(1)]

    @torch.inference_mode()
    def trace(self, root, orig, bound, width, cap):
        device = root.device
        n = len(root)
        row = torch.arange(n, device=device)
        last = torch.full((n,), PAD, device=device)
        debt = torch.zeros(n, device=device)
        bad = self.net.done(root, torch.zeros_like(last))
        closed = bad.clone()
        path = torch.full((n, MAX - 1), PAD, dtype=torch.uint8, device=device)
        answer = path.clone()
        slots = 1 << (width * 32 - 1).bit_length()
        visited = torch.zeros(n, slots, dtype=torch.long, device=device)
        x = root
        anchor = root
        size = 1
        for depth in range(cap - 1):
            closed |= bound <= depth + 1
            index, final = self.closing(x, bad, n, size)
            fresh = (index < len(x)) & ~closed
            saved = path[index.clamp_max(len(x) - 1)]
            saved[:, depth] = final.byte()
            answer = torch.where(fresh[:, None], saved, answer)
            closed |= fresh
            if depth == cap - 2 or (depth % 4 == 3 and bool(closed.all())):
                break
            value, logits = self.net(x, torch.zeros_like(last))
            lp = logits.log_softmax(1)
            back = (
                lp.gather(1, self.inv[last, None]).flatten() + math.log(len(Q))
            ).clamp_min(0.0)
            back.masked_fill_(last == PAD, 0.0)
            penalty = (0.60 * debt + 0.35 * back)[:, None] - lp
            score = (value[:, None] + 0.26 * penalty).masked_fill(
                ~self.legal[last] | bad[:, None], math.inf
            )
            take = min(size * len(Q), width * 2)
            vals, choice = score.view(n, -1).topk(take, largest=False)
            parent = (choice // 54 + row[:, None] * size).flatten()
            move = (choice % 54).flatten()
            child = x[parent[:, None], self.moves[move]]
            keys = (child * self.weights).sum(1).view(n, take)
            ordered, at = torch.sort(keys, dim=1, stable=True)
            dup = visited.gather(1, keys & (slots - 1)) == keys
            dup.scatter_(
                1,
                at[:, 1:],
                dup.gather(1, at[:, 1:]) | (ordered[:, 1:] == ordered[:, :-1]),
            )
            size = min(width, take)
            vals, chosen = vals.masked_fill(dup, math.inf).topk(size, largest=False)
            use = (chosen + row[:, None] * take).flatten()
            seen = keys.gather(1, chosen)
            visited.scatter_reduce_(
                1, seen & (slots - 1), seen, "amax", include_self=False
            )
            bad = ~vals.flatten().isfinite()
            x = child[use]
            parent = parent[use]
            last = move[use]
            debt = penalty[parent, last]
            path = path[parent]
            path[:, depth] = last.byte()
            # Preserve a known reachable suffix even if the learned beam drifts.
            # Discarded/shorter rows are masked at the top of the next round.
            turn = orig[:, depth].long().clamp_max(53)
            anchor = anchor.gather(1, self.moves[turn])
            start = (row + 1) * size - 1
            x[start] = anchor
            last[start] = turn
            debt[start] = 0.0
            bad[start] = closed
            path[start, : depth + 1] = orig[:, : depth + 1]
        return answer


def check_goals(g, roots, paths):
    x = replay(g, roots, paths)
    checker = Together(g, "t", 32, 1).eval()
    if not bool(
        checker.done(torch.tensor(x), torch.zeros(len(x), dtype=torch.long)).all()
    ):
        raise ValueError("T replay failed")


def rows(g, roots, paths, lengths, gains):
    offset = np.cumsum(lengths) - lengths
    x = np.empty((lengths.sum(), 216), dtype=np.uint8)
    state = roots.copy()
    for i in range(paths.shape[1]):
        active = lengths > i
        x[offset[active] + i] = state[active]
        state[active] = np.take_along_axis(state[active], g.perm[paths[active, i]], 1)
    check_goals(g, roots, paths)
    y = paths[paths != PAD].astype(np.int64)
    t = np.repeat(offset + lengths, lengths) - np.arange(len(y))
    w = np.repeat(0.9 + 0.04 * np.minimum(10, gains), lengths).astype(np.float32)
    return {"t_x": x, "t_t": t.astype(np.int64), "t_y": y, "t_w": w}


def generate(g, net, device, count, width, batch, seed):
    if min(count, batch) < 1 or width < 2:
        raise ValueError("positive count and batch, width >= 2 required")
    start = time.monotonic()
    data = walks(g, count, seed)
    t = Teacher(g, net, device)
    order = data["original"].argsort(kind="stable")
    words = np.full((count, MAX - 1), PAD, dtype="u1")
    for pos in range(0, count, batch):
        ids = order[pos : pos + batch]
        bound = data["original"][ids]
        x = torch.tensor(data["roots"][ids], device=device)
        old = torch.tensor(data["inverse"][ids], device=device)
        words[ids] = (
            t.trace(x, old, torch.tensor(bound, device=device), width, int(bound.max()))
            .cpu()
            .numpy()
        )
        if (pos // batch) % 8 == 0 or pos + batch >= count:
            print(
                "attempted",
                min(pos + batch, count),
                "improved",
                int((words[:, 0] != PAD).sum()),
                "depth",
                bound[-1],
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    ids = np.flatnonzero(words[:, 0] != PAD)
    paths = words[ids]
    lengths = (paths != PAD).sum(1)
    gains = data["original"][ids] - lengths
    if not len(ids) or gains.min() < 1:
        raise ValueError("need a strictly positive shortening")
    data.update(rows(g, data["roots"][ids], paths, lengths, gains))
    data.update(
        ids=ids,
        paths=paths,
        lengths=lengths,
        count=np.array(count),
        seed=np.array(seed),
        width=np.array(width),
        batch=np.array(batch),
    )
    return data


def sign(p):
    i, j = np.triu_indices(p.shape[1], 1)
    return (p[:, i] > p[:, j]).sum(1) % 2


def check_state(g, x, finish):
    """Check both wing parities and T independently of torch and net.done."""
    inner, strips, _ = layout(g)
    centers = g.grid[:, 1:-1, 1:-1].ravel()
    if not np.all(x[:, centers] % 3 == g.home[centers] % 3):
        raise ValueError("unplaced centre axes")
    for k in (1, 2):
        a, b = g.project(k)[WINGS5].T
        w = IDS[6 * x[:, a] + x[:, b]]
        if not (np.all(np.sort(w, axis=1) == np.arange(24)) and not sign(w).any()):
            raise ValueError("incorrect wing sign or contents")
    if not finish:
        return
    paired = w % 12
    if not np.all(x[:, inner] == g.home[inner]):
        raise ValueError("inner colours")
    if not np.all(x[:, strips[:, 0]] == x[:, strips[:, 1]]):
        raise ValueError("oblique pairing")
    if not np.all(paired[:, :12] == paired[:, 12:]):
        raise ValueError("inner wing pairing")
    sites, rank = corners(g)
    cp = rank[(1 << x[:, sites]).sum(2)]
    if not np.all(sign(cp) == sign(paired[:, :12])):
        raise ValueError("edge/corner parity")


def audit(path):
    """Replay the original walks and all shortened labels, on CPU, without weights."""
    if isinstance(path, (str, Path)):
        with np.load(path, allow_pickle=False) as data:
            return audit(data)
    g = Geometry(6)
    count = int(path["count"])
    expected = walks(g, count, int(path["seed"]))
    for key, values in expected.items():
        if not np.array_equal(path[key], values):
            raise ValueError(f"{key} does not match the seed")
    if np.any(SIGN[Q]):
        raise ValueError("q must preserve both wing signs")
    ids = path["ids"]
    lengths = path["lengths"]
    words = path["paths"]
    if (
        ids.ndim != 1
        or not len(ids)
        or ids[0] < 0
        or ids[-1] >= count
        or np.any(np.diff(ids) <= 0)
    ):
        raise ValueError("bad source IDs")
    if lengths.shape != ids.shape or words.shape != (len(ids), MAX - 1):
        raise ValueError("bad path shape")
    gains = expected["original"][ids] - lengths
    if np.any(lengths < 1) or np.any(gains <= 0):
        raise ValueError("need a strictly positive shortening")
    mask = np.arange(MAX - 1)[None, :] < lengths[:, None]
    if not np.all(np.isin(words[mask], Q)) or np.any(words[~mask] != PAD):
        raise ValueError("illegal T turn or padding")
    for i in range(0, count, 2048):
        batch = slice(i, i + 2048)
        x = expected["roots"][batch]
        check_state(g, x, False)
        check_state(g, replay(g, x, expected["inverse"][batch]), True)
    samples = int(lengths.sum())
    labels = {}
    for name, dtype in (
        ("t_x", np.uint8),
        ("t_t", np.int64),
        ("t_y", np.int64),
        ("t_w", np.float32),
    ):
        a = path[name]
        if a.dtype != dtype or a.shape != (
            (samples, 216) if name == "t_x" else (samples,)
        ):
            raise ValueError(f"invalid {name} schema")
        labels[name] = a
    offsets = np.r_[0, np.cumsum(lengths)]
    for i in range(0, len(ids), 2048):
        stop = min(len(ids), i + 2048)
        state = expected["roots"][ids[i:stop]].copy()
        quality = (0.9 + 0.04 * np.minimum(10, gains[i:stop])).astype("f4")
        for j in range(int(lengths[i:stop].max())):
            live = lengths[i:stop] > j
            index = offsets[i:stop][live] + j
            turns = words[i:stop][live, j]
            if not (
                np.array_equal(labels["t_x"][index], state[live])
                and np.array_equal(labels["t_y"][index], turns)
                and np.array_equal(labels["t_t"][index], lengths[i:stop][live] - j)
                and np.array_equal(labels["t_w"][index], quality[live])
            ):
                raise ValueError("misaligned training rows")
            state[live] = np.take_along_axis(state[live], g.perm[turns], 1)
        check_state(g, state, True)
    return {
        "count": count,
        "improved": len(ids),
        "steps": samples,
        "original": float(expected["original"][ids].mean()),
        "shortened": float(lengths.mean()),
        "gain": float(gains.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=590238)
    parser.add_argument("--model", type=Path, default=Path("joint6.npz"))
    parser.add_argument("--out", type=Path, default=Path("shorter.npz"))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.audit:
        print(audit(args.audit))
        return
    print(args, flush=True)
    g = Geometry(6)
    with np.load(args.model, allow_pickle=False) as archive:
        cls = (
            Together
            if archive["t_body.0.weight"].shape[1]
            == Together(g, "t", 32, 1).state_dict()["body.0.weight"].shape[1]
            else import_module("six_deep").Deep
        )
        net = cls.load(g, "t", archive).to(args.device).eval()
    if args.device == "cuda":
        net.bfloat16()
    data = generate(g, net, args.device, args.count, args.width, args.batch, args.seed)
    data["teacher_sha256"] = np.array(
        hashlib.sha256(args.model.read_bytes()).hexdigest()
    )
    np.savez_compressed(args.out, **data)
    print(
        "improved",
        len(data["ids"]),
        "steps",
        len(data["t_t"]),
        "mean gain",
        float((data["original"][data["ids"]] - data["lengths"]).mean()),
        flush=True,
    )


if __name__ == "__main__":
    main()
