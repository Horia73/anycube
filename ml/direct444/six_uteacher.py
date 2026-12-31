"""Teach the 6x6 U+B phase with independent beams and an exact projected endgame."""

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from five_stages import IDS, WINGS5
from n_geometry import Geometry
from n_model import ACTIONS, INVERSE, SIGN
from n_uniform import direct, pieces
from six_axes_joint import JointAxes, layout

U = np.array(ACTIONS["u"])
PAD = 54
LIMIT = 24


def roots(g, count, seed):
    """Uniform coloured states conditional on the R/L membership goal."""
    x = direct(g, count, seed)
    rng = np.random.default_rng(seed + 1)
    for orbit in pieces(g)[2]:
        for rl in (False, True):
            ids = orbit[(g.home[orbit] % 3 == 1) == rl]
            x[:, ids] = g.home[ids][rng.random((count, len(ids))).argsort(1)]
    return x


def parity(g, x):
    bits = np.zeros(len(x), dtype=np.int64)
    for k in (1, 2):
        a, b = g.project(k)[WINGS5].T
        w = IDS[6 * x[:, a] + x[:, b]]
        if not np.all(np.sort(w, axis=1) == np.arange(24)):
            raise ValueError("invalid wing orbit")
        odd = sum((w[:, i, None] > w[:, i + 1 :]).sum(1) for i in range(23))
        bits += (odd % 2) << (k - 1)
    return bits


def projection(g):
    sites = layout(g)[0]
    # Within each of the four orbits exactly eight of the sixteen non-R/L
    # sites are U/D. Drop one redundant bit per orbit and leave two for signs.
    fields: list[int] = []
    for orbit in pieces(g)[2]:
        mobile = np.intersect1d(sites, orbit)
        if len(mobile) != 16 or (g.home[mobile] % 3 == 0).sum() != 8:
            raise ValueError("bad U projection")
        fields.extend(mobile[:-1])
    powers = np.zeros(64, dtype=np.int64)
    powers[np.searchsorted(sites, fields)] = 1 << np.arange(60)
    move = np.zeros((54, 64), dtype=np.int64)
    move[U] = np.searchsorted(sites, g.perm[U][:, sites])
    if not np.array_equal(sites[move[U]], g.perm[U][:, sites]):
        raise ValueError("invalid projected U move")
    return powers, move


class Teacher:
    def __init__(self, g, net, device, radius=5):
        if not 1 <= radius <= 6:
            raise ValueError("use a reverse radius from 1 to 6")
        self.net = net
        self.radius = radius
        powers, moves = projection(g)
        self.powers = torch.tensor(powers, device=device)
        self.moves = torch.tensor(moves, device=device)
        self.odd = torch.tensor(SIGN, device=device)
        self.inv = torch.tensor(np.r_[INVERSE, PAD], device=device)
        face = np.arange(54) // 3
        legal = (face[:, None] % 3 != face % 3) | (face[:, None] < face)
        self.legal = torch.tensor(
            np.vstack((legal, np.ones(54, bool))) & np.isin(np.arange(54), U),
            device=device,
        )
        # Expand all turns only once per projection at each depth. All turn
        # sequences have the same continuation set here, so no last-turn mask.
        x = torch.tensor(g.home[layout(g)[0]] % 3 == 0, device=device)[None]
        code = torch.zeros(1, device=device, dtype=torch.long)
        p = torch.zeros_like(code)
        keys, codes = [self.encode(x, p)], [code]
        pool = torch.tensor(U, device=device)
        for _ in range(radius):
            parent = torch.arange(len(x), device=device).repeat_interleave(len(U))
            m = pool.repeat(len(x))
            child = x[parent[:, None], self.moves[m]]
            q = p[parent] ^ self.odd[m]
            key, order = self.encode(child, q).sort()
            good = torch.ones_like(key, dtype=torch.bool)
            good[1:] = key[1:] != key[:-1]
            use = order[good]
            code = code[parent[use]] * 55 + m[use] + 1
            x, p = child[use], q[use]
            keys.append(key[good])
            codes.append(code)
        self.keys, order = torch.cat(keys).sort(stable=True)
        self.codes = torch.cat(codes)[order]

    def encode(self, x, p):
        return (x * self.powers).sum(1) + (p << 60)

    def closing(self, x, p):
        k = self.encode(x, p)
        ids = torch.searchsorted(self.keys, k).clamp_max(len(self.keys) - 1)
        return torch.where(self.keys[ids] == k, self.codes[ids], 55**self.radius)

    def decode(self, codes):
        word = []
        for _ in range(self.radius):
            word.append(self.inv[(codes % 55 - 1) % 55])
            codes = codes // 55
        return torch.stack(word, 1).byte()

    def evaluate(self, x, p):
        pairs = x.index_select(1, self.net.left) == x.index_select(1, self.net.right)
        odd = (p[:, None] & self.net.signs) != 0
        z = torch.cat((x, pairs, odd), 1)
        raw = self.net.body(z.to(dtype=self.net.body[0].weight.dtype)).float()
        return raw[:, 0] * 6 + 8, raw[:, 1:]

    @torch.inference_mode()
    def trace(self, root, p, width):
        device = root.device
        n = len(root)
        row = torch.arange(n, device=device)
        x = root.index_select(1, self.net.sites) % 3 == 0
        size = 1
        last = torch.full((n,), PAD, device=device)
        debt = torch.zeros(n, device=device)
        bad = torch.zeros(n, dtype=torch.bool, device=device)
        closed = bad.clone()
        path = torch.full((n, LIMIT), PAD, dtype=torch.uint8, device=device)
        answer = path.clone()
        slots = 1 << (width * 32 - 1).bit_length()
        visited = torch.zeros(n, slots, dtype=torch.long, device=device)
        stop = 55**self.radius
        for depth in range(LIMIT - self.radius + 1):
            codes = self.closing(x, p)
            best, at = codes.masked_fill(bad, stop).view(n, size).min(1)
            success = best < stop
            saved = path[at + row * size]
            saved[:, depth : depth + self.radius] = self.decode(best)
            answer = torch.where((success & ~closed)[:, None], saved, answer)
            closed |= success
            if depth == LIMIT - self.radius or (
                depth >= 10 and depth % 3 == 1 and bool(closed.all())
            ):
                break
            value, logits = self.evaluate(x, p)
            lp = logits.log_softmax(1)
            back = (
                lp.gather(1, self.inv[last, None].clamp_max(53)).flatten()
                + math.log(len(U))
            ).clamp_min(0)
            back.masked_fill_(last == PAD, 0.0)
            penalty = (0.60 * debt + 0.35 * back)[:, None] - lp
            score = (value[:, None] + 0.26 * penalty).masked_fill(
                ~self.legal[last] | bad[:, None], math.inf
            )
            take = min(size * len(U), 2 * width)
            vals, choice = score.view(n, -1).topk(take, largest=False)
            parent = (choice // 54 + row[:, None] * size).flatten()
            move = (choice % 54).flatten()
            child = x[parent[:, None], self.moves[move]]
            q = p[parent] ^ self.odd[move]
            keys = self.encode(child, q).view(n, take)
            addr = (keys ^ (keys >> 17) ^ (keys >> 33) ^ (keys >> 48)) & (slots - 1)
            dup = visited.gather(1, addr) == keys
            ordered, at = torch.sort(keys, dim=1, stable=True)
            dup.scatter_(
                1,
                at[:, 1:],
                dup.gather(1, at[:, 1:]) | (ordered[:, 1:] == ordered[:, :-1]),
            )
            size = min(width, take)
            vals, chosen = vals.masked_fill(dup, math.inf).topk(size, largest=False)
            use = (chosen + row[:, None] * take).flatten()
            visited.scatter_reduce_(
                1,
                addr.gather(1, chosen),
                keys.gather(1, chosen),
                "amax",
                include_self=False,
            )
            bad = ~vals.flatten().isfinite()
            x, p = child[use], q[use]
            parent = parent[use]
            last = move[use]
            debt = penalty[parent, last]
            path = path[parent]
            path[:, depth] = last.byte()
        return answer


def rows(g, initial, words):
    lengths = (words != PAD).sum(1)
    mask = np.arange(LIMIT)[None, :] < lengths[:, None]
    if (
        not len(initial)
        or lengths.min() < 1
        or not np.isin(words[mask], U).all()
        or np.any(words[~mask] != PAD)
    ):
        raise ValueError("bad U teacher words")
    offsets = np.cumsum(lengths) - lengths
    x = np.empty((lengths.sum(), 216), dtype=np.uint8)
    state = initial.copy()
    sites = g.grid[:, 1:-1, 1:-1].ravel()
    target = g.home[sites] % 3
    if not np.all((state[:, sites] % 3 == 1) == (target == 1)):
        raise ValueError("expected R/L staging")
    for step in range(int(lengths.max())):
        live = lengths > step
        x[offsets[live] + step] = state[live]
        state[live] = np.take_along_axis(state[live], g.perm[words[live, step]], 1)
    if not np.all(state[:, sites] % 3 == target) or parity(g, state).any():
        raise ValueError("U teacher failed full replay")
    t = np.repeat(offsets + lengths, lengths) - np.arange(len(x))
    w = np.repeat(np.clip(1 + 0.08 * (17 - lengths), 0.5, 1.5), lengths)
    return {
        "u_x": x,
        "u_y": words[mask].astype(np.int64),
        "u_t": t.astype(np.int64),
        "u_w": w.astype(np.float32),
        "lengths": lengths,
    }


def generate(g, net, device, count, width, batch, seed, radius):
    if count < 1 or width < 2 or batch < 1:
        raise ValueError("expected positive count, batch and width >= 2")
    start = time.monotonic()
    x = roots(g, count, seed)
    p = parity(g, x)
    engine = Teacher(g, net, device, radius)
    words = np.full((count, LIMIT), PAD, dtype=np.uint8)
    for pos in range(0, count, batch):
        sl = slice(pos, pos + batch)
        words[sl] = (
            engine.trace(
                torch.tensor(x[sl], device=device),
                torch.tensor(p[sl], device=device),
                width,
            )
            .cpu()
            .numpy()
        )
        if (pos // batch) % 8 == 0 or pos + batch >= count:
            print(
                "attempted",
                min(pos + batch, count),
                "solved",
                int((words[:, 0] != PAD).sum()),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    ids = np.flatnonzero(words[:, 0] != PAD)
    data = rows(g, x[ids], words[ids])
    data.update(
        roots=x,
        ids=ids,
        paths=words[ids],
        count=np.array(count),
        width=np.array(width),
        batch=np.array(batch),
        radius=np.array(radius),
        seed=np.array(seed),
    )
    return data


def audit(path):
    if isinstance(path, (str, Path)):
        with np.load(path, allow_pickle=False) as data:
            return audit(data)
    g = Geometry(6)
    count = int(path["count"])
    x = roots(g, count, int(path["seed"]))
    if not np.array_equal(path["roots"], x):
        raise ValueError("bad seed or roots")
    ids = path["ids"]
    if (
        ids.ndim != 1
        or not len(ids)
        or ids[0] < 0
        or ids[-1] >= count
        or np.any(np.diff(ids) <= 0)
    ):
        raise ValueError("invalid source IDs")
    if path["paths"].shape != (len(ids), LIMIT) or path["paths"].dtype != np.uint8:
        raise ValueError("bad path shape or type")
    for name, val in rows(g, x[ids], path["paths"]).items():
        if path[name].dtype != val.dtype or not np.array_equal(path[name], val):
            raise ValueError(f"incorrect {name}")
    return {
        "count": count,
        "solved": len(ids),
        "steps": len(path["u_t"]),
        "mean": float(path["lengths"].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32768)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--seed", type=int, default=357914)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--model", type=Path, default=Path("axes6.npz"))
    parser.add_argument("--out", type=Path, default=Path("uteacher.npz"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.audit:
        print(audit(args.audit))
        return
    print(args, flush=True)
    g = Geometry(6)
    with np.load(args.model, allow_pickle=False) as archive:
        net = JointAxes.load(g, "u", archive).to(args.device).eval()
    if args.device == "cuda":
        net.bfloat16()
    data = generate(
        g, net, args.device, args.count, args.width, args.batch, args.seed, args.radius
    )
    data["teacher_sha256"] = np.array(
        hashlib.sha256(args.model.read_bytes()).hexdigest()
    )
    np.savez_compressed(args.out, **data)
    print(
        "solved",
        len(data["ids"]),
        "steps",
        len(data["u_t"]),
        "mean",
        float(data["lengths"].mean()),
        flush=True,
    )


if __name__ == "__main__":
    main()
