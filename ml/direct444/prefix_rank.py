"""Calibrate the 18-move handoff on independent searches from synthetic roots."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, SOLVED, WEIGHTS, Cube
from cuda444.g2geom import CT
from finish import WINGS
from learn import Net
from opening import Opening
from pair_model import PairNet
from pair_quota import Q, Quota
from prefix444 import Families
from torch import nn
from torch.nn import functional as F


class Ball:
    """Three moves back from solved, indexed by hash and checked on all stickers."""

    def __init__(self, cube, device, radius=3):
        states = [SOLVED[None]]
        counts = [np.zeros(1, dtype=np.int64)]
        lengths = [np.zeros(1, dtype=np.int64)]
        last = np.array([27])
        for depth in range(1, radius + 1):
            parent, last = np.nonzero(ALLOWED[last])
            states.append(states[-1][parent[:, None], cube.perm[last]])
            counts.append(counts[-1][parent] + Q[last])
            lengths.append(np.full(len(last), depth))
        arr = np.concatenate(states)
        keys = arr @ WEIGHTS
        order = np.argsort(keys, kind="stable")
        self.keys = torch.tensor(keys[order], device=device)
        self.states = torch.tensor(arr[order], device=device)
        self.count = torch.tensor(np.concatenate(counts)[order], device=device)
        self.depth = torch.tensor(np.concatenate(lengths)[order], device=device)
        self.weights = torch.tensor(WEIGHTS, device=device)
        self.radius = radius

    def check(self, x, left):
        key = (x * self.weights).sum(1)
        pos = torch.searchsorted(self.keys, key).clamp_max_(len(self.keys) - 1)
        hit = (self.count[pos] <= left) & (self.states[pos] == x).all(1)
        return self.depth[pos].masked_fill(~hit, -1)


class Replay:
    """Verify radius-index labels by applying their entire sticker permutations."""

    def __init__(self, cube, device):
        path = [np.arange(96)[None]]
        counts = [np.zeros(1, dtype=np.int64)]
        lengths = [np.zeros(1, dtype=np.int64)]
        last = np.array([27])
        for depth in range(1, 4):
            parent, last = np.nonzero(ALLOWED[last])
            path.append(path[-1][parent[:, None], cube.perm[last]])
            counts.append(counts[-1][parent] + Q[last])
            lengths.append(np.full(len(last), depth))
        perm = np.concatenate(path)
        self.n = len(perm)
        self.single = torch.tensor(perm[:28], device=device)
        self.inverse = torch.tensor(perm.argsort(1), device=device)
        self.count = torch.tensor(np.concatenate(counts), device=device)
        self.depth = torch.tensor(np.concatenate(lengths), device=device)
        self.home = torch.tensor(SOLVED, device=device)

    def verify(self, x, left, records):
        # x -> prefix -> extra -> right^-1 -> left^-1 -> home
        row, m, n, label = records.unbind(1)
        a, b = label // self.n, label % self.n
        pos = self.inverse[b].gather(1, self.inverse[a])
        pos = self.single[n].gather(1, pos)
        pos = self.single[m].gather(1, pos)
        spent = self.count[m] + self.count[n] + self.count[a] + self.count[b]
        steps = self.depth[m] + self.depth[n] + self.depth[a] + self.depth[b]
        valid = (spent <= left[row]) & (x[row].gather(1, pos) == self.home).all(1)
        result = torch.full_like(left, 9)
        result.scatter_reduce_(0, row, steps.masked_fill(~valid, 9), "amin")
        return result.masked_fill(result == 9, -1)


class CudaBall(Replay):
    """Call the existing full-cube index without decoding each hit on the CPU."""

    radius = 8

    def __init__(self, cube):
        import cupy as cp
        from cuda444.radius import Radius

        super().__init__(cube, "cuda")
        self.table = Radius(cube, full_cube=True)
        self.prefix = cp.concatenate(self.table.paths[:2])
        if self.table.n != self.n:
            raise RuntimeError("suffix index mismatch")
        # A fixed synthetic walk smoke-tests kernel argument packing and quota
        # accounting on the actual device before paying for label collection.
        states = [SOLVED]
        witness = np.array([18, 5, 6, 21, 12, 8, 24, 2])
        for move in witness:
            states.append(states[-1][cube.perm[move]])
        x = torch.tensor(np.stack(states), device="cuda")
        q = torch.tensor(np.r_[0, Q[witness].cumsum()], device="cuda")
        found = self.check(x, q)
        if bool(((found < 0) | (found > torch.arange(len(x), device="cuda"))).any()):
            raise RuntimeError("suffix probe failed")
        if int(self.check(x[1:2], q[:1])[0]) >= 0:
            raise RuntimeError("late quota ignored")

    def check(self, x, left):
        import cupy as cp
        from cuda444.radius import CAP
        from cuda444.stage import run

        t = self.table
        n = len(x)
        if n == 0:
            return torch.full_like(left, -1)
        roots = cp.from_dlpack(x.contiguous())
        # Include the identity in the prefix, so one pass covers radii 0..8.
        if n * 28 <= CAP:
            t.count.fill(0)
            run(
                t.mod,
                "screen",
                n * 28,
                n,
                28,
                1,
                roots,
                t.single,
                t.filter,
                t.count,
                t.list,
                CAP,
            )
            h = int(t.count[0])
            if not h:
                return torch.full_like(left, -1)
            t.count.fill(0)
            run(
                t.mod,
                "verify9",
                h * 28,
                h,
                1,
                t.list,
                roots,
                self.prefix,
                t.single,
                t.table,
                t.count,
                t.out,
            )
            count = int(t.count[0])
            if not count:
                return torch.full_like(left, -1)
            if count <= len(t.out):
                records = torch.from_dlpack(t.out[:count].view(cp.int32)).long()
                return self.verify(x, left, records)
        # Retry dense hits in smaller chunks before the output cap clips them.
        if n < 2:
            raise RuntimeError("suffix table overflow")
        return torch.cat(
            (
                self.check(x[: n // 2], left[: n // 2]),
                self.check(x[n // 2 :], left[n // 2 :]),
            )
        )


def network(dim):
    return nn.Sequential(
        nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 2)
    )


def confidence(logits):
    log = logits.log_softmax(1)
    first, second = log.topk(2).values.unbind(1)
    return [first, first - second, -(log.exp() * log).sum(1)]


class Ranker:
    head: nn.Module
    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(self, cube, folder, device):
        folder = Path(folder)
        self.device = device
        self.orig = Opening.load(folder / "full.npz", device)
        self.new = Opening.load(folder / "new.npz", device)
        self.mixed = PairNet.load(cube, folder / "mixed.npz", device)
        self.outer = Net.load(folder / "outer.npz", device, cube)
        self.home = torch.tensor(SOLVED, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.allowed = torch.tensor(ALLOWED, device=device)
        self.quota = Quota(cube, device)
        self.ct = torch.tensor(CT, device=device)
        self.frames = torch.tensor(cube.colors[:, CT // 16], device=device)
        self.paint = torch.tensor(
            cube.colors.argsort(1), dtype=torch.uint8, device=device
        )
        self.wings = torch.tensor(
            np.r_[WINGS[:12].ravel(), WINGS[12:, ::-1].ravel()], device=device
        )
        self.amp = device == "cuda" and torch.cuda.is_bf16_supported()

    def structure(self, x):
        a, b = x.index_select(1, self.wings).chunk(2, 1)
        matches = (a == b).view(-1, 12, 2).all(2).sum(1)
        c = x.index_select(1, self.ct).view(-1, 6, 4)
        settled = (c == c[:, :, :1]).all(2).sum(1)
        axes = (c % 3 == c[:, :, :1] % 3).all(2).sum(1)
        return matches, settled, axes

    def framed(self, x):
        # The outer net learned in the home centre frame. Choose the most
        # plausible colour frame for unreduced states and the exact one
        # when all six face centres agree with a legal rotation.
        votes = (x.index_select(1, self.ct)[:, None] == self.frames[None]).sum(2)
        confidence, frame = votes.max(1)
        return self.paint[frame].gather(1, x.long()), confidence

    def features(self, x, p):
        with torch.autocast(device_type="cuda", enabled=self.amp, dtype=torch.bfloat16):
            q, w, l = self.orig(x, p)
            t, u, b = self.new(x, p)
            v, m = self.mixed(x, self.home.expand(len(x), -1))
            home, votes = self.framed(x)
            end, e = self.outer(home)
        paired, settled, _ = self.structure(x)
        needs = self.quota.needs(x, p)
        # The outer estimate is a feature only. On unreduced states its
        # absolute value has no distance interpretation.
        fields = [
            q,
            w,
            t,
            u,
            v,
            end,
            v - end,
            w + end - v,
            q - t,
            w - u,
            p,
            paired,
            settled,
            votes,
            needs[:, 0],
            needs.min(1).values,
            *confidence(l),
            *confidence(b),
            *confidence(m),
            *confidence(e[:, :18]),
        ]
        for first, second in ((l, m), (b, m), (l, b), (m[:, :18], e[:, :18])):
            fields.append((first.softmax(1) * second.softmax(1)).sum(1))
        return torch.stack(fields, 1).float()

    def save(self, path):
        np.savez(
            path,
            mean=self.mean.cpu().numpy(),
            scale=self.scale.cpu().numpy(),
            **{k: v.cpu().numpy() for k, v in self.head.state_dict().items()},
        )

    @classmethod
    def load(cls, cube, folder, device="cuda", name="rank18.npz"):
        rank = cls(cube, folder, device)
        with np.load(Path(folder) / name, allow_pickle=False) as data:
            rank.mean = torch.tensor(data["mean"], device=device)
            rank.scale = torch.tensor(data["scale"], device=device)
            rank.head = network(len(rank.mean)).to(device)
            rank.head.load_state_dict(
                {k: torch.from_numpy(data[k]) for k in rank.head.state_dict()}
            )
        rank.head.eval()
        return rank

    def predict(self, x, p):
        result = []
        for part, sign in zip(x.split(32768), p.split(32768), strict=True):
            z = (self.features(part, sign) - self.mean) / self.scale
            result.append(utility(self.head(z.clamp(-6, 6))))
        return torch.cat(result)

    def wrap(self, guide, strength=0.65):
        return Guided(self, guide, strength)


class Guided:
    def __init__(self, rank, guide, strength):
        self.rank, self.guide, self.strength = rank, guide, strength
        self.through = guide.through

    @torch.inference_mode()
    def __call__(self, x, p, depth, other, goal):
        value, logits = self.guide(x, p, depth, other, goal)
        if depth == 18:
            score = self.rank.predict(x, p)
            value = value - self.strength * (score - score.mean()).clamp(-2, 2)
        return value, logits


def utility(output):
    return output[..., 0] - 0.25 * output[..., 1]


def expand(rank, x, p, last, left, debt, values, policy, width, groups, free=False):
    """A fixed-size beam for each independent starting state."""
    valid = rank.allowed[last] & rank.quota.mask(x, p, left, free)
    penalty = 0.55 * debt[:, None] - policy.log_softmax(1)
    score = (values[:, None] + 0.25 * penalty).masked_fill(~valid, torch.inf)
    v, k = score.view(groups, -1).topk(width, largest=False)
    offset = torch.arange(groups, device=x.device)[:, None] * (len(x) // groups)
    parent = (k // 27 + offset).flatten()
    move = (k % 27).flatten()
    odd = rank.quota.q[move]
    new = x[parent[:, None], rank.moves[move]]
    cost = penalty[parent, move].masked_fill(~v.flatten().isfinite(), torch.inf)
    return (
        new,
        p[parent] ^ odd,
        move,
        left[parent] if free else left[parent] - odd,
        cost,
    )


def candidates(rank, source, n, seed, count):
    """Compete on 1..3 final opening decisions, from verified synthetic prefixes."""
    states, sign, _, _, moves = source.draw(n // 4, seed)
    x = states.view(24, n, 96)
    p = sign.view(24, n)
    move = moves.view(24, n)
    span = 1 + seed % 3
    start = 5 + span
    current = (
        x[start],
        p[start],
        move[start + 1],
        torch.full_like(p[start], 3),
        torch.zeros_like(p[start], dtype=torch.float),
    )
    for turn in range(3 - span, 3):
        z, parity, last, left, debt = current
        q, w, policy = rank.orig(z, parity)
        v, logits = rank.mixed(z, rank.home.expand(len(z), -1))
        ratio = (turn + 1) / 12
        value = (1 - ratio) * (0.35 * q + 0.65 * w) + ratio * v
        policy = (1 - ratio) * policy + ratio * logits
        if turn < 2:
            # At 16 and 17 the late limit has not started yet.
            ok = rank.allowed[last]
            penalty = 0.55 * debt[:, None] - policy.log_softmax(1)
            merit = (value[:, None] + 0.25 * penalty).masked_fill(~ok, torch.inf)
            _, k = merit.view(n, -1).topk(16, largest=False)
            parent = (
                k // 27 + torch.arange(n, device=z.device)[:, None] * (len(z) // n)
            ).flatten()
            m = (k % 27).flatten()
            current = (
                z[parent[:, None], rank.moves[m]],
                parity[parent] ^ rank.quota.q[m],
                m,
                left[parent],
                penalty[parent, m],
            )
        else:
            current = expand(rank, *current, value, policy, 16, n, True)
    y, signs, last, _, cost = current
    # Slot zero has a known 17..20-turn answer. The independent rollout
    # gets the same budget for every slot and never reads this answer.
    pool = torch.cat((x[5, :, None], y.view(n, 16, 96)), 1)
    sig = torch.cat((p[5, :, None], signs.view(n, 16)), 1)
    final = torch.cat((move[6, :, None], last.view(n, 16)), 1)
    valid = torch.cat(
        (
            torch.ones(n, 1, dtype=torch.bool, device=y.device),
            cost.view(n, 16).isfinite(),
        ),
        1,
    )
    code = (pool * torch.tensor(WEIGHTS, device=y.device)).sum(2)
    duplicate = (code[:, :, None] == code[:, None, :]).tril(-1).any(2)
    valid &= ~duplicate
    use = (~valid).long().argsort(dim=1, stable=True)[:, :count]
    k = torch.arange(n, device=y.device)[:, None], use
    return pool[k].flatten(0, 1), sig[k].flatten(), final[k].flatten(), valid[k]


def finish(rank, ball, x, p, last, width, budget=20):
    """Return the first verified finish per candidate. Misses stay censored (-1)."""
    groups = len(x)
    left = torch.full_like(p, 3)
    debt = torch.zeros_like(p, dtype=torch.float)
    found = torch.full_like(p, budget + 1)
    for depth in range(budget - ball.radius + 1):
        active = (found > budget).repeat_interleave(len(x) // groups) & debt.isfinite()
        indices = active.nonzero().flatten()
        gap = torch.full_like(left, -1)
        gap[indices] = ball.check(x[indices], left[indices])
        lengths = (gap + depth).masked_fill((gap < 0) | ~debt.isfinite(), budget + 1)
        found = torch.minimum(found, lengths.view(groups, -1).amin(1))
        if depth == budget - ball.radius:
            break
        value, policy = rank.mixed(x, rank.home.expand(len(x), -1))
        if depth < 8:
            q, w, logits = rank.orig(x, p)
            ratio = (depth + 4) / 12
            value = (1 - ratio) * (0.35 * q + 0.65 * w) + ratio * value
            policy = (1 - ratio) * logits + ratio * policy
        paired, _, _ = rank.structure(x)
        home, votes = rank.framed(x)
        ready = (paired == 12) & (votes == 24) & (p == 0)
        end, outer = rank.outer(home)
        outer[:, 18:] = -torch.inf
        policy = torch.where(ready[:, None], outer, policy)
        value = torch.where(ready, end - 0.8, value)
        x, p, last, left, debt = expand(
            rank, x, p, last, left, debt, value, policy, width, groups
        )
    return found.masked_fill(found > budget, -1)


@torch.no_grad()
def sample(rank, ball, source, args, seed):
    with torch.autocast(device_type="cuda", enabled=rank.amp, dtype=torch.bfloat16):
        x, p, last, valid = candidates(rank, source, args.groups, seed, args.count)
        features = rank.features(x, p)
        lengths = finish(rank, ball, x, p, last, args.width)
    return features.view(args.groups, args.count, -1), valid, lengths.view(valid.shape)


def objective(output, valid, lengths):
    hits = (lengths >= 0) & valid
    # Binary success is about this finite search, not reachability.
    # Only successful probes supply a numerical distance or cost ordering.
    logits = output[..., 0]
    event = (
        F.binary_cross_entropy_with_logits(logits, hits.float(), reduction="none")
        * valid
    ).sum() / valid.sum()
    delta = (output[..., 1] - (lengths.float() - 18) / 3).masked_fill(~hits, 0)
    cost = (delta.square() * hits).sum() / hits.sum().clamp_min(1)
    score = utility(output).masked_fill(~valid, -1e4)
    target = (-0.4 * lengths.float()).masked_fill(~hits, -1e4).softmax(1)
    race = -(target * score.log_softmax(1)).sum(1)
    observed = hits.any(1)
    pair = (race * observed).sum() / observed.sum().clamp_min(1)
    # Every first candidate has an independent legal short certificate.
    witness = -score.log_softmax(1)[:, 0].mean()
    return event + 0.35 * pair + 0.1 * cost + 0.10 * witness


def metrics(score, valid, lengths):
    at = score.masked_fill(~valid, -torch.inf).argmax(1)
    hit = (lengths >= 0) & valid
    alternate = score[:, 1:].masked_fill(~valid[:, 1:], -torch.inf).argmax(1) + 1
    pool = valid[:, 1:].sum(1) >= 2
    alt_hit = hit.gather(1, alternate[:, None]).flatten() & pool
    return {
        "hit": float(hit.gather(1, at[:, None]).float().mean()),
        "alternate_hit": float(alt_hit.sum() / pool.sum().clamp_min(1)),
        "alternate_oracle": float(
            (hit[:, 1:].any(1) & pool).sum() / pool.sum().clamp_min(1)
        ),
        "planted": float((at == 0).float().mean()),
        "any_hit": float(hit.any(1).float().mean()),
    }


def train(args):
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA")
    begin = time.monotonic()
    torch.manual_seed(args.seed)
    cube = Cube(args.folder / "geometry.json")
    rank = Ranker(cube, args.folder, "cuda")
    ball = CudaBall(cube) if args.radius == 8 else Ball(cube, "cuda")
    source = Families(cube, "cuda")
    rows = []
    for i in range(args.rounds):
        rows.append(sample(rank, ball, source, args, args.seed + i))
        if i % 8 == 0 or i + 1 == args.rounds:
            hit = (rows[-1][2] >= 0) & rows[-1][1]
            print(
                json.dumps(
                    {
                        "round": i + 1,
                        "probes": int(rows[-1][1].sum()),
                        "hits": int(hit.sum()),
                        "alternates": int(hit[:, 1:].sum()),
                        "seconds": round(time.monotonic() - begin, 3),
                    }
                ),
                flush=True,
            )
        if i >= 7 and time.monotonic() - begin >= args.seconds:
            break
    z, valid, lengths = (torch.cat(t) for t in zip(*rows, strict=True))
    cut = args.groups * max(1, len(rows) // 8)
    observed = z[cut:][valid[cut:]]
    rank.mean = observed.mean(0)
    rank.scale = observed.std(0, unbiased=False).clamp_min(0.01)
    x = ((z - rank.mean) / rank.scale).clamp(-6, 6)
    rank.head = network(z.shape[-1]).cuda()
    opt = torch.optim.AdamW(rank.head.parameters(), lr=0.003, fused=True)
    for _ in range(args.steps):
        ids = torch.randint(cut, len(z), (256,), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = objective(rank.head(x[ids]), valid[ids], lengths[ids])
        loss.backward()
        opt.step()
    with torch.no_grad():
        sub = z[:cut]
        baseline = -(
            (2 * (0.35 * sub[:, :, 0] + 0.65 * sub[:, :, 1]) + sub[:, :, 4]) / 3
        )
        scored = utility(rank.head(x[:cut]))
        print(
            json.dumps(
                {
                    "groups": len(z),
                    "heldout": cut,
                    "baseline": metrics(baseline, valid[:cut], lengths[:cut]),
                    "learned": metrics(scored, valid[:cut], lengths[:cut]),
                    "seconds": time.monotonic() - begin,
                },
                allow_nan=False,
            ),
            flush=True,
        )
    rank.save(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("rank18.npz"))
    for name, value in (
        ("rounds", 1024),
        ("groups", 192),
        ("count", 6),
        ("width", 20),
        ("steps", 1200),
        ("seconds", 95),
        ("seed", 396731),
    ):
        parser.add_argument("--" + name, type=int, default=value)
    parser.add_argument("--radius", choices=(3, 8), type=int, default=8)
    args = parser.parse_args()
    if (
        args.groups % 4
        or args.groups < 4
        or not 2 <= args.count <= 16
        or not 1 <= args.width <= 27
        or args.rounds < 2
        or min(args.steps, args.seconds) < 1
    ):
        parser.error("check groups, count and beam width")
    train(args)


if __name__ == "__main__":
    main()
