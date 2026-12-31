"""Distill two consecutive, replayed 9-band searches on staged eleven-layer cubes."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from n_band import ACTIONS, bands
from n_contacts import Contact, source
from n_geometry import Geometry
from torch.nn import functional as F

PAD = 72
DEEP = np.array(ACTIONS[-6:])


def project(g, b):
    if g.n != 11 or b not in (4, 3):
        raise ValueError("use the two adjacent eleven-layer bands")
    # For 11 layers with a=1 the active physical column b is 4, then 3.
    which = [0, 1, 2, b, 5, 10 - b, 8, 9, 10]
    return g.grid[:, which][:, :, which].ravel()[bands(Geometry(9)).ravel()]


def staged(g, count, seed):
    """Shuffle each observed centre orbit within its staged opposite faces."""
    sites = np.union1d(project(g, 4), project(g, 3))
    orbits = np.unique(np.sort(g.frames[:, sites].T, axis=1), axis=0)
    if orbits.shape != (10, 24) or not np.array_equal(np.sort(orbits.ravel()), sites):
        raise ValueError("incomplete two-band projection")
    rng = np.random.default_rng(seed)
    x = np.broadcast_to(g.home, (count, len(g.home))).copy()
    for orbit in orbits:
        for axis in range(3):
            selected = orbit[g.home[orbit] % 3 == axis]
            x[:, selected] = g.home[selected][rng.random((count, 8)).argsort(1)]
    return x


def lift(g, x, b, paths):
    # Use the same physical representative as Generic.step, leaving every
    # already matched deeper column in the next band's virtual middle.
    depth = np.array([0, 1, 2, b, 5])
    turns = depth[paths // 18] * 18 + paths % 18
    perm = np.vstack((g.perm, np.arange(len(g.home))))
    for m in turns.T:
        x = np.take_along_axis(x, perm[m], axis=1)
    return x


def compact(g):
    if g.n != 9:
        raise ValueError("expected a 9-band projection")
    sites = bands(g).ravel()
    inverse = np.full(len(g.home), -1)
    inverse[sites] = np.arange(len(sites))
    moves = inverse[g.perm[:, sites]]
    if moves.min() < 0 or not np.all(
        g.home[sites[moves[ACTIONS]]] % 3 == g.home[sites] % 3
    ):
        raise ValueError("bands are not closed under the legal turns")
    # Only a four-wide half turn can be the final useful action. Each of
    # the 96 outside positions can separate from its middle in just one cut.
    cut = np.full(144, -1)
    for m in DEEP:
        rows = moves[m].reshape(48, 3)
        ends = rows[:, (0, 2)]
        split = ends // 3 != rows[:, 1, None] // 3
        if (cut[ends[split]] != -1).any():
            raise ValueError("ambiguous final cut")
        cut[ends[split]] = m
    cut = cut.reshape(48, 3)[:, (0, 2)].ravel()
    if cut.min() < 0:
        raise ValueError("missing final cut")
    return sites, inverse, moves, cut


def load(folder, g, device):
    with np.load(Path(folder) / "contacts9.npz", allow_pickle=False) as archive:
        net = Contact.load(g, "9", archive)
    _, inv, _, _ = compact(g)
    for name in ("src", "dst"):
        ids = inv[getattr(net, name).numpy()]
        if ids.min() < 0:
            raise ValueError("Contact uses a sticker outside the bands")
        setattr(net, name, torch.tensor(ids))
    return net.to(device)


def matched(x):
    rows = x.view(-1, 48, 3)
    return ((rows[:, :, 0] == rows[:, :, 1]) & (rows[:, :, 2] == rows[:, :, 1])).all(1)


class Teacher:
    def __init__(self, g, net, device):
        self.net = net
        _, _, moves, cut = compact(g)
        self.moves = torch.tensor(moves, device=device)
        self.cut = torch.tensor(cut, device=device)
        m = np.arange(72)
        ok = (m[:, None] // 3 % 3 != m // 3 % 3) | (m[:, None] // 3 < m // 3)
        self.legal = torch.tensor(
            np.vstack((ok, np.ones(72, bool))) & np.isin(m, ACTIONS), device=device
        )
        self.inv = torch.tensor(np.r_[m // 3 * 3 + 2 - m % 3, 0], device=device)
        self.weights = torch.tensor(
            np.random.default_rng(625).integers(1, 2**61, 144, dtype=np.int64),
            device=device,
        )

    def closing(self, x):
        r = x.view(-1, 48, 3)
        wrong = torch.stack(
            (r[:, :, 0] != r[:, :, 1], r[:, :, 2] != r[:, :, 1]), 2
        ).flatten(1)
        turn = self.cut[wrong.byte().argmax(1)]
        child = x.gather(1, self.moves[turn])
        return matched(child), turn

    @torch.inference_mode()
    def trace(self, root, width, cap):
        n = len(root)
        dev = root.device
        row = torch.arange(n, device=dev)
        x = root
        last = torch.full((n,), PAD, device=dev)
        debt = torch.zeros(n, device=dev)
        answer = torch.full((n, cap), PAD, dtype=torch.uint8, device=dev)
        path = answer.clone()
        closed = matched(root)
        bad = closed.clone()
        slots = 1 << (width * 32 - 1).bit_length()
        visited = torch.zeros(n, slots, dtype=torch.long, device=dev)
        size = 1
        for depth in range(cap):
            hit, turn = self.closing(x)
            good, at = (hit & ~bad).view(n, size).max(1)
            picked = at + row * size
            saved = path[picked]
            saved[:, depth] = turn[picked].byte()
            answer = torch.where((good & ~closed)[:, None], saved, answer)
            closed |= good
            if depth == cap - 1 or (depth % 4 == 3 and bool(closed.all())):
                break
            value, logits = self.net(x, None)
            lp = logits.log_softmax(1)
            back = (
                lp.gather(1, self.inv[last, None]).flatten() + math.log(len(ACTIONS))
            ).clamp_min(0)
            back.masked_fill_(last == PAD, 0.0)
            penalty = (0.60 * debt + 0.35 * back)[:, None] - lp
            score = (value[:, None] + 0.26 * penalty).masked_fill(
                ~self.legal[last] | bad[:, None], math.inf
            )
            take = min(size * len(ACTIONS), 2 * width)
            vals, choice = score.view(n, -1).topk(take, largest=False)
            parent = (choice // PAD + row[:, None] * size).flatten()
            move = (choice % PAD).flatten()
            child = x[parent[:, None], self.moves[move]]
            keys = (child * self.weights).sum(1).view(n, take)
            ordered, at = keys.sort(dim=1, stable=True)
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
        return closed, answer


def replay_stage(g, x, b, words):
    if (
        words.ndim != 2
        or len(words) != len(x)
        or words.dtype != np.uint8
        or not np.isin(words, [*ACTIONS, PAD]).all()
        or ((words[:, :-1] == PAD) & (words[:, 1:] != PAD)).any()
    ):
        raise ValueError("malformed band path")
    end = lift(g, x, b, words)
    for prior in range(b, 5):
        cells = end[:, project(g, prior)].reshape(len(x), 48, 3)
        if not (cells == cells[:, :, :1]).all():
            raise ValueError(f"band {prior} incomplete after solving {b}")
    return end


def generate(folder, count, seed, device, width, batch, cap):
    start = time.monotonic()
    g = Geometry(9)
    net = load(folder, g, device)
    teacher = Teacher(g, net.bfloat16() if device == "cuda" else net, device)
    full = Geometry(11)
    x = staged(full, count, seed)
    data = {
        "count": np.array(count),
        "seed": np.array(seed),
        "width": np.array(width),
        "cap": np.array(cap),
    }
    ids = np.arange(count)
    for b in (4, 3):
        paths, success = [], []
        states = torch.tensor(x[:, project(full, b)], device=device)
        for i, part in enumerate(states.split(batch)):
            solved, answer = teacher.trace(part, width, cap)
            success.append(solved.cpu().numpy())
            paths.append(answer.cpu().numpy())
            if i % 8 == 0 or (i + 1) * batch >= len(x):
                print(
                    "band",
                    b,
                    "attempted",
                    min((i + 1) * batch, len(x)),
                    "solved",
                    int(np.concatenate(success).sum()),
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        mask = np.concatenate(success)
        ids = ids[mask]
        words = np.concatenate(paths)[mask]
        if not len(ids):
            raise ValueError(f"no solutions for band {b}")
        x = replay_stage(full, x[mask], b, words)
        print("band", b, "mean", float((words != PAD).sum(1).mean()), flush=True)
        data[f"ids{b}"] = ids
        data[f"paths{b}"] = words
    return data


def examples(data):
    """Regenerate the two physical stages and verify the compact trajectory labels."""
    count, seed, cap = (int(data[k]) for k in ("count", "seed", "cap"))
    if count < 1 or cap < 1:
        raise ValueError("invalid teacher dimensions")
    full = Geometry(11)
    x = staged(full, count, seed)
    _, _, moves, _ = compact(Geometry(9))
    source_ids = np.arange(count)
    chunks = []
    for b in (4, 3):
        ids = data[f"ids{b}"]
        path = data[f"paths{b}"]
        if (
            ids.ndim != 1
            or ids.dtype != np.int64
            or not len(ids)
            or (ids[1:] <= ids[:-1]).any()
            or not np.isin(ids, source_ids).all()
            or path.shape != (len(ids), cap)
        ):
            raise ValueError("invalid teacher rows")
        x = x[np.searchsorted(source_ids, ids)]
        source_ids = ids
        selected = project(full, b)
        state = x[:, selected].copy()
        x = replay_stage(full, x, b, path)
        lengths = (path != PAD).sum(1)
        offset = lengths.cumsum() - lengths
        labels = path[path != PAD].astype(np.int64)
        states = np.empty((len(labels), 144), np.uint8)
        for step, turn in enumerate(path.T):
            active = np.flatnonzero(turn != PAD)
            if not len(active):
                break
            states[offset[active] + step] = state[active]
            state[active] = np.take_along_axis(state[active], moves[turn[active]], 1)
        if not np.array_equal(state, x[:, selected]):
            raise ValueError("compact and full replays disagree")
        depth = np.repeat(offset + lengths, lengths) - np.arange(len(labels))
        weight = np.clip(np.exp(0.06 * (np.median(lengths) - lengths)), 0.5, 2.0)
        chunks.append(
            (states, labels, depth, np.repeat(weight, lengths).astype(np.float32))
        )
    arrays = tuple(np.concatenate(part) for part in zip(*chunks, strict=True))
    if not len(arrays[0]):
        raise ValueError("no nonempty teacher paths")
    return arrays


def symmetries(g):
    sites, inverse, moves, _ = compact(g)
    frames = inverse[g.frames[:, sites]]
    colors = g.colors.argsort(1)
    m = np.arange(72)
    actions = 18 * (m // 18) + 3 * colors[:, m // 3 % 6] + m % 3
    if (
        frames.min() < 0
        or not np.isin(actions[:, ACTIONS], ACTIONS).all()
        or not np.array_equal(
            np.take_along_axis(frames[:, None, :], moves[actions], axis=2),
            moves[:, frames].transpose(1, 0, 2),
        )
    ):
        raise ValueError("invalid band symmetries")
    return frames, colors.astype(np.uint8), actions


def transform(rows, sym, ids, f):
    states, labels, depth, weight = rows
    frames, colors, actions = sym
    values = states[ids].gather(1, frames[f])
    x = colors[f].gather(1, values.long())
    return x, actions[f, labels[ids]], depth[ids], weight[ids]


def reverse(g, device):
    sampler = source(g, device)
    sites, _, moves, _ = compact(g)
    sampler.home = sampler.home[torch.tensor(sites, device=device)]
    sampler.perm = torch.tensor(moves, device=device)
    return sampler


def adapt(args, arrays):
    g = Geometry(9)
    net = load(args.folder, g, "cuda").train()
    rows = tuple(torch.tensor(a, device="cuda") for a in arrays)
    sym = tuple(torch.tensor(a, device="cuda") for a in symmetries(g))
    sampler = reverse(g, "cuda")
    n = args.train_batch
    real = round(n * args.mix)
    fresh = n - real
    span = sampler.length
    print(
        "teacher examples",
        len(rows[0]),
        "passes",
        round(real * args.steps / len(rows[0]), 2),
        flush=True,
    )
    live = [a.new_empty((n, *a.shape[1:])) for a in rows]
    live[-1].fill_(1)
    rate = torch.tensor(args.lr, device="cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, fused=True, capturable=True)
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    stats = torch.zeros(4, device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            val, logits = net(live[0], None)
            ce = F.cross_entropy(logits, live[1], reduction="none")
            reg = F.smooth_l1_loss(val, live[2].float(), reduction="none")
            loss = ((ce + 0.35 * reg) * live[3]).mean()
        loss.backward()
        opt.step()
        stats[0] = loss.detach()
        stats[1] = (logits.detach()[:real].argmax(1) == live[1][:real]).float().mean()
        stats[2] = (val.detach()[:real] - live[2][:real]).abs().mean()
        stats[3] = ce.detach()[real:].mean()

    graph = torch.cuda.CUDAGraph()
    start = time.monotonic()
    for i in range(args.steps):
        j = i % span
        if j == 0:
            x, _, y, t = sampler.draw(fresh, gen)
            order = torch.randperm(span * fresh, generator=gen, device="cuda").view(
                span, fresh
            )
            ids = torch.randint(
                len(rows[0]), (span * real,), generator=gen, device="cuda"
            )
            f = torch.randint(len(sym[0]), ids.shape, generator=gen, device="cuda")
            batch = transform(rows, sym, ids, f)
        for dst, src in zip(live, batch, strict=True):
            dst[:real].copy_(src[j * real : (j + 1) * real])
        for dst, src in zip(live[:3], (x, y, t), strict=True):
            dst[real:].copy_(src[order[j]])
        rate.fill_(
            args.lr
            * min(1.0, (i + 1) / 50)
            * (0.55 + 0.45 * math.cos(math.pi * i / args.steps))
        )
        if i < 10:
            update()
        else:
            if i == 10:
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    update()
            graph.replay()
        if (i + 1) % 256 == 0 or i + 1 == args.steps:
            loss, acc, err, ce = stats.tolist()
            if not math.isfinite(loss):
                raise FloatingPointError("student training diverged")
            print(
                f"student {i + 1} {time.monotonic() - start:.1f}s loss {loss:.4f} teacher_acc {acc:.3f} teacher_mae {err:.3f} walk_ce {ce:.3f}",
                flush=True,
            )
    archive: dict = {}
    net.export(archive)
    np.savez(args.out, **archive)


def configure(front, folder, blend=0.70):
    """Install on a fresh n_generic.Generic after configuring the bands option."""
    current = front.engines[9].models["9"]
    if not isinstance(current, Contact) or not 0 <= blend <= 1:
        raise ValueError("use an ordinary 9-band Contact and a blend in [0,1]")
    if blend:
        with np.load(Path(folder) / "adapted9.npz", allow_pickle=False) as data:
            net = Contact.load(Geometry(9), "9", data)
        old = current.state_dict()
        for name, value in net.state_dict().items():
            if value.is_floating_point() and blend < 1:
                value.lerp_(old[name].cpu().float(), 1 - blend)
        front.engines[9].models["9"] = net.to(next(current.parameters()))
    return front


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("both", "generate", "train", "audit"), default="both"
    )
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=Path("teacher9.npz"))
    parser.add_argument("--out", type=Path, default=Path("adapted9.npz"))
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=813703)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--cap", type=int, default=44)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--train-batch", type=int, default=2048)
    parser.add_argument("--mix", type=float, default=0.50)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    train = args.mode in ("train", "both")
    if train and (args.device != "cuda" or not torch.cuda.is_available()):
        raise SystemExit("use CUDA to train")
    if (
        min(args.width, args.batch, args.count, args.steps, args.cap) < 1
        or not 0 < args.lr < 1
        or not 0 < args.mix < 1
        or not 0 < round(args.train_batch * args.mix) < args.train_batch
    ):
        raise SystemExit("invalid experiment budget")
    torch.set_num_threads(3)
    print(args, flush=True)
    if args.mode in ("generate", "both"):
        data = generate(
            args.folder,
            args.count,
            args.seed,
            args.device,
            args.width,
            args.batch,
            args.cap,
        )
        np.savez_compressed(args.data, **data)
    with np.load(args.data, allow_pickle=False) as rows:
        arrays = examples(rows)
        print(
            "verified",
            len(rows["ids4"]),
            len(rows["ids3"]),
            "examples",
            len(arrays[0]),
            flush=True,
        )
    if train:
        torch.manual_seed(args.seed)
        with torch.cuda.stream(torch.cuda.Stream()):
            adapt(args, arrays)


if __name__ == "__main__":
    main()
