"""Refine joint 5x5 D/P/E policies on real solutions mixed with fresh reverse walks.

Run in the model directory with python -u five_self.py --data self5.npz --steps 2048.
Steps are per stage. The input labels are remaining moves in one phase, hence
upper bounds. Use separate scrambles for the downstream solver comparison.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, INVERSE, MOVES, Five
from five_bridge import OPEN, Bridge, Reverse
from five_stage_train import Samples
from five_stages import WIDE_Q, E, G, Stage
from six_anchor import anchored, frozen
from torch.nn import functional as F

ACTIONS = {"d": OPEN, "p": G, "e": E}


def keys_ok(keys):
    return bool(keys) and len(set(keys)) == len(keys) and set(keys) <= ACTIONS.keys()


def symmetry(cube, key):
    """Conjugations preserving the entry subgroup, permitted moves and target."""
    # OPEN and G single out R/L. E singles out U/D. P must preserve
    # both G and E, while E starts in the orbit of a reduced state under E.
    rl = cube.colors[:, 1] % 3 == 1
    ud = cube.colors[:, 0] % 3 == 0
    keep = {"d": rl, "p": rl & ud, "e": ud}[key]
    frames = cube.frames[keep].astype(np.int64)
    colors = cube.colors[keep]
    actions = cube.rotated(cube.word(MOVES))[keep].astype(np.int64)
    # Central inversion flips the handedness of every turn. Recover sticker
    # indices from the face and the outer/wide layers containing each site.
    opposite = (INVERSE // 18) * 18 + (INVERSE // 3 + 3) % 6 * 3 + INVERSE % 3
    sites = cube.perm[::3].T != np.arange(150)[:, None]
    match = (sites[:, None] == sites[None, :, opposite[::3] // 3]).all(2)
    match &= HOME[:, None] == (HOME[None] + 3) % 6
    if not (match.sum(1) == 1).all():
        raise ValueError("ambiguous reflected sticker")
    flip = match.argmax(1)
    if not np.array_equal(flip[cube.perm], cube.perm[opposite][:, flip]):
        raise ValueError("bad reflected move")
    frames = np.concatenate((frames, flip[frames]))
    colors = np.concatenate((colors, (colors + 3) % 6))
    actions = np.concatenate((actions, opposite[actions]))
    if not np.isin(actions[:, ACTIONS[key]], ACTIONS[key]).all():
        raise ValueError("unsupported symmetry")
    return frames.argsort(1), colors, actions


def examples(archive, key, cube, model, device):
    x, y, t, w = (archive[key + "_" + field] for field in "xytw")
    n = len(x)
    if (
        not n
        or x.shape != (n, 150)
        or x.dtype != np.uint8
        or any(a.shape != (n,) for a in (y, t, w))
        or y.dtype != np.int64
        or t.dtype != np.int64
        or w.dtype != np.float32
        or x.max() >= 6
        or not (x[:, 12::25] == HOME[12::25]).all()
        or not np.isin(y, ACTIONS[key]).all()
        or t.min() < 1
        or not np.isfinite(w).all()
        or w.min() <= 0
    ):
        raise ValueError(f"{key}: malformed trajectory examples")
    axes = x[:, CENTRES] % 3
    home = HOME[CENTRES] % 3
    valid = (axes == 1) == (home == 1) if key == "d" else axes == home
    if not valid.all():
        raise ValueError(f"{key}: state outside phase")
    states = torch.as_tensor(x, device=device)
    signs = (
        torch.cat([model.wing_signs(b) for b in states.split(8192)])
        if key == "d"
        else torch.zeros(n, device=device, dtype=torch.long)
    )
    # Check last moves before training, including the D wing parity change.
    end = t == 1
    if end.any():
        idx = torch.as_tensor(np.flatnonzero(end), device=device)
        last = torch.as_tensor(cube.perm[y[end]], dtype=torch.long, device=device)
        odd = torch.as_tensor(WIDE_Q[y[end]], dtype=torch.long, device=device)
        if not model.done(states[idx].gather(1, last), signs[idx] ^ odd).all().item():
            raise ValueError(f"{key}: terminal labels miss the phase goal")
    weight = torch.as_tensor(w, device=device).clamp(0.25, 4)
    return (
        states,
        signs,
        torch.as_tensor(y, device=device),
        torch.as_tensor(t, device=device),
        weight / weight.mean(),
    )


def transform(data, sym, ids, f):
    x, signs, y, t, w = data
    loc, col, moves = sym
    states = col[f].gather(1, x[ids].gather(1, loc[f]).long())
    return states, signs[ids], moves[f, y[ids]], t[ids], w[ids]


def adapt(cube, key, args, data, archive):
    start = time.monotonic()
    cls = Bridge if key == "d" else Stage
    filename = "bridge-d.npz" if key == "d" else "stages.npz"
    with np.load(args.folder / filename, allow_pickle=False) as base:
        model = cls.load(cube, key, base).cuda().train()
    source = (Reverse if key == "d" else Samples)(cube, key, "cuda")
    real = examples(data, key, cube, model, "cuda")
    reference = frozen(model) if args.anchor else None
    sym = tuple(torch.as_tensor(a, device="cuda") for a in symmetry(cube, key))
    n = len(real[0])
    count = round(args.batch * args.fraction)
    fresh = args.batch - count
    span = source.length
    print(
        key,
        "states",
        n,
        "frames",
        len(sym[0]),
        "real passes",
        args.steps * count / n,
        flush=True,
    )
    rng = torch.Generator(device="cuda").manual_seed(args.seed + ord(key))
    live = [a.new_empty((args.batch, *a.shape[1:])) for a in real]
    live[-1].fill_(1)
    rate = torch.tensor(args.lr, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=rate, fused=True, capturable=True)
    stats = torch.zeros(4, device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            val, logits = model(*live[:2])
            policy = F.cross_entropy(logits, live[2], reduction="none")
            value = F.smooth_l1_loss(val, live[3].float(), reduction="none")
            loss = ((policy + 0.35 * value) * live[4]).mean()
            if reference is not None:
                loss = anchored(reference, live, val, logits, count)
        loss.backward()
        opt.step()
        stats[0] = loss.detach()
        stats[1] = (logits.detach()[:count].argmax(1) == live[2][:count]).float().mean()
        stats[2] = (val.detach()[:count] - live[3][:count]).abs().mean()
        stats[3] = policy.detach()[count:].mean()

    graph = torch.cuda.CUDAGraph()
    for i in range(args.steps):
        if i % span == 0:
            samples = source.draw(fresh, rng)
            order = torch.randperm(span * fresh, generator=rng, device="cuda").view(
                span, fresh
            )
            # Amortize the gather operations over one full synthetic rollout.
            ids = torch.randint(n, (span * count,), generator=rng, device="cuda")
            f = torch.randint(len(sym[0]), ids.shape, generator=rng, device="cuda")
            batch = transform(real, sym, ids, f)
        j = i % span
        for dst, src in zip(live, batch, strict=True):
            dst[:count].copy_(src[j * count : (j + 1) * count])
        for dst, src in zip(live[:4], samples, strict=True):
            dst[count:].copy_(src[order[j]])
        rate.fill_(
            args.lr
            * min(1.0, (i + 1) / min(100, max(1, args.steps // 10)))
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
                raise FloatingPointError("training diverged")
            print(
                f"{key} step {i + 1} {time.monotonic() - start:.1f}s loss {loss:.4f} real_acc {acc:.3f} real_mae {err:.3f} walk_ce {ce:.3f}",
                flush=True,
            )
    model.export(archive)


def configure(solver, folder, keys="dpe", blend=0.65):
    """Install a weight interpolation in a joint Search or WaveFive, at fixed evaluation cost."""
    if not keys_ok(keys) or not 0 <= blend <= 1:
        raise ValueError("choose a subset of dpe and an adapted weight in [0,1]")
    if blend == 0:
        return solver
    models = {}
    with np.load(Path(folder) / "adapted5.npz", allow_pickle=False) as archive:
        for key in keys:
            original = solver.models[key]
            cls = Bridge if key == "d" else Stage
            if type(original) is not cls or set(solver.actions[key]) != set(
                ACTIONS[key]
            ):
                raise ValueError("requires an ordinary joint model")
            model = cls.load(solver.idx.cube, key, archive)
            baseline = original.state_dict()
            for name, value in model.state_dict().items():
                if value.shape != baseline[name].shape:
                    raise ValueError("model dimensions changed")
                if value.is_floating_point() and blend < 1:
                    value.lerp_(baseline[name].detach().cpu().float(), 1 - blend)
            models[key] = model.to(next(original.parameters()))
    solver.models.update(models)
    return solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("self5.npz"))
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--keys", default="dpe")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--anchor", action="store_true")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--fraction", type=float, default=0.125)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--seed", type=int, default=61917)
    args = parser.parse_args()
    if (
        not keys_ok(args.keys)
        or args.steps <= 0
        or not 0 < args.lr < 1
        or not 0 < args.fraction < 1
        or not 0 < round(args.batch * args.fraction) < args.batch
    ):
        raise SystemExit("invalid training budget, stage selection or replay fraction")
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five(args.folder / "geometry.json")
    archive: dict = {}
    with (
        np.load(args.data, allow_pickle=False) as data,
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for key in args.keys:
            adapt(cube, key, args, data, archive)
    np.savez(args.folder / "adapted5.npz", **archive)


if __name__ == "__main__":
    main()
