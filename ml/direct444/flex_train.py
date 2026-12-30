"""Fine-tune a full-cube network with exact labels, verified preferences and walks."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from learn import Net, Walks
from orbits import Orbits, replay
from torch.nn import functional as F

SOURCES = (
    "cuda-bench",
    "cuda-final",
    "parallel",
    "parallel-8",
    "matching",
    "ranked",
    "combined",
    "reopen",
    "portable",
    "portable-fresh",
)


def preferences(cube, bench, out):
    """Match distinct, verified solution costs at equal depth on the same input."""
    groups = {}
    for name in SOURCES:
        with (bench / f"direct444-{name}.tsv").open() as source:
            for row in csv.DictReader(source, delimiter="\t"):
                scramble = row["scramble"]
                words = groups.setdefault(scramble, set())
                for field in ("solution", "normal_word", "full_solution"):
                    if row.get(field):
                        words.add(row[field])
    x, y = [], []
    inputs = []
    for scramble, words in groups.items():
        start = cube.apply(scramble)
        for word in words:
            cube.verify(start, word)
        fast, *others = sorted(words, key=lambda w: (len(w.split()), w))
        good = fast.split()
        worse = [w.split() for w in others if len(w.split()) > len(good)]
        if not worse:
            continue
        inputs.append(start)
        for other in worse:
            a = b = start
            for i, (m, n) in enumerate(zip(good, other), 1):
                a, b = cube.apply(m, a), cube.apply(n, b)
                if i < 10 or i > len(good) - 6:
                    continue
                ca, cb = cube.start(a)[0], cube.start(b)[0]
                if not np.array_equal(ca, cb):
                    x.append((ca, cb))
                    y.append((len(good) - i, len(other) - i))
    if not x:
        raise ValueError("no verified preferences")
    np.savez_compressed(
        out, pairs=np.array(x), costs=np.array(y, np.uint8), inputs=np.array(inputs)
    )
    return len(inputs), len(x)


def exact(cube, file):
    """Reconstruct every image, with the action map for that particular image."""
    with np.load(file, allow_pickle=False) as archive:
        if not np.array_equal(archive["generators"], cube.perm):
            raise ValueError("incompatible geometry")
        paths, masks, sizes = (
            archive[k] for k in ("from_solved", "optimal_first_mask", "orbit_size")
        )
    o = Orbits(cube)
    length = (paths != 255).sum(1)
    sx, sy, sz = [], [], []
    for d in range(1, 6):
        use = length == d
        total = 0
        for states, labels in o.expand(replay(cube, paths[use]), masks[use]):
            sx.append(states)
            sy.append(labels.astype(np.int32))
            sz.append(np.full(len(states), d, np.uint8))
            total += len(states)
        if total != sizes[use].sum():
            raise ValueError("missing orbit members")
    return tuple(torch.from_numpy(np.concatenate(z)).cuda() for z in (sx, sy, sz))


def preference_images(cube, file):
    with np.load(file, allow_pickle=False) as archive:
        x, costs = archive["pairs"], archive["costs"]
    if not (costs[:, 0] < costs[:, 1]).all():
        raise ValueError("expected strictly shorter completions on the left")
    o = Orbits(cube)
    pairs = []
    for j in range(0, len(x), 512):
        k = o.images(x[j : j + 512].reshape(-1, 96))[0]
        pairs.append(k.view(np.uint8).reshape(-1, 2, 48, 96).transpose(0, 2, 1, 3))
    return torch.from_numpy(np.concatenate(pairs)).cuda(), torch.from_numpy(
        costs
    ).cuda()


def loss(value, logits, distance, actions, masks, costs):
    """Walk lengths are prediction targets. Only exact examples use the set loss."""
    n, m = len(distance), len(masks)
    end = n + m
    dist = F.smooth_l1_loss(value[:n], distance.float(), beta=1.5)
    move = F.cross_entropy(logits[:n], actions)
    valid = (masks[:, None] >> torch.arange(27, device=value.device)) & 1
    z = logits[n:end]
    optimal = (
        z.logsumexp(1) - z.masked_fill(valid == 0, -torch.inf).logsumexp(1)
    ).mean()
    pair = value[end:].view(-1, 2)
    ranking = F.softplus(pair[:, 0] - pair[:, 1]).mean()
    upper = (pair - costs.float()).relu().mean()
    return dist + 0.38 * move + 0.1 * optimal + 0.08 * ranking + 0.025 * upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=12288)
    parser.add_argument("--seconds", type=int, default=690)
    parser.add_argument("--seed", type=int, default=542047)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--out", type=Path, default=Path("flex.npz"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    args = parser.parse_args()
    cube = Cube(args.geometry)
    if args.build:
        print(preferences(cube, args.build, args.out))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    begin = time.monotonic()

    def report(**data):
        print(
            json.dumps(
                {"elapsed": round(time.monotonic() - begin, 3), **data}, allow_nan=False
            ),
            flush=True,
        )

    torch.manual_seed(args.seed)
    net = Net.load(Path("wide.npz"), "cuda", cube)
    report(
        device=torch.cuda.get_device_name(),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    sx, sy, sz = exact(cube, Path("orbits5.npz"))
    px, pc = preference_images(cube, Path("prefs.npz"))
    report(exact=len(sx), pairs=len(px), images=px.shape[1])
    # Generate outer turns in the same DBL-fixed frame as general walks.
    outer = Walks(cube, "cuda", outer_only=True)
    outer.perm = torch.tensor(cube.perm[:18], device="cuda", dtype=torch.long)
    general = Walks(cube, "cuda", varied=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00015, fused=True, weight_decay=0.01)

    def draw(batch, offset):
        x, d, m = outer.draw(batch, 18, args.seed + offset)
        ids = d >= 6
        return x[ids], d[ids], m[ids]

    validation = draw(4096, 2200000)

    @torch.no_grad()
    def evaluate(step):
        net.eval()
        x, d, m = validation
        with torch.autocast("cuda", dtype=torch.bfloat16):
            parts = [net(x[j : j + 8192]) for j in range(0, len(d), 8192)]
        v, p = (torch.cat(q) for q in zip(*parts))
        neg = v[d >= 16]
        pos = v[(d >= 9) & (d <= 11)]
        report(
            step=step,
            walk_mae=float((v - d).abs().mean()),
            action=float((p.argmax(1) == m).float().mean()),
            recall=float((pos < torch.quantile(neg, 0.01)).float().mean()),
        )
        net.train()

    evaluate(0)
    chunk = 48
    last = 0
    batch = 8192
    ne = 1024
    npair = 384
    ng = 1280
    no = batch - ne - 2 * npair - ng
    example_order = torch.randperm(len(sx), device="cuda")
    exact_offsets = torch.arange(ne, device="cuda")
    for start in range(0, args.steps, chunk):
        gamma = (start + 1) / args.steps
        opt.param_groups[0]["lr"] = (
            0.000018 + 0.00016 * (1 + math.cos(math.pi * gamma)) / 2
        )
        xx, dd, mm = draw((no * chunk + 12) // 13, start)
        ix = torch.randperm(len(xx), device="cuda")[: no * chunk].reshape(chunk, no)
        gx, gd, gm = general.draw(
            (ng * chunk + 23) // 24, 24, args.seed + 1100000 + start
        )
        ig = torch.randperm(len(gx), device="cuda")[: ng * chunk].reshape(chunk, ng)
        for j in range(min(chunk, args.steps - start)):
            e = example_order[(exact_offsets + (start + j) * ne) % len(sx)]
            p = torch.randint(len(px), (npair,), device="cuda")
            h = torch.randint(px.shape[1], (npair,), device="cuda")
            x = torch.cat([xx[ix[j]], gx[ig[j]], sx[e], px[p, h].reshape(-1, 96)])
            d = torch.cat([dd[ix[j]], gd[ig[j]]])
            m = torch.cat([mm[ix[j]], gm[ig[j]]])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value, logits = net(x)
                total = loss(
                    value, logits, d, m, sy[e], pc[p]
                ) + 0.13 * F.smooth_l1_loss(value[len(d) : len(d) + ne], sz[e].float())
            total.backward()
            opt.step()
            last = start + j + 1
        if not math.isfinite(float(total.detach())):
            raise FloatingPointError("training loss")
        if last % 768 == 0 or last == chunk:
            report(step=last, loss=float(total.detach()), examples=last * batch)
        if last % 3072 == 0:
            evaluate(last)
            net.export(args.out)
        if time.monotonic() - begin >= args.seconds:
            break
    if last % 3072:
        evaluate(last)
        net.export(args.out)
    report(done=True, steps=last, examples=last * batch)


if __name__ == "__main__":
    main()
