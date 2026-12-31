"""Reuse paid prefixes across solutions at every remaining reduction stage."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME
from five_flex import make_search
from five_solve import load_solver
from five_stages import H
from n_geometry import Geometry
from nx_relay import configure, together
from six_joint_finish import restore
from six_meet import Meet


def seeds(g, five, root, words):
    """Offer the first H-compatible cut of each distinct physical trajectory.

    Include each later paid position. A final pure outer suffix never enters
    this pool. A solved prefix cannot be selected as its own improvement.
    """
    seen = set()
    for word in words:
        g.verify(root, word)
        seq = np.array([g.names.index(token) for token in word.split()], np.int64)
        start = int(np.flatnonzero(~np.isin(seq, H)).max(initial=-1)) + 1
        end = int(np.flatnonzero(seq >= 18).max(initial=-1)) + 1
        if start >= end:
            continue
        palette = g.apply(word, root)[:: g.n**2].argsort()
        x = palette[g.apply(g.word(seq[:start]), root)].astype(np.uint8)
        if g.n == 6:
            x = x[g.project(1)]
        if not (
            np.array_equal(x[CENTRES] % 3, HOME[CENTRES] % 3)
            and np.array_equal(five.apply(five.word(seq[start:]), x), HOME)
        ):
            raise ValueError("incompatible projected path")
        for i in range(start, end):
            key = (i, x.tobytes())
            if key not in seen:
                yield x, seq[:i], i == start
                seen.add(key)
            x = x[five.perm[seq[i]]]


def load(folder, device):
    base = load_solver(folder, device, radius=2)
    s = make_search(folder, base, "split")
    engine = Meet(configure(s, keys="sp"), 6, radius=7 if device == "cuda" else 3)
    return engine


def sources(engine, starts):
    """Log the original prefix & frame as two metadata bytes after 64 moves."""
    dev = engine.idx.device
    x = torch.tensor(np.stack([v[0] for v in starts]), device=dev)
    first = torch.tensor([v[2] for v in starts], device=dev)
    cost = torch.tensor([len(v[1]) for v in starts], device=dev)
    base = int(cost.min())
    ids = torch.arange(len(x), device=dev).repeat_interleave(len(engine.frames))
    f = engine.frames.repeat(len(x))
    count = len(ids)
    if count > 65535 or int(cost.max()) - base >= 64:
        raise ValueError("too many starting states or too wide a depth range")
    paths = torch.full((count, 66), 36, device=dev, dtype=torch.uint8)
    paths[:, -2] = (ids // 256).byte()
    paths[:, -1] = ids.byte()
    # Store only one copy of each actual prefix, independent of orientation.
    x, paths = engine.reframe(x[ids], paths, f)
    paths = torch.cat((paths, f[:, None].byte()), 1)
    signs = torch.zeros_like(ids)
    available = engine.models["s"].done(x, signs)
    belt = available & engine.models["p"].done(x, signs)
    costs = cost[ids] - base
    incoming = {}
    for key, mask in zip("spe", (~available, available & ~belt, belt), strict=True):
        # C/S can exploit all six frames. Suppress very late, inapplicable restarts.
        mask = mask & (first[ids] | (costs < {"s": 12, "p": 26, "e": 40}[key]))
        use = mask.nonzero().flatten()
        if len(use):
            incoming[key] = tuple(t[use] for t in (x, signs, paths, costs))
    return incoming, base


@torch.inference_mode()
def solve(engine, row, width, keep):
    if not 1 <= keep <= min(width, 65535):
        raise ValueError("invalid beam size")
    tic = time.monotonic()
    root = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
    if root.shape not in ((150,), (216,)):
        raise ValueError("use a 5x5 or a 6x6")
    g = Geometry(5 if len(root) == 150 else 6)
    if row["moves"] != len(row["word"].split()):
        raise ValueError("inconsistent baseline length")
    starts = list(seeds(g, engine.idx.cube, root, [row["word"], *row.get("other", [])]))
    r = {
        **row,
        "evals": 0,
        "anchors": len(starts),
        "width": width,
        "keep": keep,
        "baseline": row["moves"],
        "candidate": None,
    }
    r.pop("other", None)
    current = None
    if starts:
        incoming, base = sources(engine, starts)
        r["admitted"] = {k: len(v[0]) for k, v in incoming.items()}
        for key in "spe":
            if key in incoming:
                current = together(current, incoming[key])
            if current is None:
                continue
            current = engine.transition(current, key, width, keep, 5, 32, r, 0.9)
    if current is not None:
        x, _, paths, cost = current
        ids = 256 * paths[:, -3].long() + paths[:, -2].long()
        x, paths = engine.reframe(x, paths[:, :64], paths[:, -1].long(), undo=True)
        origin = torch.arange(len(x), device=x.device)[:, None]
        hit = engine.idx.solve(
            engine.final,
            x,
            width,
            42,
            "plain",
            initial=(x, origin, cost + base),
            price=0.9,
            refine=True,
        )
        r["evals"] += hit["evals"]
        if hit["word"] is not None:
            pos = hit["origin"]
            _, prefix, _ = starts[int(ids[pos])]
            reduction = [m for m in paths[pos].tolist() if m != 36]
            tail = engine.idx.cube.moves(hit["word"])
            if len(prefix) + len(reduction) + len(tail) != hit["moves"]:
                raise ValueError("inconsistent recovered cost")
            word = restore(g, prefix, np.arange(6), reduction + tail)
            g.verify(root, word)
            r.update(candidate=len(word.split()), via=len(prefix), tail=len(tail))
            if r["candidate"] < row["moves"]:
                r.update(word=word, moves=r["candidate"])
    g.verify(root, r["word"])
    r.update(gain=row["moves"] - r["moves"], seconds=time.monotonic() - tic)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--keep", type=int, default=4096)
    parser.add_argument("--count", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    engine = load(args.folder, args.device)
    print("entries", len(engine.table.keys), flush=True)
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    with args.out.open("x") as stream:
        for row in data[: args.count]:
            r = solve(engine, row, args.width, args.keep)
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            print(
                r["case"],
                r["candidate"],
                r["gain"],
                r.get("meet"),
                r["seconds"],
                flush=True,
            )


if __name__ == "__main__":
    main()
