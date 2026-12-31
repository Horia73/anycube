"""Two separated edits to early turns with exact centre-axis and wing-sign joins."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from n_front import colour_choices, same_axes
from n_model import ACTIONS, SIGN
from six_rewrite import build, decode
from six_waves import waves


def edits(g, seq):
    """Replace or delete one or two turns, retaining the staged axes.

    At endpoint X, replacing M by A changes X to X[p], with p the
    gather permutation S^-1 M^-1 A S for the old suffix S. For i<j,
    X[p_i][p_j] has the target axes iff axes[p_i] == axes[p_j^-1].
    The two wing-sign deltas must also agree. Use full vectors as keys.
    """
    if g.n != 6:
        raise ValueError("use a 6x6")
    sites = g.grid[:, 1:-1, 1:-1].ravel()
    take = np.searchsorted(sites, g.perm[:, sites])
    if not np.array_equal(sites[take], g.perm[:, sites]):
        raise ValueError("centre orbit not closed")
    turns = np.vstack([take, np.arange(len(sites))])
    axes = g.home[sites] % 3
    signs = np.r_[SIGN, 0]
    suffix = np.arange(len(sites))
    right: dict[tuple[int, bytes], list[tuple[int, int]]] = defaultdict(list)
    for i in reversed(range(len(seq))):
        old = seq[i]
        after = turns[old, suffix]
        perm = after.argsort()[turns[:, suffix]]
        forward = axes[perm]
        back = np.empty_like(forward)
        np.put_along_axis(back, perm, np.broadcast_to(axes, perm.shape), axis=1)
        changes = signs ^ signs[old]
        for move in range(55):
            if move == old:
                continue
            key = (changes[move], forward[move].tobytes())
            if not changes[move] and np.array_equal(forward[move], axes):
                yield ((i, move),)
            for later in right.get(key, ()):
                yield ((i, move), later)
        for move in range(55):
            if move != old:
                right[(changes[move], back[move].tobytes())].append((i, move))
        suffix = after


def apply_edit(g, seq, edit):
    changed = seq.copy()
    for pos, m in edit:
        changed[pos] = m
    word = g.simplify(g.word(changed[changed != 54]))
    return np.array([g.names.index(token) for token in word.split()], np.int64)


def variants(g, root, seq):
    """Replay survivors and reject duplicate physical positions."""
    seen = set()
    for edit in edits(g, seq):
        child = apply_edit(g, seq, edit)
        if child.tobytes() in seen:
            continue
        seen.add(child.tobytes())
        x = g.apply(g.word(child), root)
        yield x, child


def anchors(g, row, extent=0):
    sites = g.grid[:, 1:-1, 1:-1].ravel()
    target = g.home[sites] % 3
    paths: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
    starts = []
    edited = set()
    for word in dict.fromkeys([row["word"], *row.get("other", [])]):
        root, seq = decode(g, dict(row, word=word, moves=len(word.split())))
        cut = int(np.flatnonzero(~np.isin(seq, ACTIONS["q"])).max(initial=-1)) + 1
        stop = int(np.flatnonzero(seq >= 36).max(initial=-1)) + 1
        if cut > stop:
            continue
        start = seq[:cut]
        x = g.apply(g.word(start), root)
        if not np.array_equal(x[sites] % 3, target) or g.sign(x, 1) or g.sign(x, 2):
            raise ValueError("invalid U entry")
        starts.append((root, start))
        for i in range(cut, stop + 1):
            paths.setdefault(x.tobytes(), (x, seq[:i]))
            if i < stop:
                x = x[g.perm[seq[i]]]
    if not starts:
        raise ValueError("no compatible trajectory")
    minimum = min(len(a) for _, a in starts)
    original = len(paths)
    for root, start in starts:
        if len(start) > minimum + extent or start.tobytes() in edited:
            continue
        edited.add(start.tobytes())
        for x, path in variants(g, root, start):
            key = x.tobytes()
            if key not in paths or len(path) < len(paths[key][1]):
                paths[key] = (x, path)
    order = sorted(paths.values(), key=lambda z: len(z[1]))
    full = np.stack([x for x, _ in order])
    if not (full[:, sites] % 3 == target).all():
        raise ValueError("spliced centres failed replay")
    cost = np.array([len(p) for _, p in order])
    history = np.full((len(order), int(cost.max()) + 10), 54, np.uint8)
    for i, (_, path) in enumerate(order):
        history[i, : len(path)] = path
    return (
        full,
        history,
        cost,
        {
            "original": original,
            "available": len(order),
            "early": minimum,
            "shortest": int(cost.min()),
            "prefixes": len(edited),
        },
    )


@torch.inference_mode()
def solve(engine, row, width, keep, extent=1):
    if not 1 <= keep <= min(width, 65535) or not -1 <= extent <= 10:
        raise ValueError("check beam and extent")
    tic = time.monotonic()
    g = engine.g
    x, _ = decode(g, row)
    full, paths, cost, details = anchors(g, row, extent)
    r = {k: row[k] for k in ("case", "facelets")}
    r.update(
        width=width,
        keep=keep,
        extent=extent,
        evals=0,
        orbits={},
        anchors=details,
        word=None,
        moves=None,
    )
    front = engine.front
    dev = engine.device
    source = colour_choices(
        tuple(
            torch.tensor(a, device=dev)
            for a in (full, np.zeros_like(cost), paths, cost)
        ),
        same_axes(front.colors),
    )
    out = waves(front, source, "t", width, min(keep, 2048), 5, 40, r)
    if out is not None:
        states, _, trace, price = out
        engine.reduce((states, trace[:, :-1].long(), price), 1, width, keep, r)
    if r["word"] is not None:
        word = g.simplify(r["word"])
        g.verify(x, word)
        r.update(word=word, moves=len(word.split()))
    r["candidate"] = r["moves"]
    if r["word"] is None or r["moves"] >= row["moves"]:
        r.update(word=row["word"], moves=row["moves"])
    r.update(
        baseline=row["moves"],
        gain=row["moves"] - r["moves"],
        seconds=time.monotonic() - tic,
    )
    decode(g, r)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--keep", type=int, default=4096)
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--extent",
        type=int,
        default=1,
        help="edit prefixes up to this many turns beyond the shortest start, or -1 to replay unchanged starts",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    engine = build(args.folder, args.device, "c")

    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    with args.out.open("x") as stream:
        for row in data[: args.count]:
            r = solve(engine, row, args.width, args.keep, args.extent)
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            print(
                r["case"],
                r["candidate"],
                r["gain"],
                r.get("anchors"),
                r.get("t"),
                r["seconds"],
                flush=True,
            )


if __name__ == "__main__":
    main()
