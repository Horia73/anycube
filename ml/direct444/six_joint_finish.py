"""Cross the equatorial boundary on a five-layer projection.

Before committing four edge triples to an equator, search the full G alphabet
with a reverse table whose keys ignore all 3x3 labels. Multiple solutions of
the same physical cube supply independent cut positions at their paid depths.
No scramble history is read. Every recovered path is replayed on the full cube.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME, INVERSE, LEGAL
from five_join import Joined
from five_solve import load_solver
from five_stages import IDS, MID, READ, WINGS5, G
from n_geometry import Geometry
from nx_relay import configure
from six_equator import FramedRelay
from six_meet import Meet, Table
from six_replay import cuts


class AllEdges(Table):
    """Both wing permutations, relative to all twelve middle slots."""

    actions = G
    half_size = 12
    bits_per_move = 5

    def __init__(self, cube, device, radius=6, branches=4):
        if not 1 <= radius <= 6 or not 1 <= branches <= 8:
            raise ValueError("use radius 1..6 and branches 1..8")
        self.device, self.radius, self.branches = device, radius, branches
        turns = cube.perm[G]
        centers = np.searchsorted(CENTRES, turns[:, CENTRES])
        slots = np.concatenate((WINGS5, MID))
        a, b = HOME[turns[:, slots]].transpose(2, 0, 1)
        low, high, mid = np.split(IDS[6 * a + b].astype(np.int64), 3, 1)
        if not all(
            (np.sort(p, axis=1) == np.arange(12)).all() for p in (low, high - 12, mid)
        ) or not np.array_equal(
            HOME[CENTRES[centers]] % 3,
            np.broadcast_to(HOME[CENTRES] % 3, centers.shape),
        ):
            raise ValueError("G must preserve the split and centre axes")

        def tensor(a):
            return torch.as_tensor(a, device=device)

        self.take = tensor(np.c_[centers, 48 + low, 48 + high])
        self.rename = tensor(mid.argsort(1).astype(np.uint8))
        self.legal = tensor(LEGAL[np.ix_(G, G)])
        self.undo = tensor(np.r_[36, INVERSE[G]])
        self.read = tensor(READ)
        self.bits = tensor(CENTRES)
        self.ids = tensor(IDS)
        # Index only. Meet.exits replays and checks each reduction before use.
        self.weights = tensor(
            np.random.default_rng(81971).integers(1, 2**63 - 1, size=72, dtype=np.int64)
        )
        self.keys, self.codes = self.build()

    def pack(self, states):
        return (states * self.weights).sum(1)

    def coordinates(self, x):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        labels = (self.ids[(6 * a + b).long()] % 12).long()
        slots = labels[:, 24:].argsort(1)
        pairs = slots.gather(1, labels[:, :24]).byte()
        return self.pack(torch.cat((x.index_select(1, self.bits) < 3, pairs), 1))


class OpenEnd(Meet):
    """No required intermediate equator or mandated switch from G to E."""

    def __init__(self, relay, net, radius=6):
        # Reuse the cost-layered expansion, changing the entire move alphabet.
        FramedRelay.__init__(self, relay.idx, {**relay.models, "e": net}, relay.final)
        self.base = relay
        self.metadata = 1
        self.choices = torch.tensor(G, device=self.idx.device)
        self.legal = self.allowed["p"][:, self.choices]
        self.table = AllEdges(self.idx.cube, self.idx.device, radius)
        self.sizes = torch.tensor(
            [32**i for i in range(radius)], device=self.idx.device, dtype=torch.int32
        )


def prepare(g, root, word, extra):
    """Read the paid prefix in its own orientation. Check the real projection."""
    g.verify(root, word)
    seq = np.array([g.names.index(token) for token in word.split()], np.int64)
    t = int(np.flatnonzero(seq >= 36).max(initial=-1)) + 1
    small = Geometry(5) if g.n == 6 else g
    f, rotated, stops = cuts(small, seq[t:])
    _, start, gate, end = stops.tolist()
    if start >= end:
        return
    palette = g.apply(word, root)[:: g.n**2].argsort()
    x = palette[g.apply(g.word(seq[: t + start]), root)].astype(np.uint8)
    if g.n == 6:
        x = x[g.project(1)]
    x = small.colors[f].argsort()[x[small.frames[f]]].astype(np.uint8)
    if not np.array_equal(small.apply(small.word(rotated[start:]), x), small.home):
        raise ValueError("projection disagrees with suffix")
    # Keep blind anchoring independent of the final 3x3 word.
    for i in range(start, min(end, gate + extra + 1)):
        yield x, seq[: t + i], small.colors[f]
        x = x[small.perm[rotated[i]]]


def restore(g, prefix, colors, result):
    seq = np.array(result, dtype=np.int64)
    seq = 18 * (seq // 18) + 3 * colors[seq // 3 % 6] + seq % 3
    return g.simplify(g.word(np.r_[prefix, seq]))


def load(folder, device, radius):
    base = load_solver(folder, device, radius=2)
    with np.load(folder / "joint.npz", allow_pickle=False) as archive:
        net = Joined.load(base.idx.cube, "g", archive).to(device)
    if device == "cuda":
        net.bfloat16()
    return OpenEnd(configure(base, keys=""), net, radius)


@torch.inference_mode()
def solve(engine, row, width, keep, extra=2):
    if not 1 <= keep <= width or not 0 <= extra <= 24:
        raise ValueError("check width, keep and extra anchor depth")
    tic = time.monotonic()
    root = np.array(["URFDLB".index(v) for v in row["facelets"]], np.uint8)
    if root.shape not in ((150,), (216,)):
        raise ValueError("use a 5x5 or a 6x6")
    g = Geometry(5 if len(root) == 150 else 6)
    words = list(dict.fromkeys([row["word"], *row.get("other", [])]))
    if len(words[0].split()) != row["moves"]:
        raise ValueError("inconsistent baseline length")
    starts = [item for word in words for item in prepare(g, root, word, extra)]
    dev = engine.idx.device
    report = {
        **row,
        "evals": 0,
        "anchors": len(starts),
        "width": width,
        "keep": keep,
        "extra": extra,
        "baseline": row["moves"],
        "candidate": None,
    }
    report.pop("other", None)
    if starts:
        paid = torch.tensor([len(t[1]) for t in starts], device=dev)
        cost = paid - paid.min()
        paths = torch.full(
            (len(starts), int(cost.max()) + 36), 36, dtype=torch.uint8, device=dev
        )
        if len(starts) > 256:
            raise ValueError("too many entry states")
        paths[:, -1] = torch.arange(len(starts), device=dev).byte()
        source = (
            torch.tensor(np.stack([t[0] for t in starts]), device=dev),
            torch.zeros_like(paid),
            paths,
            cost,
        )
        report["first"] = int(paid.min())
        pool = engine.endgame(source, width, keep, 5, 34, report)
        if pool is not None:
            y, _, trace, lengths = pool
            origin = torch.arange(len(y), device=dev)[:, None]
            hit = engine.idx.solve(
                engine.final,
                y,
                width,
                42,
                "plain",
                initial=(y, origin, lengths + paid.min()),
                price=0.9,
                refine=True,
            )
            report["evals"] += hit["evals"]
            if hit["word"] is not None:
                pos = hit["origin"]
                log = trace[pos].tolist()
                _, prefix, colors = starts[log[-1]]
                reduction = [m for m in log[:-1] if m != 36]
                tail = engine.idx.cube.moves(hit["word"])
                if len(prefix) + len(reduction) + len(tail) != hit["moves"]:
                    raise ValueError("inconsistent aggregate cost")
                word = restore(g, prefix, colors, reduction + tail)
                g.verify(root, word)
                report.update(
                    candidate=len(word.split()), via=len(prefix), tail=len(tail)
                )
                if report["candidate"] < row["moves"]:
                    report.update(word=word, moves=report["candidate"])
    g.verify(root, report["word"])
    report.update(gain=row["moves"] - report["moves"], seconds=time.monotonic() - tic)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--keep", type=int, default=4096)
    parser.add_argument("--radius", type=int, default=6)
    parser.add_argument("--count", type=int)
    parser.add_argument("--extra", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    engine = load(args.folder, args.device, args.radius)
    print("entries", len(engine.table.keys), flush=True)
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    with args.out.open("x") as stream:
        for row in data[: args.count]:
            r = solve(engine, row, args.width, args.keep, args.extra)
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
