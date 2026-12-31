"""Reassign widths inside a verified six-layer solution and search new continuations.

The inner 4x4 projection consists of layers 0,2,3,5 on all axes. Outer and
two-wide turns agree there. Their widths are free variables up to the final
three-wide turn, subject to physical oblique agreement and the next model's
entry conditions. D may disturb a staged axis again, including outer parity.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from five_flex import make_search
from five_solve import load_solver
from n_front import Front, colour_choices, same_axes
from n_geometry import Geometry
from n_model import layout
from n_relax import configure as install
from n_solve import Orbits
from nx_relay import configure
from six_self import configure as adapt
from six_waves import waves


def decode(g, row):
    x = np.array(["URFDLB".index(v) for v in row["facelets"]], dtype=np.uint8)
    word = row["word"]
    if x.shape != (216,) or len(word.split()) != row["moves"]:
        raise ValueError("invalid root size or move count")
    g.verify(x, word)
    solved = g.apply(word, x)
    return solved[::36].argsort().astype(np.uint8)[x], np.array(
        [g.names.index(token) for token in word.split()], dtype=np.int64
    )


def panel(folder):
    g = Geometry(6)
    rows: dict[int, dict] = {}
    for filename in ("self.tsv", "late-turns.tsv"):
        seen = set()
        with (folder / filename).open() as stream:
            for r in csv.DictReader(stream, delimiter="\t"):
                original = r.get("group") == "orig6"
                if not original and not (
                    r.get("n") == "6"
                    and r.get("method") == "relay-adapt"
                    and r.get("panel") == "self"
                ):
                    continue
                i = int(r["case"]) - int(original)
                item: dict = {
                    "case": i,
                    "facelets": r["facelets"],
                    "word": r["word"],
                    "moves": int(r["moves"]),
                }
                decode(g, item)
                if i in seen or (i in rows and item["facelets"] != rows[i]["facelets"]):
                    raise ValueError("duplicate or misaligned incumbent")
                seen.add(i)
                if i not in rows or rows[i]["moves"] > item["moves"]:
                    rows[i] = item
        if seen != set(range(32)):
            raise ValueError("expected the 32 common 6x6 cases")
    return [rows[k] for k in sorted(rows)]


def inner_sites(g):
    layers = [0, 2, 3, 5]
    return g.grid[:, layers][:, :, layers].ravel()


def alternate(words, sites, indices):
    """Turn k's mask bit into a width change without changing the amount."""
    n = len(indices)
    out = words.expand(n, -1).clone()
    bit = (indices[:, None] >> torch.arange(len(sites), device=words.device)) & 1
    old = words[sites]
    out[:, sites] = (old + 18 * bit) % 36
    return out


class Lifts:
    def __init__(self, g, device):
        if g.n != 6:
            raise ValueError("expected six layers")
        self.g, self.device = g, device
        self.core = inner_sites(g)
        if not np.array_equal(g.perm[:18, self.core], g.perm[18:36, self.core]):
            raise ValueError("incompatible projected widths")
        inner, strips, _ = layout(g)
        sites = np.setdiff1d(g.grid[:, 1:-1, 1:-1], inner)
        index = np.searchsorted(sites, g.perm[:, sites])
        if not np.array_equal(sites[index], g.perm[:, sites]):
            raise ValueError("width filter must be closed")
        self.sites = sites
        self.target = torch.tensor(g.home[sites] % 3, device=device)
        self.strips = torch.tensor(np.searchsorted(sites, strips), device=device)
        self.moves = torch.tensor(index, device=device)

    def valid(self, x, seq, route, sign):
        for turn in seq.T:
            x = x.gather(1, self.moves[turn])
        a, b = self.strips.T
        paired = (x.index_select(1, a) == x.index_select(1, b)).all(1)
        axes = x % 3
        if route in ("c", "t"):
            parity = ((seq >= 18) & (seq % 3 != 1)).sum(1) % 2
            ok = (axes == self.target).all(1) & (parity == sign)
            return ok if route == "t" else paired & ok
        pure = torch.zeros_like(paired)
        for k in range(3):
            pure |= ((axes == k) == (self.target == k)).all(1)
        return paired & pure

    def scan(self, root, prefix, route, bits, stats):
        # Width flips past the axis-staging phase are especially productive.
        # Include recent quarter turns to let D restore parity and axis work.
        half = np.flatnonzero((prefix < 36) & (prefix % 3 == 1))[::-1]
        quarter = np.flatnonzero((prefix < 36) & (prefix % 3 != 1))[::-1]
        n = min(
            len(quarter),
            max(bits - len(half), min(4, bits // 3) if route == "d" else 0),
        )
        take = np.r_[half[: bits - n], quarter[:n]]
        sites = torch.tensor(take, device=self.device)
        words = torch.tensor(prefix, device=self.device)
        x = torch.tensor(root[self.sites], device=self.device)
        sign = self.g.sign(root, 1)
        count = 1 << len(take)
        matches = []
        for start in range(0, count, 65536):
            ids = torch.arange(start, min(start + 65536, count), device=self.device)
            seq = alternate(words, sites, ids)
            ok = self.valid(x.expand(len(ids), -1), seq, route, sign)
            matches.append(seq[ok].byte())
        stats["tried"] = count
        paths = torch.cat(matches)
        stats["matched"] = len(paths)
        return paths

    def batch(self, root, prefix, route, bits, stats):
        paths = self.scan(root, prefix, route, bits, stats)
        # Exact physical replay also eliminates equivalent commuting changes.
        g = self.g
        old = g.apply(g.word(prefix), root)
        unique: dict[bytes, tuple[np.ndarray, list[int]]] = {}
        for moves in paths[:8192].cpu().numpy():
            word = g.simplify(g.word(moves))
            x = g.apply(word, root)
            if not np.array_equal(x[self.core], old[self.core]):
                raise ValueError("a width change disturbed the inner projection")
            seq = [g.names.index(m) for m in word.split()]
            key = x.tobytes()
            if key not in unique or len(seq) < len(unique[key][1]):
                unique[key] = x, seq
        ordered = sorted(unique.values(), key=lambda t: len(t[1]))[:2048]
        stats["lifts"] = len(ordered)
        if not ordered:
            return None
        stats["min_cut"] = len(ordered[0][1])
        words = np.full((len(ordered), len(prefix)), 54, dtype=np.int64)
        for i, (_, seq) in enumerate(ordered):
            words[i, : len(seq)] = seq
        return tuple(
            torch.tensor(a, device=self.device)
            for a in (np.stack([x for x, _ in ordered]), words, (words != 54).sum(1))
        )


def build(folder, device, route):
    if route not in ("c", "d"):
        raise ValueError("use c or d")
    g = Geometry(6)
    common = load_solver(folder, device, radius=2)
    bridge = make_search(folder, common, "joint") if route == "d" else None
    front = Front(g, common, folder / "model6.npz")
    install(folder, g, "joint", {"models": {}}, front)
    adapt(front, folder, "t")
    engine = configure(Orbits(g, common, front=front, bridge=bridge))
    engine.lifts = Lifts(g, device)
    return engine


def reopen(engine, x, seq, cut, rewind, bits, width, keep, stats):
    # Re-enter before the final deep moves. The paired obliques may be
    # disturbed here. Keep the actual prefix at each paid depth as an anchor.
    quarter = np.flatnonzero((seq[:cut] >= 18) & (seq[:cut] % 3 != 1))
    first = max(cut - rewind, int(quarter[-1]) + 1 if len(quarter) else 0)
    if first >= cut:
        return None
    local: dict = {}
    stats["reopen"] = local
    batch = engine.lifts.batch(x, seq[:first], "t", bits, local)
    if batch is None:
        return None
    full, words, cost = batch
    front = engine.front
    dev = full.device
    extra = 4
    anchor = []
    z = engine.g.apply(engine.g.word(seq[:first]), x)
    for m in seq[first:cut]:
        z = z[engine.g.perm[m]]
        anchor.append(z)
    full = torch.cat((full, torch.tensor(np.stack(anchor), device=dev)))
    cost = torch.cat((cost, torch.arange(first + 1, cut + 1, device=dev)))
    paths = torch.full((len(cost), cut + extra + 1), 54, dtype=torch.uint8, device=dev)
    paths[: len(words), :first] = words.byte()
    old = torch.tensor(seq[:cut], device=dev)
    paths[len(words) :, :cut] = torch.where(
        torch.arange(cut, device=dev)[None, :] < cost[len(words) :, None], old, 54
    ).byte()
    source = colour_choices(
        (full, torch.zeros_like(cost), paths, cost), same_axes(front.colors)
    )
    before = stats["evals"]
    out = waves(front, source, "t", width, min(keep, 2048), extra, rewind + 8, stats)
    local["evals"] = stats["evals"] - before
    if out is None:
        return None
    full, _, paths, cost = out
    local["exits"] = len(cost)
    return full, paths[:, :-1].long(), cost


def combine(a, b):
    if a is None:
        return b
    if b is None:
        return a
    cols = max(a[1].shape[1], b[1].shape[1])
    paths = torch.cat(
        [
            torch.nn.functional.pad(y[1], (0, cols - y[1].shape[1]), value=54)
            for y in (a, b)
        ]
    )
    cost = torch.cat((a[2], b[2]))
    take = cost.argsort(stable=True)[:2048]
    return torch.cat((a[0], b[0]))[take], paths[take], cost[take]


@torch.inference_mode()
def rewrite(engine, row, width, keep, bits=16, slack=0, rewind=11):
    if (
        not 1 <= keep <= min(width, 65535)
        or not 0 <= bits <= 22
        or not 0 <= slack <= 16
        or not 0 <= rewind <= 30
    ):
        raise ValueError("invalid beam size, width bits or added depth")
    g = engine.g
    route = "c" if engine.bridge is None else "d"
    x, seq = decode(g, row)
    deep = np.flatnonzero(seq >= 36)
    end = int(deep[-1]) + 1 if len(deep) else 0
    cut = min(len(seq), end + slack)
    info = {
        "case": row["case"],
        "route": route,
        "bits": bits,
        "slack": slack,
        "rewind": rewind,
        "width": width,
        "keep": keep,
        "cut": cut,
        "evals": 0,
        "orbits": {},
        "word": None,
        "moves": None,
    }
    start = time.monotonic()
    batch = engine.lifts.batch(x, seq[:cut], route, bits, info)
    if rewind:
        batch = combine(
            batch, reopen(engine, x, seq, end, rewind, bits, width, keep, info)
        )
    if batch is not None:
        engine.reduce(batch, 1, width, keep, info)
    else:
        info["failed"] = "entry"
    info["attempt"] = info["moves"]
    if info["word"] is not None:
        candidate = g.simplify(info["word"])
        g.verify(x, candidate)
        info.update(word=candidate, moves=len(candidate.split()))
    info["candidate"] = info["moves"]
    # A longer proposal can still supply an earlier entry to another phase.
    info["candidate_word"] = info["word"]
    if info["word"] is None or info["moves"] >= row["moves"]:
        info.update(word=row["word"], moves=row["moves"])
    info.update(
        seconds=time.monotonic() - start,
        baseline=row["moves"],
        gain=row["moves"] - info["moves"],
        facelets=row["facelets"],
    )
    decode(g, info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--data", type=Path, default=Path("rewrite6.jsonl"))
    parser.add_argument(
        "--prepare", type=Path, help="read both TSV files from this bench directory"
    )
    parser.add_argument("--out", type=Path, default=Path("new.jsonl"))
    parser.add_argument("--route", default="c", choices=("c", "d"))
    parser.add_argument("--bits", default=16, type=int)
    parser.add_argument("--width", default=131072, type=int)
    parser.add_argument("--keep", default=4096, type=int)
    parser.add_argument("--rewind", default=11, type=int)
    parser.add_argument("--slack", default=0, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--count", default=32, type=int)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.prepare:
        rows = panel(args.prepare)
        with args.data.open("x") as stream:
            stream.write("".join(json.dumps(r) + "\n" for r in rows))
        print(len(rows), sum(r["moves"] for r in rows) / len(rows))
        return
    if args.device == "cpu":
        torch.set_num_threads(1)
    engine = build(args.folder, args.device, args.route)
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    with args.out.open("x") as out:
        for row in data[args.start : args.start + args.count]:
            r = rewrite(
                engine, row, args.width, args.keep, args.bits, args.slack, args.rewind
            )
            print(json.dumps(r), file=out, flush=True)
            print(
                {
                    k: r.get(k)
                    for k in (
                        "case",
                        "cut",
                        "reopen",
                        "matched",
                        "lifts",
                        "min_cut",
                        "baseline",
                        "candidate",
                        "gain",
                        "failed",
                        "seconds",
                    )
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
