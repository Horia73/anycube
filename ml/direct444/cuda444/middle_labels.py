"""Certify short middle reductions by joining full, collision-preserving G2 layers."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cupy as cp
import numpy as np
from cube import Cube
from middle_teacher import (
    B,
    U,
    coordinates,
    load,
    reduced,
    replay,
    transformations,
    verify,
)

from cuda444.stage import run, sync


def first_last(rows):
    lengths = (rows < 27).sum(1)
    return rows[:, 0].copy(), rows[np.arange(len(rows)), lengths - 1]


class Index:
    def __init__(self, cube, deep=False):
        self.width = 4 if deep else 3
        self.reverse = self.width + 4
        power = 30 if deep else 27
        self.cube = cube
        self.module = cp.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", f"-DPOWER={power}"),
        )
        weights = np.random.default_rng(411081).integers(
            1, 2**64 - 1, (24, 24), dtype=np.uint64
        )
        self.rnd = cp.asarray(np.triu(weights) + np.triu(weights, 1).T)
        self.front, self.offsets, transform = transformations(cube, self.width)
        self.left, _, long = transformations(cube, 4)
        _, llast = first_last(self.left)
        first, last = first_last(self.front)
        use = ((last >= 18) & (last < 27)) | (last == 27)
        self.right = self.front[use]
        full = np.where(self.right[:, -1] == 27, 27, self.right[:, 0]).astype(B)
        n = len(self.left) * len(self.right)
        self.heads = cp.full(1 << power, 0xFFFFFFFF, cp.uint32)
        self.nodes = cp.empty((n, 2), cp.uint32)
        counts = cp.zeros(4096, cp.uint32)
        run(
            self.module,
            "suffix",
            n,
            len(self.left),
            len(self.right),
            cp.asarray(long),
            cp.asarray(transform[use]),
            cp.asarray(llast),
            cp.asarray(full),
            self.rnd,
            self.heads,
            self.nodes,
            counts,
        )
        self.entries = int(counts.sum())
        if self.entries != (1_053_628_813 if deep else 66_052_237):
            raise RuntimeError(f"suffix coverage mismatch {self.entries}")
        self.first = cp.asarray(first)
        self.last = cp.asarray(last)
        inverse = np.argsort(transform.reshape(-1, 2, 24), axis=2).astype(B)
        self.inv = cp.asarray(inverse)
        self.tab = cp.empty((len(self.front), 768), U)
        run(self.module, "masks", self.tab.size, len(self.front), self.inv, self.tab)
        self.hits = cp.empty((1 << 20, 4), U)
        self.count = cp.empty(1, cp.uint64)
        sync()

    def decode(self, roots, hits):
        i, l, r, id_ = hits.astype(np.int64).T
        a = self.left[id_ % len(self.left)]
        b = self.right[id_ // len(self.left)]
        paths = np.column_stack([self.front[l], self.front[r], a, b])
        paths[paths == 27] = 36
        ok = reduced(self.cube, replay(self.cube, roots[i], paths))
        return i[ok], paths[ok]

    def query(self, roots, extra):
        if not 0 <= extra <= 2 * self.width:
            raise ValueError("unsupported radius")
        left = max(0, extra - self.width)
        right = extra - left
        l0, r0 = int(self.offsets[left]), int(self.offsets[right])
        nl, nr = int(self.offsets[left + 1]) - l0, int(self.offsets[right + 1]) - r0
        pairs, msk = coordinates(self.cube, roots)
        pairs, msk = cp.asarray(pairs), cp.asarray(msk)
        chunk = min(nl, (1 << 29) // nr)
        batch = (1 << 29) // (chunk * nr)
        found: dict[int, list[int]] = {}
        proposed = 0
        # A four-by-four join exceeds 32 bits. Tile the first factor
        # and the batch so every kernel indexes at most 2**29 candidates.
        for offset in range(0, nl, chunk):
            length = min(chunk, nl - offset)
            for start in range(0, len(roots), batch):
                n = min(len(roots) - start, batch)
                self.count.fill(0)
                run(
                    self.module,
                    "search",
                    n * length * nr,
                    n,
                    length,
                    nr,
                    l0 + offset,
                    r0,
                    self.last,
                    self.first,
                    self.inv,
                    self.tab,
                    self.rnd,
                    pairs[start:],
                    msk[start:],
                    self.heads,
                    self.nodes,
                    self.count,
                    len(self.hits),
                    self.hits,
                )
                count = int(self.count[0])
                if count > len(self.hits):
                    raise OverflowError("unverified match overflow")
                if not count:
                    continue
                proposed += count
                ids, paths = self.decode(
                    roots[start : start + n], self.hits[:count].get()
                )
                for j, p in zip(ids, paths):
                    key = int(j) + start
                    w = p[p != 36].tolist()
                    if key not in found or (len(w), w) < (len(found[key]), found[key]):
                        found[key] = w
        return found, proposed


def label(index, roots, upper, radius):
    # A verified path of length L needs only an exhaustive search
    # through L-1 to prove minimality in this move set.
    answers = list(upper)
    proved = np.zeros(len(roots), bool)
    stats = []
    for depth in range(index.reverse, radius + 1):
        start = sync()
        pending = np.flatnonzero(~proved)
        if not len(pending):
            break
        found, hits = index.query(roots[pending], depth - index.reverse)
        for k, w in found.items():
            i = pending[k]
            if len(w) > depth or (depth > index.reverse and len(w) < depth):
                raise RuntimeError("contradictory depth")
            if len(w) < len(answers[i]):
                answers[i] = w
        for i in pending:
            if (
                len(answers[i]) <= depth
                and depth == index.reverse
                and np.searchsorted(pending, i) not in found
            ):
                raise RuntimeError("missing known reduction")
            if len(answers[i]) <= depth + 1:
                proved[i] = True
        elapsed = sync() - start
        row = {
            "depth": depth,
            "cases": len(pending),
            "candidates": hits,
            "hit": len(found),
            "exact": int(proved.sum()),
            "seconds": elapsed,
        }
        stats.append(row)
        print(json.dumps(row), flush=True)
    return answers, proved, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("train.tsv"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--radius", type=int, default=13, choices=range(7, 17))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--stats", type=Path, default=Path("timing.json"))
    args = parser.parse_args()
    start = time.perf_counter()
    cube = Cube(args.geometry)
    roots, q, upper = load(cube, args.source)
    read = time.perf_counter()
    tab = Index(cube, deep=args.radius > 13)
    ready = sync()
    print("index", tab.entries, ready - read, flush=True)
    words, proved, stats = label(tab, roots, upper, args.radius)
    decoded = [" ".join(cube.names[m] for m in word) for word in words]
    verify(cube, roots, decoded)
    checked = sync()
    with args.out.open("w") as f:
        for i, word in enumerate(decoded):
            n = len(words[i])
            print(
                json.dumps(
                    {
                        "case": i + 1,
                        "q": int(q[i]),
                        "root": hashlib.sha256(roots[i].tobytes()).hexdigest(),
                        "before": len(upper[i]),
                        "moves": n,
                        "word": word,
                        "optimal": bool(proved[i]),
                        "lower": n if proved[i] else args.radius + 1,
                    }
                ),
                file=f,
            )
    end = sync()
    report = {
        "source": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "geometry": hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "radius": args.radius,
        "indexed": tab.entries,
        "total": len(words),
        "optimal": int(proved.sum()),
        "distribution": dict(Counter(map(len, words))),
        "saved": sum(map(len, upper)) - sum(map(len, words)),
        "read_s": read - start,
        "setup_s": ready - read,
        "warm_s": checked - ready,
        "total_s": end - start,
        "layers": stats,
    }
    args.stats.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
