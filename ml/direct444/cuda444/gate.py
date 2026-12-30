"""Use the location network to select whole branches before pairing."""

from pathlib import Path

import cupy as cp
import numpy as np

from cuda444.cycles import signature
from cuda444.spatial import COARSE, CUTS, scores, shape_index
from cuda444.stage import U, run


class Gate:
    def __init__(self, twin, path):
        self.twin = twin
        self.reset(False)
        source = Path(__file__).with_name("twin.cu").read_text()
        source += "\n" + Path(__file__).with_name("spatial.cu").read_text()
        self.mod = cp.RawModule(code=source, options=("--std=c++17",))
        with np.load(path, allow_pickle=False) as data:
            shapes = {
                "code": ((85750,), np.uint32),
                "sites": ((48, 24), np.uint8),
                "pair": ((2137, 24, 24), np.int16),
                "bias": ((3, 2137, 77), np.int16),
                "limits": ((3, 256), np.int32),
            }
            self.host = {}
            for key, (shape, dtype) in shapes.items():
                a = data[key]
                if a.shape != shape or a.dtype != dtype:
                    raise ValueError(f"bad {key} shape or dtype")
                self.host[key] = np.ascontiguousarray(a)
        if self.host["sites"].max() >= 24 or self.host["code"].max() >= 2137 * 48:
            raise ValueError("invalid index in location model")
        if not np.array_equal(self.host["code"] // 48, twin.model[0].get()):
            raise ValueError("centre classes disagree")
        self.device = {k: cp.asarray(a) for k, a in self.host.items()}

    def reset(self, spatial):
        self.spatial = spatial
        self.counts = [[0, 0] for _ in range(3)]

    def __call__(self, ctx, level, cutoff):
        if not self.spatial:
            result = self.twin.select(ctx, level, cutoff)
        else:
            result = self.apply(ctx, level, cutoff)
        self.counts[level][0] += len(ctx[0])
        self.counts[level][1] += len(result[1])
        return result

    def apply(self, ctx, level, cutoff):
        if cutoff not in CUTS:
            raise ValueError("uncalibrated cutoff")
        t = self.twin
        pairs, centers = ctx
        q = cp.empty_like(pairs)
        c = cp.empty_like(centers)
        rows = cp.empty_like(centers)
        t.count.fill(0)
        data = self.device
        n = len(pairs)
        run(
            self.mod,
            "spatial",
            n,
            n,
            pairs,
            centers,
            *t.model,
            t.ranks[level],
            data["code"],
            data["sites"],
            data["bias"][level],
            data["pair"],
            data["limits"][level],
            cutoff,
            COARSE,
            t.count,
            rows,
            q,
            c,
        )
        size = int(t.count[0])
        return (q[:size], c[:size]), rows[:size]

    def check(self, state, groups):
        """Check short replay, learned selection, row alignment and bit packing."""
        r = self.twin
        sample = groups[15][:65536]
        if not len(sample):
            raise ValueError("empty preflight")
        _, _, ref = r.roots(state, sample, 15)
        actual = r.compact_staged(state, sample, 15)
        np.testing.assert_array_equal(ref[1].get(), actual[1].get())
        np.testing.assert_array_equal(ref[0][:, :24].get(), actual[0][:, :24].get())
        pairs, centers = actual[0][:, :24].get(), actual[1].get()
        perm = np.empty_like(pairs)
        perm[np.arange(len(perm))[:, None], pairs] = np.roll(pairs, 12, 1)
        seed, bins = shape_index()
        shape = bins[(signature(perm) * seed) >> 52]
        cls = self.host["code"][centers] // 48
        if shape.max() >= 77:
            raise ValueError("cycle decoding failed")
        for j in range(3):
            old = r.ranks[j].get()[77 * cls + shape]
            value = scores(self.host, centers, pairs, shape, j)
            for cut in CUTS:
                keep = (old < COARSE) & (value >= self.host["limits"][j, cut])
                (q, c), rows = self.apply(actual, j, cut)
                ids = rows.get()
                np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(keep))
                np.testing.assert_array_equal(pairs[ids], q[:, :24].get())
                np.testing.assert_array_equal(centers[ids], c.get())
        empty = self.apply((actual[0][:0], actual[1][:0]), 0, 2)
        assert empty[1].dtype == U and not len(empty[1])
        return len(sample)
