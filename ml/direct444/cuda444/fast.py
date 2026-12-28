"""Timed 4x4 solves with longer reduction suffixes and a shared nine-turn index."""

import cupy as cp
import numpy as np
from cube import SOLVED, Cube
from finish import WINGS, Ball, Beam, Pool
from learn import Net

from cuda444.pipeline import Pipeline
from cuda444.radius import SITES, Radius
from cuda444.reduce import corners
from cuda444.stage import Stage, edges, sync


class Probe(Ball):
    def __init__(self, r):
        super().__init__(r.cube, 0, "cuda")
        self.r = r
        self.radius = 11
        self.sites = cp.asarray(SITES)

    def match(self, states, keys, *, depth=None):
        x = cp.ascontiguousarray(cp.from_dlpack(states)[:, self.sites])
        matches, _ = self.r.scan(x, 2)
        if matches:
            return min(matches, key=lambda z: len(z[1]))
        return None


def sample(state, entries, count):
    a = []
    for k, (x, w) in sorted(entries.items()):
        if count <= 0 or k > 27:
            break
        n = min(count, len(x))
        y = np.broadcast_to(SOLVED, (n, 96)).copy()
        y[:, SITES] = x[:n].get()
        y[:, WINGS[12:, ::-1]] = y[:, WINGS[:12]]
        perm, ori = corners(y)
        rows = np.zeros((n, 48), np.uint8)
        rows[:, 0] = k
        rows[:, 1 : k + 1] = w[:n].get()
        rows[:, 28:36] = perm + 8 * ori
        rows[:, 36:] = edges(y)[:, :12]
        a.append(rows)
        count -= n
    return Pool.from_rows(state, np.concatenate(a)) if a else None


class Worker:
    """One independent steering process per GPU, with a shared wall clock."""

    def __init__(self, geometry, model):
        self.cube = Cube(geometry)
        self.stage = Stage(self.cube, 29, cap=185000000, limit=340000000)
        self.red = Pipeline(self.cube)
        cp.get_default_memory_pool().free_all_blocks()
        self.r = Radius(self.cube)
        cp.get_default_memory_pool().free_all_blocks()
        self.beam = Beam(Probe(self.r), Net.load(model, "cuda", self.cube))

    def improve(self, state, entries, best, target, deadline):
        bound = target if best is None else min(target, len(best.split()) - 1)
        for k, (data, words) in sorted(entries.items(), reverse=True):
            if k > 29 or k < 19 or k > bound:
                continue
            if sync() >= deadline:
                break
            d = max(0, bound - k - 9)
            if d > 10:
                continue
            for matches, _, _ in self.r.solve(data, d, 1 << 26):
                for j, path in matches:
                    if k + len(path) > bound:
                        continue
                    word = " ".join(
                        self.cube.names[m] for m in words[j].get().tolist() + path
                    )
                    try:
                        self.cube.verify(state, word)
                    except ValueError:
                        continue
                    best = word
                    bound = len(word.split()) - 1
                if matches or sync() >= deadline:
                    break
        return best

    def cached(self, state, u, best, t, limit, reverse=True, width=163840):
        if sync() - t >= limit:
            return best
        pool = sample(state, u, 12000)
        if not pool:
            return best
        result = self.beam.solve(
            pool,
            width,
            reverse,
            44 if best is None else len(best.split()) - 1,
            deadline=t + limit,
        )
        if result is not None:
            self.cube.verify(state, result)
            return result
        return best

    def shard(self, s, index, n, start=None, emit=None):
        if start is None:
            start = sync()
        t = start
        state = self.cube.apply(s)
        if np.all(state.reshape(6, 16) == state[::16, None]):
            self.cube.verify(state, "")
            return {"moves": 0, "solution": "", "seconds": sync() - t, "steps": []}
        out = {}
        steps = []
        used = []
        for j in range(index, 27, n):
            if sync() - t > 1.56:
                break
            a = self.stage.joint(state, 15, False, j, 27, True, 7)
            used.append(j)
            for d, x in a.items():
                if len(x):
                    out.setdefault(d, []).append(x)
        # Distribute another level over a deterministic permutation. Stop
        # taking work early enough to search for and replay an answer.
        extra_time = 1.99 if n >= 8 else 1.64
        for i in range(index, 567, n):
            if sync() - t > extra_time or len(used) >= (36 if n >= 8 else 24):
                break
            j = (i * 173 + 37) % 567
            a = self.stage.joint(state, 16, False, j, 567, True)
            used.append(j + 27)
            if 16 in a and len(a[16]):
                out.setdefault(16, []).append(a[16])
        pairs = {d: cp.concatenate(v) for d, v in out.items()}
        stage = sync() - t
        u = self.red.collect_gpu(
            state, pairs, 27, deadline=t + (2.43 if n >= 8 else 2.18)
        )
        prep = sync() - t
        best = None

        def record(name):
            if emit and best is not None:
                emit(best)
            steps.append(
                [
                    name,
                    len(best.split()) if best is not None else None,
                    round(sync() - t, 4),
                ]
            )

        best = self.cached(state, u, best, t, 2.67 if n >= 8 else 2.55, width=131072)
        record("beam")
        best = self.improve(state, u, best, 38, min(t + 2.75, sync() + 0.34))
        record("38")
        if best is None or len(best.split()) > 39:
            best = self.improve(state, u, best, 39, min(t + 2.84, sync() + 0.27))
            record("39")
        if sync() - t < 3.12:
            v = self.red.collect_gpu(state, pairs, 29, deadline=t + 3.19, first=28)
            record("poolB")
            best = self.improve(state, v, best, 38, t + 3.48)
            record("38b")
            if best is None or len(best.split()) > 39:
                best = self.improve(state, v, best, 39, t + 3.62)
                record("39b")
        if best is None or len(best.split()) > 39:
            best = self.cached(state, u, best, t, 3.60, False, 196608)
            record("beamB")
        if best is not None:
            self.cube.verify(state, best)
        return {
            "solution": best,
            "moves": None if best is None else len(best.split()),
            "seconds": round(sync() - t, 6),
            "stage": round(stage, 5),
            "prep": round(prep, 5),
            "steps": steps,
            "used": used,
        }
