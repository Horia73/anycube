"""Time-limited search over complete wing matchings."""

import cupy as cp
import numpy as np
from cube import Cube
from finish import Beam
from learn import Net

from cuda444.fast import Probe, Worker
from cuda444.radius import Radius
from cuda444.stage import Stage, sync
from cuda444.twin import Twin


class MatchWorker(Worker):
    def __init__(self, geometry, model, ranking=None):
        self.cube = Cube(geometry)
        self.ranked = ranking is not None
        self.twin = Twin(self.cube, ranking)
        cp.get_default_memory_pool().free_all_blocks()
        self.stage = Stage(self.cube, 29, cap=150000000, limit=190000000)
        cp.get_default_memory_pool().free_all_blocks()
        self.r = Radius(self.cube)
        cp.get_default_memory_pool().free_all_blocks()
        self.beam = Beam(Probe(self.r), Net.load(model, "cuda", self.cube))

    def shard(self, s, index, n, start=None, emit=None):
        t = sync() if start is None else start
        state = self.cube.apply(s)
        if np.all(state.reshape(6, 16) == state[::16, None]):
            self.cube.verify(state, "")
            return {"moves": 0, "solution": "", "seconds": sync() - t, "steps": []}
        steps = []
        used = []
        best = None
        parts = {}
        stage = 0.0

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

        streamed = 0

        def scan_long(x, paths, deadline):
            nonlocal best, streamed
            if best is not None and len(best.split()) <= 38:
                return
            streamed += len(x)
            improved = self.improve(state, {29: (x, paths)}, best, 38, deadline)
            if improved != best:
                best = improved
                record("29+9")

        # With enough devices, spend spare capacity on the longest
        # candidate paths. Stream these directly into the 9-turn table.
        extended = self.ranked and n >= 4
        jobs = range(index, 27, n)
        for i, j in enumerate(jobs):
            t0 = sync()
            if t0 - t > 2.71:
                break
            groups = self.stage.joint(state, 15, False, j, 27, True, split=True)
            stage += sync() - t0
            used.append(j)
            # Balance expensive roots against unexplored first moves.
            # The last group borrows the staging buffer until the next call.
            end = t + 2.96
            quota = (end - t0) / (len(jobs) - i)
            deadline = min(
                end,
                t0
                + (max(0.31, 1.35 * quota) if self.ranked else max(0.42, 1.30 * quota)),
            )
            # Spend more time per path as the number of unvisited
            # partitions falls. Keep the unfiltered 14+11 and 14+12 paths.
            cutoff = max(10, min(56, int(quota * 65))) if self.ranked else 256
            extend = (
                extended and quota >= 0.47 and (best is None or len(best.split()) > 38)
            )
            v = self.twin.collect(
                state,
                groups,
                deadline,
                through=29 if extend else 28 if self.ranked else 27,
                scan_long=scan_long if extend else None,
                cutoff=cutoff,
            )
            for k, pair in v.items():
                parts.setdefault(k, []).append(pair)
            if not self.ranked and i + 1 == len(jobs) and sync() + 0.06 < end:
                extra = self.twin.collect(
                    state,
                    {15: groups[15]},
                    end,
                    first=2,
                    through=28,
                )
                for k, pair in extra.items():
                    parts.setdefault(k, []).append(pair)
            del groups
            if best is None and v and sync() - t < 2.1:
                best = self.cached(
                    state, v, None, t, min(2.42, sync() - t + 0.3), width=131072
                )
                record("beam")
        u = {k: tuple(cp.concatenate(x) for x in zip(*p)) for k, p in parts.items()}
        prep = sync() - t
        best = self.improve(state, u, best, 38, t + 3.33)
        record("38")
        if best is None or len(best.split()) > 39:
            best = self.improve(state, u, best, 39, t + 3.53)
            record("39")
        if best is None or len(best.split()) > 39:
            best = self.cached(state, u, best, t, 3.63, False, 196608)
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
            "streamed": streamed,
            "counts": {k: len(x) for k, (x, _) in u.items()},
        }
