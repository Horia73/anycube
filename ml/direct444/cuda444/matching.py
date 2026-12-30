"""Time-limited search over complete wing matchings."""

import cupy as cp
import numpy as np
from cube import Cube
from finish import Beam
from learn import Net

from cuda444.fast import Probe, Worker
from cuda444.late import extended_partitions, late_partitions
from cuda444.radius import Radius
from cuda444.stage import Stage, sync
from cuda444.twin import Twin


class MatchWorker(Worker):
    def __init__(self, geometry, model, ranking=None, *, returns=False):
        self.cube = Cube(geometry)
        self.ranked = ranking is not None
        self.twin = Twin(self.cube, ranking, returns=returns)
        cp.get_default_memory_pool().free_all_blocks()
        self.stage = Stage(self.cube, 29, cap=150000000, limit=190000000)
        cp.get_default_memory_pool().free_all_blocks()
        self.r = Radius(self.cube)
        cp.get_default_memory_pool().free_all_blocks()
        # Seeded pairing experiments use only the table-based finish.
        if model is not None:
            self.beam = Beam(Probe(self.r), Net.load(model, "cuda", self.cube))

    def shard(self, s, index, n, start=None, emit=None):
        t = sync() if start is None else start
        state = self.cube.apply(s) if isinstance(s, str) else s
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

    def deepen(
        self,
        s,
        index,
        n,
        start,
        emit,
        seconds,
        incumbent=None,
        quarter=16,
        pair29=False,
        only30=False,
    ):
        """Keep a verified answer while scanning new late quarter turns."""
        if not self.ranked:
            raise ValueError("late search needs a ranking")
        state = self.cube.apply(s) if isinstance(s, str) else s
        if incumbent is None:
            row = self.shard(s, index, n, start, emit)
        else:
            self.cube.verify(state, incumbent)
            row = {"solution": incumbent, "steps": [], "used": []}
        best = row["solution"]
        row["before_late"] = None if best is None else len(best.split())
        deadline = start + seconds - 0.65
        # For a long seed, a 39-turn improvement is also valuable.
        # The worker lowers this bound immediately after every success.
        target = 39 if incumbent and len(incumbent.split()) > 39 else 38
        counts = {}
        visited = []
        stage = match = 0.0
        if quarter <= 15:
            # Both passes start from split staging at 14 and 15. The
            # 14 pass uses only the first group and probes a longer tail.
            jobs = (((), part) for part in range(index, 27, n))
            through = 29 if quarter == 14 else 26
        elif quarter == 16:
            jobs = (((), part) for part in late_partitions(index, n))
            through = 30 if only30 else 29 if pair29 else 28
        else:
            jobs = extended_partitions(index, n, quarter)
            through = 28 if quarter == 17 else 27

        def record(word, name, job):
            nonlocal best
            self.cube.verify(state, word)
            best = word
            if emit:
                emit(best)
            row["steps"].append(
                [name, len(best.split()), round(sync() - start, 4), job]
            )

        def scan_long(x, paths, deadline):
            length = paths.shape[1]
            counts[length] = counts.get(length, 0) + len(x)
            improved = self.improve(state, {length: (x, paths)}, best, target, deadline)
            if improved != best:
                record(improved, f"{quarter}+{length - quarter}", visited[-1])

        staged = 0
        for front, part in jobs:
            t0 = sync()
            if t0 >= deadline - 0.10 or (best is not None and not best):
                break
            prefix = " ".join(self.cube.names[m] for m in front)
            position = self.cube.apply(prefix, state)
            depth, total = (15, 27) if quarter <= 15 else (16, 567)
            groups = self.stage.joint(
                position, depth, False, part, total, True, split=True
            )
            if quarter == 14:
                del groups[15]
            staged += sum(map(len, groups.values()))
            visited.append([*front, part] if front else part)
            stage += sync() - t0
            t1 = sync()
            if quarter == 14:
                self.twin.stream14(state, groups[14], deadline, scan_long)
                match += sync() - t1
                del groups
                continue
            u = self.twin.collect(
                position,
                groups,
                deadline,
                first=3 if only30 else 0,
                through=through,
                scan_long=scan_long if pair29 or only30 else None,
                cutoff=1 if only30 else 10,
                compact=bool(front) or pair29 or only30,
            )
            match += sync() - t1
            del groups
            if u:
                for k, (x, _) in u.items():
                    length = k + len(front)
                    counts[length] = counts.get(length, 0) + len(x)
                bound = (
                    min(target, len(best.split()) - 1) if best is not None else target
                )
                suffix = self.improve(position, u, None, bound - len(front), deadline)
                if suffix is not None:
                    word = (prefix + " " + suffix).strip()
                    record(word, f"late{quarter}", visited[-1])
            del u
        return dict(
            row,
            solution=best,
            moves=None if best is None else len(best.split()),
            late_parts=visited,
            quarter=quarter,
            pair29=pair29,
            only30=only30,
            staged=staged,
            late_stage=round(stage, 5),
            late_match=round(match, 5),
            late_counts=counts,
            seconds=round(sync() - start, 6),
        )
