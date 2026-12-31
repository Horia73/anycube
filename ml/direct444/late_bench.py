"""Race a quota-limited full-cube path and an optional outer-turn exit."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from finish import Beam
from learn import Net
from middle_bench import guide
from middle_search import Collector, MiddleGuide, Roots, convert
from opening_bench import checksum, digest, existing
from pair_model import PairNet
from pair_quota import inspect_word
from pair_search import Paths

# A separate 3x3 search only runs when a mode explicitly requests the race.
MODES = {
    "base": ("teacher", 25, False),
    "mix": ("mixed", 25, False),
    "free": ("free", 25, False),
    "deep": ("mixed", 29, False),
    "loose": ("free", 29, False),
    "race": ("mixed", 29, True),
    "retire": ("mixed", 29, True),
    "diverse": ("mixed", 29, True),
    "adapt": ("mixed", 29, True),
    "rank": ("mixed", 29, True),
    "union": ("mixed", 29, True),
    "quick": ("mixed", 25, True),
    "both": ("free", 29, True),
    "initial": ("teacher", 25, True),
    "reserve": ("mixed", 29, False),
    "require": ("mixed", 29, False),
    "reserve-free": ("free", 29, False),
    "reserve-race": ("mixed", 29, True),
    "bare": ("teacher", 0, False),
    "bare-mix": ("mixed", 0, False),
    "bare-free": ("free", 0, False),
}


class Observe(Collector):
    """Offer legal reductions to the finisher while still expanding them."""

    def collect(self, x, paths):
        if 1 <= paths.shape[1] <= 31:
            super().collect(x, paths)


class Retire(Collector):
    """Continue expanding parity failures and any candidates over the collection cap."""

    def __init__(self, cube, device, cap=8192):
        super().__init__(device, cap)
        self.cube = cube

    def collect(self, x, paths):
        depth = paths.shape[1]
        if not 1 <= depth <= 31:
            return None
        grouped = self.grouped(x)
        ids = grouped.nonzero().flatten()[: self.cap]
        if not len(ids):
            return None
        legal, _ = convert(self.cube, x[ids].cpu().numpy())
        ids = ids[torch.as_tensor(legal, device=x.device)]
        if not len(ids):
            return None
        self.layers.append((depth, x[ids], paths[ids]))
        done = torch.zeros_like(grouped)
        done[ids] = True
        return done


def audit(cube, state, result):
    for key in ("direct", "word"):
        w = result[key]
        if w is not None:
            cube.verify(state, w)
            _, used = inspect_word(cube, state, w, 18)
            if used > 3 or result[key + "_late"] != used:
                raise ValueError("late turn mismatch")
    best = result["word"]
    direct = result["direct"]
    if result["moves"] != (None if best is None else len(best.split())):
        raise ValueError("wrong length")
    if direct is not None and (best is None or len(best.split()) > len(direct.split())):
        raise ValueError("dropped an incumbent")
    if best != direct and not result["hybrid"]:
        raise ValueError("unexpected external finish")


def settings(folder, modes, width, outer, seconds, hold):
    files = {MODES[m][0] for m in modes} | {"full"}
    if "adapt" in modes:
        files.add("new")
    if "rank" in modes or "union" in modes:
        files.update(("new", "rank18"))
    if any(MODES[m][2] for m in modes):
        files.add("outer")
    return {
        "modes": list(modes),
        "width": width,
        "outer": outer,
        "seconds": seconds,
        "cut": 18,
        "quota": 3,
        "hold": hold,
        "weights": {name: checksum(folder / (name + ".npz")) for name in sorted(files)},
    }


class Experiment:
    def __init__(self, cube, cfg):
        from cuda444.look import Lookup
        from cuda444.pair_bench import Bridge, check
        from cuda444.stage import sync

        self.cube = cube
        self.sync = sync
        self.cfg = cfg
        self.start = guide("full.npz")
        if "adapt" in cfg["modes"] or "union" in cfg["modes"]:
            self.adapt = guide("new.npz")
        if "rank" in cfg["modes"] or "union" in cfg["modes"]:
            from prefix_rank import Ranker

            self.ranker = Ranker.load(cube, Path("."), "cuda")
        self.lookup = Bridge(cube, 1)
        self.paths = {
            k: Paths(
                cube, PairNet.load(cube, Path(k + ".npz"), "cuda"), self.lookup, "cuda"
            )
            for k in sorted({MODES[m][0] for m in cfg["modes"]})
        }
        check(next(iter(self.paths.values())))
        if "outer" in cfg["weights"]:
            self.end = Beam(Lookup(cube, 9), Net.load(Path("outer.npz"), "cuda", cube))

    def branch(self, state, mode, hold, warm, stop):
        net, through, hybrid = MODES[mode]
        cfg = self.cfg
        visitor: Collector | None = Observe("cuda") if hybrid else None
        if mode == "retire":
            visitor = Retire(self.cube, "cuda")
        opening = self.adapt if mode == "adapt" else self.start
        guidance = MiddleGuide(opening, None, through) if through else None
        if mode == "rank":
            guidance = self.ranker.wrap(guidance, strength=0.65)
        word, stats = self.paths[net].solve(
            state,
            mode="late",
            width=8192 if warm else cfg["width"],
            limit=76,
            deadline=stop,
            opening=guidance,
            collect=visitor.collect if visitor else None,
            diverse=mode == "diverse",
            hold=hold,
            lanes=mode.startswith("reserve") or mode == "require",
            minimum=int(mode == "require"),
        )
        return word, stats, visitor.layers if visitor is not None else []

    def solve(self, state, mode, warm=False):
        cfg = self.cfg
        before = self.lookup.overflows
        start = self.sync()
        stop = start + cfg["seconds"]
        branches = ("rank", "adapt", "retire") if mode == "union" else (mode,)
        combined: list[tuple[tuple[int, torch.Tensor, torch.Tensor], int]] = []
        answers = []
        depths = []
        timed_out = False
        for i, method in enumerate(branches):
            hold = (cfg["hold"] + 8 * i) % 24
            answer, stats, layers = self.branch(state, method, hold, warm, stop)
            depths.append(stats["depth"])
            timed_out |= bool(stats.get("timeout"))
            if answer is not None:
                answers.append(answer)
            if layers:
                frame = self.cube.start(state, hold)[1]
                combined.extend((layer, frame) for layer in layers)
        word = min(answers, key=lambda x: len(x.split()), default=None)
        best = word
        out = {
            "direct": word,
            "hybrid": MODES[mode][2],
            "direct_seconds": self.sync() - start,
            "depth": max(depths),
            "overflows": self.lookup.overflows - before,
            "timeout": timed_out,
            "reductions": 0,
        }
        if combined:
            pool = None
            try:
                # Deduplication in Roots keeps the first representation
                # of a reduced cube, so merge in paid prefix order.
                combined.sort(key=lambda entry: entry[0][0])
                pool = Roots(
                    self.cube,
                    state,
                    self.cube.start(state, cfg["hold"])[1],
                    [layer for layer, _ in combined],
                    layer_frames=[frame for _, frame in combined],
                )
            except ValueError as exc:
                if str(exc) != "no valid reductions":
                    raise
            if pool:
                out["reductions"] = len(pool.rows)
                for reverse in [True, False]:
                    limit = 52 if best is None else len(best.split()) - 1
                    if limit < pool.first:
                        break
                    hit = self.end.solve(
                        pool,
                        65536 if warm else cfg["outer"],
                        reverse,
                        limit,
                        deadline=stop,
                    )
                    if hit is not None:
                        best = hit
        out.update(
            word=best,
            moves=None if best is None else len(best.split()),
            seconds=self.sync() - start,
        )
        for key in ("direct", "word"):
            w = out[key]
            if w is not None:
                out[key + "_late"] = inspect_word(self.cube, state, w, 18)[1]
        audit(self.cube, state, out)
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", choices=list(MODES), nargs="+", required=True)
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--outer", type=int, default=524288)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--hold", type=int, choices=range(24), default=0)
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    a = parser.parse_args()
    modes = a.modes
    if not (
        1 <= a.width <= 1048576 and 1 <= a.outer <= 2097152 and 0 < a.seconds <= 180
    ):
        parser.error("invalid limits")
    if len(set(modes)) != len(modes) or (a.count is not None and a.count < 1):
        parser.error("invalid experiment")
    states = np.load(a.inputs, allow_pickle=False)[: a.count]
    if (
        states.ndim != 2
        or states.shape[1] != 96
        or states.dtype != np.uint8
        or not len(states)
    ):
        parser.error("invalid inputs")
    cube = Cube(Path("geometry.json"))
    cfg = settings(Path("."), modes, a.width, a.outer, a.seconds, a.hold)
    skip = existing(a.out, states, cfg)
    if skip:
        for i, line in enumerate(a.out.read_text().splitlines()):
            obj = json.loads(line)
            for k in modes:
                audit(cube, states[i], obj[k])
    if skip == len(states):
        return
    if not torch.cuda.is_available():
        parser.error("use CUDA")
    engine = Experiment(cube, cfg)
    warm = cube.apply(
        " ".join(
            cube.names[i] for i in np.random.default_rng(216827).integers(27, size=90)
        )
    )
    for k in modes:
        engine.solve(warm, k, True)
    print("ready", torch.cuda.get_device_name(), cfg, flush=True)
    for i, state in enumerate(states):
        if i < skip:
            continue
        row = {"case": i + 1, "id": digest(state), "settings": cfg}
        j = i % len(modes)
        for k in modes[j:] + modes[:j]:
            row[k] = engine.solve(state, k)
        with a.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            i + 1,
            [
                (k, row[k]["moves"], row[k].get("word_late"), row[k]["reductions"])
                for k in modes
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
