"""Choose stage exits by estimated cost of a complete verified continuation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from five_bench import digest
from five_flex import Search, make_search
from five_solve import load_solver
from five_stages import IDS, WINGS5
from n_front import Front
from n_geometry import Geometry
from n_relax import configure
from n_solve import Orbits, validate
from six_forecast import STAGES, Forecast, Inputs

SHIFT = {"shift": (4, True), "shift0": (0, True), "solo": (4, False)}
OPENING = {
    "open": (4, False, 0.0),
    "open8": (8, False, 0.0),
    "anchor": (4, True, 0.35),
    "open0": (0, False, 0.0),
    "open-wave": (4, True, 0.70),
    "open-short": (1, True, 0.70),
}
FRONTS = {
    "walk": ("walk",),
    "parity": ("parity",),
    "fixed": ("fixed",),
    "factor": (),
    "sym": ("sym",),
    "axes": ("axes",),
    "deep": ("deep",),
    "both": ("axes", "deep"),
    "joint-sym": ("axes", "deep", "sym"),
    "axes-sym": ("axes", "sym"),
    "first": ("axes", "first"),
    "first-sym": ("axes", "first", "sym"),
    "first-l": ("axes", "first", "sym"),
    "first-back": ("axes", "first", "sym"),
    "first-deep": ("axes", "first", "deep", "sym"),
    "waves": ("axes", "sym"),
    "waves-deep": ("axes", "deep", "sym"),
    "waves-first": ("axes", "first", "sym"),
    "deep-sym": ("deep", "sym"),
}
STUDENTS = {
    5: {
        "adapt": ("waves", "dpe", 1.0),
        "mix": ("waves", "dpe", 0.55),
        "only-d": ("waves", "d", 1.0),
        "only-pe": ("waves", "pe", 1.0),
        "adapt-base": ("base", "dpe", 1.0),
    },
    6: {
        "adapt": ("axes-sym", "ut", 1.0),
        "mix": ("axes-sym", "ut", 0.55),
        "only-u": ("axes-sym", "u", 1.0),
        "only-t": ("axes-sym", "t", 1.0),
        "adapt-waves": ("waves", "ut", 1.0),
    },
}
DUAL = {
    n: {"dual-" + k: k for k in (base, *STUDENTS[n])}
    for n, base in ((5, "waves"), (6, "axes-sym"))
}
MEET = {n: {"meet-" + k: k for k in (*DUAL[n].values(), *DUAL[n])} for n in (5, 6)}
RANK = {5: "waves", 6: "axes-sym"}
RELAYS = {
    "relay": "csdpe",
    "relay-pe": "pe",
    "tail": "",
    "relay-adapt": "csdpe",
    "handoff": "csdpe",
    "handoff-adapt": "csdpe",
}
TRAINED = {5: "mix", 6: "adapt"}
JUMPS = {"jump": "axes-sym", "jump-adapt": "adapt", "jump-fit": "adapt"}
MODES = {
    5: (
        "ranked",
        *RELAYS,
        "base",
        "waves",
        "pool",
        "look",
        "overlap",
        *SHIFT,
        "mobile",
        "mobile0",
        "mobile-noz",
        *OPENING,
        *STUDENTS[5],
        *DUAL[5],
        *MEET[5],
    ),
    6: (
        "ranked",
        *JUMPS,
        *RELAYS,
        *FRONTS,
        "plain",
        "pool",
        "look",
        "overlap",
        "align",
        *STUDENTS[6],
        *DUAL[6],
        *MEET[6],
    ),
}


def partitions(g):
    sites = g.project(1)[WINGS5]
    lookup = {tuple(v): i for i, v in enumerate(sites)}
    halves = np.unique(
        np.sort([[lookup[tuple(v)] for v in loc[sites[:12]]] for loc in g.frames]),
        axis=0,
    )
    # Opposite halves have identical mismatch counts.
    keep = halves[halves[:, 0] == 0]
    if len(keep) != 3 or {tuple(a) for a in halves} != {
        tuple(r) for a in keep for r in (a, np.setdiff1d(np.arange(24), a))
    }:
        raise ValueError("unexpected wing split under rotations")
    return keep


class Agreement:
    """Guide the deep reduction by both wing orbits without weakening its goal."""

    def __init__(self, model, g, device):
        self.model = model
        self.ids = torch.tensor(IDS, device=device)
        self.read = torch.tensor(
            np.concatenate([g.project(i)[WINGS5] for i in [1, 2]]).T.ravel(),
            device=device,
        )
        self.halves = torch.tensor(
            np.stack([np.isin(np.arange(24), a) for a in partitions(g)]), device=device
        )

    def alignment(self, x):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        outer, inner = self.ids[(6 * a + b).long()].long().chunk(2, 1)
        # Match the positions of identical directed wings on the two orbits.
        positions = torch.empty_like(inner)
        positions.scatter_(1, inner, torch.arange(24, device=x.device).expand_as(inner))
        partner = positions.gather(1, outer)
        same = (outer == inner).sum(1)
        # On an exact T endpoint this is the best wing split mismatch count
        # out of all spatial frames, one mismatch per displaced directed wing.
        scores = (self.halves[:, partner] != self.halves[:, None, :]).sum(2)
        return same, scores.min(0).values

    def __call__(self, x, parity):
        value, logits = self.model(x, parity)
        same, errors = self.alignment(x)
        gate = torch.sigmoid((11.0 - value) * 0.45)
        return value + gate * (0.14 * (errors - 9) - 0.25 * (same - 1)), logits

    def done(self, x, parity):
        return self.model.done(x, parity)


class Pool(Front):
    expand = False

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "t" and self.expand:
            keep = min(65535, 16 * keep)
        return super().transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )


def select(cost, estimate, keep):
    """Keep 25 percent by true prefix cost. All returned rows stay cost-sorted."""
    if len(cost) <= keep:
        return cost.argsort(stable=True)
    shortest = cost.argsort(stable=True)[: max(1, keep // 4)]
    rank = estimate.float() + cost
    rank[shortest] = -torch.inf
    chosen = rank.topk(keep, largest=False).indices
    return chosen[cost[chosen].argsort(stable=True)]


class Rerank(Search):
    def __init__(self, folder, base, mode):
        super().__init__(base, base.models, base.route)
        self.mode = mode
        self.rechoose = mode in ("look", "overlap")
        self.expand = self.rechoose or mode == "pool"
        self.inputs = Inputs(self)
        self.nets = {}
        if self.rechoose:
            with np.load(folder / "forecast.npz", allow_pickle=False) as archive:
                self.nets = {
                    k: Forecast.load(archive, k, self.idx.device) for k in STAGES
                }

    def choose(self, source, next_key, keep, stats):
        x, _, _, cost = source
        n = len(cost)
        if n > keep and self.rechoose:
            value = torch.cat(
                [self.nets[next_key](self.inputs(part)) for part in x.split(32768)]
            )
            stats["evals"] += 4 * n
            use = select(cost, value, keep)
            stats.setdefault("admit", {})[next_key] = [
                n,
                len(use),
                round(float((cost + value)[:keep].mean()), 4),
                round(float((cost + value)[use].mean()), 4),
                int((use >= keep).sum()),
            ]
        else:
            use = cost.argsort(stable=True)[:keep]
        return tuple(v[use] for v in source)

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        after = {"s": "p", "d": "p", "p": "e", "e": "z"}.get(key)
        count = keep if not self.expand or not after else min(keep * 8, 65535)
        result = super().transition(
            source, key, width, count, extra, cap, stats, price, handoff
        )
        if result is None or not after or not self.expand:
            return result
        return self.choose(result, after, keep, stats)


class PairHint:
    """During D on five layers reward work already done on the next four edges."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x, parity):
        value, logits = self.model(x, parity)
        good = self.model.eye_index(self.model.codes(x)).view(-1, 2, 12)[:, :, 8:]
        gate = torch.sigmoid((7.5 - value) * 0.8)
        return value - 0.32 * gate * good.sum((1, 2)), logits

    def done(self, x, parity):
        return self.model.done(x, parity)


class FinalSix(Orbits):
    def reduce(self, batch, k, width, keep, stats, cap=40):
        if k != 1 or self.g.n != 6:
            raise ValueError("use only after the six-layer reduction")
        full, prior, cost = batch
        r = self.relay
        dev = self.device
        x = full.index_select(1, self.projections[1])
        if not bool(
            (x[:, 12::25] == self.middle).all()
            and (x[:, self.ct] % 3 == self.axes).all()
        ):
            raise ValueError("T did not finish")
        count = len(x)
        if r.rechoose:
            ids = torch.arange(count, device=dev).repeat_interleave(len(r.frames))
            frames = r.frames[torch.arange(len(ids), device=dev) % len(r.frames)]
            # 65,535 origins may have six gauges each. Keep indices in int64.
            loc = r.stickers.argsort(1)
            ratings = []
            for rows, f in zip(ids.split(32768), frames.split(32768), strict=True):
                y = r.colors[f].gather(1, x[rows].gather(1, loc[f]).long())
                ratings.append(r.nets["s"](r.inputs(y)))
            values = torch.cat(ratings)
            stats["evals"] += 4 * len(ids)
            chosen = select(cost[ids], values, keep)
            stats["candidates"] = [
                count,
                len(ids),
                len(chosen),
                int((ids[chosen] >= keep).sum()),
                len(ids[chosen].unique()),
            ]
            ids, frames = ids[chosen], frames[chosen]
        else:
            ids = torch.arange(min(keep, count), device=dev)
            frames = r.frames[ids % len(r.frames)]
        base = cost[0]
        offset = cost[ids] - base
        paths = torch.full(
            (len(ids), cap * 3 + int(offset.max()) + 3),
            36,
            dtype=torch.uint8,
            device=dev,
        )
        paths[:, -3] = (ids // 256).byte()
        paths[:, -2] = ids.byte()
        paths[:, -1] = frames.byte()
        y, paths = r.reframe(x[ids], paths, frames)
        source = (y, torch.zeros_like(ids), paths, offset)
        local = {"evals": 0}
        stats["orbits"]["1"] = local
        for key in "spe":
            source = r.transition(source, key, width, keep, 5, cap, local, 0.9)
            if source is None:
                stats["failed"] = "1" + key
                stats["evals"] += local["evals"]
                return
        stats["evals"] += local["evals"]
        y, _, paths, offset = source
        ids = 256 * paths[:, -3].long() + paths[:, -2].long()
        y, paths = r.reframe(
            y, paths[:, : int(offset.max())], paths[:, -1].long(), undo=True
        )
        origin = torch.arange(len(y), device=dev)[:, None]
        hit = r.idx.solve(
            r.final,
            y,
            width,
            42,
            "plain",
            initial=(y, origin, offset + base),
            price=0.9,
            refine=True,
        )
        stats["evals"] += hit["evals"]
        if hit["word"] is None:
            stats["failed"] = "final"
            return
        row = hit["origin"]
        end = r.idx.cube.moves(hit["word"])
        start = [m for m in prior[ids[row]].tolist() if m != self.pad]
        seq = start + [m for m in paths[row].tolist() if m != 36] + end
        if len(seq) != hit["moves"]:
            raise ValueError("prefix cost mismatch")
        stats.update(
            word=self.g.word(seq), moves=len(seq), tail=len(end), prefix=len(start)
        )


def build(folder, g, common, mode):
    if mode in JUMPS:
        from six_jump import configure as jump

        parent = build(folder, g, common, JUMPS[mode])
        if mode == "jump-fit":
            return jump(parent, folder, trained=True)
        return jump(parent, folder)
    if mode in RELAYS:
        from nx_relay import configure as relay

        parent = TRAINED[g.n] if mode.endswith("-adapt") else RANK[g.n]
        if mode.startswith("handoff"):
            from nx_handoff import configure as handoff

            return handoff(build(folder, g, common, parent), keys=RELAYS[mode])
        return relay(build(folder, g, common, parent), keys=RELAYS[mode])
    if mode == "ranked":
        from copy import copy

        from nx_rank_fit import configure as rank

        engine = build(folder, g, copy(common), RANK[g.n])
        rank(engine if g.n == 5 else engine.relay, folder)
        return engine
    if mode in MEET[g.n]:
        from six_meet import Meet

        engine = build(folder, g, common, MEET[g.n][mode])
        if g.n == 5:
            return Meet(engine, 5)
        return Orbits(g, Meet(engine.relay, 6), engine.front)
    if mode in DUAL[g.n]:
        from six_equator import Dual

        engine = build(folder, g, common, DUAL[g.n][mode])
        if g.n == 5:
            return Dual(engine, 5)
        return Orbits(g, Dual(engine.relay, 6), engine.front)
    if mode in STUDENTS[g.n]:
        parent, keys, blend = STUDENTS[g.n][mode]
        engine = build(folder, g, common, parent)
        if g.n == 5:
            from five_self import configure as adapt_five

            adapt_five(engine, folder, keys, blend)
        else:
            from six_self import configure as adapt_six

            adapt_six(engine.front, folder, keys, blend)
        return engine
    if g.n == 5:
        if mode in OPENING:
            from five_open import build as free

            opened = free(folder, common, *OPENING[mode])
            if mode in ("open-wave", "open-short"):
                from six_waves import OpenWaves

                return OpenWaves(opened, OPENING[mode][0])
            return opened
        if mode.startswith("mobile"):
            from five_mobile import build as moving

            return moving(
                folder,
                common,
                steps=0 if mode == "mobile0" else 3,
                finish=0.0 if mode == "mobile-noz" else 0.35,
            )
        if mode in SHIFT:
            from five_shift import build as shifted

            return shifted(folder, common, *SHIFT[mode])
        model = make_search(folder, common, "joint")
        if mode == "base":
            return model
        if mode == "waves":
            from six_waves import WaveFive

            return WaveFive(model, model.models, model.route)
        model.models["s"] = make_search(folder, common, "split").models["s"]
        r = Rerank(folder, model, mode)
        if mode == "overlap":
            r.models["d"] = PairHint(r.models["d"])
        return r
    options = FRONTS.get(mode, ())
    if "sym" in options:
        from six_order import build as symmetric

        if mode in ("first-l", "first-back"):
            from six_return import Return

            front = symmetric(folder, g, common, Return).front
        elif mode.startswith("waves"):
            from six_waves import WaveFront

            front = symmetric(folder, g, common, WaveFront).front
        else:
            front = symmetric(folder, g, common).front
    else:
        front = Pool(g, common, folder / "model6.npz", restarts=4)
        configure(folder, g, "axes,joint,factor", {"models": {}}, front)
    if "axes" in options:
        from six_axes_joint import configure as merge_axes

        merge_axes(front, folder)
    if "first" in options:
        from six_first import configure as merge_opening

        initial = front.models["l"]
        merge_opening(front, folder)
        if mode in ("first-l", "first-back"):
            front.install(initial, 4 if mode == "first-back" else 0)
    if "deep" in options or mode in ("walk", "parity", "fixed"):
        from six_deep import configure as deeper

        deeper(front, folder, "deep" if "deep" in options else mode)
    if mode in FRONTS:
        return Orbits(g, common, front)
    if mode in ("align", "overlap"):
        front.models["t"] = Agreement(front.models["t"], g, front.idx.device)
    r = Rerank(folder, make_search(folder, common, "split"), mode)
    front.expand = r.expand
    return FinalSix(g, r, front)


def configuration(folder, n, path, mode, width, keep, device, student=None):
    if mode not in MODES[n] or not 1 <= keep <= min(width, 65535):
        raise ValueError("bad mode or search size")
    if mode in JUMPS:
        parent = JUMPS[mode]
        cfg = configuration(folder, n, path, parent, width, keep, device, student)
        cfg.update(mode=mode, parent=parent)
        cfg["models"]["bridge-d.npz"] = digest(folder / "bridge-d.npz")
        if mode == "jump-fit":
            cfg["models"]["jump6.npz"] = digest(folder / "jump6.npz")
        return cfg
    if mode in RELAYS:
        parent = TRAINED[n] if mode.endswith("-adapt") else RANK[n]
        cfg = configuration(folder, n, path, parent, width, keep, device, student)
        cfg.update(mode=mode, parent=parent, relay=RELAYS[mode])
        return cfg
    if mode == "ranked":
        cfg = configuration(folder, n, path, RANK[n], width, keep, device)
        cfg.update(mode=mode, parent=RANK[n])
        for name in ("bridge-s.npz", "rank5.npz"):
            cfg["models"][name] = digest(folder / name)
        return cfg
    if mode in MEET[n]:
        parent = MEET[n][mode]
        cfg = configuration(folder, n, path, parent, width, keep, device, student)
        cfg.update(mode=mode, meet_radius=7, branches=3)
        return cfg
    if mode in DUAL[n]:
        parent = DUAL[n][mode]
        cfg = configuration(folder, n, path, parent, width, keep, device, student)
        cfg.update(mode=mode, equators=2)
        return cfg
    if mode in STUDENTS[n]:
        parent, keys, blend = STUDENTS[n][mode]
        cfg = configuration(folder, n, path, parent, width, keep, device)
        cfg.update(mode=mode, parent=parent, keys=keys, blend=blend)
        name = f"adapted{n}.npz"
        cfg["models"][name] = digest(folder / name if student is None else student)
        return cfg
    names = ["geometry.json", "stages.npz", "outer.npz"]
    if n == 6:
        names += ["model6.npz", "joint6.npz"]
    elif mode not in OPENING or OPENING[mode][2]:
        names += ["bridge-d.npz"]
    if mode in OPENING:
        names.append("open.npz")
    elif mode.startswith("mobile"):
        names.append("mobile.npz")
    elif mode in SHIFT:
        names.append("shift.npz")
    elif n == 6 and mode in FRONTS:
        names.extend(k + "6.npz" for k in FRONTS[mode] if k != "sym")
    elif mode not in ("base", "waves"):
        names.append("bridge-s.npz")
    if mode in ("look", "overlap"):
        names.append("forecast.npz")
    return {
        "size": n,
        "mode": mode,
        "models": {k: digest(folder / k) for k in names},
        "sha": digest(path),
        "width": width,
        "keep": keep,
        "device": device,
    }


def solve_case(engine, n, x, width, keep, device):
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    if n == 5:
        r = engine.solve(
            x,
            width=width,
            keep=keep,
            extra=5,
            labels=4,
            frames=True,
            shared=True,
            price=0.9,
            refine=True,
        )
    else:
        r = engine.solve(x, width, keep)
    if device == "cuda":
        torch.cuda.synchronize()
    r["seconds"] = time.monotonic() - start
    if r["word"] is None:
        r.setdefault("failed", "z")
    return r


def run(args):
    folder = args.folder
    if args.device == "cpu":
        torch.set_num_threads(3)
    g = Geometry(args.size)
    xs = np.load(args.inputs, allow_pickle=False)[: args.count]
    if (
        xs.dtype != np.uint8
        or xs.shape != (len(xs), len(g.home))
        or not np.all(np.sort(xs, axis=1) == g.home)
    ):
        raise ValueError("invalid input")
    if len(set(args.modes)) != len(args.modes):
        raise ValueError("duplicate mode")
    cfg = [
        configuration(
            folder, args.size, args.inputs, k, args.width, args.keep, args.device
        )
        for k in args.modes
    ]
    base = load_solver(folder, args.device)
    engines = [build(folder, g, base, k) for k in args.modes]
    old = args.out.read_text().splitlines() if args.out.exists() else []
    at = 0
    indices = range(len(xs))
    if getattr(args, "reverse", False):
        indices = indices[::-1]
    for i in indices:
        x = xs[i]
        for j0 in range(len(engines)):
            j = (j0 + i) % len(engines)
            if at < len(old):
                validate(json.loads(old[at]), cfg[j], g, i, x)
            else:
                r = solve_case(engines[j], g.n, x, args.width, args.keep, args.device)
                r.update(
                    config=cfg[j],
                    case=i,
                    id=hashlib.sha256(x.tobytes()).hexdigest(),
                )
                validate(r, cfg[j], g, i, x)
                with args.out.open("a") as out:
                    print(json.dumps(r, allow_nan=False), file=out)
                print(
                    i,
                    args.modes[j],
                    r["moves"],
                    r.get("failed"),
                    round(r["seconds"], 3),
                    r["evals"],
                    r.get("candidates"),
                    flush=True,
                )
            at += 1
    if len(old) > at:
        raise ValueError("extra rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("."))
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    ap.add_argument("--size", type=int, choices=(5, 6), required=True)
    ap.add_argument("--width", type=int, default=131072)
    ap.add_argument("--keep", type=int, default=4096)
    ap.add_argument("--count", type=int)
    ap.add_argument(
        "--reverse",
        action="store_true",
        help="Run the same cases in descending order for a second worker",
    )
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--modes", nargs="+", required=True)
    run(ap.parse_args())
