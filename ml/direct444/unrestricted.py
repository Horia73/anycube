"""Direct 4x4 beam. Compare the three-turn quota with unrestricted scoring."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from cuda444.g2geom import CT
from learn import Net
from middle_bench import guide
from middle_search import Collector, MiddleGuide
from opening_bench import checksum, digest, existing
from pair_model import PairNet
from pair_quota import inspect_word
from pair_search import Paths

SWITCH = {"early": (8, 1.0), "middle": (12, 1.0), "blend": (16, 0.5), "tilt": (16, 0.8)}
MODES = ("quota", "free", "hint", "soft", "expert", *SWITCH)


class Switch:
    """Keep opening models on the same board. Hand off before the quota cut."""

    def __init__(self, base, delayed, until, weight):
        self.base = base
        self.delayed = delayed
        self.until = until
        self.weight = weight
        self.through = base.through

    def __call__(self, x, parity, depth, other, goal):
        if depth >= self.until:
            return self.base(x, parity, depth, other, goal)
        v, l = self.delayed(x, parity, depth, other, goal)
        if self.weight == 1:
            return v, l
        a, b = self.base(x, parity, depth, other, goal)
        return torch.lerp(a, v, self.weight), torch.lerp(b, l, self.weight)


class FreeGuide:
    """All suggestions live in the 27-move beam, including the outer expert's."""

    def __init__(self, base, bounds, outer=None, bias=0.0):
        self.base = base
        self.bounds = bounds
        self.outer = outer
        self.bias = bias
        self.through = 100
        self.grouping = Collector(bounds.q.device)

    def __call__(self, x, parity, depth, other, goal):
        if depth < self.base.through:
            v, logits = self.base(x, parity, depth, other, goal)
        else:
            v, logits = other(x, goal)
        if self.bias and depth >= 14:
            # Distinct lower bounds for the four possible changes to the axes.
            # Penalize successors in the ranking only. Keep the weight finite.
            needs = self.bounds.needs(x, parity).float()
            loss = self.bias * min(1.0, (depth - 13) / 5) * needs
            v = v + 0.25 * loss.amin(1)
            logits = logits - loss.index_select(1, self.bounds.group)
        if self.outer is None or depth < 19:
            return v, logits
        ids = self.grouping.grouped(x).nonzero().flatten()
        if len(ids):
            # Centre colours change the feature encoding, never the beam state.
            # Even a parity failure here can still use wide turns to escape.
            part = x[ids]
            home = part[:, 5::16].argsort(1).gather(1, part.long()).byte()
            estimate, policy = self.outer(home)
            old = logits[ids, :18]
            # Preserve the log mass of outer turns vs. all nine wide turns.
            logits[ids, :18] = policy[:, :18].log_softmax(1) + old.logsumexp(
                1, keepdim=True
            )
            v[ids] = 0.25 * v[ids] + 0.75 * estimate
        return v, logits


class Profile:
    """Observe the beam before expansion. Never change which rows survive."""

    def __init__(self, bounds):
        self.bounds = bounds
        self.layers = {}
        self.ct = torch.as_tensor(CT, device=bounds.q.device)

    def __call__(self, x, paths):
        d = paths.shape[1]
        if d in (10, 14, 16, 18, 20, 22, 25, 29):
            # Use all centres in face order, independent of holding frame.
            centers = x.index_select(1, self.ct) % 3
            axes = centers.reshape(-1, 3, 8)
            grouped = (axes == axes[:, :, :1]).all((1, 2))
            spent = self.bounds.q[paths[:, 18:].long()].sum(1)
            self.layers[d] = torch.stack(
                (
                    torch.ones_like(spent).sum(),
                    grouped.sum(),
                    (spent > 0).sum(),
                    (spent > 3).sum(),
                )
            )


def run(args, states, cfg):
    from cuda444.pair_bench import Bridge, check
    from cuda444.stage import sync

    cube = Cube(Path("geometry.json"))
    lookup = Bridge(cube, args.extra)
    search = Paths(cube, PairNet.load(cube, Path("mixed.npz"), "cuda"), lookup, "cuda")
    check(search)
    first = guide(args.opening + ".npz")
    alternate = None
    if set(args.modes) & SWITCH.keys():
        alternate = MiddleGuide(guide("deferred.npz"), None, args.through)

    middle = guide("middle.npz") if "expert" in args.modes else None
    outer = (
        Net.load(Path("outer.npz"), "cuda", cube) if "outer" in cfg["weights"] else None
    )
    if outer is not None and torch.cuda.is_bf16_supported():
        for layer in outer.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.bfloat16()
        outer.eye = outer.eye.bfloat16()
    guides = {}
    for mode in args.modes:
        base: MiddleGuide | Switch = MiddleGuide(
            first, middle if mode == "expert" else None, args.through
        )
        if mode in SWITCH:
            base = Switch(base, alternate, *SWITCH[mode])
        use_outer = mode in ("hint", "expert")
        guides[mode] = FreeGuide(
            base,
            search.quota,
            outer if use_outer else None,
            args.bias if mode in ("soft", "expert") else 0.0,
        )

    def solve(state, name, warm=False):
        before = lookup.overflows
        profile = Profile(search.quota) if args.profile else None
        start = sync()
        word, stats = search.solve(
            state,
            mode="late" if name == "quota" or name in SWITCH else "forward",
            opening=guides[name],
            width=min(8192, args.width) if warm else args.width,
            hold=args.hold,
            limit=args.limit,
            deadline=start + args.seconds,
            diverse=args.diverse,
            opening_width=None if warm else args.opening_width,
            collect=profile,
        )
        elapsed = sync() - start
        if profile is not None:
            stats["layers"] = {str(d): v.tolist() for d, v in profile.layers.items()}
        if word is not None:
            cube.verify(state, word)
            _, used = inspect_word(cube, state, word, 18)
            if stats["late"] != used or (
                (name == "quota" or name in SWITCH) and used > 3
            ):
                raise ValueError("invalid late turn count")
        return dict(
            word=word,
            moves=None if word is None else len(word.split()),
            seconds=elapsed,
            overflows=lookup.overflows - before,
            **stats,
        )

    skip = existing(args.out, states, cfg)
    rng = np.random.default_rng(216827)
    warm = cube.apply(" ".join(cube.names[i] for i in rng.integers(27, size=90)))
    for k in args.modes:
        solve(warm, k, True)
    print("ready", torch.cuda.get_device_name(), cfg, flush=True)
    for i, state in enumerate(states):
        if i < skip:
            continue
        row = {"case": i + 1, "id": digest(state), "settings": cfg}
        shift = i % len(args.modes)
        for k in args.modes[shift:] + args.modes[:shift]:
            row[k] = solve(state, k)
        with args.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            i + 1,
            [
                (k, row[k]["moves"], row[k].get("late"), round(row[k]["seconds"], 3))
                for k in args.modes
            ],
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["quota", "free"])
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--opening", choices=("full", "deferred"), default="full")
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--opening-width", type=int)
    parser.add_argument("--limit", type=int, default=68)
    parser.add_argument("--through", type=int, default=29)
    parser.add_argument("--hold", type=int, choices=range(24), default=0)
    parser.add_argument("--extra", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--bias", type=float, default=1.5)
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--diverse", action="store_true")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    states = np.load(args.inputs, allow_pickle=False)[: args.count]
    if (
        states.ndim != 2
        or states.shape[1] != 96
        or states.dtype != np.uint8
        or not len(states)
        or (args.count is not None and len(states) != args.count)
        or len(set(args.modes)) != len(args.modes)
        or args.width < 1
        or (args.opening_width is not None and args.opening_width < args.width)
        or not 1 <= args.limit <= 99
        or not 15 <= args.through <= 99
        or not 0 <= args.bias <= 100
        or not 0 < args.seconds <= 600
    ):
        parser.error("invalid panel or search settings")
    names = [args.opening, "mixed"]
    if set(args.modes) & SWITCH.keys():
        if args.opening != "full":
            parser.error("combined guides require the original opening")
        names.append("deferred")
    if "expert" in args.modes:
        names.append("middle")
    if set(args.modes) & {"expert", "hint"}:
        names.append("outer")
    cfg = {k: v for k, v in vars(args).items() if k not in ("inputs", "out")}
    cfg["weights"] = {name: checksum(name + ".npz") for name in names}
    cfg["geometry"] = checksum("geometry.json")
    if not torch.cuda.is_available():
        parser.error("the bridge index requires CUDA")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args, states, cfg)


if __name__ == "__main__":
    main()
