"""Evaluate different opening banks with one fixed direct 4x4 search."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cube import Cube
from opening import Opening
from pair_model import PairNet
from pair_search import Paths

# A separate 15-turn control for each bank and a longer exploratory
# transition. Neither score constrains the goal or changes a legal move.
CONFIG = {
    "base": (None, 0, "late"),
    "synthetic": ("synthetic.npz", 15, "late"),
    "synthetic25": ("synthetic.npz", 25, "late"),
    "large25": ("large.npz", 25, "late"),
    "small": ("small.npz", 15, "late"),
    "medium": ("medium.npz", 15, "late"),
    "large": ("large.npz", 15, "late"),
    "shorter": ("shorter.npz", 15, "late"),
    "longer": ("longer.npz", 15, "late"),
    "full": ("full.npz", 15, "late"),
    "deferred": ("deferred.npz", 15, "late"),
    "extended": ("full.npz", 25, "late"),
    "repeat": ("full.npz", 25, "late"),
    "wide": ("full.npz", 25, "late"),
    "hold7": ("full.npz", 25, "late"),
    "hold13": ("full.npz", 25, "late"),
    "hold19": ("full.npz", 25, "late"),
    "free": ("full.npz", 15, "forward"),
    "direct": (None, 0, "forward"),
}


RESTARTS = {"hold7": 7, "hold13": 13, "hold19": 19}


def limits(key, width):
    return width * (4 if key == "wide" else 1), RESTARTS.get(key, 0)


class Guide:
    def __init__(self, specialist, through):
        self.specialist = specialist.eval()
        self.through = through

    def __call__(self, x, parity, depth, other, goal):
        q, w, policy = self.specialist(x, parity)
        if depth < 15:
            return 0.65 * q + 0.35 * w, policy
        # The earlier predictor has seen full-cube endings. Phase it in
        # gradually to break ties between paths with similar wing pairs.
        ratio = (depth - 14) / 12
        v, logits = other(x, goal)
        return (1 - ratio) * (0.35 * q + 0.65 * w) + ratio * v, (
            1 - ratio
        ) * policy + ratio * logits


class Observer:
    """Compare entire states at fixed depths. Never propose a solution."""

    radius = 0

    def __init__(self):
        self.targets = None
        self.matches = []
        self.depth = 0

    def reset(self, targets):
        self.targets = targets
        self.matches = []
        self.depth = 0

    def __call__(self, z, y, budget):
        if self.targets is None:
            raise ValueError("observer needs a target")
        if self.depth >= 3:
            self.matches.append((z == self.targets[self.depth - 1]).all(1).any())
        self.depth += 1
        return []


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def settings(modes, width, limit, seconds, trace):
    models = {k: checksum(CONFIG[k][0]) if CONFIG[k][0] else None for k in modes}
    return {
        "model": checksum("teacher.npz"),
        "openings": models,
        "modes": modes,
        "width": width,
        "limit": limit,
        "seconds": seconds,
        "cut": 18,
        "quota": 3,
        "extra": 1,
        "trace": trace,
        **(
            {"limits": {k: list(limits(k, width)) for k in modes}}
            if "wide" in modes or set(modes) & RESTARTS.keys()
            else {}
        ),
    }


def existing(path, states, config):
    count = 0
    if path.exists():
        for line in path.read_text().splitlines():
            obj = json.loads(line)
            if (
                count >= len(states)
                or obj["settings"] != config
                or obj["case"] != count + 1
                or obj["id"] != digest(states[count])
            ):
                raise ValueError("incompatible results")
            count += 1
    return count


def load_guides(modes, device):
    models = {}
    guides: dict[str, Guide | None] = {}
    for mode in modes:
        path, n, _ = CONFIG[mode]
        if path is None:
            guides[mode] = None
            continue
        if path not in models:
            model = Opening.load(path, device)
            if device == "cuda" and torch.cuda.is_bf16_supported():
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.bfloat16()
            models[path] = model
        guides[mode] = Guide(models[path], n)
    return guides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes", nargs="+", choices=list(CONFIG), default=["base", "full"]
    )
    parser.add_argument("--inputs", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--trace",
        type=Path,
        help="diagnostic only, compare against supplied prefix states",
    )
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--limit", type=int, default=76)
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    modes = args.modes
    if (
        len(set(modes)) != len(modes)
        or not 1 <= args.width <= 131072
        or not 1 <= args.limit <= 128
        or not math.isfinite(args.seconds)
        or args.seconds <= 0
    ):
        parser.error("invalid modes or search limits")
    if "wide" in modes and args.width > 32768:
        parser.error("wide uses four times the base width")
    if args.trace and set(modes) & RESTARTS.keys():
        parser.error("trace targets assume the original hold")
    cube = Cube(Path("geometry.json"))
    states = np.load(args.inputs, allow_pickle=False)
    if not len(states) or states.shape != (len(states), 96) or states.dtype != np.uint8:
        raise ValueError("invalid input states")
    trace = args.trace is not None
    if trace:
        targets = np.load(args.trace, allow_pickle=False)
        if (
            targets.shape != (len(states), args.limit, 96)
            or targets.dtype != np.uint8
            or not 3 <= args.limit <= 15
        ):
            raise ValueError("invalid reference states")
    cfg = settings(
        modes,
        args.width,
        args.limit,
        args.seconds,
        checksum(args.trace) if trace else None,
    )
    skip = existing(args.out, states, cfg)
    if skip == len(states):
        return
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA for the benchmark")
    lookup: Any
    if trace:
        observer = Observer()
        lookup = observer
    else:
        from cuda444.pair_bench import Bridge, check
        from cuda444.stage import sync

        lookup = Bridge(cube, 1)
    search = Paths(
        cube, PairNet.load(cube, Path("teacher.npz"), "cuda"), lookup, "cuda"
    )
    guides = load_guides(modes, "cuda")
    if not trace:
        check(search)
        rng = np.random.default_rng(216827)
        warm = cube.apply(" ".join(cube.names[i] for i in rng.integers(27, size=90)))
        for k in modes:
            search.solve(
                warm,
                mode=CONFIG[k][2],
                width=min(args.width, 8192),
                limit=39,
                opening=guides[k],
            )
    print("ready", torch.cuda.get_device_name(), cfg, flush=True)
    for i, state in enumerate(states):
        if i < skip:
            continue
        row = {"case": i + 1, "id": digest(state), "settings": cfg}
        shift = i % len(modes)
        for k in modes[shift:] + modes[:shift]:
            if trace:
                observer.reset(torch.tensor(targets[i], device="cuda"))
                search.solve(
                    state,
                    mode=CONFIG[k][2],
                    width=limits(k, args.width)[0],
                    limit=args.limit,
                    opening=guides[k],
                )
                if observer.depth != args.limit + 1:
                    raise RuntimeError("trace truncated")
                row[k] = torch.stack(observer.matches).int().tolist()
                continue
            before = lookup.overflows
            start = sync()
            word, stats = search.solve(
                state,
                mode=CONFIG[k][2],
                width=limits(k, args.width)[0],
                hold=limits(k, args.width)[1],
                limit=args.limit,
                opening=guides[k],
                deadline=start + args.seconds,
            )
            elapsed = sync() - start
            moves = None if word is None else len(word.split())
            row[k] = dict(
                word=word,
                moves=moves,
                seconds=elapsed,
                overflows=lookup.overflows - before,
                **stats,
            )
        with args.out.open("a") as out:
            print(json.dumps(row, allow_nan=False), file=out)
        print(
            i + 1,
            [(k, sum(row[k]) if trace else row[k]["moves"]) for k in modes],
            flush=True,
        )


if __name__ == "__main__":
    main()
