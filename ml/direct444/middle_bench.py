"""Compare single-beam and multi-reduction searches from bare facelets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from finish import Beam
from learn import Net
from middle_search import Collector, MiddleGuide, Roots
from opening import Opening
from opening_bench import Guide, checksum, digest, existing
from pair_model import PairNet
from pair_search import Paths

MODES = ("control", "adapt", "long", "split", "hybrid")


def settings(modes, width, outer, through, folder=Path("."), middle="middle.npz"):
    return {
        "modes": list(modes),
        "width": width,
        "outer": outer,
        "through": through,
        "weights": {
            name: checksum(folder / (middle if name == "middle" else name + ".npz"))
            for name in ("teacher", "full", "middle", "outer")
        },
    }


def guide(path):
    model = Opening.load(path, "cuda")
    if torch.cuda.is_bf16_supported():
        for layer in model.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.bfloat16()
    return model


class Experiment:
    def __init__(self, cube, modes, middle="middle.npz"):
        from cuda444.look import Lookup
        from cuda444.pair_bench import Bridge
        from cuda444.stage import sync

        self.sync = sync
        self.cube = cube
        self.opening = guide("full.npz")
        self.middle = guide(middle)
        net = PairNet.load(cube, Path("teacher.npz"), "cuda")
        self.split = Paths(cube, net, Collector("cuda"), "cuda")
        if any(m in ("control", "adapt", "long") for m in modes):
            self.direct = Paths(cube, net, Bridge(cube, 1), "cuda")
        if any(m in ("hybrid", "split") for m in modes):
            self.finish = Beam(
                Lookup(cube, 9), Net.load(Path("outer.npz"), "cuda", cube)
            )

    def solve(self, state, mode, width, outer, through):
        start = self.sync()
        stop = start + 6.0
        out: dict = {}
        guide: Guide | MiddleGuide
        if mode in ("hybrid", "split"):
            visitor = Collector("cuda")
            guide = MiddleGuide(
                self.opening, self.middle if mode == "hybrid" else None, through, True
            )
            _, stats = self.split.solve(
                state,
                mode="late",
                width=width,
                limit=through,
                deadline=stop,
                opening=guide,
                collect=visitor.collect,
            )
            pool = None
            if visitor.layers:
                try:
                    pool = Roots(
                        self.cube, state, self.cube.start(state)[1], visitor.layers
                    )
                except ValueError as exc:
                    if str(exc) != "no valid reductions":
                        raise
            out.update(
                prefix_seconds=self.sync() - start,
                grouped=sum(len(x) for _, x, _ in visitor.layers),
                reductions=len(pool.rows) if pool else 0,
                first=pool.first if pool else None,
                depth=stats["depth"],
            )
            word = None
            if pool:
                for reverse in [True, False]:
                    limit = 52 if word is None else len(word.split()) - 1
                    found = self.finish.solve(
                        pool, outer, reverse, limit, deadline=stop
                    )
                    if found is not None:
                        word = found
        else:
            guide = (
                Guide(self.opening, 25)
                if mode == "control"
                else MiddleGuide(
                    self.opening, self.middle, 28 if mode == "long" else 25
                )
            )
            before = self.direct.lookup.overflows
            word, stats = self.direct.solve(
                state, mode="late", width=width, limit=76, opening=guide, deadline=stop
            )
            out.update(
                depth=stats["depth"],
                gap=stats.get("gap"),
                overflows=self.direct.lookup.overflows - before,
            )
        if word is not None:
            self.cube.verify(state, word)
        out.update(
            word=word,
            moves=None if word is None else len(word.split()),
            seconds=self.sync() - start,
        )
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--outer", type=int, default=131072)
    parser.add_argument("--through", type=int, default=29)
    parser.add_argument("--middle", type=Path, default=Path("middle.npz"))
    parser.add_argument("--input", type=Path, default=Path("inputs.npy"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    args = parser.parse_args()
    modes = args.modes
    if (
        len(set(modes)) != len(modes)
        or not 1 <= args.width <= 262144
        or not 1 <= args.outer <= 1048576
        or not 15 <= args.through <= 40
        or (args.count is not None and args.count < 1)
    ):
        parser.error("invalid modes or search limits")
    cfg = settings(modes, args.width, args.outer, args.through, middle=args.middle)
    states = np.load(args.input, allow_pickle=False)[: args.count]
    if not len(states) or states.shape != (len(states), 96) or states.dtype != np.uint8:
        parser.error("invalid positions")
    done = existing(args.out, states, cfg)
    if done == len(states):
        return
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA")
    cube = Cube(Path("geometry.json"))
    trial = Experiment(cube, modes, args.middle)
    warm = cube.apply(
        " ".join(
            cube.names[i] for i in np.random.default_rng(85576).integers(27, size=98)
        )
    )
    for k in modes:
        trial.solve(
            warm, k, min(args.width, 16384), min(args.outer, 65536), args.through
        )
    print("ready", torch.cuda.get_device_name(), cfg, flush=True)
    for i, state in enumerate(states):
        if i < done:
            continue
        row = {"case": i + 1, "id": digest(state), "settings": cfg}
        off = i % len(modes)
        for k in modes[off:] + modes[:off]:
            row[k] = trial.solve(state, k, args.width, args.outer, args.through)
        with args.out.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(
            i + 1,
            [
                (
                    k,
                    row[k]["moves"],
                    round(row[k]["seconds"], 3),
                    row[k].get("reductions"),
                )
                for k in modes
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
