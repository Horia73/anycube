"""Run reversible phase experiments on the same blind 5x5 inputs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from five import HOME, MOVES
from five_bench import digest
from five_bridge import OPEN, Bridge
from five_equator import WIDE_E, Equator
from five_relay import Relay
from five_slab import HALF, Expanded
from five_solve import load_solver
from five_stages import ACTIONS, E, H

# If b is retained, a small rewind lets the new search start inside it.
# Each character is a subgoal. Open edges may be combined with any route.
ROUTES = {
    "base": "abcpe",
    "split": "abspe",
    "joint": "adpe",
    "reopen": "abdpe",
    "back2": "abdpe",
    "back4": "abdpe",
    "back6": "abdpe",
    "reach": "are",
    "deep": "abre",
    "late": "abcre",
}


def recipe(mode):
    route, *suffix = mode.split("+")
    if route not in ROUTES or suffix not in (
        [],
        ["wide"],
        ["mask"],
        ["belt"],
        ["half"],
    ):
        raise ValueError(f"unknown search {mode}")
    keys = ROUTES[route]
    weights = ["geometry.json", "stages.npz", "outer.npz"]
    if suffix in (["half"], ["belt"]) and "p" not in keys:
        raise ValueError("the relaxed entry requires a P stage")
    for k in "sdr":
        if k in keys:
            weights.append("bridge-" + k + ".npz")
    if suffix:
        weights.append("equator.npz")
    return route, keys, suffix, weights


class Search(Relay):
    def __init__(self, base, models, mode):
        super().__init__(base.idx, dict(base.models), base.final)
        route, keys, suffix, _ = recipe(mode)
        self.route = route
        self.actions = {k: ACTIONS.get(k, H if k == "s" else OPEN) for k in keys}
        self.models.update(models)
        if suffix:
            self.models["e"] = models["equator"]
            self.actions["e"] = (
                E if suffix == ["mask"] else HALF if suffix == ["half"] else WIDE_E
            )
            if suffix in (["half"], ["belt"]):
                self.models["p"] = Expanded(
                    self.models["p"], self.idx.cube, self.actions["e"], 5
                )
        for k, moves in self.actions.items():
            self.allowed[k] = (
                self.idx.valid
                & torch.tensor(np.isin(MOVES, moves), device=self.idx.device)[None]
            )

    def rewind(self, source, steps):
        x, parity, paths, cost = source
        paths = paths.clone()
        rows = torch.arange(len(cost), device=cost.device)
        for _ in range(steps):
            col = (cost - 1).clamp_min(0)
            last = paths[rows, col].long()
            # Going farther would leave the R/L centre goal. Only undo
            # turns in the B move set, even when the path to B was short.
            mask = (cost > 0) & self.allowed["b"][-1, last.clamp_max(35)] & (last < 36)
            inv = self.idx.inv[last].clamp_max(35)
            x = torch.where(mask[:, None], x.gather(1, self.idx.moves[inv]), x)
            parity = parity ^ (mask.long() * self.odd[inv])
            paths[rows, col] = torch.where(mask, 36, last).byte()
            cost = cost - mask.long()
        return x, parity, paths, cost

    def transition(
        self, source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        if key == "d" and self.route.startswith("back"):
            source = self.rewind(source, int(self.route[-1]))
        if key == "r" and self.route == "late":
            # The input just passed C, so wing sign is even. Discard its
            # auxiliary labels rather than reading a label bit as parity.
            source = (source[0], torch.zeros_like(source[1]), *source[2:])
        result = super().transition(
            source, key, width, keep, extra, cap, stats, price, handoff
        )
        if result is None:
            stats["failed"] = key
        return result


def make_search(folder, base, mode):
    models = {}
    dev = base.idx.device
    for name in recipe(mode)[3][3:]:
        cls, key = (Equator, "e") if name == "equator.npz" else (Bridge, name[7])
        with np.load(folder / name, allow_pickle=False) as archive:
            model = cls.load(base.idx.cube, key, archive).to(dev)
        models["equator" if cls is Equator else key] = (
            model.bfloat16() if dev == "cuda" else model
        )
    return Search(base, models, mode)


def config(folder, mode, width, keep, inputs):
    return {
        "mode": mode,
        "width": width,
        "keep": keep,
        "sha": digest(inputs),
        "models": {k: digest(folder / k) for k in recipe(mode)[3]},
    }


def verify(rec, cfg, i, x, cube):
    if (
        rec["case"] != i
        or cfg != rec["config"]
        or hashlib.sha256(x.tobytes()).hexdigest() != rec["id"]
    ):
        raise ValueError("case or configuration mismatch")
    if rec["word"] is None:
        if rec["moves"] is not None or not rec.get("failed"):
            raise ValueError("unaccounted failure")
    else:
        if rec["moves"] != len(rec["word"].split()) or rec.get("failed"):
            raise ValueError("incorrect length")
        cube.verify(x, rec["word"])
    if rec["evals"] < 0 or not 0 <= rec["seconds"] < float("inf"):
        raise ValueError("invalid cost")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--inputs", type=Path, default=Path("blind.npy"))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--width", type=int, default=131072)
    parser.add_argument("--keep", type=int, default=4096)
    parser.add_argument("--modes", nargs="+", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(3)
    if not 0 < args.keep <= args.width or len(set(args.modes)) != len(args.modes):
        raise ValueError("invalid schedule")
    xs = np.load(args.inputs, allow_pickle=False)[: args.count]
    if (
        xs.dtype != np.uint8
        or xs.shape != (len(xs), 150)
        or not np.all(np.sort(xs, axis=1) == HOME)
        or not np.all(xs[:, 12::25] == HOME[12::25])
    ):
        raise ValueError("invalid input")
    common = load_solver(args.folder, args.device)
    cube = common.idx.cube
    existing = args.out.read_text().splitlines() if args.out.exists() else []
    solvers = [make_search(args.folder, common, k) for k in args.modes]
    configs = [
        config(args.folder, k, args.width, args.keep, args.inputs) for k in args.modes
    ]
    at = 0
    for i, x in enumerate(xs):
        # Rotate the order of the variants to spread warmup and thermal effects.
        for j0 in range(len(solvers)):
            j = (j0 + i) % len(solvers)
            solver, cfg = solvers[j], configs[j]
            if at < len(existing):
                verify(json.loads(existing[at]), cfg, i, x, cube)
            else:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                t = time.monotonic()
                r = solver.solve(
                    x,
                    width=args.width,
                    keep=args.keep,
                    extra=5,
                    labels=4,
                    frames=True,
                    shared=True,
                    price=0.9,
                    refine=True,
                )
                if args.device == "cuda":
                    torch.cuda.synchronize()
                r.update(
                    seconds=time.monotonic() - t,
                    case=i,
                    id=hashlib.sha256(x.tobytes()).hexdigest(),
                    config=cfg,
                )
                if r["word"] is None:
                    r.setdefault("failed", "z")
                verify(r, cfg, i, x, cube)
                with args.out.open("a") as out:
                    print(json.dumps(r, allow_nan=False), file=out)
                print(
                    i,
                    cfg["mode"],
                    r["moves"],
                    r.get("failed"),
                    round(r["seconds"], 3),
                    r["evals"],
                    *[r.get(k) for k in solver.actions],
                    flush=True,
                )
            at += 1
    if len(existing) > at:
        raise ValueError("extra entries")


if __name__ == "__main__":
    main()
