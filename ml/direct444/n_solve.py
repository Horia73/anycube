"""Lift one learned 5x5 reduction at a time, retaining alternative full cubes."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from five import CENTRES, HOME
from five_bench import digest
from five_solve import load_solver
from n_front import Front
from n_generic import Generic
from n_geometry import Geometry


class Orbits:
    def __init__(self, g, relay, front=None, bridge=None):
        self.g, self.relay, self.front = g, relay, front
        self.bridge = bridge
        self.device = relay.idx.device
        self.pad = len(g.perm)
        self.moves = torch.tensor(
            np.vstack((g.perm, np.arange(len(g.home)))), device=self.device
        )
        self.ct = torch.tensor(CENTRES, device=self.device)
        self.axes = torch.tensor(HOME[CENTRES] % 3, device=self.device)
        self.middle = torch.tensor(HOME[12::25], device=self.device)
        self.projections = {
            k: torch.tensor(g.project(k), device=self.device)
            for k in range(1, (g.n - 1) // 2)
        }

    def lift(self, x, paths, k):
        moves = torch.where(
            paths == 36, self.pad, torch.where(paths < 18, paths, paths + 18 * (k - 1))
        )
        for m in moves.T:
            x = x.gather(1, self.moves[m])
        return x, moves

    def reduce(self, batch, k, width, keep, stats, cap=40):
        r = self.relay if self.bridge is None else self.bridge
        full, prior, cost = batch
        dev = self.device
        x = full.index_select(1, self.projections[k])
        axes = x.index_select(1, self.ct) % 3
        partial = self.bridge is not None and r.route != "reopen"
        if partial:
            from six_routes import aligned_frames

            eligible = aligned_frames(axes, self.axes, r.frames, r.colors)
        else:
            eligible = r.frames[None].expand(len(x), -1)
        if not bool((x[:, 12::25] == self.middle).all()) or (
            not partial and not bool((axes == self.axes).all())
        ):
            raise ValueError(f"orbit {k} has unstaged centres")
        # Two or six axis choices for a single start. For a large pool, allocate
        # at least one frame to every source and bound C's label expansion.
        count = len(x)
        replicas = max(1, min(eligible.shape[1], 2048 // count))
        ids = torch.arange(count, device=dev).repeat_interleave(replicas)
        frames = eligible[ids, torch.arange(len(ids), device=dev) % eligible.shape[1]]
        base = cost[0]
        offset = cost[ids] - base
        paths = torch.full(
            (len(ids), cap * 3 + int(offset.max()) + 3),
            36,
            device=dev,
            dtype=torch.uint8,
        )
        paths[:, -3] = (ids // 256).byte()
        paths[:, -2] = ids.byte()
        paths[:, -1] = frames.byte()
        x, paths = r.reframe(x[ids], paths, frames)
        if partial and not bool(
            ((x.index_select(1, self.ct) % 3 == 1) == (self.axes == 1)).all()
        ):
            raise ValueError("misaligned projected centre axis")
        local = {"evals": 0}
        stats["orbits"][str(k)] = local
        if self.bridge is not None:
            signs = self.bridge.models["d"].wing_signs(x)
            source = (x, signs, paths, offset)
            stages = "dpe"
        else:
            source = r.labels((x, torch.zeros_like(ids), paths, offset), 4, local)
            stages = "cpe"
        for key in stages:
            source = r.transition(source, key, width, keep, 5, cap, local, 0.9)
            if source is None:
                stats["failed"] = f"{k}{key}"
                stats["evals"] += local["evals"]
                return None
        stats["evals"] += local["evals"]
        x, _, paths, cost = source
        ids = 256 * paths[:, -3].long() + paths[:, -2].long()
        x, paths = r.reframe(
            x, paths[:, : int(cost.max())], paths[:, -1].long(), undo=True
        )
        if k == 1:
            origin = torch.arange(len(x), device=dev)[:, None]
            hit = r.idx.solve(
                r.final,
                x,
                width,
                42,
                "plain",
                initial=(x, origin, cost + base),
                price=0.9,
                refine=True,
            )
            stats["evals"] += hit["evals"]
            if hit["word"] is None:
                stats["failed"] = "final"
                return None
            row = hit["origin"]
            end = r.idx.cube.moves(hit["word"])
            start = prior[ids[row]].tolist()
            seq = (
                [m for m in start if m != self.pad]
                + [m for m in paths[row].tolist() if m != 36]
                + end
            )
            if len(seq) != hit["moves"]:
                raise ValueError("prefix cost mismatch")
            stats.update(word=self.g.word(seq), moves=len(seq), tail=len(end))
            return None
        # The next projection depends on unobserved pieces. Always lift the
        # selected turn sequences back onto the full states first.
        pool = min(keep, 512, len(ids))
        ids = ids[:pool]
        full, moves = self.lift(full[ids], paths[:pool].long(), k)
        if not torch.equal(full.index_select(1, self.projections[k]), x[:pool]):
            raise ValueError("invalid projection after lifting")
        return full, torch.cat((prior[ids], moves), 1), cost[:pool] + base

    @torch.inference_mode()
    def solve(self, root, width, keep):
        if not 0 < keep <= 65535 or width < 1:
            raise ValueError("invalid beam or retained pool")
        stats: dict = {"evals": 0, "word": None, "moves": None, "orbits": {}}
        if self.front is not None:
            batch = self.front.prepare(root, width, keep, stats)
            if batch is None:
                return stats
        else:
            batch = (
                torch.tensor(root[None], device=self.device),
                torch.empty((1, 0), dtype=torch.long, device=self.device),
                torch.zeros(1, dtype=torch.long, device=self.device),
            )
        for k in reversed(self.projections):
            batch = self.reduce(batch, k, width, keep, stats)
            if batch is None:
                break
        if stats["word"] is not None:
            self.g.verify(root, stats["word"])
        return stats


def validate(row, config, g, i, root):
    if (
        row["config"] != config
        or row["case"] != i
        or row["id"] != hashlib.sha256(root.tobytes()).hexdigest()
    ):
        raise ValueError("config or root mismatch")
    if row["word"] is None:
        if row["moves"] is not None or not row.get("failed"):
            raise ValueError("unaccounted failure")
    else:
        if len(row["word"].split()) != row["moves"]:
            raise ValueError("length mismatch")
        g.verify(root, row["word"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--keep", type=int, default=1024)
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--first",
        type=int,
        default=0,
        help="first root index within the selected prefix",
    )
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--rescue", action="store_true")
    parser.add_argument("--variant", default="")
    parser.add_argument("--nx", default="", help="large-cube search options")
    parser.add_argument("--restarts", type=int, default=0, choices=range(11))
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()
    folder = args.folder
    if args.device == "cpu":
        torch.set_num_threads(3)
    weights = {
        name: digest(folder / name)
        for name in ("geometry.json", "stages.npz", "outer.npz")
    }
    relay = None if args.audit else load_solver(folder, args.device)
    existing = args.out.read_text().splitlines() if args.out.exists() else []
    current = 0
    for name in args.inputs:
        prefix = next(
            (mode for mode in ("full", "cut", "staged") if name.startswith(mode)), None
        )
        if prefix is None or not name[len(prefix) :].isdigit():
            raise ValueError("specify fullN, stagedN or cutN")
        full = prefix != "cut"
        n = int(name[len(prefix) :])
        g = Geometry(n)
        file = folder / f"{name}.npy"
        roots = np.load(file, allow_pickle=False)[: args.count]
        if (
            roots.ndim != 2
            or roots.dtype != np.uint8
            or roots.shape[1] != len(g.home)
            or not np.all(np.sort(roots, axis=1) == g.home)
        ):
            raise ValueError("invalid inputs")
        config = {
            "inputs": name,
            "sha": digest(file),
            "models": weights.copy(),
            "width": args.width,
            "keep": args.keep,
            "device": args.device,
        }
        model = folder / f"model{n}.npz"
        if args.restarts:
            if not full:
                raise ValueError("restarts require full inputs")
            config["restarts"] = args.restarts
        if args.rescue:
            if not full or n not in (6, 7):
                raise ValueError("rescue mode requires full6 or full7")
            config["rescue"] = True
        if full and n >= 8:
            for file_name in ("model6.npz", "model7.npz", "bands.npz"):
                config["models"][file_name] = digest(folder / file_name)
        elif full:
            config["models"][model.name] = digest(model)
        front: Front | Generic | None = None
        if relay is not None:
            if full and n >= 8:
                front = Generic(g, relay, folder, args.restarts)
                front.progress = n >= 30
            elif full:
                front = Front(g, relay, model, args.rescue, args.restarts)
        bridge = None
        if args.variant.startswith("flex-"):
            if args.inputs != ["full6"]:
                raise ValueError("the bridge experiment requires full6 alone")
            from six_routes import configure_bridge

            bridge = configure_bridge(folder, g, args.variant, config, front, relay)
        elif args.variant:
            if not full:
                raise ValueError("variant needs an unprepared root")
            from n_relax import configure

            configure(folder, g, args.variant, config, front)
        if relay is not None:
            if prefix == "staged":
                if isinstance(front, Generic):
                    front.staged = True
                elif isinstance(front, Front):
                    front.keys = front.keys.removeprefix("laub")
            if not args.nx:
                solver = Orbits(g, relay, front, bridge)
        if args.nx:
            if not full or bridge is not None:
                raise ValueError("NxN search needs a front and an unmodified relay")
            from nx_orbits import prepare

            solver = prepare(folder, g, front, relay, args.nx, config)
        if not 0 <= args.first < len(roots):
            raise ValueError("first root outside selected inputs")
        for i, root in enumerate(roots[args.first :], args.first):
            if current < len(existing):
                row = json.loads(existing[current])
                validate(row, config, g, i, root)
            elif args.audit:
                raise ValueError("missing cases")
            else:
                if "lift_seed" in config:
                    if not isinstance(front, Generic):
                        raise ValueError("depth controls require an NxN front")
                    token = hashlib.sha256(root.tobytes()).digest()[:8]
                    front.lift_seed = config["lift_seed"] + int.from_bytes(
                        token, "little"
                    )
                if args.device == "cuda":
                    torch.cuda.synchronize()
                start = time.monotonic()
                row = solver.solve(root, args.width, args.keep)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                row.update(
                    config=config,
                    id=hashlib.sha256(root.tobytes()).hexdigest(),
                    case=i,
                    seconds=time.monotonic() - start,
                )
                validate(row, config, g, i, root)
                with args.out.open("a") as out:
                    print(json.dumps(row), file=out)
                print(
                    name,
                    i,
                    row["moves"],
                    round(row["seconds"], 3),
                    row.get("failed"),
                    *[row.get(k) for k in "laubqr"],
                    flush=True,
                )
            current += 1
    if current < len(existing):
        raise ValueError("unexpected additional cases")
    print("checked", current, flush=True)


if __name__ == "__main__":
    main()
