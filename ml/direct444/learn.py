"""Distance and inverse-move supervision from fresh 4x4 walks, optionally mixed with solved paths."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, ANCHOR, INVERSE, SOLVED, Cube
from torch import Tensor, nn
from torch.nn import functional as F


class Relations(nn.Module):
    """Same-colour pairs on each face and pairs of pieces sharing a rotation."""

    size = 6 * 120 + 496
    stickers: Tensor
    offset: Tensor
    lookup: Tensor
    pairs: Tensor

    def __init__(self, cube: Cube):
        super().__init__()
        # Two stickers belong to the same piece iff the same physical turns
        # move them. On the 4x4 this includes both outer and wide turns.
        membership = cube.raw[::3].T != np.arange(96)[:, None]
        _, labels = np.unique(membership, axis=0, return_inverse=True)
        pieces = [np.flatnonzero(labels == i) for i in np.unique(labels)]
        if sorted(map(len, pieces)) != [1] * 24 + [2] * 24 + [3] * 8:
            raise ValueError("unexpected 4x4 piece geometry")
        # Two ordered stickers uniquely identify a corner's or wing's
        # rotation relative to home. A single centre has no such rotation.
        sites = np.stack([piece[:2] for piece in pieces if len(piece) > 1])
        colors = SOLVED[cube.frames[:, sites]]
        codes = 6 * colors[:, :, 0] + colors[:, :, 1]
        table = np.full((32, 36), 24, dtype=np.uint8)
        table[np.arange(32), codes] = np.arange(24)[:, None]
        if not ((table != 24).sum(1) == 24).all():
            raise ValueError("ambiguous piece orientation")
        self.register_buffer("stickers", torch.tensor(sites.T.copy()), persistent=False)
        self.register_buffer("offset", torch.arange(32) * 36, persistent=False)
        self.register_buffer(
            "lookup", torch.from_numpy(table.ravel()), persistent=False
        )
        face = np.asarray(np.triu_indices(16, 1))
        pairs = np.concatenate(
            [face + 16 * i for i in range(6)]
            + [96 + np.asarray(np.triu_indices(32, 1))],
            axis=1,
        )
        self.register_buffer("pairs", torch.tensor(pairs), persistent=False)

    def rotations(self, states: Tensor) -> Tensor:
        code = 6 * states.index_select(1, self.stickers[0]) + states.index_select(
            1, self.stickers[1]
        )
        return self.lookup[self.offset + code]

    def forward(self, states: Tensor) -> Tensor:
        labels = torch.cat((states, self.rotations(states)), dim=1)
        return labels.index_select(1, self.pairs[0]) == labels.index_select(
            1, self.pairs[1]
        )


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Linear(width, width, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x + self.layers(x))


class Net(nn.Module):
    eye: Tensor
    paint: Tensor

    def __init__(
        self,
        width: int,
        blocks: int,
        relations: Cube | None = None,
        *,
        centre_frame: Cube | None = None,
    ):
        super().__init__()
        self.width, self.blocks = width, blocks
        self.relations = Relations(relations) if relations is not None else None
        self.centre_frame = centre_frame is not None
        if centre_frame is not None:
            # Two adjacent reference centres fix a colour frame when the
            # centres are uniform. Else the lookup still gives a permutation.
            # Only the model input changes. Search always uses all 96 stickers.
            lut = np.tile(np.arange(6, dtype=np.uint8), (36, 1))
            for colors in centre_frame.colors:
                lut[6 * int(colors[0]) + int(colors[1])] = np.argsort(colors)
            self.register_buffer("paint", torch.from_numpy(lut), persistent=False)
        features = 576 + (Relations.size if self.relations is not None else 0)
        self.register_buffer("eye", torch.eye(6), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(features, width, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            *(Block(width) for _ in range(blocks)),
        )
        self.head = nn.Linear(width, 28)

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        if self.centre_frame:
            pair = states[:, 5].long() * 6 + states[:, 21]
            states = self.paint[pair].gather(1, states.long())
        x = self.eye[states.long()].flatten(1)
        if self.relations is not None:
            x = torch.cat((x, self.relations(states).to(x.dtype)), dim=1)
        out = self.head(self.body(x)).float()
        return out[:, 0] * 8 + 16, out[:, 1:]

    @torch.no_grad()
    def initialize(self, source: "Net") -> None:
        """Expand a trained network without discarding its current predictions."""
        if (
            self.width not in (source.width, 2 * source.width)
            or self.blocks < source.blocks
        ):
            raise ValueError("use the same or double width and at least as many blocks")
        if self.relations is None and source.relations is not None:
            raise ValueError("cannot remove piece relations from a trained model")
        if self.centre_frame != source.centre_frame:
            raise ValueError("cannot change the colour frame of a trained model")
        target = self.state_dict()
        for key, weight in source.state_dict().items():
            if (
                key == "body.0.weight"
                and self.relations is not None
                and source.relations is None
            ):
                weight = F.pad(weight, (0, Relations.size))
            if self.width != source.width:
                if weight.ndim and key.startswith("body."):
                    weight = torch.cat((weight, weight), dim=0)
                if weight.ndim == 2 and key != "body.0.weight":
                    # The repeated channels start identical. Opposite perturbations
                    # cancel in the forward pass but give different gradients.
                    half = weight * 0.5
                    delta = torch.randn_like(half) * (0.1 * half.std(unbiased=False))
                    weight = torch.cat((half + delta, half - delta), dim=1)
            target[key].copy_(weight)
        # All residual inputs are nonnegative. Setting the final BN scale
        # and bias to zero makes a new residual block the identity.
        for i in range(source.blocks, self.blocks):
            block = self.body[3 + i]
            assert isinstance(block, Block)
            norm = block.layers[-1]
            assert isinstance(norm, nn.BatchNorm1d)
            norm.weight.zero_()
            norm.bias.zero_()

    def export(self, file: Path) -> None:
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                width=self.width,
                blocks=self.blocks,
                relations=self.relations is not None,
                centre_frame=self.centre_frame,
                **{k: v.cpu().numpy() for k, v in self.state_dict().items()},
            )
        tmp.replace(file)

    @staticmethod
    def load(file: Path, device: str, cube: Cube | None = None) -> "Net":
        # No pickle or Python code is needed to read weights from a rented GPU.
        with np.load(file, allow_pickle=False) as arrays:
            width, blocks = int(arrays["width"]), int(arrays["blocks"])
            if not (1 <= width <= 4096 and 0 <= blocks <= 32):
                raise ValueError("bad model size")
            use_relations = bool(arrays.get("relations", False))
            centre_frame = bool(arrays.get("centre_frame", False))
            if (use_relations or centre_frame) and cube is None:
                raise ValueError("this model requires the cube geometry")
            net = Net(
                width,
                blocks,
                cube if use_relations else None,
                centre_frame=cube if centre_frame else None,
            )
            net.load_state_dict(
                {k: torch.from_numpy(arrays[k]) for k in net.state_dict()}
            )
        return net.eval().to(device)


class Walks:
    """Canonical walks in reverse order, so the labels obey the search's move mask."""

    def __init__(
        self,
        cube: Cube,
        device: str,
        outer_start: int = 0,
        *,
        outer_only: bool = False,
        varied: bool = False,
    ):
        self.device = "cuda" if device == "cuda" else "cpu"
        if varied and (outer_start or outer_only):
            raise ValueError("varied walks require all turns throughout the walk")
        self.varied = varied
        if outer_only and outer_start:
            raise ValueError("choose either mixed or outer-only walks")
        # A reduced cube's centres fix its frame throughout the finish.
        turns = cube.raw[:18] if outer_only else cube.perm
        self.perm = torch.tensor(turns, dtype=torch.long, device=self.device)
        self.solved = torch.tensor(SOLVED, device=self.device)
        self.inverse = torch.tensor(INVERSE, device=self.device)
        rows = np.vstack((ALLOWED[:27].T, ALLOWED[-1]))
        # Respect the mask after reversing the walk, including the first
        # step where there is no previous turn. Use a multiple of all row sizes.
        if outer_only:
            rows = rows[:, :18]
        self.period = 180 if outer_only else 1512
        self.next = torch.tensor(
            np.stack([np.resize(np.flatnonzero(row), self.period) for row in rows]),
            device=self.device,
        )
        self.outer_start = outer_start
        if outer_start or varied:
            if outer_start < 0:
                raise ValueError("negative outer start")
            # 7560 is divisible by all unrestricted, outer-only and
            # wide-only successor counts for a run of outer turns.
            kinds = [rows, rows & (np.arange(27) < 18), rows & (np.arange(27) >= 18)]
            self.mixed = torch.tensor(
                np.stack(
                    [
                        [np.resize(np.flatnonzero(row), 7560) for row in mask]
                        for mask in kinds
                    ]
                ),
                device=self.device,
            )

    def draw(
        self, trajectories: int, depth: int, seed: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        dev = self.device
        g = torch.Generator(device=dev).manual_seed(seed)
        if self.outer_start > depth:
            raise ValueError("outer start exceeds walk depth")
        choices = torch.randint(
            7560 if self.outer_start or self.varied else self.period,
            (depth, trajectories),
            generator=g,
            device=dev,
        )
        if self.outer_start:
            # A quarter of walks remain unrestricted for the direct search.
            # Others begin with a random number of outer turns from solved.
            boundary = torch.randint(
                self.outer_start, depth + 1, (trajectories,), generator=g, device=dev
            )
            boundary[::4] = -1
        if self.varied:
            # Mix unrestricted walks with walks in which wide moves become
            # gradually more likely farther from the goal. The near-goal
            # probability is sampled independently for each walk. Neither
            # move family is ever forbidden at a particular distance.
            slope = torch.arange(depth, device=dev)[:, None] / max(1, depth - 1)
            start = 0.035 + 0.19 * torch.rand(trajectories, generator=g, device=dev)
            p = start + (1 / 3 - start) * slope
            wide = torch.rand((depth, trajectories), generator=g, device=dev) < p
            kinds = wide.long() + 1
            kinds[:, ::2] = 0
        x = self.solved.expand(trajectories, 96)
        m = torch.full((trajectories,), 27, device=dev)
        examples, labels = [], []
        for i, pick in enumerate(choices.unbind()):
            if self.varied:
                m = self.mixed[kinds[i], m, pick]
            elif self.outer_start:
                kind = boundary.gt(i).long() + 2 * boundary.eq(i).long()
                m = self.mixed[kind, m, pick]
            else:
                m = self.next[m, pick]
            x = x.gather(1, self.perm[m])
            examples.append(x)
            labels.append(self.inverse[m])
        d = torch.arange(1, depth + 1, device=dev).repeat_interleave(trajectories)
        return torch.cat(examples), d, torch.cat(labels)


def replay(
    cube: Cube, file: Path, device: str, holds: int = 1
) -> tuple[Tensor, Tensor, Tensor]:
    """Accept only verified improvements on training walks. No benchmark inputs."""
    if not 1 <= holds <= len(cube.frames):
        raise ValueError("invalid number of replay holds")
    states, steps, depths, actions = [], [], [], []
    for line in file.read_text().splitlines():
        scramble, word = line.split("\t")
        st = cube.apply(scramble)
        cube.verify(st, word)
        moves = word.split()
        if len(moves) >= len(scramble.split()):
            continue
        states.append(st)
        for i, name in enumerate(moves):
            steps.append(len(states) - 1)
            depths.append(len(moves) - i)
            actions.append(cube.names.index(name))
            st = cube.apply(name, st)
            states.append(st)
    if not steps:
        raise ValueError("no improved paths in replay")
    raw = np.stack(states)
    rows = np.arange(len(raw))
    src = np.asarray(steps)
    physical = np.asarray(actions)
    inverse = np.argsort(cube.colors, axis=1)
    examples, labels = [], []
    for hold in range(holds):
        # Apply the same spatial and colour change to both ends of each
        # transition, then put the DBL corner back on its anchor.
        held = inverse[hold].astype(np.uint8)[raw[:, cube.frames[hold]]]
        fits = (held[:, cube.frames[:, ANCHOR]] == SOLVED[ANCHOR]).all(2)
        if not (fits.sum(1) == 1).all():
            raise ValueError("invalid replay anchor")
        fix = fits.argmax(1)
        canonical = held[rows[:, None], cube.frames[fix]]
        frame = cube.compose[hold, fix[src]]
        face = inverse[frame, physical // 3 % 6]
        # Opposite wide turns differ only by a free change of hold.
        action = np.where(physical < 18, face, 6 + face % 3) * 3 + physical % 3
        here = canonical[src]
        after = here[np.arange(len(src))[:, None], cube.perm[action]]
        if not np.array_equal(after, canonical[src + 1]):
            raise ValueError("incorrect replay action")
        examples.append(here)
        labels.append(action)
    return (
        torch.tensor(np.concatenate(examples), device=device),
        torch.tensor(np.tile(depths, holds), device=device),
        torch.tensor(np.concatenate(labels), device=device),
    )


def distance_loss(value: Tensor, depth: Tensor, upper_bounds: int) -> Tensor:
    """Replayed lengths bound distance from above. Never raise an estimate to a bound."""
    residual = (value - depth) / 8
    if upper_bounds:
        residual = torch.cat((residual[:upper_bounds].relu(), residual[upper_bounds:]))
    return residual.square().mean()


def train(args: argparse.Namespace) -> None:
    begin = time.monotonic()
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA. Use search.py for CPU evaluation.")
    device = "cuda"
    if (
        args.batch < 2
        or min(args.steps, args.depth, args.chunk, args.every, args.width) < 1
    ):
        raise ValueError("positive settings and batch >= 2 required")
    if args.replay and not 2 <= args.replay_divisor <= args.batch:
        raise ValueError("invalid replay divisor")
    if args.replay_bounds and not args.replay:
        raise ValueError("replay bounds require verified replay data")
    n_replay = args.batch // args.replay_divisor if args.replay else 0
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    cube = Cube(args.geometry)
    data = Walks(
        cube, device, args.outer_start, outer_only=args.outer_only, varied=args.varied
    )
    extra = (
        replay(cube, args.replay, device, args.replay_holds) if args.replay else None
    )
    net = Net(
        args.width,
        args.blocks,
        cube if args.relations else None,
        centre_frame=cube if args.centre_frame else None,
    ).to(device)
    optim = torch.optim.AdamW(
        net.parameters(),
        lr=args.lr,
        weight_decay=0.01,
        fused=True,
        capturable=args.graph,
    )
    start = 0
    config = {
        k: getattr(args, k)
        for k in ("width", "blocks", "batch", "chunk", "depth", "seed", "lr", "policy")
    }
    if args.relations:
        config["relations"] = True
    if args.varied:
        config["varied"] = True
    if args.outer_only:
        config["outer_only"] = True
    if args.outer_start:
        config["outer_start"] = args.outer_start
    if args.centre_frame:
        config["centre_frame"] = True
    if args.replay:
        config.update(
            replay_sha256=hashlib.sha256(args.replay.read_bytes()).hexdigest(),
            replay_holds=args.replay_holds,
            replay_bounds=args.replay_bounds,
            replay_divisor=args.replay_divisor,
        )
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ck["config"] != config:
            raise ValueError("resume configuration differs")
        net.load_state_dict(ck["net"])
        optim.load_state_dict(ck["optim"])
        start = ck["step"]
    elif args.init:
        net.initialize(Net.load(args.init, device, cube))
    if start >= args.steps:
        raise ValueError("steps must exceed resume step")
    validation = tuple(
        x.to(device) for x in data.draw(128, args.depth, 100_000_007 + args.seed)
    )
    amp = device == "cuda" and torch.cuda.is_bf16_supported()

    def report(**items: object) -> None:
        line = json.dumps(items, allow_nan=False)
        print(line, flush=True)
        with (args.out / "train.jsonl").open("a") as log:
            print(line, file=log)

    report(
        **config,
        device=device,
        bf16=amp,
        graph=args.graph,
        steps=args.steps,
        start=start,
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        parameters=sum(p.numel() for p in net.parameters()),
        replay_examples=len(extra[0]) if extra is not None else 0,
    )
    loss_buf = torch.zeros((), device=device)
    # Capture the fixed-shape update only. Walks, LR schedule, validation and
    # checkpoints stay outside the graph. Warm up on the same side stream.
    rate = torch.tensor(args.lr, device=device)
    graph = torch.cuda.CUDAGraph() if args.graph else None
    if graph is not None:
        for group in optim.param_groups:
            group["lr"] = rate
            group["capturable"] = True
    xb = torch.empty((args.batch, 96), dtype=torch.uint8, device=device)
    db = torch.empty(args.batch, dtype=torch.long, device=device)
    mb = torch.empty_like(db)

    def update(x: Tensor, d: Tensor, m: Tensor) -> None:
        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            value, logits = net(x)
            dist = distance_loss(value, d, n_replay if args.replay_bounds else 0)
            loss = dist + args.policy * F.cross_entropy(logits, m)
        loss.backward()
        optim.step()
        loss_buf.add_(loss.detach())

    prev = start
    for step in range(start + 1, args.steps + 1):
        offset = (step - 1) % args.chunk
        if offset == 0 or step == start + 1:
            seed = args.seed + step - 1 - offset
            samples = data.draw(
                math.ceil(args.batch * args.chunk / args.depth), args.depth, seed
            )
            g = torch.Generator(device=data.device).manual_seed(seed + 2**32)
            order = torch.randperm(len(samples[0]), generator=g, device=data.device)
        ids = order[offset * args.batch : (offset + 1) * args.batch]
        x, d, m = (t[ids].to(device) for t in samples)
        if extra is not None:
            pick = torch.randint(
                len(extra[0]),
                (n_replay,),
                generator=torch.Generator().manual_seed(args.seed + step),
            ).to(device)
            for dst, source in zip((x, d, m), extra):
                dst[:n_replay] = source[pick]
        warm = min(500, max(1, args.steps // 10))
        scale = min(step / warm, 1.0) * (
            0.55 + 0.45 * math.cos(math.pi * step / args.steps)
        )
        if graph is None:
            for group in optim.param_groups:
                group["lr"] = args.lr * scale
            update(x, d, m)
        else:
            rate.fill_(args.lr * scale)
            xb.copy_(x)
            db.copy_(d)
            mb.copy_(m)
            if step - start <= 10:
                update(xb, db, mb)
            else:
                if step - start == 11:
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        update(xb, db, mb)
                graph.replay()
        stop = bool(args.seconds and time.monotonic() - begin >= args.seconds)
        if step % args.every == 0 or step == args.steps or stop:
            net.eval()
            with torch.no_grad():
                states, depths, actions = validation
                estimates, logits = net(states)
                error = (estimates - depths).abs().mean().item()
                top1 = (logits.argmax(1) == actions).float().mean().item()
            elapsed = time.monotonic() - begin
            report(
                step=step,
                seconds=round(elapsed, 3),
                samples=step * args.batch,
                states_per_second=round((step - start) * args.batch / elapsed),
                loss=loss_buf.item() / (step - prev),
                walk_mae=error,
                move_accuracy=top1,
            )
            loss_buf.zero_()
            prev = step
            tmp = args.out / "resume.tmp"
            torch.save(
                {
                    "net": net.state_dict(),
                    "optim": optim.state_dict(),
                    "step": step,
                    "config": config,
                },
                tmp,
            )
            tmp.replace(args.out / "resume.pt")
            net.export(args.out / "weights.npz")
            net.train()
            if stop:
                break


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for key, default in {
        "seed": 444,
        "steps": 10000,
        "seconds": 0,
        "batch": 4096,
        "chunk": 32,
        "width": 768,
        "blocks": 4,
        "depth": 40,
        "every": 500,
    }.items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument(
        "--graph", action="store_true", help="replay optimizer steps in a CUDA graph"
    )
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--policy", type=float, default=0.15)
    p.add_argument(
        "--varied",
        action="store_true",
        help="mix unrestricted and gradually changing wide-turn frequencies",
    )
    p.add_argument(
        "--outer-only",
        action="store_true",
        help="train on outer turns in the fixed centre frame",
    )
    p.add_argument(
        "--outer-start",
        type=int,
        default=0,
        help="start 3/4 of walks from solved with at least this many outer turns",
    )
    p.add_argument(
        "--centre-frame",
        action="store_true",
        help="express input colours relative to two reference centres",
    )
    p.add_argument(
        "--relations",
        action="store_true",
        help="compare face colours and piece rotations",
    )
    p.add_argument("--replay", type=Path)
    p.add_argument("--replay-holds", type=int, default=1, choices=range(1, 25))
    p.add_argument(
        "--replay-bounds",
        action="store_true",
        help="use one-sided loss on replay distances",
    )
    p.add_argument(
        "--replay-divisor",
        type=int,
        default=8,
        help="sample 1/N of each minibatch from replay",
    )
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--init", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.graph and torch.cuda.is_available():
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
