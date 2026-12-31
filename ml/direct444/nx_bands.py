"""Use otherwise interchangeable physical cut depths to prepare the next band.

When the virtual rows are a and a+1 and the column is b, every cut from
a+1 through b-1 projects to exactly the same three-layer move. Deeper
columns already joined in these rows see no difference. Earlier row pairs
are carried together by all these cuts. On column b-1, however, there are
two different moves. Branch on this choice without paying another turn.
"""

import argparse
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from n_band import bands
from n_generic import Generic, layers, steps
from n_geometry import Geometry


@lru_cache(maxsize=4)
def transport(device):
    """Permutations on the 96 contacts with the next column, a closed set."""
    g = Geometry(9)
    sites = bands(g)[:, (0, 2)].ravel()
    inverse = np.full(len(g.home), -1)
    inverse[sites] = np.arange(len(sites))
    moves = inverse[g.perm[:, sites]]
    if np.any(moves < 0):
        raise ValueError("next-band contacts do not form complete orbits")
    return (
        torch.tensor(sites, device=device),
        torch.tensor(np.vstack((moves, np.arange(len(sites)))), device=device),
        torch.tensor(
            np.random.default_rng(6251).integers(
                1, 2**61, size=len(sites), dtype=np.int64
            ),
            device=device,
        ),
    )


def assignments(paths, a, b, pad, variants):
    """Enumerate short binary choices and sample longer sets reproducibly."""
    dev = paths.device
    flexible = (paths // 18 == a + 1) & (paths != pad)
    # A long row can contain more choices than fit in an integer. In
    # that case freeze the earliest cuts and vary only the last 60.
    slots = flexible.cumsum(1) - 1
    count = flexible.sum(1)
    slots -= (count - 60).clamp_min(0)[:, None]
    flexible &= slots >= 0
    count = count.clamp_max(60)
    # The zero mask is the unmodified physical sequence.
    which = torch.arange(variants, device=dev)
    owner, choice = (which[None] < (1 << count[:, None])).nonzero(as_tuple=True)
    # Spread the capped cases across the whole word, including its last cut.
    large = (1 << count[owner]) > variants
    mask = torch.where(
        large & (choice > 0),
        (choice * 0x4F1BBCDC9E3779B1 + owner * 0x1DB49F3A045D9F3B)
        & ((1 << count[owner]) - 1),
        choice,
    )
    change = ((mask[:, None] >> slots[owner].clamp_min(0)) & 1).bool()
    moved = paths[owner] + 18 * (b - 2 - a) * (change & flexible[owner]).long()
    return owner, choice, moved


def project_moves(paths, a, b, pad):
    """Restrict physical turns to the next band's two off-centre orbits."""
    depth = paths // 18
    projected = (depth >= a).long() + (depth > a).long() + (depth >= b - 1).long()
    return torch.where(paths == pad, 72, 18 * projected + paths % 18)


def replay(x, paths, moves, pad, reverse=False):
    if reverse:
        paths = torch.where(paths == pad, pad, paths // 3 * 3 + 2 - paths % 3).flip(1)
    for m in paths.T:
        x = x.gather(1, moves[m])
    return x


def alternatives(front, full, suffix, a, b, variants):
    """Lift in two projected orbits. The other model input cells stay fixed."""
    dev = full.device
    pad = front.pad
    sites, moves, weights = transport(dev)
    which = layers(front.g.n, a, a + 1, b - 1, middle=True)
    select = torch.tensor(front.g.grid[:, which][:, :, which].ravel(), device=dev)
    x = full.index_select(1, select)
    # The virtual middle on even cubes can stand for two distinct physical
    # columns in the old path. Never try to rewind it through a six/eight
    # layer cut. Only undo the cells whose orbit includes column b-1.
    start = replay(
        x.index_select(1, sites), project_moves(suffix, a, b, pad), moves, 72, True
    )
    owner, choice, paths = assignments(suffix, a, b, pad, variants)
    y = replay(start[owner], project_moves(paths, a, b, pad), moves, 72)
    # The next model cannot distinguish two alternatives with the same cells.
    key = (y * weights).sum(1) + owner * 0x1DB49F3A993
    keys, at = key.sort(stable=True)
    unique = torch.ones_like(keys, dtype=torch.bool)
    unique[1:] = (keys[1:] != keys[:-1]) | (owner[at[1:]] != owner[at[:-1]])
    use = at[unique].sort().values
    owner, choice, paths = owner[use], choice[use], paths[use]
    projected = x[owner]
    projected[:, sites] = y[use]
    return owner, choice, paths, projected


@lru_cache(maxsize=4)
def next_triples(device):
    return torch.tensor(bands(Geometry(9)).ravel(), device=device)


def choose_lifts(rank, choices, size, selector, seed, projected, price):
    """Intervene only at selection. All arms pay for the network evaluation.

    The geometric control counts the non-monochrome triples in each of
    the two rows. Four extra broken triples cost one unit in its ranking.
    No ranking term changes the paid length of the physical path.
    """
    if selector == "learned":
        score = rank[choices]
    elif selector in ("random", "geometry"):
        generator = torch.Generator(device=choices.device).manual_seed(seed)
        draw = torch.rand(len(choices), device=choices.device, generator=generator)
        if selector == "random":
            score = draw
        else:
            cells = next_triples(projected.device)
            strips = projected.index_select(1, cells).view(-1, 48, 3)
            broken = (strips[:, :, 1:] != strips[:, :, :1]).any(2).sum(1)
            score = (4 * price[choices] + broken[choices]).float() + draw
    else:
        raise ValueError("unknown depth selector")
    return choices[score.topk(size, largest=False).indices]


def lift(
    front,
    source,
    result,
    key,
    which,
    stats,
    variants=16,
    copies=2,
    history=0,
    selector="learned",
):
    """Postprocess Generic.step output. Always retain its original survivors."""
    if result is None or key not in ("8", "9"):
        return result
    a, _, b = which[1:4]
    if b < a + 3 or copies < 1:
        return result
    if history < 0:
        raise ValueError("history must be nonnegative")
    if not 1 <= variants <= 256:
        raise ValueError("expected 1..256 alternate depth assignments")
    full, paths, cost, frames = result
    first = source[1].shape[1]
    if history:
        # Revisit shallow cuts from previous matches in this same row.
        # All those earlier bands contain only columns deeper than b.
        # Reset when a new row starts or a search is restarted.
        prior_a, prior_b, starts = getattr(front, "_lift_history", (None, None, []))
        if a != prior_a or b + 1 != prior_b:
            starts = []
        starts = [*starts[-history:], first]
        front._lift_history = a, b, starts
        first = starts[0]
    suffix = paths[:, first:]
    owner, choice, lifted, projected = alternatives(front, full, suffix, a, b, variants)
    if len(owner) == len(cost):
        return result
    model = front.engines[9].models["9"]
    values = []
    for part in projected.split(32768):
        zeros = cost.new_zeros(len(part))
        value, _ = model(part, zeros)
        values.append(value.masked_fill(model.done(part, zeros), 0.0))
    stats["evals"] += len(owner)
    value = torch.cat(values)
    baseline = value[choice == 0]
    # Keep good continuations from any start. Reward a substantial improvement
    # without erasing the price of reaching a more expensive incoming row.
    rank = value + 0.9 * (cost[owner] - cost[0]) - 0.15 * (baseline[owner] - value)
    choices = (choice > 0).nonzero().flatten()
    size = min(copies * len(cost), len(choices), 65535 - len(cost))
    if size <= 0:
        return result
    serial = len(stats.get("band_lifts", []))
    seed = (getattr(front, "lift_seed", 5171401) + 1000003 * serial + 1009 * a + b) % (
        1 << 63
    )
    use = choose_lifts(rank, choices, size, selector, seed, projected, cost[owner])
    if selector != "learned":
        stats.setdefault("lift_control", []).append([a, b, seed, len(choices), size])
    parent, moves = owner[use], lifted[use]
    roots = replay(full, suffix, front.moves, front.pad, True)
    grown = replay(roots[parent], moves, front.moves, front.pad)
    trace = torch.cat((paths[parent, :first], moves), 1)
    # Check every chosen lift at the active cut, including on even cubes.
    select = torch.tensor(front.g.grid[:, which][:, :, which].ravel(), device=front.dev)
    if not torch.equal(
        grown.index_select(1, select), full[parent].index_select(1, select)
    ):
        raise ValueError("an alternate depth changed the completed band")
    stats.setdefault("band_lifts", []).append(
        [
            a,
            b,
            len(cost),
            len(owner),
            size,
            float((baseline.min() - value.min()).item()),
        ]
    )
    costs = torch.cat((cost, cost[parent]))
    order = costs.argsort(stable=True)
    return (
        torch.cat((full, grown))[order],
        torch.cat((paths, trace))[order],
        costs[order],
        torch.cat((frames, frames[parent]))[order],
    )


class Bands(Generic):
    history = 0

    def step(self, source, key, which, width, keep, stats, cap):
        result = super().step(source, key, which, width, keep, stats, cap)
        return lift(self, source, result, key, which, stats, history=self.history)


@torch.inference_mode()
def benchmark(front, root, width, keep, count):
    """Measure matching alone from a staged input, in the supplied orientation."""
    g = front.g
    dev = front.dev
    x = torch.tensor(root[None], device=dev)
    if not bool((x.index_select(1, front.centres) % 3 == front.target).all()) or any(
        g.sign(root, k) for k in front.read
    ):
        raise ValueError("the benchmark requires an axis-staged input with even wings")
    paths = torch.empty((1, 0), device=dev, dtype=torch.long)
    zero = torch.zeros(1, dtype=torch.long, device=dev)
    source = (x, paths, zero, zero)
    stats: dict = {"evals": 0, "steps": [], "prefix": None}
    if dev == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    for key, which in steps(g.n, front.joint):
        if key not in ("8", "9", "q"):
            continue
        source = front.step(source, key, which, width, keep, stats, 46)
        if source is None or len(stats["steps"]) >= count:
            break
    if dev == "cuda":
        torch.cuda.synchronize()
    stats["seconds"] = time.monotonic() - start
    if source is not None:
        end, paths, costs, _ = source
        seq = paths[0][paths[0] != front.pad].tolist()
        word = g.word(seq)
        if len(seq) != int(costs[0]) or not np.array_equal(
            g.apply(word, root), end[0].cpu().numpy()
        ):
            raise ValueError("band prefix replay failed")
        stats.update(prefix=len(seq), word=word)
    return stats


def main():
    from five_solve import load_solver
    from n_relax import configure

    parser = argparse.ArgumentParser(description=benchmark.__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--width", type=int, default=32768)
    parser.add_argument("--keep", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--band-history", type=int, nargs="+", default=[0, 3])
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    if (
        args.size < 10
        or not 1 <= args.keep <= min(65535, args.width)
        or min(args.steps, args.count, min(args.band_history) + 1) < 1
    ):
        parser.error(
            "use size >=10, positive lengths, 1..65535 survivors and nonnegative history"
        )
    if args.device == "cpu":
        torch.set_num_threads(2)
    g = Geometry(args.size)
    file = args.inputs or args.folder / f"staged{g.n}.npy"
    roots = np.load(file, allow_pickle=False)[: args.count]
    if (
        not len(roots)
        or roots.shape != (len(roots), len(g.home))
        or roots.dtype != np.uint8
        or not np.all(np.sort(roots, axis=1) == g.home)
    ):
        parser.error("invalid input array")
    common = load_solver(args.folder, args.device, radius=0)
    variants = ([None] if args.control else []) + args.band_history
    for history in variants:
        front = (Generic if history is None else Bands)(
            g, common, args.folder, restarts=1
        )
        if isinstance(front, Bands):
            front.history = history
        configure(args.folder, g, "joint,contacts,bands,pool", {"models": {}}, front)
        for i, root in enumerate(roots):
            row = benchmark(front, root, args.width, args.keep, args.steps)
            row.update(
                n=g.n,
                case=i,
                id=hashlib.sha256(root.tobytes()).hexdigest(),
                history=history,
                keep=args.keep,
                width=args.width,
                device=args.device,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
