"""One beam across thousands of 4x4 prefixes with a fixed centre frame."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED, INVERSE, SOLVED, WEIGHTS, Cube
from learn import Net
from torch import Tensor

# Same slots as Cube::to_facelets. The second partner of a paired edge
# carries the same two colours in the opposite order.
CORNERS = np.array(
    [
        [15, 16, 35],
        [12, 32, 67],
        [0, 64, 83],
        [3, 80, 19],
        [51, 47, 28],
        [48, 79, 44],
        [60, 95, 76],
        [63, 31, 92],
    ]
)
WINGS = np.array(
    [
        [13, 33],
        [4, 65],
        [2, 81],
        [11, 17],
        [61, 94],
        [52, 78],
        [50, 46],
        [59, 30],
        [75, 40],
        [68, 87],
        [27, 88],
        [20, 39],
        [34, 14],
        [66, 8],
        [82, 1],
        [18, 7],
        [93, 62],
        [77, 56],
        [45, 49],
        [29, 55],
        [36, 71],
        [91, 72],
        [84, 23],
        [43, 24],
    ]
)


def unpack(pieces: np.ndarray, reverse: bool) -> np.ndarray:
    """Recover stickers in the home centre frame, optionally inverting C3."""
    n = len(pieces)
    if pieces.shape != (n, 20) or np.any(pieces >= 24):
        raise ValueError("invalid cubie coordinates")
    cp, co = pieces[:, :8] % 8, pieces[:, :8] // 8
    ep, eo = pieces[:, 8:] % 12, pieces[:, 8:] // 12
    if reverse:
        cp = cp.argsort(1)
        co = (3 - np.take_along_axis(co, cp, axis=1)) % 3
        ep = ep.argsort(1)
        eo = np.take_along_axis(eo, ep, axis=1)
    result = np.broadcast_to(SOLVED, (n, 96)).copy()
    for i in range(3):
        result[:, CORNERS[:, i]] = CORNERS[cp, (i + 3 - co) % 3] // 16
    edges = WINGS[ep + 12 * eo] // 16
    result[:, WINGS[:12]] = edges
    result[:, WINGS[12:]] = edges[:, :, ::-1]
    return result


class Pool:
    def __init__(self, path: Path):
        with path.open("rb") as f:
            facelets = f.read(96)
            self.state = np.array(
                [b"URFDLB".index(x) for x in facelets], dtype=np.uint8
            )
            self.rows = np.frombuffer(f.read(), dtype=np.uint8).reshape(-1, 48)
        self._index(str(path))

    @classmethod
    def from_rows(cls, state: np.ndarray, rows: np.ndarray) -> "Pool":
        pool = cls.__new__(cls)
        pool.state = state
        pool.rows = rows
        pool._index("GPU")
        return pool

    def _index(self, source: str) -> None:
        if (
            self.state.shape != (96,)
            or self.rows.shape[1:] != (48,)
            or not len(self.rows)
            or self.rows.dtype != np.uint8
        ):
            raise ValueError(f"invalid or empty pool {source}")
        lengths = self.rows[:, 0]
        if lengths.max() > 27 or np.any(lengths[:-1] > lengths[1:]):
            raise ValueError(f"invalid or empty pool {source}")
        self.first, self.last = int(lengths[0]), int(lengths[-1])
        self.ends = lengths.searchsorted(np.arange(29))

    def word(self, cube: Cube, origin: int, tail: list[int], reverse: bool) -> str:
        row = self.rows[origin]
        if reverse:
            tail = [int(INVERSE[m]) for m in reversed(tail)]
        prefix = row[1 : 1 + int(row[0])].tolist()
        word = " ".join(cube.names[i] for i in prefix + tail)
        cube.verify(self.state, word)
        return word


class Ball:
    """Short finishes indexed by a fingerprint. Always replay hits on stickers."""

    def __init__(self, cube: Cube, radius: int, device: str):
        if not 0 <= radius <= 7:
            raise ValueError("expected radius 0..7")
        self.device = device
        self.radius = radius
        self.cube = cube
        self.perm = torch.tensor(cube.raw[:18], device=device, dtype=torch.long)
        self.allowed = torch.tensor(ALLOWED[:18, :18], device=device)
        self.weights = torch.as_tensor(WEIGHTS, device=device)
        self.home = torch.tensor(SOLVED, device=device)
        self.keys, self.codes = self.build()

    def hashes(self, x: Tensor) -> Tensor:
        return (x * self.weights).sum(1)

    def build(self) -> tuple[Tensor, Tensor]:
        # In base 19, zero terminates a word. All seven turns fit in int32.
        state = self.home[None]
        code = torch.zeros(1, device=self.device, dtype=torch.int32)
        ids = [self.hashes(state)]
        words = [code]
        for depth in range(self.radius):
            children = []
            paths = []
            for start in range(0, len(state), 16384):
                part = code[start : start + 16384]
                valid = (
                    self.allowed[(part % 19).long() - 1]
                    if depth
                    else torch.ones((1, 18), dtype=torch.bool, device=self.device)
                )
                parent, move = valid.nonzero(as_tuple=True)
                x = state[(parent + start)[:, None], self.perm[move]]
                y = part[parent] * 19 + move.int() + 1
                ids.append(self.hashes(x))
                words.append(y)
                if depth + 1 < self.radius:
                    children.append(x)
                    paths.append(y)
            if children:
                state, code = torch.cat(children), torch.cat(paths)
        del state
        values = torch.cat(ids)
        ids.clear()
        labels = torch.cat(words)
        words.clear()
        ordered, order = values.sort(stable=True)
        return ordered, labels[order]

    def match(
        self, states: Tensor, keys: Tensor, *, depth: int | None = None
    ) -> tuple[int, list[int]] | None:
        pos = torch.searchsorted(self.keys, keys).clamp_max_(len(self.keys) - 1)
        hit = (self.keys[pos] == keys).nonzero().flatten()
        if not len(hit):
            return None
        # A stable sort puts shorter paths first for each key. The integer
        # representation orders by length and then by the generating word.
        labels = self.codes[pos[hit]]
        for k in labels.argsort().tolist():
            row = int(hit[k])
            code = int(labels[k])
            x = states[row].cpu().numpy()
            tail = []
            while code:
                code, m = divmod(code, 19)
                action = int(INVERSE[m - 1])
                x = x[self.cube.raw[action]]
                tail.append(action)
            if np.array_equal(x, SOLVED):
                return row, tail
        return None


class Beam:
    def __init__(self, ball: Ball, net: Net):
        self.b = ball
        self.net = net.eval()
        self.amp = ball.device == "cuda" and torch.cuda.is_bf16_supported()
        if self.amp:
            for layer in net.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.bfloat16()
            net.eye = net.eye.bfloat16()

    @torch.inference_mode()
    def solve(
        self,
        pool: Pool,
        width: int,
        reverse: bool,
        limit: int,
        policy: float = 0.28,
        history: float = 0.55,
        hold: int = 0,
        deadline: float | None = None,
    ) -> str | None:
        if width < 1 or limit < 0 or not 0 <= hold < 24:
            raise ValueError("invalid search bounds or hold")
        b = self.b
        cube = b.cube
        roots = unpack(pool.rows[:, 28:], reverse)
        if hold:
            roots = np.argsort(cube.colors[hold]).astype(np.uint8)[
                roots[:, cube.frames[hold]]
            ]
        x = b.home.new_empty((0, 96))
        keys = b.weights.new_empty(0)
        costs = torch.empty(0, device=b.device)
        links = []
        incoming = []
        # A collision in this direct-mapped cache permits revisiting a
        # position. Only verifying a complete solution can end the search.
        slots = 1 << (width * 32 - 1).bit_length()
        visited = keys.new_zeros(slots)
        best = None
        for depth in range(pool.first, limit + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            before = len(x)
            incoming.append(before)
            if depth <= pool.last:
                lo, hi = pool.ends[depth : depth + 2]
                if hi > lo:
                    fresh = torch.as_tensor(roots[lo:hi], device=b.device)
                    x = torch.cat((x, fresh))
                    keys = torch.cat((keys, b.hashes(fresh)))
                    costs = torch.cat((costs, costs.new_zeros(len(fresh))))
            if not len(x):
                if depth >= pool.last:
                    break
                links.append(keys)
                continue
            visited.scatter_reduce_(0, keys & (slots - 1), keys, "amax")
            hit = b.match(x, keys, depth=depth)
            if hit is not None:
                row, tail = hit
                if depth + len(tail) <= limit:
                    steps = []
                    source = depth
                    while row < incoming[source - pool.first]:
                        row, m = divmod(int(links[source - pool.first - 1][row]), 18)
                        steps.append(m)
                        source -= 1
                    origin = (
                        int(pool.ends[source]) + row - incoming[source - pool.first]
                    )
                    actions = steps[::-1] + tail
                    if hold:
                        actions = [
                            int(cube.colors[hold, m // 3]) * 3 + m % 3 for m in actions
                        ]
                    best = pool.word(cube, origin, actions, reverse)
                    limit = depth + len(tail) - 1
            if depth >= limit or (depth >= pool.last and depth + b.radius >= limit):
                break
            if len(x) * 18 <= width:
                valid = torch.ones((len(x), 18), dtype=torch.bool, device=b.device)
                if before:
                    valid[:before] = b.allowed[links[-1] % 18]
                ids = valid.flatten().nonzero().flatten()
                penalties = None
            else:
                with torch.autocast(
                    device_type=b.device, dtype=torch.bfloat16, enabled=self.amp
                ):
                    # On Apple silicon the model can run on Metal while
                    # the integer path index and beam remain on the CPU.
                    outputs = [
                        self.net(part.to(self.net.eye.device))
                        for part in x.split(32768)
                    ]
                value = torch.cat([v for v, _ in outputs]).to(x.device)
                logp = (
                    torch.cat([p[:, :18] for _, p in outputs])
                    .to(x.device)
                    .log_softmax(1)
                )
                if before:
                    logp[:before].masked_fill_(~b.allowed[links[-1] % 18], -torch.inf)
                penalties = history * costs[:, None] - logp
                score = value[:, None] + policy * penalties
                ids = (
                    score.flatten()
                    .topk(min(2 * width, 12 * len(x)), largest=False)
                    .indices
                )
            children = x[(ids // 18)[:, None], b.perm[ids % 18]]
            fingerprints = b.hashes(children)
            ordered, order = fingerprints.sort(stable=True)
            take = visited[ordered & (slots - 1)] != ordered
            take[1:] &= ordered[1:] != ordered[:-1]
            keep = order[take].sort().values[:width]
            x = children[keep]
            keys = fingerprints[keep]
            links.append(ids[keep])
            costs = (
                costs.new_zeros(len(x))
                if penalties is None
                else penalties.flatten()[links[-1]]
            )
        return best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--width", type=int, default=262144)
    p.add_argument("--radius", type=int, default=6)
    p.add_argument("--limit", type=int, default=43)
    p.add_argument("--policy", type=float, default=0.28)
    p.add_argument("--history", type=float, default=0.55)
    p.add_argument("--holds", type=int, nargs="+", default=[0])
    p.add_argument("--target", type=int, default=0)
    p.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(3)
    cube = Cube(args.geometry)
    net = Net.load(args.model, args.device, cube)
    start = time.monotonic()
    beam = Beam(Ball(cube, args.radius, args.device), net)
    print(
        json.dumps({"build": time.monotonic() - start, "keys": len(beam.b.keys)}),
        flush=True,
    )
    for path in args.files:
        pool = Pool(path)
        limit = args.limit
        for hold in args.holds:
            for rev in (True, False):
                t = time.monotonic()
                word = beam.solve(
                    pool, args.width, rev, limit, args.policy, args.history, hold
                )
                length = len(word.split()) if word is not None else None
                if length is not None:
                    limit = length - 1
                print(
                    json.dumps(
                        {
                            "file": str(path),
                            "roots": len(pool.rows),
                            "reverse": rev,
                            "hold": hold,
                            "seconds": round(time.monotonic() - t, 4),
                            "moves": length,
                            "word": word,
                        }
                    ),
                    flush=True,
                )
                if limit < args.target:
                    break
            if limit < args.target:
                break


if __name__ == "__main__":
    main()
