"""Direct neural 4x4 beam search. All solutions include an exact sticker replay."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from cube import ALLOWED, ANCHOR, INVERSE, WEIGHTS, CentreInverse, Cube, Finish
from learn import Net
from torch import Tensor


def mirror_view(cube: Cube) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflect about a plane preserving the fixed corner, including move powers."""
    flip = np.arange(96).reshape(6, 4, 4)[[0, 4, 2, 3, 1, 5], :, ::-1].ravel()
    src = next(s for s in flip[cube.frames] if set(s[ANCHOR]) == set(ANCHOR))
    colors = np.argsort(src[::16] // 16)
    inverse = np.argsort(src)
    # Reflecting a move's result must equal moving the reflected input.
    by_perm = {p.tobytes(): i for i, p in enumerate(cube.perm)}
    mapped = inverse[cube.perm[:, src]].astype(np.uint8)
    actions = np.array([by_perm[row.tobytes()] for row in mapped])
    return src, colors, actions


class Search:
    def __init__(
        self,
        table: Finish,
        net: Net,
        device: str,
        others: tuple[Net, ...] = (),
        *,
        history: float = 0.0,
        reversal: float = 0.0,
        mirror: bool = False,
        cache: bool = False,
    ):
        if not 0 <= history <= 1:
            raise ValueError("history must be in [0, 1]")
        self.history = history
        if not math.isfinite(reversal) or reversal < 0:
            raise ValueError("reversal must be finite and nonnegative")
        self.reversal = reversal
        self.undo = torch.as_tensor(np.append(INVERSE, 0), device=device)
        self.cache = cache
        self.mirror = mirror
        if mirror:
            self.view, self.rename, self.actions = (
                torch.as_tensor(a, dtype=torch.long, device=device)
                for a in mirror_view(table.cube)
            )
        self.table = table
        self.cube = table.cube
        self.models = [model.eval() for model in (net, *others)]
        self.device = device
        self.perm = torch.tensor(self.cube.perm, dtype=torch.long, device=device)
        self.allowed = torch.tensor(ALLOWED, device=device)
        self.amp = device == "cuda" and torch.cuda.is_bf16_supported()
        self.weights = torch.as_tensor(WEIGHTS, device=device)
        self.finish_ids = torch.as_tensor(table.ids, device=device)
        self.chunk = 65536 if device == "cuda" else 4096
        if self.amp:
            # Convert the linear weights once, not for each inference batch.
            for model in self.models:
                for layer in model.modules():
                    if isinstance(layer, torch.nn.Linear):
                        layer.bfloat16()
                model.eye = model.eye.bfloat16()

    def predict(self, states: Tensor) -> tuple[Tensor, Tensor]:
        value, logits = self._predict(states)
        if self.mirror:
            reflected = self.rename[states.index_select(1, self.view).long()]
            other, policy = self._predict(reflected)
            return (value + other) / 2, (
                logits + policy.index_select(1, self.actions)
            ) / 2
        return value, logits

    def _predict(self, states: Tensor) -> tuple[Tensor, Tensor]:
        value, logits = self.models[0](states)
        if len(self.models) == 1:
            return value, logits
        for model in self.models[1:]:
            v, p = model(states)
            value = value + v
            logits = logits + p
        return value / len(self.models), logits / len(self.models)

    def hashes(self, states: Tensor) -> Tensor:
        return (states * self.weights).sum(1)

    def reversal_penalty(self, log_probs: Tensor, last: Tensor) -> Tensor:
        """Score the incoming edge before masking the move that undoes it."""
        undo = self.undo[last]
        back = log_probs.gather(1, undo[:, None]).squeeze(1)
        # A fresh root has no incoming edge. Ignore predictions weaker
        # than a uniform guess, even if the network is overconfident.
        return (back + math.log(27)).clamp_min(0).masked_fill(last == 27, 0)

    @staticmethod
    def contains(ordered: Tensor, values: Tensor) -> Tensor:
        return (
            ordered[torch.searchsorted(ordered, values).clamp_max(len(ordered) - 1)]
            == values
        )

    def finish(self, states: Tensor, hashed: Tensor) -> tuple[int, list[int]] | None:
        # Keep the large state set on device. Inspect only table hits on CPU.
        rows = self.contains(self.finish_ids, hashed).nonzero().flatten()
        if not len(rows):
            return None
        hit = self.table.match(states[rows].cpu().numpy())
        return (int(rows[hit[0]]), hit[1]) if hit else None

    @torch.inference_mode()
    def solve(
        self,
        state: np.ndarray,
        width: int,
        budget: int,
        branch: int = 27,
        hold: int = 0,
        policy: float = 0.25,
        parent_value: bool = False,
        *,
        prefixes: list[str] | None = None,
        inverse: CentreInverse | None = None,
        deadline: float | None = None,
    ) -> tuple[str | None, int]:
        """Search from stickers alone, or resume incomplete words at their true depths."""
        if (self.history or self.reversal) and not parent_value:
            raise ValueError("history and reversal require parent scoring")
        cube = self.cube
        starts: dict[int, list[str]] = {}
        for word in [""] if prefixes is None else dict.fromkeys(prefixes):
            depth = len(word.split())
            if depth <= budget:
                starts.setdefault(depth, []).append(word)
        if not starts:
            return None, 0
        first = min(starts)
        # A new group joins after all paths advanced from the preceding
        # depth. Keep the offset to recover the originating word and frame.
        origins: dict[int, tuple[int, list[tuple[str, int]]]] = {}
        states = torch.empty((0, 96), dtype=torch.uint8, device=self.device)
        seen = hashed = torch.empty(0, dtype=torch.long, device=self.device)
        visited = None
        if self.cache:
            # Keep one full fingerprint per slot. With all six colours present
            # the weighted sums are positive, so zero denotes an empty slot.
            slots = 1 << (width * 128 - 1).bit_length()
            mask = slots - 1
            visited = torch.zeros(slots, dtype=hashed.dtype, device=self.device)
        links: list[Tensor] = []
        last = torch.empty(0, dtype=torch.long, device=self.device)
        looked = 0
        penalties = None
        for depth in range(first, budget + 1):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if depth in starts:
                group = starts[depth]
                positions = [cube.apply(w, state) for w in group]
                if inverse is not None:
                    positions = [inverse.invert(x) for x in positions]
                roots, frames = zip(*(cube.start(x, hold) for x in positions))
                origins[depth] = (len(states), list(zip(group, frames)))
                added = torch.as_tensor(np.stack(roots), device=self.device)
                keys = self.hashes(added)
                if not len(states):
                    states, hashed = added, keys
                else:
                    states = torch.cat((states, added))
                    hashed = torch.cat((hashed, keys))
                if visited is None:
                    seen = torch.cat((seen, keys)).sort().values
                else:
                    visited.scatter_reduce_(0, keys & mask, keys, "amax")
                last = torch.cat((last, last.new_full((len(group),), 27)))
                if penalties is not None:
                    penalties = torch.cat((penalties, penalties.new_zeros(len(group))))
            hit = self.finish(states, hashed)
            if hit is not None:
                row, tail = hit
                if depth + len(tail) <= budget:
                    path = []
                    for level in range(depth, first - 1, -1):
                        if level in origins and row >= origins[level][0]:
                            offset, paths = origins[level]
                            stem, frame = paths[row - offset]
                            break
                        row, m = divmod(int(links[level - first - 1][row]), 27)
                        path.append(m)
                    else:
                        raise RuntimeError("unreachable beam origin")
                    suffix = cube.format(path[::-1] + tail, frame)
                    if inverse is not None:
                        suffix = inverse.recover(cube.apply(stem, state), suffix)
                    word = (stem + " " + suffix).strip()
                    cube.verify(state, word)
                    return word, looked
            if depth + self.table.radius >= budget:
                # A later initial word might already be inside the table.
                if depth >= max(starts):
                    break
                states, hashed, last = states[:0], hashed[:0], last[:0]
                penalties = None
                links.append(last)
                continue
            if not len(states):
                links.append(last)
                continue
            valid = self.allowed[last]
            costs = None
            if states.size(0) * 27 <= width:
                ids = valid.flatten().nonzero().flatten()
            else:
                # Take all moves by default. In narrow searches the policy can
                # propose a limited number per parent to reduce inference cost.
                predictions = [self.predict(x) for x in states.split(self.chunk)]
                logits = torch.cat([p for _, p in predictions])
                log_probs = logits.log_softmax(1)
                probs = log_probs.masked_fill(~valid, -torch.inf)
                if branch < 27:
                    top, choices = probs.topk(branch, dim=1)
                    ids = (
                        choices
                        + torch.arange(len(states), device=self.device)[:, None] * 27
                    ).flatten()
                    if branch > 18:
                        ids = ids[top.flatten().isfinite()]
                else:
                    ids = valid.flatten().nonzero().flatten()
                if not len(ids):
                    break
                if parent_value:
                    # Use the distance and move logits from one evaluation per
                    # parent. Only the shortlisted children need materializing.
                    parent = torch.cat([v for v, _ in predictions])
                    if self.history or self.reversal:
                        # The unpruned initial levels carry no policy penalty.
                        costs = (
                            -probs
                            if penalties is None
                            else self.history * penalties[:, None] - probs
                        )
                        if self.reversal:
                            back = self.reversal_penalty(log_probs, last)
                            costs = costs + self.reversal * back[:, None]
                        values = parent[ids // 27] + policy * costs.flatten()[ids]
                    else:
                        values = parent[ids // 27] - policy * probs.flatten()[ids]
                else:
                    scores = []
                    for idx in ids.split(self.chunk):
                        children = states[(idx // 27)[:, None], self.perm[idx % 27]]
                        value, _ = self.predict(children)
                        scores.append(value - policy * probs.flatten()[idx])
                    values = torch.cat(scores)
                if not bool(values.isfinite().all()):
                    raise FloatingPointError("non-finite scores in search")
                looked += len(ids)
                ids = ids[
                    values.topk(min(len(values), width * 2), largest=False).indices
                ]
            # Keep the highest ranked occurrence of each fingerprint. Hashes
            # can reject a path, but only full sticker replay can accept one.
            children = states[(ids // 27)[:, None], self.perm[ids % 27]]
            child_ids = self.hashes(children)
            ordered, offsets = torch.sort(child_ids, stable=True)
            take = (
                ~self.contains(seen, ordered)
                if visited is None
                else visited[ordered & mask] != ordered
            )
            take[1:] &= ordered[1:] != ordered[:-1]
            selected = offsets[take].sort().values[:width]
            if not len(selected):
                if depth >= max(starts):
                    break
                states, hashed, last = states[:0], hashed[:0], last[:0]
                penalties = None
                links.append(last)
                continue
            states = children[selected]
            hashed = child_ids[selected]
            if visited is None:
                seen = torch.cat((seen, hashed)).sort().values
            else:
                # Resolve concurrent slot conflicts deterministically. Eviction
                # permits revisits, but can never count as a solution.
                visited.scatter_reduce_(0, hashed & mask, hashed, "amax")
            links.append(ids[selected])
            if costs is not None:
                # Deduplication can reorder the beam. Carry the paths that survived.
                penalties = costs.flatten()[links[-1]]
            last = links[-1] % 27
        return None, looked


def run(args: argparse.Namespace) -> None:
    if (args.history or args.reversal) and not args.parent_value:
        raise ValueError("--history and --reversal require --parent-value")
    if (
        min(args.width, args.branch, args.holds, args.limit) < 1
        or args.holds > 24
        or args.branch > 27
        or args.budget < 0
    ):
        raise ValueError("invalid search bounds")
    cube = Cube(args.geometry)
    search = Search(
        Finish(cube, args.radius),
        Net.load(args.model, args.device, cube),
        args.device,
        tuple(Net.load(file, args.device, cube) for file in args.ensemble),
        history=args.history,
        reversal=args.reversal,
        mirror=args.mirror,
        cache=args.cache,
    )
    if args.inputs is None:
        solve_one(args, search)
        return
    if args.out is None or args.anycube is not None:
        raise ValueError(
            "benchmarks require --out and use paired baselines from --inputs"
        )
    for inputs in args.inputs:
        out = args.out / inputs.stem if len(args.inputs) > 1 else args.out
        evaluate(args, search, inputs, out)


def across_holds(
    args: argparse.Namespace, search: Search, state: np.ndarray
) -> tuple[str | None, int]:
    best = None
    evaluated = 0
    for hold in range(args.holds):
        limit = args.budget if best is None else len(best.split()) - 1
        if limit < 0:
            break
        word, seen = search.solve(
            state, args.width, limit, args.branch, hold, args.policy, args.parent_value
        )
        evaluated += seen
        if word is not None:
            best = word
    return best, evaluated


def input_state(args: argparse.Namespace, cube: Cube) -> np.ndarray:
    if args.state is not None:
        if len(args.state) != 96 or any(args.state.count(c) != 16 for c in "URFDLB"):
            raise ValueError("expected 16 stickers per colour in URFDLB order")
        return np.array(["URFDLB".index(c) for c in args.state], dtype=np.uint8)
    return cube.apply(args.scramble)


def solve_one(args: argparse.Namespace, search: Search) -> None:
    cube = search.cube
    state = input_state(args, cube)
    word, evaluated = across_holds(args, search, state)
    method = "direct"
    if args.anycube is not None:
        facelets = "".join("URFDLB"[i] for i in state)
        ordinary = subprocess.check_output(
            [args.anycube, "solve", "--state", facelets], text=True
        ).strip()
        cube.verify(state, ordinary)
        if word is None or len(ordinary.split()) < len(word.split()):
            word, method = ordinary, "normal"
    if word is None:
        raise SystemExit(
            f"No direct solution found in budget ({evaluated} child scores)."
        )
    print(word)
    print(
        f"{len(word.split())} OBTM, {method}, {evaluated} child scores", file=sys.stderr
    )


def evaluate(args: argparse.Namespace, search: Search, source: Path, out: Path) -> None:
    cube = search.cube
    inputs = source.read_text().splitlines()[: args.limit]
    if not inputs:
        raise ValueError("empty benchmark")
    lengths = []
    totals = []
    wins = 0
    started = time.monotonic()
    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        out.with_suffix(".jsonl").open("w") as log,
        out.with_suffix(".tsv").open("w") as words,
    ):
        for i, line in enumerate(inputs):
            scramble, _, baseline = line.partition("\t")
            if not scramble.strip():
                raise ValueError(f"empty scramble at {i}")
            state = cube.apply(scramble)
            if baseline:
                cube.verify(state, baseline)
            begin = time.monotonic()
            best, evaluated = across_holds(args, search, state)
            length = None
            if best is not None:
                length = len(best.split())
                lengths.append(length)
                print(scramble, best, sep="\t", file=words, flush=True)
            base = len(baseline.split()) if baseline else None
            if base is not None:
                totals.append(min(length, base) if length is not None else base)
                wins += int(length is not None and length < base)
            result = {
                "case": i,
                "length": length,
                "baseline": base,
                "solution": best,
                "evaluated": evaluated,
                "seconds": round(time.monotonic() - begin, 4),
            }
            print(json.dumps(result), file=log, flush=True)
            print(
                i,
                length,
                "of",
                base if base is not None else len(scramble.split()),
                result["seconds"],
                flush=True,
            )
    print(
        json.dumps(
            {
                "inputs": source.name,
                "cases": len(inputs),
                "solved": len(lengths),
                "mean_solved": mean(lengths) if lengths else None,
                "wins": wins,
                "mean_with_fallback": mean(totals)
                if len(totals) == len(inputs)
                else None,
                "seconds": round(time.monotonic() - started, 3),
            }
        ),
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache",
        action="store_true",
        help="use a bounded table of previously seen fingerprints",
    )
    p.add_argument(
        "--mirror",
        action="store_true",
        help="average predictions with the reflected state",
    )
    p.add_argument(
        "--ensemble",
        type=Path,
        action="append",
        default=[],
        help="average predictions with another set of weights",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path, nargs="+")
    source.add_argument("--scramble")
    source.add_argument("--state")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--anycube",
        type=Path,
        help="also try normal mode and keep the shorter verified word",
    )
    for key in ("geometry", "model"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    for key, default in {
        "width": 2048,
        "radius": 5,
        "branch": 27,
        "holds": 1,
        "budget": 45,
        "limit": 100,
    }.items():
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--policy", type=float, default=0.25)
    p.add_argument(
        "--reversal",
        type=float,
        default=0.0,
        help="penalize states where the policy prefers undoing the last move",
    )
    p.add_argument(
        "--history",
        type=float,
        default=0.0,
        help="discount for accumulated move penalties with --parent-value",
    )
    p.add_argument(
        "--parent-value",
        action="store_true",
        help="rank moves by the current state's distance and move probabilities",
    )
    torch.set_num_threads(3)
    run(p.parse_args())


if __name__ == "__main__":
    main()
