"""Direct neural 4x4 beam search. All solutions include an exact sticker replay."""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from cube import ALLOWED, Cube, Finish, keys
from learn import Net
from torch import Tensor


class Search:
    def __init__(self, table: Finish, net: Net, device: str):
        self.table = table
        self.cube = table.cube
        self.net = net.eval()
        self.device = device
        self.perm = torch.tensor(self.cube.perm, dtype=torch.long, device=device)
        self.allowed = torch.tensor(ALLOWED, device=device)
        self.amp = device == "cuda" and torch.cuda.is_bf16_supported()

    def evaluate(self, states: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast(
            device_type=self.device, dtype=torch.bfloat16, enabled=self.amp
        ):
            return self.net(states)

    @torch.inference_mode()
    def solve(
        self,
        state: np.ndarray,
        width: int,
        budget: int,
        branch: int = 27,
        hold: int = 0,
        policy: float = 0.25,
    ) -> tuple[str | None, int]:
        """Only the state enters the search. No scramble, baseline or phase information."""
        cube = self.cube
        root, frame = cube.start(state, hold)
        active = root[None]
        seen = keys(active)
        links: list[np.ndarray] = []
        last = torch.tensor([27], device=self.device)
        looked = 0
        for depth in range(budget + 1):
            hit = self.table.match(active)
            if hit is not None:
                row, tail = hit
                if depth + len(tail) <= budget:
                    path = []
                    for ids in reversed(links):
                        row, m = divmod(int(ids[row]), 27)
                        path.append(m)
                    word = cube.format(path[::-1] + tail, frame)
                    cube.verify(state, word)
                    return word, looked
            if depth + self.table.radius >= budget:
                break
            states = torch.as_tensor(active, device=self.device)
            valid = self.allowed[last]
            if states.size(0) * 27 <= width:
                ids = valid.flatten().nonzero().flatten()
            else:
                # Take all moves by default. In narrow searches the policy can
                # propose a limited number per parent to reduce inference cost.
                logits = torch.cat([self.evaluate(x)[1] for x in states.split(16384)])
                probs = logits.log_softmax(1).masked_fill(~valid, -torch.inf)
                if branch < 18:
                    choices = probs.topk(branch, dim=1).indices
                    ids = (
                        choices
                        + torch.arange(len(active), device=self.device)[:, None] * 27
                    ).flatten()
                else:
                    ids = valid.flatten().nonzero().flatten()
                scores = []
                for idx in ids.split(16384):
                    children = states[(idx // 27)[:, None], self.perm[idx % 27]]
                    value, _ = self.evaluate(children)
                    scores.append(value - policy * probs.flatten()[idx])
                if not scores:
                    break
                values = torch.cat(scores)
                if not bool(values.isfinite().all()):
                    raise FloatingPointError("non-finite scores in search")
                looked += len(ids)
                ids = ids[
                    values.topk(min(len(values), width * 2), largest=False).indices
                ]
            # Do CPU table lookups and deduplication only on the shortlist.
            # A fingerprint collision may prune a path, never accept a false hit.
            shortlist = ids.cpu().numpy()
            next_states = active[(shortlist // 27)[:, None], cube.perm[shortlist % 27]]
            hashed = keys(next_states)
            _, first = np.unique(hashed, return_index=True)
            selected = np.sort(
                first[~np.isin(hashed[first], seen, assume_unique=True)]
            )[:width]
            if not len(selected):
                break
            active = next_states[selected]
            seen = np.concatenate((seen, hashed[selected]))
            links.append(shortlist[selected])
            last = torch.tensor(links[-1] % 27, device=self.device)
        return None, looked


def run(args: argparse.Namespace) -> None:
    if (
        min(args.width, args.branch, args.holds, args.limit) < 1
        or args.holds > 24
        or args.branch > 27
        or args.budget < 0
    ):
        raise ValueError("invalid search bounds")
    cube = Cube(args.geometry)
    search = Search(
        Finish(cube, args.radius), Net.load(args.model, args.device), args.device
    )
    inputs = args.inputs.read_text().splitlines()[: args.limit]
    if not inputs:
        raise ValueError("empty benchmark")
    lengths = []
    totals = []
    wins = 0
    started = time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.out.with_suffix(".jsonl").open("w") as log,
        args.out.with_suffix(".tsv").open("w") as words,
    ):
        for i, line in enumerate(inputs):
            scramble, _, baseline = line.partition("\t")
            if not scramble.strip():
                raise ValueError(f"empty scramble at {i}")
            state = cube.apply(scramble)
            if baseline:
                cube.verify(state, baseline)
            begin = time.monotonic()
            best = None
            evaluated = 0
            for hold in range(args.holds):
                limit = args.budget if best is None else len(best.split()) - 1
                if limit < 0:
                    break
                word, seen = search.solve(
                    state, args.width, limit, args.branch, hold, args.policy
                )
                evaluated += seen
                if word is not None:
                    best = word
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
    for key in ("geometry", "model", "inputs", "out"):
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
    torch.set_num_threads(3)
    run(p.parse_args())


if __name__ == "__main__":
    main()
