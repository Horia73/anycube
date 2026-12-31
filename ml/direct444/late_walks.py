"""Adapt the 4x4 full-state guide to a distribution of reachable late suffixes."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from cube import ALLOWED
from pair_model import PairWalks, train


class Suffixes(PairWalks):
    """For the last 20 moves of a 38-move word, place up to three wide quarters.

    In backward order different suffixes begin with outer-only turns, a run
    including wide half turns, or unrestricted turns. The beam itself has no
    forced outer or half-turn phase. Every label is a legal inverse move.
    """

    def __init__(self, cube, device, *, style="mixed"):
        super().__init__(cube, device)
        if style not in ("mixed", "free", "long"):
            raise ValueError("invalid style")
        self.style = style
        m = np.arange(27)
        rows = np.vstack((ALLOWED[:27].T, ALLOWED[-1]))
        halves = (m >= 18) & (m % 3 == 1)
        masks = [m < 18, halves, (m < 18) | halves, (m >= 18) & ~halves, m < 27]
        self.by_type = torch.tensor(
            np.stack(
                [
                    [np.resize(np.flatnonzero(row & mask), 7560) for row in rows]
                    for mask in masks
                ]
            ),
            device=device,
        )

    def schedule(self, n, depth, g):
        dev = self.device
        i = torch.arange(depth, device=dev)[:, None]
        family = torch.arange(n, device=dev) % 8
        outer = torch.randint(6, 15, (n,), generator=g, device=dev)
        if self.style == "free":
            outer = torch.zeros_like(outer)
        else:
            outer = torch.where(family == 6, 0, outer)
        horizon = torch.randint(20, 25, (n,), generator=g, device=dev)
        # Reverse turns with index >=20 are outside the final twenty.
        tail = torch.where(i < outer, 0, torch.where((i == outer) & (outer > 0), 1, 2))
        quota = torch.randint(1, 4, (n,), generator=g, device=dev)
        clean = 1 if self.style == "free" else 5 if self.style == "long" else 3
        quota = torch.where(family < clean, 0, quota)
        key = torch.rand((depth, n), generator=g, device=dev)
        key = key.masked_fill((i < outer + (outer > 0).long()) | (i >= horizon), 2)
        rank = key.argsort(0).argsort(0)
        tail = torch.where((rank < quota) & (key < 2), 3, tail)
        # The last eighth keeps the original unconditioned distribution.
        return torch.where((i >= horizon) | (family == 7), 4, tail)

    def batch(self, n, depth, seed):
        g = torch.Generator(device=self.device).manual_seed(seed)
        which = self.schedule(n, depth, g)
        draws = torch.randint(7560, (depth, n), generator=g, device=self.device)
        x = self.solved.expand(n, -1)
        m = torch.full((n,), 27, device=self.device)
        states, labels = [], []
        for kind, j in zip(which, draws, strict=True):
            m = self.by_type[kind, m, j]
            x = x.gather(1, self.perm[m])
            states.append(x)
            labels.append(self.inverse[m])
        d = torch.arange(1, depth + 1, device=self.device).repeat_interleave(n)
        return torch.cat(states), self.solved.expand(n, -1), d, torch.cat(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=("mixed", "long", "free"), default="mixed")
    parser.add_argument("--initial", type=Path, default=Path("teacher.npz"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("adapted.npz"))
    parser.add_argument("--peak", type=float, default=0.00032)
    for k, v in {
        "batch": 8192,
        "steps": 16384,
        "seconds": 880,
        "every": 2048,
        "seed": 190553,
    }.items():
        parser.add_argument("--" + k, type=int, default=v)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("training needs a CUDA GPU")
    if (
        min(args.batch, args.steps, args.seconds, args.every) <= 0
        or not 0 < args.peak <= 0.005
    ):
        parser.error("invalid training settings")
    with np.load(args.initial, allow_pickle=False) as data:
        args.cross = bool(data.get("cross", False))
    print("suffix training", vars(args), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(
            args,
            stream=partial(Suffixes, style=args.style),
            initial=args.initial,
            peak=args.peak,
        )


if __name__ == "__main__":
    main()
