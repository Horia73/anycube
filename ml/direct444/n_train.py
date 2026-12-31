"""Synthetic training of 6x6/7x7 specialists, CUDA only."""

import argparse

import numpy as np
import torch
from five_stage_train import optimize
from n_geometry import Geometry
from n_model import ACTIONS, DEEP, INVERSE, SIGN, Inner, layout


class Samples:
    def __init__(self, cube, key, device):
        self.home = torch.tensor(cube.home, device=device)
        self.moves = torch.tensor(cube.perm, dtype=torch.long, device=device)
        self.inv = torch.tensor(INVERSE, device=device)
        self.odd = torch.tensor(SIGN, device=device)
        self.key = key
        self.length = {"l": 21, "u": 19, "q": 24, "r": 25}[key] + (cube.n - 6) * 4
        actions = np.array(ACTIONS[key])
        smaller = {
            "l": ACTIONS["a"],
            "u": ACTIONS["b"],
            "q": DEEP,
            "r": list(range(18)),
        }[key]
        exits = np.setdiff1d(actions, smaller)
        if key == "u":
            exits = exits[exits % 3 != 1]
        self.first = torch.tensor(exits, device=device)
        self.background = torch.tensor(smaller, device=device)
        self.table = torch.tensor(
            np.stack(
                [
                    np.resize(
                        actions[
                            (actions // 3 % 3 != i // 3 % 3) | (actions // 3 < i // 3)
                        ],
                        720,
                    )
                    for i in range(54)
                ]
            ),
            device=device,
        )
        self.strip = torch.tensor(layout(cube)[1].ravel(), device=device)

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        for m in self.background[rand(len(self.background), 42)]:
            x = x.gather(1, self.moves[m])
        if self.key == "q":
            flip = rand(2, 3).T.repeat_interleave(len(self.strip) // 3, dim=1).byte()
            x[:, self.strip] = (x.index_select(1, self.strip) + 3 * flip) % 6
        last = self.first[rand(len(self.first), 1)[0]]
        parity = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = self.table[last, k]
            x = x.gather(1, self.moves[last])
            parity = parity ^ self.odd[last]
            batch.append((x, parity, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(6, 7), required=True)
    parser.add_argument("--steps", type=int, default=24576)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Geometry(args.size)
    archive: dict = {"size": np.array(args.size)}
    with torch.cuda.stream(torch.cuda.Stream()):
        for key in "luqr" if args.size == 6 else "luq":
            torch.manual_seed(55317 + ord(key) + args.size)
            net = Inner(cube, key).cuda().train()
            source = Samples(cube, key, "cuda")
            optimize(net, source, key, args, archive, len(cube.home))
            np.savez("model.npz", **archive)


if __name__ == "__main__":
    main()
