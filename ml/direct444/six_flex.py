"""On six layers, let the projected five-layer search choose two centre axes."""

import argparse

import numpy as np
import torch
from five_stage_train import optimize
from n_geometry import Geometry
from n_joint import Backwards, Together
from n_model import ACTIONS
from torch import nn

# Leave the R/L centre axis in place throughout.
OPEN_TWO = sorted(set(ACTIONS["q"]) | set(ACTIONS["b"]))
OPEN_ALL = sorted(set(OPEN_TWO) | set(ACTIONS["u"]))
BACKGROUND = [m for m in OPEN_TWO if m < 36]


class Flexible(Together):
    """Keep inner reduction exact while allowing either U/F axis in each strip."""

    def __init__(self, cube, key="t", width=1024, blocks=4):
        super().__init__(cube, key, width, blocks)
        base = self.body[0]
        if not isinstance(base, nn.Linear):
            raise TypeError("expected a linear input layer")
        self.body[0] = nn.Linear(base.in_features + 24 + 48 + 8, width, bias=False)

    def features(self, x, parity):
        features = super().features(x, parity)
        inner = x.index_select(1, self.inner) % 3 == 0
        sides = x.index_select(1, self.strips) % 3 == 0
        # The outer sign is immaterial to this target. D receives its real value.
        odd = ((parity[:, None] & 2) != 0).expand(-1, 8)
        return torch.cat((features, inner, sides, odd), 1)

    def done(self, x, parity):
        return super().done(x, parity) & ((parity & 2) == 0)


class Walks(Backwards):
    """Mix q-only paths and paths with wide R/L turns on two or three layers."""

    def __init__(self, cube, device):
        super().__init__(cube, device)
        self.background = torch.tensor(BACKGROUND, device=device)
        self.exits = torch.tensor([m for m in OPEN_ALL if m >= 36], device=device)
        self.length = 33

        def table(moves):
            a = np.array(moves)
            entries = [
                np.resize(a[(a // 3 % 3 != i // 3 % 3) | (a // 3 < i // 3)], 720)
                for i in range(54)
            ]
            return torch.tensor(np.stack(entries), device=device)

        self.two, self.both = table(OPEN_TWO), table(OPEN_ALL)

    def draw(self, n, stream):
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        p = torch.zeros(n, device=dev, dtype=torch.long)
        for m in self.background[rand(len(self.background), 48)]:
            x = x.gather(1, self.moves[m])
            p = p ^ self.odd[m]
        mode = rand(5)[0]
        last = torch.where(
            mode < 4,
            self.first[rand(len(self.first))[0]],
            self.exits[rand(len(self.exits))[0]],
        )
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                last = torch.where(
                    mode < 2,
                    self.table[last, k],
                    torch.where(mode < 4, self.two[last, k], self.both[last, k]),
                )
            x = x.gather(1, self.moves[last])
            p = p ^ self.odd[last]
            batch.append((x, p, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=57344)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Geometry(6)
    archive: dict = {}
    torch.manual_seed(86238)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Flexible(cube).cuda().train()
        optimize(model, Walks(cube, "cuda"), "t", args, archive, 216)
        np.savez("flex6.npz", **archive)


if __name__ == "__main__":
    main()
