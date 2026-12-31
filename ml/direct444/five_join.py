"""Train joint searches for the two centre tasks or the two pairing tasks."""

import argparse

import numpy as np
import torch
from five import LEGAL, Five
from five_stage_train import Samples, optimize
from five_stages import ACTIONS, E, G, Stage
from torch import nn


class Joined(Stage):
    axes: torch.Tensor
    within: torch.Tensor

    def __init__(self, cube, key, width=1024, blocks=4):
        super().__init__(cube, "e", width, blocks)
        self.key = key
        self.register_buffer("axes", torch.eye(3, dtype=torch.bool), persistent=False)
        pair = np.stack(np.triu_indices(8, 1))
        self.register_buffer(
            "within",
            torch.tensor(np.hstack([pair + 8 * i for i in range(6)])),
            persistent=False,
        )
        self.body[0] = nn.Linear(320 if key == "j" else 360, width, bias=False)

    def features(self, x, parity):
        ct = x.index_select(1, self.sites)
        if self.key == "j":
            axis = ct % 3
            colors = self.axes[axis.long()].flatten(1)
            eq = axis.index_select(1, self.within[0]) == axis.index_select(
                1, self.within[1]
            )
            return torch.cat((colors, eq, parity[:, None].bool().expand(-1, 8)), 1)
        a, b = x.index_select(1, self.read).chunk(2, 1)
        codes = self.ids[(6 * a + b).long()] % 12
        w, mid = codes[:, :24], codes[:, 24:]
        eq = w[:, :, None] == mid[:, None, :]
        return torch.cat((ct < 3, eq.flatten(1), w == mid.repeat(1, 2)), 1)

    def done(self, x, parity):
        ct = x.index_select(1, self.sites)
        if self.key == "j":
            return (ct % 3 == self.target % 3).all(1) & (parity == 0)
        return (ct == self.target).all(1) & (
            x.index_select(1, self.wings) == x.index_select(1, self.mids)
        ).all(1)


class Walk(Samples):
    def __init__(self, cube, key, device):
        super().__init__(cube, "a" if key == "j" else "p", device)
        self.key = key
        self.length = 22 if key == "j" else 30
        self.first = torch.tensor(
            list(range(18, 36)) if key == "j" else G[-6:], device=device
        )
        self.background = self.background[:0]
        e = np.array(E)
        self.narrow = torch.tensor(
            np.stack([np.resize(e[row[e]], 720) for row in LEGAL[:36].T]), device=device
        )

    def draw(self, n, stream):
        if self.key == "j":
            return super().draw(n, stream)
        dev = self.home.device
        # Mix unrestricted walks in G with a variable-length ending in E.
        span = torch.randint(0, 20, (n,), generator=stream, device=dev)
        x = self.home[None].expand(n, -1)
        first = torch.tensor(E[-4:], device=dev)
        last = first[torch.randint(4, (n,), generator=stream, device=dev)]
        batch = []
        for i, k in enumerate(
            torch.randint(720, (self.length, n), generator=stream, device=dev)
        ):
            if i:
                last = torch.where(span > i, self.narrow[last, k], self.table[last, k])
            x = x.gather(1, self.moves[last])
            batch.append(
                (
                    x,
                    torch.zeros_like(last),
                    self.inv[last],
                    torch.full_like(last, i + 1),
                )
            )
        return tuple(torch.cat(t) for t in zip(*batch))


def install(relay, keys, file):
    idx = relay.idx
    order = ("j" if "j" in keys else "ab") + "c" + ("g" if "g" in keys else "pe")
    actions = {**ACTIONS, "j": ACTIONS["a"], "g": G}
    relay.actions = {k: actions[k] for k in order}
    with np.load(file, allow_pickle=False) as archive:
        for k in keys:
            model = Joined.load(idx.cube, k, archive).to(idx.device)
            relay.models[k] = model.bfloat16() if idx.device == "cuda" else model
            relay.allowed[k] = relay.allowed["a" if k == "j" else "p"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--keys", default="jg", choices=("j", "g", "jg"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for key in args.keys:
            torch.manual_seed(7386 + ord(key))
            net = Joined(cube, key).cuda().train()
            optimize(net, Walk(cube, key, "cuda"), key, args, archive, 150)
            np.savez("joint.npz", **archive)


if __name__ == "__main__":
    main()
