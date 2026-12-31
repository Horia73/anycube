"""Cross the 5x5 centre-axis boundary with interleaved wide quarter turns."""

import argparse

import numpy as np
import torch
from five import CENTRES, HOME, LEGAL, Five
from five_stage_train import Samples, optimize
from five_stages import SITES, B, E, G, H, Stage
from torch import nn

# The R/L centre pair stays on its axis. The other axes may become wrong.
OPEN = sorted(set(B) | set(H))
KEYS = ("s", "d", "r")


class Bridge(Stage):
    """s = label-free C. d = B+C. r includes P."""

    axis_sites: torch.Tensor
    axis_target: torch.Tensor
    all_sites: torch.Tensor
    all_axes: torch.Tensor
    side: torch.Tensor
    mask_p: torch.Tensor
    weights_p: torch.Tensor

    def __init__(self, cube, key, width=1024, blocks=4):
        if key not in KEYS:
            raise ValueError(key)
        super().__init__(cube, "c", width, blocks)
        self.key = key
        for name, value in (
            ("axis_sites", SITES["b"]),
            ("axis_target", HOME[SITES["b"]] % 3),
            ("all_sites", CENTRES),
            ("all_axes", HOME[CENTRES] % 3),
        ):
            self.register_buffer(name, torch.tensor(value), persistent=False)
        if key == "r":
            target = Stage(cube, "p", 32, 1)
            for name, value in (
                ("side", target.sites),
                ("mask_p", target.accept),
                ("weights_p", target.weights),
            ):
                self.register_buffer(name, value, persistent=False)
        self.body[0] = nn.Linear({"s": 360, "d": 392, "r": 424}[key], width, bias=False)

    def codes(self, x):
        a, b = x.index_select(1, self.read).chunk(2, 1)
        return self.ids[(6 * a + b).long()]

    def wing_signs(self, x):
        codes = self.codes(x)[:, :24]
        return (
            torch.triu(codes[:, :, None] > codes[:, None, :], diagonal=1).sum((1, 2))
            & 1
        )

    @staticmethod
    def relations(codes):
        # Original colours disappear. Keep the identity of the corresponding
        # middle slot, since the flips of that slot depend on its position.
        w, mid = codes[:, :24, None], codes[:, None, 24:]
        direct = w == mid
        reverse = (w + 12) % 24 == mid
        return direct, reverse

    def features(self, x, packed):
        rl = x.index_select(1, self.sites) < 3
        odd = (packed[:, None] & 1).bool().expand(-1, 8)
        codes = self.codes(x)
        chunks = [rl, odd]
        if self.key != "s":
            chunks.append(x.index_select(1, self.axis_sites) % 3 == 0)
        yes, no = self.relations(codes)
        slot = self.eye_index(codes)
        chunks.extend(
            ((yes.to(torch.int8) - no.to(torch.int8)).flatten(1), yes.any(2), slot)
        )
        if self.key == "r":
            chunks.append(x.index_select(1, self.side) < 3)
        return torch.cat(chunks, 1)

    @staticmethod
    def eye_index(codes):
        mid = codes[:, 24:]
        return torch.cat((codes[:, :12] == mid, codes[:, 12:24] == (mid + 12) % 24), 1)

    def done(self, x, packed):
        # Test all three axes and wing parity even on a C-only search.
        good = (x.index_select(1, self.all_sites) % 3 == self.all_axes).all(1) & (
            (packed & 1) == 0
        )
        bits = (x.index_select(1, self.sites) < 3).long()
        mask = (bits * self.weights).sum(1)
        good &= (
            self.accept[
                torch.searchsorted(self.accept, mask).clamp_max(len(self.accept) - 1)
            ]
            == mask
        )
        codes = self.codes(x)
        yes, no = self.relations(codes)
        good &= yes[:, :12].any(2).all(1) & no[:, 12:].any(2).all(1)
        if self.key == "r":
            p = ((x.index_select(1, self.side) < 3) * self.weights_p).sum(1)
            good &= (
                self.mask_p[
                    torch.searchsorted(self.mask_p, p).clamp_max(len(self.mask_p) - 1)
                ]
                == p
            )
            a, b = self.eye_index(codes).chunk(2, 1)
            good &= a[:, 8:].all(1) & b[:, 8:].all(1)
        return good


def successors(actions):
    a = np.array(actions)
    return np.stack([np.resize(a[row[a]], 720) for row in LEGAL[:36].T])


class Reverse(Samples):
    def __init__(self, cube, key, device):
        super().__init__(cube, "c", device)
        self.key = key
        self.length = 18 if key == "s" else 30 if key == "r" else 23
        self.open = torch.tensor(successors(OPEN), device=device)
        self.tight = torch.tensor(successors(G), device=device)
        if key == "r":
            self.background = torch.tensor(E, device=device)
            self.first = torch.tensor(np.setdiff1d(G, E), device=device)

    def draw(self, n, stream):
        if self.key == "s":
            return super().draw(n, stream)
        dev = self.home.device

        def rand(high, rows=1):
            return torch.randint(high, (rows, n), generator=stream, device=dev)

        x = self.home[None].expand(n, -1)
        for m in self.background[rand(len(self.background), 40)]:
            x = x.gather(1, self.moves[m])
        # Include ordinary H, unrestricted post-A, and mixed paths. For r
        # start from a random legal E state and reverse an initial G segment.
        last = self.first[rand(len(self.first))[0]]
        span = rand(16)[0].clamp(max=12)
        narrow = rand(12)[0] if self.key == "r" else torch.zeros_like(span)
        span = span + narrow
        wild = torch.tensor(np.setdiff1d(OPEN, G), device=dev)
        last = torch.where(span > 0, last, wild[rand(len(wild))[0]])
        p = torch.zeros(n, device=dev, dtype=torch.long)
        batch = []
        for i, k in enumerate(rand(720, self.length)):
            if i:
                prev = last
                last = torch.where(i < span, self.table[last, k], self.open[last, k])
                if self.key == "r":
                    last = torch.where(i < narrow, self.tight[prev, k], last)
            x = x.gather(1, self.moves[last])
            p = p ^ self.odd[last]
            batch.append((x, p, self.inv[last], torch.full_like(last, i + 1)))
        return tuple(torch.cat(t) for t in zip(*batch))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("--steps", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available() or min(args.steps, args.batch) < 1:
        raise SystemExit("use CUDA with a positive training budget")
    print(torch.cuda.get_device_name(), args, flush=True)
    cube = Five("geometry.json")
    archive: dict = {}
    torch.manual_seed(53012 + ord(args.key))
    with torch.cuda.stream(torch.cuda.Stream()):
        model = Bridge(cube, args.key).cuda().train()
        optimize(model, Reverse(cube, args.key, "cuda"), args.key, args, archive, 150)
        np.savez("bridge-" + args.key + ".npz", **archive)


if __name__ == "__main__":
    main()
