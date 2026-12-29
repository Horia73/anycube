"""Fit an early pairing heuristic on synthetic suffixes using a CUDA device."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from cube import ALLOWED, Cube

from cuda444.cycles import hash_table, transition
from cuda444.g2geom import CT, G2, M, R, maps, num


def probabilities():
    # Weight a legal move by the number of admissible completions.
    # Row 21 is the start of a new path.
    allowed = ALLOWED[np.ix_(np.r_[G2, 27], G2)]
    w = (G2 >= 18).astype(float)
    layers = []
    for i in range(13):
        v = (allowed * w[None]).cumsum(1)
        w = v[:21, -1]
        layers.append(v / v[:, -1:])
    return np.array(layers, np.float32)


def predecessors(cube):
    key = np.zeros(96, int)
    key[CT] = np.arange(24)
    steps = []
    for m in G2:
        groups = []
        for i, s in enumerate(key[cube.raw[m, CT]].reshape(3, 8)):
            groups.append(R[(((M[:, i, None] >> (s % 8)) & 1) << np.arange(8)).sum(1)])
        steps.append(num(*groups))
    table = np.stack(steps, axis=1)
    assert np.all(np.sort(table, axis=0) == np.arange(len(table))[:, None])
    return np.argsort(table, axis=0)


def datasets(cube, seed, batches):
    import cupy as cp

    from cuda444.stage import U, pieces, run, sync
    from cuda444.twin import gpu

    source = (
        Path(__file__).with_name("twin.cu").read_text()
        + "\n"
        + Path(__file__).with_suffix(".cu").read_text()
    )
    mod = cp.RawModule(code=source, options=("--std=c++17",))
    keys, _, prior = transition()
    multiplier, bins = hash_table(keys)
    canon = maps(cube)[0].min(1)
    ids, classes, counts = np.unique(canon, return_inverse=True, return_counts=True)
    inputs = (
        gpu(probabilities(), np.float32),
        gpu(pieces(cube)[1][G2]),
        gpu(predecessors(cube), U),
        gpu(classes, U),
        gpu(bins),
        gpu([multiplier], np.uint64),
    )
    marginal = counts[:, None] / len(canon) * prior[None]
    t = sync()

    def sample(k, base):
        table = cp.zeros((len(ids), 3, len(keys)), U)
        for j in range(3):
            hist = cp.zeros((len(ids), len(keys)), U)
            for i in range(k):
                run(
                    mod,
                    "simulate",
                    1 << 23,
                    1 << 23,
                    base + 3 * i + j,
                    11 + j,
                    *inputs,
                    hist,
                )
            table[:, j] = hist
        assert int(table.sum()) == 3 * k * (1 << 23)
        print(
            "generated",
            int(table.sum()),
            round(sync() - t, 3),
            file=sys.stderr,
            flush=True,
        )
        return table.get().astype(np.float32) / (k * (1 << 23))

    return marginal, sample(batches, seed), sample(1, seed + 100000), ids


def fit(data, seed, steps):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    prior, learn, test, ids = data
    bits = ((M[ids, :, None] >> np.arange(8)) & 1).reshape(len(ids), 24)

    # The output gives a log density ratio to random pairings. Train on
    # aggregate label frequencies so repeated positions need no extra work.
    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(len(ids), 32))
            self.fc = nn.Sequential(
                nn.Linear(56, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
                nn.Linear(256, 3 * 77),
            )

        def forward(self, x):
            return self.fc(torch.cat([x, self.bias], 1)).reshape(-1, 3, 77)

    def cuda(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    net = Scorer().cuda()
    x = cuda(bits)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.007, fused=True)
    label = cuda(learn)
    offset = cuda(np.log(prior))[:, None]

    def objective(y, score):
        z = score + offset
        return (torch.logsumexp(z, (0, 2)) - (z * y).sum((0, 2))).mean()

    t = time.perf_counter()
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = net(x)
        loss = objective(label, out)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    with torch.no_grad():
        s = net(x).cpu().numpy()
    assert np.isfinite(s).all()
    print(
        "fit",
        sum(v.numel() for v in net.parameters()),
        "seconds",
        time.perf_counter() - t,
        "nll",
        loss.item(),
        file=sys.stderr,
    )
    ranks = []
    for j in range(3):
        order = np.argsort(-s[:, j].ravel())
        weights = prior.ravel()[order]
        percent = np.empty(len(order))
        percent[order] = weights.cumsum() - weights * 0.5
        row = np.clip(percent * 255, 0, 255).astype(np.uint8)
        ranks.append(row)
        print(
            "held out",
            j + 11,
            [
                (
                    round(prior.ravel()[row < k].sum(), 4),
                    round(float(test[:, j].ravel()[row < k].sum()), 4),
                )
                for k in (8, 24, 48, 80, 128)
            ],
            file=sys.stderr,
        )
    return dict(
        ranks=np.stack(ranks),
        centers=ids,
        **{k: v.cpu().numpy() for k, v in net.state_dict().items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=403281)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--steps", type=int, default=1200)
    a = p.parse_args()
    if not 1 <= a.batches <= 128 or a.steps <= 0:
        raise ValueError("invalid training size")
    if a.out.exists():
        raise FileExistsError(a.out)
    data = datasets(Cube(a.geometry), a.seed, a.batches)
    np.savez_compressed(
        a.out,
        seed=a.seed,
        batches=a.batches,
        steps=a.steps,
        **fit(data, a.seed, a.steps),
    )


if __name__ == "__main__":
    main()
