"""An expanded pre-reduction goal on the equatorial slab of a five-layer cube."""

import argparse
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_equator import EXTRA, WIDE_E
from five_stages import IDS, MID, RL, SIDE, WINGS5, E, G, center_orbit

BELT = WINGS5[np.r_[8:12, 20:24]]
MIDDLE = MID[8:]
ROW = SIDE[SIDE % 25 // 5 == 2]
HALF = [*E, 19, 28]


def codes(x, sites):
    a, b = x[sites].T
    return IDS[6 * a + b]


def slab(x):
    w, m = codes(x, BELT), codes(x, MIDDLE)
    matching = w[:, None] == np.r_[m, (m + 12) % 24]
    if not matching.any(1).all():
        return None
    return bytes(x[SIDE]) + bytes((matching.argmax(1) + 6).astype("u1"))


def transition(cube, m):
    perm = cube.perm[m]
    centers = np.searchsorted(SIDE, perm[SIDE])
    # Read each wing in the unique orientation used to identify a physical wing.
    # Among the four equatorial middle edges E+ preserves the low orientation.
    which_w = codes(HOME, perm[BELT])
    which_m = codes(HOME, perm[MIDDLE])
    wa = codes(HOME, BELT)
    ma = codes(HOME, MIDDLE)
    if not (
        np.array_equal(SIDE[centers], perm[SIDE])
        and np.array_equal(np.sort(which_w), wa)
        and np.array_equal(np.sort(which_m), ma)
    ):
        raise ValueError("the move leaves the equatorial slab")
    wi = np.searchsorted(wa, which_w)
    mi = np.searchsorted(ma, which_m)
    if not np.array_equal(perm[BELT], BELT[wi]) or not np.array_equal(
        perm[MIDDLE], MIDDLE[mi]
    ):
        raise ValueError("unexpected orientation change")
    take = itemgetter(*np.r_[centers, 32 + wi].tolist())
    renumber = bytes.maketrans(
        bytes(range(6, 14)),
        bytes(np.r_[mi.argsort() + 6, mi.argsort() + 10].astype("u1")),
    )
    return lambda x: bytes(take(x)).translate(renumber)


def encoding(pattern):
    word = sum(int(v < 3) << i for i, v in enumerate(pattern[:32]))
    return word + sum((v - 6) << (32 + 3 * i) for i, v in enumerate(pattern[32:]))


def catalogue(cube, alphabet, depth):
    """Build only a sufficient list of short projected routes. Keep all P states."""
    if not 0 <= depth <= 6:
        raise ValueError("choose a depth through 6")
    prior = center_orbit(cube, SIDE, E)
    target = slab(HOME)
    ordinary = {bytes(r) + target[32:] for r in prior}
    allowed = {tuple(r) for r in center_orbit(cube, RL, G)}
    slots = np.searchsorted(SIDE, RL)
    axes = tuple(HOME[SIDE] % 3)

    def compatible(x):
        return (
            all(v < 10 for v in x[32:36])
            and all(v >= 10 for v in x[36:])
            and all(v % 3 == a for v, a in zip(x[:32], axes, strict=True))
            and tuple(x[i] for i in slots) in allowed
        )

    seen = {target}
    frontier: dict[bytes, tuple[int, ...]] = {target: ()}
    moves = {m: transition(cube, m) for m in alphabet}
    result: dict[bytes, tuple[int, ...]] = {x: () for x in ordinary}
    layers = []
    for i in range(1, depth + 1):
        more: dict[bytes, tuple[int, ...]] = {}
        for pattern, path in frontier.items():
            for m, act in moves.items():
                child = act(pattern)
                if child in seen:
                    continue
                seen.add(child)
                if i < depth:
                    more[child] = (*path, m)
                if compatible(child):
                    result.setdefault(child, (*path, m))
        layers.append((i, len(seen), len(result)))
        frontier = more
    return result, layers


def prove(cube):
    """Narrowing wide U/D on a regular P entry gives an equally long solution."""
    side = center_orbit(cube, SIDE, E)
    if len(np.unique(side[:, np.searchsorted(SIDE, ROW)], axis=0)) != len(side):
        raise ValueError("side centre restriction is not injective")
    omit = np.r_[np.setdiff1d(SIDE, ROW), BELT.ravel()]
    keep = np.setdiff1d(np.arange(150), omit)
    mates = np.vstack((MIDDLE, MIDDLE[:, ::-1])).ravel()
    lookup = np.full(150, -1)
    lookup[BELT.ravel()] = mates
    for m in WIDE_E:
        p = cube.perm[m]
        narrow = cube.perm[m - 18 if m in EXTRA else m]
        if not (
            np.array_equal(np.sort(p[keep]), keep)
            and np.array_equal(p[keep], narrow[keep])
        ):
            raise ValueError("narrow turn changes tracked stickers")
        if not np.array_equal(lookup[narrow[BELT.ravel()]], narrow[mates]):
            raise ValueError("a narrow turn broke the paired equatorial edges")
    return len(side), len(keep)


class Expanded:
    """Retain the original G policy and admit additional witnessed P goals."""

    def __init__(self, model, cube, alphabet, depth):
        self.model = model
        items, _ = catalogue(cube, alphabet, depth)
        keys = sorted({encoding(p) for p in items})
        if len(keys) != len(items):
            raise ValueError("packed catalogue collision")
        dev = model.sites.device
        self.table = torch.tensor(keys, device=dev)
        self.bits = 1 << torch.arange(32, device=dev)
        self.labels = 1 << (32 + 3 * torch.arange(8, device=dev))
        self.select = torch.tensor(np.r_[8:12, 20:24, 32:36], device=dev)
        self.target = torch.tensor(HOME[SIDE] % 3, device=dev)

    def __call__(self, x, parity):
        return self.model(x, parity)

    def done(self, x, parity):
        a, b = x.index_select(1, self.model.read).chunk(2, 1)
        w, m = (
            self.model.ids[(6 * a + b).long()]
            .index_select(1, self.select)
            .split([8, 4], dim=1)
        )
        paired = w[:, :, None] == torch.cat((m, (m + 12) % 24), 1)[:, None, :]
        ids = paired.any(2).all(1).nonzero().flatten()
        result = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        if len(ids):
            colors = x[ids].index_select(1, self.model.sites)
            key = ((colors < 3) * self.bits).sum(1) + (
                paired[ids].long().argmax(2) * self.labels
            ).sum(1)
            match = (
                self.table[
                    torch.searchsorted(self.table, key).clamp_max(len(self.table) - 1)
                ]
                == key
            )
            result[ids] = match & (colors % 3 == self.target).all(1)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--depth", type=int, default=5)
    args = parser.parse_args()
    cube = Five(args.geometry)
    print("ordinary side patterns and unchanged stickers", prove(cube))
    for mode, alphabet in [("half", HALF), ("all", WIDE_E)]:
        items, layers = catalogue(cube, alphabet, args.depth)
        print(mode, layers, flush=True)
        for x, path in items.items():
            if path and slab(cube.apply(cube.word(path))) != x:
                raise ValueError("invalid witness")
