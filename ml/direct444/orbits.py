"""Lossless short-distance training examples modulo the 48 symmetries fixing solved."""

import argparse
from pathlib import Path

import numpy as np
from certify import check_moves
from cube import ANCHOR, SOLVED, Cube
from cuda444.g2geom import symmetry_frames


def keys(states):
    """Compare every sticker in exactly one DBL orientation."""
    return np.ascontiguousarray(states).view("V96").ravel()


class Orbits:
    def __init__(self, cube):
        self.cube = cube
        self.frames = symmetry_frames(cube)
        self.colors = np.argsort(self.frames[:, ::16] // 16, axis=1).astype(np.uint8)
        self.anchor = cube.frames[:, ANCHOR]
        # An action in a new hold may also need a change of hold at its end.
        # Conjugate all 96 sticker indices, including for reflected frames.
        actions = {p.tobytes(): i for i, p in enumerate(cube.perm)}
        mapped = []
        for f in self.frames:
            rotated = np.argsort(f).astype(np.uint8)[cube.perm[:, f]]
            fits = (rotated[:, self.anchor] == ANCHOR).all(2)
            if not (fits.sum(1) == 1).all():
                raise ValueError("ambiguous action frame")
            normalized = np.take_along_axis(
                rotated, cube.frames[fits.argmax(1)], axis=1
            )
            mapped.append([actions[p.tobytes()] for p in normalized])
        labels = np.array(mapped, dtype=np.uint8)
        if not (np.sort(labels, axis=1) == np.arange(27)).all():
            raise ValueError("invalid action map")
        index = {f.tobytes(): i for i, f in enumerate(self.frames)}
        holds = [[index[f[r].tobytes()] for r in cube.frames] for f in self.frames]
        self.actions = labels[holds]

    def images(self, states):
        # The corner to anchor after recolouring depends on the state.
        held = self.colors[np.arange(48)[None, :, None], states[:, self.frames]]
        held = held.reshape(-1, 96)
        fits = (held[:, self.anchor] == SOLVED[ANCHOR]).all(2)
        if not (fits.sum(1) == 1).all():
            raise ValueError("missing or ambiguous DBL corner")
        fix = fits.argmax(1)
        oriented = np.take_along_axis(held, self.cube.frames[fix], axis=1)
        return keys(oriented).reshape(-1, 48), fix.reshape(-1, 48)

    def representatives(self, states):
        """Return one exact key per candidate and the size of its orbit."""
        images, _ = self.images(states)
        first = np.sort(images, axis=1)[:, 0]
        stabilizer = (images == first[:, None]).sum(1)
        if (48 % stabilizer).any():
            raise ValueError("invalid orbit")
        return first, (48 // stabilizer).astype(np.uint8)

    def expand(self, states, masks):
        """Yield all distinct states and optimal move masks in each input orbit."""
        for start in range(0, len(states), 512):
            images, fix = self.images(states[start : start + 512])
            order = np.argsort(images, axis=1)
            ordered = np.take_along_axis(images, order, axis=1)
            distinct = np.ones_like(ordered, dtype=bool)
            distinct[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
            row, col = np.where(distinct)
            sym = order[row, col]
            mapping = self.actions[sym, fix[row, sym]]
            i, m = np.where((masks[start + row, None] >> np.arange(27)) & 1)
            result = np.zeros(len(row), np.uint32)
            np.bitwise_or.at(result, i, np.uint32(1) << mapping[i, m].astype(np.uint32))
            yield images[row, sym].view(np.uint8).reshape(-1, 96), result

    def layers(self, depth):
        """Explore the quotient graph, keeping a path and every optimal first turn."""
        if not 0 <= depth <= 5:
            raise ValueError("supported depths are 0 to 5")
        states = SOLVED[None, :]
        paths = np.full((1, depth), 255, dtype=np.uint8)
        masks = np.zeros(1, np.uint32)
        sizes = np.ones(1, np.uint8)
        seen = self.representatives(states)[0]
        yield paths, masks, sizes
        for d in range(depth):
            candidates = states[:, self.cube.perm].reshape(-1, 96)
            labels, counts = map(
                np.concatenate,
                zip(*(self.representatives(s) for s in chunks(candidates, 512))),
            )
            unique, idx = np.unique(labels, return_index=True)
            take = ~np.isin(unique, seen, assume_unique=True)
            seen = np.concatenate([seen, unique[take]])
            idx = idx[take]
            # Retain actual children so a representative always has a parent path.
            paths = paths[idx // 27]
            paths[:, d] = idx % 27
            sizes = counts[idx]
            parents = np.sort(
                np.concatenate([self.images(s)[0].ravel() for s in chunks(states, 512)])
            )
            states = candidates[idx]
            masks = np.zeros(len(idx), dtype=np.uint32)
            for i, block in enumerate(chunks(states, 1024)):
                children = keys(block[:, self.cube.perm])
                where = np.searchsorted(parents, children)
                good = parents[np.minimum(where, len(parents) - 1)] == children
                masks[i * 1024 : i * 1024 + len(block)] = good.reshape(-1, 27) @ (
                    1 << np.arange(27)
                )
            if not masks.all():
                raise ValueError("new position without a shortest predecessor")
            yield paths, masks, sizes


def chunks(array, n):
    for i in range(0, len(array), n):
        yield array[i : i + n]


def replay(cube, paths):
    states = np.broadcast_to(SOLVED, (len(paths), 96)).copy()
    for moves in paths.T:
        active = moves != 255
        states[active] = np.take_along_axis(
            states[active], cube.perm[moves[active]], axis=1
        )
    return states


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    check_moves(cube)
    layers = list(Orbits(cube).layers(5))
    for depth, (paths, masks, sizes) in enumerate(layers):
        print(depth, len(paths), sizes.sum(), flush=True)
    paths, masks, sizes = map(np.concatenate, zip(*layers))
    np.savez_compressed(
        args.save,
        from_solved=paths,
        optimal_first_mask=masks,
        orbit_size=sizes,
        solved=SOLVED,
        generators=cube.perm,
        names=cube.names[:27],
    )
