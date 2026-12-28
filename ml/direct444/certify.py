"""Certify a short OBTM solution by excluding every shorter path, without a model."""

import argparse
from pathlib import Path

import numpy as np
from cube import ANCHOR, SOLVED, Cube, keys


def check_moves(cube: Cube) -> None:
    """Check that the 27 generators cover every physical move in every hold."""
    moves = {p.tobytes() for p in cube.perm}
    if len(moves) != 27 or any(
        np.argsort(p).astype(np.uint8).tobytes() not in moves for p in cube.perm
    ):
        raise ValueError("expected 27 generators closed under inversion")
    for frame in cube.frames:
        for move in cube.raw:
            # Track individual sticker indices, including same-colour centres.
            turned = frame[move]
            fit = (turned[cube.frames[:, ANCHOR]] == ANCHOR).all(1)
            if (
                fit.sum() != 1
                or turned[cube.frames[fit.argmax()]].tobytes() not in moves
            ):
                raise ValueError("a physical move is missing from the search")


def ball(cube: Cube, origin: np.ndarray, radius: int) -> np.ndarray:
    """Include every word, even repeats and cancellations. No beam or move mask."""
    result = np.empty(sum(27**i for i in range(radius + 1)), dtype=np.int64)
    states = origin[None]
    result[0] = keys(states)[0]
    offset = 1
    for level in range(1, radius + 1):
        more = []
        for i in range(0, len(states), 2048):
            children = states[i : i + 2048, cube.perm].reshape(-1, 96)
            result[offset : offset + len(children)] = keys(children)
            offset += len(children)
            if level < radius:
                more.append(children)
        if more:
            states = np.concatenate(more)
    if offset != len(result):
        raise ValueError("missing words")
    return result


def certify(cube: Cube, scramble: str, word: str) -> bool:
    """A collision can make the check inconclusive, never prove a false lower bound."""
    n = len(word.split())
    if n > 11:
        raise ValueError("exhaustive check supports up to 11 moves")
    check_moves(cube)
    state = cube.apply(scramble)
    if not np.array_equal(cube.start(cube.apply(word, state))[0], SOLVED):
        raise ValueError("the candidate does not solve this position")
    if n == 0:
        return True
    left = (n - 1) // 2
    a = ball(cube, cube.start(state)[0], left)
    b = ball(cube, SOLVED, n - 1 - left)
    # Any path of length <= n-1 meets in these two balls. Equal sticker
    # arrays always have equal fingerprints. Only disjointness proves a bound.
    return np.intersect1d(a, b).size == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--scramble", required=True)
    p.add_argument("--solution", required=True)
    args = p.parse_args()
    if not certify(Cube(args.geometry), args.scramble, args.solution):
        raise SystemExit("Inconclusive. Shorter paths could not be excluded.")
    print(f"Optimal at {len(args.solution.split())} OBTM.")
