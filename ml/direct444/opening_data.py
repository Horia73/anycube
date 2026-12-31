"""Build a training bank from checked hybrid paths and exclude evaluation orbits."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from cube import ALLOWED, ANCHOR, SOLVED, Cube


def facelets(text):
    if len(text) != 96:
        raise ValueError("expected 96 facelets")
    return np.array(["URFDLB".index(v) for v in text], dtype=np.uint8)


def orbit(cube, states):
    """Anchor after each of the 24 simultaneous frame and colour changes."""
    rows = np.arange(len(states))
    for hold, frame in enumerate(cube.frames):
        paint = np.argsort(cube.colors[hold]).astype(np.uint8)
        x = paint[states[:, frame]]
        fits = (x[:, cube.frames[:, ANCHOR]] == SOLVED[ANCHOR]).all(2)
        if not (fits.sum(1) == 1).all():
            raise ValueError("invalid anchor")
        turn = fits.argmax(1)
        yield x[rows[:, None], cube.frames[turn]], cube.compose[hold, turn]


def packed(cube, states, words, holds=24):
    """Translate physical paths to the 27 generators in the search frame."""
    if len(words) != len(states) or not words or not 1 <= holds <= 24:
        raise ValueError("missing or unmatched solutions")
    n = len(words)
    length = max(map(len, words))
    moves = np.full((n, length), 36)
    for i, word in enumerate(words):
        moves[i, : len(word)] = word
    colors = np.argsort(cube.colors, axis=1)
    raw = np.vstack([cube.perm, np.arange(96)])
    # The opposite wide block represents the same generator after an
    # extra frame change. Solve the permutation identity for the next hold.
    index = {x.tobytes(): i for i, x in enumerate(cube.frames)}
    frames = np.repeat(np.arange(24)[:, None], 37, axis=1)
    for f in range(24):
        for move in range(36):
            face = colors[f, move // 3 % 6]
            a = (face if move < 18 else 6 + face % 3) * 3 + move % 3
            after = np.argsort(cube.raw[move])[cube.frames[f, cube.perm[a]]]
            frames[f, move] = index[after.astype(np.uint8).tobytes()]
    out = []
    for h, (state, frame) in enumerate(orbit(cube, states)):
        if h >= holds:
            break
        actions = np.empty_like(moves, dtype=np.uint8)
        for t, m in enumerate(moves.T):
            face = colors[frame, m // 3 % 6]
            a = np.where(m < 18, face, 6 + face % 3) * 3 + m % 3
            a[m == 36] = 27
            actions[:, t] = a
            frame = frames[frame, m]
        # Order the commuting turns of a single axis the way the beam does.
        # At most three distinct block turns can occur in one canonical run.
        for _ in range(3):
            for i in range(length - 1):
                a, b = actions[:, i], actions[:, i + 1]
                swap = (a // 3 % 3 == b // 3 % 3) & (a // 3 > b // 3)
                a[swap], b[swap] = b[swap], a[swap]
        legal = (actions[:, 1:] == 27) | ALLOWED[
            actions[:, :-1], np.minimum(actions[:, 1:], 26)
        ]
        # A phase boundary can introduce a repeated block. Merge adjacent
        # powers, including a cancellation that exposes another pair.
        for row in np.flatnonzero(~legal.all(axis=1)):
            path: list[int] = []
            for item in actions[row]:
                if item == 27:
                    break
                turn = int(item)
                at = len(path)
                while (
                    at
                    and path[at - 1] // 3 % 3 == turn // 3 % 3
                    and path[at - 1] // 3 > turn // 3
                ):
                    at -= 1
                if at and path[at - 1] // 3 == turn // 3:
                    amount = (path.pop(at - 1) % 3 + turn % 3 + 2) % 4
                    if amount:
                        path.insert(at - 1, turn // 3 * 3 + amount - 1)
                else:
                    path.insert(at, turn)
            actions[row] = 27
            actions[row, : len(path)] = path
        x = state
        for m in actions.T:
            x = np.take_along_axis(x, raw[m], axis=1)
        if not (x == SOLVED).all():
            raise ValueError("path does not solve in every frame")
        out.append(actions)
    return np.concatenate(out)


def key_orbits(cube, states):
    return [
        min(x) for x in zip(*([s.tobytes() for s in a] for a, _ in orbit(cube, states)))
    ]


def read(cube, path):
    with path.open() as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 9 or int(row[5]) != len(row[8].split()):
                raise ValueError("invalid hybrid output")
            x = facelets(row[7])
            cube.verify(x, row[8])
            yield x, row[8]


def split(cube, samples, blocked, valid, cap):
    if not 0 < valid < len(samples):
        raise ValueError("empty partition")
    excluded = set(key_orbits(cube, blocked))
    keys = key_orbits(cube, np.stack([x for x, _ in samples]))
    if set(keys) & excluded or len(set(keys)) != len(keys):
        raise ValueError("duplicate training or evaluation orbit")
    val = samples[:valid]
    train = [(x, s) for x, s in samples[valid:] if len(s.split()) <= cap]
    if not train:
        raise ValueError("no eligible paths")
    return train, val


def subsets(paths, sizes=(256, 1024)):
    """Select nested samples by root, keeping the 24 holds of each together."""
    if len(paths) % 24 or min(sizes) < 1 or max(sizes) > len(paths) // 24:
        raise ValueError("need 24 holds and enough independent roots")
    views = paths.reshape(24, -1, paths.shape[-1])
    order = np.random.default_rng(864213).permutation(views.shape[1])
    return {n: views[:, order[:n]].reshape(-1, paths.shape[-1]) for n in sizes}


def paired_data(cube, first, second, blocked, count=128):
    """Match the two native solvers on identical starting states."""
    if (
        not 0 < count <= len(first)
        or len(first) != len(second)
        or any(not np.array_equal(a, b) for (a, _), (b, _) in zip(first, second))
    ):
        raise ValueError("unmatched quality comparison")
    ids = np.argsort([len(w.split()) for _, w in first], kind="stable")[:count]
    x = np.stack([first[i][0] for i in ids])
    keys = key_orbits(cube, x)
    if len(set(keys)) != count or set(keys) & set(key_orbits(cube, blocked)):
        raise ValueError("duplicate or held-out quality inputs")
    result = {}
    for name, data in (("shorter", first), ("longer", second)):
        moves = [[cube.names.index(m) for m in data[i][1].split()] for i in ids]
        result[name] = packed(cube, x, moves)
    return ids, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--exclude", type=Path, required=True, help="N x 96 uint8 test inputs"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid", type=int, default=128)
    parser.add_argument("--cap", type=int, default=42)
    parser.add_argument(
        "--study",
        nargs=2,
        type=Path,
        metavar=("DEFAULT", "ALTERNATIVE"),
        help="also build the nested and quality controls",
    )
    args = parser.parse_args()
    cube = Cube(args.geometry)
    samples = [e for p in args.source for e in read(cube, p)]
    blocked = np.load(args.exclude, allow_pickle=False)
    train, val = split(cube, samples, blocked, args.valid, args.cap)
    args.out.mkdir(exist_ok=True, parents=True)
    print("checked", len(samples), "excluded orbits", len(blocked))
    for name, items in (("train", train), ("valid", val)):
        words = [[cube.names.index(m) for m in word.split()] for _, word in items]
        states = np.stack([x for x, _ in items])
        paths = packed(cube, states, words, 24 if name == "train" else 1)
        np.save(args.out / (name + ".npy"), paths)
        if args.study and name == "train":
            for n, subset in subsets(paths).items():
                np.save(args.out / f"t{n}.npy", subset)
        with (args.out / (name + ".tsv")).open("w") as f:
            print("case", "facelets", "single", "single_word", sep="\t", file=f)
            for i, (x, s) in enumerate(items, 1):
                print(
                    i,
                    "".join("URFDLB"[v] for v in x),
                    len(s.split()),
                    s,
                    sep="\t",
                    file=f,
                )
        print(
            name,
            len(items),
            len(paths),
            np.mean(list(map(len, words))),
            sorted(Counter(map(len, words)).items()),
        )

    if args.study:
        a, b = [list(read(cube, path)) for path in args.study]
        reserved = np.vstack((blocked, np.stack([x for x, _ in val])))
        ids, matched = paired_data(cube, a, b, reserved)
        for label, bank in matched.items():
            np.save(args.out / (label + ".npy"), bank)
        with (args.out / "quality.tsv").open("w") as f:
            print(
                "case", "source_row", "facelets", "shorter", "longer", sep="\t", file=f
            )
            for j, i in enumerate(ids, 1):
                print(
                    j,
                    i + 1,
                    "".join("URFDLB"[v] for v in a[i][0]),
                    a[i][1],
                    b[i][1],
                    sep="\t",
                    file=f,
                )


if __name__ == "__main__":
    main()
