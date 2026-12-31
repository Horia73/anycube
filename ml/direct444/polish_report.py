"""Replay both 4x4 suffix experiments and export exact restricted phase labels."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from cube import Cube
from opening_data import facelets, key_orbits

P3 = [0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 13, 15, 16, 17, 19, 22, 25]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def compare(name, a, b):
    delta = np.asarray(a) - b
    low, high = np.percentile(
        np.random.default_rng(42).choice(delta, (10000, len(a))).mean(1), [2.5, 97.5]
    )
    print(
        f"{name} {np.mean(a):.6f} -> {np.mean(b):.6f}, "
        f"saved {delta.mean():.4f} [{low:.4f}, {high:.4f}], "
        f"W/T/L {(delta > 0).sum()}/{(delta == 0).sum()}/{(delta < 0).sum()}"
    )


def polish(cube, bench, suffix, size):
    source = rows(bench / f"direct444-opening{suffix}.tsv")
    output = rows(bench / f"direct444-polish{suffix}.tsv")
    assert len(source) == len(output) == size
    starts = []
    for case, (before, row) in enumerate(zip(source, output, strict=True), 1):
        assert str(case) == before["case"] == row["case"]
        assert row["facelets"] == before["facelets"]
        assert row["seed_word"] == before["wide_word"]
        assert row["seed"] == before["wide"]
        root = facelets(row["facelets"])
        starts.append(root)
        cube.verify(root, before["native_word"])
        assert len(before["native_word"].split()) == int(before["native"])
        words = {}
        for field in ("seed", "outer", "middle", "early", "best"):
            word = row[f"{field}_word"]
            cube.verify(root, word)
            words[field] = word.split()
            assert len(words[field]) == int(row[field])
        for field, cut in (("outer", "w"), ("middle", "q"), ("early", "cut")):
            k = int(row[cut])
            assert words[field][:k] == words["seed"][:k]
        first = min((words[name] for name in ("seed", "outer", "middle")), key=len)
        assert len(first) == int(row["first"])
        assert min(first, words["early"], key=len) == words["best"]

    def col(*fields):
        return np.array([min(int(row[field]) for field in fields) for row in output])

    print(f"\n{size} direct paths, {col('outer_optimal').sum()} certified outer tails")
    for x, y in (
        ("seed", "outer"),
        ("outer", "first"),
        ("first", "best"),
        ("seed", "best"),
    ):
        compare(y, col(x), col(y))
    native = np.array([int(row["native"]) for row in source])
    compare("native vs repair", native, col("best"))
    compare("native plus repair", native, np.minimum(native, col("best")))
    if "single" in source[0]:
        for root, row in zip(starts, source, strict=True):
            cube.verify(root, row["single_word"])
            assert len(row["single_word"].split()) == int(row["single"])
        hybrid = np.array([int(row["single"]) for row in source])
        compare("GPU hybrid vs repair", hybrid, col("best"))
    print(
        "added seconds",
        col("total_us").mean() / 1e6,
        "at most 40",
        (col("best") <= 40).sum(),
    )
    return starts


def frame_of(cube, physical, local):
    # The Rust solver can rotate the hold and rename the six colours
    # independently. Recover these from stickers without relying on frame IDs.
    for h, f in enumerate(cube.frames):
        paint = np.empty(6, np.uint8)
        paint[physical[f]] = local
        if np.array_equal(paint[physical[f]], local):
            return h
    raise ValueError("inconsistent phase frame")


def physical_word(cube, h, word):
    moves = [cube.names.index(token) for token in word.split()]
    return " ".join(
        cube.names[(m // 18) * 18 + int(cube.colors[h, m // 3 % 6]) * 3 + m % 3]
        for m in moves
    )


def lessons(cube, bench, out, endpoints):
    with (bench / "default-results.tsv").open() as f:
        source = list(csv.reader(f, delimiter="\t"))
    labels = rows(bench / "direct444-lessons.tsv")
    candidates = defaultdict(list)
    for r in rows(bench / "direct444-choices.tsv"):
        candidates[int(r["case"])].append(r)
    assert len(source) == len(labels) == len(candidates) == 1000
    roots, decisions, stats, examples = [], [], [], []
    for i, (before, row) in enumerate(zip(source, labels, strict=True), 1):
        assert int(before[0]) + 1 == i == int(row["case"])
        assert before[7] == row["origin"]
        origin = facelets(row["origin"])
        roots.append(origin)
        cube.verify(origin, before[8])
        cut = int(row["cut"])
        d = int(row["distance"])
        old = int(row["old"])
        assert cut == int(before[1]) + int(before[2])
        assert d <= old == int(before[3])
        word = before[8].split()
        start = cube.apply(" ".join(word[:cut]), origin)
        local = facelets(row["facelets"])
        h = frame_of(cube, start, local)
        original = " ".join(word[cut : cut + old])
        assert physical_word(cube, h, row["old_word"]) == original
        old_total, new_total = int(row["old_total"]), int(row["new_total"])

        def check(witness, physical, finish, length, total, h=h, cut=cut, start=start):
            assert physical_word(cube, h, witness) == physical
            assert len(witness.split()) == length
            assert all(cube.names.index(t) in P3 for t in witness.split())
            assert all(cube.names.index(t) < 18 for t in finish.split())
            assert total == cut + length + len(finish.split())
            cube.verify(start, f"{physical} {finish}")

        check(row["old_word"], original, row["old_finish"], old, old_total)
        check(row["witness"], row["physical"], row["new_finish"], d, new_total)
        state = local
        for left, move in enumerate(row["witness"].split()):
            action = cube.names.index(move)
            decisions.append((i, state, d - left, action))
            state = state[cube.raw[action]]
        totals = [[], []]
        for choice in candidates[i]:
            extra = int(choice["extra"])
            assert extra in (0, 1)
            assert int(choice["rank"]) == len(totals[extra]) + 1 <= 8
            total = int(choice["total"])
            check(
                choice["witness"],
                choice["physical"],
                choice["finish"],
                d + extra,
                total,
            )
            if endpoints:
                # The searched finish is an upper bound on the remaining
                # cost. The exact distance to the phase goal is separate.
                examples.append(
                    (
                        i,
                        cube.apply(choice["witness"], local),
                        d,
                        extra,
                        total - cut - d - extra,
                    )
                )
            totals[extra].append(total)
        # Match the number of finish evaluations to the shortest-only
        # search for each root. Allocate half to the next depth if possible.
        n = len(totals[0])
        k = min(n // 2, len(totals[1]))
        matched = min(totals[0][: n - k] + totals[1][:k])
        best = min(totals[0] + totals[1])
        stats.append(
            (
                old,
                d,
                old_total,
                new_total,
                totals[0][0],
                min(totals[0]),
                matched,
                best,
                int(before[5]),
            )
        )
    if out:
        ids, states, distances, moves = zip(*decisions)
        np.savez_compressed(
            out,
            root=np.array(ids, np.uint16),
            state=np.stack(states),
            distance=np.array(distances, np.uint8),
            action=np.array(moves, np.uint8),
        )
    if endpoints:
        ids, states, distances, extras, costs = zip(*examples)
        np.savez_compressed(
            endpoints,
            root=np.array(ids, np.uint16),
            state=np.stack(states),
            phase_distance=np.array(distances, np.uint8),
            extra=np.array(extras, np.uint8),
            outer_length=np.array(costs, np.uint8),
        )
    old, d, seed, short, first, ranked, mixed, plus, original = np.array(stats).T
    print(
        f"\n{len(roots)} phase roots, {len(decisions)} decisions, {sum(map(len, candidates.values()))} candidates"
    )
    compare("phase length", old, d)
    compare("only shortened phases", seed[old > d], short[old > d])
    compare("replace if shorter", seed, short)
    compare("rank at optimum", first, ranked)
    compare("same finish count, mixed depths", ranked, mixed)
    compare("also try +1", ranked, plus)
    compare("preserve reference reduction", seed, np.minimum(seed, plus))
    compare(
        "preserve native answer", original, np.minimum(original, np.minimum(seed, plus))
    )
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--bench", default=Path("bench"), type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--endpoints", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run replay checks with assertions enabled")
    cube = Cube(args.geometry)
    dev = polish(cube, args.bench, "", 128)
    fresh = polish(cube, args.bench, "-fresh", 64)
    training = lessons(cube, args.bench, args.out, args.endpoints)
    keys = key_orbits(cube, np.stack(dev + fresh + training))
    assert len(set(keys)) == len(keys)
    print("All sticker replays passed and original root orbits are distinct.")


if __name__ == "__main__":
    main()
