"""Count possible shortest words. Separate rigorous bounds from a mixing model."""

import argparse
import csv
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from certify import check_moves
from cube import ALLOWED, Cube


def positions(size: int) -> int:
    f = math.factorial
    if size == 4:
        return f(8) * 3**7 * f(24) ** 2 // (24 * f(4) ** 6)
    if size == 3:
        return f(8) * 3**7 * f(12) * 2**10
    raise ValueError("supported sizes are 3 and 4")


def generators(cube: Cube, size: int) -> np.ndarray:
    if size == 4:
        check_moves(cube)
        return cube.perm
    if size != 3:
        raise ValueError("supported sizes are 3 and 4")
    # Outer turns on the non-centre stickers faithfully represent a 3x3.
    sites = np.flatnonzero(~np.isin(np.arange(96) % 16, [5, 6, 9, 10]))
    return np.searchsorted(sites, cube.raw[:18, sites]).astype(np.uint8)


def pair_rules(moves):
    """Check all forbidden neighbours by equality of labelled permutations."""
    rules = set()
    for i, a in enumerate(moves):
        for j, b in enumerate(moves):
            if ALLOWED[i, j]:
                continue
            if i // 3 == j // 3:
                power = (i % 3 + j % 3 + 2) % 4
                target = moves[i // 3 * 3 + power - 1] if power else np.arange(len(a))
            else:
                if i < j:
                    raise ValueError("non-decreasing rewrite")
                target = b[a]
            if not np.array_equal(a[b], target):
                raise ValueError("invalid commutation or power rule")
            rules.add(bytes([i, j]))
    return rules


def local_rules(moves, window, symbols=None):
    """Keep the shortest, then lexicographically first, local transformation.

    Enumerate words that pass the pair rules in shortlex order. Compare
    every sticker index, including the indices of same-colour centres.
    """
    if not 2 <= window <= 5:
        raise ValueError("choose a window between two and five")
    rules = pair_rules(moves)
    if window == 2:
        return rules
    enabled = np.ones(len(moves), dtype=bool)
    if symbols is not None:
        enabled[:] = False
        enabled[list(symbols)] = True
    parents = np.arange(moves.shape[1], dtype=np.uint8)[None]
    words = np.empty((1, 0), dtype=np.uint8)
    last = np.array([27])
    previous = []
    for depth in range(1, window + 1):
        previous.append(parents)
        i, last = np.where(ALLOWED[last, : len(moves)] & enabled)
        words = np.column_stack((words[i], last.astype(np.uint8)))
        children = np.empty((len(i), parents.shape[1]), np.uint8)
        for start in range(0, len(i), 32768):
            sl = slice(start, start + 32768)
            children[sl] = parents[i[sl, None], moves[last[sl]]]
        parents = children
        if depth <= 2:
            continue
        all_rows = np.concatenate([*previous, parents])
        _, keep = np.unique(all_rows.view(f"V{all_rows.shape[1]}"), return_index=True)
        drop = np.ones(len(all_rows), bool)
        drop[keep] = False
        for word in words[drop[-len(words) :]]:
            b = word.tobytes()
            if not any(
                b[i:j] in rules for i in range(len(b)) for j in range(i + 2, len(b) + 1)
            ):
                rules.add(b)
        del all_rows
    return rules


def automaton(rules, symbols):
    """Integer dynamic program over suffixes that can begin a forbidden word."""
    prefixes = sorted({b""} | {w[:i] for w in rules for i in range(1, len(w))})
    index = {x: i for i, x in enumerate(prefixes)}
    transitions = []
    for prefix in prefixes:
        destinations = []
        for m in symbols:
            end = prefix + bytes([m])
            while end not in rules and end not in index:
                end = end[1:]
            if end not in rules:
                destinations.append(index[end])
        transitions.append(destinations)
    return prefixes, index, transitions


def step(dp, transitions):
    new = [0] * len(dp)
    for count, dest in zip(dp, transitions):
        for j in dest:
            new[j] += count
    return new


def counts(rules: set[bytes], alphabet: int, depth: int) -> list[int]:
    _, _, transitions = automaton(rules, range(alphabet))
    dp = [0] * len(transitions)
    dp[0] = 1
    result = [1]
    for _ in range(depth):
        dp = step(dp, transitions)
        result.append(sum(dp))
    return result


def phases(cube, window):
    """Put wide turns first on each axis so sorting can only advance them."""
    moves = generators(cube, 4)[np.r_[18:27, 0:18]]
    outer = list(range(9, 27))
    result = []
    for symbols in (list(range(27)), [1, 4, 7] + outer, outer):
        result.append(automaton(local_rules(moves, window, symbols), symbols))
    return result


def restricted(machines, quarter, wide, depth):
    """Use local rules within a phase and remember one turn across a cut.

    At each cut retain only the last move. Within a phase every earlier
    replacement uses that phase's alphabet. Removing moves can only shift
    the remaining, more restricted, word earlier.
    """
    if not 0 <= quarter <= wide <= depth:
        raise ValueError("invalid turn limits")
    result = [1]
    dp = [1]
    previous = [b""]
    for (prefixes, index, transitions), length in zip(
        machines, [quarter, wide - quarter, depth - wide]
    ):
        if not length:
            continue
        start = [0] * len(prefixes)
        for word, count in zip(previous, dp):
            # Single-symbol prefixes are present for all 27 symbols
            # because every machine includes all equal-face exclusions.
            start[index[word[-1:]]] += count
        dp = start
        previous = prefixes
        for _ in range(length):
            dp = step(dp, transitions)
            result.append(sum(dp))
    return result


def estimates(words: list[int], n: int):
    """Union bound and an illustrative independent occupancy approximation."""
    cumulative = 0
    mean_floor = Fraction(0)
    model_tail = 1.0
    for d, w in enumerate(words):
        cumulative += w
        cap = min(Fraction(cumulative, n), Fraction(1))
        mean_floor += 1 - cap
        tail = math.exp(-cumulative / n)
        yield d, w, cumulative, cap, mean_floor, model_tail * -math.expm1(-w / n)
        model_tail = tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--size", type=int, default=4, choices=[3, 4])
    parser.add_argument("--window", type=int, default=5, choices=range(2, 6))
    parser.add_argument(
        "--limits", action="store_true", help="compare cutoffs on wide turns"
    )
    args = parser.parse_args()
    if args.limits:
        if args.size != 4:
            parser.error("--limits needs --size 4")
        machines = phases(Cube(args.geometry), args.window)
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "quarter",
                "wide",
                "cdf34",
                "cdf35",
                "cdf36",
                "cdf37",
                "mean_floor",
                "occupancy_mean",
            ]
        )
        for q, w in [
            (14, 27),
            (15, 29),
            (16, 28),
            (16, 29),
            (16, 30),
            (17, 29),
            (17, 30),
            (18, 29),
            (20, 30),
            (22, 32),
            (25, 33),
            (28, 34),
            (32, 34),
            (44, 44),
        ]:
            data = list(estimates(restricted(machines, q, w, 44), positions(4)))
            writer.writerow(
                [
                    q,
                    w,
                    *[float(row[3]) for row in data[34:38]],
                    float(data[-1][4]),
                    sum(row[0] * row[5] for row in data),
                ]
            )
        return
    moves = generators(Cube(args.geometry), args.size)
    rules = local_rules(moves, args.window)
    words = counts(rules, len(moves), 38 if args.size == 4 else 20)
    n = positions(args.size)
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(
        ["depth", "words", "cumulative", "cdf_ceiling", "mean_floor", "occupancy_mass"]
    )
    for d, w, cum, cap, lower, mass in estimates(words, n):
        writer.writerow([d, w, cum, float(cap), float(lower), mass])


if __name__ == "__main__":
    main()
