"""What fraction of 5x5 and 6x6 answers must keep wide quarter turns available late?"""

import argparse
import csv
from fractions import Fraction
from functools import cache
from itertools import accumulate, combinations
from math import comb, prod
from pathlib import Path
from statistics import mean

from obtm_bounds import decimal, positions

LIMIT = 120


@cache
def balls(powers):
    """Count reduced words through each length for symmetric turn sets.

    Each entry counts allowed nontrivial powers of a block on one axis.
    All three axes have the same menu. A run uses a sorted subset once.
    """
    s = [sum(prod(c) for c in combinations(powers, j)) for j in range(len(powers) + 1)]
    exact = [1]
    for d in range(1, LIMIT + 1):
        exact.append(
            sum(
                s[j] * (3 if d == j else 2) * exact[d - j]
                for j in range(1, min(d, len(powers)) + 1)
            )
        )
    return tuple(accumulate(exact))


@cache
def late_quarters(n, budget):
    """Include up to budget wide quarter turns within one segment."""
    if not 0 <= budget <= LIMIT:
        raise ValueError("invalid late quarter turn allowance")
    runs = []
    for outside in range(3):
        for wide in range(n - 2):
            length = outside + wide
            if not length:
                continue
            choices = comb(2, outside) * 3**outside * comb(n - 3, wide)
            for k in range(min(wide, budget) + 1):
                runs.append((length, k, choices * comb(wide, k) * 2**k))
    dp = [[1] + [0] * budget]
    for d in range(1, LIMIT + 1):
        row = [0] * (budget + 1)
        for j, k, num in runs:
            if d >= j:
                mult = (3 if d == j else 2) * num
                for i in range(k, min(budget, d) + 1):
                    row[i] += mult * dp[d - j][i - k]
        dp.append(row)
    return tuple(accumulate(map(sum, dp)))


def profile(n, quarter, outer=0, deepest=None, late=0):
    """Upper counts of positions solved within d moves, d from 0 to LIMIT."""
    if n not in (5, 6) or not 0 <= quarter <= LIMIT or not 0 <= outer <= LIMIT:
        raise ValueError("invalid size or deadline")
    if deepest is None:
        deepest = LIMIT
    elif n != 6 or not quarter <= deepest <= LIMIT or late:
        raise ValueError("expected an ordered three-layer deadline for 6x6")
    free = balls((3,) * (n - 1))
    half = late_quarters(n, late)
    shallow = balls((3, 3, 1, 1))
    face = balls((3, 3))
    pop = positions(n)
    upper = []
    for d in range(LIMIT + 1):
        prefix = max(0, d - outer)
        a = min(quarter, prefix)
        b = min(deepest, prefix)
        # Work backwards from solved. Up to four segments, each closed
        # under rotations. The segment lengths are monotone in d.
        count = face[d - prefix] * shallow[prefix - b] * half[b - a] * free[a]
        upper.append(min(pop, free[d], count))
    return upper


def floor(n, counts):
    pop = positions(n)
    # A finite sum of tail lower bounds also works for an infeasible policy.
    return Fraction(sum(pop - c for c in counts), pop)


def escape(n, counts, target):
    """Necessary fraction of answers violating the restrictions to meet a mean."""
    pop = positions(n)
    free = balls((3,) * (n - 1))

    def possible(x):
        return (
            sum(pop - min(pop, a, b + x) for a, b in zip(free, counts, strict=True))
            <= target * pop
        )

    if not possible(pop):
        raise ValueError("target below the unrestricted counting floor")
    lo, hi = -1, pop
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if possible(mid):
            hi = mid
        else:
            lo = mid
    return Fraction(hi, pop)


def landmarks(word):
    tokens = word.split()
    q = max(
        (i for i, t in enumerate(tokens, 1) if "w" in t and not t.endswith("2")),
        default=0,
    )
    z = max((i for i, t in enumerate(tokens, 1) if "w" in t), default=0)
    t = max((i for i, t in enumerate(tokens, 1) if t.startswith("3")), default=0)
    return q, t, len(tokens) - z


def observed(folder):
    with (folder / "skeleton5-answers.tsv").open() as f:
        five = [r[1] for r in csv.reader(f, delimiter="\t")]
    with (folder / "palettes6.tsv").open() as f:
        six = [
            r["solution"]
            for r in csv.DictReader(f, delimiter="\t")
            if r["mode"] == "factor"
        ]
    with (folder / "palettes6-direct.tsv").open() as f:
        uniform = [r["factor_word"] for r in csv.DictReader(f, delimiter="\t")]
    for name, words, count in (
        ("5", five, 64),
        ("6-walk", six, 64),
        ("6-direct", uniform, 32),
    ):
        if len(words) != count or not all(words):
            raise ValueError("missing words")
        print(name, len(words), "last wide quarter, last depth three, outer tail")
        for group in zip(*(landmarks(w) for w in words), strict=True):
            print("  mean, min, max", mean(group), min(group), max(group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    observed(args.folder)
    with args.out.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "n",
                "target",
                "wide_quarter_deadline",
                "exceptions_after_deadline",
                "outer_min",
                "last_depth3_max",
                "mean_floor",
                "target_or_better_upper_pct",
                "must_break_lower_pct",
            ]
        )
        for n, target, cap, tail in [(5, 55, 20, 11), (6, 80, 37, 13)]:
            for m, end in [(0, None), (tail, None), (16, None)] + (
                [(tail, 64)] if n == 6 else []
            ):
                first = None
                options = [(q, 0) for q in range(min(target, end or target) + 1)]
                if end is None:
                    options.append((LIMIT, 0))
                    options += [(cap, k) for k in range(1, 8)]
                for q, k in options:
                    counts = profile(n, q, m, end, k)
                    lo = floor(n, counts)
                    if first is None and not k and lo <= target:
                        first = q
                    c = Fraction(100 * counts[target], positions(n))
                    # Round upper bounds up, lower bounds down.
                    upper = decimal(
                        Fraction(-(-c.numerator * 10**6 // c.denominator), 10**6)
                    )
                    row = [
                        n,
                        target,
                        q,
                        k,
                        m,
                        end,
                        decimal(lo),
                        upper,
                        decimal(100 * escape(n, counts, target)),
                    ]
                    writer.writerow(row)
                    if q == cap and not k:
                        print("observed envelope", row)
                print(n, "tail", m, "depth3", end, "first deadline not excluded", first)


if __name__ == "__main__":
    main()
