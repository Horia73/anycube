"""Bounds for a reusable 4x4 meeting table and the uniform 5x5 OBTM mean."""

from fractions import Fraction
from math import ceil, comb, factorial

from distance import estimates, positions


def axis_words(blocks: int, depth: int) -> list[int]:
    """Count sorted runs on alternating axes with distinct nonzero powers."""
    if blocks < 1 or depth < 0:
        raise ValueError("invalid alphabet or depth")
    words = [1]
    for d in range(1, depth + 1):
        words.append(
            sum(
                words[d - k] * (3 if k == d else 2) * comb(blocks, k) * 3**k
                for k in range(1, min(d, blocks) + 1)
            )
        )
    return words


def positions5() -> int:
    f = factorial
    return f(8) * f(24) ** 3 * f(12) * 3**7 * 2**10 // f(4) ** 12


def minimum_classes(prefix_words: int, coverage: Fraction) -> int:
    """One explicit 4x4 orbit covers at most 48 times the prefix word count."""
    if prefix_words < 1 or not 0 <= coverage <= 1:
        raise ValueError("invalid word count or target coverage")
    return ceil(coverage * positions(4) / (48 * prefix_words))


if __name__ == "__main__":
    # Upper bound through depth 18 from bench/direct444-distance.tsv. The
    # five-turn rewrites preserve the full permutation from every start.
    prefix = 667_113_302_670_733_318_659_212
    required = minimum_classes(prefix, Fraction(9, 10))
    print("minimum explicit orbits for 90% coverage", required)
    print("bytes at one bit per orbit", (required + 7) // 8)
    print("5x5 positions", positions5())
    for d, _, total, cap, mean, _ in estimates(axis_words(4, 52), positions5()):
        if d >= 49:
            print(d, total, float(cap), float(mean))
