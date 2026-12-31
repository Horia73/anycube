"""Counting bounds on the raw, ordered neural NxN search language."""

from collections import Counter
from math import factorial

from obtm_bounds import bounds, decimal, positions


def alphabet(mode, *depths):
    """URFDLB, depth zero for outer turns."""
    return frozenset(
        18 * depth + m
        for depth in (0, *depths)
        for m in range(18)
        if mode == "all"
        or (mode == "half" and (depth == 0 or m % 3 == 1))
        or (
            mode == "second"
            and (m // 3 % 3 != 1 if depth == 0 else m // 3 % 3 == 1 or m % 3 == 1)
        )
    )


def schedule(n):
    if n < 8:
        raise ValueError("use the generic solver for N >= 8")
    first = n // 2 - 1
    front = []
    rest = []
    for mode in ("all", "second"):
        for a in range(first - 1, 0, -1):
            for b in range(first, a, -1):
                front.append(alphabet(mode, a, b))
            front.append(alphabet(mode, a))
    for a in range(1, first):
        for b in range(first, a + 1, -1):
            rest.append(alphabet("half", a, a + 1, b))
        rest.append(alphabet("half", a, a + 1))
    if n % 2 == 0:
        rest.append(alphabet("half", first))
    for k in reversed(range(1, (n - 1) // 2)):
        rest.append(alphabet("half", k))
    rest.append(alphabet("all", 1))
    return front, rest


def canonical_words(stages):
    """Earliest compatible phase, with same-axis sorting within each phase."""
    first = {}
    rules = []
    for j in reversed(range(len(stages))):
        letters = stages[j]
        later = Counter((h, m // 3) for m, h in first.items() if m not in letters)
        first.update(dict.fromkeys(letters, j))
        blocks = Counter(m // 3 for m in letters)
        rules.append((sorted(blocks.items(), reverse=True), list(later.items())))
    rules.reverse()
    yield 1
    rows = [Counter() for _ in stages]
    for m, j in first.items():
        rows[j][m // 3] += 1
    while True:
        yield sum(sum(row.values()) for row in rows)
        new = [Counter() for _ in stages]
        for j, (blocks, later) in enumerate(rules):
            row = rows[j]
            total = sum(row.values())
            if not total:
                continue
            bad = [0, 0, 0]
            for block, choices in blocks:
                axis = block % 3
                bad[axis] += row[block]
                new[j][block] += choices * (total - bad[axis])
            for (dest, block), choices in later:
                new[dest][block] += choices * total
        rows = new


def report(n):
    front, rest = schedule(n)
    pairs = (factorial(24) // factorial(8) ** 3) ** ((n - 2) ** 2 // 4)
    early, _ = bounds((18 * w for w in canonical_words(front)), pairs)
    pop = positions(n)
    full, tails = bounds((72 * w for w in canonical_words(front + rest)), pop)
    return n, decimal(early), decimal(full), sum(2 * t > pop for t in tails)


if __name__ == "__main__":
    for n in (8, 9, 10, 12, 15, 20):
        print(*report(n), flush=True)
