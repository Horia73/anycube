"""Remove a 4x4 solution's outer tail and reopen its earlier reduction.

An edit p -> q before suffix S has the effect of appending the permutation
S^-1 p^-1 q S to the original prefix. Multiple such factors compose in
chronological order. Split that product into A B. A necessary condition for
reduction is that A and B^-1 induce the same centre partition and wing
partners. Check the surviving words directly, including both 3x3 parities.
The output retains the shortest prefix per rotated endpoint. To bound all
outer-only repairs, feed --tsv to the native check_outer_edits example.
--equal keeps prefixes that cost as much as the reference. --insertions
adds exactly one or two arbitrary moves at the gaps immediately before
original moves, in addition to zero through --edits substitutions. Multiple
insertions in the same gap preserve their order. Indices in both lists
are zero-based relative to the original prefix. A move of -1 deletes it.

For example, run from the project root with exported 4x4 geometry.

python ml/direct444/four_edits.py --folder target/direct444 --reference bench/direct444-reopen.tsv --out edits.jsonl --tsv edits.tsv
cargo run --release --example check_outer_edits < edits.tsv > proof.tsv
"""

import argparse
import csv
import json
import time
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from math import comb
from pathlib import Path
from typing import TypedDict

import numpy as np
from cube import ALLOWED, Cube
from cuda444.g2geom import CT
from finish import WINGS, unpack
from middle_search import convert

ID = np.arange(96, dtype=np.uint8)
PARTNER = ID.copy()
PARTNER[WINGS[:12]] = WINGS[12:, ::-1]
PARTNER[WINGS[12:, ::-1]] = WINGS[:12]


class Candidate(TypedDict):
    prefix: list[int]
    edits: list[list[int]]
    insertions: list[list[int]]
    packed: list[int]
    gap_capped: int


def substitutions(moves, vocabulary):
    """First allow deletion and width changes, then vary power, face, or axis."""
    if vocabulary == "delete":
        return np.full((len(moves), 1), -1, dtype=np.int16)
    width = {"width": 2, "power": 6, "axis": 12, "all": 36}[vocabulary]
    options = []
    for m in moves:
        choices = [-1, (m + 18) % 36]
        for other in range(36):
            if other == m or other in choices:
                continue
            if (
                width == 36
                or (width == 12 and other // 3 % 3 == m // 3 % 3)
                or (width == 6 and other // 3 % 6 == m // 3 % 6)
            ):
                choices.append(other)
        options.append(choices)
    return np.array(options, dtype=np.int16)


def factors(cube, moves, options):
    width = options.shape[1]
    out = np.empty((len(moves), width, 96), np.uint8)
    suffix = ID
    for i in reversed(range(len(moves))):
        total = cube.raw[int(moves[i]), suffix]
        inverse = total.argsort().astype(np.uint8)
        out[i, 0] = inverse[suffix]
        out[i, 1:] = inverse[cube.raw[options[i, 1:, None], suffix]]
        suffix = total
    return out.reshape(-1, 96)


def words(moves, labels, options):
    return splice_word(moves, *decode(labels, options, 0))


def prefix(moves):
    """Combine commuting powers on each axis, then release all final outer moves."""
    blocks: list[dict[int, int]] = []
    for m in moves:
        face, power = divmod(m, 3)
        if not blocks or next(iter(blocks[-1])) % 3 != face % 3:
            blocks.append({})
        block = blocks[-1]
        block[face] = (block.get(face, 0) + power + 1) % 4
        if not block[face]:
            del block[face]
        if not block:
            blocks.pop()
    result = [3 * f + p - 1 for block in blocks for f, p in block.items()]
    while result and result[-1] < 18:
        result.pop()
    return result


def signatures(p, inv):
    # Centre groups are unordered here. convert() subsequently checks that
    # their colour assignment is a rotation, not an arbitrary permutation.
    cells = inv[:, CT].reshape(-1, 6, 4).copy()
    cells.sort(axis=2)
    groups = cells.view(np.uint32).reshape(-1, 6)
    groups.sort(1)
    pairs = np.take_along_axis(inv, PARTNER[p[:, WINGS[:, 0]]], 1)
    key = np.concatenate((groups.view(np.uint8), pairs), axis=1)
    return np.ascontiguousarray(key).view("V48").ravel()


def half(table, size, width):
    n = len(table) // width
    sites = np.array(list(combinations(range(n), size)), dtype=np.int16)
    choices = np.array(list(product(range(width), repeat=size)), dtype=np.int16)
    labels = (
        (width * sites[:, None, :] + choices).reshape(-1, size)
        if size
        else np.empty((1, 0), dtype=np.int16)
    )
    return index(table, labels)


def index(table, labels):
    p = np.broadcast_to(ID, (len(labels), 96))
    for k in labels.T:
        p = np.take_along_axis(p, table[k], 1)
    inv = np.empty_like(p)
    inv[np.arange(len(p))[:, None], p] = ID
    return labels, signatures(p, inv), signatures(inv, p)


def meet(a, b, width, allow_repeat=False):
    """Join all matching classes, retaining one split per ordered edit set."""
    x, left, _ = a
    y, _, right = b
    order = right.argsort()
    ordered = right[order]
    lo = ordered.searchsorted(left)
    count = ordered.searchsorted(left, side="right") - lo
    i = np.repeat(np.arange(len(x)), count)
    offsets = np.arange(len(i)) - (count.cumsum() - count)[i]
    j = order[lo[i] + offsets]
    if x.shape[1]:
        first, second = x[i, -1] // width, y[j, 0] // width
        ok = first < second
        if allow_repeat:
            ok |= (first == second) & (first % 2 == 0)
        i, j = i[ok], j[ok]
    return np.column_stack((x[i], y[j]))


def matches(table, maximum, width):
    halves = [half(table, k, width) for k in range((maximum + 1) // 2 + 1)]
    for k in range(1, maximum + 1):
        yield k, meet(halves[k // 2], halves[(k + 1) // 2], width)


def splice_table(cube, original, options):
    """Use even slots for insertions immediately before the odd source moves."""
    out = np.empty((2 * len(original), 36, 96), dtype=np.uint8)
    out[1::2, : options.shape[1]] = factors(cube, original, options).reshape(
        len(original), -1, 96
    )
    suffix = ID
    for i in reversed(range(len(original))):
        suffix = cube.raw[original[i], suffix]
        out[2 * i] = suffix.argsort().astype(np.uint8)[cube.raw[:, suffix]]
    return out.reshape(-1, 96)


def splice_sites(n, pattern):
    """I precedes R at a common source index. Repeated I keeps its order."""
    # Ordinals increase strictly after each replacement, weakly otherwise.
    # Subtract earlier replacements to obtain a nondecreasing sequence.
    if not pattern:
        return np.empty((1, 0), dtype=np.int16)
    step = np.array([kind == "R" for kind in pattern], dtype=np.int16)
    offsets = step.cumsum() - step
    sites = np.array(
        list(combinations_with_replacement(range(n - int(offsets[-1])), len(pattern))),
        dtype=np.int16,
    )
    if not len(sites):
        return np.empty((0, len(pattern)), dtype=np.int16)
    return (2 * (sites + offsets) + step).astype(np.int16)


def splices(cube, original, options, maximum, inserts):
    if not 1 <= inserts <= 2 or maximum + inserts > 4:
        raise ValueError("use one or two insertions, up to four total events")
    n, width = options.shape
    table = splice_table(cube, original, options)

    def cost(pattern):
        if not pattern:
            return 1
        sites = comb(n + len(pattern) - 1 - pattern[:-1].count("R"), len(pattern))
        return sites * 36 ** pattern.count("I") * width ** pattern.count("R")

    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def parts(pattern):
        if pattern in cache:
            return cache[pattern]
        slots = splice_sites(n, pattern)
        dims = [range(36 if k == "I" else width) for k in pattern]
        values = np.array(list(product(*dims)), dtype=np.int16)
        labels = (
            (36 * slots[:, None, :] + values).reshape(-1, len(pattern))
            if pattern
            else slots
        )
        out = index(table, labels)
        cache[pattern] = out
        return out

    for r in range(maximum + 1):
        hits = []
        length = inserts + r
        for places in combinations(range(length), inserts):
            pattern = "".join("I" if i in places else "R" for i in range(length))
            # The asymmetric 1+3 join avoids materialising two unrestricted
            # insertions together when they are followed by two deletions.
            cut = min(
                range(1, length) if length > 1 else (0,),
                key=lambda i: cost(pattern[:i]) + cost(pattern[i:]),
            )
            left, right = parts(pattern[:cut]), parts(pattern[cut:])
            hits.append(meet(left, right, 36, allow_repeat=True))
        yield r, np.concatenate(hits)


def decode(labels, options, insertions):
    width = options.shape[1]
    edits = []
    gaps = []
    for raw in labels:
        if insertions:
            slot, change = divmod(int(raw), 36)
            i, kind = divmod(slot, 2)
            if kind == 0:
                gaps.append([i, change])
                continue
        else:
            i, change = divmod(int(raw), width)
        edits.append([i, int(options[i, change])])
    return edits, gaps


def splice_word(original, edits, gaps):
    seq = list(original)
    for i, move in edits:
        seq[i] = move
    for i, move in reversed(gaps):
        seq.insert(i, move)
    return [m for m in seq if m >= 0]


def apply(cube, state, moves):
    for m in moves:
        state = state[cube.raw[m]]
    return state


def neighbours(cube, packed, radius=2):
    states = unpack(packed[None], False)
    distance = {states[0].tobytes(): 0}
    last = np.array([27])
    for depth in range(1, radius + 1):
        parent, last = np.nonzero(ALLOWED[last, :18])
        states = states[parent[:, None], cube.raw[last]]
        for x in states:
            distance.setdefault(x.tobytes(), depth)
    return distance


def orbit(cube, home, nearby):
    # Simultaneous rotations of positions and colours map every outer
    # continuation to one of the same length in each of the 24 views.
    palette = np.argsort(cube.colors, axis=1).astype(np.uint8)
    views = palette[np.arange(len(palette))[:, None], home[cube.frames]]
    encoded = [row.tobytes() for row in views]
    return min(encoded), min(nearby.get(r, 3) for r in encoded)


def examine(
    cube, state, solution, maximum=6, vocabulary="width", equal=False, insertions=0
):
    cube.verify(state, solution)
    original = [cube.names.index(m) for m in solution.split()]
    n = max((i + 1 for i, m in enumerate(original) if m >= 18), default=0)
    if n < 1:
        raise ValueError("the reference has no wide turn")
    original = original[:n]
    ok, data = convert(cube, apply(cube, state, original)[None])
    if len(ok) != 1:
        raise ValueError("the reference does not reduce")
    nearby = neighbours(cube, data[0])
    options = substitutions(original, vocabulary)
    width = options.shape[1]
    maximum = min(maximum, n)
    if insertions:
        batches = splices(cube, original, options, maximum, insertions)
    else:
        batches = matches(factors(cube, original, options), maximum, width)
    winners: dict[bytes, Candidate] = {}
    stats = []
    for k, joined in batches:
        metric = Counter(
            probes=comb(n, k)
            * width**k
            * comb(n + insertions - 1, insertions)
            * 36**insertions,
            joined=len(joined),
        )
        decoded = [decode(e, options, insertions) for e in joined]
        alternatives = [prefix(splice_word(original, *entry)) for entry in decoded]
        # No canonicalization of the reference can count on its own. Every
        # surviving reduction is evaluated on all stickers of the real input.
        if len(alternatives):
            positions = np.stack([apply(cube, state, u) for u in alternatives])
            ok, packed = convert(cube, positions)
            metric["legal"] = len(ok)
            for i, coords, home in zip(ok, packed, unpack(packed, False), strict=True):
                u = alternatives[i]
                if len(u) > n or (len(u) == n and not equal):
                    continue
                key, gap = orbit(cube, home, nearby)
                if gap == 0:
                    metric["same"] += 1
                metric["shorter" if len(u) < n else "equal"] += 1
                if key not in winners:
                    metric["new"] += int(gap > 0)
                    metric["far"] += int(gap > 2)
                elif len(u) >= len(winners[key]["prefix"]):
                    continue
                winners[key] = {
                    "prefix": u,
                    "edits": decoded[i][0],
                    "insertions": decoded[i][1],
                    "packed": coords.tolist(),
                    "gap_capped": gap,
                }
        stats.append(dict(metric))
    return {
        "paid": n,
        "stats": stats,
        "candidates": sorted(winners.values(), key=lambda x: len(x["prefix"])),
    }


def collect(args):
    cube = Cube(args.folder / "geometry.json")
    with args.reference.open() as f:
        refs = list(csv.DictReader(f, delimiter="\t"))
    totals: list[Counter[str]] = [
        Counter() for _ in range(args.edits + int(bool(args.insertions)))
    ]
    cases: Counter[int] = Counter()
    savings: Counter[int] = Counter()
    tail: Counter[int] = Counter()
    begin = time.monotonic()
    with args.out.open("x") as f:
        for i, ref in enumerate(refs[: args.count]):
            state = cube.apply(ref["scramble"])
            result = examine(
                cube,
                state,
                ref["solution"],
                args.edits,
                args.vocabulary,
                args.equal,
                args.insertions,
            )
            if len(ref["solution"].split()) != int(ref["moves"]):
                raise ValueError("reference length mismatch")
            result.update(
                case=int(ref.get("case", i + 1)),
                scramble=ref["scramble"],
                moves=int(ref["moves"]),
            )
            print(json.dumps(result), file=f, flush=True)
            for j, stats in enumerate(result["stats"]):
                totals[j].update(stats)
                cases[j + int(not args.insertions)] += int(
                    any(r.get("new", 0) for r in result["stats"][: j + 1])
                )
            for r in result["candidates"]:
                savings[result["paid"] - len(r["prefix"])] += 1
                tail[result["moves"] - 1 - len(r["prefix"])] += 1
    if args.tsv:
        with args.out.open() as source, args.tsv.open("x") as target:
            for row in map(json.loads, source):
                for i, candidate in enumerate(row["candidates"], 1):
                    prefix_word = " ".join(cube.names[m] for m in candidate["prefix"])
                    print(
                        row["case"],
                        i,
                        row["moves"],
                        row["scramble"],
                        prefix_word,
                        sep="\t",
                        file=target,
                    )
    print(
        json.dumps(
            {
                "edits": totals,
                "cases": dict(cases),
                "saved": dict(savings),
                "tail_budget": dict(tail),
                "seconds": time.monotonic() - begin,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument(
        "--edits",
        type=int,
        choices=range(7),
        help="maximum number of deleted or replaced moves",
    )
    parser.add_argument(
        "--vocabulary",
        choices=("delete", "width", "power", "axis", "all"),
        default="width",
    )
    parser.add_argument(
        "--tsv", type=Path, help="input for examples/check_outer_edits.rs"
    )
    parser.add_argument(
        "--equal",
        action="store_true",
        help="also keep reductions at the original depth",
    )
    parser.add_argument(
        "--insertions",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="exact number of arbitrary turns inserted before the last wide move",
    )
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.edits is None:
        args.edits = (
            4 - args.insertions
            if args.insertions
            else (6 if args.vocabulary == "width" else 4)
        )
    if not args.edits and not args.insertions:
        parser.error("select an edit or insertion")
    if args.insertions and args.edits + args.insertions > 4:
        parser.error("up to four total events with insertions")
    if args.vocabulary in ("all", "axis") and args.edits > 4:
        parser.error("use up to four edits with the larger move sets")
    if args.count is not None and args.count < 1:
        parser.error("count must be positive")
    collect(args)


if __name__ == "__main__":
    main()
