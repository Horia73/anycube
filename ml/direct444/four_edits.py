"""Remove a 4x4 solution's outer tail and reopen its earlier reduction.

An edit p -> q before suffix S has the effect of appending the permutation
S^-1 p^-1 q S to the original prefix. Multiple such factors compose in
chronological order. Split that product into A B. A necessary condition for
reduction is that A and B^-1 induce the same centre partition and wing
partners. Check the surviving words directly, including both 3x3 parities.
The output retains the shortest prefix per rotated endpoint. To bound all
outer-only repairs, feed --tsv to the native check_outer_edits example.
For example, run from the project root with exported 4x4 geometry.

python ml/direct444/four_edits.py --folder target/direct444 --reference bench/direct444-reopen.tsv --out edits.jsonl --tsv edits.tsv
cargo run --release --example check_outer_edits < edits.tsv > proof.tsv
"""

import argparse
import csv
import json
import time
from collections import Counter
from itertools import combinations, product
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
    packed: list[int]
    gap_capped: int


def substitutions(moves, vocabulary):
    """First allow deletion and width changes, then vary power, face, or axis."""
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
    m = np.array(moves, dtype=int)
    m[labels // options.shape[1]] = options.ravel()[labels]
    return m[m >= 0].tolist()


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
    p = np.broadcast_to(ID, (len(labels), 96))
    for k in labels.T:
        p = np.take_along_axis(p, table[k], 1)
    inv = np.empty_like(p)
    inv[np.arange(len(p))[:, None], p] = ID
    return labels, signatures(p, inv), signatures(inv, p)


def meet(a, b, width):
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
        ok = x[i, -1] // width < y[j, 0] // width
        i, j = i[ok], j[ok]
    return np.column_stack((x[i], y[j]))


def matches(table, maximum, width):
    halves = [half(table, k, width) for k in range((maximum + 1) // 2 + 1)]
    for k in range(1, maximum + 1):
        yield k, meet(halves[k // 2], halves[(k + 1) // 2], width)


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
    # Simultaneously rotate positions and recolour; every outer continuation
    # maps bijectively to one of the same length from each of these 24 views.
    palette = np.argsort(cube.colors, axis=1).astype(np.uint8)
    views = palette[np.arange(len(palette))[:, None], home[cube.frames]]
    encoded = [row.tobytes() for row in views]
    return min(encoded), min(nearby.get(r, 3) for r in encoded)


def examine(cube, state, solution, maximum=6, vocabulary="width"):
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
    table = factors(cube, original, options)
    winners: dict[bytes, Candidate] = {}
    stats = []
    for k, joined in matches(table, min(maximum, n), width):
        metric = Counter(probes=comb(n, k) * width**k, joined=len(joined))
        alternatives = [prefix(words(original, e, options)) for e in joined]
        # No canonicalization of the reference can count on its own. Every
        # surviving reduction is evaluated on all stickers of the real input.
        if len(alternatives):
            positions = np.stack([apply(cube, state, u) for u in alternatives])
            ok, packed = convert(cube, positions)
            metric["legal"] = len(ok)
            for i, coords, home in zip(ok, packed, unpack(packed, False), strict=True):
                u = alternatives[i]
                if len(u) >= n:
                    continue
                key, gap = orbit(cube, home, nearby)
                if gap == 0:
                    metric["same"] += 1
                metric["shorter"] += 1
                if key not in winners:
                    metric["new"] += int(gap > 0)
                    metric["far"] += int(gap > 2)
                elif len(u) >= len(winners[key]["prefix"]):
                    continue
                winners[key] = {
                    "prefix": u,
                    "edits": [
                        [int(k // width), int(options.ravel()[k])] for k in joined[i]
                    ],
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
    totals: list[Counter[str]] = [Counter() for _ in range(args.edits)]
    cases: Counter[int] = Counter()
    savings: Counter[int] = Counter()
    tail: Counter[int] = Counter()
    begin = time.monotonic()
    with args.out.open("x") as f:
        for i, ref in enumerate(refs[: args.count]):
            state = cube.apply(ref["scramble"])
            result = examine(cube, state, ref["solution"], args.edits, args.vocabulary)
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
                cases[j + 1] += int(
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
    parser.add_argument("--edits", type=int, choices=range(1, 7))
    parser.add_argument(
        "--vocabulary", choices=("width", "power", "axis", "all"), default="width"
    )
    parser.add_argument(
        "--tsv", type=Path, help="input for examples/check_outer_edits.rs"
    )
    parser.add_argument("--count", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.edits is None:
        args.edits = 6 if args.vocabulary == "width" else 4
    if args.vocabulary in ("all", "axis") and args.edits > 4:
        parser.error("use up to four edits with the larger move sets")
    if args.count is not None and args.count < 1:
        parser.error("count must be positive")
    collect(args)


if __name__ == "__main__":
    main()
