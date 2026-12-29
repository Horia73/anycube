"""Reopen the final 15 moves or allow wide quarter turns during wing pairing."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from cube import Cube
from finish import WINGS

from cuda444.bound import check_index
from cuda444.g2geom import CT


def finish(index, scramble, seed, *, device):
    """Look for a strictly shorter finish from the same prefix, with all turns."""
    cube = index.cube
    start = cube.apply(scramble)
    cube.verify(start, seed)
    word = seed.split()
    if not word:
        return {"solution": "", "probes": 0}
    remaining = min(15, len(word))
    prefix = " ".join(word[:-remaining])
    x, frame = cube.start(cube.apply(prefix, start))
    roots = device(x[None])
    probes = 0
    for d in range(max(0, remaining - 8) + 1):
        checked = 0
        for matches, n, _ in index.solve(roots, d, 1 << 26):
            if int(index.count[0]) > len(index.out):
                raise OverflowError("truncated half-path matches")
            checked += n
            probes += n
            if matches:
                _, path = min(matches, key=lambda a: len(a[1]))
                if len(path) < remaining:
                    best = (prefix + " " + cube.format(path, frame)).strip()
                    cube.verify(start, best)
                    return {"solution": best, "probes": probes}
        k = min(index.max_scan, d)
        if checked != len(index.paths[k]) * len(index.paths[d - k]):
            raise RuntimeError("incomplete forward search")
    return {"solution": seed, "probes": probes}


def check_reduction(cube, state, word):
    facelets = cube.apply(word, state)
    if np.any(np.ptp(facelets[CT].reshape(6, 4), axis=1)):
        raise ValueError("centres are not uniform")
    if not np.array_equal(facelets[WINGS[:12]], facelets[WINGS[12:, ::-1]]):
        raise ValueError("unpaired wings")


def check_returns(engine):
    """A legal mid-search change of axes must leave a reachable ending."""
    import cupy as cp
    from cube import ALLOWED, INVERSE

    from cuda444.g2geom import G2
    from cuda444.returns import center_moves, leading, trailing

    cube = engine.cube
    moves = center_moves(cube)
    left, keys = leading(moves)

    tails = []
    for right, lo, hi in trailing(moves, keys, 1):
        for end, a, b in zip(right, lo, hi):
            w = left[a:b]
            for prefix in w[ALLOWED[w[:, -1], end[0]]]:
                tails.append([*prefix, end[0]])
    rng = np.random.default_rng(6927)
    found = {}
    for size in (5, 9, 10, 11):
        choices = rng.permutation(tails)[:256]
        seq = np.column_stack((rng.choice(G2, (len(choices), size - 5)), choices))
        states = np.stack(
            [
                cube.apply(" ".join(cube.names[i] for i in path))
                for path in INVERSE[seq[:, ::-1]]
            ]
        )
        rows, paths = engine.twin.test(engine.twin.prep(cp.asarray(states)), 0)
        seen = set()
        for row, path in zip(rows.get(), paths.get()):
            turns = path[path < 36]
            if len(turns) != size or turns[-1] < 18 or turns[-1] % 3 == 1:
                continue
            word = " ".join(cube.names[m] for m in turns)
            check_reduction(cube, states[row], word)
            seen.add(int(row))
        if not seen:
            raise RuntimeError(f"no returning path recovered at depth {size}")
        found[size] = len(seen)
    return found


def pairing(engine, scramble, seed, seconds, cutoff, stream):
    """Keep the original word, testing both returning and preserving pairings."""
    import cupy as cp

    from cuda444.stage import sync

    cube = engine.cube
    state = cube.apply(scramble)
    cube.verify(state, seed)
    best = seed
    deadline = sync() + seconds
    totals = {}
    late = {}
    example = None
    parts = []

    def scan(entries, stop):
        nonlocal best, example
        for k, (x, words) in entries.items():
            totals[k] = totals.get(k, 0) + len(x)
            if k <= 17:
                continue
            # A conservative count. Ignore returns ending in a wide half
            # turn even when a quarter turn appears earlier in that path.
            last = words[:, -1]
            mask = (last >= 18) & (last % 3 != 1)
            n = int(cp.count_nonzero(mask))
            late[k] = late.get(k, 0) + n
            if n and (example is None or k > len(example.split())):
                row = int(cp.argmax(mask))
                example = " ".join(cube.names[t] for t in words[row].get())
                check_reduction(cube, state, example)
        best = engine.improve(state, entries, best, 38, stop)

    def scan_long(x, words, stop):
        scan({words.shape[1]: (x, words)}, stop)

    for part in range(27):
        if sync() >= deadline or not best:
            break
        parts.append(part)
        groups = engine.stage.joint(state, 15, False, part, 27, True, split=True)
        short = engine.twin.collect(
            state,
            groups,
            deadline,
            through=29,
            cutoff=cutoff,
            stream_cutoff=stream,
            scan_long=scan_long,
        )
        if short:
            scan(short, deadline)
        del groups, short
    cube.verify(state, best)
    return {
        "solution": best,
        "parts": len(parts),
        "reductions": totals,
        "quarter_end": late,
        "example": example,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--model", type=Path, default=Path("weights.npz"))
    parser.add_argument("--ranking", type=Path, default=Path("ranking.npz"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--mode", choices=["finish", "pairing"], required=True)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--hard-seconds", type=float, default=18)
    parser.add_argument("--cutoff", type=int, default=36)
    parser.add_argument("--stream", type=int, default=4)
    parser.add_argument(
        "--preserving", action="store_true", help="control without new pairing paths"
    )
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.hard_seconds)):
        parser.error("time budgets must be finite and positive")
    if not (1 <= args.cutoff <= 255 and 1 <= args.stream <= 255):
        parser.error("cutoffs must be in 1..255")
    import cupy as cp

    from cuda444.stage import sync

    t = time.perf_counter()
    if args.mode == "finish":
        from cuda444.radius import Radius

        index = Radius(Cube(args.geometry), full_cube=True)
        check_index(index)
        c = index.cube
        for s in ("Fw", "U2 B' Rw F2 Rw' Uw B2", "F Rw U F' L2 Uw' R B2 Fw2 U' Rw"):
            tail = " ".join(
                c.names[c.names.index(m) // 3 * 3 + 2 - c.names.index(m) % 3]
                for m in s.split()[::-1]
            )
            seed = tail + " R R'"
            test = finish(index, s, seed, device=cp.asarray)
            if len(test["solution"].split()) > len(s.split()):
                raise RuntimeError("full suffix control failed")
    else:
        from cuda444.check_matching import test as check
        from cuda444.matching import MatchWorker

        engine = MatchWorker(
            args.geometry, args.model, args.ranking, returns=not args.preserving
        )
        check(engine)
        if not args.preserving:
            print("return controls", check_returns(engine), file=sys.stderr, flush=True)
    print("ready", round(sync() - t, 3), file=sys.stderr, flush=True)
    for i, line in enumerate(args.inputs.read_text().splitlines(), 1):
        s, seed = line.split("\t")
        before = len(seed.split())
        start = sync()
        if args.mode == "finish":
            result = finish(index, s, seed, device=cp.asarray)
        else:
            seconds = args.hard_seconds if before > 38 else args.seconds
            result = pairing(engine, s, seed, seconds, args.cutoff, args.stream)
        length = len(result["solution"].split())
        elapsed = round(sync() - start, 6)
        row = {
            "case": i,
            "scramble": s,
            "before": before,
            "moves": length,
            "seconds": elapsed,
            **result,
        }
        print(json.dumps(row), flush=True)
        print(
            i,
            before,
            length,
            elapsed,
            result.get("parts"),
            sum(result.get("quarter_end", {}).values()),
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
