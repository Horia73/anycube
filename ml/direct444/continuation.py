"""Combine timed 4x4 continuations on the same input, checking each seed."""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from cuda444.parallel import Solver


def improve(
    engine,
    scramble,
    seed,
    *,
    seconds16=16.0,
    seconds17=42.0,
    probe30=False,
    probe14=False,
):
    """Run the short and late-quarter branches independently, then keep the best."""
    history = []

    def search(tag, word, seconds, **options):
        row = engine.solve(scramble, seconds, word, **options)
        history.append(dict(phase=tag, **row))
        return row["solution"]

    if seed is None:
        seed = search("initial", None, None)
    if seed is None:
        # A late search can also bootstrap itself when the fast search misses.
        late = search("q16", None, 28, pair29=True)
        if late is None:
            return {
                "solution": None,
                "moves": None,
                "seconds": sum(a["seconds"] for a in history),
                "history": history,
            }
        early = search("early", late, 6, quarter=15)
    else:
        early = search("early", seed, 6, quarter=15)
        limit = 28 if len(seed.split()) > 38 else seconds16
        late = search("q16", seed, limit, pair29=True)
    if len(late.split()) > 38:
        late = search("q17", late, seconds17, quarter=17)
    best = min((late, early), key=lambda word: len(word.split()))
    if len(best.split()) > 38:
        # Keep the probes independent so they can also run on separate
        # devices using the same two-column input.
        options = [best]
        if probe30:
            options.append(search("end30", best, 55, only30=True))
        if probe14:
            options.append(search("q14", best, 27, quarter=14))
        best = min(options, key=lambda word: len(word.split()))
    engine.cube.verify(engine.cube.apply(scramble), best)
    return {
        "solution": best,
        "moves": len(best.split()),
        "seconds": round(sum(a["seconds"] for a in history), 6),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--model", type=Path, default=Path("weights.npz"))
    parser.add_argument("--ranking", type=Path, default=Path("ranking.npz"))
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument(
        "--probe30", action="store_true", help="probe 16+14 reductions above 38"
    )
    parser.add_argument(
        "--probe14", action="store_true", help="probe 14+15 reductions above 38"
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        help="one scramble per line, optionally followed by a tab and a known solution",
    )
    args = parser.parse_args()
    start = time.perf_counter()
    engine = Solver(
        args.geometry, args.model, args.devices, True, args.devices, args.ranking
    )
    try:
        print("ready", time.perf_counter() - start, file=sys.stderr, flush=True)
        reader = args.inputs.open() if args.inputs else nullcontext(sys.stdin)
        with reader as lines:
            for i, line in enumerate(lines, 1):
                s, sep, word = line.rstrip("\r\n").partition("\t")
                result = improve(
                    engine,
                    s,
                    word if sep else None,
                    probe30=args.probe30,
                    probe14=args.probe14,
                )
                print(json.dumps(dict(case=i, scramble=s, **result)), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
