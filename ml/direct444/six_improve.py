"""Mix complete-cube training paths and larger independently audited phase corpora."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def mixed(n, full, corpora, share=0.25):
    """Sample all auxiliary turns once and draw full trajectories' turns to balance."""
    if not 0 < share < 1:
        raise ValueError("invalid requested full-cube share")
    keys = "dpe" if n == 5 else "ut"
    result = {}
    seen = set()
    for k in keys:
        sources = [d for d in corpora if k + "_x" in d]
        if len(sources) != 1:
            raise ValueError(f"{k} needs exactly one extra corpus")
        extra = sources[0]
        seen.add(id(extra))
        count = len(extra[k + "_x"])
        steps = len(full[k + "_x"])
        if not count or not steps:
            raise ValueError("empty phase")
        # Never drop a full solution's turns. Use balanced repetition.
        copies = max(1, round(count * share / (1 - share) / steps))
        order = np.tile(np.arange(steps), copies)
        for field in "xytw":
            name = k + "_" + field
            a, b = full[name], extra[name]
            if len(a) != steps or len(b) != count or a.dtype != b.dtype:
                raise ValueError(f"inconsistent field {name}")
            if field == "w":
                a, b = a / a.mean(), b / b.mean()
            result[name] = np.concatenate((a[order], b))
        print(
            k,
            "source",
            steps,
            "copies",
            copies,
            "phase",
            count,
            "total",
            len(order) + count,
        )
    if len(seen) != len(corpora):
        raise ValueError("unused corpus")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(5, 6), required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--phase", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--share", type=float, default=0.25)
    args = parser.parse_args()
    with ExitStack() as stack:
        full = stack.enter_context(np.load(args.full, allow_pickle=False))
        corpora = [
            stack.enter_context(np.load(x, allow_pickle=False)) for x in args.phase
        ]
        data = mixed(args.size, full, corpora, args.share)
        np.savez_compressed(args.out, **data)
