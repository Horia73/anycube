"""Find short 4x4 solutions independently on one or more large CUDA devices."""

import argparse
import json
import sys
import time
from contextlib import nullcontext
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

import numpy as np
from cube import Cube


def allocation(device, total, matching):
    """Each search independently covers its own set of first-turn partitions."""
    if not 0 <= matching <= total or not 0 <= device < total:
        raise ValueError("invalid device count")
    if device < matching:
        return True, device, matching
    return False, device - matching, total - matching


def worker(port, geometry, model, device, total, warm, check, count, ranking):
    import cupy as cp
    import torch

    from cuda444.fast import Worker

    matching, rank, size = allocation(device, total, count)

    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    cp.cuda.Device(device).use()
    if matching:
        from cuda444.matching import MatchWorker

        engine = MatchWorker(geometry, model, ranking)
    else:
        engine = Worker(geometry, model)
    if check and rank == 0:
        if matching:
            from cuda444.check_matching import test
        else:
            from cuda444.check_fast import test

        test(engine)
    # Trigger kernel compilation before accepting timed requests.
    engine.shard(warm, rank, size)
    port.send(("ready", device))
    while True:
        message = port.recv()
        if message is None:
            break
        q, start, s = message
        sent = None

        def emit(word, q=q):
            nonlocal sent
            if word != sent:
                port.send((q, word, None))
                sent = word

        row = engine.shard(s, rank, size, start, emit)
        row["search"] = "matching" if matching else "split"
        port.send((q, row.pop("solution"), row))


class Solver:
    def __init__(self, geometry, model, devices, check=False, matching=0, ranking=None):
        if not 1 <= devices <= 27:
            raise ValueError("use between 1 and 27 devices")
        allocation(0, devices, matching)
        if ranking is not None and not matching:
            raise ValueError("ranking requires at least one matching GPU")
        self.cube = Cube(geometry)
        warm = " ".join(
            self.cube.names[i]
            for i in np.random.default_rng(1409).integers(27, size=100)
        )
        self.seq = 0
        self.ports = {}
        self.workers = []
        ctx = get_context("spawn")
        try:
            for i in range(devices):
                parent, child = ctx.Pipe()
                p = ctx.Process(
                    target=worker,
                    args=(
                        child,
                        geometry,
                        model,
                        i,
                        devices,
                        warm,
                        check,
                        matching,
                        ranking,
                    ),
                )
                p.start()
                child.close()
                self.ports[parent] = i
                self.workers.append(p)
            for port, i in self.ports.items():
                if port.recv() != ("ready", i):
                    raise RuntimeError("failed to start GPU")
        except BaseException:
            self.close()
            raise

    def close(self):
        for port in self.ports:
            try:
                port.send(None)
            except (OSError, EOFError):
                pass
            port.close()
        for p in self.workers:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
                p.join()

    def solve(self, s):
        start = time.perf_counter()
        state = self.cube.apply(s)
        self.seq += 1
        pending = set(self.ports)
        rows = [None] * len(pending)
        best = None
        for port in self.ports:
            port.send((self.seq, start, s))
        # A device may still be processing a previous request. Replies are
        # tagged, and the parent can return an earlier verified incumbent.
        while pending:
            left = start + 3.78 - time.perf_counter()
            if left <= 0:
                break
            ready = wait(pending, timeout=left)
            for port in ready:
                q, word, row = port.recv()
                if q != self.seq:
                    continue
                if row is not None:
                    pending.remove(port)
                    rows[self.ports[port]] = row
                if word is not None and (
                    best is None or len(word.split()) < len(best.split())
                ):
                    self.cube.verify(state, word)
                    best = word
        moves = None if best is None else len(best.split())
        return {
            "solution": best,
            "moves": moves,
            "seconds": round(time.perf_counter() - start, 6),
            "workers": rows,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--inputs", type=Path, required=True, help="scramble file or - for stdin"
    )
    p.add_argument(
        "--out", type=Path, required=True, help="new JSONL file or - for stdout"
    )
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--matching",
        type=int,
        default=0,
        metavar="N",
        help="use the full wing matching index on the first N GPUs (H200)",
    )
    p.add_argument("--ranking", type=Path, help="learned wing pairing priorities (npz)")
    args = p.parse_args()
    t = time.perf_counter()
    engine = Solver(
        args.geometry, args.model, args.devices, args.check, args.matching, args.ranking
    )
    try:
        print("ready", time.perf_counter() - t, file=sys.stderr, flush=True)
        reader = (
            nullcontext(sys.stdin) if str(args.inputs) == "-" else args.inputs.open()
        )
        writer = nullcontext(sys.stdout) if str(args.out) == "-" else args.out.open("x")
        with reader as lines, writer as f:
            for i, line in enumerate(lines):
                s = line.strip()
                if any(move not in engine.cube.names for move in s.split()):
                    print(
                        json.dumps({"case": i, "error": "unknown turn"}),
                        file=f,
                        flush=True,
                    )
                    continue
                row = engine.solve(s)
                print(json.dumps(dict(case=i, scramble=s, **row)), file=f, flush=True)
                print(i, row["moves"], row["seconds"], file=sys.stderr, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
