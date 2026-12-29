"""Find short 4x4 solutions independently on one or more large CUDA devices."""

import argparse
import json
import math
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
        q, start, s, *extra = message
        sent = None

        def emit(word, q=q):
            nonlocal sent
            if word != sent:
                port.send((q, word, None))
                sent = word

        if extra:
            row = engine.deepen(s, rank, size, start, emit, *extra)
        else:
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
        self.late_ready = matching == devices and ranking is not None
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

    def solve(
        self, s, seconds=None, incumbent=None, quarter=16, pair29=False, only30=False
    ):
        if only30 and (quarter != 16 or seconds is None or pair29):
            raise ValueError("only30 is a separate late search with quarter 16")
        if pair29 and (quarter != 16 or seconds is None):
            raise ValueError("pair29 requires late search with quarter 16")
        if quarter != 16 and (seconds is None or not 14 <= quarter <= 25):
            raise ValueError(
                "continuation requires --late-seconds and a cutoff of 14 to 25"
            )
        if seconds is not None and (
            not self.late_ready or not math.isfinite(seconds) or seconds < 4
        ):
            raise ValueError("late search requires all ranked workers and at least 4 s")
        if incumbent is not None and seconds is None:
            raise ValueError("an initial word requires late search")
        start = time.perf_counter()
        state = self.cube.apply(s)
        self.seq += 1
        pending = set(self.ports)
        rows = [None] * len(pending)
        best = incumbent
        if best is not None:
            self.cube.verify(state, best)
        extra = () if seconds is None else (seconds, incumbent)
        if only30:
            extra = (seconds, incumbent, quarter, False, True)
        elif pair29:
            extra = (seconds, incumbent, quarter, True)
        elif quarter != 16:
            extra = (seconds, incumbent, quarter)
        for port in self.ports:
            port.send((self.seq, start, s, *extra))
        # A device may still be processing a previous request. Replies are
        # tagged, and the parent can return an earlier verified incumbent.
        while pending:
            left = start + (seconds or 3.78) - time.perf_counter()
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
    p.add_argument(
        "--late-seconds",
        type=float,
        help="total seconds, including the late quarter-turn search",
    )
    p.add_argument(
        "--quarter",
        type=int,
        default=16,
        choices=range(14, 26),
        help="latest wide quarter turn (14 probes only 29-turn reductions, 15 includes earlier turns)",
    )
    layer = p.add_mutually_exclusive_group()
    layer.add_argument(
        "--pair29",
        action="store_true",
        help="also scan 29-turn reductions for quarter 16",
    )
    layer.add_argument(
        "--only30",
        action="store_true",
        help="probe only reductions ending at move 30, after quarter 16",
    )
    args = p.parse_args()
    if args.only30 and (args.quarter != 16 or args.late_seconds is None):
        p.error("--only30 requires --late-seconds and --quarter 16")
    if args.pair29 and (args.quarter != 16 or args.late_seconds is None):
        p.error("--pair29 requires --late-seconds and --quarter 16")
    if args.quarter != 16 and args.late_seconds is None:
        p.error("--quarter requires --late-seconds")
    if args.late_seconds is not None and (
        not math.isfinite(args.late_seconds)
        or args.late_seconds < 4
        or args.matching != args.devices
        or not args.ranking
    ):
        p.error("--late-seconds needs at least 4 s, all matching GPUs, and --ranking")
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
                incumbent = None
                if args.late_seconds is not None and "\t" in line:
                    raw, word = line.rstrip("\r\n").split("\t", 1)
                    s, incumbent = raw.strip(), word.strip()
                else:
                    s = line.strip()
                if any(move not in engine.cube.names for move in s.split()):
                    print(
                        json.dumps({"case": i, "error": "unknown turn"}),
                        file=f,
                        flush=True,
                    )
                    continue
                row = engine.solve(
                    s,
                    args.late_seconds,
                    incumbent,
                    args.quarter,
                    args.pair29,
                    args.only30,
                )
                if incumbent is not None:
                    row["initial_moves"] = len(incumbent.split())
                print(json.dumps(dict(case=i, scramble=s, **row)), file=f, flush=True)
                print(i, row["moves"], row["seconds"], file=sys.stderr, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
