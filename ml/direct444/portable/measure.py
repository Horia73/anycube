"""Time one request at a time, including writing and reading the complete line."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def measure(command, inputs):
    started = time.perf_counter()
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as worker:
        assert worker.stdin and worker.stdout and worker.stderr
        for line in worker.stderr:
            print(line.rstrip(), file=sys.stderr)
            if line.startswith("ready "):
                break
        else:
            raise RuntimeError("worker failed before accepting inputs")
        print(f"cold startup {time.perf_counter() - started:.3f} s", file=sys.stderr)
        for i, scramble in enumerate(inputs, 1):
            t = time.perf_counter()
            worker.stdin.write(scramble + "\n")
            worker.stdin.flush()
            response = worker.stdout.readline()
            elapsed = time.perf_counter() - t
            if not response:
                raise RuntimeError(worker.stderr.read())
            row = json.loads(response)
            if row["case"] != i or row.get("scramble") != scramble:
                raise ValueError(f"mismatched answer {row}")
            row["search_seconds"] = row["seconds"]
            row["seconds"] = elapsed
            print(json.dumps(row, separators=(",", ":")), flush=True)
        worker.stdin.close()
        if worker.wait() != 0:
            raise RuntimeError(worker.stderr.read())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    measure(
        [args.binary.resolve(), *args.args],
        args.inputs.read_text().splitlines(),
    )
