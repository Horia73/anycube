"""Alternate two release builds of anycube on batches of four 5x5 scrambles.

Run in the repository with prebuilt tables. Both bench5 processes verify all
their answers. Stop at the first difference in the words or phase lengths.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


def measure(binary, source, result):
    run = subprocess.run(
        [binary, "bench5", source, "--out", result],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "CUBE5_TRACE": "1"}, text=True,
    )
    laps = []
    cube = {}
    for line in run.stderr.splitlines():
        match = re.fullmatch(
            r"\s*(.*?)\s+\d+ results, shortest\s+\d+,\s+\d+ ms,\s+(\d+) ms of processor", line
        )
        if match:
            name, cpu = match.groups()
            cube[name] = cube.get(name, 0) + int(cpu)
            if name == "3x3x3":
                if set(cube) != {"centres", "phase C", "phase P", "phase E", "3x3x3"}:
                    raise ValueError(f"Unexpected stages in trace: {cube}")
                laps.append(cube)
                cube = {}
    rows = result.read_text().splitlines()
    if len(rows) != len(laps) or len(rows) != len(source.read_text().splitlines()):
        raise ValueError(f"Missing answers or incomplete trace from {binary}")
    for line, times in zip(rows, laps):
        _, lengths, total, wall, answer = line.split("\t")
        yield (lengths, total, answer), [int(wall), sum(times.values()), times["centres"], times["phase C"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("scrambles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    lines = [s for s in args.scrambles.read_text().splitlines() if s.strip()][:args.limit]
    if not lines:
        parser.error("Provide at least one scramble")
    data = []
    names = ["wall_ms", "cpu_ms", "centres_cpu_ms", "phase_c_cpu_ms"]
    with tempfile.TemporaryDirectory() as tmp, args.out.open("w", newline="") as out:
        src = Path(tmp) / "batch.txt"
        dst = Path(tmp) / "answers.tsv"
        write = csv.writer(out, delimiter="\t", lineterminator="\n").writerow
        write(["case", "first", "moves"] + [f"{b}_{k}" for b in ["old", "new"] for k in names])
        for start in range(0, len(lines), 4):
            src.write_text("\n".join(lines[start:start + 4]) + "\n")
            order = ["old", "new"] if start % 8 == 0 else ["new", "old"]
            binaries = {"old": args.baseline, "new": args.candidate}
            results = {b: list(measure(binaries[b], src, dst)) for b in order}
            for i, ((a, old), (b, new)) in enumerate(zip(results["old"], results["new"])):
                if a != b:
                    raise ValueError(f"Different solutions at case {start + i}: {a}, {b}")
                data.append(old + new)
                write([start + i, order[0], a[1]] + data[-1])
            out.flush()
            print(f"{len(data)} identical solutions", flush=True)
    means = list(map(statistics.mean, zip(*data)))
    for k, old, new in zip(names, means, means[len(names):]):
        print(f"{k} {old:.1f} -> {new:.1f} ({new / old - 1:+.1%})")


if __name__ == "__main__":
    main()
