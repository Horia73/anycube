"""Alternate two release builds of anycube on batches of four 5x5 scrambles.

Run in the repository with prebuilt tables. Both bench5 processes verify all
their answers. Stop at the first difference in the words or phase lengths
unless --allow-changes is set. In that case record both lengths and replay
the new words with the old binary after timing finishes. Use --keep-best
to save the shorter answer per scramble in the format of anycube verify.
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
            # Extra phase-B variants still belong to centre staging.
            if name == "insert":
                name = "centres"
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


def verify(binary, src, words):
    src.write_text("".join(words))
    check = subprocess.run(
        [binary, "verify", "--size", "5", src], stdout=subprocess.PIPE, text=True, check=True
    ).stdout
    if not check.startswith(f"{len(words)} of {len(words)} solved,"):
        raise ValueError(check)
    print(check, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("scrambles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warm-up", action="store_true", help="Run the first scramble once per binary before timing")
    parser.add_argument("--allow-changes", action="store_true")
    parser.add_argument("--keep-best", type=Path, metavar="PATH")
    args = parser.parse_args()
    if args.keep_best and args.keep_best.resolve() in {args.scrambles.resolve(), args.out.resolve()}:
        parser.error("--keep-best must be a separate file")
    lines = [s for s in args.scrambles.read_text().splitlines() if s.strip()][:args.limit]
    if not lines:
        parser.error("Provide at least one scramble")
    data = []
    lengths = []
    replay = []
    winners = []
    names = ["wall_ms", "cpu_ms", "centres_cpu_ms", "phase_c_cpu_ms"]
    with tempfile.TemporaryDirectory() as tmp, args.out.open("w", newline="") as out:
        src = Path(tmp) / "batch.txt"
        dst = Path(tmp) / "answers.tsv"
        if args.warm_up:
            src.write_text(lines[0] + "\n")
            for binary in (args.baseline, args.candidate):
                list(measure(binary, src, dst))
        write = csv.writer(out, delimiter="\t", lineterminator="\n").writerow
        moves = ["old_moves", "new_moves"] if args.allow_changes else ["moves"]
        write(["case", "first"] + moves + [f"{b}_{k}" for b in ["old", "new"] for k in names])
        for start in range(0, len(lines), 4):
            src.write_text("\n".join(lines[start:start + 4]) + "\n")
            order = ["old", "new"] if start % 8 == 0 else ["new", "old"]
            binaries = {"old": args.baseline, "new": args.candidate}
            results = {b: list(measure(binaries[b], src, dst)) for b in order}
            for i, ((a, old), (b, new)) in enumerate(zip(results["old"], results["new"])):
                if not args.allow_changes and a != b:
                    raise ValueError(f"Different solutions at case {start + i}: {a}, {b}")
                data.append(old + new)
                pair = [int(a[1]), int(b[1])]
                lengths.append(pair)
                scramble = lines[start + i]
                replay.append(f"{scramble}\t{b[2]}\n")
                if args.keep_best:
                    winner = b if pair[1] < pair[0] else a
                    winners.append(f"{scramble}\t{winner[2]}\n")
                write([start + i, order[0]] + pair[:len(moves)] + data[-1])
            out.flush()
            print(f"{len(data)} paired solutions", flush=True)
        if args.allow_changes:
            verify(args.baseline, src, replay)
            old, new = map(statistics.mean, zip(*lengths))
            won = sum(a > b for a, b in lengths)
            lost = sum(a < b for a, b in lengths)
            print(f"moves {old:.3f} -> {new:.3f} ({new / old - 1:+.2%})")
            print(f"shorter {won}, equal {len(data) - won - lost}, longer {lost}")
        if args.keep_best:
            verify(args.baseline, src, winners)
            args.keep_best.write_text(src.read_text())
            print(f"best of both {statistics.mean(map(min, lengths)):.3f} moves")
    means = list(map(statistics.mean, zip(*data)))
    for k, old, new in zip(names, means, means[len(names):]):
        print(f"{k} {old:.1f} -> {new:.1f} ({new / old - 1:+.1%})")


if __name__ == "__main__":
    main()
