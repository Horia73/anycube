"""Paired solves, using cached tables and the baseline sticker verifier.

Each size uses 50 * size turns per scramble, with --seed plus the size.
Timing excludes loading the solver. Each pair is recorded after both words
solve the original cube in the baseline verifier. Use a fresh output file.
The combined change gives equal weight to the relative changes in mean
turns and elapsed time within each size. Negative means an improvement.

Example
    python3 bench/compare-sizes.py old/anycube target/release/anycube results.tsv 4:48 6:20 7:20 8:8 9:6 10:4 13:2
    python3 bench/compare-sizes.py anycube anycube widths.tsv --old-beam 100000 --new-beam 50000 8:8 9:6
    python3 bench/compare-sizes.py old/anycube new/anycube fast.tsv --mode fast --alternate-sizes 11:1 12:1 13:1
"""
import argparse
import csv
from pathlib import Path
import statistics
import subprocess
import tempfile


def output(*args):
    return subprocess.run(args, text=True, check=True, stdout=subprocess.PIPE).stdout


def measure(binary, size, src, dest, beam, mode):
    command = {4: "bench", 5: "bench5", 6: "bench6", 7: "bench7"}.get(size, "benchn")
    flags = ["--size", str(size)] if command == "benchn" else []
    if mode is not None:
        flags.extend(["--mode", mode])
    if beam is not None:
        flags.extend(["--beam", str(beam)])
    dest.unlink(missing_ok=True)
    output(binary, command, src, *flags, "--out", dest)
    rows = []
    for index, line in enumerate(dest.read_text().splitlines()):
        fields = line.split("\t")
        if size == 4:
            number, _, _, _, _, moves, micros, _, word = fields
            ms = int(micros) / 1000
        else:
            number, _, moves, millis, word = fields
            ms = int(millis)
        if int(number) != index or int(moves) != len(word.split()):
            raise ValueError(f"Unexpected result from {binary} at row {index}")
        rows.append((int(moves), ms, word))
    return rows


def compare(args, size, count, tmp, out, new_first):
    if size < 4 or count < 1:
        raise ValueError("Expected size >= 4 and count >= 1")
    beams = {"old": args.old_beam, "new": args.new_beam}
    if any(b is not None and (size < 8 or b < 1) for b in beams.values()):
        raise ValueError("Beam overrides require size >= 8 and a positive width")
    seed = args.seed + size
    requested = count + int(args.warm_up)
    scrambles = output(
        args.old, "scrambles", "--size", str(size), "--seed", str(seed),
        "--count", str(requested), "--length", str(50 * size)
    ).splitlines()
    if len(scrambles) != requested:
        raise ValueError("Missing scrambles")
    src, dest = tmp / "batch.txt", tmp / "solutions.tsv"
    first = ["new", "old"] if new_first else ["old", "new"]

    def run(key):
        return measure(getattr(args, key), size, src, dest, beams[key], args.mode)

    if args.warm_up:
        # Keep all measured scramble indices stable when warming up.
        src.write_text(scrambles.pop() + "\n")
        for key in first:
            if len(run(key)) != 1:
                raise ValueError(f"Missing warm-up result for {key}")
    data = []
    batch = 4 if size < 8 else 2 if size < 10 else 1
    for start in range(0, count, batch):
        lines = scrambles[start:start + batch]
        src.write_text("\n".join(lines) + "\n")
        order = first if start // batch % 2 == 0 else first[::-1]
        results = {k: run(k) for k in order}
        replay = []
        for rows in results.values():
            if len(rows) != len(lines):
                raise ValueError("Missing solutions")
            replay.extend(f"{scr}\t{r[2]}\n" for scr, r in zip(lines, rows))
        src.write_text("".join(replay))
        # Some versions print the number solved but exit zero on a bad word.
        check = output(args.old, "verify", "--size", str(size), src)
        if not check.startswith(f"{len(replay)} of {len(replay)} solved,"):
            raise ValueError(check)
        for old, new in zip(results["old"], results["new"]):
            if args.same_words and old[2].split() != new[2].split():
                raise ValueError(f"Different words on size {size}, seed {seed}, case {len(data)}")
            pair = [old[0], new[0], old[1], new[1]]
            out.writerow([size, seed, len(data), order[0], *pair])
            data.append(pair)
        print(f"Size {size} verified {len(data)}/{count}", flush=True)
    a, b, t, u = map(statistics.mean, zip(*data))
    print(f"Size {size} moves {a:.3f} -> {b:.3f} ({b/a-1:+.2%}), "
          f"ms {t:.1f} -> {u:.1f} ({u/t-1:+.2%}), "
          f"combined {(b/a+u/t)/2-1:+.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("output", type=Path)
    parser.add_argument("sizes", nargs="+", metavar="N:COUNT")
    parser.add_argument("--seed", type=int, default=8542200)
    parser.add_argument("--mode", choices=["fast", "normal"], help="Pass the same mode to both binaries")
    parser.add_argument("--alternate-sizes", action="store_true", help="Start every other size with the new binary")
    parser.add_argument("--old-beam", type=int, help="Override the baseline staging beam for sizes >= 8")
    parser.add_argument("--new-beam", type=int, help="Override the candidate staging beam for sizes >= 8")
    parser.add_argument("--warm-up", action="store_true", help="Solve one extra scramble per binary before timing each size")
    parser.add_argument("--same-words", action="store_true", help="Require identical move sequences in a speed comparison")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x", newline="", buffering=1) as stream:
        out = csv.writer(stream, delimiter="\t", lineterminator="\n")
        out.writerow(["size", "seed", "case", "first", "old_moves", "new_moves", "old_ms", "new_ms"])
        for index, spec in enumerate(args.sizes):
            size, count = map(int, spec.split(":"))
            compare(args, size, count, Path(tmp), out, args.alternate_sizes and index % 2 == 1)


if __name__ == "__main__":
    main()
