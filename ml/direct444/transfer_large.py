"""Replay a native NxN prefix and export outer-turn costs for offline ranking."""

import argparse
import csv
import json
from pathlib import Path


def before_last_five(word):
    """Keep the original path through the last turn of three or more layers."""
    moves = word.split()
    # Geometry::move_name emits R, Rw or 3Rw and above.
    cut = max((i + 1 for i, t in enumerate(moves) if t[0].isdigit()), default=0)
    return " ".join(moves[:cut])


def inputs(baseline, scrambles):
    for row, line in zip(baseline, scrambles, strict=True):
        stages = json.loads(row[1])
        if (
            len(stages) != 3
            or any(type(v) is not int or v < 0 for v in stages)
            or sum(stages) != int(row[2])
        ):
            raise ValueError("invalid native stage lengths")
        print(line.strip(), before_last_five(row[4]), sep="\t")


def pools(baseline, stream):
    for i, base in enumerate(baseline, 1):
        case, count, _, scramble = stream.readline().rstrip().split("\t")
        if int(case) != i or int(count) < 1:
            raise ValueError("invalid pool header")
        seen = set()
        rows = []
        for _ in range(int(count)):
            state, d, word = stream.readline().rstrip().split("\t")
            if len(state) != 96 or state in seen or not 0 <= int(d) <= 20 or not word:
                raise ValueError("invalid endpoint")
            seen.add(state)
            rows.append((state, int(d), word))
        yield i, scramble, base[4], rows
    if stream.read().strip():
        raise ValueError("pool has extra cases")


def jobs(baseline, stream):
    """Preserve pool order and indices for post-hoc scoring with any policy."""
    for i, scramble, base, rows in pools(baseline, stream):
        print(i, len(rows), scramble, base, sep="\t")
        for state, _, word in rows:
            print(state, word, sep="\t")


def costs(baseline, stream, quick, hits, verify):
    """Write all evaluated paths without repeating the common NxN opening."""
    from hybrid555_report import read_answers

    print(
        "case\tid\tfacelets\tcut\tg\td\tquick\textra\tcontinuation\tquick_tail\textra_tail"
    )
    for case, scramble, base, rows in pools(baseline, stream):
        fixed = before_last_five(base).split()
        order = {
            "case": case,
            "ids": list(range(len(rows))),
            "base": base,
            "prefixes": [r[2] for r in rows],
        }
        _, fast = read_answers(quick, order, False)
        _, bounded = read_answers(hits, order, True)
        print(scramble, base, sep="\t", file=verify)
        for i, (state, d, word) in enumerate(rows):
            prefix = word.split()
            cut, g = len(fixed), len(prefix)
            if prefix[:cut] != fixed or any(m[0].isdigit() for m in prefix[cut:]):
                raise ValueError("changed fixed opening")
            a, b = fast[i], bounded[i]
            print(scramble, a, sep="\t", file=verify)
            if b != base:
                print(scramble, b, sep="\t", file=verify)
            print(
                case,
                i,
                state,
                cut,
                g,
                d,
                len(a.split()),
                len(b.split()),
                " ".join(prefix[cut:]),
                " ".join(a.split()[g:]),
                "-" if b == base else " ".join(b.split()[g:]),
                sep="\t",
            )
    if quick.read().strip() or hits.read().strip():
        raise ValueError("extra answers")


def replay(report, candidates):
    """Reconstruct the native paths and every recorded candidate for the CLI."""
    for i, row in enumerate(report, 1):
        fixed = before_last_five(row["normal_word"]).split()
        if int(row["case"]) != i or len(row["normal_word"].split()) != int(
            row["normal"]
        ):
            raise ValueError("invalid native result")
        print(row["scramble"], row["normal_word"], sep="\t")
        for j in range(int(row["generated"])):
            r = next(candidates)
            path = fixed + r["continuation"].split()
            if (int(r["case"]), int(r["id"]), int(r["cut"]), int(r["g"])) != (
                i,
                j,
                len(fixed),
                len(path),
            ):
                raise ValueError("candidate order or prefix length changed")
            for mode in ("quick", "extra"):
                tail = r[mode + "_tail"]
                if (
                    mode == "extra"
                    and tail == "-"
                    and int(r["extra"]) == int(row["normal"])
                ):
                    continue
                word = path + tail.split()
                if len(word) != int(r[mode]) or (
                    mode == "extra" and len(word) >= int(row["normal"])
                ):
                    raise ValueError("invalid finish length")
                print(row["scramble"], " ".join(word), sep="\t")
    if next(candidates, None) is not None:
        raise ValueError("extra candidates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inputs", "jobs", "costs", "replay"])
    parser.add_argument(
        "baseline", type=Path, help="native benchmark or policy report for replay"
    )
    parser.add_argument(
        "source",
        type=Path,
        help="scrambles for inputs, exported costs for replay, candidate pool otherwise",
    )
    for name in ("quick", "hits", "verify"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.command == "replay":
        with args.baseline.open() as report, args.source.open() as candidates:
            replay(
                csv.DictReader(report, delimiter="\t"),
                csv.DictReader(candidates, delimiter="\t"),
            )
        return
    with args.baseline.open() as f:
        baseline = list(csv.reader(f, delimiter="\t"))
    if not baseline or any(
        len(row) != 5 or int(row[0]) != i or int(row[2]) != len(row[4].split())
        for i, row in enumerate(baseline)
    ):
        raise ValueError("invalid baseline")
    with args.source.open() as f:
        if args.command == "inputs":
            inputs(baseline, f)
        elif args.command == "jobs":
            jobs(baseline, f)
        else:
            if not all((args.quick, args.hits, args.verify)):
                parser.error("costs requires --quick, --hits and --verify")
            with (
                args.quick.open() as quick,
                args.hits.open() as hits,
                args.verify.open("w") as verify,
            ):
                costs(baseline, f, quick, hits, verify)


if __name__ == "__main__":
    main()
