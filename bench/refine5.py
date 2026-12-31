"""Reproduce the 64-case native and neural continuation comparison."""

import argparse
import csv
from pathlib import Path
from statistics import mean

COUNT = 64
TIMERS = ("exact_us", "late_us", "edges_us", "deep_us")


def length(word):
    return len(word.split())


def records(path):
    with path.open() as file:
        return list(csv.DictReader(file, delimiter="\t"))


def originals():
    native = records(Path("bench/direct555-fresh.tsv"))
    neural = [
        r for r in records(Path("bench/neural-five.tsv")) if r["sample"] == "second"
    ]
    if len(native) != COUNT or len(neural) != COUNT:
        raise ValueError("expected 64 paired cases")
    for case, (a, b) in enumerate(zip(native, neural, strict=True), 1):
        if (
            int(a["case"]) != case
            or int(b["case"]) != case
            or a["scramble"] != b["scramble"]
            or a["native_word"] != b["native_word"]
            or a["refined"] != b["attempt1"]
        ):
            raise ValueError(f"unmatched source at {case}")
        seeds = [
            a["native_word"],
            a["refined_word"],
            a["double_word"],
            a["outer_word"],
            b["solution"],
        ]
        lengths = [a["native"], a["refined"], a["double"], a["outer"], b["moves"]]
        if list(map(length, seeds)) != list(map(int, lengths)):
            raise ValueError("incorrect source lengths")
        # 'seconds' already includes the refined attempt at width 262144.
        gpu_s = (
            float(b["seconds"]) + float(a["double_seconds"]) + float(a["outer_seconds"])
        )
        yield case, a["scramble"], seeds, gpu_s


def native_runs(path):
    with path.open() as f:
        rows = list(csv.reader(f, delimiter="\t"))
    if len(rows) != COUNT:
        raise ValueError(f"missing solutions in {path}")
    for i, row in enumerate(rows):
        if len(row) != 5 or int(row[0]) != i or length(row[4]) != int(row[2]):
            raise ValueError(f"invalid solution row in {path}")
    return rows


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fresh.txt").open("w") as out:
        for _, scramble, _, _ in originals():
            print(scramble, file=out)


def join(folder):
    broad = native_runs(folder / "native-high.tsv")
    with (folder / "all.tsv").open("w") as out:
        for case, scramble, seeds, _ in originals():
            print(scramble, *seeds, broad[case - 1][4], sep="\t", file=out)


def revisit(folder):
    spread = native_runs(folder / "native-spread.tsv")
    first = records(folder / "primary.tsv")
    with (folder / "revisit.tsv").open("w") as out:
        for (_, scramble, _, _), a, b in zip(originals(), first, spread, strict=True):
            print(scramble, a["word"], b[4], sep="\t", file=out)


def check_run(r, case, words):
    k = ("raw", "clean", "after_exact", "after_late", "after_edges", "moves")
    sizes = [int(r[name]) for name in k]
    if (
        int(r["case"]) != case
        or sizes != sorted(sizes, reverse=True)
        or sizes[0] != min(map(length, words))
        or length(r["word"]) != sizes[-1]
        or sum(int(r[f]) for f in ("exact_hits", "ruled_out", "aborted"))
        != int(r["tail_count"])
    ):
        raise ValueError(f"inconsistent search at case {case}")


def report(folder, out):
    broad = native_runs(folder / "native-high.tsv")
    spread = native_runs(folder / "native-spread.tsv")
    first = records(folder / "primary.tsv")
    last = records(folder / "secondary.tsv")
    rows = []
    with (folder / "verify.tsv").open("w") as verify:
        for (case, scramble, seeds, gpu), a, b, p, q in zip(
            originals(), broad, spread, first, last, strict=True
        ):
            check_run(p, case, [*seeds, a[4]])
            check_run(q, case, [p["word"], b[4]])
            for word in [*seeds, a[4], b[4], p["word"], q["word"]]:
                print(scramble, word, sep="\t", file=verify)
            row = {
                "case": case,
                "normal": length(seeds[0]),
                "neural": length(seeds[-1]),
                "normal_neural": min(length(seeds[0]), length(seeds[-1])),
                "high": length(a[4]),
                "spread": length(b[4]),
                "native_min": min(length(seeds[0]), length(a[4]), length(b[4])),
                "all_sources": min(map(length, [*seeds, a[4], b[4]])),
                "gpu_s": round(gpu, 6),
                "high_ms": int(a[3]),
                "spread_ms": int(b[3]),
            }
            for label, run in (("primary", p), ("secondary", q)):
                for key, value in run.items():
                    if key not in ("case", "word"):
                        row[f"{label}_{key}"] = int(value)
            row.update(
                moves=length(q["word"]),
                scramble=scramble,
                high_word=a[4],
                spread_word=b[4],
                primary_word=p["word"],
                word=q["word"],
            )
            rows.append(row)
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for field in rows[0]:
        if field not in ("case", "scramble") and not field.endswith("word"):
            values = [r[field] for r in rows]
            print(field, round(mean(values), 6), round(sum(values), 4))
    for label in ("primary", "secondary"):
        print(
            label,
            "mean ms",
            mean(sum(r[f"{label}_{k}"] for k in TIMERS) for r in rows) / 1000,
        )
    for ref in ("normal", "neural", "normal_neural", "native_min", "all_sources"):
        diffs = [r[ref] - r["moves"] for r in rows]
        print(
            ref,
            "shorter/equal/longer",
            sum(x > 0 for x in diffs),
            diffs.count(0),
            sum(x < 0 for x in diffs),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "join", "revisit", "report"])
    parser.add_argument("--folder", type=Path, default=Path("target/refine5"))
    parser.add_argument("--out", type=Path, default=Path("bench/refine5.tsv"))
    args = parser.parse_args()
    if args.command == "report":
        report(args.folder, args.out)
    else:
        {"prepare": prepare, "join": join, "revisit": revisit}[args.command](
            args.folder
        )


if __name__ == "__main__":
    main()
