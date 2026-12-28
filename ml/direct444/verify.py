"""Verify every neural result on the original input with the independent Rust CLI."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import mean


def paired(before: list[int | None], after: list[int | None]) -> dict:
    """Compare lengths on joint hits, and report differences in coverage separately."""
    if len(before) != len(after):
        raise ValueError("unmatched attempts")
    delta = [y - x for x, y in zip(before, after) if x is not None and y is not None]
    return {
        "both": len(delta),
        "only_before": sum(x is not None and y is None for x, y in zip(before, after)),
        "only_after": sum(x is None and y is not None for x, y in zip(before, after)),
        "neither": sum(x is None and y is None for x, y in zip(before, after)),
        "shorter": sum(d < 0 for d in delta),
        "same": delta.count(0),
        "longer": sum(d > 0 for d in delta),
        "mean_change": mean(delta) if delta else None,
    }


def checked_results(
    source: Path, results: Path, count: int, binary: Path
) -> tuple[dict, list[int | None]]:
    inputs = source.read_text().splitlines()[:count]
    records = [
        json.loads(line)
        for line in results.with_suffix(".jsonl").read_text().splitlines()
    ]
    words = results.with_suffix(".tsv").read_text().splitlines()
    if len(records) != count or len(inputs) != count or count <= 0:
        raise ValueError(
            f"expected {count} cases, found {len(inputs)} inputs and {len(records)} results"
        )
    solved, base, kept, seconds, rows = [], [], [], [], []
    references = []
    at_most = 0
    wins = 0
    for i, (raw, item) in enumerate(zip(inputs, records)):
        scramble, _, baseline = raw.partition("\t")
        length = item["length"]
        word = item["solution"]
        if item["case"] != i or item["baseline"] != (
            len(baseline.split()) if baseline else None
        ):
            raise ValueError(f"unpaired result at index {i}")
        if word is None:
            if length is not None:
                raise ValueError("missing solution")
        else:
            if (
                not isinstance(word, str)
                or len(word.split()) != length
                or any(c in word for c in ".\r\n\t")
            ):
                raise ValueError(f"invalid solution at index {i}")
            solved.append(length)
            at_most += int(length <= len(scramble.split()))
            rows.append(scramble + "\t" + word)
        if baseline:
            references.append(raw)
            b = len(baseline.split())
            base.append(b)
            kept.append(min(length, b) if length is not None else b)
            wins += int(length is not None and length < b)
        seconds.append(item["seconds"])
    if words != rows:
        raise ValueError("verified solution file does not match the cases")
    rows.extend(references)
    if rows:
        with tempfile.NamedTemporaryFile(mode="w") as f:
            f.writelines(row + "\n" for row in rows)
            f.flush()
            summary = subprocess.check_output(
                [binary, "verify", "--size", "4", f.name], text=True
            )
            if not summary.startswith(f"{len(rows)} of {len(rows)} solved,"):
                raise ValueError(summary)
    return {
        "set": source.stem,
        "cases": len(inputs),
        "solved": len(solved),
        "mean_solved": mean(solved) if solved else None,
        "within_scramble": at_most,
        "wins": wins,
        "baseline": mean(base) if base else None,
        "with_fallback": mean(kept) if kept else None,
        "mean_seconds": mean(seconds),
    }, [record["length"] for record in records]


def check(
    source: Path, results: Path, count: int, binary: Path, against: Path | None = None
) -> dict:
    report, lengths = checked_results(source, results, count, binary)
    if against is not None:
        previous, initial = checked_results(source, against, count, binary)
        report["before"] = previous
        report["paired"] = paired(initial, lengths)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--inputs", type=Path, nargs="+", required=True)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--binary", type=Path, default=Path("target/release/anycube"))
    p.add_argument(
        "--against",
        type=Path,
        help="directory with the earlier results on the same inputs",
    )
    args = p.parse_args()
    for path in args.inputs:
        against = args.against / path.stem if args.against is not None else None
        print(
            json.dumps(
                check(path, args.dir / path.stem, args.limit, args.binary, against)
            )
        )
