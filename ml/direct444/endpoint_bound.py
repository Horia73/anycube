"""Audit capped retries with retained native answers on complete large cubes."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from endpoint_eval import METHODS, larger, select
from opening_report import tabulate

SIZES = (4, 5, 6, 7, 8, 9, 10, 12, 15, 20)


def checked_lengths(pool, base, hits):
    lengths = []
    for (_, _, prefix), word in zip(pool, hits, strict=True):
        if word == "-":
            lengths.append(len(base.split()))
            continue
        tokens = word.split()
        if (
            not tokens
            or tokens[: len(prefix.split())] != prefix.split()
            or len(tokens) >= len(base.split())
        ):
            raise ValueError("invalid bounded continuation")
        lengths.append(len(tokens))
    return np.array(lengths)


def bounded(folder, n, cli):
    rows = []
    replay = []
    with (
        (folder / f"all-hits-{n}.tsv").open() as hits,
        (folder / f"rank{n}.scores").open() as scores,
        (folder / f"rank{n}.tsv").open() as ranks,
    ):
        labels = csv.DictReader(scores, delimiter="\t")
        chosen = csv.DictReader(ranks, delimiter="\t")
        for (case, scramble, base, pool), quick in zip(
            larger(folder, n), chosen, strict=True
        ):
            i, count, _ = map(int, hits.readline().strip().split("\t"))
            if (
                (i, count) != (case, len(pool))
                or int(quick["case"]) != case
                or quick["native_word"] != base
            ):
                raise ValueError("unmatched cases")
            words = [next(hits).strip() for _ in pool]
            lengths = checked_lengths(pool, base, words)
            replay.append(scramble + "\t" + base + "\n")
            replay.extend(
                scramble + "\t" + word + "\n" for word in words if word != "-"
            )
            values = np.zeros((len(METHODS), count))
            cuts, costs = [], []
            for j, (face, _, prefix) in enumerate(pool):
                r = next(labels)
                if (int(r["case"]), int(r["id"]), r["facelets"], int(r["cut"])) != (
                    case,
                    j,
                    face,
                    len(prefix.split()),
                ):
                    raise ValueError("misaligned scores")
                cuts.append(int(r["cut"]))
                costs.append(int(r["cost"]) + cuts[-1])
                values[1:, j] = [float(r[k]) for k in METHODS[1:]]
            result = {
                "size": n,
                "case": case,
                "count": count,
                "native": len(base.split()),
                "best": int(lengths.min()),
            }
            for name, ids in zip(METHODS, select(np.array(cuts), values), strict=True):
                for k in (1, 8, 32):
                    key = f"{name}_{k}"
                    # Require agreement with the original full-precision selection.
                    pick = min(ids[:k], key=costs.__getitem__)
                    if pick != int(quick[key + "_id"]):
                        raise ValueError("rounded scores changed selection")
                    result[key] = int(lengths[ids[:k]].min())
            rows.append(result)
        if hits.read() or next(labels, None) is not None:
            raise ValueError("trailing data")
    file = folder / f"bounded-{n}.replay"
    file.write_text("".join(replay))
    text = subprocess.check_output([cli, "verify", "--size", str(n), file], text=True)
    if not text.startswith(f"{len(replay)} of {len(replay)} solved,"):
        raise ValueError("invalid bounded words")
    print(n, len(rows), text.strip())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/anycube"))
    args = parser.parse_args()
    result = []
    records: list[dict] = []
    for n in SIZES:
        stats = json.loads((args.folder / f"rank{n}.json").read_text())
        rows = bounded(args.folder, n, args.cli) if n >= 6 else []
        records.extend(rows)
        for k in (1, 8, 32):
            common = {
                "size": n,
                "roots": stats["n"],
                "candidates": stats["endpoints"],
                "k": k,
                "native": stats["native"],
            }
            result.append(
                {
                    **common,
                    "finish": "quick",
                    **stats[str(k)]["mean"],
                    "best": stats["best"],
                }
            )
            if rows:
                means = {
                    m: float(np.mean([r[f"{m}_{k}"] for r in rows])) for m in METHODS
                }
                result.append(
                    {
                        **common,
                        "finish": "bounded",
                        **means,
                        "best": float(np.mean([r["best"] for r in rows])),
                    }
                )
    tabulate(args.folder / "bounded.tsv", records)
    tabulate(args.folder / "summary.tsv", result)


if __name__ == "__main__":
    main()
