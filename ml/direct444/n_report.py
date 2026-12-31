"""Audit the archived words, including every attempt with a solution, on full cubes."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from five_bench import digest
from n_data import SIZES
from n_geometry import Geometry


@lru_cache(maxsize=32)
def sha(path):
    return digest(path)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def reference(folder, n, sample):
    if n == 5:
        sub = folder / "five"
        name = "roots" if sample == "first" else "fresh"
        starts = (sub / f"{name}.txt").read_text().splitlines()
        base = (sub / f"{name}-base.tsv").read_text().splitlines()
    elif sample == "second":
        sub = folder / "second"
        starts = (sub / f"roots{n}.txt").read_text().splitlines()
        base = (sub / f"base{n}.tsv").read_text().splitlines()
    else:
        return [
            s.split("\t")
            for s in (folder / f"reference{n}.tsv").read_text().splitlines()
        ]
    return [(word, "", b.split("\t")[4]) for word, b in zip(starts, base, strict=True)]


def summary(tag, rows):
    wins = [r for r in rows if r["solution"] is not None]
    if not wins:
        print(tag, "no hits")
        return
    x = np.array([[r["moves"], r["normal"], r["seconds"]] for r in wins])
    d = x[:, 0] - x[:, 1]
    lo, hi = np.quantile(
        np.random.default_rng(42).choice(d, (10000, len(d))).mean(1), [0.025, 0.975]
    )
    print(
        tag,
        len(x),
        "/",
        len(rows),
        *(round(v, 5) for v in x.mean(0)),
        int((d < 0).sum()),
        int((d == 0).sum()),
        int((d > 0).sum()),
        round(lo, 4),
        round(hi, 4),
    )


def run(folder, out, exe):
    out.mkdir(exist_ok=True, parents=True)
    total = 0
    table_n = []
    table_five = []

    @lru_cache(maxsize=30)
    def log(name):
        return read(folder / (name + ".jsonl"))

    def audit_size(n):
        g = Geometry(n)
        lines = []

        def checked(start, root, word):
            if word is None:
                return
            g.verify(root, word)
            lines.append(start + "\t" + word + "\n")

        def evaluate(sample, mode, methods):
            ref = reference(folder, n, sample)
            data = {}
            for name in methods:
                rows = log(name)
                if n > 5:
                    expected = ("cut" if mode == "transfer" else "full") + str(n)
                    rows = [r for r in rows if r["config"]["inputs"] == expected]
                if len(rows) != len(ref):
                    raise ValueError(
                        f"{name} size {n} has {len(rows)} of {len(ref)} results"
                    )
                data[name] = rows
            rows_out = []
            for i, (start, prefix, base) in enumerate(ref):
                root = g.apply(start)
                checked(start, root, base)
                if mode != "transfer":
                    prefix = ""
                record = {
                    "sample": sample,
                    "size": n,
                    "mode": mode,
                    "case": i + 1,
                    "normal": len(base.split()),
                    "classical_prefix": len(prefix.split()),
                }
                candidates = []
                seconds = 0.0
                for j, (name, rows) in enumerate(data.items()):
                    row = rows[i]
                    cfg = row["config"]
                    if n == 5:
                        group = "roots" if sample == "first" else "fresh"
                        states = g.apply(start)
                        if cfg["inputs"] != sha(folder / "five" / f"{group}.npy"):
                            raise ValueError("wrong 5x5 roots")
                        if cfg["models"]["relay"] != [
                            sha(folder / "stages.npz"),
                            sha(folder / "outer.npz"),
                        ]:
                            raise ValueError("wrong 5x5 networks")
                        result = row["results"]["relay"]
                    else:
                        sub = folder / "second" if sample == "second" else folder
                        if cfg["sha"] != sha(sub / (cfg["inputs"] + ".npy")) or any(
                            sha(folder / f) != s for f, s in cfg["models"].items()
                        ):
                            raise ValueError("inconsistent experiment files")
                        states = g.apply(prefix, root)
                        if prefix:
                            frame = states[g.project((n - 1) // 2 - 1)[12::25]]
                            states = frame.argsort()[states].astype(np.uint8)
                        result = row
                    if (
                        row["case"] != i
                        or row["id"] != hashlib.sha256(states.tobytes()).hexdigest()
                    ):
                        raise ValueError("bad case or root")
                    word = result["word"]
                    if (word is None and result["moves"] is not None) or (
                        word is not None and len(word.split()) != result["moves"]
                    ):
                        raise ValueError("wrong length")
                    seconds += result["seconds"]
                    if word is not None:
                        word = (prefix + " " + word).strip()
                        checked(start, root, word)
                        candidates.append((len(word.split()), j, word))
                    record[f"attempt{j + 1}"] = (
                        result.get("failed", "miss")
                        if word is None
                        else len(word.split())
                    )
                length, chosen, word = (
                    min(candidates) if candidates else (None, None, None)
                )
                record.update(
                    moves=length,
                    picked=None if chosen is None else chosen + 1,
                    seconds=round(seconds, 6),
                    scramble=start,
                    native_word=base,
                    solution=word,
                )
                rows_out.append(record)
            return rows_out

        if n == 5:
            for sample, labels in (
                ("first", ["five/roots", "raw/blend", "raw/price"]),
                ("second", ["five/fresh", "raw/big"]),
            ):
                r = evaluate(sample, "staged", labels)
                summary(f"{sample} 5 best", r)
                table_five.extend(r)
            for name in ("centres", "edges", "both"):
                rows = log("raw/" + name)
                ref = reference(folder, n, "first")
                if len(rows) != 12:
                    raise ValueError("incomplete joint pilot")
                for i, row in enumerate(rows):
                    start = ref[i][0]
                    root = g.apply(start)
                    if (
                        row["id"] != hashlib.sha256(root.tobytes()).hexdigest()
                        or row["case"] != i
                        or row["config"]["joint"] != sha(folder / "joint.npz")
                    ):
                        raise ValueError("invalid pilot")
                    result = row["results"]["relay"]
                    checked(start, root, result["word"])
        elif n < 8:
            first = evaluate("first", "full", ["raw/first", "raw/wide"])
            second = evaluate("second", "full", ["raw/second", "raw/second-wide"])
            summary(f"all {n}", first + second)
            table_n.extend(first + second)
        else:
            r = evaluate("first", "full", ["raw/all"])
            for rec in r:
                rec["attempt2"] = None
            summary(f"full {n}", r)
            table_n.extend(r)
            pilot = next(
                x for x in log("raw/pilot") if x["config"]["inputs"] == "full" + str(n)
            )
            start = r[0]["scramble"]
            checked(start, g.apply(start), pilot["word"])
        if n >= 6:
            r = evaluate("first", "transfer", ["raw/transfer", "raw/wide"])
            summary(f"transfer {n}", r)
            table_n.extend(r)
        if exe:
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "pairs.tsv"
                path.write_text("".join(lines))
                output = subprocess.check_output(
                    [str(exe), "verify", "--size", str(n), str(path)], text=True
                )
                if not output.startswith(f"{len(lines)} of {len(lines)} solved,"):
                    raise ValueError(output[:180])
        return len(lines)

    for n in (5, *SIZES):
        total += audit_size(n)
    table(out / "neural-n.tsv", table_n)
    table(out / "neural-five.tsv", table_five)
    print(total, "word checks", "including Rust" if exe else "Python only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)


if __name__ == "__main__":
    main()
