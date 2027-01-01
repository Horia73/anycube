"""Audit paired direct searches, the hybrid reference and assisted continuations."""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from cube import Cube
from flex_report import verify
from opening_bench import digest
from opening_data import facelets
from pair_quota import inspect_word
from quota_recovery import examples, trace_inputs

PANEL = "4c2beb8b493d506bccabeed012a66a0895c7144aa49f7cf8e56b3751db4b17f5"


def read_tsv(path):
    with path.open() as src:
        return list(csv.DictReader(src, delimiter="\t"))


def write_tsv(path, rows):
    with path.open("w") as out:
        writer = csv.DictWriter(
            out, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v if v is not None else "NA" for k, v in row.items()})


def checked(path, states):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len(rows) != len(states):
        raise ValueError(f"{path}: incomplete panel")
    for i, (r, x) in enumerate(zip(rows, states, strict=True), 1):
        if (
            r["case"] != i
            or r["id"] != digest(x)
            or r["settings"] != rows[0]["settings"]
        ):
            raise ValueError(f"{path}: case, settings or input mismatch")
    return rows


def references(cube, bench, scrambles, reference):
    old = read_tsv(bench / "direct444-reopen.tsv")
    if len(old) != 100 or hashlib.sha256(scrambles.read_bytes()).hexdigest() != PANEL:
        raise ValueError("wrong benchmark")
    cases = []
    for i, r in enumerate(old, 1):
        x = cube.apply(r["scramble"])
        word = r["solution"]
        if int(r["case"]) != i or len(word.split()) != int(r["moves"]):
            raise ValueError("bad archived answer")
        cube.verify(x, word)
        cases.append(("archive", i, x, word))
    lines = scrambles.read_text().splitlines()
    with reference.open() as src:
        published = list(csv.DictReader(src))
    if len(lines) != 1000 or len(published) != 1000:
        raise ValueError("incomplete external source")
    for i, (line, r) in enumerate(zip(lines, published, strict=True)):
        key, text = line.split()
        word = r["solution"]
        if (
            int(key) != i
            or int(r["cube_id"]) != i
            or int(r["obtm"]) != len(word.split())
        ):
            raise ValueError("wrong reference or length")
        x = facelets(text)
        cube.verify(x, word)
        if i < 50:
            cases.append(("zuko", i, x, word))
    print("Zuko replay", len(published), sum(int(r["obtm"]) for r in published))
    return cases


def rust(cube, exe, checks):
    # Reconstruct each starting position from the answer alone. Compare with
    # every input sticker under a single proper rotation of the colour names.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "inverse.txt"
        with path.open("w") as out:
            for _, word in checks:
                idx = [cube.names.index(t) for t in reversed(word.split())]
                print(
                    " ".join(cube.names[i // 3 * 3 + 2 - i % 3] for i in idx), file=out
                )
        lines = subprocess.check_output(
            [exe, "verify", "--size", "4", "--facelets", path], text=True
        ).splitlines()
        for (x, _), text in zip(checks, lines, strict=True):
            raw = facelets(text)
            if not (cube.colors[:, raw] == x).all(1).any():
                raise ValueError("Rust sticker mismatch")
    print("Rust inverse replays", len(checks))


def direct(cube, x, r, name, checks):
    record = r[name]
    word = record["word"]
    if (
        record["overflows"]
        or record.get("timeout")
        or not math.isfinite(record["seconds"])
        or record["seconds"] < 0
    ):
        raise ValueError("interrupted run")
    if word is None:
        if record["moves"] is not None:
            raise ValueError("length on a miss")
        return {"moves": None, "late": None, "seconds": record["seconds"], "word": None}
    cube.verify(x, word)
    _, spent = inspect_word(cube, x, word, 18)
    if (
        spent != record["late"]
        or len(word.split()) != record["moves"]
        or (name in {"quota", "early", "middle", "blend", "tilt"} and spent > 3)
    ):
        raise ValueError("invalid cost or quota")
    checks.append((x, word))
    return {k: record[k] for k in ("moves", "late", "seconds", "word")}


def paired(cube, cases, log, hybrid, checks):
    states = [r[2] for r in cases]
    rows = checked(log, states)
    hybrids = checked(hybrid, states[100:])
    out = []
    for i, (r, (panel, index, x, reference)) in enumerate(
        zip(rows, cases, strict=True)
    ):
        cfg = r["settings"]
        if (
            cfg["modes"] != ["quota", "free"]
            or cfg["width"] != 131072
            or not cfg["profile"]
        ):
            raise ValueError("wrong settings")
        checks.append((x, reference))
        row = {
            "panel": panel,
            "case": index,
            "id": r["id"],
            "reference": len(reference.split()),
        }
        for name in cfg["modes"]:
            entry = direct(cube, x, r, name, checks)
            if entry["word"] is None:
                raise ValueError("missing answer")
            row.update({name + "_" + k: v for k, v in entry.items()})
        for d in ("10", "14", "18", "22"):
            count, axes, spent, _ = r["free"]["layers"][d]
            if (
                count != cfg["width"]
                or max(axes, spent) > count
                or min(axes, spent) < 0
            ):
                raise ValueError("bad frontier")
            row["grouped_" + d] = axes
            row["spent_" + d] = spent
        info = {"moves": None, "seconds": None, "solution": None}
        if i >= 100:
            info = hybrids[i - 100]
            verify(cube, x, info)
            if info["solution"] is None:
                raise ValueError("unresolved hybrid")
            checks.append((x, info["solution"]))
        row.update({f"hybrid_{k}": info[k] for k in ("moves", "seconds", "solution")})
        out.append(row)
    return out


def wider(cube, cases, log, checks):
    inputs = [x for panel, _, x, _ in cases if panel == "archive"]
    rows = checked(log, inputs)
    out = []
    for r, x in zip(rows, inputs, strict=True):
        cfg = r["settings"]
        if (
            cfg["width"] != 131072
            or cfg["opening_width"] != 524288
            or cfg["modes"] != ["quota"]
        ):
            raise ValueError("unexpected beam sizes")
        out.append(
            {"case": r["case"], "id": r["id"], **direct(cube, x, r, "quota", checks)}
        )
    return out


def pilots(cube, bench, logs, checks):
    xs = [
        facelets(r["facelets"]) for r in read_tsv(bench / "direct444-branches.tsv")[:16]
    ]
    out = []
    for label, log in zip(("original", "deferred", "switch"), logs, strict=True):
        for i, (r, x) in enumerate(zip(checked(log, xs), xs, strict=True), 1):
            for name in r["settings"]["modes"]:
                item = direct(cube, x, r, name, checks)
                out.append(
                    {"trial": label, "case": i, "id": r["id"], "method": name, **item}
                )
    return out


def trace_rows(cube, bench, log):
    reference = bench / "direct444-reopen.tsv"
    xs, targets = trace_inputs(cube, reference)
    buffer = io.BytesIO()
    np.save(buffer, targets)
    signature = hashlib.sha256(buffer.getvalue()).hexdigest()
    output = []
    for r, old in zip(checked(log, xs), read_tsv(reference), strict=True):
        cfg = r["settings"]
        if (
            cfg["trace"] != signature
            or cfg["width"] != 131072
            or cfg["limit"] != 15
            or cfg["modes"] != ["full", "deferred"]
        ):
            raise ValueError("wrong trace")
        item = {"case": r["case"], "id": r["id"], "moves": old["moves"]}
        for name in cfg["modes"]:
            if len(r[name]) != 13 or any(bit not in (0, 1) for bit in r[name]):
                raise ValueError("invalid presence data")
            for d, bit in enumerate(r[name], 3):
                item[f"{name}_{d}"] = bit
        output.append(item)
    return output


def recovery(cube, bench, log, checks):
    reference = bench / "direct444-reopen.tsv"
    data = list(examples(cube, reference))
    rows = checked(log, [r[2] for r in data])
    out = []
    for row, (i, d, x, t, prefix) in zip(rows, data, strict=True):
        word = row["word"]
        if (
            row["overflows"]
            or row["cut"] != d
            or row["limit"] != t
            or not math.isfinite(row["seconds"])
            or row["seconds"] < 0
        ):
            raise ValueError("bad assisted search")
        if word is not None:
            cube.verify(x, word)
            if (
                len(word.split()) > t
                or inspect_word(cube, x, word, max(0, 18 - d))[1] > 3
            ):
                raise ValueError("out of budget")
            checks.append((x, word))
        out.append(
            {
                "case": i,
                "cut": d,
                "target": d + t,
                "id": row["id"],
                "seconds": row["seconds"],
                "moves": d + len(word.split()) if word is not None else None,
                "solution": prefix + " " + word if word is not None else None,
            }
        )
    return out


def hard_cases(cases, comparison, plan):
    if plan == "retry":
        return [
            (i, x)
            for tag, i, x, w in cases
            if tag == "archive" and len(w.split()) == 39
        ]
    keep = {
        r["id"] for r in comparison if r["panel"] == "zuko" and r["hybrid_moves"] > 38
    }
    return [(i, x) for tag, i, x, _ in cases if tag == "zuko" and digest(x) in keep]


def retries(cube, inputs, logs, checks, plan):
    todo = {digest(x): (i, x) for i, x in inputs}
    out = []
    for log in logs:
        records = [json.loads(line) for line in log.read_text().splitlines()]
        for n, r in enumerate(records, 1):
            if (
                r["case"] != n
                or r["settings"] != records[0]["settings"]
                or r["settings"]["plan"] != plan
            ):
                raise ValueError("wrong retry")
            i, x = todo.pop(r["id"])
            verify(cube, x, r)
            word = r["solution"]
            if word is not None:
                if inspect_word(cube, x, word, 18)[1] > 3 or len(word.split()) >= 39:
                    raise ValueError("invalid retry solution")
                checks.append((x, word))
            row = {
                "case": i,
                "id": r["id"],
                "seconds": r["seconds"],
                "moves": r["moves"],
                "solution": word,
            }
            by_depth = {w["at"]: w for w in r["trials"]}
            for at in range(16 if plan == "new" else 17, 22):
                for key in ("jobs", "reductions", "filtered"):
                    row[f"{key}_{at}"] = by_depth.get(at, {}).get(key, 0)
            out.append(row)
    if todo:
        raise ValueError("missing retries")
    return sorted(out, key=lambda r: r["case"])


def combined(comparison, extra):
    """Charge all attempted continuations and retain the shorter verified word."""
    by_id = {r["id"]: r for r in extra}
    out = []
    for r in comparison:
        if r["panel"] != "zuko":
            continue
        more = by_id.pop(r["id"], None)
        if (more is None) != (r["hybrid_moves"] <= 38):
            raise ValueError("the follow-up must cover all first passes above 38")
        cost = r["hybrid_seconds"]
        word = r["hybrid_solution"]
        if more:
            cost += more["seconds"]
            if more["solution"] is not None and more["moves"] < r["hybrid_moves"]:
                word = more["solution"]
        out.append(
            {
                "case": r["case"],
                "id": r["id"],
                "zuko": r["reference"],
                "first": r["hybrid_moves"],
                "moves": len(word.split()),
                "seconds": cost,
                "solution": word,
            }
        )
    if by_id:
        raise ValueError("extra follow-ups")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    for name in ("scrambles", "reference", "paired", "hybrid"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pilots", type=Path, nargs=3)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--wider", type=Path)
    parser.add_argument("--retry", type=Path, nargs="+")
    parser.add_argument("--followup", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cube = Cube(args.geometry)
    cases = references(cube, args.bench, args.scrambles, args.reference)
    checks: list[tuple[np.ndarray, str]] = []
    results = {"paired": paired(cube, cases, args.paired, args.hybrid, checks)}
    if args.pilots:
        results["pilot"] = pilots(cube, args.bench, args.pilots, checks)
    if args.wider:
        results["wider"] = wider(cube, cases, args.wider, checks)
    if args.trace:
        results["trace"] = trace_rows(cube, args.bench, args.trace)
    if args.recovery:
        results["recovery"] = recovery(cube, args.bench, args.recovery, checks)
    if args.retry:
        original = hard_cases(cases, results["paired"], "retry")
        results["retry"] = retries(cube, original, args.retry, checks, "retry")
    if args.followup:
        extra = hard_cases(cases, results["paired"], "new")
        results["followup"] = retries(cube, extra, args.followup, checks, "new")
        results["final"] = combined(results["paired"], results["followup"])
    rust(cube, args.exe, checks)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in results.items():
        write_tsv(args.out / f"direct444-quota-{name}.tsv", rows)


if __name__ == "__main__":
    main()
