"""Audit 4x4 and 6x6 continuations separately from state-only search."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from n_geometry import Geometry
from n_report import read, table
from n_uniform import direct, facelets
from n_uniform_report import rust_states
from nx_pairs import interval
from six_rewrite import panel

SEED = 912270011
COUNT = 24


def archived(folder):
    rows = panel(folder)
    by_face = {r["facelets"]: r for r in rows}
    g = Geometry(6)
    for name in ("self.tsv", "late-turns.tsv", "forecast.tsv"):
        with (folder / name).open() as stream:
            for item in csv.DictReader(stream, delimiter="\t"):
                record = by_face.get(item["facelets"])
                if record is None or not item["word"]:
                    continue
                x = np.array(["URFDLB".index(v) for v in item["facelets"]], np.uint8)
                word = item["word"]
                if len(word.split()) != int(item["moves"]):
                    raise ValueError("archive length mismatch")
                g.verify(x, word)
                if word != record["word"] and word not in record.setdefault(
                    "other", []
                ):
                    record["other"].append(word)
    return rows


def stickers(text):
    return np.array(["URFDLB".index(v) for v in text], np.uint8)


def compare(tag, a, b):
    if not len(a) or len(a) != len(b):
        raise ValueError("unmatched comparisons")
    a, b = np.asarray(a), np.asarray(b)
    delta = a - b
    lower, upper = interval(delta)
    print(
        tag,
        "n",
        len(delta),
        "means",
        a.mean(),
        b.mean(),
        "saved",
        delta.sum(),
        "wins/ties/losses",
        int((delta > 0).sum()),
        int((delta == 0).sum()),
        int((delta < 0).sum()),
        "mean delta CI",
        lower,
        upper,
    )


def checked(g, x, word, moves, pairs):
    if not word or len(word.split()) != moves:
        raise ValueError("missing or inconsistent answer")
    g.verify(x, word)
    pairs.append((x, word))
    return moves


def by_case(raw, count):
    rows = {r["case"]: r for r in raw}
    if set(rows) != set(range(count)) or len(rows) != len(raw):
        raise ValueError("missing or duplicate cases")
    return [rows[k] for k in range(count)]


def second_pass(rows, folder):
    """Keep the original incumbent to measure the gross continuation effect."""
    for key in ("lift", "edge", "recycle", "splice"):
        attempts = by_case(read(folder / (key + ".jsonl")), len(rows))
        for r, trial in zip(rows, attempts, strict=True):
            if trial["facelets"] != r["facelets"]:
                raise ValueError("unmatched trajectory")
            word = trial["word"]
            if word != r["word"] and word not in r["other"]:
                r["other"].append(word)
    return rows


def historical(folder, bench, exe, out):
    base = archived(bench)
    g = Geometry(6)
    pairs: list[tuple[np.ndarray, str]] = []
    lines = []
    reports = []
    for r in base:
        x = stickers(r["facelets"])
        old = [r["word"], *r["other"]]
        for word in old:
            checked(g, x, word, len(word.split()), pairs)
        original = min(old, key=lambda w: len(w.split()))
        record = {
            "case": r["case"],
            "facelets": r["facelets"],
            "reference": r["moves"],
            "archive": len(original.split()),
            "archive_word": original,
            "moves": len(original.split()),
            "source": "archive",
            "word": original,
        }
        lines.append(record)
    if (
        sum(r["archive"] for r in lines) != 3176
        or sum(r["reference"] for r in lines) != 3183
    ):
        raise ValueError("archive changed")
    for key, count in (
        ("jump", 10),
        ("fit", 10),
        ("rec", 10),
        ("red", 10),
        ("edge", 32),
        ("lift", 32),
        ("recycle", 32),
        ("splice", 32),
        ("combined", 32),
        ("expanded", 32),
        ("unchanged", 32),
    ):
        attempts = by_case(read(folder / (key + ".jsonl")), count)
        for ref, row, r in zip(base[:count], lines[:count], attempts, strict=True):
            x = stickers(row["facelets"])
            if key in ("jump", "fit"):
                if r["id"] != hashlib.sha256(x.tobytes()).hexdigest():
                    raise ValueError("unmatched trial")
            elif r["facelets"] != row["facelets"] or r["baseline"] != ref["moves"]:
                raise ValueError("wrong incumbent")
            moves = checked(g, x, r["word"], r["moves"], pairs)
            if "gain" in r and r["gain"] != ref["moves"] - moves:
                raise ValueError("gain mismatch")
            if key in ("splice", "unchanged") and (
                r["extent"] != (2 if key == "splice" else -1)
                or r["width"] != 1048576
                or r["keep"] != 32768
            ):
                raise ValueError("non-comparable splice settings")
            if count == 32:
                row[key] = moves
                if moves < row["moves"]:
                    row.update(moves=moves, source=key, word=r["word"])
            reports.append(
                {
                    "case": r["case"],
                    "method": key,
                    "moves": moves,
                    "candidate": r.get("candidate", moves),
                    "seconds": r["seconds"],
                    "word": r["word"],
                }
            )
        compare(
            key, [r["reference"] for r in lines[:count]], [r["moves"] for r in attempts]
        )
        print("seconds", np.mean([r["seconds"] for r in attempts]))
    compare(
        "paired edits", [r["unchanged"] for r in lines], [r["splice"] for r in lines]
    )
    for k in ("reference", "archive"):
        compare(k, [r[k] for r in lines], [r["moves"] for r in lines])
    rust_states(exe, g, pairs)
    print("verified historical", len(pairs))
    table(out / "trajectory-dev.tsv", lines)
    table(out / "trajectory-attempts.tsv", reports)
    return {r["facelets"] for r in lines}


def fresh(folder, exe, out, exclude):
    g = Geometry(6)
    roots = direct(g, COUNT, SEED)
    by_root = by_case(read(folder / "fresh.jsonl"), COUNT)
    pairs: list[tuple[np.ndarray, str]] = []
    rows = []
    for x, r in zip(roots, by_root, strict=True):
        if (
            r["facelets"] != facelets(x)
            or facelets(x) in exclude
            or r["width"] != 1048576
        ):
            raise ValueError("unexpected test input")
        exclude.add(facelets(x))
        steps = r["steps"]
        if set(steps) != {"initial", "control", "wide", "short", "recycle", "joint"}:
            raise ValueError("incomplete test")
        result = {"case": r["case"], "facelets": facelets(x)}
        for k, v in steps.items():
            if not np.isfinite(v["seconds"]) or v["seconds"] <= 0:
                raise ValueError("invalid duration")
            result[k] = checked(g, x, v["word"], v["moves"], pairs)
            result[k + "_seconds"] = v["seconds"]
            result[k + "_word"] = v["word"]
        if (
            r["word"] != steps["joint"]["word"]
            or r["moves"] != min(steps[k]["moves"] for k in steps if k != "control")
            or not np.isclose(
                r["seconds"], sum(steps[k]["seconds"] for k in steps if k != "control")
            )
        ):
            raise ValueError("final answer did not come from the specified policy")
        old = min(steps["initial"]["moves"], steps["control"]["moves"])
        result.update(
            old_pair=old,
            old_seconds=steps["initial"]["seconds"] + steps["control"]["seconds"],
            new=r["moves"],
            new_seconds=r["seconds"],
            saved=old - r["moves"],
        )
        rows.append(result)
    rust_states(exe, g, pairs)
    print("verified fresh", len(pairs))
    for k in ("initial", "old_pair"):
        compare(k, [r[k] for r in rows], [r["new"] for r in rows])
    for k in ("initial", "control", "wide", "short", "recycle", "joint", "old", "new"):
        t = np.array([r[k + "_seconds"] for r in rows])
        print(k, "time", t.mean(), np.quantile(t, 0.95))
    table(out / "trajectory-fresh.tsv", rows)


def proof_group(folder, name, refs, g):
    edits = read(folder / (name + ".jsonl"))
    suffix = "-certified" if name == "all-four" else "-proof"
    with (folder / (name + suffix + ".tsv")).open() as f:
        proofs = list(csv.DictReader(f, delimiter="\t"))
    with (folder / (name + ".tsv")).open() as f:
        inputs = list(csv.reader(f, delimiter="\t"))
    entries: list[dict] = []
    for a, b in zip(refs, edits, strict=True):
        if (
            a["scramble"] != b["scramble"]
            or int(a["case"]) != b["case"]
            or int(a["moves"]) != b["moves"]
        ):
            raise ValueError("wrong 4x4 edit reference")
        for j, c in enumerate(b["candidates"], 1):
            proof = proofs[len(entries)]
            limit = b["moves"] - len(c["prefix"]) - 1
            prefix = g.word(c["prefix"])
            expected = [str(b["case"]), str(j), str(b["moves"]), a["scramble"], prefix]
            if (
                inputs[len(entries)] != expected
                or int(proof["limit"]) != limit
                or int(proof["case"]) != b["case"]
                or int(proof["candidate"]) != j
                or proof["status"] != "excluded"
            ):
                raise ValueError("unverified edit")
            entries.append(
                {
                    "case": b["case"],
                    "candidate": j,
                    "prefix": prefix,
                    "limit": limit,
                    "status": proof["status"],
                    "saved_prefix": b["paid"] - len(c["prefix"]),
                    "original": int(c["gap_capped"] == 0),
                }
            )
    if len(entries) != len(proofs) or len(inputs) != len(entries):
        raise ValueError("proof count does not match candidates")
    print(
        name,
        len(entries),
        "roots",
        len({e["case"] for e in entries}),
        "combinations",
        sum(s["probes"] for ed in edits for s in ed["stats"]),
    )
    return entries


def verify_edits(folder, refs, g, out):
    all_rows: dict[tuple, dict] = {}
    for name in (
        "all-four",
        "equal-all-four",
        "insert-free",
        "insert-one",
        "insert-axis",
        "insert-two",
    ):
        for record in proof_group(folder, name, refs, g):
            if record["original"]:
                continue
            x = g.apply(record["prefix"], g.apply(refs[record["case"] - 1]["scramble"]))
            # Restore the colour convention of the centres. Quotient only by a
            # simultaneous rotation and renaming, preserving outer distance.
            colors = x[5::16]
            if not (g.colors == colors).all(1).any():
                raise ValueError("invalid centre orientation")
            y = colors.argsort().astype(np.uint8)[x]
            if not (
                y.reshape(6, 4, 4)[:, 1:3, 1:3] == np.arange(6)[:, None, None]
            ).all():
                raise ValueError("unreduced centre")
            views = np.take_along_axis(
                g.colors.argsort(1).astype(np.uint8), y[g.frames], 1
            )
            key = record["case"], min(v.tobytes() for v in views)
            if key not in all_rows or all_rows[key]["limit"] < record["limit"]:
                all_rows[key] = {"family": name, **record}
    entries = list(all_rows.values())
    print(
        "non-original orbits",
        len(entries),
        "shorter",
        sum(r["saved_prefix"] > 0 for r in entries),
    )
    table(out / "trajectory-four-edits.tsv", entries)


def four(folder, bench, exe, out):
    g = Geometry(4)
    with (bench / "direct444-reopen.tsv").open() as stream:
        refs = list(csv.DictReader(stream, delimiter="\t"))
    if len(refs) != 100 or sum(int(r["moves"]) for r in refs) != 3797:
        raise ValueError("unexpected 4x4 references")
    pairs: list[tuple[np.ndarray, str]] = []
    runs = []
    for key, count in (("dual", 24), ("dualfull", 100)):
        trials = read(folder / (key + ".jsonl"))
        if len(trials) != count:
            raise ValueError("wrong number of trials")
        for r, old in zip(trials, refs[:count], strict=True):
            i = r["case"]
            if int(old["case"]) != i or r["limit"] != int(old["moves"]) - 1:
                raise ValueError("wrong reference for dual trial")
            x = g.apply(old["scramble"])
            moves = checked(g, x, old["solution"], int(old["moves"]), pairs)
            if r["word"] is not None:
                moves = checked(g, x, r["word"], r["moves"], pairs)
                if moves > r["limit"]:
                    raise ValueError("missed improvement threshold")
            elif r["moves"] is not None:
                raise ValueError("missing dual solution")
            runs.append(
                {
                    "case": i,
                    "method": key,
                    "moves": moves,
                    "found": r["word"] is not None,
                    "word": r["word"],
                    "seconds": r["seconds"],
                }
            )
    rust_states(exe, g, pairs)
    verify_edits(folder, refs, g, out)
    print("verified dual", len(runs), "wins", sum(r["found"] for r in runs))
    table(out / "trajectory-four.tsv", runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prepare", type=Path, help="write the 32 development inputs")
    args = parser.parse_args()
    if args.prepare:
        rows = archived(args.bench)
        if args.raw:
            rows = second_pass(rows, args.raw)
        args.prepare.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    if not (args.raw and args.exe and args.out):
        parser.error("supply --raw, --exe and --out to replay results")
    args.out.mkdir(exist_ok=True, parents=True)
    four(args.raw, args.bench, args.exe, args.out)
    exclude = historical(args.raw, args.bench, args.exe, args.out)
    fresh(args.raw, args.exe, args.out, exclude)


if __name__ == "__main__":
    main()
