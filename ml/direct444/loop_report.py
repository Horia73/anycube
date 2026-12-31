"""Replay all loop proposals, price their outer turns equally, and count failures."""

import argparse
import csv
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from cube import Cube
from middle_teacher import verify
from opening_data import facelets


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write(file, rows):
    with file.open("w") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def audit(cube, labels, bank, rows, binary=None):
    if not rows:
        raise ValueError("empty panel")
    source = {r["case"]: r for r in bank}
    if len(source) != len(bank):
        raise ValueError("duplicate bank input")
    active = {row["case"] for row in rows}
    jobs = {}
    controls = {}
    info = {}
    for i in active:
        r = source[i]
        start = facelets(r["facelets"])
        cube.verify(start, r["single_word"])
        label = labels[int(i) - 1]
        q = int(label["q"])
        turns = r["single_word"].split()
        cut = max(
            j + 1 for j, t in enumerate(turns) if "w" in t and not t.endswith("2")
        )
        last = max(j + 1 for j, t in enumerate(turns) if "w" in t)
        prefix = " ".join(turns[:q])
        root = facelets(label["root"])
        if (
            q != cut
            or label["case"] != i
            or int(label["before"]) != last - q
            or label["optimal"] != "1"
            or label["lower"] != label["moves"]
            or len(turns) != int(r["single"])
            or not np.array_equal(root, cube.apply(prefix, start))
        ):
            raise ValueError("inconsistent frozen prefix")
        info[i] = start, root, prefix, int(label["moves"])
        for name, middle in (
            ("fast", " ".join(turns[q:last])),
            ("certified", label["word"]),
        ):
            if name == "certified" and len(middle.split()) != int(label["moves"]):
                raise ValueError("invalid optimal witness")
            jobs[i, middle] = r["facelets"] + "\t" + prefix + "\t" + middle + "\n"
            controls[i, name] = middle
    arms: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        i = row["case"]
        key = (row["seed"], row["model"])
        if key in arms[i]:
            raise ValueError("duplicate result")
        arms[i].add(key)
        _, _, prefix, optimum = info[i]
        path = row["path"]
        n = int(row["length"])
        if not (
            0 < float(row["ms"]) < float("inf")
            and int(row["states"]) > 0
            and int(row["optimum"]) == optimum
        ):
            raise ValueError("invalid trial")
        if n == 0 and path == "-":
            continue
        if n < optimum or len(path.split()) != n:
            raise ValueError("invalid G2 length")
        jobs[i, path] = source[i]["facelets"] + "\t" + prefix + "\t" + path + "\n"
    seeds = {r["seed"] for r in rows}
    expected = {
        (s, a) for s in seeds for a in ("one", "loop2", "loop4", "independent4")
    }
    if any(v != expected for v in arms.values()):
        raise ValueError("unmatched trials")
    if jobs:
        verify(
            cube, np.stack([info[i][1] for i, _ in jobs]), [path for _, path in jobs]
        )
    tails = {}
    if binary and jobs:
        out = subprocess.run(
            [binary],
            input="".join(jobs.values()),
            capture_output=True,
            check=True,
            text=True,
        )
        tails = dict(zip(jobs, out.stdout.splitlines(), strict=True))
    # Reprice both the archived middle and the certified shortest witness
    # with precisely the same outer solver as each neural proposal.
    for (i, name), middle in controls.items():
        ref = source[i]
        start, _, prefix, _ = info[i]
        if binary:
            ref[name + "_finish"] = tails[i, middle] or "-"
        suffix = ref[name + "_finish"]
        if suffix == "-":
            suffix = ""
        if any("w" in t for t in suffix.split()):
            raise ValueError("expected an outer control")
        word = f"{prefix} {middle} {suffix}"
        cube.verify(start, word)
        if binary:
            ref[name] = str(len(word.split()))
        if int(ref[name]) != len(word.split()):
            raise ValueError("incorrect control length")
    for row in rows:
        i, path = row["case"], row["path"]
        if binary:
            row["finish"] = tails.get((i, path), "") or "-"
        finish = "" if row["finish"] == "-" else row["finish"]
        archived = int(source[i]["single"])
        if path == "-":
            if finish:
                raise ValueError("finish on failed search")
            gain = equal_gain = 0
        else:
            if any("w" in t for t in finish.split()):
                raise ValueError("expected only outer turns")
            start, _, prefix, _ = info[i]
            word = f"{prefix} {path} {finish}"
            cube.verify(start, word)
            gain = max(0, archived - len(word.split()))
            equal_gain = max(0, int(source[i]["fast"]) - len(word.split()))
        if binary:
            row["saved"] = str(gain)
            row["saved_fast"] = str(equal_gain)
        if int(row["saved"]) != gain or int(row["saved_fast"]) != equal_gain:
            raise ValueError("incorrect benefit")
    return [source[i] for i in sorted(active, key=int)]


def report(rows, active):
    baseline = statistics.mean(int(r["single"]) for r in active)
    print("roots", len(active), "original", round(baseline, 4))
    fast_base = statistics.mean(int(r["fast"]) for r in active)
    print(
        "equal outer budget",
        round(fast_base, 4),
        "one certified witness",
        round(statistics.mean(int(r["certified"]) for r in active), 4),
    )
    cells = defaultdict(list)
    for row in rows:
        cells[row["model"]].append(row)
    for name, group in sorted(cells.items()):
        ms = [float(r["ms"]) for r in group]
        hits = [r for r in group if int(r["length"]) > 0]
        fast = [sum(float(r["ms"]) <= limit for r in hits) for limit in (10, 20, 30)]
        saved = [int(r["saved"]) for r in group]
        equal = [int(r["saved_fast"]) for r in group]
        print(
            name,
            len(group),
            len(hits),
            sum(r["length"] == r["optimum"] for r in hits),
            fast,
            round(statistics.mean(ms), 3),
            sum(v > 0 for v in saved),
            sum(saved),
            round(baseline - statistics.mean(saved), 4),
            sum(v > 0 for v in equal),
            sum(equal),
            round(fast_base - statistics.mean(equal), 4),
        )
    # Resample whole physical positions, keeping all seeds of one input together.
    by_case: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_case[r["case"]][r["model"]].append(int(r["length"]) > 0)
    rng = np.random.default_rng(42)
    for name in ("loop2", "loop4", "independent4"):
        ref = "loop4" if name == "independent4" else "one"
        delta = np.array([np.mean(p[name]) - np.mean(p[ref]) for p in by_case.values()])
        boot = rng.choice(delta, (10000, len(delta))).mean(1)
        print(
            name,
            "minus",
            ref,
            "percentage points",
            np.round(100 * np.r_[delta.mean(), np.quantile(boot, [0.025, 0.975])], 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--panels", type=Path, nargs="+", required=True)
    p.add_argument("--finish", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    panel = [r for file in args.panels for r in read(file)]
    cases = audit(
        Cube(args.geometry), read(args.labels), read(args.bank), panel, args.finish
    )
    report(panel, cases)
    if args.output:
        write(args.output, panel)
        write(args.output.with_name(args.output.stem + "-sources.tsv"), cases)
