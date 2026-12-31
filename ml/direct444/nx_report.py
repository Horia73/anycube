"""Audit complete NxN paths, including native prefixes, and export paired results."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from n_geometry import Geometry
from n_refine_report import config_for
from n_report import read, table
from n_solve import validate
from n_staged import stage
from n_uniform import facelets
from n_uniform_report import rust_states
from nx_hybrid import VARIANT, prepare_roots
from nx_inputs import CONFIRM_COUNT, CONFIRM_SEED, COUNTS, SEED, roots
from nx_orbits import prepare
from six_select import RANK, configuration

LARGE = (12, 15, 20, 24)
MEDIUM = (8, 9, 10, *LARGE)
# Each registered experiment includes exactly one attempt per input.
TRIALS = {
    "full": ("inputs", "", (7, *MEDIUM)),
    "joint": ("inputs", "history,race,rim", MEDIUM),
    "wings": ("inputs", "long,rank", (7,)),
    "staged": ("inputs", "", LARGE),
    "bands": ("inputs", "history", LARGE),
    "same": ("wide", "", (32,)),
    "wide": ("wide", "broad", (*LARGE, 28, 32)),
    "wave": ("wide", "broad,waves", (20,)),
    "student": ("wide", "broad,student", (20,)),
    "strip": ("inputs", "history,race,rim,strip", (10, 12)),
    "compact": ("wide", "broad,compact", (*LARGE, 28, 32)),
}


def native(folder, n, i):
    file = folder / f"native{n}" / str(i)
    word = file.with_suffix(".word").read_text().strip()
    meta = file.with_suffix(".time").read_text().strip()
    m = re.fullmatch(r"(\d+) moves \(([^()]+)\), tables \d+ ms, search (\d+) ms", meta)
    if not m:
        raise ValueError(f"unrecognised timing {file}")
    length, parts, ms = m.groups()
    if int(length) != len(word.split()) or int(length) != sum(
        int(x.split()[-1]) for x in parts.split(",")
    ):
        raise ValueError("invalid native length")
    return word, int(ms) / 1000


def record(
    g, root, i, name, word, seconds, evals=0, failed=None, prefix="", prefix_seconds=0.0
):
    if not (
        math.isfinite(seconds)
        and seconds >= 0
        and math.isfinite(prefix_seconds)
        and prefix_seconds >= 0
    ):
        raise ValueError("invalid duration")
    if word is None:
        if not failed:
            raise ValueError("unaccounted failure")
        complete = ""
    else:
        complete = " ".join((prefix + " " + word).split())
        g.verify(root, complete)
    return {
        "n": g.n,
        "case": i,
        "method": name,
        "moves": None if word is None else len(complete.split()),
        "prefix": len(prefix.split()),
        "prefix_seconds": prefix_seconds,
        "search_seconds": seconds,
        "evals": evals,
        "failed": failed or "",
        "facelets": facelets(root),
        "word": complete,
    }


def evaluate(folder, n, attempts, partial=False):
    g = Geometry(n)
    inputs = folder / "inputs"
    file = inputs / f"full{n}.npy"
    states = roots(n, COUNTS[n], SEED + n)
    if not np.array_equal(states, np.load(file, allow_pickle=False)):
        raise ValueError("input panel mismatch")
    rows = []
    prefixes = {}
    if n >= 7:
        normal = []
        for i, x in enumerate(states):
            word, t = native(inputs, n, i)
            rows.append(record(g, x, i, "native", word, t))
            if n in LARGE:
                cut, y = stage(g, x, word)
                normal.append((" ".join(word.split()[:cut]), t, y))
        if normal:
            prefixes["inputs"] = normal
        if n in (*LARGE, 28, 32):
            prefixes["wide"] = prepare_roots(
                g, states, (folder / "wide" / f"{n}.tsv").read_text().splitlines()
            )
            # The reference pass changes only retrospective cuts, with the
            # same CPU retention and beam budgets. It supplies no suffixes.
            if not partial or (folder / "uncut" / f"{n}.tsv").exists():
                prefixes["uncut"] = prepare_roots(
                    g, states, (folder / "uncut" / f"{n}.tsv").read_text().splitlines()
                )
                durations = [
                    (part, round(mean(len(p.split()) for p, _, _ in prefixes[part]), 3))
                    for part in ("uncut", "wide")
                ]
                print(n, "native prefix", *durations)
        for part, panel in prefixes.items():
            if not np.array_equal(
                np.stack([z[2] for z in panel]),
                np.load(folder / part / f"staged{n}.npy", allow_pickle=False),
            ):
                raise ValueError("staging mismatch")
    expected = set()
    if n in RANK:
        expected.update([RANK[n], "ranked"])
    else:
        expected.update(k for k, (_, _, ns) in TRIALS.items() if n in ns)
    if set(attempts) - expected or (not partial and set(attempts) != expected):
        raise ValueError(
            f"wrong trials for N={n}: expected {expected}, found {set(attempts)}"
        )
    for mode, cases in attempts.items():
        starts = None
        if n in RANK:
            cfg = configuration(
                folder, n, file, mode, 262144 if n == 5 else 131072, 4096, "cuda"
            )
            initial = states
        else:
            part, opts, _ = TRIALS[mode]
            hybrid = mode in {"staged", "bands"} or part != "inputs"
            if hybrid:
                starts = prefixes[part]
            cfg, initial = config_for(
                folder,
                g,
                False,
                "hybrid" if hybrid else "full",
                "contacts" if n == 7 else VARIANT,
                folder / part,
            )
            if opts:
                prepare(folder, g, None, None, opts, cfg)
        if set(cases) != set(range(len(states))):
            raise ValueError("missing or extra case")
        for i, x in enumerate(states):
            trial = cases[i]
            validate(trial, cfg, g, i, initial[i])
            prefix, sec = ("", 0.0) if starts is None else starts[i][:2]
            rows.append(
                record(
                    g,
                    x,
                    i,
                    mode,
                    trial["word"],
                    trial["seconds"],
                    trial["evals"],
                    trial.get("failed") if trial["word"] is None else None,
                    prefix,
                    sec,
                )
            )
    return rows


def confirm(folder, exe):
    """Four fresh roots, one locked configuration and one reference each."""
    g = Geometry(20)
    home = folder / "confirm"
    states = roots(20, CONFIRM_COUNT, CONFIRM_SEED)
    if not np.array_equal(states, np.load(home / "full20.npy", allow_pickle=False)):
        raise ValueError("confirmation input mismatch")
    previous = roots(20, COUNTS[20], SEED + 20)
    if set(map(bytes, states)) & set(map(bytes, previous)):
        raise ValueError("confirmation overlap")
    cfg, initial = config_for(folder, g, False, "hybrid", VARIANT, folder / "check")
    prepare(folder, g, None, None, "broad,compact", cfg)
    starts = prepare_roots(
        g, states, (folder / "check" / "20.tsv").read_text().splitlines()
    )
    trials = read(folder / "check" / "answers.jsonl")
    rows = []
    pairs: list[tuple[np.ndarray, str]] = []
    for i, (root, trial, first, saved) in enumerate(
        zip(states, trials, starts, initial, strict=True)
    ):
        prefix, sec, x = first
        if not np.array_equal(x, saved):
            raise ValueError("incorrect confirmation stage")
        validate(trial, cfg, g, i, x)
        word, seconds = native(home, 20, i)
        j = i + COUNTS[20]
        rows.append(record(g, root, j, "native", word, seconds))
        rows.append(
            record(
                g,
                root,
                j,
                "compact",
                trial["word"],
                trial["seconds"],
                trial["evals"],
                trial.get("failed") if trial["word"] is None else None,
                prefix,
                sec,
            )
        )
        pairs.extend((root, r["word"]) for r in rows[-2:] if r["moves"] is not None)
    rust_states(exe, g, pairs)
    for row in rows:
        row["panel"] = "confirm"
    for name in ("native", "compact"):
        sizes = [
            r["moves"] for r in rows if r["method"] == name and r["moves"] is not None
        ]
        print(
            20,
            "confirm",
            name,
            len(sizes),
            "/",
            CONFIRM_COUNT,
            mean(sizes) if sizes else "-",
        )
    return rows


def collect(folder, exe, out, partial=False):
    trials: dict[int, dict[str, dict[int, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for file in sorted((folder / "records").glob("*.jsonl")):
        name = file.stem.split("-")[0]
        if name not in {*TRIALS, "rank"}:
            raise ValueError(f"unknown batch {file}")
        for row in read(file):
            cfg = row["config"]
            if name == "rank":
                n = cfg["size"]
                mode = cfg["mode"]
                if n not in RANK:
                    raise ValueError("invalid ranking trial")
            else:
                match = re.fullmatch(r"(?:staged|full)(\d+)", cfg["inputs"])
                if match is None:
                    raise ValueError("invalid input name")
                n = int(match[1])
                mode = name
                if n not in TRIALS[mode][2]:
                    raise ValueError("unexpected N")
            a = trials[n][mode]
            if row["case"] in a:
                raise ValueError("duplicate attempt")
            a[row["case"]] = row
    if not partial and set(trials) != set(COUNTS):
        raise ValueError("missing panels")
    total = []
    for n in sorted(trials):
        rows = evaluate(folder, n, trials[n], partial)
        g = Geometry(n)
        states = np.load(folder / "inputs" / f"full{n}.npy", allow_pickle=False)
        rust_states(
            exe,
            g,
            [(states[r["case"]], r["word"]) for r in rows if r["moves"] is not None],
        )
        base = "native" if n >= 7 else RANK[n]
        panel = {r["case"]: r["moves"] for r in rows if r["method"] == base}
        for name in sorted({r["method"] for r in rows}):
            good = [r for r in rows if r["method"] == name and r["moves"] is not None]
            diff = [
                panel[r["case"]] - r["moves"]
                for r in good
                if panel.get(r["case"]) is not None
            ]
            print(
                n,
                name,
                len(good),
                "/",
                len(states),
                round(mean(r["moves"] for r in good), 3) if good else "-",
                "wins",
                sum(d > 0 for d in diff),
                "ties",
                sum(d == 0 for d in diff),
                "seconds",
                round(mean(r["search_seconds"] for r in good), 2) if good else "-",
                flush=True,
            )
        total.extend(sorted(rows, key=lambda r: (r["case"], r["method"])))
    if not total:
        raise ValueError("no trials")
    for row in total:
        row["panel"] = "main"
    if not partial or (folder / "check" / "answers.jsonl").exists():
        total.extend(confirm(folder, exe))
    table(out, total)
    print("verified", sum(r["moves"] is not None for r in total), "of", len(total))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--verify", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    collect(args.folder, args.verify, args.out, args.partial)
