"""Audit the late-turn study, even-cube lifts and paired NxN searches."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from cube import Cube
from late_bench import MODES, audit, settings
from n_geometry import Geometry
from n_refine_report import config_for
from n_report import read, table
from n_solve import validate
from n_uniform import facelets
from n_uniform_report import rust_states
from nx_even import reconstruct, verify
from nx_hybrid import VARIANT, prepare_roots
from nx_inputs import CONFIRM_COUNT, CONFIRM_SEED, COUNTS, SEED, roots
from nx_orbits import prepare
from nx_report import record
from opening_bench import digest
from six_select import configuration

FRESH = ("base", "deep", "reserve", "require", "race")
FOUR = {
    "pilot-a": ("base", "mix", "deep", "race"),
    "pilot-b": ("free", "loose", "both", "initial"),
    "fresh-a": FRESH,
    "fresh-b": FRESH,
    "big-a": ("race",),
    "big-b": ("race",),
    "even-a": ("mix", "free"),
    "even-b": ("bare", "bare-mix", "bare-free"),
}
# Size, initial state directory, search option, width, retained states.
TRIALS = {
    "relay5": (5, "inputs", "relay", 262144, 4096),
    "relay6": (6, "inputs", "relay", 131072, 4096),
    "relay7": (7, "inputs", "relay", 131072, 4096),
    "wide7": (7, "inputs", "relay", 524288, 16384),
    "trained5": (5, "lot0", "relay-adapt", 1048576, 32768),
    "trained6-a": (6, "lot0", "relay-adapt", 1048576, 32768),
    "trained6-b": (6, "lot1", "relay-adapt", 1048576, 32768),
    "cascade12": (12, "wide", "broad,compact,cascade", 131072, 4096),
    "cascade20": (20, "wide", "broad,compact,cascade", 131072, 4096),
    "fixed12": (12, "wide", "compact", 131072, 4096),
    "fixed20": (20, "wide", "compact", 131072, 4096),
    "expand12": (12, "expand", "broad,compact", 131072, 4096),
    "expand20": (20, "expand", "broad,compact", 262144, 8192),
    "confirm20": (20, "confirm", "broad,compact", 262144, 8192),
}


def checked(path, expected):
    actual = np.load(path, allow_pickle=False)
    if actual.dtype != np.uint8 or not np.array_equal(expected, actual):
        raise ValueError(f"wrong inputs in {path}")


def checked_four(cube, row, state, i, cfg):
    modes = cfg["modes"]
    if (
        row["case"] != i + 1
        or row["id"] != digest(state)
        or row["settings"] != cfg
        or set(row) != {"case", "id", "settings", *modes}
    ):
        raise ValueError("wrong four-layer trial")
    for mode in modes:
        result = row[mode]
        audit(cube, state, result)
        if result["hybrid"] != MODES[mode][2] or result["overflows"]:
            raise ValueError("unexpected finish or lookup overflow")
        if result["word"] is not None and mode == "require" and not result["word_late"]:
            raise ValueError("missing required turn")


def replay(exe, g, pairs):
    if pairs:
        rust_states(exe, g, pairs)


def four_rows(folder, files, exe):
    home = folder / "four"
    cube, g = Cube(home / "geometry.json"), Geometry(4)
    pilot = np.load(home / "inputs.npy", allow_pickle=False)
    fresh = np.load(home / "fresh.npy", allow_pickle=False)
    if (
        fresh.shape != (64, 96)
        or pilot.shape != (128, 96)
        or len(set(map(bytes, np.vstack((pilot, fresh))))) != 192
    ):
        raise ValueError("bad panel or duplicate root")
    rows, pairs, lifts = [], [], []
    source = folder / "bench/nxnext.tsv"
    top = folder / "bench/nx-even-top32.tsv"
    panel = list(reconstruct(source, top))
    even = np.stack([r[-1] for r in panel])
    checked(top.with_suffix(".npy"), even)
    physical = defaultdict(list)
    for name, modes in FOUR.items():
        if name not in files:
            continue
        group, part = name.split("-")
        big = group == "big"
        if big:
            group = "fresh"
        shift = 32 if group == "fresh" and part == "b" else 0
        xs = {"pilot": pilot[:32], "fresh": fresh[shift : shift + 32], "even": even}[
            group
        ]
        if group == "fresh":
            checked(home / f"fresh{int(part == 'b')}.npy", xs)
        width, outer = (524288, 1048576) if big else (131072, 524288)
        cfg = settings(home, modes, width, outer, 15, 0)
        for i, (state, row) in enumerate(zip(xs, read(files[name]), strict=True)):
            checked_four(cube, row, state, i, cfg)
            for mode in modes:
                result = row[mode]
                word = result["word"]
                if word is not None:
                    pairs.append((state, word))
                if group == "even":
                    continue
                failed = "timeout" if result["timeout"] else "no hit"
                if big:
                    # The direct beam is the first part of the very same run.
                    direct = result["direct"]
                    if direct is not None:
                        pairs.append((state, direct))
                    item = record(
                        g,
                        state,
                        i + shift,
                        "wide-direct",
                        direct,
                        result["direct_seconds"],
                        failed=failed if direct is None else None,
                    )
                    item.update(
                        panel=group, late=result.get("direct_late"), reductions=0
                    )
                    rows.append(item)
                item = record(
                    g,
                    state,
                    i + shift,
                    "wide-race" if big else mode,
                    word,
                    result["seconds"],
                    failed=failed if word is None else None,
                )
                item.update(
                    panel=group,
                    late=result.get("word_late"),
                    reductions=result["reductions"],
                )
                rows.append(item)
        if group == "even":
            for entry in verify(source, top, files[name], modes):
                lifts.append(entry)
                _, n, root, *_ = panel[int(entry["index"])]
                if entry["total"] is not None:
                    physical[n].append((root, entry["word"]))
    for n, pack in physical.items():
        replay(exe, Geometry(n), pack)
    with (home / "fresh.tsv").open() as f:
        for i, (state, ref) in enumerate(
            zip(fresh, csv.DictReader(f, delimiter="\t"), strict=True)
        ):
            word = ref["solution"]
            if (
                int(ref["case"]) != i + 1
                or ref["facelets"] != facelets(state)
                or int(ref["moves"]) != len(word.split())
            ):
                raise ValueError("wrong native reference")
            item = record(g, state, i, "native", word, 0)
            item.update(panel="fresh", late=None, reductions=None, search_seconds=None)
            rows.append(item)
            pairs.append((state, word))
    replay(exe, g, pairs)
    return rows, lifts


def larger(folder, name, file, exe, *, spec=None, panel=None, models=None):
    """Replay a fixed, fully enumerated trial, optionally on an independent panel."""
    n, part, opts, width, keep = TRIALS[name] if spec is None else spec
    g = Geometry(n)
    home = folder / "nx"
    if models is None:
        models = home
    sub = home / part
    adapted = part.startswith("lot")
    shift = 16 if part == "lot1" else 0
    if panel is not None:
        if part != "wide":
            raise ValueError("an independent panel needs its full and staged roots")
        xs = roots(n, *panel)
        path = home / "inputs" / f"full{n}.npy"
    elif adapted:
        xs = roots(n, 32, 78316700 + n)[shift : shift + (16 if n == 6 else 32)]
        path = sub / f"blind{n}.npy"
    elif part == "confirm":
        shift = COUNTS[n]
        xs = roots(n, CONFIRM_COUNT, CONFIRM_SEED)
        path = sub / f"full{n}.npy"
    else:
        xs = roots(n, COUNTS[n], SEED + n)
        path = home / "inputs" / f"full{n}.npy"
    checked(path, xs)
    starts = [("", 0.0, x) for x in xs]
    if n < 7:
        cfg = configuration(models, n, path, opts, width, keep, "cuda")
    else:
        if n > 7:
            starts = prepare_roots(g, xs, (sub / f"{n}.tsv").read_text().splitlines())
        cfg, initial = config_for(
            models,
            g,
            False,
            "full" if n == 7 else "hybrid",
            "contacts" if n == 7 else VARIANT,
            sub,
        )
        cfg.update(width=width, keep=keep)
        prepare(models, g, None, None, opts, cfg)
        if not np.array_equal(initial, np.stack([r[-1] for r in starts])):
            raise ValueError("wrong stage")
    rows, pairs = [], []
    for i, (x, start, trial) in enumerate(zip(xs, starts, read(file), strict=True)):
        prefix, sec, staged = start
        validate(trial, cfg, g, i, staged)
        method = (
            "relay-adapt"
            if adapted
            else "expand"
            if part == "confirm"
            else name.rstrip("0123456789")
        )
        item = record(
            g,
            x,
            i + shift,
            method,
            trial["word"],
            trial["seconds"],
            trial["evals"],
            trial.get("failed") if trial["word"] is None else None,
            prefix,
            sec,
        )
        item.update(
            panel="transfer"
            if panel is not None
            else "self"
            if adapted
            else "confirm"
            if part == "confirm"
            else "main",
            late=None,
            reductions=None,
        )
        rows.append(item)
        if item["moves"] is not None:
            pairs.append((x, item["word"]))
    replay(exe, g, pairs)
    return rows


def mac(folder, exe, n, part):
    trial = json.loads((folder / f"logs/cpu{n}.json").read_text())
    root = roots(n, 1, SEED + n)[0]
    g = Geometry(n)
    if (
        trial["device"] != "cpu"
        or trial["options"] != "broad,compact"
        or trial["moves"] != len(trial["word"].split())
        or trial["moves"] != trial["raw_moves"]
    ):
        raise ValueError("wrong CPU trace")
    k = trial["prefix"]
    tokens = trial["word"].split()
    if not 0 < k < len(tokens):
        raise ValueError("bad CPU prefix")
    line = (folder / "nx" / part / f"{n}.tsv").read_text().splitlines()[0]
    [(prefix, _, _)] = prepare_roots(g, [root], [line])
    if prefix.split() != tokens[:k]:
        raise ValueError("CPU and GPU starts differ")
    item = record(
        g,
        root,
        0,
        "cpu",
        " ".join(tokens[k:]),
        trial["suffix_seconds"],
        prefix=" ".join(tokens[:k]),
        prefix_seconds=trial["prefix_seconds"],
    )
    item.update(panel="main", late=None, reductions=None)
    replay(exe, g, [(root, item["word"])])
    return item


def boundaries(word):
    """Return one-based last wide quarter and length of the outer-only tail."""
    moves = word.split()
    last_wide = last_quarter = 0
    for i, token in enumerate(moves, 1):
        if "w" in token:
            last_wide = i
            if not token.endswith("2"):
                last_quarter = i
    return last_quarter, len(moves) - last_wide


def collect(folder, exe, out, lifts_out, partial=False):
    files = {f.stem: f for f in (folder / "records").glob("*.jsonl")}
    expected = set(FOUR) | set(TRIALS)
    if set(files) - expected or (not partial and set(files) != expected):
        raise ValueError(f"unexpected or missing files {set(files) ^ expected}")
    rows, lifts = four_rows(folder, files, exe)
    for name in TRIALS:
        if name in files:
            rows.extend(larger(folder, name, files[name], exe))
    for n, part in ((12, "wide"), (20, "expand")):
        rows.append(mac(folder, exe, n, part))
    groups = defaultdict(list)
    for row in rows:
        row["last_wide_quarter"], row["outer_tail"] = (
            boundaries(row["word"]) if row["moves"] is not None else (None, None)
        )
        groups[row["n"], row["panel"], row["method"]].append(row)
    for key, group in sorted(groups.items()):
        if len({r["case"] for r in group}) != len(group):
            raise ValueError("duplicate attempt")
        good = [r for r in group if r["moves"] is not None]
        sec = [
            r["prefix_seconds"] + r["search_seconds"]
            for r in good
            if r["search_seconds"] is not None
        ]
        print(
            *key,
            len(good),
            "/",
            len(group),
            round(mean(r["moves"] for r in good), 4) if good else "-",
            round(mean(sec), 3) if sec else "-",
        )
    table(out, rows)
    if lifts:
        table(lifts_out, lifts)
    print(
        "verified",
        sum(r["moves"] is not None for r in rows),
        "of",
        len(rows),
        "and",
        sum(r["total"] is not None for r in lifts),
        "of",
        len(lifts),
        "lifts",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--verify", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lifts", type=Path, required=True)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    collect(args.folder, args.verify, args.out, args.lifts, args.partial)
