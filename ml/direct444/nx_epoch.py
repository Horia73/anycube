"""Audit the entire paired experiment, including both 4-layer finishers."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from cube import Cube
from late_bench import settings
from n_geometry import Geometry
from n_report import read, table
from n_uniform import facelets
from nx_hybrid import prepare_roots
from nx_inputs import COUNTS, SEED, roots
from nx_matched import OPTIONS, split_records
from nx_pairs import pairs
from nx_report import native, record
from nx_trials import FRESH, checked, checked_four, larger, replay

# First pair collected separately on different devices. Second pair uses
# the same device per position, alternating which selector goes first.
PANELS = {
    16: (6, 69135127),
    19: (6, 69135130),
    13: (4, 28406044),
    23: (4, 28406054),
}
ARMS = {
    "fresh-": (FRESH, 131072, 524288),
    "big-": (("race",), 524288, 1048576),
    "four": (("retire", "diverse", "adapt"), 131072, 524288),
    "rank": (("rank", "union"), 131072, 524288),
}


def four(folder, files, exe):
    home = folder / "four"
    cube, g = Cube(home / "geometry.json"), Geometry(4)
    roots4 = np.load(home / "fresh.npy", allow_pickle=False)
    pilot = np.load(home / "inputs.npy", allow_pickle=False)
    if (
        roots4.shape != (64, 96)
        or pilot.shape != (128, 96)
        or len(set(map(bytes, np.vstack((roots4, pilot))))) != 192
    ):
        raise ValueError("unrecognized or overlapping panel")
    rows = []
    for stem, (modes, width, outer) in ARMS.items():
        for section in (0, 1):
            key = stem + ("ab"[section] if stem.endswith("-") else str(section))
            if key not in files:
                continue
            start = section * 32
            xs = roots4[start : start + 32]
            checked(home / f"fresh{section}.npy", xs)
            cfg = settings(home, modes, width, outer, 15, 0)
            for i, (x, trial) in enumerate(zip(xs, read(files[key]), strict=True)):
                checked_four(cube, trial, x, i, cfg)
                for mode in modes:
                    if mode not in (
                        "race",
                        "retire",
                        "diverse",
                        "adapt",
                        "rank",
                        "union",
                    ):
                        continue
                    result = trial[mode]
                    method = "wide" if stem == "big-" else mode
                    for direct in (True, False):
                        field = "direct" if direct else "word"
                        word = result[field]
                        failed = "timeout" if result["timeout"] else "no hit"
                        row = record(
                            g,
                            x,
                            start + i,
                            method + ("-direct" if direct else ""),
                            word,
                            result["direct_seconds" if direct else "seconds"],
                            failed=failed if word is None else None,
                        )
                        row.update(
                            panel="fresh",
                            late=result.get(field + "_late"),
                            reductions=0 if direct else result["reductions"],
                        )
                        rows.append(row)
    with (home / "fresh.tsv").open() as f:
        for i, (x, ref) in enumerate(
            zip(roots4, csv.DictReader(f, delimiter="\t"), strict=True)
        ):
            word = ref["solution"]
            if (
                int(ref["case"]) != i + 1
                or ref["facelets"] != facelets(x)
                or int(ref["moves"]) != len(word.split())
            ):
                raise ValueError("invalid native reference")
            row = record(g, x, i, "native", word, 0)
            row.update(panel="fresh", late=None, reductions=None, search_seconds=None)
            rows.append(row)
    replay(
        exe,
        g,
        [
            (roots4[row["case"]], row["word"])
            for row in rows
            if row["moves"] is not None
        ],
    )
    return rows


def trials():
    yield "splice12", (12, "splice", "broad,compact", 131072, 4096)
    for n in (5, 6, 7):
        for key in ("relay", "handoff"):
            yield key + str(n), (n, "inputs", key, 262144 if n == 5 else 131072, 4096)
    for n in (12, 13, 16, 19, 20, 23):
        options = dict(OPTIONS)
        if n in (16, 19):
            del options["fixed"]
        if n not in (13, 23):
            options["depth"] = "broad,compact,depth"
        for key, flags in options.items():
            w, k = (65536, 2048) if n in PANELS else (131072, 4096)
            yield key + str(n), (n, "wide", flags, w, k)


def references(folder, n, exe, *, panel=None):
    inputs = folder / "nx/inputs"
    g = Geometry(n)
    if panel is None:
        panel = PANELS.get(n)
    xs = roots(n, *panel) if panel is not None else roots(n, COUNTS[n], SEED + n)
    checked(inputs / f"full{n}.npy", xs)
    if n in (12, 20):
        edits = folder / "nx/splice"
        prefixes = prepare_roots(g, xs, (edits / f"{n}.tsv").read_text().splitlines())
        checked(edits / f"staged{n}.npy", np.stack([item[2] for item in prefixes]))
        print(
            "splice prefix",
            n,
            round(mean(len(item[0].split()) for item in prefixes), 4),
        )
    rows = []
    for i, x in enumerate(xs):
        word, seconds = native(inputs, n, i)
        row = record(g, x, i, "native", word, seconds)
        row.update(
            panel="transfer" if n in PANELS else "main", late=None, reductions=None
        )
        rows.append(row)
    replay(exe, g, list(zip(xs, [row["word"] for row in rows], strict=True)))
    return rows


def compare(rows, partial=False):
    groups: dict[tuple[int, str], dict[int, dict]] = defaultdict(dict)
    for row in rows:
        group = groups[row["n"], row["method"]]
        if row["case"] in group:
            raise ValueError("duplicate attempt")
        group[row["case"]] = row
    output = []
    for (n, mode), group in sorted(groups.items()):
        ok = [r for r in group.values() if r["moves"] is not None]
        sec = [
            r["search_seconds"] + r["prefix_seconds"]
            for r in ok
            if r["search_seconds"] is not None
        ]
        print(
            n,
            mode,
            len(ok),
            "/",
            len(group),
            round(mean(r["moves"] for r in ok), 4) if ok else "-",
            round(mean(sec), 3) if sec else "-",
        )
        if len(ok) != len(group):
            continue
        baselines: tuple[str, ...] = (
            ("race-direct",)
            if n == 4 and mode.endswith("-direct")
            else ("race", "native")
            if n == 4
            else ("relay",)
            if n <= 7
            else ("compact", "native")
        )
        if n == 4 and mode == "union":
            baselines += ("wide",)
        if mode == "geometry":
            baselines += ("random",) if n in (16, 19) else ("random", "fixed")
        for baseline in baselines:
            if mode == baseline or mode == "native":
                continue
            ref = groups.get((n, baseline))
            if partial and (not ref or set(group) != set(ref)):
                continue
            if ref is None:
                raise ValueError("missing reference")
            if any(r["moves"] is None for r in ref.values()):
                continue
            delta = pairs(
                ref,
                group,
                check_prefix=baseline in ("compact", "random", "fixed")
                and mode != "splice",
            )
            output.append(dict(n=n, baseline=baseline, method=mode, **delta))
    return output


def check_controls(row):
    """Audit the local choice budget independently of the final replay."""
    lifts = row.get("band_lifts", [])
    data = row.get("lift_control", [])
    if not lifts and not row.get("failed"):
        raise ValueError("no selection made")
    root_seed = int.from_bytes(bytes.fromhex(row["id"])[:8], "little")
    for serial, (lift, entry) in enumerate(zip(lifts, data, strict=True)):
        a, b, source, expanded, kept, _ = lift
        candidates = expanded - source
        expected = min(4 * source, candidates, 65535 - source)
        seed = (5171401 + root_seed + 1000003 * serial + 1009 * a + b) % (1 << 63)
        if (
            kept != expected
            or candidates <= 0
            or entry != [a, b, seed, candidates, kept]
        ):
            raise ValueError("invalid choice pool or seed")


def check_order(folder, files, partial):
    for n, plan in (
        (13, [(0, 4, "matchC")]),
        (23, [(0, 2, "matchA"), (2, 4, "matchB")]),
    ):
        shards = [
            ((first, last), folder / "matched" / f"{key}.jsonl")
            for first, last, key in plan
        ]
        if partial and not any(k + str(n) in files for k in OPTIONS):
            continue
        for key, lines in split_records(n, shards).items():
            if lines != files[key + str(n)].read_text().splitlines():
                raise ValueError("unmatched same-device controls")


def confirmation(folder, exe, partial):
    """Keep the original four as the pilot. Use the same frozen weights and flags."""
    data = folder / "repeat"
    files = {f.stem: f for f in (data / "records").glob("*.jsonl")}
    expected = {key + str(n) for n in (13, 23) for key in OPTIONS}
    if set(files) - expected or (not partial and set(files) != expected):
        raise ValueError(f"unmatched confirmation files {set(files) ^ expected}")
    check_order(data, files, partial)
    rows = []
    for n in (13, 23):
        panel = 4, 16283106 + n
        if partial and (
            "compact" + str(n) not in files
            or not (data / f"nx/inputs/native{n}/3.word").exists()
        ):
            continue
        xs = np.vstack([roots(n, *PANELS[n]), roots(n, *panel)])
        if len(set(map(bytes, xs))) != 8:
            raise ValueError("overlapping transfer panels")
        rows.extend(references(data, n, exe, panel=panel))
        for key in OPTIONS:
            name = key + str(n)
            if key in ("random", "geometry"):
                for trial in read(files[name]):
                    check_controls(trial)
            rows.extend(
                larger(
                    data,
                    name,
                    files[name],
                    exe,
                    spec=dict(trials())[name],
                    panel=panel,
                    models=folder / "nx",
                )
            )
    for row in rows:
        row["panel"] = "repeat"
        row["case"] += 4
    return rows


def collect(folder, exe, out, paired, partial=False):
    files = {f.stem: f for f in (folder / "records").glob("*.jsonl")}
    expected = {
        stem + part for stem in ARMS for part in ("ab" if stem.endswith("-") else "01")
    }
    expected.update(dict(trials()))
    if set(files) - expected or (not partial and set(files) != expected):
        raise ValueError(f"unmatched files {set(files) ^ expected}")
    check_order(folder, files, partial)
    rows = four(folder, files, exe)
    for n in (12, 13, 16, 19, 20, 23):
        if (
            partial
            and not (
                folder / f"nx/inputs/native{n}/{PANELS.get(n, (6, 0))[0] - 1}.word"
            ).exists()
        ):
            continue
        rows.extend(references(folder, n, exe))
    for name, spec in trials():
        if name in files:
            if name.startswith(("random", "geometry")):
                for trial in read(files[name]):
                    check_controls(trial)
            rows.extend(
                larger(
                    folder, name, files[name], exe, spec=spec, panel=PANELS.get(spec[0])
                )
            )
    extra = confirmation(folder, exe, partial)
    rows.extend(extra)
    comparisons = [dict(panel="all", **d) for d in compare(rows, partial)]
    if extra:
        first = [r for r in rows if r["n"] in (13, 23) and r["panel"] == "transfer"]
        print("First panel")
        comparisons.extend(dict(panel="transfer", **d) for d in compare(first, partial))
        print("Independent second panel")
        comparisons.extend(dict(panel="repeat", **d) for d in compare(extra, partial))
    # Keep optional 4x4 diagnostics inside the row, before the required panel.
    for row in rows:
        row["panel"] = row.pop("panel")
    table(out, rows)
    if comparisons:
        table(paired, comparisons)
    print("verified", sum(r["moves"] is not None for r in rows), "of", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    collect(args.folder, args.native, args.out, args.paired, args.partial)
