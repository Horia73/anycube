"""Audit the self-training split and replay complete paired searches, including failures."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from five_flex_report import native, record
from five_uniform import sample
from n_geometry import Geometry
from n_solve import validate
from n_uniform import direct
from n_uniform_report import rust_states
from six_audit import summarize
from six_run import combine
from six_select import configuration

SETS = {"teach": (512, 78316500), "dev": (12, 78316600), "blind": (32, 78316700)}


def checked_inputs(folder, n, name):
    g = Geometry(n)
    path = folder / "inputs" / f"{name}{n}.npy"
    xs = np.load(path, allow_pickle=False)
    count, seed = SETS[name]
    expected = (sample if n == 5 else direct)(g, count, seed + n)
    if xs.dtype != np.uint8 or not np.array_equal(xs, expected):
        raise ValueError(f"altered {name} inputs")
    return g, path, xs


def overlaps(g, held, training):
    # Reject repeats up to independent palette and spatial rotations.
    forbidden: set[bytes] = set()
    for x in held:
        if x.tobytes() in forbidden:
            raise ValueError("duplicate held-out root")
        for r in g.frames:
            forbidden.update(
                row.tobytes() for row in g.colors.astype(np.uint8)[:, x[r]]
            )
    for states in training:
        if (
            states.ndim != 2
            or states.shape[1] != len(g.home)
            or states.dtype != np.uint8
        ):
            raise ValueError("bad training states")
        if any(x.tobytes() in forbidden for x in states):
            raise ValueError("held-out puzzle used in training")


def split(folder, n):
    g, _, test = checked_inputs(folder, n, "blind")
    _, _, dev = checked_inputs(folder, n, "dev")
    _, _, train = checked_inputs(folder, n, "teach")

    def sources():
        yield train
        for name in (
            f"full{n}",
            *(["joint", "phase5"] if n == 5 else ["uteacher", "shorter"]),
        ):
            with np.load(
                folder / "train" / (name + ".npz"), allow_pickle=False
            ) as data:
                for k in data.files:
                    if k == "roots" or k.endswith("_x"):
                        yield data[k]

    overlaps(g, np.vstack((dev, test)), sources())
    return g, test


def stitch(first, last, count):
    """Combine two single-mode workers. On overlap always use the forward worker."""
    for arm, backwards in [(first, False), (last, True)]:
        indices = list(range(count))
        if backwards:
            indices.reverse()
        if [r["case"] for r in arm] != indices[: len(arm)]:
            raise ValueError("worker sequence mismatch")
    if len(first) + len(last) < count:
        raise ValueError("unfinished parallel run")
    entries = {r["case"]: r for r in last}
    for r in first:
        if r["case"] in entries and r["id"] != entries[r["case"]]["id"]:
            raise ValueError("root mismatch")
        entries[r["case"]] = r
    if any(r["config"] != entries[0]["config"] for r in first + last):
        raise ValueError("different search in parallel run")
    return [entries[i] for i in range(count)]


def checked_run(folder, spec, rows, pairs):
    group, source, n, modes, width, keep, model = spec
    g, path, xs = checked_inputs(folder, n, source)
    arms = modes.split()
    if not arms or len(set(arms)) != len(arms) or source == "teach":
        raise ValueError("invalid test group")
    student = folder / "models" / f"{model}{n}.npz" if model else None
    configs = [
        configuration(folder, n, path, a, width, keep, "cuda", student) for a in arms
    ]
    if bool(model) != any(f"adapted{n}.npz" in c["models"] for c in configs):
        raise ValueError("wrong checkpoint policy")
    lines = (folder / "logs" / (group + ".jsonl")).read_text().splitlines()
    backward = folder / "logs" / (group + "-reverse.jsonl")
    if backward.exists():
        if len(arms) != 1:
            raise ValueError("only one mode for a parallel pair")
        lines = [
            json.dumps(r)
            for r in stitch(
                list(map(json.loads, lines)),
                list(map(json.loads, backward.read_text().splitlines())),
                len(xs),
            )
        ]
    if len(lines) != len(xs) * len(arms):
        raise ValueError(f"incomplete {group}")
    result: dict[str, list] = defaultdict(list)
    for at, s in enumerate(lines):
        i, j = divmod(at, len(arms))
        j = (i + j) % len(arms)
        r = json.loads(s)
        validate(r, configs[j], g, i, xs[i])
        if r["word"] is not None and r.get("failed"):
            raise ValueError("failed solution presented as valid")
        result[arms[j]].append(r)
        record(rows, pairs, g, group, arms[j], width, i, xs[i], r)
    return {(group, a): (source, n, data) for a, data in result.items()}


def run(folder, out, exe):
    plan = json.loads((folder / "study.json").read_text())
    rows: list[dict] = []
    pairs: dict[int, list] = defaultdict(list)
    groups = set()
    for n, label in [(5, "five"), (6, "six")]:
        g, xs = split(folder, n)
        groups.add(f"native{n}")
        native(rows, pairs, g, xs, folder / label, f"native{n}")
    answers = {}
    for spec in plan["runs"]:
        if spec[0] in groups:
            raise ValueError("duplicate group")
        groups.add(spec[0])
        answers.update(checked_run(folder, spec, rows, pairs))
    for group, n, arms in plan.get("pools", []):
        if group in groups or not arms or len(set(map(tuple, arms))) != len(arms):
            raise ValueError("invalid portfolio")
        groups.add(group)
        g, _, xs = checked_inputs(folder, n, "blind")
        selected = [answers[tuple(a)] for a in arms]
        if any((source, size) != ("blind", n) for source, size, _ in selected):
            raise ValueError("only combine the same test puzzles")
        for i, x in enumerate(xs):
            r = combine(g, x, [data[i] for _, _, data in selected])
            record(rows, pairs, g, group, "all", None, i, x, r)
    for n, solutions in pairs.items():
        rust_states(exe, Geometry(n), solutions)
        print("checked with Python and Rust", n, len(solutions))
    summarize(rows, plan["comparisons"])
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=rows[0].keys(), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", type=Path, required=True)
    args = parser.parse_args()
    run(args.folder, args.out, args.verify)
