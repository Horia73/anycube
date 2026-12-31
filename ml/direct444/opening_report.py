"""Audit blind opening trials, their separate traces and next-move agreement."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from flex_report import compare, rust_rows
from opening import Bank, Opening
from opening_bench import CONFIG, checksum, digest, settings
from opening_data import facelets, packed
from pair_model import PairNet
from pair_report import summary, verified


def prefixes(cube, reference, depth=10):
    targets = []
    for r in reference:
        x = facelets(r["facelets"])
        word = r["single_word"]
        cube.verify(x, word)
        seq = []
        for m in word.split()[:depth]:
            x = cube.apply(m, x)
            seq.append(cube.start(x)[0])
        if len(seq) != depth:
            raise ValueError("short reference")
        targets.append(seq)
    return np.stack(targets)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def tabulate(path, data):
    if not data:
        raise ValueError("empty table")
    with path.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)


def check_run(cube, ref, path, states):
    raw = read(path / "answers.jsonl")
    modes = raw[0]["settings"]["modes"]
    if (
        not modes
        or len(set(modes)) != len(modes)
        or raw[0]["settings"] != settings(modes, 32768, 76, 5.0, None)
    ):
        raise ValueError("solve settings mismatch")
    rows = verified(
        cube, ref, raw, checksum("teacher.npz"), rules={k: CONFIG[k][2] for k in modes}
    )
    probe = read(path / "trace.jsonl")
    traced = probe[0]["settings"]["modes"]
    if (
        not traced
        or len(set(traced)) != len(traced)
        or not set(traced) <= set(modes)
        or len(probe) != len(states)
    ):
        raise ValueError("wrong number of trace rows or modes")
    expected = settings(traced, 32768, 10, 5.0, checksum("targets.npy"))
    for i, (r, event) in enumerate(zip(rows, probe)):
        if (
            event["case"] != i + 1
            or event["id"] != digest(states[i])
            or event["settings"] != expected
        ):
            raise ValueError("unexpected trace input")
        for k in traced:
            if len(event[k]) != 8 or any(bit not in (0, 1) for bit in event[k]):
                raise ValueError("invalid presence vector")
            for j, n in enumerate(event[k], 3):
                r[f"{k}_step{j}"] = n
    return rows, modes, traced


def agreement_modes(modes):
    """Keep the original policy and one entry per opening checkpoint."""
    for k in modes:
        if k == "restarts":
            continue
        _, depth, rule = CONFIG[k]
        if k == "base" or (depth == 15 and rule == "late"):
            yield k


@torch.inference_mode()
def agreement(cube, ref, modes):
    """Measure top-one agreement on canonical steps from held-out positions."""
    paths = packed(
        cube,
        np.stack([facelets(r["facelets"]) for r in ref]),
        [[cube.names.index(m) for m in r["single_word"].split()] for r in ref],
        1,
    )
    bank = Bank(cube, paths, "cpu")
    old = PairNet.load(cube, Path("teacher.npz"), "cpu")
    bank.mine(old)
    for k in agreement_modes(modes):
        if k == "base":
            choices = bank.bad
        else:
            guide = Opening.load(CONFIG[k][0], "cpu")
            choices = guide(bank.x, bank.p)[2].argmax(1)
        for low, high in ((0, 3), (3, 6), (6, 10), (10, 15), (0, 15)):
            take = (bank.step >= low) & (bank.step < high)
            hits = choices == bank.move
            yield {
                "mode": k,
                "from_step": low + 1,
                "through_step": high,
                "steps": int(take.sum()),
                "first": int((hits & take).sum()),
                "recovered": int((hits & take & (bank.bad != bank.move)).sum()),
            }


def combine_holds(rows, arms):
    """Count the time of every try and retain the shortest verified answer."""
    for r in rows:
        possible = [a for a in arms if r[a] is not None]
        k = min(possible, key=lambda a: r[a]) if possible else arms[0]
        r["restarts_choice"] = k if possible else None
        for suffix in ("", "_word", "_depth", "_gap", "_late"):
            r["restarts" + suffix] = r[k + suffix]
        r["restarts_seconds"] = round(sum(r[a + "_seconds"] for a in arms), 6)
        r["restarts_timeout"] = int(any(r[a + "_timeout"] for a in arms))
        r["restarts_overflows"] = sum(r[a + "_overflows"] for a in arms)


def run(cube, ref, paths, out):
    inputs = np.load("inputs.npy", allow_pickle=False)
    np.testing.assert_array_equal(
        inputs, np.stack([facelets(r["facelets"]) for r in ref])
    )
    np.testing.assert_array_equal(
        np.load("targets.npy", allow_pickle=False), prefixes(cube, ref)
    )
    modes: list[str] = []
    traced: list[str] = []
    rows: list[dict] = [{} for _ in ref]
    for path in paths:
        records, names, observed = check_run(cube, ref, path, inputs)
        if set(modes) & set(names):
            raise ValueError("duplicated benchmark arm")
        for dst, r in zip(rows, records):
            dst.update(r)
        modes.extend(names)
        traced.extend(observed)
    arms = ("repeat", "hold7", "hold13", "hold19")
    if set(arms) <= set(modes):
        combine_holds(rows, arms)
        modes.append("restarts")
    report = summary(rows, modes)
    report["retention"] = {
        k: [sum(r[f"{k}_step{d}"] for r in rows) for d in range(3, 11)] for k in traced
    }
    report["contrasts"] = {}
    for x, y in (
        ("base", "full"),
        ("base", "extended"),
        ("direct", "free"),
        ("synthetic", "small"),
        ("synthetic", "large"),
        ("synthetic25", "large25"),
        ("large", "large25"),
        ("large25", "extended"),
        ("small", "medium"),
        ("medium", "large"),
        ("small", "large"),
        ("large", "full"),
        ("longer", "shorter"),
        ("repeat", "wide"),
        ("repeat", "restarts"),
        ("wide", "restarts"),
    ):
        if {x, y} <= set(modes):
            paired = [r for r in rows if r[x] is not None and r[y] is not None]
            if paired:
                report["contrasts"][x + "-" + y] = {
                    "n": len(paired),
                    **compare([r[x] for r in paired], [r[y] for r in paired]),
                }
    out.mkdir(exist_ok=True, parents=True)
    tabulate(out / "answers.tsv", rows)
    (out / "verify.tsv").write_text(
        "".join(rust_rows(cube, rows, ["native", "single", *modes]))
    )
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for mode, data in report["modes"].items():
        print(
            mode,
            data["solved"],
            data["solved_mean"],
            round(data["mean_s"], 4),
            report["retention"].get(mode),
        )
    print(report["contrasts"])
    return modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("reference.tsv"))
    parser.add_argument("--validation", type=Path, default=Path("valid.tsv"))
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cube = Cube(Path("geometry.json"))
    with args.reference.open() as f:
        reference = list(csv.DictReader(f, delimiter="\t"))
    modes = run(cube, reference, args.runs, args.out)
    torch.set_num_threads(2)
    with args.validation.open() as f:
        validation = list(csv.DictReader(f, delimiter="\t"))
    data = []
    for label, ref in (("validation", validation), ("uniform", reference)):
        for row in agreement(cube, ref, modes):
            data.append({"set": label, **row})
    tabulate(args.out / "agreement.tsv", data)


if __name__ == "__main__":
    main()
