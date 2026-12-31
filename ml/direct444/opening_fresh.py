"""Prepare a fresh uniform sample for the frozen solvers and audit the result."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from cube import Cube
from flex_report import compare, rust_rows
from opening_bench import CONFIG, checksum, settings
from opening_data import facelets, key_orbits
from opening_report import read, tabulate
from pair_report import summary, verified


def read_tsv(file):
    with file.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def separated(cube, rows, others):
    states = np.stack([facelets(r["facelets"]) for r in rows])
    reserved = np.stack([facelets(r["facelets"]) for r in others])
    keys = set(key_orbits(cube, states))
    if len(keys) != len(states) or keys.intersection(key_orbits(cube, reserved)):
        raise ValueError("the fresh set repeats an earlier position")
    for i, (row, x) in enumerate(zip(rows, states), 1):
        if int(row["case"]) != i or int(row["moves"]) != len(row["solution"].split()):
            raise ValueError("wrong reference case or length")
        cube.verify(x, row["solution"])
    return states


def audit(cube, rows, results, folder, wide=None):
    modes = ["direct", "extended"]
    if not results or results[0]["settings"] != settings(modes, 32768, 76, 5.0, None):
        raise ValueError("unexpected settings")
    # The independent sample has one baseline. Use it for both reference
    # fields of the older checker, then remove the redundant field.
    reference = [
        {
            **r,
            "native": r["moves"],
            "native_word": r["solution"],
            "single": r["moves"],
            "single_word": r["solution"],
        }
        for r in rows
    ]
    data = verified(
        cube,
        reference,
        results,
        checksum("teacher.npz"),
        rules={m: CONFIG[m][2] for m in modes},
    )
    if wide is not None:
        if not wide or wide[0]["settings"] != settings(["wide"], 32768, 76, 5.0, None):
            raise ValueError("unexpected wide settings")
        extra = verified(
            cube,
            reference,
            wide,
            checksum("teacher.npz"),
            rules={"wide": CONFIG["wide"][2]},
        )
        for dst, src in zip(data, extra):
            dst.update(src)
        modes.append("wide")
    info = summary(data, modes)
    contrasts = {}
    pairs = [("native", "extended"), ("direct", "extended")]
    if wide is not None:
        pairs += [("native", "wide"), ("extended", "wide"), ("direct", "wide")]
    for x, y in pairs:
        paired = [r for r in data if r[x] is not None and r[y] is not None]
        if paired:
            contrasts[x + "-" + y] = {
                "n": len(paired),
                **compare([r[x] for r in paired], [r[y] for r in paired]),
            }
    info["contrasts"] = contrasts
    for r in data:
        del r["single"], r["single_word"]
    folder.mkdir(exist_ok=True, parents=True)
    tabulate(folder / "fresh.tsv", data)
    (folder / "fresh-verify.tsv").write_text(
        "".join(rust_rows(cube, data, ["native", *modes]))
    )
    (folder / "fresh.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(info["baseline"], [info["modes"][k]["solved_mean"] for k in modes], contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("blind.tsv"))
    parser.add_argument(
        "--excluded",
        type=Path,
        nargs="+",
        default=[
            Path(p)
            for p in (
                "reference.tsv",
                "bank/train.tsv",
                "bank/quality.tsv",
                "valid.tsv",
            )
        ],
    )
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--wide", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("blind.npy"))
    parser.add_argument("--out", type=Path, default=Path("evidence"))
    args = parser.parse_args()
    if args.wide and not args.answers:
        parser.error("--wide also requires --answers")
    cube = Cube(Path("geometry.json"))
    rows = read_tsv(args.source)
    states = separated(cube, rows, [r for f in args.excluded for r in read_tsv(f)])
    if args.answers:
        np.testing.assert_array_equal(np.load(args.inputs, allow_pickle=False), states)
        audit(
            cube,
            rows,
            read(args.answers),
            args.out,
            read(args.wide) if args.wide else None,
        )
    else:
        np.save(args.inputs, states)
        print(len(states), "fresh inputs")


if __name__ == "__main__":
    main()
