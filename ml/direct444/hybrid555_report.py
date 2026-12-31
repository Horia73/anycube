"""Replay paired selections, summarize fixed budgets and write sticker-check inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

POLICIES = ("prefix", "domino", "frozen", "joint", "shuffled")


def read_answers(file, order, bounded):
    index, count, elapsed = map(int, file.readline().split())
    ids, prefixes = order["ids"], order["prefixes"]
    if (
        index != order["case"]
        or count != len(ids)
        or len(prefixes) != count
        or elapsed < 0
    ):
        raise ValueError("unmatched case")
    answers = {}
    for i, prefix in zip(ids, prefixes):
        word = file.readline().strip()
        if word == "-" and bounded:
            word = order["base"]
        else:
            if not word or word.split()[: len(prefix.split())] != prefix.split():
                raise ValueError("missing solution or wrong prefix")
            if bounded and size(word) >= size(order["base"]):
                raise ValueError("expected an improvement")
        answers[i] = word
    return elapsed, answers


def size(word):
    return len(word.split())


def one_case(order, hits, quick, verify, budgets):
    selections = order["chosen"]
    k = budgets[-1]
    if set(selections) != set(POLICIES) or any(
        len(v) != k or len(set(v)) != k for v in selections.values()
    ):
        raise ValueError("inconsistent selection budget")
    ids = sorted({i for sel in selections.values() for i in sel})
    if ids != order["ids"] or not 0 <= ids[0] <= ids[-1] < order["generated"]:
        raise ValueError("invalid candidate indices")

    def record(word):
        print(order["scramble"], word, sep="\t", file=verify)
        return size(word)

    row = {
        "case": order["case"],
        "generated": order["generated"],
        "selected": len(ids),
        "gen_us": order["gen_us"],
        "ranking_us": order["ranking_us"],
        "normal_ms": order["baseline_ms"],
        "normal": record(order["base"]),
    }
    replay = {"scramble": order["scramble"], "normal_word": order["base"]}
    for method, stream in (("quick", quick), ("extra", hits)):
        elapsed, words = read_answers(stream, order, method == "extra")
        row[method + "_us"] = elapsed
        for budget in budgets:
            for policy in POLICIES:
                sel = selections[policy][:budget]
                best = min((words[i] for i in sel), key=size)
                row[f"{method}_{budget}_{policy}"] = record(best)
                if budget == k and method == "extra" and policy in ("prefix", "joint"):
                    replay[policy + "_word"] = best
    row.update(replay)
    return row


def paired(a, b):
    """Report a gain when the second arm takes fewer moves."""
    diff = a - b
    rng = np.random.default_rng(42)
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(boot, (0.025, 0.975))
    return (
        f"{diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
        f"{(diff > 0).sum()}/{(diff == 0).sum()}/{(diff < 0).sum()}"
    )


def summarize(rows, budgets):
    data = {field: np.array([row[field] for row in rows]) for field in rows[0]}
    print(
        len(rows),
        "cases",
        data["generated"].sum(),
        "endpoints",
        data["selected"].sum(),
        "jobs",
    )
    print(
        "mean ms",
        {
            field: round(float(v.mean()) / 1000, 1)
            for field, v in data.items()
            if field.endswith("_us")
        },
    )
    print(f"normal {data['normal'].mean():.4f} in {data['normal_ms'].mean():.1f} ms")
    for mode in ("quick", "extra"):
        for k in budgets:
            arms = {p: data[f"{mode}_{k}_{p}"] for p in POLICIES}
            print(mode, k, " ".join(f"{p}={x.mean():.4f}" for p, x in arms.items()))
        for first, last in (
            ("normal", "prefix"),
            ("normal", "frozen"),
            ("normal", "joint"),
            ("prefix", "frozen"),
            ("shuffled", "frozen"),
            ("domino", "joint"),
            ("prefix", "joint"),
        ):
            a = data[first] if first == "normal" else arms[first]
            print(first, "->", last, paired(a, arms[last]))


def report(args):
    budgets = args.budgets
    if not budgets or budgets[0] < 1 or budgets != sorted(set(budgets)):
        raise ValueError("budgets must be increasing positive integers")
    rows = []
    digest = None
    with (
        args.order.open() as selection,
        args.hits.open() as hits,
        args.quick.open() as quick,
        args.verify.open("w") as verify,
    ):
        for index, line in enumerate(selection, 1):
            order = json.loads(line)
            digest = digest or order["weights"]
            if order["case"] != index or digest != order["weights"]:
                raise ValueError("mismatched ordering or model")
            rows.append(one_case(order, hits, quick, verify, budgets))
        if not rows or hits.read().strip() or quick.read().strip():
            raise ValueError("unmatched results")
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, budgets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("order", "hits", "quick", "verify", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[8, 32, 128])
    report(parser.parse_args())


if __name__ == "__main__":
    main()
