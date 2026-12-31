"""Reproduce the fixed searches, paired comparisons and verified archive bounds."""

import argparse
import csv
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from n_data import SIZES
from n_geometry import Geometry
from n_relax import configure
from n_report import read, reference, sha, summary, table
from n_solve import validate
from n_staged import stage
from obtm_cases import Geometry as CertificateGeometry
from obtm_cases import centre_indices, checked, seam_indices

LARGE = "axes,delay,pool,contacts,bands,joint"
COUNTS = {6: 32, 7: 32, 8: 10, 9: 10, 10: 5, 12: 1, 15: 1, 20: 1}
FRESH = {6: 32, 8: 16}


def tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def starts(folder, n, fresh):
    if fresh:
        p = folder / "check"
        x = (p / f"roots{n}.txt").read_text().splitlines()
        base = (p / f"base{n}.tsv").read_text().splitlines()
        items = []
        for i, (start, row) in enumerate(zip(x, base, strict=True)):
            j, _, length, _, word = row.split("\t")
            if int(j) != i or int(length) != len(word.split()):
                raise ValueError("invalid native result")
            items.append((start, "", word))
    else:
        items = reference(folder, n, "first")
        if n < 8:
            items.extend(reference(folder, n, "second"))
    if len(items) != (FRESH if fresh else COUNTS)[n]:
        raise ValueError("missing reference positions")
    return items


def trials(n, fresh):
    if n == 6:
        if fresh:
            yield "full", "confirm", "axes,joint"
        else:
            yield "full", "six", "axes,joint"
            yield "control", "axes", "axes"
            yield "hybrid", "staged6", "axes,joint"
    elif n == 7:
        yield "full", "seven", "contacts"
        yield "hybrid", "staged7", "contacts"
    elif fresh:
        yield "full", "check8", LARGE
        yield "control", "split8", LARGE.removesuffix(",joint")
    else:
        yield "full", "large", LARGE
        yield "hybrid", "early", LARGE


def config_for(folder, g, fresh, mode, variant, inputs=None):
    n = g.n
    name = f"staged{n}" if mode == "hybrid" else f"full{n}"
    base = inputs if inputs is not None else (folder / "check" if fresh else folder)
    input_file = base / f"{name}.npy"
    weights = ["geometry.json", "stages.npz", "outer.npz"]
    weights += [f"model{n}.npz"] if n < 8 else ["model6.npz", "model7.npz", "bands.npz"]
    config = {
        "inputs": name,
        "sha": sha(input_file),
        "models": {f: sha(folder / f) for f in weights},
        "width": 131072,
        "keep": 4096,
        "device": "cuda",
        "restarts": 4,
    }
    configure(folder, g, variant, config, None)
    return config, np.load(input_file, allow_pickle=False)


def evaluate(g, cases, raw, config, roots, sample, mode):
    result = []
    for i, ((x, _, native), row, stored) in enumerate(
        zip(cases, raw, roots, strict=True)
    ):
        start = g.apply(x)
        g.verify(start, native)
        cut, state = stage(g, start, native) if mode == "hybrid" else (0, start)
        if stored.dtype != np.uint8 or not np.array_equal(stored, state):
            raise ValueError("root mismatch")
        validate(row, config, g, i, state)
        word = row["word"]
        if word is not None:
            word = " ".join(native.split()[:cut] + word.split())
            g.verify(start, word)
        if not np.isfinite(row["seconds"]) or row["seconds"] < 0:
            raise ValueError("invalid timing")
        result.append(
            {
                "size": g.n,
                "sample": sample,
                "mode": mode,
                "case": i + 1,
                "normal": len(native.split()),
                "classical_prefix": cut,
                "moves": len(word.split()) if word is not None else None,
                "failed": row.get("failed"),
                "seconds": round(row["seconds"], 6),
                "restarts": row.get("restarts", 0),
                "variant": config["variant"],
                "scramble": x,
                "solution": word,
                "native_word": native,
            }
        )
    return result


def rust_verify(exe, n, pairs):
    if exe:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "pairs.tsv"
            path.write_text("".join(f"{x}\t{w}\n" for x, w in pairs))
            output = subprocess.check_output(
                [str(exe), "verify", "--size", str(n), str(path)], text=True
            )
            if not output.startswith(f"{len(pairs)} of {len(pairs)} solved,"):
                raise ValueError(output[:180])


def audit(folder, exe):
    total = 0
    data = []
    for n in SIZES:
        g = Geometry(n)
        seen = set()
        pairs = []
        for fresh in [False, True] if n in FRESH else [False]:
            sample = "fresh" if fresh else "original"
            cases = starts(folder, n, fresh)
            for x, _, native in cases:
                root = g.apply(x)
                key = min(
                    c[root[r]].astype("u1").tobytes()
                    for r in g.frames
                    for c in g.colors
                )
                if key in seen:
                    raise ValueError("equivalent positions")
                seen.add(key)
                pairs.append((x, native))
            for mode, name, variant in trials(n, fresh):
                config, roots = config_for(folder, g, fresh, mode, variant)
                raw = [
                    r
                    for r in read(folder / "raw" / f"{name}.jsonl")
                    if r["config"]["inputs"] == config["inputs"]
                ]
                rows = evaluate(g, cases, raw, config, roots, sample, mode)
                pairs.extend(
                    (r["scramble"], r["solution"])
                    for r in rows
                    if r["solution"] is not None
                )
                summary(f"{n} {sample} {mode}", rows)
                if mode == "full":
                    full = rows
                if mode == "control":
                    summary(
                        f"{n} {sample} joint vs split",
                        [
                            dict(a, normal=b["moves"])
                            for a, b in zip(full, rows, strict=True)
                            if b["moves"] is not None
                        ],
                    )
                data.extend(rows)
        rust_verify(exe, n, pairs)
        total += len(pairs)
    print(total, "word checks", "including Rust" if exe else "Python only")
    return data


def bounds(folder, data, exe):
    # The earlier snapshot already contains alternative endpoints and transfers.
    best: dict[int, dict[str, tuple[int, str, str]]] = defaultdict(dict)

    def offer(n, start, word, label, size):
        if not word or len(word.split()) != int(size):
            raise ValueError(f"invalid candidate from {label}")
        old = best[n].get(start)
        if old is None or int(size) < old[0]:
            best[n][start] = (int(size), label, word)

    for r in tsv(folder / "obtm-cases.tsv"):
        offer(
            int(r["n"]), r["scramble_or_facelets"], r["solution"], "archive", r["upper"]
        )
    for n, file, field in [
        (4, "direct444-refine", "facelets"),
        (5, "refine5", "scramble"),
    ]:
        for r in tsv(folder / f"{file}.tsv"):
            offer(n, r[field], r["word"], file, r["moves"])
    with (folder / "skeleton5-answers.tsv").open() as stream:
        for start, word in csv.reader(stream, delimiter="\t"):
            offer(5, start, word, "skeleton5", len(word.split()))
    for r in data:
        offer(r["size"], r["scramble"], r["native_word"], "native", r["normal"])
        if r["solution"] is not None:
            offer(r["size"], r["scramble"], r["solution"], r["mode"], r["moves"])
    for r in tsv(folder / "palettes6.tsv"):
        if r["solution"]:
            offer(6, r["scramble"], r["solution"], "palette-" + r["mode"], r["moves"])

    rows = []
    for n, count in {4: 128, 5: 128, **COUNTS}.items():
        if len(best[n]) != count + FRESH.get(n, 0):
            raise ValueError("archive size mismatch")
        g = CertificateGeometry(n)
        sites, indices = seam_indices(g), centre_indices(g)
        subset = []
        for i, (x, (hi, label, word)) in enumerate(best[n].items(), 1):
            lo, edge, centre = checked(g, sites, indices, x, word)
            subset.append(
                {
                    "n": n,
                    "case": i,
                    "lower": lo,
                    "upper": hi,
                    "source": label,
                    "edges": ",".join(map(str, edge)),
                    "centres": ",".join(map(str, centre)),
                    "scramble_or_facelets": x,
                    "solution": word,
                }
            )
        if n > 4:
            rust_verify(
                exe, n, [(r["scramble_or_facelets"], r["solution"]) for r in subset]
            )
        print(
            n,
            len(subset),
            "archive",
            mean(r["lower"] for r in subset),
            mean(r["upper"] for r in subset),
            flush=True,
        )
        rows.extend(subset)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = audit(args.folder, args.verify)
    table(args.out / "neural-refine.tsv", data)
    table(args.out / "refine-best.tsv", bounds(args.folder, data, args.verify))


if __name__ == "__main__":
    main()
