"""Recover supervised phase paths from full verified solutions, without scramble history."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from five_bridge import OPEN
from five_stages import E, G
from n_geometry import Geometry
from n_model import ACTIONS
from n_uniform_report import rust_states


def cuts(g, moves):
    """Read backwards through nested move sets in each of six axis frames."""
    # Same-axis layer widths are preserved by spatial rotations.
    _, choices = np.unique(g.colors[:, :3] % 3, axis=0, return_index=True)
    colors = g.colors[choices].argsort(1)
    words = 18 * (moves // 18) + 3 * colors[:, moves // 3 % 6] + moves % 3

    def before(letters, stop):
        pos = np.arange(1, 1 + len(moves))
        return np.where((pos <= stop[:, None]) & ~np.isin(words, letters), pos, 0).max(
            1, initial=0
        )

    end = np.full(len(choices), len(moves))
    if g.n == 5:
        z = before(range(18), end)
        e = before(E, z)
        p = before(G, e)
        d = before(OPEN, p)
        offsets = np.stack((d, p, e, z), 1)
    else:
        z = before(range(36), end)
        t = before(ACTIONS["q"], z)
        u = before(ACTIONS["u"], t)
        offsets = np.stack((u, t, z), 1)
    # Prefer the frame that permits earlier exact transitions.
    pick = offsets.sum(1).argmin()
    return int(choices[pick]), words[pick], offsets[pick]


def extract(g, root, word):
    g.verify(root, word)
    moves = np.array([g.names.index(tok) for tok in word.split()], dtype=np.int64)
    f, seq, offsets = cuts(g, moves)
    # An even cube may be solved with the colours rotated. Normalize globally.
    palette = g.apply(word, root)[:: g.n**2].argsort()
    x = g.colors[f].argsort()[palette[root[g.frames[f]]]].astype(np.uint8)
    states = np.empty((len(seq), len(x)), np.uint8)
    for i, m in enumerate(seq):
        states[i] = x
        x = x[g.perm[m]]
    if not np.array_equal(x, g.home):
        raise ValueError("orientation error")
    return f, offsets, states, seq


def history(g, filename):
    with filename.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            if int(r["size"]) != g.n or not r["word"]:
                continue
            if r["mode"] not in (
                ("base", "waves")
                if g.n == 5
                else (
                    "axes-sym",
                    "joint-sym",
                    "axes",
                    "both",
                    "first-sym",
                    "waves",
                    "waves-deep",
                    "first-deep",
                )
            ):
                continue
            x = np.array(["URFDLB".index(c) for c in r["facelets"]], np.uint8)
            yield x, r["word"]


def source(g, root_file, logs):
    roots = np.load(root_file, allow_pickle=False)
    if roots.dtype != np.uint8 or roots.shape != (len(roots), len(g.home)):
        raise ValueError("invalid input array")
    digest = hashlib.sha256(root_file.read_bytes()).hexdigest()
    for path in logs:
        lines = path.read_text().splitlines()
        if len(lines) != len(roots):
            raise ValueError("incomplete logs")
        for i, s in enumerate(lines):
            r = json.loads(s)
            x = roots[i]
            if r["config"]["size"] != g.n or r["config"]["sha"] != digest:
                raise ValueError("wrong input group")
            if r["case"] != i or r["id"] != hashlib.sha256(x.tobytes()).hexdigest():
                raise ValueError("source mismatch")
            if r["word"] is not None:
                if r.get("failed") or r["moves"] != len(r["word"].split()):
                    raise ValueError("bad length")
                yield x, r["word"]


def winners(g, items):
    candidates: dict[bytes, set[str]] = defaultdict(set)
    for x, word in items:
        g.verify(x, word)
        candidates[x.tobytes()].add(word)
    for key, words in candidates.items():
        rank = sorted(words, key=lambda s: (len(s.split()), s))
        best = len(rank[0].split())
        for s in rank[:2]:
            if len(s.split()) != best:
                break
            gap = max(len(other.split()) for other in rank) - best
            yield np.frombuffer(key, dtype=np.uint8), s, gap


def samples(g, items, exe=None):
    rows = list(winners(g, items))
    if not rows:
        raise ValueError("no solutions")
    if exe:
        rust_states(exe, g, [(x, w) for x, w, _ in rows])
    blocks = defaultdict(list)
    lengths = np.array([len(w.split()) for _, w, _ in rows])
    weights = np.clip(
        np.exp((np.median(lengths) - lengths) * 0.12)
        * np.array([1 + 0.1 * min(4, gap) for _, _, gap in rows]),
        0.40,
        3.0,
    )
    for j, (x, word, _) in enumerate(rows):
        frame, offsets, states, seq = extract(g, x, word)
        for k, a, b in zip(
            "dpe" if g.n == 5 else "ut", offsets[:-1], offsets[1:], strict=True
        ):
            blocks[k + "_x"].append(states[a:b])
            blocks[k + "_y"].append(seq[a:b])
            blocks[k + "_t"].append(np.arange(b - a, 0, -1, dtype=np.int64))
            blocks[k + "_w"].append(np.full(b - a, weights[j], np.float32))
        blocks["frames"].append(frame)
        blocks["cuts"].append(offsets)
    data = {name: np.concatenate(arr) for name, arr in blocks.items() if "_" in name}
    data.update(
        roots=np.stack([x for x, _, _ in rows]),
        words=np.array([s for _, s, _ in rows]),
        frames=np.array(blocks["frames"]),
        cuts=np.stack(blocks["cuts"]),
    )
    print(
        "full",
        g.n,
        len(rows),
        "roots",
        len(np.unique(data["roots"], axis=0)),
        "avg",
        lengths.mean(),
        "cuts",
        data["cuts"].mean(0),
        "steps",
        {k: len(v) for k, v in data.items() if k.endswith("_x")},
        flush=True,
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(5, 6), required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    g = Geometry(args.size)
    items = list(source(g, args.inputs, args.logs))
    if args.history:
        items.extend(history(g, args.history))
    np.savez_compressed(args.out, **samples(g, items, args.verify))


if __name__ == "__main__":
    main()
