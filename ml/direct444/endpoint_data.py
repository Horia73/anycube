"""Build the cost-to-go training set from reduced 5x5x5 candidates."""

import argparse
import csv
import hashlib
import io
import subprocess
from pathlib import Path

import numpy as np
import torch
from cube import Cube
from hybrid555 import decode_pool, score
from learn import Net
from opening_data import facelets


def orbit_keys(cube, states):
    """Key a reduced endpoint by simultaneous rotations of positions and colours."""
    if states.dtype != np.uint8 or states.shape != (len(states), 96):
        raise ValueError("invalid projection array")
    best = states.copy()
    for f, colours in zip(cube.frames, cube.colors, strict=True):
        held = colours.argsort().astype(np.uint8)[states[:, f]]
        different = held != best
        i = np.arange(len(states))
        j = different.argmax(axis=1)
        left = held[i, j] < best[i, j]
        best[left] = held[left]
    return best.view("V96").ravel()


def extract(cube, states, source, check=True):
    """Read fixed-size feature bytes, followed by one ASCII suffix per endpoint."""
    features = np.empty((len(states), 6, 8, 6), dtype=np.uint8)
    words = []
    for i, x in enumerate(states):
        data = source.read(288)
        end = source.readline()
        if len(data) != 288 or not end.endswith(b"\n"):
            raise ValueError("truncated teacher record")
        features[i] = np.frombuffer(data, dtype=np.uint8).reshape(6, 8, 6)
        word = end[:-1].decode("ascii")
        if check:
            if any(cube.names.index(t) >= 18 for t in word.split()):
                raise ValueError("expected an outer-turn suffix")
            cube.verify(x, word)
        elif word:
            raise ValueError("unexpected solution during inference")
        words.append(word)
    if source.read(1) or np.any(features[:, :, 0, 0] > 20):
        raise ValueError("corrupt probe output")
    return features, words


def measure(cube, faces, binary, mode):
    if mode not in ("quick", "probe", "deep"):
        raise ValueError("invalid depth")
    x = np.stack([facelets(s) for s in faces])
    data = ("\n".join(faces) + "\n").encode("ascii")
    r = subprocess.run([binary, mode], input=data, stdout=subprocess.PIPE, check=True)
    return extract(cube, x, io.BytesIO(r.stdout), mode != "probe")


def frozen(cube, net, faces):
    return np.concatenate(
        [score(net, cube, faces[i : i + 1024]) for i in range(0, len(faces), 1024)]
    )


def membership(folder):
    split: dict[str, int] = {}
    counts = []
    roots: list[str] = []
    for name in ("candidates.tsv", "candidates-wide.tsv"):
        with (folder / name).open() as f:
            found = []
            for case, scramble, _, rows in decode_pool(f):
                found.append(scramble)
                for x, _, _ in rows:
                    if x in split and split[x] != case:
                        raise ValueError("shared endpoint across roots")
                    split[x] = case
            counts.append(len(found))
            if roots and found != roots:
                raise ValueError("root order mismatch")
            roots = found
    if counts != [64, 64] or len(set(roots)) != 64:
        raise ValueError("need both 64-root pools")
    return split


def build(args):
    torch.set_num_threads(2)
    folder = args.folder
    cube = Cube(folder / "geometry.json")
    rows = list(
        csv.reader(
            (folder / "domino-labels.tsv").read_text().splitlines()[1:], delimiter="\t"
        )
    )
    faces = [r[0] for r in rows]
    if faces != args.faces.read_text().splitlines() or len(set(faces)) != len(faces):
        raise ValueError("wrong teacher input order")
    split = membership(folder)
    if set(faces) != split.keys():
        raise ValueError("incomplete projections")
    groups = np.array([split[x] for x in faces])
    mask = groups <= 48
    states = np.stack([facelets(x) for x in faces])
    with args.teacher.open("rb") as f:
        probes, words = extract(cube, states, f)
    if not np.array_equal(
        probes[:, : 3 * 2 : 2, 0, 0].min(axis=1), [int(r[1]) for r in rows]
    ):
        raise ValueError("domino distance does not match input")
    keys = orbit_keys(cube, states)
    if np.intersect1d(keys[mask], keys[~mask]).size:
        raise ValueError("train/test rotation overlap")
    y = np.array([len(w.split()) for w in words], dtype=np.int64)
    estimates = frozen(cube, Net.load(folder / "weights.npz", "cpu", cube), faces)
    np.savez_compressed(
        args.out / "train.npz",
        profile=probes[mask],
        frozen=estimates[mask],
        target=y[mask],
    )
    np.savez_compressed(
        args.out / "bank.npz",
        profile=probes,
        frozen=estimates,
        states=states,
        group=groups,
        word=words,
        keys=keys,
    )
    print(
        "training rows",
        mask.sum(),
        "test rows",
        (~mask).sum(),
        "mean train cost",
        y[mask].mean(),
    )
    print(
        "train SHA256",
        hashlib.sha256((args.out / "train.npz").read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "faces", "teacher", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
