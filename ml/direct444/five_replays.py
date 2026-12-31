"""Audit complete joint DPEZ rollouts and pack row-major labels for five_self."""

import argparse
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five
from five_bridge import OPEN, Bridge
from five_stages import IDS, WIDE_Q, WINGS5, E, G, Stage
from n_geometry import Geometry
from n_uniform_report import rust_states
from six_rollouts import LIMITS, after_a

ACTIONS = {"d": OPEN, "p": G, "e": E, "z": list(range(18))}
PAD = 36


def validated(data, seed):
    total, ids, roots, counts = (data[k] for k in ("n", "ids", "roots", "counts"))
    if (
        total.shape != ()
        or total.dtype != np.int64
        or int(total) < 1
        or ids.ndim != 1
        or ids.dtype != np.int64
        or not len(ids)
        or ids[0] < 0
        or ids[-1] >= int(total)
        or (ids[1:] <= ids[:-1]).any()
        or counts.shape != (4,)
        or counts.dtype != np.int64
        or counts[-1] != len(ids)
        or counts[0] > int(total)
        or (counts[1:] > counts[:-1]).any()
    ):
        raise ValueError("invalid joint rollout index or counts")
    if (
        roots.dtype != np.uint8
        or roots.shape != (len(ids), 150)
        or not np.array_equal(after_a(int(total), seed)[ids], roots)
    ):
        raise ValueError("rollout starts differ from after_a")
    parts = {}
    for key, actions in ACTIONS.items():
        seq = data[key]
        # six_rollouts' CLI uses a five-turn outer lookup suffix.
        width = LIMITS[key] + (5 if key == "z" else 0)
        if (
            seq.shape != (len(ids), width)
            or seq.dtype != np.uint8
            or not np.isin(seq, [*actions, PAD]).all()
            or ((seq[:, :-1] == PAD) & (seq[:, 1:] != PAD)).any()
        ):
            raise ValueError(f"{key}: invalid actions or padding")
        parts[key] = seq
    return roots, parts


def wing_parity(x):
    """Read the physical wing permutation independently of the beam state."""
    a, b = WINGS5.T
    perm = IDS[6 * x[:, a] + x[:, b]]
    if not (np.sort(perm, axis=1) == np.arange(24)).all():
        raise ValueError("invalid wing permutation")
    i, j = np.triu_indices(24, 1)
    return (perm[:, i] > perm[:, j]).sum(1) & 1


def quality(total):
    # About 2x weight for six fewer moves, with the median path at unit weight.
    return np.clip(np.exp(0.12 * (np.median(total) - total)), 0.35, 3.0).astype(
        np.float32
    )


def replay(g, x, seq, key, lengths, weights, output):
    """Advance the whole batch, copying each pre-move state in path order."""
    starts = np.cumsum(lengths) - lengths
    if key != "z":
        states = np.empty((lengths.sum(), 150), dtype=np.uint8)
        remaining = np.empty(len(states), dtype=np.int64)
        output[key + "_x"] = states
        output[key + "_t"] = remaining
        output[key + "_y"] = seq[seq != PAD].astype(np.int64)
        output[key + "_w"] = np.repeat(weights, lengths)
    for step, moves in enumerate(seq.T):
        active = np.flatnonzero(moves != PAD)
        if not len(active):
            break
        if key != "z":
            pos = starts[active] + step
            states[pos] = x[active]
            remaining[pos] = lengths[active] - step
        x[active] = np.take_along_axis(x[active], g.perm[moves[active]], 1)


@torch.inference_mode()
def pack(folder, data, seed, verify):
    roots, parts = validated(data, seed)
    cube = Five(Path(folder) / "geometry.json")
    g = Geometry(5)
    if cube.names != g.names or not np.array_equal(cube.perm, g.perm):
        raise ValueError("geometry disagrees with independently generated turns")
    # Phase predicates contain no learned parameters. Rebuild only their tables.
    goals = [Bridge(cube, "d", 16, 1), Stage(cube, "p", 16, 1), Stage(cube, "e", 16, 1)]
    lengths = np.stack([(m != PAD).sum(1) for m in parts.values()], axis=1)
    weights = quality(lengths.sum(1))
    output = {
        "lengths": lengths,
        "ids": data["ids"],
        "counts": data["counts"],
        "n": data["n"],
        "seed": np.array(seed),
    }
    x = roots.copy()
    for j, (key, seq) in enumerate(parts.items()):
        replay(g, x, seq, key, lengths[:, j], weights, output)
        if key == "z":
            if not (x == HOME).all():
                raise ValueError("Z did not restore all 150 stickers")
            break
        signs = wing_parity(x)
        if key == "d":
            turns = np.r_[WIDE_Q, False][seq].sum(1)
            if not np.array_equal(signs, wing_parity(roots) ^ (turns & 1)):
                raise ValueError("wing parity transition mismatch")
        if signs.any():
            raise ValueError(f"{key}: odd wing parity")
        states, parity = torch.from_numpy(x), torch.from_numpy(signs)
        for model in goals[: j + 1]:
            if not model.done(states, parity).all().item():
                raise ValueError(f"{key}: missed {model.key} goal")
    words = np.concatenate(list(parts.values()), axis=1)
    pairs = [(r, g.word(m[m != PAD])) for r, m in zip(roots, words, strict=True)]
    rust_states(Path(verify).resolve(), g, pairs)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=78316805)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--verify", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.rollouts.resolve():
        raise SystemExit("use a separate output archive")
    torch.set_num_threads(3)
    with np.load(args.rollouts, allow_pickle=False) as data:
        output = pack(args.folder, data, args.seed, args.verify)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, **output)
    print(
        "verified",
        len(output["ids"]),
        "/",
        int(output["n"]),
        "counts",
        output["counts"].tolist(),
        "mean DPEZ",
        output["lengths"].sum(1).mean(),
        "examples",
        {key: len(output[key + "_x"]) for key in "dpe"},
        flush=True,
    )


if __name__ == "__main__":
    main()
