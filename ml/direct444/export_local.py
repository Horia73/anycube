"""Compile the trained outer-turn network into the native solver's inference format."""

import argparse
from pathlib import Path

import numpy as np
from cube import SOLVED
from finish import CORNERS, WINGS

WIDTH = 768
BLOCKS = 5
MAGIC = b"ACOUT01\0"


def compile_model(weights):
    """Fold evaluation-mode batch norms and the fixed colours of the centres."""

    def dense(name, bn):
        w = weights[name + ".weight"].astype(np.float64)
        scale = weights[bn + ".weight"] / np.sqrt(
            weights[bn + ".running_var"].astype(np.float64) + 1e-5
        )
        b = weights[bn + ".bias"] - scale * weights[bn + ".running_mean"]
        return w * scale[:, None], b

    if (
        int(weights["width"]) != WIDTH
        or int(weights["blocks"]) != BLOCKS
        or weights.get("relations", False)
        or weights.get("centre_frame", False)
    ):
        raise ValueError("expected the 768 x 5 outer model with sticker features")
    w, bias = dense("body.0", "body.1")
    if w.shape != (WIDTH, 576):
        raise ValueError("wrong input size")
    # The input is one-hot. For each of 20 pieces, look up all its stickers'
    # contributions at once. The second wing of each dedge has reversed colours.
    vectors = w.T.reshape(96, 6, WIDTH)
    centre = np.setdiff1d(np.arange(96), np.r_[CORNERS.ravel(), WINGS.ravel()])
    yield bias + vectors[centre, SOLVED[centre]].sum(0)
    corners = np.vstack([np.roll(SOLVED[CORNERS], k, axis=1) for k in range(3)])
    edges = SOLVED[WINGS]
    for sites in CORNERS:
        yield vectors[sites, corners].sum(1)
    for i in range(12):
        yield (vectors[WINGS[i], edges] + vectors[WINGS[i + 12], edges[:, ::-1]]).sum(1)
    for i in range(BLOCKS):
        prefix = f"body.{i + 3}.layers."
        for k in (0, 3):
            w, b = dense(prefix + str(k), prefix + str(k + 1))
            yield w.T
            yield b
    # Value and the 18 legal outer turns. Drop the nine unused logits.
    yield weights["head.weight"][:19].T
    yield weights["head.bias"][:19]


def export(source, output):
    with np.load(source, allow_pickle=False) as weights:
        parts = [np.ascontiguousarray(v, dtype="<f4") for v in compile_model(weights)]
    if not all(np.isfinite(v).all() for v in parts):
        raise ValueError("nonfinite model")
    output.write_bytes(MAGIC + b"".join(v.tobytes() for v in parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
