"""Pack full-precision weights and optional relation tables for the Rust worker."""

import argparse
import json
from pathlib import Path

import numpy as np


def relations(geometry):
    # Reproduce learn.Relations' ordering, including np.unique's piece order.
    raw = np.array(geometry["moves"])
    frames = np.array(geometry["frames"])
    membership = raw[::3].T != np.arange(96)[:, None]
    _, labels = np.unique(membership, axis=0, return_inverse=True)
    pieces = [np.flatnonzero(labels == i) for i in np.unique(labels)]
    if sorted(map(len, pieces)) != [1] * 24 + [2] * 24 + [3] * 8:
        raise ValueError("unexpected 4x4 geometry")
    sites = np.stack([piece[:2] for piece in pieces if len(piece) > 1])
    colors = frames[:, sites] // 16
    codes = 6 * colors[:, :, 0] + colors[:, :, 1]
    lut = np.full((32, 36), 24, dtype=np.uint8)
    lut[np.arange(32), codes] = np.arange(24)[:, None]
    if not ((lut != 24).sum(1) == 24).all():
        raise ValueError("invalid rotations")
    return sites.astype(np.uint8).tobytes() + lut.tobytes()


def export(source, output, geometry):
    if source.resolve() == output.resolve():
        raise ValueError("choose a separate destination")
    with np.load(source, allow_pickle=False) as p:
        width, blocks = int(p["width"]), int(p["blocks"])
        rel = bool(p.get("relations", False))
        if bool(p.get("centre_frame", False)) or (width, blocks, rel) not in (
            (768, 5, False),
            (2048, 6, True),
            (4096, 6, True),
        ):
            raise ValueError("expected an outer, wide, varied or scale checkpoint")
        if rel and not geometry:
            raise ValueError("full-cube checkpoints need --geometry")
        features = 1792 if rel else 576
        data = relations(json.loads(geometry.read_text())) if rel else b""
        with output.open("wb") as stream:
            stream.write(b"CUBE444\x01")
            np.array([width, blocks, features], dtype="<u4").tofile(stream)
            stream.write(data)

            def emit(name, shape, transpose=False):
                w = p[name]
                if (
                    w.dtype != np.float32
                    or w.shape != shape
                    or not np.isfinite(w).all()
                ):
                    raise ValueError(f"invalid parameter {name}")
                np.asarray(w.T if transpose else w, dtype="<f4").tofile(stream)

            # Preserve the weights and statistics. The inference worker folds
            # batch normalization when it loads the model. All 28 outputs stay.
            def layer(base, index, inputs):
                emit(base + str(index) + ".weight", (width, inputs), True)
                for key in ("weight", "bias", "running_mean", "running_var"):
                    emit(base + str(index + 1) + "." + key, (width,))

            layer("body.", 0, features)
            for block in range(blocks):
                for i in (0, 3):
                    layer(f"body.{block + 3}.layers.", i, width)
            emit("head.weight", (28, width), True)
            emit("head.bias", (28,))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.out, args.geometry)
