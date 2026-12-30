"""Location features for the staged 4x4. Only training needs CUDA."""

import numpy as np
from finish import WINGS

from cuda444.cycles import hash_table, partitions
from cuda444.g2geom import M, maps

N_PAIRS = 276
N_SHAPES = 77
SCALE = 256
COARSE = 64
CUTS = (1, 2, 4, 8, 12, 16, 24, 32, 48)


def shape_index():
    keys = np.array([sum(13 ** (k - 1) for k in g) for g in partitions(12)], np.uint64)
    return hash_table(keys)


def geometry(cube):
    """Quotient unordered pairs of slots by the stabilizer of each centre class."""
    all_centers, frames, _ = maps(cube)
    canon = all_centers.min(1)
    centers, cls = np.unique(canon, return_inverse=True)
    loc = np.zeros(96, np.uint8)
    loc[WINGS.T] = np.arange(24)
    pulls = loc[frames[:, WINGS[:, 0]]]
    assert np.array_equal(pulls, loc[frames[:, WINGS[:, 1]]])
    # Sticker permutations pull from an old location to a new one. The
    # matching holds locations of pieces, so transform with the inverse.
    sites = np.argsort(pulls, 1).astype(np.uint8)
    code = (48 * cls + all_centers.argmin(1)).astype(np.uint32)
    ix = np.zeros((24, 24), np.int64)
    ix[np.triu_indices(24, 1)] = np.arange(N_PAIRS)
    ix += ix.T
    features = np.broadcast_to(ix, (len(centers), 24, 24)).copy()
    for j, permutation in enumerate(sites):
        stable = all_centers[centers, j] == centers
        features[stable] = np.minimum(
            features[stable], ix[permutation[:, None], permutation]
        )
    return centers, code, sites, features


def bits(centers):
    return (((M[centers, :, None] >> np.arange(8)) & 1).reshape(-1, 24)).astype(
        np.float32
    )


def teacher(weights, centers):
    """Recover the logits of the earlier centre/shape network before bucketing."""
    if not np.array_equal(weights["centers"], centers):
        raise ValueError("incompatible centre classes")
    x = np.concatenate((bits(centers), weights["bias"]), axis=1)
    for k in (0, 2, 4):
        x = x @ weights[f"fc.{k}.weight"].T + weights[f"fc.{k}.bias"]
        if k != 4:
            x /= 1 + np.exp(-x)
    return x.reshape(len(centers), 3, N_SHAPES).transpose(1, 0, 2)


def quantize(base, residual, features, gain):
    """Materialize 12 slot lookups and one centre/shape lookup per branch."""
    if not np.isfinite(residual).all() or not np.isfinite(base).all():
        raise ValueError("nonfinite weights")

    def pack(a):
        return np.clip(np.rint(SCALE * a), -32767, 32767).astype(np.int16)

    pair = residual[np.arange(len(features))[:, None, None], features]
    return pack(base + gain * residual[:, None, N_PAIRS:].transpose(1, 0, 2)), pack(
        gain * pair
    )


def scores(tables, centers, matching, shapes, level):
    """NumPy oracle shared by the independent holdout and CUDA preflight."""
    tags = tables["code"][centers]
    cls = tags // 48
    slots = tables["sites"][tags % 48]
    q = np.take_along_axis(slots, matching[:, :24], 1)
    value = tables["bias"][level, cls, shapes].astype(np.int32)
    value += tables["pair"][cls[:, None], q[:, :12], q[:, 12:]].sum(1, dtype=np.int32)
    return value


def thresholds(old, new):
    """Match the old fraction of uniform negatives, using a conservative tie rule."""
    active = np.sort(new[old < COARSE])
    counts = np.bincount(old, minlength=256).cumsum()
    limits = np.full(256, np.iinfo(np.int32).max, np.int32)
    for cut in CUTS:
        wanted = int(counts[cut - 1])
        if wanted == 0:
            continue
        limits[cut] = int(active[-wanted])
        if len(active) > wanted and active[-wanted - 1] == active[-wanted]:
            limits[cut] += 1
    return limits
