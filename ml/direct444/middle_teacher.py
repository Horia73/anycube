"""Shortest labels after the final wide quarter turn of a verified solution."""

import csv
from pathlib import Path

import numpy as np
from cube import ALLOWED, SOLVED, Cube
from cuda444.g2geom import CT, G2
from finish import CORNERS, WINGS

B = np.uint8
U = np.uint32


def actions(cube, words):
    paths = [[cube.names.index(token) for token in word.split()] for word in words]
    seq = np.full((len(words), max(map(len, paths))), 36, B)
    for i, path in enumerate(paths):
        seq[i, : len(path)] = path
    return seq


def replay(cube, roots, paths):
    tab = np.vstack([cube.raw, np.arange(96)])
    x = roots
    for m in paths.T:
        x = np.take_along_axis(x, tab[m], axis=1)
    return x


def parity(p):
    result = np.zeros(len(p), B)
    for i in range(p.shape[1] - 1):
        result ^= (p[:, i + 1 :] < p[:, i, None]).sum(1).astype(B) & 1
    return result


def wing_ids(states):
    wings = states[:, WINGS]
    pairs = SOLVED[WINGS]
    label = np.full(36, 255, B)
    label[6 * pairs[:, 0] + pairs[:, 1]] = np.arange(24)
    return label[6 * wings[:, :, 0] + wings[:, :, 1]]


def reduced(cube, states):
    """Check all centres, paired wings and ordinary 3x3 reachability."""
    cols = states[:, CT[::4]]
    possible = (cols[:, None] == cube.colors[None, :, [0, 3, 2, 5, 1, 4]]).all(2)
    ok = possible.any(1) & (states[:, CT].reshape(-1, 6, 4) == cols[:, :, None]).all(
        (1, 2)
    )
    palette = np.argsort(cube.colors, axis=1).astype(B)[possible.argmax(1)]
    y = np.take_along_axis(palette, states, axis=1)
    ep = wing_ids(y)
    ok &= ((ep[:, :12] + 12) % 24 == ep[:, 12:]).all(1)
    ok &= (ep[:, :12] // 12).sum(1) % 2 == 0
    points = y[:, CORNERS]
    twist = (points % 3 == 0).argmax(2)
    lookup = np.full(36, 255, B)
    lookup[6 * SOLVED[CORNERS[:, 1]] + SOLVED[CORNERS[:, 2]]] = np.arange(8)
    i = np.arange(len(y))[:, None]
    j = np.arange(8)
    perm = lookup[6 * points[i, j, (twist + 1) % 3] + points[i, j, (twist + 2) % 3]]
    ok &= (np.sort(perm, axis=1) == np.arange(8)).all(1) & (twist.sum(1) % 3 == 0)
    ok &= parity(perm) == parity(ep[:, :12] % 12)
    return ok


def coordinates(cube, states):
    """Twelve ordered wing pairs, then one bit per centre. The frame is fixed per root."""
    colours = (states[:, CT] % 3).reshape(-1, 3, 8)
    if not (colours == colours[:, :, :1]).all():
        raise ValueError("centres are not staged")
    rows = (cube.colors[None, :, [0, 2, 1]] % 3 == colours[:, None, :, 0]).all(2)
    if not rows.any(1).all():
        raise ValueError("invalid centre axes")
    palette = cube.colors.argsort(1)[rows.argmax(1)]
    positive = np.take_along_axis(palette, states[:, CT], axis=1) < 3
    if not (positive.reshape(-1, 3, 8).sum(2) == 4).all():
        raise ValueError("incorrect number of centres")
    mask = positive.astype(U) @ (U(1) << np.arange(24, dtype=U))
    ep = wing_ids(states)
    if not (np.sort(ep, axis=1) == np.arange(24)).all():
        raise ValueError("invalid wings")
    return ep.argsort(1).astype(B), mask


def transformations(cube, depth):
    """All canonical G2 words through depth four, with their sticker actions."""
    if not 0 <= depth <= 4:
        raise ValueError("unsupported depth")
    moves = [np.full((1, depth), 27, B)]
    for k in range(depth):
        p, m = np.where(ALLOWED[moves[-1][:, k - 1, None], G2])
        layer = moves[-1][p]
        layer[:, k] = G2[m]
        moves.append(layer)
    words = np.vstack(moves)
    start = np.r_[0, np.cumsum(list(map(len, moves)))]
    c = np.zeros(96, B)
    c[CT] = np.arange(24)
    w = np.zeros(96, B)
    w[WINGS.T] = np.arange(24)
    ct = c[cube.raw[:27, CT]]
    wp = w[cube.raw[:27, WINGS[:, 0]]]
    assert (wp == w[cube.raw[:27, WINGS[:, 1]]]).all()
    pairs = []
    for tab in (ct, wp):
        t = np.vstack([tab, np.arange(24, dtype=B)])
        x = np.tile(t[-1], (len(words), 1))
        for m in words.T:
            x = np.take_along_axis(x, t[m], axis=1)
        pairs.append(x)
    return words, start, np.column_stack(pairs)


def load(cube: Cube, source: Path):
    with source.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise ValueError("empty source")
    if "root" in rows[0]:
        # A published label TSV also suffices to repeat the search. Use
        # only its verified paths as upper bounds, ignoring optimal/lower.
        roots = np.stack(
            [np.asarray(["URFDLB".index(v) for v in x["root"]], B) for x in rows]
        )
        words = [r["word"] for r in rows]
        coordinates(cube, roots)
        verify(cube, roots, words)
        upper = [[cube.names.index(token) for token in word.split()] for word in words]
        return roots, np.asarray([int(r["q"]) for r in rows]), upper
    starts = np.stack(
        [np.asarray(["URFDLB".index(v) for v in x["facelets"]], B) for x in rows]
    )
    paths = actions(cube, [r["single_word"] for r in rows])
    ps = np.arange(1, paths.shape[1] + 1)
    wide = (paths >= 18) & (paths < 36)
    q = np.max(ps * (wide & (paths % 3 != 1)), axis=1)
    end = np.max(ps * wide, axis=1)
    if not np.array_equal((paths < 36).sum(1), [int(r["single"]) for r in rows]):
        raise ValueError("incorrect source lengths")
    result = replay(cube, starts, paths)
    if not (np.ptp(result.reshape(-1, 6, 16), axis=2) == 0).all():
        raise ValueError("unsolved input path")
    middles = replay(cube, starts, np.where(ps <= q[:, None], paths, 36))
    after = replay(cube, starts, np.where(ps <= end[:, None], paths, 36))
    if not reduced(cube, after).all():
        raise ValueError("bad reduction")
    coordinates(cube, middles)
    answers = [p[u:v].tolist() for p, u, v in zip(paths, q, end)]
    return middles, q, answers


def verify(cube, roots, paths):
    words = actions(cube, paths)
    if ((words >= 18) & (words < 36) & (words % 3 != 1)).any():
        raise ValueError("wide quarter within the middle")
    if not reduced(cube, replay(cube, roots, words)).all():
        raise ValueError("failed reduction replay")
