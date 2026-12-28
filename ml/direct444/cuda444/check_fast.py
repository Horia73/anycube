"""GPU integration checks for longer reductions and outer turns."""

import sys

import cupy as cp
import numpy as np
from cube import ALLOWED, SOLVED
from finish import WINGS

from cuda444.radius import SITES
from cuda444.stage import CT, decode, edges


def test(engine):
    c = engine.cube
    r = engine.r
    rng = np.random.default_rng(78124)
    for d in range(6):
        for _ in range(6):
            last = 27
            x = SOLVED[SITES]
            for _ in range(d + 9):
                last = int(rng.choice(np.flatnonzero(ALLOWED[last, :18])))
                x = x[r.move[last]]
            matches, _ = r.scan(cp.asarray(x[None]), d)
            assert matches and min(len(p) for j, p in matches) <= d + 9
            for m in matches[0][1]:
                x = x[r.move[m]]
            np.testing.assert_array_equal(x, SOLVED[SITES])
    state = c.apply(" ".join(c.names[i] for i in rng.integers(27, size=100)))
    a = engine.stage.joint(state, 15, False, 1, 27, True, 7)
    a.update(engine.stage.joint(state, 16, False, 11, 567, True))
    assert len(a[15]) and len(a[16])
    for k, v in a.items():
        if not len(v):
            continue
        rows = v[:1000].get()
        y = engine.red.replay(state, decode(rows, k)).get()
        assert np.all(np.ptp((y[:, CT] % 3).reshape(-1, 3, 8), axis=2) == 0)
        sides = (engine.stage.lows.get()[rows[:, 3], None] >> np.arange(24)) & 1
        ordered = np.take_along_axis(sides, edges(y).argsort(1), axis=1)
        assert np.all(ordered[:, :12] != ordered[:, 12:])
        assert np.all(ordered[:, 12:].sum(1) % 2 == 0)
    u = engine.red.collect_gpu(state, a, 27)
    assert u
    for k, (x, w) in u.items():
        idx = rng.integers(len(w), size=min(1000, len(w)))
        vals = engine.red.replay(state, w[idx].get()).get()
        assert np.all(np.ptp(vals.reshape(-1, 6, 16)[:, :, [5, 6, 9, 10]], axis=2) == 0)
        fixed = vals[:, 5::16].argsort(1)[np.arange(len(vals))[:, None], vals]
        np.testing.assert_array_equal(fixed[:, SITES], x[idx].get())
        np.testing.assert_array_equal(fixed[:, WINGS[:12]], fixed[:, WINGS[12:, ::-1]])
    # Cross-check the two suffix indices at equal total prefix lengths.
    engine.red.extra = False
    try:
        old = engine.red.collect_gpu(state, a, 25)
    finally:
        engine.red.extra = True
    assert old
    for k, (x, _) in old.items():
        known = {z.tobytes() for z in u[k][0].get()}
        assert all(z.tobytes() in known for z in x.get())
    print("GPU checks passed", file=sys.stderr, flush=True)
