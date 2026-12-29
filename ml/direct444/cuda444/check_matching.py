"""Cross-check each level of the matching index against the full sticker model."""

import sys

import numpy as np
from cube import ALLOWED, INVERSE
from finish import WINGS

from cuda444.late import extended_partitions
from cuda444.radius import SITES
from cuda444.stage import CT, decode
from cuda444.twin import G2, gpu


def test(engine):
    c = engine.cube
    r = engine.twin
    rng = np.random.default_rng(42)
    if engine.ranked:
        from cuda444.cycles import partitions
        from cuda444.stage import U

        # Construct every possible alternating cycle shape. Randomly
        # relabel the locations to cross-check the GPU walk and rank.
        reps = []
        for g in partitions(12):
            i = 0
            x = rng.permutation(12)
            y = x.copy()
            for length in g:
                y[i : i + length] = np.roll(x[i : i + length], 1)
                i += length
            reps.append(np.r_[x, 12 + y, np.zeros(8)])
        centers = rng.integers(85750, size=len(reps))
        ctx = (gpu(reps), gpu(centers, U))
        for level in range(3):
            selected, rows = r.select(ctx, level, 125)
            scores = r.ranks[level].get()[
                77 * r.model[0].get()[centers] + np.arange(77)
            ]
            np.testing.assert_array_equal(
                np.sort(rows.get()), np.flatnonzero(scores < 125)
            )
            np.testing.assert_array_equal(selected[0].get(), ctx[0].get()[rows.get()])

    for k in range(8, 14):
        for _ in range(120):
            seq = rng.choice(G2, k)
            seq[-1] = rng.choice(G2[-3:])
            for i in reversed(range(k - 1)):
                seq[i] = rng.choice(G2[ALLOWED[G2, seq[i + 1]]])
            state = c.apply(" ".join(c.names[v] for v in INVERSE[seq[::-1]]))
            rows, words = r.test(r.prep(gpu(state[None])), max(0, k - 11))
            assert len(rows) and rows[0].item() == 0
            for v in words[0].get():
                if v < 36:
                    state = state[c.raw[v]]
            assert np.all(np.ptp(state.reshape(6, 16)[:, [5, 6, 9, 10]], axis=1) == 0)
            np.testing.assert_array_equal(state[WINGS[:12]], state[WINGS[12:, ::-1]])
    state = c.apply(" ".join(c.names[i] for i in rng.integers(27, size=100)))
    groups = engine.stage.joint(state, 15, False, 1, 27, True, split=True)
    if engine.ranked:
        # The next stage call reuses the device hit buffer.
        groups[15] = groups[15][:8000000].copy()
        late = engine.stage.joint(state, 16, False, 11, 567, True, split=True)
        a = decode(late[16][:2000].get(), 16)
        assert len(a) and np.all(a[:, -1] >= 18) and np.all(a[:, -1] % 3 != 1)
        assert np.all(a[:, -1] // 3 % 3 != a[:, -2] // 3 % 3)
        assert np.all(ALLOWED[a[:, :-1], a[:, 1:]])
        y = np.broadcast_to(state, (len(a), 96)).copy()
        for m in a.T:
            y = np.take_along_axis(y, c.raw[m], axis=1)
        assert np.all(np.ptp((y[:, CT] % 3).reshape(-1, 3, 8), axis=2) == 0)
        sample = late[16][:500001]
        _, _, ref = r.roots(state, sample, 16)
        actual = r.compact16(state, sample)
        for v, w in zip(ref, actual):
            np.testing.assert_array_equal(
                v.reshape(len(v), -1)[:, :24].get(), w.reshape(len(w), -1)[:, :24].get()
            )
        # A constructed position with a late quarter at 25, followed by
        # six to ten pairing moves and the remaining outer turns. Exercise the same
        # compact screening and reconstruction used by the timed search.
        lead, _ = next(extended_partitions(0, 1, 25))
        labels = " ".join(c.names[m] for m in (*lead, *a[0]))
        for tail in (
            "U R2 F Uw2 B2 Fw2 U D2 F L2 R F2 U",
            "U R2 F Uw2 L2 Fw2 U D2 F L2 R F2 U",
            "U R2 F Uw2 L2 Fw2 B Rw2 F L2 R F2 U",
            "D2 F B2 Uw2 B Fw2 U F2 D Rw2 L B U",
        ):
            known = labels + " " + tail
            turns = [c.names.index(m) for m in known.split()]
            synthetic = c.apply(" ".join(c.names[m] for m in INVERSE[turns[::-1]]))
            c.verify(synthetic, known)
            start = c.apply(" ".join(c.names[m] for m in lead), synthetic)
            candidates = r.collect(start, {16: sample[:1]}, cutoff=10, compact=True)
            suffix = engine.improve(start, candidates, None, 29, float("inf"))
            assert suffix and len(suffix.split()) <= 29
            c.verify(synthetic, " ".join(c.names[m] for m in lead) + " " + suffix)
        groups.update(late)
    for d, p in groups.items():
        assert len(p)
        long_paths = []

        def store_sample(x, w, deadline, samples=long_paths):
            if not samples:
                samples.append((x[:1024].copy(), w[:1024].copy()))

        u = r.collect(
            state,
            {d: p[:8000000]},
            through=28 if d == 16 else 29 if engine.ranked else 27,
            scan_long=store_sample,
            cutoff=32 if engine.ranked else 256,
        )
        assert u
        if engine.ranked and d == 14:
            r.stream14(state, p[:1000000], float("inf"), store_sample)
            assert long_paths
            u[29] = long_paths[0]
        if engine.ranked and d == 15:
            assert long_paths
            u[29] = long_paths[0]
        if engine.ranked and d == 16:
            long_paths.clear()
            rest = r.collect(
                state,
                {16: p[:8000000]},
                first=3,
                through=30,
                cutoff=1,
                compact=True,
                scan_long=store_sample,
            )
            assert not rest and long_paths
            u[30] = long_paths[0]
        for k, (x, w) in u.items():
            assert w.shape == (len(x), k)
            idx = rng.integers(len(w), size=min(1000, len(w)))
            y = np.broadcast_to(state, (len(idx), 96)).copy()
            for move in w[idx].get().T:
                y = np.take_along_axis(y, c.raw[move], axis=1)
            assert np.all(
                np.ptp(y.reshape(-1, 6, 16)[:, :, [5, 6, 9, 10]], axis=2) == 0
            )
            fixed = y[:, 5::16].argsort(1)[np.arange(len(y))[:, None], y]
            np.testing.assert_array_equal(fixed[:, SITES], x[idx].get())
            np.testing.assert_array_equal(
                fixed[:, WINGS[:12]], fixed[:, WINGS[12:, ::-1]]
            )
    print("Matching checks passed", file=sys.stderr, flush=True)
