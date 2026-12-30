"""Timed continuation from a verified first pass. Supports CPU contract tests."""

import math


def order(seed):
    used = set(seed["used"])
    if any(not 0 <= i < 27 for i in used):
        raise ValueError("invalid opening partition")
    return sorted(range(27), key=lambda i: i in used)


def search(
    engine, state, seed, gate, spatial, seconds, cutoff, through, clock, *, rescue=False
):
    """Measure the new schedule and its location-aware variant on the same budget."""
    start = clock()
    prior = float(seed["seconds"])
    if not math.isfinite(prior) or not 0 <= prior <= seconds:
        raise ValueError("invalid first pass time")
    deadline = start + seconds - prior - 0.095
    gate.reset(spatial)
    best = seed["solution"]
    parts = []
    stats = {"stage": 0.0, "matching": 0.0, "outer": 0.0}
    reductions = [0] * 30
    changes = []
    for part in order(seed):
        t = clock()
        if t > deadline - 0.095:
            break
        groups = engine.stage.joint(state, 15, False, part, 27, True, split=True)
        parts.append(part)
        m = clock()
        entries = engine.twin.collect(
            state,
            groups,
            deadline,
            through=through,
            cutoff=cutoff,
            compact=True,
            selector=gate,
        )
        del groups
        u = clock()
        stats["stage"] += m - t
        stats["matching"] += u - m
        for k, (x, _) in entries.items():
            reductions[k] += len(x)
        # Only the longest reductions can afford to spend an extra outer
        # turn on a 39 when the incumbent still exceeds that length.
        for k in (26, 25, 27, 24, 28, 23, 22, 21, 20, 19):
            if k not in entries or clock() >= deadline:
                continue
            target = 39 if k >= 27 else 38
            bound = min(target, len(best.split()) - 1) if best is not None else target
            if not k <= bound <= k + 19:
                continue
            found = engine.improve(state, {k: entries[k]}, best, bound, deadline)
            if found != best:
                if found is None or len(found.split()) > bound:
                    raise ValueError("lost incumbent")
                best = found
                changes.append([part, k, len(found.split())])
        # A fresh search has no incumbent. If 39 failed, try a bounded
        # sample at 40 until an actual solution is available.
        if rescue and best is None and clock() < deadline:
            for k, n in ((28, 196608), (27, 16384), (26, 1024)):
                if k not in entries:
                    continue
                x, w = entries[k]
                best = engine.improve(
                    state, {k: (x[:n], w[:n])}, None, 40, min(deadline, clock() + 0.045)
                )
                if best is not None:
                    changes.append([part, k, len(best.split())])
                break
        del entries
        stats["outer"] += clock() - u
    return (
        best,
        prior + clock() - start,
        {
            "parts": parts,
            "changes": changes,
            "gates": gate.counts,
            "reductions": reductions,
            **stats,
        },
    )


def fresh(engine, state, gate, spatial, seconds, clock):
    """Use one early sweep, then allow quarter turns at 16 and pairing at 29."""
    from cuda444.late import late_partitions

    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid time budget")
    start = clock()
    deadline = start + seconds - 0.095
    blank = {"solution": None, "used": [], "seconds": 0.0}
    best, early_s, stats = search(
        engine, state, blank, gate, spatial, seconds, 4, 28, clock, rescue=True
    )
    early = best
    late = []
    changes = []
    streamed = 0
    gate.reset(spatial)

    def try_late(k, data, words, end):
        nonlocal best
        target = 38 if best is not None else 39
        limit = min(target, len(best.split()) - 1) if best is not None else target
        if not k <= limit <= k + 19 or clock() >= end:
            return
        found = engine.improve(state, {k: (data, words)}, best, limit, end)
        if found != best:
            if found is None or len(found.split()) > limit:
                raise ValueError("lost incumbent")
            best = found
            changes.append([late[-1], k, len(found.split())])

    def scan_long(x, paths, end):
        nonlocal streamed
        streamed += len(x)
        try_late(29, x, paths, end)

    for part in late_partitions(0, 1):
        if clock() >= deadline - 0.105:
            break
        late.append(part)
        groups = engine.stage.joint(state, 16, False, part, 567, True, split=True)
        entries = engine.twin.collect(
            state,
            groups,
            deadline,
            through=29,
            cutoff=2,
            compact=True,
            selector=gate,
            scan_long=scan_long,
        )
        del groups
        for k in (27, 26, 28, 25, 24, 23, 22, 21, 20, 19):
            if k in entries:
                try_late(k, *entries[k], deadline)
        del entries
    return (
        best,
        clock() - start,
        {
            "early_word": early,
            "early_seconds": early_s,
            "early": stats,
            "parts": late,
            "changes": changes,
            "streamed": streamed,
            "gates": gate.counts,
        },
    )
