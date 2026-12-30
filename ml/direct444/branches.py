"""Timed continuation from a verified first pass. Supports CPU contract tests."""

import math


def order(seed):
    used = set(seed["used"])
    if any(not 0 <= i < 27 for i in used):
        raise ValueError("invalid opening partition")
    return sorted(range(27), key=lambda i: i in used)


def search(engine, state, seed, gate, spatial, seconds, cutoff, through, clock):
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
