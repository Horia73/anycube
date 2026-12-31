"""Price a matching exit using the following physical band or row.

The active compact search can discard stickers that the next match needs.
Keep its beam fixed but ask for more completed paths, project their actual
effects, and use the next policy to choose a diverse pool at the old limit.
Install after nx_match.install and any nx_axes pairing, then apply the
width-lifting hook from nx_bands.
"""

from functools import lru_cache

import numpy as np
import torch
from n_band import bands
from n_generic import layers
from n_geometry import Geometry
from n_model import layout
from nx_bands import alternatives, replay
from nx_match import Matching


def following(n, key, which):
    """The next fixed subgoal, or None at the end of row matching."""
    if key not in ("8", "9", "q"):
        return None
    a = which[1]
    if key == "q":
        a += 1
        b = n // 2 - 1
        if b < a + 2:
            return None
        next_layers = layers(n, a, a + 1, b, middle=n % 2 == 1)
        return str(len(next_layers)), next_layers
    b = which[3]
    if b == a + 2:
        return "q", layers(n, a, a + 1, middle=True)
    return "9", layers(n, a, a + 1, b - 1, middle=True)


def distinct(keys):
    """Positions of the first occurrence of each key, in input order."""
    ordered, at = keys.sort(stable=True)
    take = torch.ones_like(at, dtype=torch.bool)
    take[1:] = ordered[1:] != ordered[:-1]
    return at[take].sort().values


@lru_cache(maxsize=8)
def active_hash(size, device):
    g = Geometry(size)
    if size == 7:
        _, strip, near = layout(g)
        cells = np.unique(np.r_[strip.ravel(), near])
    else:
        cells = bands(g).ravel()
    weights = np.random.default_rng(90731).integers(
        1, 2**61, size=len(cells), dtype=np.int64
    )
    return torch.tensor(cells, device=device), torch.tensor(weights, device=device)


def predict(engine, key, projected, children, stats):
    """Estimate the next cost, including a short lookahead on legal turns."""
    size = 7 if key == "q" else int(key)
    compact = isinstance(engine, Matching)
    if compact:
        engine = engine.search
    model = engine.models[key]
    idx = engine.idx
    actions = torch.tensor(engine.actions[key], device=projected.device)
    estimates, hashes = [], []
    for x in projected.split(8192):
        if compact:
            x = x.index_select(1, idx.sites)
            hashes.append(idx.hash(x))
        else:
            cells, weight = active_hash(size, x.device)
            hashes.append((x.index_select(1, cells) * weight).sum(1))
        signs = torch.zeros(len(x), dtype=torch.long, device=x.device)
        value, logits = model(x, signs)
        if children:
            slot = logits.index_select(1, actions).topk(children, 1).indices
            moves = actions[slot].flatten()
            y = x.repeat_interleave(children, 0).gather(1, idx.moves[moves])
            labels = signs.repeat_interleave(children)
            after, _ = model(y, labels)
            after = after.masked_fill(model.done(y, labels), 0.0)
            value = 0.35 * value + 0.65 * (1 + after.view(len(x), children).amin(1))
        estimates.append(value.masked_fill(model.done(x, signs), 0.0))
    stats["evals"] += (1 + children) * len(projected)
    return torch.cat(estimates), torch.cat(hashes)


def shortlist(owner, choice, score, keys, keep, reserve):
    """Protect cheap original paths, then rank at most one lift per origin."""
    original = (choice == 0).nonzero().flatten()
    protect = original[:reserve]
    candidates = score.argsort(stable=True)
    candidates = candidates[owner[candidates] >= reserve]
    candidates = candidates[distinct(owner[candidates])]
    combined = torch.cat((protect, candidates))
    first = distinct(keys[combined])
    preferred = torch.zeros_like(combined, dtype=torch.bool)
    preferred[first] = True
    preferred[:reserve] = True
    return torch.cat((combined[preferred], combined[~preferred]))[:keep]


def select(
    front, source, result, key, which, target, keep, stats, trials, children, commit
):
    """Explore alternative physical effects while retaining the original cost."""
    full, paths, cost, frames = result
    next_key, selected = target
    a = which[1]
    first = source[1].shape[1]
    suffix = paths[:, first:]
    if key in ("8", "9") and next_key == "9" and trials > 1:
        owner, choice, lifted, projected = alternatives(
            front, full, suffix, a, which[3], trials
        )
    else:
        owner = torch.arange(len(cost), device=cost.device)
        choice = torch.zeros_like(owner)
        lifted = suffix
        ids = torch.tensor(
            front.g.grid[:, selected][:, :, selected].ravel(), device=cost.device
        )
        projected = full.index_select(1, ids)
    value, keys = predict(
        front.engines[len(selected)], next_key, projected, children, stats
    )
    score = value + (cost[owner] - cost[0]).float()
    keep = min(keep, len(cost))
    pick = shortlist(owner, choice, score, keys, keep, max(1, keep // 4))
    pick = pick[cost[owner[pick]].argsort(stable=True)]
    origins = owner[pick]
    x, trace = full[origins], paths[origins]
    changed = (choice[pick] != 0).nonzero().flatten()
    if commit and len(changed):
        rows = origins[changed]
        seq = lifted[pick[changed]]
        initial = replay(full[rows], suffix[rows], front.moves, front.pad, True)
        updated = replay(initial, seq, front.moves, front.pad)
        active = torch.tensor(
            front.g.grid[:, which][:, :, which].ravel(), device=cost.device
        )
        if not torch.equal(
            updated.index_select(1, active), x[changed].index_select(1, active)
        ):
            raise ValueError("cascade changed a completed band")
        x[changed] = updated
        trace[changed, first:] = seq
    old = score[(choice == 0).nonzero().flatten()[:keep]].min()
    stats.setdefault("cascade", []).append(
        [
            key,
            a,
            next_key,
            len(cost),
            len(owner),
            len(pick),
            int((origins >= keep).sum()),
            len(changed) if commit else 0,
            float(old - score[pick].min()),
        ]
    )
    # Generic.step records the number of paths handed off to the next step.
    stats["steps"][-1][2] = len(pick)
    return x, trace, cost[origins], frames[origins]


@lru_cache(maxsize=8)
def edit_tables(size, device):
    """Project the 72 virtual turns and padding onto the active orbits."""
    g = Geometry(size)
    sites = bands(g).ravel()
    inverse = np.full(len(g.home), -1)
    inverse[sites] = np.arange(len(sites))
    perm = inverse[g.perm[:, sites]]
    if np.any(perm < 0):
        raise ValueError("the active band is not closed under turns")
    turns = np.arange(72)
    undo = np.r_[turns // 3 * 3 + 2 - turns % 3, 72]
    # The first option removes a move. A half turn can also be changed
    # to any of the other three physical depths in the current move set.
    # An outer quarter turn may be dropped but never widened.
    choices = np.repeat(np.arange(73)[:, None], 4, axis=1)
    choices[:, 0] = 72
    for m in range(1, 72, 3):
        choices[m, 1:] = [(m + 18 * i) % 72 for i in range(1, 4)]
    return (
        sites,
        torch.tensor(np.vstack((perm, np.arange(len(sites)))), device=device),
        torch.tensor(undo, device=device),
        torch.tensor(choices, device=device),
    )


def substitutions(end, moves, perm, undo, choices, count):
    """Evaluate every single edit by walking backward through the word once.

    'suffix' maps stickers immediately after the current turn to the final
    strips. This lets us verify a substituted turn at its actual position
    without applying all its later moves again.
    """
    n, cells = end.shape
    suffix = torch.arange(cells, device=end.device).expand(n, -1)
    rows = torch.arange(n, device=end.device)[:, None, None]
    valid = []
    for m in moves.flip(1).T:
        end = end.gather(1, perm[undo[m]])
        options = choices[m]
        where = perm[options].gather(2, suffix[:, None].expand(-1, 4, -1))
        strips = end[rows, where].view(n, 4, 48, -1)
        good = (strips == strips[:, :, :, :1]).all((2, 3))
        valid.append(good & (m[:, None] != options))
        suffix = perm[m].gather(1, suffix)
    # Prefer deletions, then late edits. This avoids re-expanding the
    # original beam for alternatives that will be discarded anyway.
    ok = torch.stack(valid, 2).flatten(1)
    take = ok & (ok.cumsum(1) <= count)
    owner, pos = take.nonzero(as_tuple=True)
    col = moves.shape[1] - 1 - pos % moves.shape[1]
    codes = choices[moves[owner, col], pos // moves.shape[1]]
    return owner, col, codes


def vary(front, source, result, which, count, stats):
    """Expose extra completions with changed depths or one fewer turn.

    All substitutions stay inside this step's legal action set, preserving
    earlier row pairs and already joined deeper columns. Replay on the full
    cube before any state can compete for the next band.
    """
    full, paths, cost, frames = result
    first = source[1].shape[1]
    suffix = paths[:, first:]
    if not suffix.shape[1]:
        return result
    dev = full.device
    sites, perm, undo, choices = edit_tables(len(which), dev)
    indices = front.g.grid[:, which][:, :, which].ravel()[sites]
    indices = torch.tensor(indices, device=dev)
    physical = torch.tensor([*which[:4], front.pad // 18], device=dev)
    mapping = torch.full((front.pad // 18 + 1,), -1, device=dev, dtype=torch.long)
    mapping[physical] = torch.arange(5, device=dev)
    moves = mapping[suffix // 18] * 18 + suffix % 18
    if bool((moves < 0).any()):
        raise ValueError("perform substitutions before widening physical cuts")
    parent, col, codes = substitutions(
        full.index_select(1, indices), moves, perm, undo, choices, count
    )
    if not len(parent):
        return result
    seq = suffix[parent]
    seq[torch.arange(len(parent), device=dev), col] = (
        physical[codes // 18] * 18 + codes % 18
    )
    start = replay(full, suffix, front.moves, front.pad, True)
    grown = torch.cat(
        [
            replay(start[rows], part, front.moves, front.pad)
            for rows, part in zip(parent.split(2048), seq.split(2048), strict=True)
        ]
    )
    strips = grown.index_select(1, indices).view(len(parent), 48, -1)
    if not bool((strips == strips[:, :, :1]).all()):
        raise ValueError("substitution did not preserve the contact goal")
    trace = torch.cat((paths[parent, :first], seq), 1)
    dropped = (codes == 72).long()
    newcost = torch.cat((cost, cost[parent] - dropped))
    order = newcost.argsort(stable=True)
    stats.setdefault("substitutions", []).append(
        [which[1], which[3], len(cost), len(parent), int(dropped.sum())]
    )
    stats["steps"][-1][1] = int(newcost[order[0]])
    return (
        torch.cat((full, grown))[order],
        torch.cat((paths, trace))[order],
        newcost[order],
        torch.cat((frames, frames[parent]))[order],
    )


def install(front, fanout=4, trials=8, children=1, commit=True, edits=0):
    """Wrap an existing compact Generic front without changing its beam width.

    fanout controls how many exits to request before pruning them to keep.
    trials includes the unchanged path. commit=False uses lifts for ranking
    only and leaves physical width lifts to a following broad search.
    edits optionally tries one deletion or legal cut change per completion
    and retains up to this many alternatives in addition to the originals.
    """
    if not isinstance(front.engines[9], Matching) or getattr(front, "waves", False):
        raise ValueError("install the standard compact band search first")
    if getattr(front, "_cascade_installed", False):
        raise ValueError("cascade is already installed")
    if not all(isinstance(v, int) for v in (fanout, trials, children, edits)):
        raise TypeError("expected integer search limits")
    if not 1 <= fanout <= 16 or not 1 <= trials <= 64 or not 0 <= children <= 4:
        raise ValueError("expected fanout 1..16, trials 1..64, and children 0..4")
    if not 0 <= edits <= 4:
        raise ValueError("expected 0..4 edits per completed path")
    previous = front.step

    def step(source, key, which, width, keep, stats, cap):
        target = following(front.g.n, key, which)
        if target is None:
            return previous(source, key, which, width, keep, stats, cap)
        expanded = min(width, 65535, fanout * keep)
        result = previous(source, key, which, width, expanded, stats, cap)
        if result is None:
            return None
        if edits and key in ("8", "9"):
            result = vary(front, source, result, which, edits, stats)
        return select(
            front,
            source,
            result,
            key,
            which,
            target,
            keep,
            stats,
            trials,
            children,
            commit,
        )

    front.step = step
    front._cascade_installed = True
    return front
