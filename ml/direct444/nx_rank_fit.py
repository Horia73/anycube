"""Fit forecasts of suffix length by comparing completed paths of one puzzle."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from five_bridge import Bridge
from five_flex import make_search
from five_solve import load_solver
from six_forecast import STAGES, Forecast, Inputs
from six_rollouts import LIMITS, after_a, replay
from torch.nn import functional as F


def inputs(folder, relay):
    # Keep the existing 32 forecast columns identical for joint and split routes.
    s = relay.models.get("s")
    if s is None:
        with np.load(Path(folder) / "bridge-s.npz", allow_pickle=False) as archive:
            s = Bridge.load(relay.idx.cube, "s", archive).to(
                next(relay.models["p"].parameters())
            )
    return Inputs(
        SimpleNamespace(
            idx=relay.idx,
            actions=relay.actions,
            models={**relay.models, "s": s},
            final=relay.final,
        )
    )


class Ranker:
    def __init__(self, feature, models):
        self.feature = feature
        self.models = models

    @classmethod
    def load(cls, folder, relay):
        with np.load(Path(folder) / "rank5.npz", allow_pickle=False) as archive:
            models = {k: Forecast.load(archive, k, relay.idx.device) for k in "pez"}
        return cls(inputs(folder, relay), models)

    @torch.no_grad()
    def predict(self, x, key="p"):
        """Remaining P/E/Z, E/Z or Z cost on a reframed 150-sticker projection."""
        if x.ndim != 2 or x.shape[1] != 150 or key not in self.models:
            raise ValueError("use a 5x5 projection at entry to p, e or z")
        if not len(x):
            return torch.empty(0, device=x.device)
        return torch.cat([self.models[key](self.feature(b)) for b in x.split(8192)])

    def choose(self, source, key, keep, stats, scale=1.0):
        """Reserve 25% of slots for low prefix cost. Preserve stable prefix order."""
        x, _, _, cost = source
        if keep < 1:
            raise ValueError("empty beam")
        order = cost.argsort(stable=True)
        if len(x) > keep and scale:
            rating = cost + scale * self.predict(x, key)
            stats["evals"] += 4 * len(x)
            rating[order[: keep // 4]] = -torch.inf
            use = rating.argsort(stable=True)[:keep].sort().values
            order = use[cost[use].argsort(stable=True)]
        return tuple(v[order[:keep]] for v in source)


@torch.no_grad()
def dataset(folder, relay, data):
    ids, roots, counts = (data[k] for k in ("ids", "roots", "counts"))
    count, seed, keep = (int(data[k]) for k in ("n", "seed", "keep"))
    if (
        keep < 2
        or counts.dtype != np.int64
        or ids.ndim != 1
        or not len(ids)
        or ids.dtype != np.int64
        or ids[0] < 0
        or ids[-1] >= count
        or (ids[1:] < ids[:-1]).any()
        or np.unique(ids, return_counts=True)[1].max() > keep
        or counts.shape != (4,)
        or counts[-1] != len(ids)
        or counts[0] > count * keep
        or (counts[1:] > counts[:-1]).any()
        or roots.dtype != np.uint8
        or not np.array_equal(after_a(count, seed)[ids], roots)
    ):
        raise ValueError("invalid candidate IDs or starting cubes")
    dev = relay.idx.device
    x = torch.tensor(roots, device=dev)
    feature = inputs(folder, relay)
    features = {}
    lengths = []
    for key in "dpez":
        seq = data[key]
        allowed = range(18) if key == "z" else relay.actions[key]
        if (
            seq.shape != (len(ids), LIMITS[key] + (5 if key == "z" else 0))
            or seq.dtype != np.uint8
            or not np.isin(seq, [*allowed, 36]).all()
            or ((seq[:, :-1] == 36) & (seq[:, 1:] != 36)).any()
        ):
            raise ValueError(f"{key}: malformed rollout")
        if key != "d":
            features[key] = torch.cat([feature(b) for b in x.split(8192)])
        moves = torch.tensor(seq, device=dev)
        x = replay(relay.idx, x, moves)
        lengths.append((moves != 36).sum(1))
        if key == "z":
            if not (x == relay.idx.home).all():
                raise ValueError("incomplete Z suffix")
        else:
            d = relay.models["d"]
            if not relay.models[key].done(x, d.wing_signs(x)).all():
                raise ValueError(f"unverified {key} endpoint")
            if key == "d":
                # Exact within-puzzle comparison, independent of the beam hash.
                lo, hi = pairs(ids)
                if (x[lo] == x[hi]).all(1).any():
                    raise ValueError("repeated D exit")
    return ids, features, torch.stack(lengths, 1).float()


def pairs(ids):
    """All unordered pairs, never comparing different puzzles."""
    starts, sizes = np.unique(ids, return_index=True, return_counts=True)[1:]
    a, b = np.triu_indices(int(sizes.max()), 1)
    g, col = np.nonzero(b[None] < sizes[:, None])
    return starts[g] + a[col], starts[g] + b[col]


def split(ids, mask, device):
    rows = np.flatnonzero(mask)
    _, starts, sizes = np.unique(ids[rows], return_index=True, return_counts=True)
    sizes, starts = sizes[sizes >= 2], starts[sizes >= 2]
    if not len(sizes):
        raise ValueError("more competing roots required for three independent splits")
    slots = np.arange(sizes.max())[None, :]
    valid = slots < sizes[:, None]
    index = rows[starts[:, None] + np.where(valid, slots, 0)]
    return torch.tensor(index, device=device), torch.tensor(valid, device=device)


def loss(pred, paid, total, valid):
    """Listwise in-group preference and robust absolute calibration."""
    score = (pred + paid).masked_fill(~valid, 1e4)
    target = total.masked_fill(~valid, 1e4)
    distribution = (-target / 1.5).softmax(1)
    rank = -(distribution * (-score / 1.5).log_softmax(1)).sum(1)
    absolute = F.smooth_l1_loss(pred, total - paid, reduction="none", beta=2.0)
    return (rank + 0.18 * (absolute * valid).sum(1) / valid.sum(1)).mean()


def outcomes(total, valid, prices):
    # The comparison is conditional on successful suffixes, as all prices
    # refer to the same set of candidates with fully verified completions.
    result = {}
    for key, price in prices.items():
        win = price.masked_fill(~valid, torch.inf).argmin(1, keepdim=True)
        result[key] = round(float(total.gather(1, win).mean()), 4)
    return result


def fit(folder, key, x, total, paid, groups, steps, archive):
    (train, trmask), (val, vmask), (test, tmask) = groups
    dev = x.device
    model = Forecast().to(dev)
    base = Path(folder) / "forecast.npz"
    if base.is_file():
        with np.load(base, allow_pickle=False) as weights:
            model = Forecast.load(weights, key, dev)
    else:
        selected = train[trmask]
        model.center.copy_(x[selected].mean(0))
        model.scale.copy_(x[selected].std(0).clamp_min(0.1))
        model.offset.copy_((total - paid)[selected].mean())
    model.eval()
    with torch.no_grad():
        before = model(x)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    best = float("inf")
    best_step = -1
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                error = float(
                    loss(model(x[val]).view_as(val), paid[val], total[val], vmask)
                )
                if error < best:
                    best, best_step = error, step
                    for name, v in model.state_dict().items():
                        archive[key + "_" + name] = v.detach().cpu().numpy().copy()
            model.train()
        if step == steps:
            break
        which = torch.randint(len(train), (256,), device=dev)
        rows = train[which]
        opt.zero_grad(set_to_none=True)
        cost = loss(
            model(x[rows]).view_as(rows), paid[rows], total[rows], trmask[which]
        )
        cost.backward()
        opt.step()
    if best_step < 0:
        raise FloatingPointError("rank training diverged")
    with torch.no_grad():
        pred = Forecast.load(archive, key, dev)(x)
        prices = {
            "shortest_prefix": paid[test],
            "stage_value": (paid + x[:, 5 * STAGES.index(key)])[test],
            "initial": (paid + before)[test],
            "ranked": (paid + pred)[test],
            "oracle": total[test],
        }
        print(
            json.dumps(
                {
                    "entry": key,
                    "selected_step": best_step,
                    "groups": [len(train), len(val), len(test)],
                    "mean_full_DPEZ": outcomes(total[test], tmask, prices),
                }
            ),
            flush=True,
        )


def configure(relay, folder, keys="pez", pool=4, scale=1.0):
    """Install on one projected 5x5 relay. Use pool=1 for pre-expanded waves.

    On N x N project first, as in Orbits.reduce. The Z forecast refers to the
    final projected 3x3 and can be omitted on intermediate wing orbits.
    """
    if (
        not keys
        or not set(keys) <= set("pez")
        or not isinstance(pool, int)
        or pool < 1
        or not math.isfinite(scale)
        or scale < 0
    ):
        raise ValueError("invalid ranking parameters")
    if hasattr(relay, "suffix_ranker"):
        raise ValueError("configure a fresh relay")
    ranker = Ranker.load(folder, relay)
    transition = relay.transition

    def choose_exit(
        source, key, width, keep, extra, cap, stats, price=0.55, handoff=0.0
    ):
        following = {"d": "p", "s": "p", "c": "p", "p": "e", "e": "z"}.get(key)
        active = following is not None and following in keys
        count = min(width, keep * pool, 65535) if active else keep
        result = transition(
            source, key, width, count, extra, cap, stats, price, handoff
        )
        if result is None or not active:
            return result
        picked = ranker.choose(result, following, keep, stats, scale)
        stats.setdefault("rank", {})[following] = [len(result[0]), len(picked[0])]
        return picked

    relay.suffix_ranker = ranker
    relay.transition = choose_exit
    return relay


def audit(folder, data, exe):
    """Reconstruct every phase independently and send all completions to Rust."""
    from five_replays import wing_parity
    from n_geometry import Geometry
    from n_uniform_report import rust_states

    relay = make_search(folder, load_solver(folder, "cpu", radius=0), "joint")
    ids, _, lengths = dataset(folder, relay, data)
    g = Geometry(5)
    x = data["roots"].copy()
    words = []
    for key in "dpez":
        seq = data[key]
        for m in seq.T:
            active = np.flatnonzero(m != 36)
            x[active] = np.take_along_axis(x[active], g.perm[m[active]], 1)
        if key == "d" and wing_parity(x).any():
            raise ValueError("odd D exit parity")
        words.append(seq)
    if not (x == g.home).all():
        raise ValueError("full replay failed")
    pairs = [
        (r, g.word(w[w != 36]))
        for r, w in zip(data["roots"], np.concatenate(words, 1), strict=True)
    ]
    rust_states(Path(exe).resolve(), g, pairs)
    sizes = np.unique(ids, return_counts=True)[1]
    print(
        "verified",
        len(ids),
        "complete paths",
        len(sizes),
        "roots",
        int((sizes >= 2).sum()),
        "competing roots",
        "mean DPEZ",
        float(lengths.sum(1).mean()),
        flush=True,
    )


def train(args):
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("use CUDA to train")
    torch.manual_seed(83176)
    relay = make_search(
        args.folder, load_solver(args.folder, "cuda", radius=0), "joint"
    )
    with np.load(args.data, allow_pickle=False) as data:
        ids, features, lengths = dataset(args.folder, relay, data)
    split_id = ids % 10
    groups = [
        split(ids, m, lengths.device)
        for m in (split_id < 8, split_id == 8, split_id == 9)
    ]
    archive: dict = {}
    for i, k in enumerate("pez", 1):
        fit(
            args.folder,
            k,
            features[k],
            lengths.sum(1),
            lengths[:, :i].sum(1),
            groups,
            args.steps,
            archive,
        )
    np.savez(args.out or "rank5.npz", **archive)
