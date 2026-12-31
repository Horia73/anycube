"""Spend unused outer depths on the next centre row, with no extra turns."""

import numpy as np
import torch
from five_stages import B
from n_generic import Generic, layers
from n_geometry import Geometry
from n_model import layout


def inverse(m):
    return m // 3 * 3 + 2 - m % 3


def replay(x, path, moves):
    for m in path.T:
        x = x.gather(1, moves[m])
    return x


class Rim:
    """Only the 24 strips of the next row can change in its L/U input."""

    def __init__(self, front, trials, extra, seed, per_parent):
        self.front = front
        self.trials = trials
        self.extra = extra
        self.per_parent = per_parent
        n, dev = front.g.n, front.dev
        self.first = n // 2 - 1
        self.size = 6 + n % 2
        g = Geometry(self.size)
        strip = layout(g)[1].ravel()
        # This set is a union of complete oblique orbits (plus a T orbit
        # on odd cubes). Every local move acts on it by a permutation.
        index = np.full(len(g.home), -1)
        index[strip] = np.arange(len(strip))
        perm = index[g.perm[:, strip]]
        if (perm < 0).any():
            raise ValueError("the projected strips must be closed under all moves")
        self.strip = torch.tensor(strip, device=dev)
        self.moves = torch.tensor(np.vstack((perm, np.arange(len(strip)))), device=dev)
        # During row a the only depths used are 0 and a..first. For
        # (a-1, first), the latter project to the second or third layer.
        all_moves = np.arange(front.pad)
        depth = all_moves // 18
        local = all_moves % 18 + 18 * ((depth > 0).astype(int) + (depth == self.first))
        self.local = torch.tensor(np.r_[local, 54], device=dev)
        self.back = torch.tensor(np.r_[inverse(all_moves), front.pad], device=dev)
        self.allowed = {
            "a": torch.tensor(all_moves < 18, device=dev),
            "b": torch.tensor(
                (all_moves < 18) & np.isin(all_moves + 18, B), device=dev
            ),
        }
        self.rng = torch.Generator(device=dev).manual_seed(seed)
        self.views = {}
        for a in range(2, self.first):
            which = layers(n, a - 1, self.first, middle=n % 2 == 1)
            select = front.g.grid[:, which][:, :, which].ravel()
            protected = layers(n, *range(a, self.first + 1), middle=n % 2 == 1)
            same = front.g.grid[:, protected][:, :, protected].ravel()
            self.views[a] = (
                torch.tensor(select, device=dev),
                torch.tensor(same, device=dev),
            )
        self.weights = torch.tensor(
            np.random.default_rng(69232).integers(
                1, 2**60, size=len(strip), dtype=np.int64
            ),
            device=dev,
        )

    def assignments(self, row, key):
        """Enumerate short masks. On long rows include all-wide and random masks."""
        batch, length = row.shape
        eligible = self.allowed[key][row.clamp_max(self.front.pad - 1)]
        choices = torch.arange(1, self.trials + 1, device=row.device)
        bits = (self.trials + 1).bit_length() - 1
        codes = ((choices[:, None] >> torch.arange(bits, device=row.device)) & 1).bool()
        ordinal = (eligible.long().cumsum(1) - 1).clamp(0, bits - 1)
        small = codes[:, ordinal].transpose(0, 1)
        random = (
            torch.rand(
                (batch, self.trials, length), device=row.device, generator=self.rng
            )
            < 0.5
        )
        random[:, 0] = True
        toggle = torch.where((eligible.sum(1) <= bits)[:, None, None], small, random)
        return toggle & eligible[:, None, :]

    def project(self, x, row, toggle):
        # Reconstruct the start of the row in the strip orbit only. The
        # precise input trajectory is known even after several beam cuts.
        old = x.index_select(1, self.strip)
        base = replay(old, self.local[self.back[row]].flip(1), self.moves)
        moves = self.local[row]
        # Hold the move indices one column at a time instead of expanding
        # the full history to int64 for every trial.
        trial = base.repeat_interleave(self.trials, dim=0)
        for turn, wide in zip(moves.T, toggle.permute(2, 0, 1)):
            chosen = turn[:, None] + 18 * wide
            trial = trial.gather(1, self.moves[chosen.flatten()])
        return trial

    def choose(self, x, cost, parity, trial, key, a, limit):
        model = self.front.engines[self.size].models[key]
        batch = len(x)
        count = self.trials
        axis = int(key == "l")
        # A hash is used for diversity only. Final states are independently
        # reconstructed and checked against both projections.
        old = ((x.index_select(1, self.strip) % 3 == axis) * self.weights).sum(1)
        code = ((trial % 3 == axis) * self.weights).sum(1).view(batch, count)
        sorted_code, order = code.sort(dim=1, stable=True)
        fresh = sorted_code != old[:, None]
        fresh[:, 1:] &= sorted_code[:, 1:] != sorted_code[:, :-1]
        unique = torch.zeros_like(fresh).scatter_(1, order, fresh)
        rows = unique.flatten().nonzero().flatten()
        if not len(rows):
            return rows, 0
        parent = rows // count
        view = x[parent]
        view[:, self.strip] = trial[rows]
        sign = parity[parent]
        value, logits = model(view, sign)
        if self.front.delay_sign and a > 2:
            sign = torch.zeros_like(sign)
        goal = model.done(view, sign)
        distance = (value - 0.18 * logits.log_softmax(1).amax(1)).clamp_min(0.5)
        score = distance.masked_fill(goal, 0) + 0.9 * (cost[parent] - cost[0])
        rank = torch.full((batch * count,), torch.inf, device=x.device)
        rank[rows] = score
        # A few easy parents should not crowd out all other histories.
        best, ids = rank.view(batch, count).topk(
            min(count, self.per_parent), dim=1, largest=False
        )
        best, take = best.flatten().topk(min(limit, best.numel()), largest=False)
        take = take[best.isfinite()]
        selected = take // ids.shape[1] * count + ids.flatten()[take]
        return selected, len(rows)

    @torch.inference_mode()
    def extend(self, source, key, a, start, keep, stats):
        """Retain the complete original pool plus up to keep extra exits."""
        full, paths, cost, frames = source
        row = paths[:, start:]
        limit = min(keep if self.extra is None else self.extra, 65536 - len(full))
        if not row.shape[1] or limit <= 0:
            return source
        which, protected = self.views[a]
        x = full.index_select(1, which)
        sign = (
            2 * self.front.sign(full, self.first)
            if key == "b"
            else torch.zeros_like(cost)
        )
        toggle = self.assignments(row, key)
        trial = self.project(x, row, toggle)
        selected, evals = self.choose(
            x, cost, sign, trial, "u" if key == "b" else "l", a, limit
        )
        stats["evals"] += evals
        stats.setdefault("rim", []).append([f"{key}:{a}", len(x), evals, len(selected)])
        if not len(selected):
            return source
        parent = selected // self.trials
        wide = toggle.flatten(0, 1)[selected]
        path = paths[parent]
        path[:, start:] += 18 * (a - 1) * wide.long()
        # Replay the winning changes on the full physical cube only. This
        # suffix starts exactly where the current row entered the beam.
        before = replay(full[parent], self.back[row[parent]].flip(1), self.front.moves)
        after = replay(before, path[:, start:], self.front.moves)
        if not torch.equal(
            after.index_select(1, protected), full[parent].index_select(1, protected)
        ):
            raise ValueError("a widened turn changed a protected layer")
        if not torch.equal(after.index_select(1, which[self.strip]), trial[selected]):
            raise ValueError("strip projection disagrees with full replay")
        extra = (after, path, cost[parent], frames[parent])
        result = tuple(torch.cat((v, w), 0) for v, w in zip(source, extra))
        order = result[2].argsort(stable=True)
        return tuple(v[order] for v in result)


def install(front, trials=48, extra=None, *, keys="ab", seed=19725, per_parent=4):
    """Wrap Generic.step after optional nx_axes.configure, before prepare."""
    if not isinstance(front, Generic) or front.g.n < 8 or hasattr(front, "rim"):
        raise ValueError("install once on a Generic front of size 8 or larger")
    if (
        not 1 <= trials <= 256
        or (extra is not None and extra < 1)
        or per_parent < 1
        or keys not in ("a", "b", "ab")
    ):
        raise ValueError("invalid row assignment budget or phases")
    rim = Rim(front, trials, extra, seed, per_parent)
    original = front.step
    starts = {}

    def step(source, key, which, width, keep, stats, cap):
        a = which[1]
        if key in ("l", "u") and which[2] == rim.first:
            starts["a" if key == "l" else "b", a] = source[1].shape[1]
        result = original(source, key, which, width, keep, stats, cap)
        if result is None or key not in keys or a < 2:
            return result
        start = starts.pop((key, a), None)
        if start is None:
            return result
        return rim.extend(result, key, a, start, keep, stats)

    front.__dict__.update(step=step, rim=rim)
    return rim
