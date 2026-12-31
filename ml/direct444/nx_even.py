"""Exact even-cube block projections and direct two- and four-layer finishes."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from n_geometry import Geometry


@lru_cache(maxsize=32)
def cube(n):
    if n < 4 or n % 2:
        raise ValueError("use an even cube of at least four layers")
    return Geometry(n)


@lru_cache(maxsize=32)
def seams(n):
    """Every horizontal and vertical comparison across both cuts at depth d."""
    grid = cube(n).grid
    result = []
    for depth in range(1, n // 2 + 1):
        at = np.unique([depth, n - depth])
        result.append(
            tuple(
                np.r_[grid[:, c].ravel(), grid[:, :, c].ravel()] for c in (at - 1, at)
            )
        )
    return result


def active(n, x):
    return tuple(d for d, (a, b) in enumerate(seams(n), 1) if np.any(x[a] != x[b]))


class Blocks:
    """Symmetric cubical blocks, indexed by boundary distance from the rim."""

    def __init__(self, n, depths):
        self.g = cube(n)
        self.depths = tuple(sorted(set(depths)))
        if not self.depths or min(self.depths) < 1 or max(self.depths) > n // 2:
            raise ValueError("invalid physical cut")
        boundaries = np.unique([0, n, *self.depths, *(n - d for d in self.depths)])
        self.size = len(boundaries) - 1
        self.read = self.g.grid[:, boundaries[:-1]][:, :, boundaries[:-1]].ravel()
        axis = np.repeat(np.arange(self.size), np.diff(boundaries))
        grid = np.arange(6 * self.size**2).reshape(6, self.size, self.size)
        self.repeat = grid[:, axis][:, :, axis].ravel()
        self.moves = (
            18 * (np.asarray(self.depths) - 1)[:, None] + np.arange(18)
        ).ravel()

    def project(self, x):
        if x.shape != self.g.home.shape:
            raise ValueError("invalid full cube size")
        y = x[self.read]
        if not np.array_equal(x, y[self.repeat]):
            raise ValueError("a physical block contains different colours")
        return y

    def lift(self, x, word):
        """Map physical turn widths and verify both solved orientations."""
        virtual = self.project(x)
        if self.size != 4:
            raise ValueError("a direct four-layer answer is required")
        small = cube(4)
        word = " ".join(
            token[1:] if token.startswith("2") and token[2:3] == "w" else token
            for token in word.split()
        )
        small.verify(virtual, word)
        moves = [self.moves[small.names.index(t)] for t in word.split()]
        answer = self.g.word(moves)
        self.g.verify(x, answer)
        return answer


def scan(n, x, moves):
    """Record every change in open depths while verifying the full solution.

    Width d permutes the neighbour pairs at every other cut. Only the
    comparisons at d need to be updated, even during a half turn.
    """
    g = cube(n)
    pairs = seams(n)
    opened = set(active(n, x))
    changes = [(0, tuple(sorted(opened)))]
    for i, m in enumerate(moves, 1):
        x = x[g.perm[m]]
        d = m // 18 + 1
        left, right = pairs[d - 1]
        if (d in opened) != bool(np.any(x[left] != x[right])):
            opened.symmetric_difference_update((d,))
            changes.append((i, tuple(sorted(opened))))
    if (
        opened
        or not np.array_equal(x, x[:: n * n].repeat(n * n))
        or not (g.colors == x[:: n * n]).all(1).any()
    ):
        raise ValueError("invalid trace")
    return changes


@lru_cache(maxsize=1)
def wing_actions():
    g = cube(6)
    d = np.array([0, 1, 2, 2, 1, 0])

    def wing(k):
        return g.grid[
            :, ((d[:, None] == 0) & (d == k)) | ((d[:, None] == k) & (d == 0))
        ].ravel()

    outer, inner = wing(1), wing(2)
    order = np.full(len(g.home), -1)
    order[inner] = np.arange(len(inner))
    table = order[g.perm[:, inner]]
    if table.min() < 0:
        raise ValueError("invalid wing orbit")
    return outer, inner, table


def recut(start, moves):
    """Try every replacement of a two-layer turn by a half-cube turn.

    In this six-layer view the original 5x5 middle block is split in
    half. Only turns of width two can close the second cut. At each one,
    matching all 48 corresponding wing stickers is a necessary filter.
    Only the survivors need full six-layer replay.
    """
    g = cube(6)
    outer, inner, table = wing_actions()
    root = start
    frontier = start[None, inner]
    perm = np.arange(48)
    count = 0
    hits = []
    corner_ok = 0
    for i, m in enumerate(moves):
        if not 0 <= m < 36:
            raise ValueError("use the final two widths only")
        root = root[g.perm[m]]
        if m < 18:
            perm = perm[table[m]]
            # The outer 4x4 projection is invariant under every recut.
            # If it has an open first seam, the large cube has one too.
            corner_ok += int(1 not in active(4, root[OUTER4]))
            continue
        if frontier.shape[0] > 2**21:
            raise ValueError("the exhaustive audit supports up to 22 wide turns")
        base = frontier[:, perm[table[m]]]
        for j in np.flatnonzero((base == root[outer]).all(1)):
            x = start
            bit = 0
            for old in moves[: i + 1]:
                new = old
                if old >= 18:
                    new += 18 * ((int(j) >> bit) & 1)
                    bit += 1
                x = x[g.perm[new]]
            opened = active(6, x)
            if 2 not in opened:
                hits.append((i + 1, int(j), opened))
        if i + 1 < len(moves):
            wide = frontier[:, perm[table[m + 18]]]
            frontier = np.concatenate((base, wide))
            perm = np.arange(48)
        count += 1
    return 1 << count, hits, corner_ok


OUTER4 = cube(6).grid[:, [0, 1, 4, 5]][:, :, [0, 1, 4, 5]].ravel()


def records(file):
    with Path(file).open(newline="") as src:
        for r in csv.DictReader(src, delimiter="\t"):
            n = int(r["n"])
            if n % 2 or r["failed"]:
                continue
            g = cube(n)
            root = np.array(["URFDLB".index(f) for f in r["facelets"]], np.uint8)
            moves = [g.names.index(token) for token in r["word"].split()]
            if len(moves) != int(r["moves"]):
                raise ValueError("length mismatch")
            yield r, n, root, moves


def index(states):
    """Bit i is set when the corresponding physical colours agree in row i."""
    return [
        [
            int.from_bytes(bits, "little")
            for bits in np.packbits(
                states[:, [col]] == states, axis=0, bitorder="little"
            ).T.copy()
        ]
        for col in range(states.shape[1])
    ]


def bridge_search(states, depth, size):
    """Enumerate short seam closures on a common batch of full positions.

    Four-layer audit: any physical width >= 2 acts like a wide turn.
    A target with no first seam must close that seam in this view.
    Six-layer audit: grouped widths 1, 2 and half the cube. Seek a
    first genuine four-layer state without visiting a smaller block
    state en route. Process commuting runs with shallower turns first.
    """
    if size not in (4, 6) or depth < 1:
        raise ValueError("use a four- or six-layer bridge test")
    g = cube(size)
    if size == 4:
        states = states[:, OUTER4]
    eq = index(states)
    d = size // 2 - 1
    a, b = seams(size)[d - 1]
    pick = np.random.default_rng(625).permutation(len(a))
    targets = range(18 * (d - 1), 18 * d)
    pairs = {
        m: list(zip(g.perm[m, a[pick]].tolist(), g.perm[m, b[pick]].tolist()))
        for m in targets
    }
    full = (1 << len(states)) - 1
    checked = [0] * depth
    hits = []

    def visit(path, perm, half):
        last = path[-1] // 3 if path else -1
        if size == 4 or half:
            p = perm.tolist()
            for m in targets:
                if last % 3 == m // 3 % 3 and last >= m // 3:
                    continue
                checked[len(path)] += 1
                mask = full
                for i, j in pairs[m]:
                    mask &= eq[p[i]][p[j]]
                    if not mask:
                        break
                while mask:
                    bit = mask & -mask
                    mask ^= bit
                    r = bit.bit_length() - 1
                    if size == 6:
                        x = states[r]
                        for step in path:
                            x = x[g.perm[step]]
                            if active(6, x) not in ((1, 2), (1, 2, 3)):
                                break
                        else:
                            if active(6, x[g.perm[m]]) == (1, 3):
                                hits.append((r, (*path, m)))
                    else:
                        hits.append((r, (*path, m)))
        if len(path) + 1 >= depth:
            return
        for m in range(len(g.perm)):
            if last % 3 == m // 3 % 3 and last >= m // 3:
                continue
            visit((*path, m), perm[g.perm[m]], half or m >= 36)

    visit((), np.arange(len(g.home)), False)
    return checked, hits


def panels(file):
    for r, n, root, moves in records(file):
        g = cube(n)
        trace = scan(n, root, moves)
        three = next(j for j, d in trace if d == (1,))
        five = next(j for j, d in trace if d == (1, 2))
        if not five < three:
            raise ValueError("unexpected late path")
        start = Blocks(n, (1, 2, n // 2)).project(g.apply(g.word(moves[:five]), root))
        yield r, n, moves, trace, three, five, start


def export(bridges, examples, result, source, top, limit):
    """Keep distinct direct inputs, charging every bridge move."""
    full = list(records(source))
    order = []
    for row, turns in bridges:
        owner, i, _ = examples[row]
        record = result[owner]
        cost = i + len(turns)
        if cost > record["first3"]:
            continue
        order.append((cost - int(record["moves"]), owner, i, turns, row))
    seen = set()
    selected: list[dict] = []
    states = []
    for debt, owner, i, turns, row in sorted(order):
        rec, n, root, moves = full[owner]
        g = cube(n)
        word = g.word(Blocks(n, (1, 2, n // 2)).moves[list(turns)])
        y = g.apply(word, g.apply(g.word(moves[:i]), root))
        x = Blocks(n, (1, n // 2)).project(y)
        if active(n, y) != (1, n // 2):
            raise ValueError("the bridge did not reach an exact four-layer state")
        signature = min(p.tobytes() for p in x[cube(4).frames])
        if signature in seen:
            continue
        seen.add(signature)
        if len(selected) >= limit:
            continue
        fields = {k: rec[k] for k in ("panel", "n", "case", "method", "moves")}
        selected.append(
            dict(
                index=len(selected),
                **fields,
                prefix=i,
                bridge=word,
                first3=result[owner]["first3"],
                budget=-debt,
                facelets4="".join("URFDLB"[v] for v in x),
            )
        )
        states.append(x)
    print(
        "on budget",
        len(order),
        "distinct",
        len(seen),
        "selected",
        len(selected),
        flush=True,
    )
    if selected:
        with Path(top).open("w", newline="") as dst:
            table = csv.DictWriter(
                dst, fieldnames=list(selected[0]), delimiter="\t", lineterminator="\n"
            )
            table.writeheader()
            table.writerows(selected)
        np.save(Path(top).with_suffix(".npy"), np.stack(states), allow_pickle=False)


def audit(file, out, depth, top=None, limit=32):
    result = []
    examples = []
    for r, n, moves, trace, t3, t5, start in panels(file):
        middle = n // 2
        two = [i for i, d in trace if d == (middle,)]
        four = [i for i, d in trace if len(d) == 2 and middle in d]
        other = [i for i, d in trace if len(d) == 1 and d[0] not in (1, middle)]
        count, hits, corner = recut(start, moves[t5:t3])
        record = {k: r[k] for k in ("panel", "n", "case", "method", "moves")}
        record.update(
            first5=t5,
            first3=t3,
            tail=len(moves) - t3,
            first4=min(four, default=""),
            first2=min(two, default=""),
            other3=min(other, default=""),
            assignments=count,
            new4=sum(d == (1, 3) for _, _, d in hits),
            first_seam_possible=corner,
            other_hits=sum((i, j, d) != (t3 - t5, 0, (1,)) for i, j, d in hits),
        )
        if (t3 - t5, 0, (1,)) not in hits:
            raise ValueError("recut lost the original solution")
        result.append(record)
        x = start
        for i, m in enumerate(moves[t5:t3], t5):
            if active(6, x) != (1, 2):
                raise ValueError("unexpected intermediate seam")
            examples.append((len(result) - 1, i, x))
            x = x[cube(6).perm[m]]
    if depth:
        positions = np.stack([x for _, _, x in examples])
        for size in (4, 6):
            checked, found = bridge_search(positions, depth, size)
            print("bridge", size, len(examples), checked, len(found), flush=True)
            if size == 6 and top is not None:
                export(found, examples, result, file, top, limit)
            name = "outer_closed" if size == 4 else "direct4"
            for record in result:
                record[name] = 0
            for row, word in found:
                owner, i, _ = examples[row]
                result[owner][name] += 1
    with Path(out).open("w", newline="") as dst:
        table = csv.DictWriter(
            dst, fieldnames=list(result[0]), delimiter="\t", lineterminator="\n"
        )
        table.writeheader()
        table.writerows(result)


@lru_cache(maxsize=1)
def two_table():
    """Reverse BFS on actual corner stickers. U, R and F fix DBL."""
    g = cube(4)
    sites = g.grid[:, [0, 3]][:, :, [0, 3]].ravel()
    perm = np.searchsorted(sites, g.perm[18:27][:, sites])
    home = g.home[sites]
    anchor = np.searchsorted(sites, [60, 76, 95])
    reverse: dict[bytes, tuple[int, ...]] = {home.tobytes(): ()}
    layer = [home.tobytes()]
    for _ in range(5):
        following = []
        for code in layer:
            for move, x in enumerate(np.frombuffer(code, np.uint8)[perm]):
                child = x.tobytes()
                if child not in reverse:
                    reverse[child] = (move // 3 * 3 + 2 - move % 3, *reverse[code])
                    following.append(child)
        layer = following
    return perm, anchor, reverse


def solve_two(n, x):
    """Solve actual half-cube blocks directly, retaining only an anchored corner."""
    blocks = Blocks(n, (n // 2,))
    state = blocks.project(x)
    perm, anchor, reverse = two_table()
    colors = cube(4).colors
    held = colors[(colors[:, state[anchor]] == [3, 4, 5]).all(1)]
    if len(held) != 1:
        raise ValueError("invalid anchored corner")
    root = held[0, state].astype(np.uint8).tobytes()
    layer: dict[bytes, tuple[int, ...]] = {root: ()}
    seen = {root}
    for depth in range(7):
        words = [(*path, *reverse[c]) for c, path in layer.items() if c in reverse]
        if words:
            moves = min(words, key=len)
            word = blocks.g.word(blocks.moves[list(moves)])
            blocks.g.verify(x, word)
            return word
        if depth == 6:
            break
        following = {}
        for code, path in layer.items():
            for m, child in enumerate(np.frombuffer(code, np.uint8)[perm]):
                next_code = child.tobytes()
                if next_code not in seen:
                    following[next_code] = (*path, m)
                    seen.add(next_code)
        layer = following
    raise ValueError("no two-layer solution through eleven turns")


class Four:
    """Full-state four-layer neural beam. No external three-layer stage."""

    def __init__(self, folder, device="cpu"):
        from cube import Cube, Finish
        from opening import Opening
        from opening_bench import Guide
        from pair_model import PairNet
        from pair_search import Paths

        folder = Path(folder)
        geometry = Cube(folder / "geometry.json")
        if (
            not np.array_equal(geometry.raw, cube(4).perm)
            or geometry.names != cube(4).names
        ):
            raise ValueError("incompatible 4x4 geometry")

        class CPU:
            radius = 3

            def __init__(self):
                self.table = Finish(geometry, self.radius)

            def __call__(self, z, y, budget):
                hit = self.table.match(z.detach().cpu().numpy())
                return [hit] if hit is not None and len(hit[1]) <= budget else []

        lookup: Any
        if device == "cuda":
            from cuda444.pair_bench import Bridge

            lookup = Bridge(geometry, 1)
        elif device == "cpu":
            lookup = CPU()
        else:
            raise ValueError("choose cpu or cuda")
        model = PairNet.load(geometry, folder / "teacher.npz", device)
        self.guide = Guide(Opening.load(folder / "synthetic.npz", device), 25)
        self.search = Paths(geometry, model, lookup, device)

    def solve(self, n, x, width=256, limit=60, *, opening=True):
        opened = active(n, x)
        if len(opened) != 2 or opened[1] != n // 2:
            raise ValueError("expected an open middle and exactly one other depth")
        blocks = Blocks(n, opened)
        word, stats = self.search.solve(
            blocks.project(x),
            mode="late",
            width=width,
            limit=limit,
            opening=self.guide if opening else None,
        )
        return (None if word is None else blocks.lift(x, word)), stats


def reconstruct(source, top):
    entries = {}
    for record, n, root, moves in records(source):
        key = tuple(record[k] for k in ("panel", "n", "case", "method"))
        if key in entries:
            raise ValueError("ambiguous original trace")
        entries[key] = (n, root, moves)
    with Path(top).open(newline="") as src:
        for i, row in enumerate(csv.DictReader(src, delimiter="\t")):
            key = tuple(row[k] for k in ("panel", "n", "case", "method"))
            n, root, moves = entries[key]
            g = cube(n)
            prefix = int(row["prefix"])
            bridge = [g.names.index(token) for token in row["bridge"].split()]
            opening = moves[:prefix] + bridge
            first3 = next(j for j, d in scan(n, root, moves) if d == (1,))
            if (
                i != int(row["index"])
                or not 0 <= prefix < first3
                or first3 != int(row["first3"])
                or len(moves) != int(row["moves"])
                or len(opening) + int(row["budget"]) != len(moves)
                or len(opening) > int(row["first3"])
            ):
                raise ValueError("inconsistent bridge accounting")
            word = g.word(opening)
            y = g.apply(g.word(moves[:prefix]), root)
            for m in bridge:
                if active(n, y) not in ((1, 2), (1, 2, n // 2)):
                    raise ValueError("the bridge passed through a smaller block state")
                y = y[g.perm[m]]
            if active(n, y) != (1, n // 2):
                raise ValueError("not a genuine four-layer handoff")
            small = Blocks(n, (1, n // 2)).project(y)
            if row["facelets4"] != "".join("URFDLB"[v] for v in small):
                raise ValueError("mismatched bridge stickers")
            yield row, n, root, word, y, small


def verify(source, top, answers, modes=("mix", "free"), partial=False):
    """Check one-based opening_bench / late_bench rows against actual N-cubes."""
    panel = list(reconstruct(source, top))
    seen = set()
    results = []
    for line in Path(answers).read_text().splitlines():
        obj = json.loads(line)
        number = obj["case"]
        if number in seen or not 1 <= number <= len(panel):
            raise ValueError("duplicate or invalid answer index")
        seen.add(number)
        row, n, root, prefix, x, small = panel[number - 1]
        if obj["id"] != hashlib.sha256(small.tobytes()).hexdigest():
            raise ValueError("wrong input digest")
        for mode in modes:
            result = obj[mode]
            word = result["word"]
            if result.get("hybrid", False) or result.get("direct", word) != word:
                raise ValueError("expected a direct four-layer search")
            if result["moves"] != (len(word.split()) if word is not None else None):
                raise ValueError("incorrect move count")
            report = {
                k: row[k]
                for k in ("index", "panel", "n", "case", "method", "moves", "budget")
            }
            report.update(
                mode=mode,
                finish=result["moves"],
                total=None,
                delta=None,
                outer_tail=None,
                word="",
            )
            if word is not None:
                suffix = Blocks(n, (1, n // 2)).lift(x, word)
                actual = " ".join((prefix + " " + suffix).split())
                cube(n).verify(root, actual)
                length = len(actual.split())
                last_wide = max(i for i, t in enumerate(suffix.split()) if "w" in t)
                report["outer_tail"] = len(suffix.split()) - 1 - last_wide
                report.update(
                    total=length, delta=length - int(row["moves"]), word=actual
                )
            results.append(report)
    if not results or (not partial and len(seen) != len(panel)):
        raise ValueError("incomplete answers")
    return results


def pilot(folder, source, top, limit):
    """Small CPU comparison of the standard and disabled opening guides."""
    import torch

    torch.set_num_threads(2)
    solver = Four(folder)
    for i, (_, n, root, prefix, x, small) in enumerate(reconstruct(source, top)):
        if i >= limit:
            break
        row: dict = {"case": i + 1, "id": hashlib.sha256(small.tobytes()).hexdigest()}
        for name in ("synthetic25", "direct"):
            suffix, stats = solver.solve(n, x, 256, 50, opening=name == "synthetic25")
            if suffix is None:
                row[name] = dict(word=None, moves=None, **stats)
                continue
            g = cube(n)
            g.verify(root, prefix + " " + suffix)
            mapped = Blocks(n, (1, n // 2)).moves.tolist()
            word = cube(4).word(
                [mapped.index(g.names.index(t)) for t in suffix.split()]
            )
            row[name] = dict(word=word, moves=len(word.split()), **stats)
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("bench/nxnext.tsv"))
    parser.add_argument("--top", type=Path, default=Path("bench/nx-even-top32.tsv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--depth", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--cpu-models", type=Path)
    parser.add_argument("--modes", nargs="+", default=["mix", "free"])
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.cpu_models is not None:
        pilot(args.cpu_models, args.source, args.top, args.limit)
        return
    if args.verify is None:
        audit(
            args.source,
            args.out or Path("bench/nx-even.tsv"),
            args.depth,
            args.top,
            args.limit,
        )
        return
    results = verify(args.source, args.top, args.verify, args.modes, args.partial)
    if args.out:
        with args.out.open("w", newline="") as dst:
            writer = csv.DictWriter(
                dst, fieldnames=list(results[0]), delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(results)
    for mode in args.modes:
        attempts = [r for r in results if r["mode"] == mode]
        ok = [r for r in attempts if r["total"] is not None]
        print(mode, len(ok), "/", len(attempts), "replayed")
        if ok:
            print(
                "mean finish",
                np.mean([r["finish"] for r in ok]),
                "mean delta",
                np.mean([r["delta"] for r in ok]),
                "wins",
                sum(r["delta"] < 0 for r in ok),
            )


if __name__ == "__main__":
    main()
