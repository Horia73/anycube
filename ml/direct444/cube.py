"""OBTM on a 4x4, modulo rotations. Geometry is exported by the Rust sticker model."""

import json
from pathlib import Path

import numpy as np

SOLVED = np.repeat(np.arange(6, dtype=np.uint8), 16)
ANCHOR = [60, 76, 95]  # The D, L and B stickers of the DBL corner.
INVERSE = np.arange(27) // 3 * 3 + 2 - np.arange(27) % 3
# One order for commuting turns. A sentinel at 27 starts a new word.
faces = np.arange(27) // 3
ALLOWED = np.vstack(
    (
        (faces[:, None] % 3 != faces % 3) | (faces[:, None] < faces),
        np.ones(27, dtype=bool),
    )
)


class Cube:
    def __init__(self, path: Path):
        data = json.loads(path.read_text())
        self.names: list[str] = data["names"]
        self.raw = np.array(data["moves"], dtype=np.uint8)
        self.frames = np.array(data["frames"], dtype=np.uint8)
        assert self.raw.shape == (36, 96) and self.frames.shape == (24, 96)
        self.colors = self.frames[:, ::16] // 16
        index = {x.tobytes(): i for i, x in enumerate(self.frames)}
        self.compose = np.array(
            [[index[r[s].tobytes()] for s in self.frames] for r in self.frames]
        )
        # Drop Dw/Lw/Bw. Each is equivalent to the opposite wide turn with
        # the same power, up to a change of hold. Fix the anchor after every turn.
        self.correction = np.array([self.normalize(SOLVED[p]) for p in self.raw[:27]])
        self.perm = np.array(
            [p[self.frames[f]] for p, f in zip(self.raw, self.correction)]
        )
        assert np.all(self.perm[:, ANCHOR] == ANCHOR)
        assert np.all(
            self.perm[np.arange(27)[:, None], self.perm[INVERSE]] == np.arange(96)
        )

    def normalize(self, state: np.ndarray) -> int:
        fit = (state[self.frames[:, ANCHOR]] == SOLVED[ANCHOR]).all(1)
        if fit.sum() != 1:
            raise ValueError("invalid DBL corner")
        return int(fit.argmax())

    def apply(self, scramble: str, state: np.ndarray = SOLVED) -> np.ndarray:
        for name in scramble.split():
            state = state[self.raw[self.names.index(name)]]
        return state

    def start(self, state: np.ndarray, hold: int = 0) -> tuple[np.ndarray, int]:
        # A simultaneous change of axes and colour names gives a different
        # problem for the network but leaves the physical solution length intact.
        held = np.argsort(self.colors[hold]).astype(np.uint8)[state[self.frames[hold]]]
        fix = self.normalize(held)
        return held[self.frames[fix]], int(self.compose[hold, fix])

    def format(self, path: list[int], frame: int) -> str:
        result = []
        for m in path:
            f = int(self.colors[frame, (m // 3) % 6])
            result.append(self.names[18 * (m // 18) + 3 * f + m % 3])
            frame = self.compose[frame, self.correction[m]]
        return " ".join(result)

    def verify(self, state: np.ndarray, word: str) -> None:
        faces = self.apply(word, state).reshape(6, 16)
        if not (faces == faces[:, :1]).all():
            raise ValueError("failed full sticker replay")


class CentreInverse:
    """Reverse a search with uniform face centres, including the final change of hold."""

    def __init__(self, cube: Cube):
        self.cube = cube
        # Two ordered stickers on a corner or wing determine its rotation.
        membership = cube.raw[::3].T != np.arange(96)[:, None]
        same = (membership[:, None] == membership[None]).all(2)
        np.fill_diagonal(same, False)
        self.sites = np.flatnonzero(same.any(1))
        self.neighbours = same[self.sites].argmax(1)
        self.centres = np.flatnonzero(~same.any(1)).reshape(6, 4)
        painted = SOLVED[cube.frames]
        codes = 6 * painted[:, self.sites] + painted[:, self.neighbours]
        self.index = np.arange(len(self.sites))
        self.source = np.full((len(self.sites), 36), 96, dtype=np.uint8)
        self.source[self.index, codes] = cube.frames[:, self.sites]

    def invert(self, state: np.ndarray) -> np.ndarray:
        # A permutation inside a single face's centre block is invisible in
        # either direction. A centre split across faces would be ambiguous.
        centres = state[self.centres]
        colors = centres[:, 0]
        if (
            not (centres == colors[:, None]).all()
            or not (self.cube.colors == colors).all(1).any()
        ):
            raise ValueError("inversion needs six uniform centres in a valid frame")
        mapped = np.argsort(colors).astype(np.uint8)[state]
        codes = 6 * mapped[self.sites] + mapped[self.neighbours]
        source = self.source[self.index, codes]
        if not np.array_equal(np.sort(source), self.sites):
            raise ValueError("invalid wing or corner permutation")
        out = SOLVED.copy()
        out[source] = SOLVED[self.sites]
        return out

    def recover(self, state: np.ndarray, word: str) -> str:
        # If inverse(P) followed by W ends in rotation R, the forward
        # solution is R W^-1 R^-1. Relabel its turns without charging for R.
        cube = self.cube
        end = cube.apply(word, self.invert(state))
        if not (end == end[::16].repeat(16)).all():
            raise ValueError("inverse answer did not solve")
        frame = end[::16]
        result = []
        for token in reversed(word.split()):
            m = cube.names.index(token)
            face = int(frame[m // 3 % 6])
            result.append(cube.names[18 * (m // 18) + face * 3 + 2 - m % 3])
        answer = " ".join(result)
        cube.verify(state, answer)
        return answer


# A linear fingerprint for indexing only. The largest sum fits a signed int64.
WEIGHTS = np.random.default_rng(8149).integers(1, 1 << 53, size=96, dtype=np.int64)


def keys(states: np.ndarray) -> np.ndarray:
    return states @ WEIGHTS


class Finish:
    """All canonical paths from solved through radius r, with exact checks on hits."""

    def __init__(self, cube: Cube, radius: int):
        if not 0 <= radius <= 5:
            raise ValueError("radius must be 0..5")
        self.cube = cube
        self.radius = radius
        self.ids, self.codes = self.build()

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        # Store a path as 5 bits per move, most recent first on decode.
        states = SOLVED[None]
        codes = np.zeros(1, dtype=np.uint32)
        ids, words = [keys(states)], [codes]
        for depth in range(self.radius):
            children, paths = [], []
            for i in range(0, len(states), 2048):
                sub = codes[i : i + 2048]
                parent, move = np.nonzero(ALLOWED[(sub & 31).astype(int) - 1])
                child = states[i + parent[:, None], self.cube.perm[move]]
                code = (sub[parent] << 5) | (move.astype(np.uint32) + 1)
                ids.append(keys(child))
                words.append(code)
                if depth + 1 < self.radius:
                    children.append(child)
                    paths.append(code)
            if children:
                states, codes = np.concatenate(children), np.concatenate(paths)
        all_ids = np.concatenate(ids)
        order = np.argsort(all_ids, kind="stable")
        return all_ids[order], np.concatenate(words)[order]

    def match(self, states: np.ndarray) -> tuple[int, list[int]] | None:
        hashed = keys(states)
        pos = np.searchsorted(self.ids, hashed)
        hits = np.flatnonzero(self.ids[pos.clip(max=len(self.ids) - 1)] == hashed)
        best = None
        for row in hits:
            j = pos[row]
            while j < len(self.ids) and self.ids[j] == hashed[row]:
                state, code, tail = states[row], int(self.codes[j]), []
                while code:
                    m = int(INVERSE[(code & 31) - 1])
                    state = state[self.cube.perm[m]]
                    tail.append(m)
                    code >>= 5
                if np.array_equal(state, SOLVED):
                    if best is None or len(tail) < len(best[1]):
                        best = (int(row), tail)
                    if not tail:
                        return best
                    break
                j += 1
        return best
