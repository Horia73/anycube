"""Generate sticker permutations and subcube projections for outer block turns."""

import numpy as np
from five_stages import IDS, WINGS5

# Normal, screen-right and screen-down vectors in URFDLB order.
FACES = np.array(
    [
        [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
        [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
        [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
        [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
    ]
)


def rotate(x, axis):
    return np.outer(x @ axis, axis) - np.cross(axis, x)


def notation(i):
    depth, turn = divmod(i, 18)
    return (
        (str(depth + 1) if depth > 1 else "")
        + "URFDLB"[turn // 3]
        + ("w" if depth else "")
        + ("", "2", "'")[turn % 3]
    )


class Geometry:
    def __init__(self, n):
        if not 4 <= n <= 100:
            raise ValueError("supported sizes 4..100")
        self.n = n
        ix = np.arange(6 * n * n)
        face = ix // (n * n)
        self.home = face.astype(np.uint8)
        self.grid = ix.reshape(6, n, n)
        normal, right, down = FACES[face].transpose(1, 0, 2)
        points = (
            normal * n
            + right * (2 * (ix % n) + 1 - n)[:, None]
            + down * (2 * (ix // n % n) + 1 - n)[:, None]
        )
        perms = np.empty((18 * (n // 2), len(ix)), np.int32)
        frames = []
        for f, axis in enumerate(FACES[:, 0]):
            normals = rotate(normal, axis)
            pos = rotate(points, axis)
            nf = (normals @ FACES[:, 0].T).argmax(1)
            row = ((pos * FACES[nf, 2]).sum(1) + n - 1) // 2
            col = ((pos * FACES[nf, 1]).sum(1) + n - 1) // 2
            dest = nf * n * n + row * n + col
            frames.append(dest.argsort())
            for k in range(n // 2):
                start = 18 * k + 3 * f
                select = points @ axis > n - 3 - 2 * k
                p = ix.copy()
                p[dest[select]] = ix[select]
                perms[start : start + 3] = [p, p[p], p[p[p]]]
        self.perm = perms
        self.names = [notation(j) for j in range(len(perms))]
        rotations = [ix]
        seen = {tuple(face[:: n * n])}
        for p in rotations:
            for j in (1, 0, 2):
                a = p[frames[j]]
                key = tuple(face[a[:: n * n]])
                if key not in seen:
                    seen.add(key)
                    rotations.append(a)
        if len(rotations) != 24:
            raise ValueError("incomplete frame group")
        self.frames = np.stack(rotations)
        self.colors = self.frames[:, :: n * n] // (n * n)

    def project(self, k):
        """One wing orbit and a representative of the paired middle band."""
        n = self.n
        if not 1 <= k < n // 2:
            raise ValueError("invalid wing depth")
        slots = [0, k, (n - 1) // 2, n - 1 - k, n - 1]
        return self.grid[:, slots][:, :, slots].ravel()

    def word(self, indices):
        return " ".join(self.names[int(i)] for i in indices)

    def simplify(self, word):
        """Collect powers within a run of commuting turns on the same axis."""
        runs: list[dict[int, int]] = []
        for token in word.split():
            face, power = divmod(self.names.index(token), 3)
            if not runs or next(iter(runs[-1])) % 3 != face % 3:
                runs.append({})
            block = runs[-1]
            block[face] = (block.get(face, 0) + power + 1) % 4
            if block[face] == 0:
                del block[face]
            if not block:
                runs.pop()
        return self.word(3 * f + p - 1 for run in runs for f, p in run.items())

    def apply(self, word, state=None):
        x = self.home if state is None else state
        for move in word.split():
            x = x[self.perm[self.names.index(move)]]
        return x

    def verify(self, root, word):
        x = self.apply(word, root)
        n = self.n
        if (
            not (x == x[:: n * n].repeat(n * n)).all()
            or not (self.colors == x[:: n * n]).all(1).any()
        ):
            raise ValueError("full cube replay failed")

    def sign(self, x, k):
        a, b = x[self.project(k)[WINGS5]].T
        permutation = IDS[6 * a + b]
        if not np.array_equal(np.sort(permutation), np.arange(24)):
            raise ValueError("invalid wings")
        return int(np.triu(permutation[:, None] > permutation, 1).sum() % 2)
