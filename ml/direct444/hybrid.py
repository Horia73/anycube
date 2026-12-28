"""Use the direct network to choose frames or opening turns for the Rust 4x4 solver."""

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from cube import SOLVED, Cube
from learn import Net
from search import input_state


class Frames:
    """Rotations plus their left-right reflections. Frame 0 is the identity."""

    def __init__(self, cube: Cube):
        self.cube = cube
        mirror = np.arange(96).reshape(6, 4, 4)[[0, 4, 2, 3, 1, 5], :, ::-1].ravel()
        self.sources = np.concatenate((cube.frames, mirror[cube.frames]))
        faces = self.sources[:, ::16].astype(np.int64) // 16
        self.rename = np.argsort(faces, axis=1).astype(np.uint8)
        m = np.arange(36)
        power = np.where(np.arange(48)[:, None] < 24, m % 3, 2 - m % 3)
        self.back = m // 18 * 18 + faces[:, m // 3 % 6] * 3 + power
        self.forward = np.argsort(self.back, axis=1)
        # A wide move on the opposite side equals a canonical wide move
        # followed by a rotation. Derive that rotation on all 96 stickers.
        self.residual = {}
        for move in range(27, 36):
            equiv = cube.raw[move - 9][cube.frames]
            (rotation,) = np.flatnonzero((equiv == cube.raw[move]).all(1))
            self.residual[move] = int(rotation)

    def compact(self, word: str) -> str:
        """Merge commuting turns, including where an opening joins its continuation."""
        groups: list[dict[int, int]] = []
        frame = 0
        for name in word.split():
            move = int(self.back[frame, self.cube.names.index(name)])
            if move >= 27:
                frame = int(self.cube.compose[self.residual[move], frame])
                move -= 9
            face, power = divmod(move, 3)
            if not groups or next(iter(groups[-1])) % 3 != face % 3:
                groups.append({})
            current = groups[-1]
            current[face] = (current.get(face, 0) + power + 1) % 4
            if not current[face]:
                del current[face]
            if not current:
                groups.pop()
        moves = [
            self.cube.names[3 * f + p - 1] for group in groups for f, p in group.items()
        ]
        return " ".join(moves) if len(moves) < len(word.split()) else word

    def transform(self, state: np.ndarray, frame: int) -> np.ndarray:
        return self.rename[frame, state[self.sources[frame]]]

    def word(self, word: str, frame: int, *, undo: bool = False) -> str:
        mapping = (self.back if undo else self.forward)[frame]
        names = self.cube.names
        return " ".join(names[mapping[names.index(m)]] for m in word.split())

    @torch.inference_mode()
    def select(self, state: np.ndarray, model: Net) -> tuple[int, int]:
        candidates = []
        for i in range(1, 48):
            held = self.transform(state, i)
            candidates.append(held[self.cube.frames[self.cube.normalize(held)]])
        values, _ = model(torch.from_numpy(np.stack(candidates)))
        if not values.isfinite().all():
            raise ValueError("nonfinite frame scores")
        # Always one nonidentity rotation and one reflection, also in the control.
        return int(values[:23].argmin()) + 1, int(values[23:].argmin()) + 24

    def policy_inputs(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Relate each physical turn to its policy index in every network input."""
        inputs, fixes = [], []
        for i in range(48):
            held = self.transform(state, i)
            fix = self.cube.normalize(held)
            inputs.append(held[self.cube.frames[fix]])
            fixes.append(fix)
        m = self.forward[:, :27]
        inverse = np.argsort(self.cube.colors, axis=1)
        face = inverse[np.asarray(fixes)[:, None], m // 3 % 6]
        index = 3 * np.where(m < 18, face, 6 + face % 3) + m % 3
        return np.stack(inputs), index

    @torch.inference_mode()
    def policy(self, state: np.ndarray, model: Net) -> np.ndarray:
        inputs, index = self.policy_inputs(state)
        _, logits = model(torch.from_numpy(inputs))
        if not logits.isfinite().all():
            raise ValueError("nonfinite policy scores")
        prob = logits.softmax(1).numpy()
        return np.take_along_axis(prob, index, 1).mean(0)


def random_pair(rng: np.random.Generator) -> tuple[int, int]:
    return int(rng.integers(1, 24)), int(rng.integers(24, 48))


def facelets(state: np.ndarray) -> str:
    return "".join("URFDLB"[i] for i in state)


@dataclass(frozen=True)
class Trial:
    frame: int = 0
    turn: str = ""

    def position(self, f: Frames, state: np.ndarray) -> np.ndarray:
        return f.cube.apply(self.turn, f.transform(state, self.frame))

    def scramble(self, f: Frames, scramble: str) -> str:
        return (f.word(scramble, self.frame) + " " + self.turn).strip()

    def answer(self, f: Frames, state: np.ndarray, word: str) -> str:
        f.cube.verify(self.position(f, state), word)
        result = (self.turn + " " + f.word(word, self.frame, undo=True)).strip()
        f.cube.verify(state, result)
        return result


def trials_for(
    f: Frames,
    state: np.ndarray,
    model: Net | None,
    rng: np.random.Generator,
    openings: bool,
) -> list[Trial]:
    if not openings:
        pair = f.select(state, model) if model is not None else random_pair(rng)
        return [Trial(frame=i) for i in pair]
    score = f.policy(state, model) if model is not None else rng.random(27)
    order = np.argsort(-score, kind="stable")
    first = order[0]
    second = next(i for i in order if i // 3 % 3 != first // 3 % 3)
    return [Trial(turn=f.cube.names[i]) for i in (first, second)]


def single(args: argparse.Namespace, frames: Frames, model: Net) -> None:
    state = input_state(args, frames.cube)
    if np.array_equal(frames.cube.start(state)[0], SOLVED):
        print()
        return

    def solve(trial: Trial) -> str:
        current = trial.position(frames, state)
        if np.array_equal(frames.cube.start(current)[0], SOLVED):
            answer = ""
        else:
            answer = subprocess.check_output(
                [
                    args.anycube,
                    "solve",
                    "--state",
                    facelets(current),
                    "--mode",
                    "normal",
                ],
                text=True,
            ).strip()
        word = trial.answer(frames, state, answer)
        if args.compact:
            word = frames.compact(word)
            frames.cube.verify(state, word)
        print(f"{trial}, {len(word.split())} OBTM", file=sys.stderr)
        return word

    best = solve(Trial())
    if len(best.split()) > args.retry_above:
        rng = np.random.default_rng(0)
        extra = trials_for(frames, state, model, rng, args.openings)
        if args.both:
            extra.extend(trials_for(frames, state, model, rng, True))
        for trial in extra:
            word = solve(trial)
            if len(word.split()) < len(best.split()):
                best = word
    print(best)


def batch(args: argparse.Namespace, frames: Frames, model: Net | None) -> None:
    scrambles = args.inputs.read_text().splitlines()
    if not scrambles or any(not s.strip() or "\t" in s for s in scrambles):
        raise ValueError("expected one scramble per line without references")
    rng = np.random.default_rng(args.control)
    trials = []
    for case, scramble in enumerate(scrambles):
        state = frames.cube.apply(scramble)
        for trial in trials_for(frames, state, model, rng, args.openings):
            trials.append((case, trial, trial.scramble(frames, scramble), state))
    with tempfile.TemporaryDirectory() as root:
        source, out = Path(root) / "inputs.txt", Path(root) / "out.tsv"
        source.write_text("".join(item[2] + "\n" for item in trials))
        subprocess.run(
            [
                args.anycube,
                "bench",
                source,
                "--parallel",
                "--mode",
                "normal",
                "--out",
                out,
            ],
            check=True,
        )
        results = out.read_text().splitlines()
    records = []
    for i, (trial_result, trial_info) in enumerate(zip(results, trials, strict=True)):
        case, trial, scramble, state = trial_info
        fields = trial_result.split("\t")
        held = trial.position(frames, state)
        if (
            int(fields[0]) != i
            or fields[7] != facelets(held)
            or int(fields[5]) != len(fields[8].split())
            or not np.array_equal(held, frames.cube.apply(scramble))
        ):
            raise ValueError(f"unmatched trial {i}")
        word = trial.answer(frames, state, fields[8])
        choice = {"turn": trial.turn} if trial.turn else {"frame": trial.frame}
        records.append(json.dumps({"case": case, **choice, "solution": word}))
    args.out.write_text("\n".join(records) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--anycube", type=Path, required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model", type=Path)
    selection.add_argument(
        "--control", type=int, help="random seed for equal-call comparison"
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", type=Path)
    source.add_argument("--scramble")
    source.add_argument("--state")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--compact",
        action="store_true",
        help="merge commuting turns before comparing single-cube solutions",
    )
    p.add_argument(
        "--retry-above",
        type=int,
        default=0,
        help="single position only, run the extra searches if the normal answer is longer than N",
    )
    variants = p.add_mutually_exclusive_group()
    variants.add_argument(
        "--openings",
        action="store_true",
        help="try policy-selected first moves on different axes",
    )
    variants.add_argument(
        "--both", action="store_true", help="for a single cube, try frames and openings"
    )
    args = p.parse_args()
    if args.retry_above < 0:
        p.error("--retry-above must be nonnegative")
    if args.inputs and (args.both or args.retry_above or args.compact):
        p.error(
            "use separate frame and opening runs on selected inputs for batch measurements"
        )
    if (args.inputs is None) != (args.out is None):
        p.error("--inputs requires --out and vice versa")
    if args.inputs is None and args.control is not None:
        p.error("--control is for paired batch experiments")
    torch.set_num_threads(2)
    frames = Frames(Cube(args.geometry))
    model = Net.load(args.model, "cpu", frames.cube) if args.model else None
    if args.inputs:
        batch(args, frames, model)
    elif model is not None:
        single(args, frames, model)


if __name__ == "__main__":
    main()
