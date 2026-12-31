"""Run all selectors on each root on one GPU, with balanced order and resumable output."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from nx_hybrid import VARIANT

OPTIONS = {
    "fixed": "compact",
    "random": "broad,compact,random",
    "geometry": "broad,compact,geometry",
    "compact": "broad,compact",
}


def schedule(first, end):
    modes = list(OPTIONS)
    for i in range(first, end):
        offset = i % len(modes)
        for key in modes[offset:] + modes[:offset]:
            yield i, key


def split_records(n, shards):
    """Keep the original order as evidence and check every attempted root."""
    split: dict[str, list[str]] = {k: [] for k in OPTIONS}
    expected = 0
    for (first, end), file in shards:
        if first != expected or not first < end <= 4:
            raise ValueError("non-contiguous range")
        for (i, key), line in zip(
            schedule(first, end), file.read_text().splitlines(), strict=True
        ):
            row = json.loads(line)
            cfg = row["config"]
            if (
                cfg["inputs"] != f"staged{n}"
                or cfg["nx"] != OPTIONS[key]
                or row["case"] != i
            ):
                raise ValueError("mismatched ordering or selector")
            split[key].append(line)
        expected = end
    if expected != 4:
        raise ValueError("missing roots")
    return split


def run(n, first, end, out):
    if not (n in (13, 23) and 0 <= first < end <= 4):
        raise ValueError("use a non-empty range from the four cases")
    existing = out.read_text().splitlines() if out.is_file() else []
    plan = list(schedule(first, end))
    if len(existing) > len(plan):
        raise ValueError("extra trial")
    with tempfile.TemporaryDirectory() as work:
        for idx, (i, key) in enumerate(plan):
            path = Path(work) / f"{idx}.jsonl"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("n_solve.py")),
                "--inputs",
                f"staged{n}",
                "--variant",
                VARIANT,
                "--nx",
                OPTIONS[key],
                "--width",
                "65536",
                "--keep",
                "2048",
                "--restarts",
                "4",
                "--first",
                str(i),
                "--count",
                str(i + 1),
                "--out",
                str(path),
            ]
            if idx < len(existing):
                path.write_text(existing[idx] + "\n")
                subprocess.run([*cmd, "--audit"], check=True)
                continue
            subprocess.run(cmd, check=True)
            [line] = path.read_text().splitlines()
            row = json.loads(line)
            if row["config"]["nx"] != OPTIONS[key] or row["case"] != i:
                raise ValueError("trial out of order")
            with out.open("a") as out_file:
                print(line, file=out_file)
            print("paired", n, i, key, row["moves"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("first", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    cfg = parser.parse_args()
    run(cfg.n, cfg.first, cfg.end, cfg.out)
