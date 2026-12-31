"""Compare the native app worker's modes on identical, previously unseen facelets."""

import argparse
import csv
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

FIELDS = [
    "size",
    "seed",
    "case",
    "mode",
    "moves",
    "request_ms",
    "search_ms",
    "last_deep",
    "last_wide",
    "facelets",
    "solution",
]


def call(proc, n, facelets, mode):
    job = {
        "max_size": 64,
        "size": n,
        "kind": "facelets",
        "input": facelets,
        "mode": mode,
    }
    start = time.perf_counter()
    proc.stdin.write(json.dumps(job) + "\n")
    proc.stdin.flush()
    for line in proc.stdout:
        if not line.startswith("@anycube "):
            continue
        event = json.loads(line.removeprefix("@anycube "))
        if event["event"] != "done":
            continue
        elapsed = round(1000 * (time.perf_counter() - start), 2)
        result = event["outcome"]
        if result["result"] != "solved":
            raise ValueError(result)
        turns = result["solution"].split()
        if len(turns) != result["length"]:
            raise ValueError("wrong move count")
        last_deep = max(
            (i for i, m in enumerate(turns, 1) if m[0].isdigit()), default=0
        )
        last_wide = max((i for i, m in enumerate(turns, 1) if "w" in m), default=0)
        return {
            "mode": mode,
            "moves": len(turns),
            "request_ms": elapsed,
            "search_ms": result["search_ms"],
            "last_deep": last_deep,
            "last_wide": last_wide,
            "facelets": facelets,
            "solution": result["solution"],
        }
    raise RuntimeError("worker closed the pipe")


def report(rows):
    for n in sorted({int(x["size"]) for x in rows}):
        groups: dict[str, dict[str, dict]] = {}
        for x in rows:
            if int(x["size"]) == n:
                groups.setdefault(x["mode"], {})[x["facelets"]] = x
        for mode, group in groups.items():
            baseline = groups["normal"]
            if set(baseline) != set(group):
                raise ValueError("unmatched cases")
            saved = [
                int(baseline[k]["moves"]) - int(v["moves"]) for k, v in group.items()
            ]
            ms = sorted(float(x["request_ms"]) for x in group.values())
            moves = [int(x["moves"]) for x in group.values()]
            print(
                n,
                mode,
                len(ms),
                round(statistics.mean(moves), 3),
                round(statistics.mean(ms) / 1000, 3),
                round(ms[(95 * len(ms) - 1) // 100] / 1000, 3),
                [sum((s > 0) - (s < 0) == d for s in saved) for d in [1, 0, -1]],
                flush=True,
            )


def panel(binary, proc, n, seed, count, modes, output):
    cmd = [
        binary,
        "scrambles",
        "--size",
        str(n),
        "--count",
        str(count + 1),
        "--length",
        str(7 * n * n),
        "--seed",
        str(seed),
    ]
    text = subprocess.check_output(cmd, text=True)
    scrambles = text.splitlines()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "moves.tsv"
        path.write_text(text)
        verify = [binary, "verify", "--size", str(n), path]
        states = subprocess.check_output(
            [*verify, "--facelets"], text=True
        ).splitlines()
        if len(states) != count + 1 or len(set(states)) != count + 1:
            raise ValueError("bad panel")
        replay = []
        rows = []
        for i, facelets in enumerate(states):
            # One request per mode on the warmup. For three-way panels
            # rotate the first mode so no mode always runs in the middle.
            offset = (i - 1) % len(modes)
            order = modes[offset:] + modes[:offset] if i else modes[::-1]
            for mode in order:
                r = call(proc, n, facelets, mode)
                replay.append(scrambles[i] + "\t" + r["solution"] + "\n")
                if i == 0:
                    print("warmup", n, mode, r["request_ms"], flush=True)
                    continue
                print(n, i, mode, r["moves"], r["request_ms"], flush=True)
                rows.append(dict(size=n, seed=seed, case=i, **r))
        path.write_text("".join(replay))
        result = subprocess.check_output(verify, text=True)
        if not result.startswith(f"{len(replay)} of {len(replay)} solved,"):
            raise ValueError(result)
        print(result.strip(), flush=True)
    with (output / f"local-{n}.tsv").open("w") as f:
        writer = csv.DictWriter(f, FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("panels", nargs="+", help="SIZE:COUNT pairs")
    parser.add_argument(
        "--generator", type=Path, help="use a common binary for scrambles and replay"
    )
    parser.add_argument("--seed", type=int, default=17340900)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--deep", action="store_true")
    choice.add_argument(
        "--only-normal", action="store_true", help="time a separate stock binary"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    modes = ["normal", "rapid"] + (["deep"] if args.deep else [])
    if args.only_normal:
        modes = ["normal"]
    with subprocess.Popen(
        [args.binary, "app", "--worker"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            for spec in args.panels:
                n, count = map(int, spec.split(":"))
                if not 4 <= n <= 64 or count < 1:
                    parser.error("use sizes 4..64 with at least one case")
                panel(
                    args.generator or args.binary,
                    proc,
                    n,
                    args.seed + n,
                    count,
                    modes,
                    args.output,
                )
        finally:
            assert proc.stdin
            proc.stdin.close()


if __name__ == "__main__":
    main()
