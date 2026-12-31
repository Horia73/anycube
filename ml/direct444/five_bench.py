"""Evaluate the same direct 5x5 search for every model, with strict replay."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from five import HOME, Five, Net5
from five_search import Index


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(row, cube, roots, case, config):
    if (
        case >= len(roots)
        or row["case"] != case
        or row["config"] != config
        or row["id"] != hashlib.sha256(roots[case].tobytes()).hexdigest()
        or set(row["results"]) != set(config["models"])
    ):
        raise ValueError("inconsistent experiment or case order")
    for result in row["results"].values():
        word = result["word"]
        if word is None:
            if result["moves"] is not None:
                raise ValueError("unverified length")
        else:
            if (
                len(word.split()) != result["moves"]
                or result["moves"] > config["limit"]
            ):
                raise ValueError("invalid length")
            cube.verify(roots[case], word)


def run(args):
    cube = Five(args.geometry)
    roots = np.load(args.inputs, allow_pickle=False)
    if (
        roots.dtype != np.uint8
        or roots.shape != (len(roots), 150)
        or (roots[:, 12::25] != HOME[12::25]).any()
        or not (np.sort(roots, axis=1) == HOME).all()
    ):
        raise ValueError("invalid inputs")
    paths = {Path(p).stem: p for p in args.models}
    if not paths or len(paths) != len(args.models):
        raise ValueError("distinct model names required")
    config = {
        "width": args.width,
        "limit": args.limit,
        "radius": args.radius,
        "style": args.style,
        "inputs": digest(args.inputs),
        "geometry": digest(args.geometry),
        "models": {name: digest(path) for name, path in paths.items()},
    }
    start = 0
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            check(json.loads(line), cube, roots, start, config)
            start += 1
    if args.audit:
        if start != len(roots):
            raise ValueError("incomplete audit")
        print("verified", start, "cases")
        return
    if not torch.cuda.is_available():
        raise SystemExit("use CUDA")
    begin = time.monotonic()
    index = Index(cube, "cuda", args.radius)
    models = {}
    for name, path in paths.items():
        net = Net5.load(cube, path, "cuda")
        net.bfloat16()
        models[name] = net
        with torch.inference_mode():
            net(index.home.expand(args.width, -1))
    torch.cuda.synchronize()
    print(
        torch.cuda.get_device_name(),
        "index",
        len(index.keys),
        "setup",
        time.monotonic() - begin,
        config,
        flush=True,
    )
    with args.out.open("a") as out:
        for i in range(start, len(roots)):
            results = {}
            names = list(models)
            for name in names[::-1] if i % 2 else names:
                t = time.monotonic()
                stats = index.solve(
                    models[name], roots[i], args.width, args.limit, args.style
                )
                torch.cuda.synchronize()
                stats["seconds"] = time.monotonic() - t
                results[name] = stats
            row = {
                "case": i,
                "id": hashlib.sha256(roots[i].tobytes()).hexdigest(),
                "config": config,
                "results": results,
            }
            check(row, cube, roots, i, config)
            print(json.dumps(row), file=out, flush=True)
            print(
                i,
                {
                    k: (
                        r["moves"],
                        round(r["seconds"], 3),
                        *[
                            r.get(m)
                            for m in (
                                "axes",
                                "centres",
                                "split",
                                "combined",
                                "stickers",
                            )
                        ],
                    )
                    for k, r in results.items()
                },
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["pure.npz", "mix.npz"])
    parser.add_argument("--width", type=int, default=16384)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--radius", type=int, default=4)
    parser.add_argument("--style", default="blend")
    parser.add_argument("--inputs", type=Path, default=Path("roots.npy"))
    parser.add_argument("--geometry", type=Path, default=Path("geometry.json"))
    parser.add_argument("--out", type=Path, default=Path("answers.jsonl"))
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
