"""Recurrent outer scorers with short-walk supervision, with and without the desktop estimate."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cost_model import features, prepare, train


def condition(x, hint):
    z = (hint.float() - 18) / 3
    token = torch.stack([z, z.abs(), z.square() / 4, torch.ones_like(z)], dim=1)
    return torch.cat([x, token.repeat(1, 32)[:, None, :]], dim=1)


def mixed(path, device, use_prior):
    real, dev, nroots, size = prepare(path, device)
    with np.load(path, allow_pickle=False) as t:
        if not (np.all(t["split"] < 2) and len(t["near_y"]) > 2048):
            raise ValueError("training and validation only")
        chunks = [
            torch.as_tensor(t[k], device=device)
            for k in ("near", "near_ends", "near_y")
        ]
        chunks[0] = features(chunks[0])
        chunks.insert(2, torch.zeros_like(chunks[2]))
        if use_prior:
            for split, part in enumerate([real, dev]):
                part[0] = condition(
                    part[0],
                    torch.as_tensor(t["hint"][t["split"] == split], device=device),
                )
            chunks[0] = condition(
                chunks[0], torch.as_tensor(t["near_hint"], device=device)
            )

        # Reserve the last 2,048 walk orbits for validation.
        def join(part, section):
            return [
                torch.cat([a, b[section]]) for a, b in zip(part, chunks, strict=True)
            ]

        return (
            join(real, slice(None, -2048)),
            join(dev, slice(-2048, None)),
            nroots,
            size,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("mix.npz"))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA with BF16 required for training")
    args.seed = 184004
    args.steps = 3072
    args.batch = 256
    args.out.mkdir(exist_ok=True, parents=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in ("wide", "prior"):
            train(
                args,
                mixed(args.data, "cuda", name == "prior"),
                name,
                128,
                2,
                minimum=0,
                extra=64,
            )
    torch.cuda.synchronize()
