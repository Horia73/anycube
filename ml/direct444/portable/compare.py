"""Check value and every policy output against a frozen PyTorch checkpoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cube import Cube
from learn import Net


def compare(args):
    scrambles = args.inputs.read_text().splitlines()
    if not scrambles:
        raise ValueError("at least one scramble is required")
    c = Cube(args.geometry)
    states = np.stack([c.apply(s) for s in scrambles])
    with torch.inference_mode():
        model = Net.load(args.checkpoint, "cpu", c).eval()
        value, policy = model(torch.from_numpy(states))
        reference = np.column_stack((value.numpy(), policy.numpy()))

    def check(label, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
        print(label, actual.shape, float(np.max(np.abs(actual - expected))))

    cmd = [args.binary.resolve(), "--model", args.model.resolve(), "--predict"]
    raw = subprocess.check_output(cmd, input=args.inputs.read_bytes())
    rows = [json.loads(line) for line in raw.splitlines()]
    check("Rust", np.array([r["output"] for r in rows]), reference)
    if args.onnx:
        import onnxruntime as rt

        session = rt.InferenceSession(
            str(args.onnx), providers=["CPUExecutionProvider"]
        )
        for n in sorted({1, len(states)}):
            y, policy_np = session.run(None, {"stickers": states[:n].astype(np.int64)})
            check("ONNX", np.column_stack((y, policy_np)), reference[:n])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["binary", "model", "checkpoint", "geometry", "inputs"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--onnx", type=Path)
    compare(parser.parse_args())
