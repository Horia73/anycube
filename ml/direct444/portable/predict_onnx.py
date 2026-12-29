"""Score a 4x4 scramble in the network frame and map logits back to physical moves."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as rt

HERE = Path(__file__).resolve().parent
if not (HERE / "cube.py").exists():
    sys.path.insert(0, str(HERE.parent))
from cube import Cube


def predict(folder: Path, scramble: str, outer: bool):
    cube = Cube(folder / "geometry.json")
    state = cube.apply(scramble)
    if outer:
        if any(cube.names.index(m) >= 18 for m in scramble.split()):
            raise ValueError("use outer turns only for this outer-network example")
        normalized, frame = state, 0
    else:
        normalized, frame = cube.start(state)
    model = folder / ("outer.onnx" if outer else "full.onnx")
    session = rt.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    value, logits = session.run(
        ["value", "policy"], {"stickers": normalized[None].astype(np.int64)}
    )
    actions = cube.names[:18] if outer else [cube.format([i], frame) for i in range(27)]
    return {
        "value": float(value[0]),
        "logits": {m: float(score) for m, score in zip(actions, logits[0])},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scramble")
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--outer", action="store_true")
    args = parser.parse_args()
    print(json.dumps(predict(args.folder, args.scramble, args.outer), indent=2))
