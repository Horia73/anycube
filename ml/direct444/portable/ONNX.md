# The 4×4×4 networks

Both ONNX files contain full FP32 weights, the input encoder and both heads.
They return scores. For verified solutions use the bundled CPU executables
in Cube444-Full or Cube444-Portable.

## Run the example

Unpack the ONNX archive. With Python 3.12 in the extracted directory, run

```sh
python -m pip install numpy onnxruntime
python predict_onnx.py "Dw R F2 Rw U2 B' Dw R'"
python predict_onnx.py --outer "R U2 R' F2"
```

The example normalizes the full-cube position, then prints the predicted
value and one raw logit per available action in the original physical
orientation. Each label is for a **single** next turn. Recompute the
orientation for each new state. The outer example accepts outer turns
from solved to ensure it is operating on a reduced cube.

## Contract

The graphs use opset 17. Pass `stickers` as an int64 array of shape
`[batch, 96]`. The six faces appear in URFDLB order, each row by row from
top left, viewed from outside. The six colors use the same order, numbered
0 through 5. Outputs are FP32 `value` of shape `[batch]` and `policy` of
shape `[batch, 27]`. The value is a learned estimate with its scale already
restored. It gives no proof of distance. The policy contains logits before
softmax.

- `full.onnx` uses the 54,112,284-parameter Varied checkpoint. Before
  evaluation, rotate each input so that stickers 60, 76 and 95 (zero based)
  carry D, L and B in that order. This fixes the DBL corner. The 27 actions
  use U, R, F, D, L, B, Uw, Rw and Fw, each with a clockwise quarter turn,
  half turn and inverse quarter turn in that order. After applying a turn,
  restore the DBL frame. See `Cube.start`, `Cube.perm` and `Cube.format` in
  `cube.py` for normalization, transitions and output relabeling.
- `outer.onnx` uses 6,379,036 parameters. Its inputs are reduced 4×4×4
  positions with centers in the home frame, paired wings and valid 3×3×3
  parity. Use only the first 18 logits. Keep the center frame fixed.

For comparison with the native worker, `--predict` reads the supplied
position as given. Use the same orientation for the worker and ONNX.
