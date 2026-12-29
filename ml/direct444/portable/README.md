# Offline 4×4×4 solver

This Rust worker runs the complete FP32 checkpoints on a CPU. Both binary
archives contain the same networks and executables. They work offline
without Python, a GPU or a numerical library installation. Extract the
whole folder before opening the launcher.

| Archive | Contents and default behavior |
|---|---|
| Cube444-Full.zip | Launches the hybrid search. Includes the 12 large search tables. Allow about 5.1 GB of extracted space in addition to the download. |
| Cube444-Portable.zip | Launches the full 96-sticker model directly. Skips the disk tables. |
| Cube444-ONNX.zip | Two FP32 graphs, geometry and a [scoring example](ONNX.md) for other applications. |

| Platform | Launcher | Standalone executable |
|---|---|---|
| Windows x64 | `Windows.cmd` | `cube444.exe` |
| macOS Intel or Apple Silicon | `Mac.command` | `cube444-macos` |
| Linux x86-64 | `sh Linux.sh` | `cube444-linux-x64` (static musl) |
| Linux ARM64 | `sh Linux.sh` | `cube444-linux-arm64` (glibc) |

The binaries are local research builds without a commercial signing
certificate or notarization. See the [Romanian quick start](START.txt)
and [verification report](../../../bench/direct444-portable.md).
The ZIPs, tables and weights are local build outputs outside Git.

## Requests

Enter one scramble per line, or supply 96 URFDLB facelets in face order
and row-major order. Type `quit` to exit. With piped input, the worker
flushes one JSON object per line. Wait for `ready` on stderr before timing.
Keep the process alive between cubes. Examples from the extracted folder
on Linux x86-64 follow.

```sh
sh Linux.sh
./cube444-linux-x64 --direct --scramble "Uw R F2 Rw U2 B' Dw R'"
./cube444-linux-x64 --direct --width 1024 --ms 3500 --scramble "Rw F U"
./cube444-linux-x64 --direct --predict --scramble "R U F2"
```

With a standalone executable, the default is always hybrid. It prefers
`tables/` beside the binary and honors `ANYCUBE_TABLES`. Missing tables
are generated on first use, which can take a long time. Even with the
packaged tables the worker may cache a small auxiliary file. Models
default to `models/outer.c4m` and `models/full.c4m` relative to the
executable. Use `--model FILE` for another compatible checkpoint.

- The hybrid search ranks up to 12,500 reductions using the 6,379,036
  parameter outer model on each state and its inverse. A bounded native
  search and a neural beam compete on those positions. The worker keeps
  a verified answer and aims to release it within 3.72 seconds. It waits
  longer if there is no verified answer. CPU, memory pressure and operating
  system scheduling affect both time and length.
- `--direct` uses the full 54,112,284 parameter Varied network. A beam of
  width 1,024 by default searches all 27 OBTM actions, including wide
  turns, with a five-turn reverse index built in RAM. It can try three
  orientations and returns the first successful attempt. `--ms` applies
  across all attempts, with checks between layers. The default has no
  time budget. A miss returns `solution: null`. A solved cube returns an
  empty string. All non-null solutions pass physical replay.
- `--predict` emits the value followed by all 27 policy logits for the
  supplied frame. Add `--direct` to select the full model. Neither search
  tables nor orientation normalization are used for raw prediction.

## Optional 208,887,836 parameter checkpoint

The [Scale experiment](../../../bench/direct444-pieces.md) tested a wider
network with the same input and action spaces. The optional
`scale/scale.c4m` and `scale/scale.onnx` files are separate from the
archives. With the full folder extracted you can switch models without
replacing the defaults. For example, on Windows use

```powershell
.\cube444.exe --direct --model .\scale\scale.c4m
```

For the Python example, use the Scale graph as `full.onnx` in a separate
copy of the ONNX folder. The same export and comparison commands below
also work with the Scale checkpoint. This model takes about four times
as much space as Varied. Its previous GPU test showed no clear improvement
over Wide, so the binary archives use Varied.

## Rebuild and verify

Run these commands from the repository root with recent stable Rust.
A native release uses Rayon with matrixmultiply on Linux and Windows.
On macOS it uses Accelerate for FP32 matrix products. The feature
`generic-cpu` exercises the portable implementation on the same host.

```sh
src=ml/direct444/portable
manifest="$src/Cargo.toml"
cargo build --manifest-path "$manifest" --release --locked
cargo test --manifest-path "$manifest" --release --locked
cargo test --manifest-path "$manifest" --release --locked --features generic-cpu
cargo clippy --manifest-path "$manifest" --release --locked --all-targets -- -D warnings
```

To convert existing checkpoints, use Python 3.12 with NumPy and ONNX.
Obtain the geometry via [input preparation](../README.md#reproduce-the-input-bundle).
Set `FULL` to the [Varied checkpoint](../NO_REDUCTION.md) and `OUTER` to
the [outer checkpoint](../README.md). No training is involved. Skip the
export steps when using the packaged models.

```sh
src=ml/direct444/portable
d=ml/direct444/runs/portable
g=target/direct444/geometry.json
mkdir -p "$d/models" "$d/onnx"
python "$src/export.py" "$FULL" "$d/models/full.c4m" --geometry "$g"
python "$src/export.py" "$OUTER" "$d/models/outer.c4m"
python "$src/export_onnx.py" "$FULL" "$d/onnx/full.onnx" --geometry "$g"
python "$src/export_onnx.py" "$OUTER" "$d/onnx/outer.onnx"
cp "$src/predict_onnx.py" "$src/ONNX.md" ml/direct444/cube.py LICENSE "$g" "$d/onnx/"
python -m zipfile -c "$d/Cube444-ONNX.zip" "$d/onnx"
```

For parity checks also install CPU PyTorch and ONNX Runtime. Use a
short file containing one scramble per line.

```sh
bin="$src/target/release/cube444"
python "$src/compare.py" --binary "$bin" --inputs samples.txt --geometry "$g" \
  --checkpoint "$FULL" --model "$d/models/full.c4m" --onnx "$d/onnx/full.onnx"
python "$src/compare.py" --binary "$bin" --inputs samples.txt --geometry "$g" \
  --checkpoint "$OUTER" --model "$d/models/outer.c4m" --onnx "$d/onnx/outer.onnx"
```

For redistribution, place the native executables in `$d` under the input
names in [pack.py](pack.py). Use `x86_64-pc-windows-gnu`,
`x86_64-unknown-linux-musl`, `aarch64-unknown-linux-gnu` and a universal
macOS binary made with `lipo -create` from the two Apple targets.
Build the hybrid tables once with the worker and set `ANYCUBE_TABLES`
to the absolute path of `$d/tables`. The worker enables the optional
`tail8` feature. The packer reads dependency licenses from Cargo's
source cache.

```sh
python "$src/pack.py" "$d" "$d/Cube444-Portable.zip"
python "$src/pack.py" "$d" "$d/Cube444-Full.zip" --tables
```
