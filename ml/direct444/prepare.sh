#!/usr/bin/env bash
# Build the independent verifier and stage only public experiment inputs.
set -eu
cd "$(dirname "$0")/../.."
work=target/direct444
mkdir -p "$work"
cargo build --locked --release --no-default-features --bin anycube
cargo run --quiet --locked --no-default-features --example direct444 > "$work/geometry.json.new"
mv "$work/geometry.json.new" "$work/geometry.json"
export PYTHONDONTWRITEBYTECODE=1
python ml/direct444/prepare.py --out "$work" --count 100
python -m unittest discover -s ml/direct444
COPYFILE_DISABLE=1 tar -czf "$work/bundle.tar.gz" -C ml/direct444 cube.py learn.py search.py rounds.py \
    -C ../../target/direct444 geometry.json long.txt walk8.txt walk12.txt walk16.txt walk20.txt \
    walk24.txt walk28.txt walk32.txt walk36.txt
