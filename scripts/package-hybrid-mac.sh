#!/bin/bash
# Build a separate local app from the native anycube binary and the trained
# outer-turn network. Never overwrite the installed release or another app.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 anycube outer-v1.bin 'AnyCube Hybrid.app' [local-tables-dir]" >&2
    exit 2
fi
binary=$1
model=$2
dest=$3
tables=${4:-}
[[ "$(uname -s)" == Darwin && -x "$binary" && -f "$model" && "$dest" == *.app ]] || exit 2
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Destination already exists: $dest" >&2
    exit 1
fi
mkdir -p "$(dirname "$dest")"
scratch=$(mktemp -d "$(dirname "$dest")/.hybrid.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
HOME="$(cd "$scratch" && pwd)" "$binary" app --install > /dev/null
app="$scratch/Applications/anycube.app"
cp "$model" "$app/Contents/Resources/outer-v1.bin"
python3 - "$app" "$tables" <<'PY'
import plistlib
import sys
from pathlib import Path

contents = Path(sys.argv[1]) / "Contents"
model = contents / "Resources/outer-v1.bin"
with model.open("rb") as f:
    if f.read(8) != b"ACOUT01\0" or model.stat().st_size != 25159764:
        raise SystemExit("Incorrect model format")
info = contents / "Info.plist"
data = plistlib.loads(info.read_bytes())
data.update(CFBundleName="AnyCube Hybrid", CFBundleDisplayName="AnyCube Hybrid",
            CFBundleIdentifier="local.anycube.hybrid")
if sys.argv[2]:
    cache = Path(sys.argv[2]).resolve(strict=True)
    if not cache.is_dir():
        raise SystemExit("Expected a solver table directory")
    data["AnyCubeTables"] = str(cache)
info.write_bytes(plistlib.dumps(data))
PY
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"
mv "$app" "$dest"
echo "$dest"
