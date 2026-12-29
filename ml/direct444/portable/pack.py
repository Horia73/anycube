"""Package CPU binaries, both networks, licenses, and optional native tables."""

import argparse
import os
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

SOURCE = Path(__file__).resolve().parent
BINS = {
    "cube444-x86_64-pc-windows-gnu.exe": "cube444.exe",
    "cube444-macos": "cube444-macos",
    "cube444-x86_64-unknown-linux-musl": "cube444-linux-x64",
    "cube444-aarch64-unknown-linux-gnu": "cube444-linux-arm64",
}
TABLES = [
    "centres-exact",
    "cube333",
    "pairing",
    "phase1-333",
    "phase2-333",
    "phase2",
    "phase3-centres",
    "slice-exact",
    "stage-fb",
    "stage-rl",
    "stage-ud",
    "tail444-eight",
]
WINDOWS = r"""@echo off
cd /d "%~dp0"
cube444.exe {mode} %*
if errorlevel 1 pause
"""
UNIX = """#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -s):$(uname -m)" in
  Darwin:*) exe=cube444-macos ;;
  Linux:x86_64) exe=cube444-linux-x64 ;;
  Linux:aarch64|Linux:arm64) exe=cube444-linux-arm64 ;;
  *) echo "Unsupported platform" >&2; exit 1 ;;
esac
test -x "$exe" || chmod u+x "$exe"
exec "./$exe" {mode} "$@"
"""


def licenses(z):
    z.write(SOURCE.parents[2] / "LICENSE", "Cube444/LICENSE")
    cargo = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    registry = cargo / "registry" / "src"
    for package in tomllib.loads((SOURCE / "Cargo.lock").read_text())["package"]:
        if "source" not in package:
            continue
        name = f"{package['name']}-{package['version']}"
        folder = next(registry.glob(f"*/{name}"))
        notices = sorted(f for f in folder.glob("LICENSE*") if f.is_file())
        if not notices:
            raise FileNotFoundError(f"missing license for {name}")
        for f in notices:
            z.write(f, f"Cube444/licenses/{name}/{f.name}")


def assemble(folder, out, tables=False):
    with ZipFile(out, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        if tables:
            for name in TABLES:
                f = folder / "tables" / f"{name}.bin"
                z.write(f, "Cube444/tables/" + f.name)
        append_files(z, folder, tables)


def append_files(z, folder, tables):
    mode = "" if tables else "--direct"
    licenses(z)
    for src, name in BINS.items():
        z.write(folder / src, "Cube444/" + name)
    for model in ["outer.c4m", "full.c4m"]:
        z.write(folder / "models" / model, "Cube444/models/" + model)
    z.write(SOURCE / "START.txt", "Cube444/START.txt")
    z.writestr(
        "Cube444/Windows.cmd",
        WINDOWS.format(mode=mode).replace("\n", "\r\n"),
    )
    for name in ["Mac.command", "Linux.sh"]:
        info = ZipInfo("Cube444/" + name)
        info.create_system = 3
        info.external_attr = 0o100755 << 16
        z.writestr(info, UNIX.format(mode=mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    assemble(args.folder, args.archive, args.tables)
