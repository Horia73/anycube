#!/bin/bash
# Launcher for a local build. Use the project cache so that a second 6 GiB
# set of tables is not generated just because Finder used a different cwd.
set -eu
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
root="$(CDPATH= cd -- "$here/../.." && pwd)"
bin="$here/runs/early/early444"
profile="${1:-quality}"
case "$profile" in
    quality|rapid|normal) ;;
    *) echo "Use early.command [quality|rapid|normal]" >&2; exit 2 ;;
esac
export ANYCUBE_TABLES="${ANYCUBE_TABLES:-$root/tables}"
export ANYCUBE_NEURAL="${ANYCUBE_NEURAL:-$here/runs/early/outer-v1.bin}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
if ! test -x "$bin" || { test "$profile" != normal && ! test -f "$ANYCUBE_NEURAL"; }; then
    echo "Missing local solver or weights. See bench/direct444-early.md." >&2
    exit 1
fi
if test -t 0; then
    echo "4×4×4  ·  $profile" >&2
    echo "Lipește câte o amestecare pe linie și apasă Enter. Ctrl-D pentru a închide." >&2
fi
exec "$bin" solve "$profile"
