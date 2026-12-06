#!/bin/bash
# TEMPORARY diagnostic, removed before merge. Run from the dense directory after
# `make test-sse2-westmere`: which part of the host's Python stack faults under
# qemu-x86_64 -cpu Westmere, and on which instruction.
set -u
P=$(command -v python3)
DENSE=$PWD
DIAG=$(cd "$(dirname "$0")" && pwd)
W=$(mktemp -d)
cd "$W" || exit 1
probe() { ( ulimit -c unlimited; qemu-x86_64 -cpu Westmere "$@" >/dev/null 2>&1 ); echo "rc=$? :: ${*/#$P/python3}"; }
probe /bin/true
probe "$P" -I -S -c pass
probe "$P" -I -S -c 'import math'
probe "$P" -I -S -c 'import ctypes'
probe "$P" -c pass
probe "$P" -I -c "import ctypes; ctypes.CDLL('$DENSE/build/test-sampling.so')"
for cpu in Nehalem Westmere,+xsave SandyBridge,-avx IvyBridge,-avx,-f16c Haswell,-avx,-avx2,-fma,-f16c,-bmi1,-bmi2,-movbe; do
    ( ulimit -c 0; qemu-x86_64 -cpu "$cpu" "$P" -I -S -c pass >/dev/null 2>&1 ); echo "rc=$? :: -cpu $cpu python3 -I -S -c pass"
done
cands=$( {
    readlink -f "$P"
    ldd "$P" | awk '$2 == "=>" { print $3 } $1 ~ /ld-linux/ { print $1 }'
    mods=$("$P" -c 'import _ctypes, math; print(getattr(_ctypes, "__file__", "")); print(getattr(math, "__file__", ""))')
    echo "$mods"
    for m in $mods; do ldd "$m" | awk '$2 == "=>" { print $3 }'; done
    echo "$DENSE/build/test-sampling.so"
} 2>/dev/null | grep . | xargs -r readlink -f | sort -u )
echo "candidates: $(echo $cands)"
for c in "$W"/*.core; do
    [ -e "$c" ] || { echo "no core files"; break; }
    echo "== $(basename "$c")"
    python3 "$DIAG/sigill_core.py" "$c" $cands 2>&1
done
rm -rf "$W"
