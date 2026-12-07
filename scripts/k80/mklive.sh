#!/usr/bin/env bash
# Build the K80 live test image. See scripts/k80/README.md.
#
#   scripts/k80/mklive.sh [OUT.iso]        default: build/k80/k80-live.iso
#
# Needs Docker or Podman (K80_ENGINE=docker|podman to choose), and access to
# Docker Hub, Debian, Ubuntu, NVIDIA's CUDA archive and GitHub. Both stages
# run in linux/amd64 containers; on an Apple silicon Mac they are emulated.
# K80_CA_BUNDLE=FILE adds a CA bundle inside the containers, for networks
# that intercept TLS.
#
# The image holds NVIDIA's driver and CUDA runtime. Keep it to yourself:
# do not publish it.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$root/build/k80/k80-live.iso}
engine=${K80_ENGINE:-$(command -v docker || command -v podman || true)}
[ -n "$engine" ] || { echo "mklive.sh: needs docker or podman" >&2; exit 1; }

work=$root/build/k80/work
rm -rf "$work"
mkdir -p "$work" "$(dirname "$out")"
rev=$(git -C "$root" describe --always --dirty 2>/dev/null || echo unknown)

opts=(--rm --platform linux/amd64 -v "$here:/kit:ro" -v "$work:/work"
      -e "K80_SRC_REV=$rev" -e "HOST_UID=$(id -u)" -e "HOST_GID=$(id -g)")
if [ -n "${K80_CA_BUNDLE:-}" ]; then
    opts+=(-v "$K80_CA_BUNDLE:/etc/k80-ca.crt:ro" -e CURL_CA_BUNDLE=/etc/k80-ca.crt
           -e GIT_SSL_CAINFO=/etc/k80-ca.crt -e SSL_CERT_FILE=/etc/k80-ca.crt)
fi

echo "[mklive] stage 1: CUDA 11.4 samples for sm_37 (ubuntu:20.04)"
"$engine" run "${opts[@]}" ubuntu:20.04 bash /kit/stage-samples.sh
echo "[mklive] stage 2: kernel, driver 470, initramfs and ISO (debian:bookworm)"
"$engine" run "${opts[@]}" debian:bookworm bash /kit/stage-live.sh
mv "$work/k80-live.iso" "$out"
rm -rf "$work"
echo "[mklive] $out"
