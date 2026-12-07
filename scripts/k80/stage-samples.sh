#!/bin/bash
# Stage 1 of mklive.sh, in an ubuntu:20.04 container: CUDA 11.4's
# deviceQuery, bandwidthTest and p2pBandwidthLatencyTest, built for sm_37
# only (no PTX), into /work/samples. CUDA 11.4 cannot parse the C library
# headers of newer distributions; Ubuntu 20.04 is one it supports.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends g++ make curl xz-utils ca-certificates git >/dev/null

# nvcc and the runtime, pinned by the SHA-256 in NVIDIA's redistrib_11.4.4.json
cuda=/opt/cuda114
mkdir -p "$cuda"
cd "$cuda"
base=https://developer.download.nvidia.com/compute/cuda/redist
curl -fsSL --retry 3 -O "$base/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-11.4.152-archive.tar.xz"
curl -fsSL --retry 3 -O "$base/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-11.4.148-archive.tar.xz"
sha256sum -c - <<'SUMS'
7250fc83b54f9089e67f3b506648fd8e70a9107baed968cb5de169c05831d5e5  cuda_nvcc-linux-x86_64-11.4.152-archive.tar.xz
36bd6f1ea8711f69405ebd0b26d1f791a6ef6eb01cc3f01ba4231eb8ec09c208  cuda_cudart-linux-x86_64-11.4.148-archive.tar.xz
SUMS
for t in cuda_nvcc-*.tar.xz cuda_cudart-*.tar.xz; do tar -xJf "$t" --strip-components=1; done

# The samples at tag v11.4.1, checked against its commit
src=/tmp/cuda-samples
git clone -q --depth 1 --branch v11.4.1 --filter=blob:none --no-checkout https://github.com/NVIDIA/cuda-samples "$src"
cd "$src"
[ "$(git rev-parse HEAD)" = ba04faaf7328dbcc87bfc9acaf17f951ee5ddcf3 ] || { echo "cuda-samples v11.4.1: unexpected commit" >&2; exit 1; }
git checkout -q HEAD -- Common Samples/deviceQuery Samples/bandwidthTest Samples/p2pBandwidthLatencyTest

out=/work/samples
mkdir -p "$out"
for s in deviceQuery bandwidthTest p2pBandwidthLatencyTest; do
    "$cuda/bin/nvcc" -Wno-deprecated-gpu-targets -O2 -I Common -L "$cuda/lib" \
        -gencode arch=compute_37,code=sm_37 -o "$out/$s" Samples/$s/$s.c*
done
{
    echo "cuda-samples: v11.4.1 ($(git rev-parse HEAD)), built for sm_37 only"
    "$cuda/bin/nvcc" --version | tail -n 2
    echo "cudart: 11.4.148"
    g++ --version | head -n 1
} >"$out/VERSIONS.txt"
chown -R "${HOST_UID:-0}:${HOST_GID:-0}" "$out"
