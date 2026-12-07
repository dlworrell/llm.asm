# Target profile: NVIDIA Kepler GK210 (SM37)
# Target SKUs: Tesla K80 (102D), two GK210 GPUs per board
# Status: KERNEL PACK ONLY. Nothing runs on a K80 yet: no R470 driver path
#         (PORTING_SM37.md step 6) and no inference kernels (step 4).
# Notes:
#   - Kepler SASS is 64-bit instructions in 64-byte groups. kernels/sm37/ is
#     built by NASM with sass_sm37.inc; `make verify-sass` checks it with
#     tools/sass-toolchain --arch SM37 and, given NVDISASM, CUDA 11.4 nvdisasm,
#     the last release that supports sm_37.
#   - Kepler has no GSP; driver R470 runs RM on the CPU. No bare-metal driver yet.
#   - The K80 host is a Westmere Mac Pro (no AVX): host programs are built with
#     SSE2=1, and `make verify-sse2` checks them.
#   - See 00-engine/PORTING_SM37.md.

TARGET_NAME       := nvidia-gk210
GPU_VENDOR        := nvidia
GPU_ISA           := sm37
SASS_ARCH         := SM37
GPU_DRIVER        := nvidia_gk210
GSP_FIRMWARE      ?=
KERNEL_PACK       := kernels_sm37.o
SSE2              := 1
# The GPU engines and the legacy boot ISO use the SM86 pack and the R595/R610
# driver path. They are left out until steps 4 and 6 port them.
UNPORTED_BINS     := asm-llm-gpu qwen35 multi-arch asm-llm-gpu-os
