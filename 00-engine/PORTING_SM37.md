# NVIDIA Kepler (`sm37` / Tesla K80, PCI `10de:102d`) Port Plan

**Status: plan, not started.** Nothing in this document has run on K80 hardware yet. Class numbers marked *header* are confirmed against NVIDIA's [`open-gpu-doc`](https://github.com/NVIDIA/open-gpu-doc) class headers; items marked *verify* are not yet confirmed. Both must still be confirmed on the card before code depends on them.

Target system: four Tesla K80 boards (eight GK210 GPUs, 8 × 12 GiB) in a Cubix Xpander Desktop Elite Gen3, attached to an Apple Mac Pro 5,1 (two Westmere-EP Xeons, PCIe 2.0) that runs Proxmox VE. All eight GPUs are passed through with VFIO to one Linux guest. That guest is the machine every step below runs on.

---

## 1. Why this is a port, not a new SKU row

The K80 differs from the `sm86`/`sm89` targets in every layer that `PORTING_GPU.md` lists:

| Layer | `sm86` / `sm89` (today) | `sm37` / GK210 (K80) |
|---|---|---|
| Host CPU baseline | AVX2 + FMA + F16C | **SSE4.2 only.** Westmere has no AVX, AVX2, FMA or F16C. |
| Driver | R595 / R610, open kernel modules | **R470** (470.256.02 is the last branch that supports Kepler). Older than the open kernel modules, so the ioctl structures cannot be read from `open-gpu-kernel-modules`. |
| GSP | Required (`gsp_ga10x.bin`) | **None.** Kepler has no GSP; the driver runs RM on the CPU. |
| Work submission | `TURING_USERMODE_A` (`0xC461`) BAR0 doorbell | **No doorbell class.** Submission writes `GPPut` in the channel's USERD, at offset `0x8C` (*header*: `cla16f.h`), the same offset `nvrm.asm` uses today. How R470 maps USERD to the CPU is *verify*. |
| GPFIFO class | `0xC56F` | `KEPLER_CHANNEL_GPFIFO_B` `0xA16F` (*header*: `classes/host/cla16f.h`) |
| Compute class | `0xC7C0` / `0xC9C0` | `KEPLER_COMPUTE_B` `0xA1C0` (*header*: `classes/compute/cla1c0.h`) |
| Copy class | `0xC7B5` | `KEPLER_DMA_COPY_A` `0xA0B5` (*header*: `classes/dma-copy/cla0b5.h`) |
| QMD | v03_00, 256 B | **QMD v00_06** (*header*: `classes/compute/cla1c0qmd.h`, `NVA1C0_QMDV00_06_*`; e.g. `PROGRAM_OFFSET` bits 287:256, `CONSTANT_BUFFER_ADDR_LOWER(i)` from bit 928). Confirm against a captured R470 launch. |
| SASS encoding | 128-bit instructions with inline scheduling | **64-bit instructions**, plus one 64-bit scheduling control word ahead of every seven instructions |
| Matrix hardware | HMMA / IMMA Tensor Cores | **None.** No Tensor Cores, no `DP4A`, no native FP16 arithmetic. FP32 `FFMA` only. |
| Per-GPU memory | up to 24 GiB, 936 GB/s (3090) | 12 GiB GDDR5, 240 GB/s; 8 GPUs = 96 GiB |
| Interconnect | one GPU | 8 GPUs share **one PCIe 2.0 x16 uplink** (~6–8 GB/s). No NVLink. Peer-to-peer is unlikely to work inside the VFIO guest. |

The OS shell, TUI, GGUF streamer and HAL contract stay. Everything under them is new: an SSE host baseline, an R470 driver path, a Kepler SASS toolchain and a Kepler kernel pack.

---

## 2. Order of work

Each step is one focused PR (see `CONTRIBUTING.md`). Steps 1–4 need no GPU power and can start now. Steps 5 onward need the hardware gate in §6 cleared.

### Step 1 — Host baseline without AVX (`00-engine`)

Today `SSE2=1` covers the CPU-only OS build (`make os`), and the top-level Makefile refuses `MODEL_ARCH=qwen35` with `SSE2=1`. The GPU engine's host code has no SSE path:

| File | AVX use | Needed |
|---|---|---|
| `kernels/sm86/dense/gguf_loader.asm` | 23 `ymm` uses, `vcvtph2ps` (F16C) | SSE2 copy and an F16→F32 conversion without F16C |
| `kernels/sm86/multi-arch/gguf_loader.asm` | 19 `ymm` uses, `vcvtph2ps` | same |
| `kernels/sm86/dense/nvrm.asm` | 4 `ymm` uses | SSE2 copy |

Deliverable: an `SSE2=1` (or `X86_64_V2=1`) build of the `00-engine` host objects with no instruction the Westmere CPUs lack. Add a check for that to `verify-static`, so a later change cannot reintroduce AVX into the baseline build. Intel XED's `xed -i <elf> -chip-check WESTMERE` counts every instruction not valid on that chip; a VEX/EVEX scan with `objdump` is the fallback where XED is not installed. F16→F32 without F16C: integer shifts and masks on the half-precision fields (SSE2), with a 64 K-entry table as the simpler alternative to benchmark against.

### Step 2 — Kepler SASS toolchain (`tools/sass-toolchain`)

The current codec encodes 128-bit `SM86`/`SM89` instructions only. Add `--arch SM37`:

- 64-bit instruction words with one control word for each group of seven instructions;
- the decode-set opcodes first (`FFMA`, `FMUL`, `FADD`, `MUFU`, `LDG`/`LD`, `ST`, `LDS`/`STS`, `SHFL`, `BAR`, `ISETP`, `BRA`, `EXIT`, `S2R`, `IMAD`/`ISCADD`);
- verification against `nvdisasm` / `cuobjdump -sass` from **CUDA 11.4**, the last toolkit line that targets `sm_37`. This is the same role `nvdisasm` plays for `SM86` today. Neither tool is linked into or shipped with a binary.

Encoding references (see §7): Mesa's GK110 code emitter, envytools' `envydis`/`envyas` (`-m gk110`) and the KeplerAs assembler. Each encoding is accepted only when `nvdisasm` from CUDA 11.4 decodes it back to the same instruction.

### Step 3 — Target manifest and CI

- `targets/nvidia-gk210.mk` (`GPU_ISA := sm37`, `GPU_DRIVER := nvidia_gk210`, no `GSP_FIRMWARE`).
- A required CI job that builds the `sm37` kernel pack and runs `verify-sass --arch SM37` with CUDA 11.4's `nvdisasm`. The `nvidia/cuda:11.4.3-devel-ubuntu20.04` image provides it.
- A `workflow_dispatch`-only job on a `[self-hosted, k80]` runner in the Proxmox guest for the hardware tests in steps 5–7. It is never triggered by a push or pull request.

### Step 4 — Kernel design (`kernels/sm37/`)

Decoding is bound by memory bandwidth, so keep weights quantized in VRAM and dequantize to FP32 in registers:

- `k_gemv_q8` / `k_gemv_q4k`: integer unpack, FP32 `FFMA` accumulation, warp reduction with `SHFL`;
- `k_rmsnorm`, `k_rope`, `k_swiglu`, `k_embed`, `k_argmax`, `k_attn`: FP32 throughout;
- no prefill Tensor Core tiles. Prefill uses blocked FP32 GEMM, using the larger GK210 register file and shared memory.

Expected ceiling per GPU: about 240 GB/s divided by the bytes of weights read per token.

### Step 5 — Hardware validation (needs §6 cleared)

In the guest, with driver 470.256.02 and CUDA 11.4.4 from the project archive:

1. `nvidia-smi -q`: all eight GPUs, PCIe link width and generation, VBIOS versions, ECC state, temperatures and power limits.
2. CUDA 11.4 samples: `deviceQuery`, `bandwidthTest`, `p2pBandwidthLatencyTest`. Record whether peer access works inside VFIO; the design must not depend on it.
3. A reference engine for tokens per second and output parity: `ollama37` (a maintained Ollama fork whose CI runs on a K80, CUDA 11.4 + GCC 10) or `llamacpp-kepler` (llama.cpp built for `sm_35`/`sm_37`), both built without AVX for this host.
4. Load and thermal qualification with `gpu-burn` built with `COMPUTE=37`, as part of the cooling release criteria in §6, before any engine runs for long.

### Step 6 — Linux-static R470 path (`nvrm`)

- Derive the R470 ioctl ABI (escape codes, `NVOS21` / `NVOS54` / `NVOS33`-style structures, channel allocation parameters) from the kernel interface sources shipped in the 470.256.02 `.run` package, plus the stable class headers in `open-gpu-doc`. Gdev's NVRM back end shows the same ioctl sequence for Kepler-era drivers (read it as reference only; its licence is unclear). Confirm each structure size against a running R470 driver; the R595/R610 detection in `nvrm.asm` shows the pattern.
- Kepler classes from §1. Submission writes `GP_PUT` to USERD instead of ringing a doorbell.
- **M2 milestone:** the 256-thread smoke kernel (`out[tid] = tid * 3 + base`) on one GK210, with VRAM→sysmem readback.

If the R470 ABI proves too costly to reproduce, a temporary path through the CUDA driver API is out of scope for `main` (see `CONTRIBUTING.md`) and belongs in a fork.

### Step 7 — Eight GPUs: layer split

- Assign contiguous layer ranges to each GPU in proportion to free VRAM; only the activation vector crosses between GPUs, staged through host memory.
- Load weights once over the shared uplink (about 15 s for 96 GiB at ~6 GB/s).
- No tensor parallelism. Its per-layer all-reduce traffic would saturate the shared PCIe 2.0 link.

### Step 8 — Bare metal (last)

R470 has no GSP, so a bare-metal driver must initialise the GPU itself: VBIOS devinit scripts, PMU, and the FECS/GPCCS context-switch firmware. The K80 VBIOS has no UEFI GOP. nouveau does **not** support GK210: it reports the K80 as an unknown chipset (kernel bug 209345), so its GK110/GK110B code is a starting point, not a working reference. This is research-scale work and starts only after steps 1–7 are verified.

---

## 3. Virtual machine requirements

- Machine `q35` (QEMU's model of Intel's Q35/ICH9 chipset, which gives the guest PCIe root ports), OVMF, and `-global q35-pcihost.pci-hole64-size=256G` (eight GPUs with large 64-bit BARs).
- CPU type `host`, so the guest sees SSE4.2 and AES-NI.
- Pass all eight GPUs through to the same guest. Behind the Cubix switch and each K80's on-board PCIe switch, they are likely in a single IOMMU group.
- Guest RAM sized for staging the model; the host has 128 GiB in total.
- KVM cannot give the guest instructions the host CPU lacks, so no CPU model setting adds AVX on Westmere. Two ways to run the existing AVX2 code on this host while step 1 is in progress, both far slower than native and neither for production: a separate VM with KVM off (QEMU TCG emulates AVX, AVX2, F16C and FMA since QEMU 7.2; CPU type `max`) for the CPU-only phases, and Intel SDE for one AVX2 process inside the passthrough guest. Whether VFIO passthrough works under TCG is not established, so the GPU guest stays on KVM.

## 4. Telemetry and thermal guard

`query_telemetry()` reads die temperature and P-state through RM controls on the Linux path. The K80 is passively cooled. Its cooling in this enclosure comes from external fans with their own RP2040 controller, whose USB serial port is passed to the guest. A runner-side watchdog (in `scripts/`, not in the core binaries) stops any hardware test when the controller reports a fault or a sensor exceeds its limit. A per-GPU `nvidia-smi -pl` cap is an extra margin, not a substitute for verified cooling.

## 5. Out of scope

- CUDA 12 or later: they do not support `sm_37`.
- Any `sm86` kernel reused on Kepler: the ISA is different.
- Tensor parallelism across the shared uplink.

## 6. Hardware gate

No K80 is powered or loaded until the owner's build plan clears it:

- the fan-control bench verification and release criteria (temperature sensing, PWM and tach, response to sensor and controller failure, safe shutdown);
- qualification of the Cubix enclosure's per-card and connector power limits for a 300 W K80 (the enclosure guide lists 250 W per card).

## 7. Prior work to reuse as reference

Nothing below becomes a dependency of a core binary (see `CONTRIBUTING.md`). Each is a reference for encodings, ABI or expected results.

| Project | What it provides | Used in |
|---|---|---|
| [NVIDIA/open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) | Official Kepler class headers: `cla1c0.h` + `cla1c0qmd.h` (compute, QMD v00_06), `cla16f.h` (GPFIFO, USERD layout), `cla0b5.h` (copy) | Steps 4, 6 |
| Mesa nouveau `src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp` (MIT) | A maintained GK110 instruction encoder, including scheduling words | Step 2 |
| [envytools](https://github.com/envytools/envytools) (MIT) | `envydis`/`envyas -m gk110`, the `rnndb` register database, `nvbios` VBIOS decoder | Steps 2, 8 |
| [xiuxiazhang/KeplerAs](https://github.com/xiuxiazhang/KeplerAs) (MIT), [PAA-NCIC/PPoPP2017_artifact](https://github.com/PAA-NCIC/PPoPP2017_artifact) | Kepler assembler derived from maxas; an SGEMM at 88% of peak with its scheduling analysis | Steps 2, 4 |
| [dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37) (MIT) | K80-tested Ollama fork on CUDA 11.4; its issues record K80 q4_K/q6_K mat-vec bandwidth studies | Steps 4, 5 |
| [babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) (MIT) | llama.cpp for `sm_35`/`sm_37`, with dual-GK210 tensor split | Step 5 |
| [joanbm/nvidia-470xx-linux-mainline](https://github.com/joanbm/nvidia-470xx-linux-mainline) | Keeps driver 470.256.02 building on current kernels | Step 5 (guest OS) |
| [wilicc/gpu-burn](https://github.com/wilicc/gpu-burn) | Multi-GPU stress test; build with `COMPUTE=37` | Step 5, §6 |
| [intelxed/xed](https://github.com/intelxed/xed) | `-chip-check WESTMERE` to prove the host build has no unsupported instructions | Step 1 |
| [shinpei0208/gdev](https://github.com/shinpei0208/gdev) | Open CUDA driver/runtime with an NVRM (proprietary-driver) back end and Kepler support; licence unclear, so read only | Step 6 |
