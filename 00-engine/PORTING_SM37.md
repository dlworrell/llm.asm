# NVIDIA Kepler (`sm37` / Tesla K80, PCI `10de:102d`) Port Plan

**Status: step 1 done (PR #2, merged as `bfaacd8`: host code without AVX); step 2 done (PR #5: the Kepler SASS toolchain); step 3 done (PR #6: the `nvidia-gk210` target and its kernel pack); step 4 in progress (PR #8: an emulator to test the kernels on; PR #13: the first inference kernels, on that emulator); step 5's test image is built and rehearsed without a GPU (PR #11), and its tests wait for §6; steps 6–8 not started. Step 6 now plans a second route, through the open nouveau driver, and an option to read the whole stack in Ghidra follows step 8 (PR #12).** The progress table on the repository's front page (`README.md`) summarises this document. Nothing in this document has run on K80 hardware yet. §8 is the work log, and §7 credits every outside source used. Class numbers marked *header* are confirmed against NVIDIA's [`open-gpu-doc`](https://github.com/NVIDIA/open-gpu-doc) class headers; items marked *verify* are not yet confirmed. Both must still be confirmed on the card before code depends on them.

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
| Interconnect | one GPU | 8 GPUs share **one PCIe 2.0 x16 uplink** (~6–8 GB/s). No NVLink. The two GPUs of a board also share that board's own PCIe switch. Peer-to-peer is unlikely to work inside the VFIO guest (step 5 measures it). |

The OS shell, TUI, GGUF streamer and HAL contract stay. Everything under them is new: an SSE host baseline, an R470 driver path, a Kepler SASS toolchain and a Kepler kernel pack.

---

## 2. Order of work

Each step is one focused PR (see `CONTRIBUTING.md`). Each PR adds an entry to the work log in §8, lists in §7 any outside code, documentation or tool it drew on, and updates the progress table in `README.md`. Steps 1–4 need no GPU power and can start now. Steps 5 onward need the hardware gate in §6 cleared.

### Step 1 — Host baseline without AVX (`00-engine`): done for the dense engine (PR #2)

Before this step, `SSE2=1` covered only the CPU-only OS build (`make os`); the GPU engine's host code needed AVX2 and F16C. PR #2 adds `make SSE2=1` to `kernels/sm86/dense`. It builds `asm-llm-gpu` with no instruction newer than SSE2, which is stricter than Westmere needs (Westmere also has SSE3 to SSE4.2).

| File | AVX use before | In the `SSE2=1` build |
|---|---|---|
| `dense/gguf_loader.asm` | `ymm` row copies, the F32/F16 → Q8 row packer, `vcvtph2ps` / `vcvtps2ph` | Explicit SSE2 paths. The binary16 conversions are in `shared/f16_sse2.inc` and match F16C bit for bit. |
| `shared/syscalls.asm`, `dense/gpu_model.asm`, `dense/main.asm`, `dense/sampling.asm` | Scalar VEX forms only | Lowered by `shared/sse2_compat.inc` |
| `dense/nvrm.asm` | 32-byte `ymm` QMD copies, inside `%ifdef SASS_SM120` | Blackwell-only code, not assembled for `sm86` or `sm37`; no change needed |
| `multi-arch/gguf_loader.asm` | 19 `ymm` uses, `vcvtph2ps` | **Not done.** Only needed if the MoE engine is ported to the K80. |

The checks, all run in CI:

- `make verify-sse2`: `scripts/check_isa.py --profile sse2` on the binary;
- `make test-sse2-westmere`: the loader, sampler and binary16 tests, natively and under `qemu-x86_64 -cpu Westmere`, where any AVX instruction faults. CI runs this target on `ubuntu-24.04`, because the C library on GitHub's Ubuntu 26.04 image uses AVX (see the work log);
- `make test-sse2-parity`: the SSE2 and AVX2 loaders stage identical bytes from adversarial F32/F16 tensors.

The default AVX2 build is unchanged.

Changes from the original plan for this step:

- The gate is the repository's own `check_isa.py --profile sse2`, not Intel XED's `-chip-check WESTMERE`. It was already in the repository, needs nothing installed, and is stricter. XED remains an option.
- The binary16 conversion is exact SSE2 and integer code, so the 64 K-entry table alternative was not needed.
- Runtime tests on an emulated Westmere CPU (QEMU user mode) were added; the plan did not have them.

Still open: an end-to-end run of an `SSE2=1` `asm-llm-gpu` on a GPU the engine supports.

### Step 2 — Kepler SASS toolchain (`tools/sass-toolchain`): done (PR #5)

Before this step the codec encoded only the 128-bit instructions of `SM70`, `SM86` and `SM89`. PR #5 adds `--arch SM37` to `sass.py`, with a separate codec, `kepler.py`. The toolchain README's SM37 section describes its use and source format.

- **Layout.** 64-bit instruction words in 64-byte groups: a control word holding seven schedule bytes, then seven instructions. The schedule bytes are written in the source (`| sched=0xNN`) and kept exactly.
- **Forms.** 516 instruction forms. They cover the plan's decode set (`FFMA`, `FMUL`, `FADD`, `MUFU`, `LDG`/`LD`, `ST`, `LDS`/`STS`, `SHFL`, `BAR`, `ISETP`, `BRA`, `EXIT`, `S2R`, `IMAD`/`ISCADD`) and every other instruction `ptxas` emits for the reference kernels. Those include moves, integer and logic operations, shifts, conversions, `FSETP`, `FMNMX`, `SEL`, `POPC`, `PRMT`, `SSY` and `NOP`. Step 4's emulator tests added 428 more, for 944 (PR #8).
- **Reference code.**
  - `sm37_reference.ptx` has five kernels: the step 6 smoke kernel, the decode set, a Q8 mat-vec, RMSNorm and softmax pieces, and global loads and stores in every size.
  - `hello_sm37.sass` is the smoke kernel. It assembles to the 128 bytes that CUDA 11.4 `ptxas` produces.

The checks:

- **Without NVIDIA's tools** (every CI job that runs the unit tests):
  - `ptxas`'s words for two kernels, and byte-exact round trips of them;
  - round trips of random encodings of every form;
  - that no two forms overlap;
  - labels, groups and padding, and malformed input.
- **With CUDA 11.4 `nvdisasm`:** 8 random encodings of every form for each of three seeds (12,384 words). Each must decode in `nvdisasm`, and its text must encode back to the same word. `nvdisasm` must also agree on every control word and address.
- **With CUDA 11.4 `ptxas`:**
  - `sm37_reference.ptx` must still compile to the words in the tests;
  - all five kernels (36 groups, 252 instructions) must decode and reassemble to their own bytes;
  - with `nvdisasm`, NVIDIA must agree on each kernel.
- **CI:** a new job, "00-engine SM37 toolchain vs CUDA 11.4 nvdisasm and ptxas", runs both. It fetches `nvdisasm` and `ptxas` 11.4.152 from NVIDIA's redistributable archives, pinned by the SHA-256 that NVIDIA publishes. Neither tool is committed, linked or shipped.

Changes from the original plan for this step:

- `cuobjdump -sass` was not needed: `nvdisasm` reads raw code, which is what the toolchain produces.
- The field positions came from envytools' GK110 tables, and each was confirmed with `nvdisasm` (see the work log). Mesa's emitter was not needed. KeplerAs was read only for its notation of the schedule bytes.
- The plan named only `nvdisasm`. `ptxas` was added: reference kernels it compiles give golden words and real instruction mixes to test against.

Still open:

- **What the schedule bits mean.** KeplerAs reads them as stall cycles, barriers and a dual-issue bit. That reading is recorded in the toolchain README, unverified, and the toolchain does not interpret the bytes. So there is no hazard audit for SM37. Until the reading is checked on a K80 (step 5), `ptxas`'s schedule bytes for equivalent code are the reference.
- **More forms.** The step 4 kernels may need instructions the reference kernels do not use, such as atomics, `VOTE`, `LDC` or texture loads. Each is added with the same checks.
- **`ptxas` padding.** `ptxas` can end a kernel with a 64-byte group that has no control word (see the work log). The toolchain rejects it; anything that reads `ptxas` output must drop it first, as the tests do.

### Step 3 — Target manifest and CI: done (PR #6)

The plan was:

- `targets/nvidia-gk210.mk` (`GPU_ISA := sm37`, `GPU_DRIVER := nvidia_gk210`, no `GSP_FIRMWARE`);
- a required CI job that builds the `sm37` kernel pack and runs `verify-sass --arch SM37` with CUDA 11.4's `nvdisasm`;
- a `workflow_dispatch`-only job on a `[self-hosted, k80]` runner in the Proxmox guest for the hardware tests in steps 5–7, never triggered by a push or pull request.

PR #6 adds the `nvidia-gk210` target. Until steps 4 and 6 bring the inference kernels and a driver path, `make TARGET=nvidia-gk210` builds two things:

- **The kernel pack, `kernels/sm37/`.** NASM with `sass_sm37.inc`, like the SM86 pack. It has one kernel, `k_smoke`, the step 6 smoke kernel. Its instructions and schedule bytes are those `ptxas` emits, and its bytes equal `hello_sm37.sass`.
- **The host programs that do not use the GPU,** `asm-llm-server` and `llm-asm`, built with `SSE2=1` for the Westmere host. For this the CLI gained the `SSE2` option, which applies to the dense engine's GGUF loader that it links.

The GPU engines (`asm-llm-gpu`, `qwen35`, `multi-arch`) and the legacy boot ISO are left out (`UNPORTED_BINS`): they need the SM86 pack and the R595/R610 driver. There is no bare-metal driver yet (step 8), so the target builds no `BOOTX64.EFI`.

`sass_sm37.inc` has:

- one macro per instruction form, encoded as in `kepler.py`. Operands are range-checked, so a bad operand stops the build;
- `K_EMIT`, which inserts each group's control word. The word is an EQU, defined once the group's seventh instruction is in, and NASM resolves the forward reference. So a label at the start of a group names the group's address, as `ptxas` does;
- `K_END_KERNEL`, `K_ALIGN` and `K_PACK_END`. `K_ALIGN` pads with whole NOP groups, so a pack decodes as one image.

The engine `Makefile`:

- `KERNEL_PACK` names a kernel pack with its own `Makefile`, and `verify-sass` then checks that pack instead of the engines' SASS;
- new targets: `kernel-pack`, and `verify-sse2`, which scans the Linux binaries with `check_isa.py --profile sse2`;
- the default target's six binaries are byte-identical to `main`'s. (Until PR #9, `llm-asm`'s symbol table was not; see the work log, 2026-12-07.)

The checks, all in CI:

- `make -C kernels/sm37 test`:
  - `k_smoke` must equal `ptxas`'s bytes (through `hello_sm37.sass`);
  - `test_sass_sm37.asm` must equal its listing. It uses every macro with edge-case operands, labels, forward and backward branches, and both alignment cases;
  - seven bad operands must each stop NASM.
- `make TARGET=nvidia-gk210 verify-sass NVDISASM=...`: CUDA 11.4 `nvdisasm` must agree on every word.
- `make TARGET=nvidia-gk210 verify-static verify-sse2`: both host programs are static and use nothing newer than SSE2.

Changes from the original plan:

- The pack is written with NASM macros, like the SM86 pack, not assembled from the toolchain's text format. The build stays NASM-only, and the toolchain checks the result.
- The CI job is step 2's, extended. It fetches NVIDIA's redistributable archives, which are smaller than the `nvidia/cuda:11.4.3-devel-ubuntu20.04` image the plan named.
- "Required": `main` has no branch protection, so no CI job is required. Requiring one is a repository setting, for the owner.
- The self-hosted K80 runner job moves to step 5, which has the first hardware tests to run. No runner exists yet.
- The host programs were not in the plan for this step.

### Step 4 — Kernel design (`kernels/sm37/`)

Decoding is bound by memory bandwidth, so keep weights quantized in VRAM and dequantize to FP32 in registers:

- `k_gemv_q8` / `k_gemv_q4k`: integer unpack, FP32 `FFMA` accumulation, warp reduction with `SHFL`;
- `k_rmsnorm`, `k_rope`, `k_swiglu`, `k_embed`, `k_argmax`, `k_attn`: FP32 throughout;
- no prefill Tensor Core tiles. Prefill uses blocked FP32 GEMM, using the larger GK210 register file and shared memory.

Expected ceiling per GPU: about 240 GB/s divided by the bytes of weights read per token.

Progress:

- **4a. An emulator: done (PR #8).** No K80 has been powered yet (§6), so the kernels are first tested on a functional emulator of SM37 code, `tools/sass-toolchain/kepler_emu.py`. The toolchain README describes its use.
  - **What it models.** Every thread of the grid, as NumPy arrays. At each step the threads at the lowest address run one instruction, so threads that branch apart run their paths in turn and join again. `SSY` and the `.S` flag are modelled. Integer arithmetic is exact. FP32 arithmetic rounds to nearest even, `FFMA` once, and `.FTZ` flushes denormals. `MUFU` computes each function exactly, with denormals flushed. Global, shared and constant memory, `SHFL` and `BAR.SYNC` are modelled too.
  - **It stops with an error** on anything it does not model and on what the hardware would leave undefined: a read of a register never written, an unaligned or out-of-bounds access, a shuffle from an inactive thread, threads of one block at different barriers, a flag or mode the handlers do not know.
  - **What it does not model.** Timing and the schedule bytes, caches, atomics, how much `MUFU` differs from the exact function on the card, and which NaN the card writes (the emulator writes `0x7fffffff`). Step 5 checks those on hardware.
  - **How it is checked.** `sm37_semantics.ptx` applies PTX operations to inputs that include edge cases: integer arithmetic, logic, shifts, conversions, FP32 arithmetic and comparisons, the approximate functions, memory of every size, shuffles, and branches, loops and barriers. CUDA 11.4 `ptxas` compiles it, the emulator runs the SASS, and NumPy evaluates the PTX. Results must agree bit for bit, with three exceptions: any NaN matches any NaN, `min` and `max` may return either zero for +0 and −0, and the approximate functions may differ by 2 ulps (or by 2⁻²² near zero). The reference kernels from step 2 also run. The Q8 mat-vec and the load kernel must match NumPy exactly, with NumPy doing the FP32 operations in the kernel's order. The other two must run, and give the same results twice. Each test also checks that `ptxas` used the instructions it is meant to cover.
- **How the kernels are written (4b onwards).** Each kernel is first written in PTX, using the `.ftz` forms of the approximate functions and a fixed block size, and compiled with `ptxas` 11.4. Its SASS, schedule bytes included, is then written into the NASM pack with the `sass_sm37.inc` macros, and the pack must assemble to `ptxas`'s bytes. This copies `ptxas`'s schedule bytes, whose meaning is unknown (step 2). Each kernel is tested on the emulator against NumPy, with the parameters of its SM86 counterpart. On SM37, parameters start at `c[0x0][0x140]` (`0x160` on SM86). The PTX also puts `.rn` on every FP32 operation, so that `ptxas` neither fuses nor reorders them, `.pragma "nounroll"` on its loops, and `shfl.sync` with the whole warp. `kernels/sm37/README.md` lists the steps.
- **4b. The first inference kernels: done (PR #13).** `k_embed_dequant`, `k_rmsnorm`, `k_matvec_q8_0`, `k_argmax_p1` and `k_argmax_p2` (the plan called them `k_embed`, `k_gemv_q8` and `k_argmax`; they keep the SM86 pack's names). Each computes what its SM86 counterpart computes, with the same parameters, grid and block, and the same structure: one warp per row with two partial sums in the mat-vec, a butterfly of `SHFL`s per warp, and a two-kernel argmax over 64 blocks.
  - **Checked:** the pack equals `ptxas`'s bytes; each kernel's results on the emulator equal a NumPy replica (`reference_sm37.py`) bit for bit, and float64 results within a tolerance. The cases include partial blocks, `add_res`, NaN logits, all `-inf`, a second pass over the logits, and a tie between the two largest logits at each point where the kernels choose between them.
  - **Not checked:** anything on a K80. Speed: the schedule bytes are `ptxas`'s, and the emulator has no timing. The card's `MUFU.RSQ`, which is approximate where the emulator's is exact. Step 5 measures both.
- **4c. SwiGLU, the four-warp mat-vec and attention: done (PR #14).** `k_matvec_swiglu_q8_0`, `k_matvec_q8_0_4w` and `k_fused_qk_rope_gqa`, with the SM86 pack's names, parameters, grids, blocks and shared-memory layout.
  - **The plan's `k_rope` and `k_attn` are one kernel.** The SM86 pack's header still lists `k_qk_norm_rope_kv` and `k_gqa_attention`, but neither exists: the pack fused them into `k_fused_qk_rope_gqa`, which is what the host launches. 4c ports its variant with an FP32 KV cache and no Q/K/V bias. Its `_f16` (FP16 cache) and `_bias` variants, and `k_swiglu_vec` (the host's fallback when the fused SwiGLU does not apply), are not ported yet.
  - **Checked:** as in 4b. The pack equals `ptxas`'s bytes, and each kernel's results on the emulator equal a NumPy replica bit for bit. The attention test also checks the KV cache the kernel leaves, and compares with attention computed in float64.
  - **Not checked:** anything on a K80, speed, and the card's `MUFU.EX2` and `MUFU.RCP`, which are approximate. Step 5 measures them. The emulator does not detect races on shared memory (§8), so a kernel's barriers are checked only by the comparison with `ptxas`.
- **Planned PRs.** 4d: `k_gemv_q4k` and the prefill GEMM. 4e: a virtual K80. The variants of `k_fused_qk_rope_gqa` and `k_swiglu_vec` the host can also launch, before or in 4e.
- **4e. A virtual K80 (planned).** The owner asked for the whole pack to be run as the host will run it, before any K80 is powered. A test runs a small model's forward pass on the emulator: each kernel launched in the order the host code launches it, with the parameters, buffers, grids and blocks the host passes. After each layer the hidden state is compared with the CPU engine's for the same token, within FP32 tolerance, since the two sum in different orders; and the next token must be the same for several steps.
  - **What it adds** to the per-kernel tests: the parameter order and offsets as the host writes them, buffer sizes and strides, the order of launches, and the glue between kernels, such as which buffer one kernel's output lands in.
  - **The model.** One generated for the test, with random Q8_0 and Q4_K weights, a few layers and sizes that are multiples of 256, so that it runs in seconds in CI. Qwen3-0.6B `q8_0`, for a few tokens, outside CI.
  - **How the launches reach the emulator** is decided in 4e: a Python replay of the host's launch sequence, or a shim under the host code that hands each launch to the emulator. The second checks more of the host code; the first is simpler.
  - **Not checked:** timing, the driver path (step 6) and the hardware (step 5). It needs 4c and 4d.

### Step 5 — Hardware validation (needs §6 cleared)

In the guest, with driver 470.256.02 and CUDA 11.4.4 from the project archive:

1. `nvidia-smi -q`: all eight GPUs, PCIe link width and generation, VBIOS versions, ECC state, temperatures and power limits.
2. CUDA 11.4 samples: `deviceQuery`, `bandwidthTest`, `p2pBandwidthLatencyTest`. Record whether peer access works inside VFIO, and the latency of a small transfer with and without it, for two GPUs on the same board and for two GPUs on different boards. The design must not depend on peer access. The option at the end of step 7 is decided by these numbers.
3. A reference engine for tokens per second and output parity: `ollama37` (a maintained Ollama fork whose CI runs on a K80, CUDA 11.4 + GCC 10) or `llamacpp-kepler` (llama.cpp built for `sm_35`/`sm_37`), both built without AVX for this host.
4. Load and thermal qualification with `gpu-burn` built with `COMPUTE=37`, as part of the cooling release criteria in §6, before any engine runs for long.

Progress:

- **A test image (PR #11).** `scripts/k80/` builds a live image that boots on UEFI, from a USB stick or as a virtual machine's disk, and runs items 1 and 2 by itself. Its README says how to build it, rehearse it and run it.
  - **Contents.** Debian 12's kernel; driver 470.256.02 from Debian's `nvidia-tesla-470` packages; the three CUDA 11.4 samples, built for `sm_37` only.
  - **It enforces §6.** With a Tesla K80 on PCIe, it loads no driver and runs no test until every line of the `GATE.TXT` file on the stick is set. With every line set, it waits for the fan controller's `OK` line, loads the driver and starts the guard (§4). It then checks that the temperature limit is below each GPU's slowdown temperature, caps each K80 GPU's power, and runs the tests.
  - **With no K80, it rehearses.** The driver must link against the kernel, and the programs must start. The rehearsal passes in QEMU with OVMF and a Westmere CPU, the set-up UTM would run on the owner's Mac, and in CI.
  - **Not in it yet.** Item 3's reference engines and item 4's `gpu-burn`. Nothing from llm.asm runs on the cards before step 6.
  - **Not published.** The image holds NVIDIA's driver and CUDA runtime. CI builds and boots it, and keeps only its text results.

### Step 6 — Linux-static R470 path (`nvrm`)

- Derive the R470 ioctl ABI (escape codes, `NVOS21` / `NVOS54` / `NVOS33`-style structures, channel allocation parameters) from the kernel interface sources shipped in the 470.256.02 `.run` package, plus the stable class headers in `open-gpu-doc`. Gdev's NVRM back end (MIT) shows the same ioctl sequence for Kepler-era drivers; its driver ABI is from about 2013, so read it as a reference only. Confirm each structure size against a running R470 driver; the R595/R610 detection in `nvrm.asm` shows the pattern.
- Kepler classes from §1. Submission writes `GP_PUT` to USERD instead of ringing a doorbell.
- **M2 milestone:** the 256-thread smoke kernel (`out[tid] = tid * 3 + base`) on one GK210, with VRAM→sysmem readback.

If the R470 ABI proves too costly to reproduce, a temporary path through the CUDA driver API is out of scope for `main` (see `CONTRIBUTING.md`) and belongs in a fork.

**Second route: nouveau, the open kernel driver.** Planned on 2026-12-07 at the owner's request (PR #12). Which route step 6 takes is decided after step 5.

- **Why.** Everything that drives the card would then be open source: nouveau in the kernel, the firmware it loads into the GPU, and llm.asm. llm.asm would submit work through nouveau's DRM interface (`include/uapi/drm/nouveau_drm.h`) instead of reproducing R470's ioctl structures from a closed driver. Mesa's Kepler compute launch (`nve4_compute.c`, MIT) shows the push-buffer sequence and the launch descriptor.
- **nouveau does not drive a K80 today.** It has no entry for GK210's chip number, `0x0f2`, and stops with "unknown chipset (0f22d0a1)" (kernel bug 209345). That is still so in the kernel's `master` branch on 2026-12-07.
  - The patch attached to the bug adds an `nvf2` entry copied from GK110B's (`nvf1`). It never got past BAR setup on the reporter's Thunderbolt enclosure, and was not merged.
  - GK210 has a larger register file and more shared memory per SMX than GK110B, so the graphics engine's context setup may need GK210's own values. Only the card can tell.
- **What nouveau lacks for the K80:**
  - **No power cap.** nouveau reports power through hwmon, but read-only: it cannot set a limit (`nouveau_hwmon.c`). Under nouveau the guard (§4) reads temperatures from hwmon, and the temperature limit and the fan controller are the only margins. §6 must clear running without a cap before this route touches a card.
  - **Clocks.** nouveau starts the GPU at the VBIOS's boot clocks. Whether it can raise GK210's clocks is unknown, so memory bandwidth may stay well below 240 GB/s.
- **Steps:**
  - **N1 (no GPU needed).** The `nvf2` patch, applied to the test image's kernel, and nouveau built for it. Like NVIDIA's modules, nouveau stays outside `/lib/modules`, so only the kit loads it, after the gate. A boot entry chooses nouveau instead of NVIDIA's driver. It is rehearsed without a GPU, like the rest of the image.
  - **N2 (after §6).** Load nouveau on one GK210. Record how far its set-up gets, the clocks, and the bandwidth of a copy-engine transfer, beside R470's numbers from step 5.
  - **N3.** The M2 milestone above: the smoke kernel, launched by llm.asm through nouveau's DRM interface.
  - If N2 shows that the context setup needs GK210's own values, they come from the card running R470. nouveau's established method is to trace the driver's register writes (Linux's `mmiotrace`, decoded with envytools' `demmio`), not to disassemble it. That still examines NVIDIA's driver, so it waits for the open decision in §8.
- **Upstream.** A working GK210 entry is offered to the nouveau maintainers. It is prepared in this fork, and the owner sends it, by e-mail to the nouveau and dri-devel lists, as kernel patches are sent.

### Step 7 — Eight GPUs: layer split

- Assign contiguous layer ranges to each GPU in proportion to free VRAM; only the activation vector crosses between GPUs, staged through host memory.
- Load weights once over the shared uplink (about 15 s for 96 GiB at ~6 GB/s).
- A layer split adds memory, not speed. When decoding one sequence only one GPU works at a time, so tokens per second stay near one GPU's ceiling (step 4), now for a larger model.
- No tensor parallelism across boards. It needs two exchanges per layer for every token, each involving every GPU in the split, and across boards they cross the shared PCIe 2.0 uplink. When decoding, each exchange is small and its cost is the wait. In prefill, the data grows with the number of tokens processed at once.

**Option: split each layer across a board's two GPUs.** To be decided with step 5's measurements.

- Split each layer's attention by heads and its MLP by its hidden dimension. Each GPU of the pair then holds half of every layer's weights and half of its KV cache. The two exchange partial sums twice per layer: after the attention output projection and after the MLP down projection. Each exchange is one vector, 16 KB for a model 4096 wide.
- Each GPU reads half the weights per token, so decoding can approach twice one GPU's speed. The cost is two exchange waits per layer. For example, a board holding 40 layers and 20 GB of weights spends about 83 ms per token reading them. The split saves about 42 ms and adds 80 exchanges, so it pays while one exchange takes less than about 0.5 ms.
- The exchanges should stay on the board's own PCIe switch, which needs peer access between the pair inside the VFIO guest. Without it, they go through host memory and each wait is longer; the same estimate decides.
- The model's KV-head count must be even, or both GPUs keep a copy of the KV heads they share.
- Combined with the layer split, each board holds a range of layers and its two GPUs split each of them. Only the activation vector crosses between boards, as above.
- Reference: the dual-GK210 tensor split in `llamacpp-kepler` (§7), measured on this machine in step 5.

### Step 8 — Bare metal (last)

R470 has no GSP, so a bare-metal driver must initialise the GPU itself: VBIOS devinit scripts, PMU, and the FECS/GPCCS context-switch firmware. The K80 VBIOS has no UEFI GOP. nouveau does **not** support GK210: it reports the K80 as an unknown chipset (kernel bug 209345), so its GK110/GK110B code is a starting point, not a working reference, unless step 6's second route makes it one. This is research-scale work and starts only after steps 1–7 are verified.

### Option across the steps: the whole stack in Ghidra

The owner asked on 2026-12-07 for a way to disassemble the full software stack in Ghidra, the NSA's reverse-engineering suite (Apache-2.0). One Ghidra project would hold every layer that runs, each with its own processor module, so that a launch can be followed from the host code into the kernel it starts.

| Layer | Whose code | Ghidra processor module | In the option |
|---|---|---|---|
| `llm-asm` and its driver code (`nvrm.asm`, or its nouveau calls on step 6's second route) | llm.asm (MIT) | x86-64, built in | **Yes** (G1) |
| The SM37 kernel pack, `kernels/sm37` | llm.asm (MIT) | `SASS:LE:64:SM35`, from ghidra-rare (MIT) | **Yes** (G1), checked against `kepler.py` |
| nouveau and Mesa | Open source (GPL-2.0, MIT) | x86-64 | Read as source. Ghidra only for a built module, when debugging |
| The firmware nouveau loads into the GPU's Falcon microcontrollers (context switching, power management) | nouveau (MIT), built from its source | Falcon, from ghidra-rare (ISC) | **Yes**, with step 6's second route (G2) |
| The K80's VBIOS, read from the card | NVIDIA | x86 and Falcon; envytools' `nvbios` decodes its tables | On the owner's machine only; nothing from it is committed or published |
| NVIDIA's driver 470 (`nvidia.ko`'s closed core, `libcuda`, `libnvidia-ml`), the CUDA runtime, `ptxas` and `nvdisasm` | NVIDIA (proprietary) | x86-64 and Falcon | **No**, unless the owner decides otherwise (open decision in §8). Their licences forbid reverse engineering, decompiling and disassembling them |

- **The SASS module.** ghidra-rare's README says it was built the way `kepler.py` was: by flipping bits of instruction words and reading `nvdisasm`'s text, with no NVIDIA documentation and no third-party disassembler code. Its Kepler language covers `sm_35` and `sm_37` and decodes 99.29 % of its 3,780 Kepler test words. It needs Ghidra 12.1.4 and Java 21.
- **G1 (now; no GPU).** Ghidra and the module, at pinned versions checked against their hashes, run headless (`analyzeHeadless`).
  - They load the built `llm-asm` and the kernel pack into one project, and disassemble every word of the pack and of the toolchain's random test set (every form, in random encodings).
  - Each instruction's text must match `kepler.py`'s, apart from Ghidra's spelling: no space after a comma, absolute branch targets, and floating-point immediates in hex.
  - Mismatches are fixed in the module and offered to ghidra-rare: prepared here, opened by the owner.
  - Ghidra is large, so this is a CI job started by hand, not one that runs on every PR.
- **G2 (with step 6's second route).** nouveau's firmware for Kepler, built from source, joins the project as Falcon code.
- **The emulator stays the reference** for what the kernels compute. The SASS module gives real meaning to only part of the instruction set; `SHFL`, `MUFU`, conversions and barriers are opaque calls in it.
- **Nothing NVIDIA ships goes into the repository**, and no Ghidra project that holds NVIDIA code is published.

---

## 3. Virtual machine requirements

- Machine `q35` (QEMU's model of Intel's Q35/ICH9 chipset, which gives the guest PCIe root ports), OVMF, and `-global q35-pcihost.pci-hole64-size=256G` (eight GPUs with large 64-bit BARs).
- CPU type `host`, so the guest sees SSE4.2 and AES-NI.
- Pass all eight GPUs through to the same guest. Behind the Cubix switch and each K80's on-board PCIe switch, they are likely in a single IOMMU group.
- Guest RAM sized for staging the model; the host has 128 GiB in total.
- KVM cannot give the guest instructions the host CPU lacks, so no CPU model setting adds AVX on Westmere. Two ways to run the existing AVX2 code on this host while step 1 is in progress, both far slower than native and neither for production: a separate VM with KVM off (QEMU TCG emulates AVX, AVX2, F16C and FMA since QEMU 7.2; CPU type `max`) for the CPU-only phases, and Intel SDE for one AVX2 process inside the passthrough guest. Whether VFIO passthrough works under TCG is not established, so the GPU guest stays on KVM.

## 4. Telemetry and thermal guard

`query_telemetry()` reads die temperature and P-state through RM controls on the Linux path. The K80 is passively cooled. Its cooling in this enclosure comes from external fans with their own RP2040 controller, whose USB serial port is passed to the guest. A runner-side watchdog (in `scripts/`, not in the core binaries) stops any hardware test when the controller reports a fault or a sensor exceeds its limit. A per-GPU `nvidia-smi -pl` cap is an extra margin, not a substitute for verified cooling.

The test image's guard, `scripts/k80/guard.sh` (PR #11), is the first such watchdog.

- **What it watches.** Once a second it records each GPU's temperature and power. It switches the machine off if any of these happens:
  - `nvidia-smi` fails;
  - a GPU reaches the limit in `GATE.TXT`, or reports no temperature;
  - the fan controller reports `FAULT`, or sends no `OK` line for longer than its heartbeat.
- **The fan controller's side.** It prints a line that starts with `OK` at least once per heartbeat, and a line that starts with `FAULT` on any fault.
- **What switching off does.** In a virtual machine, it stops only the guest: the cards stay powered, and the cooling must keep them safe on its own. On bare metal, it switches off the Mac Pro. Whether the Cubix enclosure loses power with it is still to be checked under §6.

## 5. Out of scope

- CUDA 12 or later: they do not support `sm_37`.
- Any `sm86` kernel reused on Kepler: the ISA is different.
- Tensor parallelism across boards, over the shared uplink. Within a board, see the option in step 7.

## 6. Hardware gate

No K80 is powered or loaded until the owner's build plan clears it:

- the fan-control bench verification and release criteria (temperature sensing, PWM and tach, response to sensor and controller failure, safe shutdown);
- qualification of the Cubix enclosure's per-card and connector power limits for a 300 W K80 (the enclosure guide lists 250 W per card).

The step 5 test image enforces this gate: it touches no K80 until the owner sets every line of `GATE.TXT` on the stick, `fan_control_verified=yes` and `cubix_power_qualified=yes` among them.

## 7. Prior work and credits

Nothing below is a dependency of a core binary (see `CONTRIBUTING.md`). **How it was used** says whether code or a technique was taken from a source, or the source was only read or planned; each PR updates it. Licences are as GitHub reports them for each repository, checked on 2026-12-06, unless the row says otherwise.

### Kepler and NVIDIA

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| [NVIDIA/open-gpu-doc](https://github.com/NVIDIA/open-gpu-doc) | MIT | Kepler class headers: `cla1c0.h` + `cla1c0qmd.h` (compute, QMD v00_06), `cla16f.h` (GPFIFO, USERD layout), `cla0b5.h` (copy) | **Read.** The class numbers, QMD version and `GPPut` offset in §1 come from these headers. | 4, 6 |
| Mesa nouveau [`src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/codegen/nv50_ir_emit_gk110.cpp) | MIT | A maintained GK110 instruction encoder, including scheduling words | Located; not used. Step 2 did not need it: envytools and `nvdisasm` were enough. | 2 |
| [envytools/envytools](https://github.com/envytools/envytools) | MIT | `envydis` / `envyas -m gk110`, the `rnndb` register database, the `nvbios` VBIOS decoder, and `demmio`, which decodes traces of a driver's register writes | **Read** (`envydis/gk110.c`, at `f102b82`): the starting point for the SM37 field positions and opcodes in `kepler.py` (PR #5). Every field was then confirmed with CUDA 11.4 `nvdisasm`. No code was copied. The forms added in PRs #8 and #13 came from the same `nvdisasm` probe, without envytools. `nvbios` and `demmio` are planned for step 6's second route (PR #12). | 2, 6, 8 |
| [xiuxiazhang/KeplerAs](https://github.com/xiuxiazhang/KeplerAs), [PAA-NCIC/PPoPP2017_artifact](https://github.com/PAA-NCIC/PPoPP2017_artifact) | MIT | Kepler assembler derived from maxas; an SGEMM at 88% of peak, with its scheduling analysis | **Read** (KeplerAs at `74786bb`) for its notation of the schedule bytes and its reading of their bits, recorded as unverified in the toolchain README (PR #5). No code was copied. The SGEMM is still a reference for step 4. | 2, 4 |
| [0xD0GF00D/DocumentSASS](https://github.com/0xD0GF00D/DocumentSASS) | MIT | Extracts the instruction and latency tables embedded in `nvdisasm` | Not used yet. Whether CUDA 11.4's `nvdisasm` still carries `sm_37` tables is unchecked. | 2 |
| NVIDIA CUDA 11.4.152 `nvdisasm` and `ptxas`, from the redistributable archives `cuda_nvdisasm` and `cuda_nvcc` | NVIDIA CUDA EULA (proprietary; free download) | The last disassembler and compiler that support `sm_37` | **Used as test tools** (PR #5): `ptxas` compiled the reference kernels, and `nvdisasm` checks every encoding. They are downloaded by CI and by whoever runs the tests; neither is committed, linked or shipped. `k_smoke` in `kernels/sm37/` copies the instructions and schedule bytes `ptxas` emits for the smoke kernel (PR #6). `ptxas` is also the reference for the emulator (PR #8): it compiles `sm37_semantics.ptx`, and the emulator's results for its SASS must match NumPy's evaluation of the PTX. It compiled the step 4b kernels from `kernels_sm37.ptx` (PR #13), and the step 4c kernels (PR #14); the pack copies their instructions and schedule bytes, and its tests hold it to `ptxas`'s bytes. | 2, 3, 4 |
| NVIDIA *Kepler GK110/GK210 Architecture Whitepaper* | NVIDIA publication | GK210 register-file and shared-memory sizes | Not used yet | 4 |
| llm.asm's own SM86 pack, `kernels/sm86/dense/kernels_sm86.asm`, and its host code, `gpu_model.asm` | MIT (this repository) | The dense engine's RTX 3090 kernels, and how the host launches them | **Followed** by the step 4b kernels (PR #13): their parameters, grids and blocks, and their structure (one warp per row with two partial sums in the mat-vec, a two-kernel argmax over 64 blocks). **Followed** by the step 4c kernels (PR #14): the same, plus the order of every FP32 operation in SwiGLU, the four-warp merge and the fused attention (its online softmax, the clamp at -80, the merge of 16 partial results, and its shared-memory layout). `gpu_model.asm` was read for the parameters the host writes beyond the kernel's header (`gqa_group` and `has_norm`) and for which kernels it launches. No SASS was copied: SM86 and SM37 encodings differ. | 4 |
| [dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37) | MIT | K80-tested Ollama fork on CUDA 11.4; issues #563, #567, #584 and #585 study K80 q4_K/q6_K mat-vec bandwidth | **Read** (issues) as the reference for step 4; planned baseline for step 5 | 4, 5 |
| [babal35/llamacpp-kepler](https://github.com/babal35/llamacpp-kepler) | MIT | llama.cpp for `sm_35`/`sm_37`, with a dual-GK210 tensor split | Planned baseline for step 5. Its tensor split is the reference for step 7's same-board option. | 5, 7 |
| [benaiahehud/kepler-llama-community-patch](https://github.com/benaiahehud/kepler-llama-community-patch) | MIT | Hand-written Kepler (`sm_30`) mat-vec kernels for Q3_K to Q8_0 | Not used yet; ideas for step 4 | 4 |
| [joanbm/nvidia-470xx-linux-mainline](https://github.com/joanbm/nvidia-470xx-linux-mainline) | None stated | Patches that keep driver 470.256.02 building on current kernels | Not needed for the step 5 test image: Debian's package builds for Debian 12's 6.1 kernel. Still planned for a guest OS with a newer kernel. Read what its new passthrough option does before enabling it. | 5 |
| [wilicc/gpu-burn](https://github.com/wilicc/gpu-burn) | BSD-2-Clause | Multi-GPU stress test; build with `COMPUTE=37` | Planned; not in the step 5 test image yet | 5, §6 |
| [shinpei0208/gdev](https://github.com/shinpei0208/gdev) | MIT (its README also says "All Rights Reserved") | Open CUDA driver and runtime, with an NVRM (proprietary-driver) back end and Kepler support | Not used yet; reference for the R470 ioctl sequence | 6 |
| nouveau (Linux kernel) | Linux kernel; not checked per file | GK110/GK110B bring-up and open context-switch firmware; no GK210 support (kernel bug 209345) | **Read** for step 8's note that GK210 is unsupported. Read again in PR #12 for step 6's second route: `nvkm/engine/device/base.c` (no entry for chip `0x0f2`) and `nouveau_hwmon.c` (power readings only), at `master` on 2026-12-07. To be patched in N1. | 6, 8 |
| [Kernel bug 209345](https://bugzilla.kernel.org/show_bug.cgi?id=209345) and its attached patch | None stated | nouveau's error on a K80, and an untested `nvf2` entry copied from GK110B's | **Read** (PR #12); the starting point for N1 | 6 |
| Mesa nouveau [`src/gallium/drivers/nouveau/nvc0/nve4_compute.c`](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/gallium/drivers/nouveau/nvc0/nve4_compute.c) | MIT | Kepler compute launches through nouveau: the push buffer and the launch descriptor | Planned reference for N3 | 6 |
| [Multi2Sim/multi2sim](https://github.com/Multi2Sim/multi2sim) | GPL-3.0 | Kepler SASS disassembler and functional emulator (C++, last changed in 2019) | Not used. The open decision in §8 suggested it as a cross-check for the emulator. PR #8 checks the emulator against `ptxas`'s compilation of PTX instead, which needs no second simulator. Multi2Sim was neither built nor run. | — |

### Ghidra option (§2, after step 8)

Licences are as each project states them, read on 2026-12-07.

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| [NationalSecurityAgency/ghidra](https://github.com/NationalSecurityAgency/ghidra) 12.1.4 | Apache-2.0 | Disassembler and decompiler, run headless with `analyzeHeadless` | Planned for G1 | 4, 6 |
| [aleph-void/ghidra-rare](https://github.com/aleph-void/ghidra-rare), its `SASS` module | MIT (its `LICENSE`) | `SASS:LE:64:SM35`: Kepler SASS (`sm_35`, `sm_37`), built clean-room from `nvdisasm`'s output | **README read** (PR #12); planned for G1 | 4 |
| ghidra-rare's Falcon module, first written as [marysaka/ghidra_falcon](https://github.com/marysaka/ghidra_falcon) | ISC, as ghidra-rare's README states | NVIDIA Falcon microcontroller code, versions 0 and 3–6 | Planned for G2 | 6 |

### Host CPU (step 1) and emulation

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| Fabian Giesen, [half→float variants](https://gist.github.com/rygorous/2144712) and [float→half variants](https://gist.github.com/rygorous/2156668) | Public domain; float→half also CC0 | Branch-free SSE2 binary16 conversion techniques | **Technique adapted** in `shared/f16_sse2.inc` (PR #2). The header of that file says what was taken and what differs. | 1 |
| llm.asm's own `shared/sse2_compat.inc` and `scripts/check_isa.py` | MIT (this repository) | VEX→SSE2 lowering, and the SSE2 instruction scan, from the bare-metal OS's SSE2 build | **Reused and extended** in PR #2 | 1 |
| [QEMU](https://www.qemu.org/) | GPL-2.0 | The `q35` machine; user mode with `-cpu Westmere`; TCG emulation of AVX | **Used** for step 1's emulated-CPU tests, and to rehearse the step 5 test image (PR #11); a test dependency only. `q35` is the VM machine type in §3. | 1, 5, §3 |
| [intelxed/xed](https://github.com/intelxed/xed) | Apache-2.0 | `-chip-check WESTMERE` | Planned for step 1, not used: `check_isa.py --profile sse2` covers it and is stricter | 1 |
| [NumPy](https://numpy.org/) | BSD-3-Clause | Array arithmetic | **Used** by the SM37 emulator and its tests (PR #8), and by the kernel pack's tests (PR #13); a test dependency only. CI installs Ubuntu's `python3-numpy`. | 4 |
| Intel SDE | Closed source, free download | Emulates newer instructions for one process | Considered in §3; not used | §3 |
| [jeremistderechte/pytorch-kepler-wheels](https://github.com/jeremistderechte/pytorch-kepler-wheels) | Not checked | PyTorch wheels for `sm_35`, built without AVX2 | Surveyed; not needed | — |
| Open GPU hardware designs: [MIAOW](https://github.com/VerticalResearchGroup/miaow) (BSD-3-Clause, Verilog), [Vortex](https://github.com/vortexgpgpu/vortex) (Apache-2.0, Verilog), FlexGrip / FlexGripPlus (licence not checked) | See row | GPU RTL that runs on simulators or FPGAs | Surveyed for Verilog emulation; not applicable. They implement AMD Southern Islands, RISC-V and G80-era NVIDIA instruction sets, not Kepler. | — |

### Test image (step 5)

Licences of the Debian packages are from their copyright files in Debian 12, and cuda-samples' from its `LICENSE` file at the tag used. The others are as each project states them, not checked per file. Nothing below is committed: the build fetches it, and the image that contains it is not published.

| Source | Licence | What it provides | How it was used | Steps |
|---|---|---|---|---|
| Debian 12 `linux-image-amd64` (6.1.0-57) | GPL-2 | The image's kernel | **Used** in the image (PR #11) | 5 |
| Debian 12 non-free: `nvidia-tesla-470-kernel-dkms`, `nvidia-tesla-470-smi`, `libnvidia-tesla-470-cuda1`, `libnvidia-tesla-470-ml1` (470.256.02-1~deb12u1) | NVIDIA's driver licence (proprietary) | Driver 470.256.02: its kernel module, built by DKMS for Debian's kernel, `nvidia-smi`, `libcuda` and `libnvidia-ml` | **Used** in the image (PR #11), in place of NVIDIA's `.run` installer (§8) | 5 |
| BusyBox (`busybox-static`), kmod, pciutils and `pci.ids`, from Debian 12 | GPL-2; LGPL-2.1+; GPL-2+; GPL-2+ or BSD-3-Clause | The image's shell and tools, `insmod` and `modprobe`, `lspci` | **Used** in the image (PR #11) | 5 |
| GRUB 2 (`grub-efi-amd64-bin`), xorriso, mtools and dosfstools, from Debian 12 | GPL-3+; GPL-2+; GPL-3; GPL-3+ | The UEFI boot loader, the ISO, and its FAT partitions | **Used** to build the image (PR #11) | 5 |
| llm.asm's own `scripts/mkiso.sh` | MIT (this repository) | Its UEFI path: GRUB from `grub-mkstandalone`, which finds its file system by a known file, and `xorriso` | **Layout followed** by `stage-live.sh` (PR #11). The image adds a GPT, so the ISO also works as a USB stick, and a third, writable partition. | 5 |
| [NVIDIA/cuda-samples](https://github.com/NVIDIA/cuda-samples) at tag `v11.4.1` (`ba04faa`) | BSD-3-Clause | `deviceQuery`, `bandwidthTest`, `p2pBandwidthLatencyTest` | **Built from source** for `sm_37` only, after checking the commit (PR #11) | 5 |
| NVIDIA CUDA 11.4 `nvcc` 11.4.152 and `cudart` 11.4.148, from the redistributable archives | NVIDIA CUDA EULA (proprietary; free download) | The compiler for the samples, and the runtime they link statically | **Used** to build the samples, checked against the SHA-256 in `redistrib_11.4.4.json` (PR #11) | 5 |
| Docker Engine or Podman, with the `ubuntu:20.04` and `debian:bookworm` images | Apache-2.0; the images' packages under their own licences | The two build containers | **Used** by `mklive.sh` (PR #11) | 5 |
| OVMF (EDK II), from Ubuntu's `ovmf` package | BSD-2-Clause-Patent | UEFI firmware for QEMU | **Used** by `rehearse.sh` and CI (PR #11); a test dependency only | 5 |
| [UTM](https://github.com/utmapp/UTM) | Apache-2.0 | A QEMU front end for macOS | **Documented** in `scripts/k80/README.md` for rehearsing on the owner's M2 Mac; not run here | 5 |

## 8. Work log

Newest last. Each K80 PR adds its entry here, updates §7, and updates the progress table in `README.md`.

### 2026-12-06

- **Plan.** Read the owner's build plan for the Cubix enclosure: the hardware, the VM layout, and the cooling and power holds. Wrote this plan in PR #1 (commit `4382d8e`).
- **Upstream.** The fork's `main` matched upstream `alesha-pro/llm.asm` at `4329d9d`, so there was nothing to merge. A note asking the upstream maintainer whether they want the K80 work offered upstream, step by step, was drafted for the owner to send; it has not been sent yet.
- **Prior-work survey.** Searched GitHub for Kepler and K80 work, and for Intel CPU emulation options for this host (§3, §7). Commit `34282e1`:
  - confirmed the Kepler class numbers against NVIDIA's `open-gpu-doc` headers;
  - corrected the QMD version from a guessed v01_07 to v00_06 (`cla1c0qmd.h`);
  - recorded that `GPPut` stays at USERD offset `0x8C`, as on Ampere.
- **Step 1: host code without AVX.** PR #2, described under step 1 in §2. Its branch commits are `0646339` and `755a4b5`, plus the CI fix `8cb100d` below; it was squash-merged into `main` as `bfaacd8`. Verified on an AVX2 + F16C host and under QEMU's Westmere CPU model:
  - the `SSE2=1` `asm-llm-gpu` has 9234 instructions and none newer than SSE2;
  - the loader, sampler and binary16 tests pass natively and on the emulated Westmere CPU. The default AVX2 build fails there with illegal-instruction faults.
  - the SSE2 and AVX2 loaders stage identical bytes: 60 runs, 17 244 160 bytes of adversarial F32/F16 data;
  - the binary16 conversions match F16C on all 65 536 inputs one way and all 2³² inputs the other way;
  - a deliberately broken copy of the conversions fails every test;
  - the default build and every other target are byte-identical to `main`.
- **Corrections.**
  - Step 1's table listed `dense/nvrm.asm` as needing work; its `ymm` copies are Blackwell-only (`SASS_SM120`).
  - `multi-arch/gguf_loader.asm` is not covered by PR #2.
  - The prior-work survey marked gdev's licence as unclear; GitHub reports its licence file as MIT.
- **Step 1 CI on Ubuntu 26.04.** PR #2's CI job failed although every check passed locally on Ubuntu 24.04. The Actions logs cannot be read from the agent's environment, so two temporary commits on PR #2's branch wrote the toolchain versions and the failing output as check-run annotations, which can be read (`e113ce4`, `35b922f`; reverted in `e5f5a92`).
  - GitHub's `ubuntu-latest` is now Ubuntu 26.04.1: NASM 3.01, binutils 2.46, Python 3.14, QEMU 10.2, on a Xeon 6973P.
  - On that image the `SSE2=1` build, the ISA scan, the native tests and the AVX2 parity check pass. So does the static loader under emulation. NASM 3.01 needed no change.
  - What failed: the runner's own dynamic loader (`ld-linux-x86-64.so.2`) executes AVX instructions at start-up (`vpxor xmm0, xmm0, xmm0`, then `vmovdqu` stores of `ymm0`). It was found by reading the faulting address from QEMU's core file and searching the runner's libraries for those bytes. So nothing dynamically linked can start on an emulated pre-AVX CPU there, not even `/bin/true`. That includes the `python3` that loads the sampler and binary16 test libraries. Every AVX-less CPU model tried (Nehalem to Haswell) fails the same way. Ubuntu 26.04 publishes an `amd64v3` (AVX2-baseline) variant of its archive, and the runner's loader behaves like that variant; which one the image installs was not checked.
  - Fix (`8cb100d`): the emulated-CPU tests run in their own CI job on `ubuntu-24.04`. The scan and parity check stay on `ubuntu-latest`. `make test-sse2-westmere` first checks that `/bin/true` runs under emulation, and stops with an explanation if it doesn't. Both jobs' commands were run in a fresh clone before pushing.
  - For the K80 host: whatever Linux runs the engine must have a baseline (`amd64`, not `amd64v3`) userspace if its programs are dynamically linked. The engine itself is static and does not depend on this.
- **Cooling hardware (owner).** The owner is printing air ducts for the HP 489848-001 / 532149-001 fan modules, one per card, with sensors wired to the RP2040 controller (openCUDA #38), and setting up the eSATA RAID enclosure and Proxmox passthrough. A search of Thingiverse, Printables, Cults3D and MakerWorld found no duct made for the Cubix Xpander Desktop Elite or for this fan. Candidate starting points, not yet used, so not yet in §7:
  - Yellow571's [40 mm fan adapter for the Tesla K80](https://www.thingiverse.com/thing:6353081) (CC BY-SA 4.0, marked work in progress);
  - justinschmitt's [40 mm ultra-compact Tesla shroud](https://cults3d.com/en/3d-model/gadget/nvidia-tesla-p40-p100-v100-k80-m40-fan-shroud-duct-for-40mm-fan-ultra-compact) (paid; turns the fan 90° above the card).
  - The fan inside the module, a Delta GFB0412EHS, is 40 × 40 × 56 mm, deeper than the 40 × 20 and 40 × 28 mm fans those designs assume. Cubix rates the enclosure for cards up to 267 mm, the K80's length, so the space beyond the card end has to be measured first.
- **Hardware gate (§6).** Not cleared; nothing has been powered.

### 2026-12-07

- **Merges.** The owner merged PR #1 (`906ddfb`, at `34282e1`) and squash-merged PR #2 (`bfaacd8`).
- **Missed commits.** PR #1 was merged three minutes before its last two commits were pushed: this work log, the §7 credits, step 1's record, and the 2026-12-06 entries above. They were re-applied on top of `main` in PR #3, along with this entry.
- **Step 1** is done, apart from an end-to-end run of an `SSE2=1` `asm-llm-gpu` on a GPU. That waits for the owner's test bench.
- **Front page.** The owner pointed out that the repository's front page described only upstream's RTX 3090 work, and that this record was hard to find. `README.md` now opens with a section on the fork (PR #4):
  - the goal;
  - how the K80 differs from upstream's target;
  - a progress table for the eight steps;
  - where this record is kept.

  Upstream's README follows it, unchanged. Every K80 PR now updates that table as well as this log.
- **Step 2: Kepler SASS toolchain.** PR #5, described under step 2 in §2.
  - **Tools.** CUDA 11.4.152 `ptxas` and `nvdisasm`, the last release with `sm_37`, from NVIDIA's redistributable archives, checked against the SHA-256 in NVIDIA's `redistrib_11.4.4.json`. CUDA 12's `nvdisasm` does not decode SM37.
  - **Reference code.** Five PTX kernels, now `sm37_reference.ptx`, compiled with `ptxas -arch=sm_37`: 36 groups and 252 instructions.
  - **Field layout.** Started from envytools' GK110 tables (`gk110.c`). A probe then flipped each of the 64 bits of `ptxas`'s instructions, one at a time, and read `nvdisasm`'s text for each. This gave each field's position and width, and each flag bit. It agreed with envytools. `nvdisasm` prints nothing at all if any word in its input is invalid, so the probe bisects to find that word.
  - **Every form.** 8 random encodings of each of the 516 forms, with random guards, fields and flag bits, for each of three seeds. `nvdisasm` must decode each, and its text must encode back to the same word. The table was corrected until every sample passed. Among the corrections: a wrong fixed bit in `IMAD`, and `BAR`'s bit 22, which is not the `.S` flag it is on other instructions.
  - **Negative controls.** Three deliberately wrong table entries each made the check fail: `MUFU`'s function names swapped, the constant-bank field moved, and an `FFMA` flag on the wrong bit.
  - **Findings:**
    - `ptxas` branches to a group's first instruction through the group's own address, its control word (`BRA 0x40`). An early check that rejected such targets was wrong; the assembler now resolves labels the same way, and rejects group + 8.
    - `ptxas` can end a kernel with a 64-byte group of `BRA`-to-self and `NOP`s that has no control word (`gemv_q8` in the reference kernels). It follows `EXIT` and never runs. `nvdisasm` decodes it as eight instructions; the toolchain rejects it, and the tests remove it.
    - `nvdisasm` prints any NaN as `QNAN` or `SNAN`, without its payload, so NaN immediates are compared by sign.
    - `nvdisasm` spells an `IADD` that negates a register as `ISUB` when the other operand is a constant, and prints absolute shared-memory addresses unsigned.
  - **Not established:** what the schedule bits mean. So there is no SM37 hazard audit (§2).
  - **CI.** The new job's commands were run in a fresh clone before pushing, and pass.
- **Merges.** The owner merged PR #4 (`12ecf8f`) and PR #5 (`66e1700`), both as merge commits.
- **Step 3: the `nvidia-gk210` target.** PR #6, described under step 3 in §2.
  - **Design.** The pack follows the SM86 one: NASM macros at build time, and the Python toolchain and `nvdisasm` only to check the result. The macros place each group's control word with an EQU defined at the end of the group. NASM resolves that forward reference, so the source lists only instructions.
  - **Finding: constant offsets.** The constant-bank offset is a signed 14-bit word index, so a `c[0x0]` offset above `0x7ffc` would read as negative. The first version of the macro check allowed up to `0xfffc`; comparing the test file with `kepler.py` caught it.
  - **Finding: the CLI used AVX.** `llm-asm` links the dense engine's GGUF loader, which it built with AVX. Built with `SSE2=1` it has none, and its tests pass (17 run, 2 skipped). `asm-llm-server` already had none.
  - **Negative controls.** A wrong base word in the `S2R` macro fails both byte comparisons, and each bad operand stops NASM with its own message.
  - **Unchanged targets.** The default target's six binaries are byte-identical to `66e1700`'s.
  - **CI.** The job's new commands were run in a fresh clone before pushing.
- **Merge.** The owner merged PR #6 (`e90900c`).
- **Plan: a board's two GPUs.** The owner asked whether a K80's two GPUs work like two CPUs in SMP. They do not. Each GK210 is its own PCIe device with its own 12 GiB, peer access over PCIe is the only way into the other's memory, and nothing spreads work across the pair. The owner then asked for splitting each layer across a board's two GPUs to be added to the plan (PR #7):
  - It is an option at the end of step 7, decided by step 5's measurements.
  - Step 5 now measures peer access and small-transfer latency separately for GPUs on the same board and on different boards.
- **Correction.** Step 7 said tensor parallelism's per-layer traffic would saturate the shared uplink. When decoding, each exchange is one small vector, so the cost is the wait for each of the two exchanges per layer, not bandwidth. Step 7 now says so.
- **Step 4a: an emulator for the kernels.** PR #8, described under step 4 in §2.
  - **Decision.** This settles the open decision below. The owner said to go ahead with step 4 without choosing between Verilog and a Python model, so the recommendation was followed. The emulator is a test tool only; it can be replaced if the owner decides otherwise.
  - **Method.** What a PTX operation computes is documented; which SASS `ptxas` chooses for it is not. So the emulator is checked on SASS that `ptxas` compiled from PTX, against NumPy's evaluation of the same PTX. FP32 results are compared bit for bit, with the exceptions listed under step 4.
  - **Forms.** `ptxas` used encodings the codec lacked. Each was found with step 2's bit-flip probe against `nvdisasm`, and the codec grew from 516 to 944 forms. `nvdisasm` checks all of them, as in step 2.
  - **Findings:**
    - **`.S` ends a branch.** `ptxas` closes an if/else arm or a loop break with the `.S` flag (bit 22) on an ordinary instruction: `ICMP.EQ.S`, `MOV32I.S`, `NOP.S`. After running it, the thread goes to the address the last `SSY` set. The first version ignored `.S`, so a thread ran both arms of an if/else and stored the wrong value. The emulator now keeps a stack of `SSY` addresses per thread.
    - **`ptxas` drops `.ftz` from comparisons.** `setp.lt.ftz.f32` compiles to `FSET.LT` without `.FTZ`, alone or beside `setp.lt.f32`. A comparison with a denormal therefore does not flush it. The kernels must not rely on `.ftz` in a comparison.
    - **The approximate functions.** With `.ftz`, `ex2`, `rsqrt`, `rcp` and `lg2` each compile to one `MUFU`, after `RRO.EX2` for `ex2`. Without it, `ptxas` adds 3 to 8 instructions that rescale denormal and large inputs. `sin.approx` is `RRO.SINCOS` then `MUFU.SIN` either way. So the kernels use the `.ftz` forms (step 4).
    - **Constant bank 0.** `%ntid` is at `0x28`–`0x30`, `%nctaid` at `0x34`–`0x3c`, the stack top at `0x44` and parameters from `0x140`. `ptxas` puts a constant that does not fit an immediate in bank 2, in the cubin section `.nv.constant2.<kernel>`.
    - **Encodings.**
      - `IMAD`: bit 55 negates the product, bit 54 the addend, and both together are `.PO`.
      - `IMUL32I`: `.HI` is bit 56.
      - `FSET`: its immediate form puts other things in bits 47 and 56, which are `|B|` and `-B` in its register form.
      - `nvdisasm` leaves out `FCMP`'s default condition, `GT`.
      - `ld.global.nc` compiles to `LDG.E.*.T` or `.P`, followed by `TEXDEPBAR`.
  - **Negative controls.** Four deliberate faults each made a `ptxas` test fail:
    - `FFMA` rounded twice;
    - `.S` ignored;
    - `PRMT` without sign replication;
    - `%nctaid` read from the wrong offset.

    The last first passed unnoticed: no test kernel read `%nctaid`. `int_ops` now stores the launch geometry.
  - **CI.** Both jobs that run the toolchain tests install NumPy. The `engine-sm37` job runs the emulator tests with `ptxas`. They pass with Python 3.12 and NumPy 1.26.4, the versions on the runner, and with Python 3.13 and NumPy 2.5.
- **Merges.** The owner merged PR #7 (`b830076`) and PR #8 (`700e256`), both as merge commits.
- **Upstream contribution.** The owner asked for the finished work to go back to the upstream project, `alesha-pro/llm.asm`. Its `main` is still `4329d9d`, where this fork began. Its PR template accepts one feature per PR, so there are four branches on this fork, each based on `4329d9d`:
  - `upstream/sse2-baseline`: the `SSE2=1` build (step 1);
  - `upstream/sass-sm37`: the SM37 toolchain (step 2);
  - `upstream/gk210-target`: the target and its kernel pack (step 3). It needs both of the above, so it carries a copy of the SSE2 change; open it after they merge;
  - `upstream/sm37-emulator`: the emulator (step 4a). It needs only `upstream/sass-sm37`.

  The fork's own record stays here: the README's fork section and this document are not in them. Upstream docs that pointed to this document now say what they need in place. Each branch passed the CI commands that can run without a GPU, and on each the default target's binaries are byte-identical to upstream's. The owner opens the upstream PRs; this session cannot, because it can attach only one repository named `llm.asm`.
- **Correction.** Step 1 said the default target's six binaries are byte-identical to `main`'s. One was not: `llm-asm`'s code and data were identical, but its unstripped symbol table differed. The `SSE2=1` change added two macro calls to `pack_q8_row`, which the default build assembles too, and each macro call renumbers NASM's `..@` local labels further down the file. Preparing the upstream branches found it. PR #9 writes the default path's two copies out directly. All six binaries are now byte-identical to upstream `4329d9d`'s, and the `nvidia-gk210` outputs are unchanged.
- **Front page: the K80 port only.** The owner asked for `README.md` to drop every mention of upstream's RTX 3090 and to send readers to upstream for anything other than the Kepler port (PR #10). The README is now the fork's section alone, with a note near the top and a closing section that point to upstream's `main` branch for the engine, its other GPUs, the bare-metal OS, the other phases and support. Upstream's README, which followed the fork's section until now, is gone from the fork. When merging from upstream, keep the fork's README (`git checkout --ours README.md`). Two upstream documents in `00-engine/baremetal/` linked to it for their RTX 3090 results; their links now go to upstream's README.
- **Merge.** The owner merged PR #10 (`4a81ec4`).
- **Step 5 prep: a test image.** The owner asked about testing on hosted K80s, and then whether a USB stick or live ISO could be built and rehearsed in UTM on their M2 Mac, pointing to `scripts/mkiso.sh`. PR #11 builds that image, described under step 5 in §2, with its guard in §4.
  - **Driver.** The session's permission check refused to run NVIDIA's `.run` installer for 470.256.02, and that was not worked around. Debian 12's non-free `nvidia-tesla-470` packages carry the same driver version, signed by Debian, and DKMS builds its module for Debian's kernel.
  - **Findings:**
    - CUDA 11.4's `nvcc` cannot compile against Debian 12's C library headers (glibc 2.36): it fails on their `__malloc__` attribute. The samples build in an `ubuntu:20.04` container instead.
    - `nvidia-smi` and `libcuda` load the driver themselves when none is loaded. With the NVIDIA modules in `/lib/modules`, starting `nvidia-smi` on a K80 would load the driver before the kit had checked the gate. The modules are kept in `/opt/k80/modules` instead, and only `kit.sh` loads them, with `insmod`.
    - With no NVIDIA GPU, `insmod` of the driver fails with "No such device" after the kernel logs "NVRM: No NVIDIA GPU found". The rehearsal takes that as proof that the module links against the kernel.
    - BusyBox as Debian and Ubuntu build it runs its own applets before searching `PATH`, so the kit calls `kmod`'s tools and `nvidia-smi` by full path.
    - Debian's kernel mounts FAT with the `ascii` character set, which is a module (`nls_ascii`). Without it the kit could not mount the `K80KIT` partition, and the first rehearsal saved no results.
    - `mdir -b` lists a folder with a trailing slash, which hid the second rehearsal's results from `rehearse.sh`.
  - **Tests.** 21 unit tests run `kit.sh` and `guard.sh` under BusyBox, against stub programs and a named pipe as the fan controller:
    - the gate closed five ways: the template as shipped, no `GATE.TXT`, one line unset, bad values, and no `K80KIT` partition;
    - a fan controller that is silent, missing or faulty before the driver loads;
    - a full run, where a display GPU is left out of the power cap and the tests;
    - a failed sample, a limit not below the slowdown temperature, and a refused power cap;
    - each way the guard trips.

    They passed three runs in a row.
  - **Rehearsal.** The image booted in QEMU (`q35`, OVMF, `-cpu Westmere`, the image as a USB stick) through GRUB and the kernel to the kit. The kit reported `REHEARSAL-OK`, saved its results on the stick and switched the VM off. The saved CPU flags show SSE4.2 and AES-NI and no AVX, as on the Mac Pro.
  - **CI.** A separate workflow, `k80-live`, runs when `scripts/k80/` changes: the unit tests, then the image build and the rehearsal. It uploads the rehearsal's text results, never the image.
  - **Not tested.** Nothing on hardware: no K80, no fan controller, no Proxmox guest, no UTM. The guard's trips are tested only against stubs.
  - **UTM's CPU flags.** The owner, setting up UTM, asked which CPU flags to force for the Mac Pro 5,1. None: the Westmere model already has SSE to SSE4.2, SSSE3, POPCNT, AES-NI and PCLMULQDQ. Forcing a flag the Mac Pro lacks, such as AMD's `sse4a`, would let the rehearsal pass with code the Mac Pro cannot run. `scripts/k80/README.md` now says so.
- **Merge.** The owner merged PR #11 (`b72103c`).
- **Plan: nouveau as a second driver route, and Ghidra (PR #12).** Asked whether to plan nouveau beside R470 for step 6, the owner said they are interested, and asked for an option to disassemble the full software stack in Ghidra. Step 6 now has the second route, and §2 ends with the Ghidra option.
  - **Findings:**
    - nouveau's `master` (read on 2026-12-07) still has no entry for chip `0x0f2`, so it rejects GK210 as kernel bug 209345 describes. The bug's patch copies GK110B's entry and was never merged.
    - nouveau's hwmon power files are read-only, so under nouveau there is no power cap. The plan now says §6 must clear running without one before that route touches a card.
    - The test image cannot load nouveau today, so the gate holds. Debian builds nouveau as a module, the image carries only the modules in `modules.boot` and what they depend on, and it has no udev to load modules for a device it finds.
    - A Ghidra processor module for Kepler SASS exists (ghidra-rare, MIT). Its README says it was built from `nvdisasm`'s output by flipping bits, as `kepler.py` was. A Falcon module exists too (ISC).
  - **NVIDIA's own binaries** stay out of the Ghidra option for now: their licences forbid disassembling them. That is an open decision for the owner, below.
  - Nothing was built or run for this PR.
- **Merge.** The owner merged PR #12 (`21c2b53`).
- **Step 4b: the first inference kernels.** PR #13, described under step 4 in §2. The owner said to start step 4b, and to add to the plan a check that runs the whole pack as the host will (4e, the virtual K80).
  - **Method.** Each kernel was written in PTX (`kernels_sm37.ptx`), compiled with `ptxas` 11.4, and run on the emulator against a NumPy replica until the two agreed bit for bit. A new script, `sass2nasm.py`, then wrote each kernel's SASS as macro calls, with branch targets as labels. The pack equals `ptxas`'s bytes, and `nvdisasm` agrees with every word.
  - **Macros.** 48 new macros in `sass_sm37.inc`, one per form the kernels use. Each checks its operands, including that a 64-bit pair starts at an even register and a 128-bit quad at a multiple of 4, below `RZ`. A new test kernel uses every macro with edge-case operands, and each of 32 bad operands stops NASM; each was checked once for its own error message.
  - **Forms.** `ptxas` used two encodings the codec lacked: `F2F.F32.F16`, from `cvt.f32.f16`, and `BFI` with an immediate position and width. Both were found with step 2's bit-flip probe; the codec has 946 forms. The emulator handles both, and a new test, `half_bits`, covers them with signed zeros, denormals, infinities and NaN halves, and with fields at both ends of the word.
  - **Findings:**
    - Without `.pragma "nounroll"`, `ptxas` unrolls the strided loops: `k_matvec_q8_0` grows from 832 to 2,944 bytes, `k_argmax_p1` from 1,024 to 2,368 and `k_rmsnorm` from 768 to 1,536. The PTX keeps the SM86 kernels' loops.
    - `nvdisasm` prints `.H1` inside an absolute value's bars: `|R173.H1|`.
    - To widen int8 weights, `ptxas` uses `I2F.F32.S8` with a byte select (`.B1` to `.B3`) for three bytes, and `PRMT` with sign replication, then `I2F.F32.S32`, for the fourth. It uses no `BFE`.
    - `bfi` with position 0 and width 32 compiles to a move.
    - `shfl` without `.sync` is deprecated since PTX 6.0, and `ptxas` warns about it. `shfl.sync` with all 32 lanes gives the same SASS on `sm_37`, so the PTX uses it.
    - **A bug the tests found.** `K_NOP_S` ORed its guard into a `NOP` word that already held `PT`'s guard bits, so `@P0 NOP.S` assembled as an unguarded `NOP.S`. In `k_rmsnorm` that sends every thread past the sum loop. Decoding the new test kernel found it; the `ptxas` comparison and the emulator tests also fail with it.
  - **Negative controls.** Four deliberate faults:
    - one schedule byte changed in `k_matvec_q8_0`: the `ptxas` comparison fails;
    - `K_I2F_F32_S8`'s byte select one bit too high: the macro test, the `ptxas` comparison and the mat-vec runs fail;
    - the replica scaling the mat-vec's block sum with a multiply and an add in place of one `FMA`: the mat-vec runs with more than one pass fail;
    - `k_argmax_p2` comparing indices the wrong way round in its first step: at first only the `ptxas` comparison failed, because no test tie fell between blocks b and b + 32. The tie test now puts the two largest logits at each point where the kernels choose, and fails on this fault too.
  - **CI.** The `engine-sm37` job runs the pack's tests with `ptxas`. Run locally with Python 3.13 and NumPy 2.5.
  - **Not tested.** Nothing on a K80, and no timing.
- **Merge.** The owner merged PR #13 (`719bb44`).
- **Step 4c: SwiGLU, the four-warp mat-vec and attention.** PR #14, described under step 4 in §2. Done overnight by an agent session working from the handoff notes, with the owner away; the owner merges.
  - **Which kernels.** The handoff listed `k_matvec_swiglu_q8_0`, `k_qk_norm_rope_kv`, `k_gqa_attention` and, time allowing, `k_matvec_q8_0_4w`, from the SM86 pack's header. The header is out of date: the pack has no `k_qk_norm_rope_kv` or `k_gqa_attention`, only `k_fused_qk_rope_gqa`, which does both in one launch, and the host (`gpu_model.asm`) launches that. So 4c ported it, in the variant the host picks for an FP32 KV cache and a model without Q/K/V bias. Its header also stops at `inv_head_dim`; the host writes two more parameters, `gqa_group` (`0x1cc`, here `0x1ac`) and `has_norm` (`0x1d0`, here `0x1b0`), which the kernel reads.
  - **Method.** As in 4b: PTX, `ptxas` 11.4, the emulator against a new NumPy replica until bit for bit, then `sass2nasm.py`. All three kernels matched their replicas on the first emulator run. `ptxas` put no constant in bank 2.
  - **Macros.** 27 new macros, one per form: 7 for `k_matvec_swiglu_q8_0`, 2 for `k_matvec_q8_0_4w` and 18 for `k_fused_qk_rope_gqa` (and `K_IMAD_C0`, written by hand for `k_smoke`, is now known to `sass2nasm.py`). Each has a line with edge-case operands in both macro test files, and nvdisasm agrees with every new word. The codec needed no new forms: all 27 were among its 946.
  - **Findings:**
    - `max.f32` and `min.f32` compile to `FMNMX` with `!PT` and `PT`. With an immediate whose low 12 bits are zero, such as -80, the immediate is in the instruction. `-g * log2(e)` uses `FMUL32I`, which holds all 32 bits.
    - `sub.rn.f32` compiles to `FADD` with a negated operand, on either side.
    - `selp.b64` between two kernel parameters compiles to two `ICMP.EQ` with a constant operand, one per 32-bit half, on a 0-or-1 register.
    - A plain `ld.global` (not `.nc`) compiles to the generic `LD.E`, and `ld.global.v4` to `LD.E.128`, not to `LDG`. The attention kernel reads the KV cache that way, as the cache is written by the same launch.
    - `ptxas` gives `k_fused_qk_rope_gqa` 9,856 bytes of shared memory, the end of the SM86 layout (V at `0x2480`, 512 bytes). The host passes `0x2800`, which is enough.
    - **The emulator does not see races on shared memory.** It runs the threads of a block in a fixed order. With `k_matvec_q8_0_4w`'s barrier replaced by a `NOP` (NC6 below), its results stay correct, and only the `ptxas` comparison fails. Until the emulator checks for races, a kernel's barriers are checked by that comparison alone.
    - **Which head writes the cache cannot be observed.** Every Q head of a group computes the same K and V bits, so the test cannot tell whether only the group's first head writes them (NC8). It does check that each KV head's slot at `pos` is written, with the right values, and that nothing else in the cache changes (NC8').
  - **Negative controls.** Each was run, then undone; the tests pass again after each.
    - NC1: the replica without SwiGLU's clamp at 80. Two cases fail, including one with `x` at its usual scale: the clamp is reached even there.
    - NC2: the pack's first `FMNMX` made a min. The `ptxas` comparison and all four SwiGLU cases fail.
    - NC3: the pack adds 0.5 instead of 1 before the `MUFU.RCP`. The same tests fail.
    - NC4: the replica scales the up row with the gate's scales. All four SwiGLU cases fail.
    - NC5: the replica adds the four warp sums as ((s0 + s1) + s2) + s3. Three of the four `k_matvec_q8_0_4w` cases fail; the fourth has one row and one pass.
    - NC6: `k_matvec_q8_0_4w`'s `BAR.SYNC` replaced by a `NOP`. Only the `ptxas` comparison fails (see the finding above).
    - NC7: the replica's RoPE with the sign of `sin` flipped in the first half. Three of the four attention cases fail; the fourth is at `pos` 0, where `sin` is 0.
    - NC8: the replica lets every head write the cache. Nothing fails, as explained above.
    - NC8': the replica writes no cache at all. All four attention cases fail.
    - NC9: the replica merges the 16 partial results in reverse order. Three attention cases fail; at `pos` 0 only warp 0 has a partial result.
    - NC10: the pack's online-softmax `FMNMX` made a min. The `ptxas` comparison and all four attention cases fail.
  - **Run locally**, as the `engine-sm37` job runs them, with CUDA 11.4.152 `ptxas` and `nvdisasm` checked against the SHA-256 in `ci.yml` and never committed: `make test` in `kernels/sm37` (13 tests), `verify-sass` (9 kernels, 1,001 instructions, no errors), and the toolchain's tests. Python 3.13 and NumPy 2.5.
  - **Not tested.** Nothing on a K80, and no timing.
- **Hardware gate (§6).** Not cleared; nothing has been powered.

### Open decisions

- **Emulating Kepler before the hardware is cleared. Settled on 2026-12-07: a Python emulator (PR #8); see the step 4a entry above.** The owner asked about using Verilog to run the assembler's output on an emulated Kepler.
  - Verilog cannot run on the K80, which is fixed silicon.
  - No public Kepler RTL exists, and the open GPU designs in §7 implement other instruction sets.
  - A functional model would catch arithmetic, addressing, predicate and `SHFL` errors in the step 4 kernels. It would not check the scheduling control words, whose timings NVIDIA never published, nor the R470 driver path. Instruction encodings are already checked against `nvdisasm`.
  - Recommendation: a Python functional emulator of the instructions llm.asm emits, in `tools/sass-toolchain`, cross-checked against Multi2Sim. Verilog only if an FPGA build becomes a goal of its own.
  - The owner said to go ahead with step 4, and the emulator was built in Python, checked against `ptxas` rather than Multi2Sim (§7).
- **Examining NVIDIA's own binaries. Open.** The owner asked for the full software stack in Ghidra (§2, after step 8). Every layer llm.asm needs is in that option except NVIDIA's driver 470, the CUDA runtime and CUDA's tools.
  - NVIDIA's licences for these forbid reverse engineering, decompiling and disassembling them. Whether the law where the owner lives allows it anyway, for example to make other software work with the card, is a legal question for the owner, not a technical one.
  - What only NVIDIA's driver knows that the plan may need: GK210's context-setup values and clock settings, for step 6's second route. nouveau's established way to learn those is to trace the running driver's register writes. That needs no disassembly, but it still examines NVIDIA's driver.
  - Recommendation: no disassembly of NVIDIA's binaries. The second route with G1 and G2 covers the rest of the stack with open code. Decide on the trace only if N2 shows it is needed.
  - If the owner decides otherwise: the work happens on the owner's own machine, never in CI. The only thing that reaches this repository is facts needed to drive the card, written in our own words.
