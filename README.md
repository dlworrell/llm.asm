<!-- This fork's README covers only the Kepler port. Upstream's README is not kept here: when merging from upstream, keep this file (git checkout --ours README.md). -->

# llm.asm on the Tesla K80

**This fork ports [llm.asm](https://github.com/alesha-pro/llm.asm) to NVIDIA's Kepler GPUs: eight GK210 GPUs on four Tesla K80 boards.** llm.asm is an LLM inference engine written in x86-64 assembly and hand-encoded NVIDIA GPU machine code (SASS), with no CUDA, no `libc` and no Python underneath. This fork aims to run the same engine, with the same GGUF model files, split by layers across all eight K80 GPUs: hardware that NVIDIA's current drivers and CUDA releases no longer support.

**Looking for anything else?** This repository is only for the Kepler / Tesla K80 port and its discussion. For llm.asm itself, the GPUs and CPUs it supports, the bare-metal OS, the other phases (`01`–`06`), builds, benchmarks and support, go to the upstream project's [`main` branch](https://github.com/alesha-pro/llm.asm/tree/main). The rest of this tree is upstream's code, changed here only where the port needs it; its documentation is upstream's and describes hardware this fork does not use.

The test system is four K80s in a Cubix Xpander Desktop Elite PCIe expander, attached to a Mac Pro 5,1 (two Westmere Xeons) running Proxmox VE, with all eight GPUs passed through to one Linux guest.

| | |
|---|---|
| GPUs | 8 × Kepler GK210 (`sm_37`) on four Tesla K80 boards, 12 GiB each, FP32 arithmetic only |
| GPU machine code | 64-bit instructions, plus one scheduling word for every seven |
| NVIDIA driver | R470, the last driver for Kepler |
| Links between GPUs | all eight share one PCIe 2.0 x16 link |

## Progress

| Step | What | Status |
|---|---|---|
| 1 | Engine host code for the Westmere CPUs (`make SSE2=1`) | **Done** ([#2](https://github.com/dlworrell/llm.asm/pull/2)) |
| 2 | Kepler assembler and disassembler (`sass-toolchain --arch SM37`), checked against NVIDIA's CUDA 11.4 `nvdisasm` | **Done** ([#5](https://github.com/dlworrell/llm.asm/pull/5)) |
| 3 | `nvidia-gk210` build target and its CI job | **Done** ([#6](https://github.com/dlworrell/llm.asm/pull/6)) |
| 4 | FP32 Kepler kernel pack (`kernels/sm37/`), tested on an emulator of the K80's machine code | **In progress**: the emulator is done ([#8](https://github.com/dlworrell/llm.asm/pull/8)); the kernels are next |
| 5 | Hardware validation of the eight GPUs | Waits for the hardware gate |
| 6 | Driver path for R470 from a static Linux binary; first kernel on a GK210 | Waits for the hardware gate |
| 7 | One model split by layers across the eight GPUs; optionally each layer split across a board's two GPUs | Waits for the hardware gate |
| 8 | Booting on Kepler with no OS (UEFI) | Last; research |

**Hardware gate:** nothing has been powered yet. The cards are passively cooled. First come 3D-printed ducts with one HP fan per card, temperature sensors on an RP2040 fan controller, and a check of the expander's per-card power limit.

## Where the record is kept

- **[`00-engine/PORTING_SM37.md`](00-engine/PORTING_SM37.md)** is the plan and the record:
  - §2: each step, and what was actually done for it;
  - §6: the hardware gate;
  - §7: every outside source used, with its licence and how it was used;
  - §8: the **work log**, dated, with what was done, what failed and why, and the open decisions.
- **Pull requests**, one per step. Each adds its work-log entry and updates the progress table above.
- How the work is checked: CPU code is tested on an emulated Westmere CPU; GPU instruction encodings must decode back to the same instruction in NVIDIA's own disassembler. Nothing runs on the cards until the hardware gate is cleared.

## Everything else

- **The project:** [alesha-pro/llm.asm, `main` branch](https://github.com/alesha-pro/llm.asm/tree/main).
- **Issues and pull requests here** are for the Kepler port only. Anything else belongs upstream.
- **Contributions back.** Finished port work is offered to upstream as separate pull requests; §8 of [`00-engine/PORTING_SM37.md`](00-engine/PORTING_SM37.md) lists them.
- **Licence:** [MIT](LICENSE), as upstream.
