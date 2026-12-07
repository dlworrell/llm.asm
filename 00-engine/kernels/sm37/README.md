# `kernels/sm37/`: Kepler GK210 kernel pack (Tesla K80)

The GPU kernels for the K80 port, `TARGET=nvidia-gk210`. The plan and the work log are in [`../../PORTING_SM37.md`](../../PORTING_SM37.md).

**Status:** six kernels. `k_smoke` (`out[i] = i * 3 + base`) is the kernel planned for the first run on a K80 (step 6). Step 4b added the first inference kernels: `k_embed_dequant`, `k_rmsnorm`, `k_matvec_q8_0`, `k_argmax_p1` and `k_argmax_p2`. They run on the SM37 emulator, bit for bit against NumPy. The rest of the inference kernels come in steps 4c and 4d. Nothing here has run on a K80 yet.

| Kernel | Computes | Grid, block, shared |
| --- | --- | --- |
| `k_smoke` | `out[i] = i * 3 + base` | any |
| `k_embed_dequant` | One Q8_0 embedding row to FP32 | `ceil(dim / 256)`, 256 |
| `k_rmsnorm` | RMSNorm of one FP32 vector, `dim % 4 == 0` | 1, 256, 36 bytes |
| `k_matvec_q8_0` | `y = W x` or `y += W x`, Q8_0 `W`, `K % 256 == 0`, one warp per row | `ceil(M / 4)`, 128 |
| `k_argmax_p1` | Each block's largest logit and its index | 64, 256, 64 bytes |
| `k_argmax_p2` | The index of the largest of the 64, to the `u32` at `state + 8` bytes | 1, 32 |

The step 4b kernels take the same parameters, in the same order, as their SM86 counterparts, from `c[0x0][0x140]`. On ties the argmax is the smallest index; NaN logits are skipped.

| File | What it is |
| --- | --- |
| `sass_sm37.inc` | NASM macros that encode Kepler instructions, one per instruction form, plus the macros that lay out groups and control words |
| `kernels_sm37.asm` | The kernel pack: `sass_kernels_start`, one `k_*` symbol per kernel, `sass_kernels_end` |
| `kernels_sm37.ptx` | The step 4b kernels in PTX, the source that CUDA 11.4 `ptxas` compiled before each kernel was written into the pack |
| `sass2nasm.py` | Writes the kernels of a `ptxas` cubin as macro calls: the starting point for a new kernel in `kernels_sm37.asm` |
| `reference_sm37.py` | NumPy replicas of the kernels: the same FP32 operations in the same order |
| `test_sass_sm37.asm`, `test_sass_sm37.sass` | Every macro with edge-case operands, and the same code in the SASS toolchain's text format |
| `test_kernels_sm37.py` | The checks below |

## Build and check

Built with NASM only, like the SM86 pack. The checks run on the CPU and need no GPU:

```sh
make -C 00-engine TARGET=nvidia-gk210                      # the pack, and the host programs without AVX
make -C 00-engine/kernels/sm37 test
make -C 00-engine TARGET=nvidia-gk210 verify-sass NVDISASM=/path/to/cuda-11.4/nvdisasm
```

- `make test` requires:
  - `k_smoke` to equal [`hello_sm37.sass`](../../tools/sass-toolchain/hello_sm37.sass), which the toolchain's tests hold to the bytes CUDA 11.4 `ptxas` emits;
  - with `PTXAS_SM37=/path/to/cuda-11.4/ptxas`, the step 4b kernels to equal what that `ptxas` compiles from `kernels_sm37.ptx`, byte for byte, and their shared memory to match;
  - each step 4b kernel, run on the [SM37 emulator](../../tools/sass-toolchain/kepler_emu.py), to give the results of its replica in `reference_sm37.py` bit for bit, and float64 results within a tolerance (needs NumPy). The cases include partial blocks, `add_res`, ties, NaN, all `-inf`, and a second pass over the logits;
  - the test source to assemble to the same bytes as its listing;
  - bad operands to stop NASM.
- `verify-sass` decodes the pack with [`tools/sass-toolchain`](../../tools/sass-toolchain) and reassembles it to the same bytes. With `NVDISASM` it also requires CUDA 11.4 `nvdisasm` to agree on every word.

## Writing kernels

Each instruction macro takes its operands in the order SASS lists them, then the instruction's schedule byte, then an optional guard (`PRED_P0` to `PRED_PT`, `PRED_NP0` to `PRED_NP6`). A source predicate, such as `K_SEL`'s, is written the same way, and may also be `PRED_NPT` (false):

```nasm
k_example:
    K_MOV_C0   R1, 0x44, 0x30              ; MOV R1, c[0x0][0x44]
    K_S2R      R0, SR_TID_X, 0x28
    K_EXIT     0x2e, PRED_NP0              ; @!P0 EXIT
    K_END_KERNEL                           ; BRA to itself, then NOPs to the end of the group
```

- Code is in 64-byte groups: one control word, then seven instructions. The macros insert the control words; the source lists only instructions.
- A label at the start of a group names the group's address, which is how `ptxas` branches to a group's first instruction.
- End every kernel with `K_END_KERNEL`, and put `K_ALIGN 256` before each kernel after the first. `K_PACK_END` after `sass_kernels_end` stops the build if a group was left open.
- What the schedule bits mean has not been established (see the toolchain README). Until it has, copy the schedule bytes `ptxas` emits for equivalent code; `sm37_reference.ptx` in the toolchain is the place for such reference kernels.
- Add a macro for a new instruction form with its encoding from `kepler.py`. Add a line for it to both test files, and to `MACROS` in `sass2nasm.py`.
- The macros check every operand: register numbers, 64-bit pairs and 128-bit quads (an even register, a multiple of 4), immediates, constant offsets, shifts, byte selects and shuffle lanes. A bad operand stops NASM.

### How the step 4b kernels were written

1. Write the kernel in `kernels_sm37.ptx`, with `.rn` on every FP32 operation (so `ptxas` neither fuses nor reorders), `.pragma "nounroll"` on its loops, `.reqntid` for the block size, and `shfl.sync` with all 32 lanes.
2. Compile it with CUDA 11.4 `ptxas -arch=sm_37`, the last release that targets the K80.
3. Run the cubin on the emulator against a NumPy replica in `reference_sm37.py` until the two agree bit for bit.
4. `python3 sass2nasm.py kernels_sm37.cubin k_name` prints the kernel as macro calls, with branch targets as local labels; an instruction with no macro stops it. Paste the output after `K_ALIGN 256`, with a header that gives the parameters' offsets, the grid, the block and the shared memory.
5. `PTXAS_SM37=... make test` holds the pack to `ptxas`'s bytes from then on, so a later edit to either the PTX or the NASM source must keep them equal.
