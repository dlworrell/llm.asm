"""Write a ptxas kernel as sass_sm37.inc macro calls.

    python3 sass2nasm.py kernels_sm37.cubin k_rmsnorm [...]

Each instruction of the kernel, decoded by tools/sass-toolchain/kepler.py, is
written as the macro for its form, with its schedule byte and guard. Branch
targets become local labels. The kernel's final branch to itself and the NOPs
after it become K_END_KERNEL. An instruction form with no macro stops the
script: add the macro to sass_sm37.inc first (see README.md).

The output is a starting point for kernels_sm37.asm, not its source:
test_kernels_sm37.py requires the pack to equal ptxas's bytes whichever way it
was written.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tools" / "sass-toolchain"))

import kepler  # noqa: E402
import kepler_emu  # noqa: E402

# Fixed bits of each form -> macro name and operand fields, in the macro's
# order. A flag bit the form allows picks a variant: {bit: macro}.
MACROS = {
    0x64c03c0000000002: ("K_MOV_C0", "DK"),
    0xe4c03c0000000002: ("K_MOV", "DB"),
    0x740000000003c002: ("K_MOV32I", "DL"),
    0x8640000000000002: ("K_S2R", "DS"),
    0xe500000000000002: ("K_SEL", "DABR"),
    0xe080000000000002: ("K_IADD", "DAB", {50: "K_IADD_CC", 46: "K_IADD_X", 52: "K_IADD_NA"}),
    0x6080000000000002: (None, "DAK", {50: "K_IADD_CC_C0", 46: "K_IADD_X_C0"}),
    0x61c0180000000002: ("K_IMUL_C0", "DAK"),
    0xda28000000000002: ("K_ICMP_EQ", "DABC"),
    0x5a28000000000002: ("K_ICMP_EQ_C0", "DAKC"),
    0x5108000000000002: ("K_IMAD_C0", "DAKC"),
    0x4000000000000001: ("K_IADD32I", "DAN", {55: "K_IADD32I_CC"}),
    0xa108000000000001: ("K_IMAD_I", "DAIC"),
    0xa000000000000001: (None, "DAIC", {50: "K_IMAD_U32_CC_I"}),
    0xa210000000000001: ("K_IMAD_U32_HI_X_I", "DAIC"),
    0x9000000000000002: (None, "DACK", {50: "K_IMAD_U32_CC_R_C0"}),
    0x9210000000000002: ("K_IMAD_U32_HI_X_R_C0", "DACK"),
    0x60c0000000000002: ("K_ISCADD_C0", "DAKH", {50: "K_ISCADD_CC_C0"}),
    0xc140000000000001: ("K_SHR_U32_I", "DAI"),
    0xc240000000000001: ("K_SHL_I", "DAI"),
    0xb7c0000000000001: ("K_SHF_L", "DAYC"),
    0xc7c0000000000001: ("K_SHF_R", "DAYC"),
    0x2000000000000000: ("K_LOP32I_AND", "DAL"),
    0xb600000000000001: ("K_PRMT_I", "DAIC"),
    0xb780000000000001: ("K_BFI_I", "DAIC"),
    0xdb58000000000002: ("K_ISETP_NE_AND", "PQABR"),
    0x5b58000000000002: ("K_ISETP_NE_AND_C0", "PQAKR"),
    0xdb60000000000002: ("K_ISETP_GE_U32_AND", "PQABR"),
    0x5b60000000000002: ("K_ISETP_GE_U32_AND_C0", "PQAKR"),
    0xb360000000000001: ("K_ISETP_GE_U32_AND_I", "PQAIR"),
    0xe2c0000000000002: ("K_FADD", "DAB", {48: "K_FSUB", 51: "K_FRSUB", 22: "K_FADD_S"}),
    0xc2c0000000000001: ("K_FADD_I", "DAF"),
    0x2000000000000002: ("K_FMUL32I", "DAG"),
    0xc300000000000001: ("K_FMNMX_I", "DAFR"),
    0xe340000000000002: ("K_FMUL", "DAB"),
    0x6340000000000002: ("K_FMUL_C0", "DAK"),
    0xe300000000000002: ("K_FMNMX", "DABR"),
    0xcc00000000000002: ("K_FFMA", "DABC"),
    0x8c00000000000002: ("K_FFMA_R_C0", "DACK"),
    0xdda0000000000002: ("K_FSETP_GT_AND", "PQABR"),
    0xdda1000000000002: ("K_FSETP_GT_OR", "PQABR"),
    0xdd90000000000002: ("K_FSETP_EQ_AND", "PQABR"),
    0x8400000002800002: ("K_MUFU_RSQ", "DA"),
    0x8400000001000002: ("K_MUFU_EX2", "DA"),
    0x8400000002000002: ("K_MUFU_RCP", "DA"),
    0xe480040000000002: ("K_RRO_EX2", "DB"),
    0xe5c000000000a802: ("K_I2F_F32_S32", "DB"),
    0xe5c0000000008802: ("K_I2F_F32_S8", "DB0"),
    0xe5c0100000008802: ("K_I2F_F32_S8", "DB1"),
    0xe5c0200000008802: ("K_I2F_F32_S8", "DB2"),
    0xe5c0300000008802: ("K_I2F_F32_S8", "DB3"),
    0xe540000000001802: ("K_F2F_F32_F16", "DB"),
    0xc480000000000000: ("K_LD_E", "DAE"),
    0xe480000000000000: ("K_ST_E", "AED"),
    0xe680000000000000: ("K_ST_E_128", "AED"),
    0xe580000000000000: ("K_ST_E_64", "AED", {22: "K_ST_E_64_S"}),
    0xc680000000000000: ("K_LD_E_128", "DAE"),
    0x600310be7f800001: ("K_LDG_E_128_P", "DA"),
    0x600310bd7f800001: ("K_LDG_E_128_T", "DA"),
    0x6002908d7f800001: ("K_LDG_E_64_T", "DA"),
    0x6002908e7f800001: ("K_LDG_E_64_P", "DA"),
    0x600110867f800001: ("K_LDG_E_U16_P", "DA"),
    0x600110857f800001: ("K_LDG_E_U16_T", "DA"),
    0x600090857f800001: ("K_LDG_E_S8_T", "DA"),
    0x7a60000000000002: ("K_LDS", "DAO"),
    0x7a70000000000002: ("K_LDS_128", "DAO"),
    0x7ae0000000000002: ("K_STS", "AOD", {22: "K_STS_S"}),
    0x7ae8000000000002: ("K_STS_64", "AOD"),
    0x7880000780000002: ("K_SHFL_BFLY_I", "ZDAJM"),
    0x8580000000003c02: ("K_NOP", "", {22: "K_NOP_S"}),
    0x180000000000003c: ("K_EXIT", ""),
    0x120000000000003c: ("K_BRA", "T"),
    0x1480000000000000: ("K_SSY", "T"),
    0x8540dc0000000002: ("K_BAR_SYNC", ""),
    0x770000000000003e: ("K_TEXDEPBAR", "W"),
}


def signed(n, bits):
    return n - (1 << bits) if n >> (bits - 1) & 1 else n


def number(n):
    return f"-{-n:#x}" if n < 0 else f"{n:#x}"


def operand(key, n, labels):
    if key in "DABC":
        return "RZ" if n == 255 else f"R{n}"
    if key in "PQZ":
        return "PT" if n == 7 else f"P{n}"
    if key == "R":
        return guard_name(n)
    if key == "K":
        return number(signed(n, 14) * 4)
    if key == "I":
        return number(signed(n, 20))
    if key == "F":
        return f"{n << 12:#x}"        # the FP32 immediate's top 20 bits
    if key in "LNG":
        return f"{n:#x}"
    if key in "E":
        return number(signed(n, 32))
    if key == "O":
        return number(signed(n, 24))
    if key == "S":
        return "SR_" + kepler.SPECIAL[n].removeprefix("SR_").replace(".", "_")
    if key == "T":
        return labels[n]
    return f"{n:#x}"          # H, J, M, W, Y


def guard_name(n):
    return "PRED_" + ("N" if n & 8 else "") + ("PT" if n & 7 == 7 else f"P{n & 7}")


def transcribe(code, name):
    insts = list(kepler.instructions(code))
    by_pc = {i.pc: i for i in insts}
    # The final branch to itself and the NOPs after it: K_END_KERNEL.
    end = next(k for k in range(len(insts) - 1, -1, -1)
               if insts[k].form.root == "BRA" and branch_target(insts[k]) == insts[k].pc)
    for i in insts[end + 1:]:
        if i.form.root != "NOP" or i.sched or i.word != kepler.NOP:
            raise SystemExit(f"{name}: {i.text()} after the final BRA")
    targets = {branch_target(i) for i in insts[:end] if i.form.root in ("BRA", "SSY")}
    labels = {t: f".L_{t:04x}" for t in targets}
    out = [f"{name}:"]
    for i in insts[:end]:
        # A label before a group's first instruction names the group's address.
        if i.pc % 64 == 8:
            if i.pc in labels:
                raise SystemExit(f"{name}: branch to {i.pc:#x}, a group's first "
                                 "instruction: the macros cannot label it")
            if i.pc - 8 in labels:
                out.append(f"{labels[i.pc - 8]}:")
        elif i.pc in labels:
            out.append(f"{labels[i.pc]}:")
        out.append("    " + call(i, labels, name))
    out.append("    K_END_KERNEL")
    missing = [t for t in targets if t not in by_pc and t + 8 not in by_pc]
    if missing:
        raise SystemExit(f"{name}: branch targets outside the kernel: {missing}")
    return "\n".join(out)


def branch_target(inst):
    return inst.branch_target()


def call(inst, labels, kernel):
    f = inst.form
    entry = MACROS.get(f.base)
    if entry is None:
        raise SystemExit(f"{kernel}+{inst.pc:#x}: no macro for {inst.text()}; add one to sass_sm37.inc")
    macro, keys, variants = (entry + ({},))[:3]
    set_flags = [b for b in f.flags if inst.word >> b & 1]
    if len(set_flags) > 1 or (set_flags and set_flags[0] not in variants):
        raise SystemExit(f"{kernel}+{inst.pc:#x}: no macro for the flags of {inst.text()}")
    if set_flags:
        macro = variants[set_flags[0]]
    if macro is None:
        raise SystemExit(f"{kernel}+{inst.pc:#x}: no macro for {inst.text()} without its flags")
    values = inst.values
    ops = []
    for key in keys:
        if key.isdigit():
            ops.append(key)
        elif key == "T":
            ops.append(labels[branch_target(inst)])
        else:
            ops.append(operand(key, values[key], labels))
    ops.append(f"{inst.sched:#04x}")
    guard = inst.guard
    if guard != 7:
        if not f.guarded:
            raise SystemExit(f"{kernel}+{inst.pc:#x}: guard on an unguarded form")
        ops.append(guard_name(guard))
    return f"{macro:<22s} " + ", ".join(ops)


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    kernels = kepler_emu.load_cubin(Path(argv[1]).read_bytes())
    for name in argv[2:]:
        print(transcribe(kernels[name].code, name))
        print()


if __name__ == "__main__":
    main(sys.argv)
