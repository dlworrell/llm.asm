"""Locate the faulting instruction in an x86-64 ELF core file (e.g. a qemu-user core).

Prints the faulting RIP, the mapped file it falls in (from NT_FILE) with the offset
into that file, and a disassembly of the bytes at RIP taken from the core's PT_LOAD
segments, or from the mapped file when the core does not hold the page.
Usage: python3 sigill_core.py CORE
"""
import struct
import subprocess
import sys
import tempfile


def notes(data, off, size):
    end = off + size
    while off < end:
        namesz, descsz, ntype = struct.unpack_from("<III", data, off)
        off += 12
        name = data[off:off + namesz].rstrip(b"\0")
        off += (namesz + 3) & ~3
        desc = data[off:off + descsz]
        off += (descsz + 3) & ~3
        yield name, ntype, desc


def main(path):
    data = open(path, "rb").read()
    assert data[:4] == b"\x7fELF" and data[4] == 2, "not an ELF64 file"
    e_phoff, = struct.unpack_from("<Q", data, 0x20)
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 0x36)
    loads, rip, files, signo = [], None, [], None
    for i in range(e_phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz, _, _ = struct.unpack_from(
            "<IIQQQQQQ", data, e_phoff + i * e_phentsize)
        if p_type == 1:
            loads.append((p_vaddr, p_offset, p_filesz))
        elif p_type == 4:
            for name, ntype, desc in notes(data, p_offset, p_filesz):
                if ntype == 1 and rip is None:  # NT_PRSTATUS
                    signo, = struct.unpack_from("<i", desc, 0)
                    rip, = struct.unpack_from("<Q", desc, 112 + 16 * 8)
                elif ntype == 0x46494c45:  # NT_FILE
                    count, page = struct.unpack_from("<QQ", desc, 0)
                    ents = [struct.unpack_from("<QQQ", desc, 16 + 24 * k) for k in range(count)]
                    names = desc[16 + 24 * count:].split(b"\0")
                    files = [(s, e, o * page, n.decode(errors="replace")) for (s, e, o), n in zip(ents, names)]
    print(f"signal {signo}, rip {rip:#x}")
    where = [f for f in files if f[0] <= rip < f[1]]
    if where:
        s, e, o, n = where[0]
        print(f"in {n} at file offset {rip - s + o:#x} (mapping {s:#x}-{e:#x})")
    else:
        print("rip is not in a file mapping (anonymous or JIT memory)")
    code = None
    for vaddr, off, size in loads:
        if vaddr <= rip < vaddr + size:
            code = data[off + rip - vaddr: off + min(size, rip - vaddr + 32)]
    if not code and where:
        s, e, o, n = where[0]
        with open(n, "rb") as f:
            f.seek(rip - s + o)
            code = f.read(32)
    if not code:
        print("no bytes available at rip")
        return
    print("bytes at rip:", code[:16].hex(" "))
    with tempfile.NamedTemporaryFile(suffix=".bin") as t:
        t.write(code)
        t.flush()
        out = subprocess.run(["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel",
                              f"--adjust-vma={rip:#x}", t.name],
                             capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.strip().startswith(f"{rip:x}:")]
    print("faulting instruction:", lines[0].strip() if lines else out.strip().splitlines()[-1])
    return code


def file_vaddr(blob, off):
    """File offset -> link-time virtual address, from the ELF's PT_LOAD headers."""
    e_phoff, = struct.unpack_from("<Q", blob, 0x20)
    e_phentsize, e_phnum = struct.unpack_from("<HH", blob, 0x36)
    for i in range(e_phnum):
        p_type, _, p_offset, p_vaddr, _, p_filesz, _, _ = struct.unpack_from(
            "<IIQQQQQQ", blob, e_phoff + i * e_phentsize)
        if p_type == 1 and p_offset <= off < p_offset + p_filesz:
            return off - p_offset + p_vaddr
    return None


def find_in(code, candidates):
    """No NT_FILE in qemu-user cores: find the faulting bytes in the candidate files."""
    needle = code[:24]
    for path in candidates:
        try:
            blob = open(path, "rb").read()
        except OSError:
            continue
        hits = []
        i = blob.find(needle)
        while i >= 0 and len(hits) < 3:
            hits.append(i)
            i = blob.find(needle, i + 1)
        for off in hits:
            va = file_vaddr(blob, off) if blob[:4] == b"\x7fELF" else None
            sym = ""
            if va is not None:
                nm = subprocess.run(["nm", "-D", "-n", "--defined-only", path],
                                    capture_output=True, text=True).stdout.splitlines()
                best = None
                for l in nm:
                    parts = l.split()
                    if len(parts) == 3 and int(parts[0], 16) <= va:
                        best = (int(parts[0], 16), parts[2])
                if best:
                    sym = f" = {best[1]}+{va - best[0]:#x} (nearest dynamic symbol)"
            print(f"found in {path} at file offset {off:#x}"
                  + (f", vaddr {va:#x}" if va is not None else "") + sym)


if __name__ == "__main__":
    code = main(sys.argv[1])
    if code and len(sys.argv) > 2:
        find_in(code, sys.argv[2:])
