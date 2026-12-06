#!/usr/bin/env python3
"""Check the linked Volta SM70 instruction stream, scoreboards, and pipeline hazards."""
import argparse
from collections import deque
from pathlib import Path
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

TOOLCHAIN_DIR = Path(__file__).resolve().parent
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))


def _is_executable(path):
    p = Path(path)
    return p.is_file() and os.access(p, os.X_OK)


def _cuda_version_key(path):
    nums = [int(n) for n in re.findall(r"\d+", Path(path).parent.parent.name)]
    return tuple(nums)


def resolve_nvdisasm(override=None):
    """Return an executable nvdisasm path, or None if unavailable."""
    if override:
        found = shutil.which(override)
        if found:
            return found
        if _is_executable(override):
            return str(override)
        return None
    env = os.environ.get("NVDISASM")
    if env:
        found = shutil.which(env)
        if found:
            return found
        if _is_executable(env):
            return env
        return None
    found = shutil.which("nvdisasm")
    if found:
        return found
    for pat in ("/usr/local/cuda-12*/bin/nvdisasm", "/usr/local/cuda/bin/nvdisasm"):
        matches = [m for m in glob.glob(pat) if _is_executable(m)]
        if matches:
            matches.sort(key=_cuda_version_key, reverse=True)
            return matches[0]
    return None


def output(*args):
    return subprocess.check_output(args, text=True)


def kernel_entries(obj):
    symbols = output("nm", "-ng", "--defined-only", str(obj))
    return [(int(pc, 16), name) for pc, name in
            re.findall(r"^([\da-fA-F]+) R (k_\w+)$", symbols, re.M)]


def disassemble_sm70(raw, disasm_mode="auto", nvdisasm_override=None):
    """Disassemble raw Volta SM70 bytes into `/*pc*/ OP operands ;` lines."""
    if len(raw) % 16:
        raise ValueError(f"truncated 16-byte SM70 stream ({len(raw)} bytes)")
    nv_exe = resolve_nvdisasm(nvdisasm_override)
    if disasm_mode == "nvdisasm":
        if not nv_exe:
            hint = nvdisasm_override or os.environ.get("NVDISASM") or "nvdisasm"
            raise FileNotFoundError(
                f"nvdisasm requested (--disasm nvdisasm) but not found: {hint}"
            )
        backend = "nvdisasm"
    elif disasm_mode == "builtin":
        backend = "builtin"
    elif disasm_mode == "auto":
        backend = "nvdisasm" if nv_exe else "builtin"
    else:
        raise ValueError(f"unsupported disasm mode: {disasm_mode}")

    if backend == "nvdisasm":
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rodata.bin"
            path.write_bytes(raw)
            return output(nv_exe, "-b", "SM70", str(path)), backend

    print(
        "[disasm=builtin-codec; pass --disasm nvdisasm for independent CUDA 12.x oracle]",
        flush=True,
    )
    from codec import decode

    lines = []
    for offset in range(0, len(raw), 16):
        word = int.from_bytes(raw[offset:offset + 16], "little")
        try:
            ins = decode(word, offset, arch="SM70")
            op = ins.text("SM70").split(" | ", 1)[0]
        except ValueError as exc:
            op = f"INVALID ({exc})"
        lines.append(f"/*{offset:04x}*/ {op} ;")
    return "\n".join(lines) + "\n", backend


def check_scoreboards(instructions, raw, start, end):
    incoming = {start: 0}
    pending = deque([start])
    collisions = set()
    while pending:
        pc = pending.popleft()
        op = instructions[pc]
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        write = (high >> 46) & 7
        wait = (high >> 52) & 63
        live = incoming[pc] & ~wait
        if write < 6:
            bit = 1 << write
            if live & bit:
                collisions.add((pc, write))
            if re.search(r"\b(?:(?:F2I|I2FP?|F2FP?|FRND|MUFU)\.|(?:POPC|DMUL|DADD|DFMA)\b)", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for target in successors:
            if start <= target < end and (target not in incoming or live & ~incoming[target]):
                incoming[target] = incoming.get(target, 0) | live
                pending.append(target)
    return sorted(collisions)


def check_hadd2_f32_latency(instructions, raw, start, end):
    """Volta SM70 HADD2.F32 has 8-cycle fixed latency (vs 6c on Ampere SM86)."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bHADD2\.F32\s+(R\d+),", op)
        if not m:
            continue
        dst = m.group(1)
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 8:
            nop = instructions[cur]
            parts = nop.split(",", 1)
            src_str = parts[1] if len(parts) > 1 else ""
            if nop.startswith("STG") or nop.startswith("STS") or (nop.startswith("@") and ("STG" in nop or "STS" in nop)):
                src_str = nop
            if re.search(rf"\b{dst}\b", src_str):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if not nop.startswith("@") and re.search(rf"\b\w+\s+{dst},", nop):
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def check_iadd3_fadd_latency(instructions, raw, start, end):
    """Volta SM70 IADD3 -> FP32 has 5-cycle latency (stall=4 hits writeback bubble)."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bIADD3\s+(R\d+),", op)
        if not m:
            continue
        dst = m.group(1)
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 5:
            nop = instructions[cur]
            parts = nop.split(",", 1)
            src_str = parts[1] if len(parts) > 1 else ""
            if re.search(r"\b(?:FADD|FMUL|FFMA|FSEL|FMNMX|FSETP)\b", nop) and re.search(rf"\b{dst}\b", src_str):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if not nop.startswith("@") and re.search(rf"\b\w+\s+{dst},", nop):
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def check_imad_wide_mem_latency(instructions, raw, start, end):
    """Volta SM70 IMAD.WIDE -> LDG/STG needs >= 4c before reading hi32 address reg."""
    violations = []
    for pc in range(start, end, 16):
        op = instructions[pc]
        m = re.search(r"\bIMAD\.WIDE\.[US]32\s+R(\d+),", op)
        if not m:
            continue
        rd = int(m.group(1))
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        cycles = (high >> 41) & 15
        cur = pc + 16
        while cur < end and cycles < 4:
            nop = instructions[cur]
            if re.search(r"\b(?:LDG|STG)\.", nop) and re.search(rf"\[R{rd}\b", nop):
                violations.append((hex(pc), op, hex(cur), nop, cycles))
                break
            if re.search(r"\b(?:BRA|EXIT)\b", nop):
                break
            chigh = int.from_bytes(raw[cur + 8:cur + 16], "little")
            cycles += (chigh >> 41) & 15
            cur += 16
    return violations


def check_adj_load_half2_wait(instructions, raw, start, end):
    """Volta SM70 guard: disallow adjacent LDG/LDS(wr<6, stall<2) -> HADD2.F32/HFMA2/HMUL2 WAIT(1<<wr)."""
    violations = []
    for pc in range(start, end - 16, 16):
        op = instructions[pc]
        if not re.search(r"\b(?:LDG|LDS)\b", op):
            continue
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        wr = (high >> 46) & 7
        stall = (high >> 41) & 15
        if wr >= 6 or stall >= 2:
            continue
        nop = instructions[pc + 16]
        if not re.search(r"\b(?:HADD2\.F32|HFMA2|HMUL2)\b", nop):
            continue
        nhigh = int.from_bytes(raw[pc + 24:pc + 32], "little")
        nwait = (nhigh >> 52) & 63
        if nwait & (1 << wr):
            violations.append((hex(pc), op, wr, stall, hex(pc + 16), nop, nwait))
    return violations


def audit_blob(raw, entries, disasm_mode="auto", nvdisasm_override=None):
    """Audit a raw SM70 .rodata blob and kernel entry table."""
    assembly, backend = disassemble_sm70(
        raw, disasm_mode=disasm_mode, nvdisasm_override=nvdisasm_override
    )
    instructions = {int(pc, 16): op.strip() for pc, op in
                    re.findall(r"/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);", assembly)}
    if set(instructions) != set(range(0, len(raw), 16)) or not entries or entries[0][0]:
        missing = sorted(set(range(0, len(raw), 16)) - set(instructions))[:10]
        raise ValueError(
            f"incomplete SM70 disassembly ({len(instructions)}/{len(raw)//16}, "
            f"first missing={list(map(hex, missing))})"
        )
    for pc in sorted(instructions):
        op = instructions[pc]
        if "?" in op or "INVALID" in op.upper():
            raise ValueError(f"illegal SM70 opcode at {pc:#x}: {op}")
        high = int.from_bytes(raw[pc + 8:pc + 16], "little")
        if ((high >> 41) & 15) >= 12 and (high >> 45) & 1:
            raise ValueError(f"illegal stall/yield at {pc:#x}: {op}")
    ends = [pc for pc, _ in entries[1:]] + [len(raw)]
    for (start, name), end in zip(entries, ends):
        collisions = check_scoreboards(instructions, raw, start, end)
        if collisions:
            raise ValueError(f"{name} has XU write-barrier reuses at {collisions}")
        hadd_viol = check_hadd2_f32_latency(instructions, raw, start, end)
        if hadd_viol:
            raise ValueError(f"{name} has HADD2.F32 <8c latency hazard: {hadd_viol}")
        i2f_viol = check_iadd3_fadd_latency(instructions, raw, start, end)
        if i2f_viol:
            raise ValueError(f"{name} has IADD3->FP32 <5c latency hazard: {i2f_viol}")
        iw_viol = check_imad_wide_mem_latency(instructions, raw, start, end)
        if iw_viol:
            raise ValueError(f"{name} has IMAD.WIDE->LDG/STG <4c latency hazard: {iw_viol}")
        adj_viol = check_adj_load_half2_wait(instructions, raw, start, end)
        if adj_viol:
            raise ValueError(
                f"{name} has adjacent LDG/LDS(wr<6,stall<2)->HADD2.F32/HFMA2/HMUL2 wait hazard: {adj_viol}"
            )
    return len(entries), len(instructions), len(raw), backend


def audit(obj, executable, disasm_mode="auto", nvdisasm_override=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rodata.bin"
        output("objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(path))
        raw = path.read_bytes()
        output("objcopy", "-O", "binary", "-j", ".rodata", str(executable), str(path))
        if path.read_bytes().count(raw) != 1:
            raise ValueError("linked image does not contain the complete kernel section")
    entries = kernel_entries(obj)
    n_kernels, n_slots, n_bytes, _ = audit_blob(
        raw, entries, disasm_mode=disasm_mode, nvdisasm_override=nvdisasm_override
    )
    print(f"{executable}: {n_kernels} kernels, {n_slots} SM70 slots, "
          f"{n_bytes} bytes, 0 illegal opcodes, 0 stall/yield errors, "
          f"0 XU barrier reuses, 0 HADD2.F32/IADD3->FP32/IMAD.WIDE latency hazards, "
          f"0 adj LDG/LDS->half2 wait hazards!")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument(
        "--disasm",
        choices=("auto", "nvdisasm", "builtin"),
        default="auto",
        help="disassembler backend (default: auto)",
    )
    parser.add_argument(
        "--nvdisasm",
        metavar="EXEC",
        default=None,
        help="path to CUDA 12.x nvdisasm binary",
    )
    args = parser.parse_args(argv)
    try:
        audit(
            args.object,
            args.executable,
            disasm_mode=args.disasm,
            nvdisasm_override=args.nvdisasm,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"audit_sass_sm70: FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
