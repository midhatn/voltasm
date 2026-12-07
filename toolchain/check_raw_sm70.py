#!/usr/bin/env python3
"""
Volta SM70 static SASS hazard auditor:
  1. CFG-aware fixed-latency RAW latency check (across straight-line, branches, and loop back-edges):
     - <4c same-pipe ALU / FP32
     - <5c cross-pipe IADD3 -> FP32 FMA (FADD/FSUB/FMUL/FFMA) or FALU (FSEL/FMNMX)
     - <6c cross-pipe non-IADD INT (LOP3/SHF/MOV/SEL/PRMT/LEA) -> FP32 FMA or FALU
     - <6c cross-pipe INT (IADD3/LOP3/SHF/MOV/SEL/PRMT/LEA) <-> IMAD (including IMAD.MOV)
     - <6c cross-pipe FALU (FSEL/FMNMX, ALU/FCMP pipe) <-> FP32 FMA (FADD/FSUB/FMUL/FFMA) or IMAD
     - <6c FALU (FSEL/FMNMX) -> F2F/F2I/MUFU/SHFL/LD*/ST*/FP16x2/FALU
     - <6c cross-pipe INT -> FP16x2 (HFMA2/HMUL2/HADD2/HSET2/HMNMX2)
     - <6c ALU / FALU / IMAD / FP32 -> MIO address register ([Ra] in LDG/LDS/STG/STS) or SHFL source
     - <6c INT (incl. PRMT) / FALU / IMAD / FP32 -> MIO store data register (STG/STS)
     - <9c FP16x2 (HADD2 / HADD2.F32 / HMUL2 / HFMA2) or FP64 (DMUL/DADD/DFMA) -> any consumer
     - <12c ISETP/FSETP/R2P -> predicated/branch/FSEL consumer (6c for SEL)
  2. CFG scoreboard barrier arm-window check (zero allowlist):
     - <2c stall on rd_bar < 6 or wr_bar < 6 immediately before a direct CFG
       successor whose wait_mask waits on (1 << bar)
  3. Full CFG dataflow Volta MIO address/source WAR hazard check
     (catches LDG/LDS/STG/STS address or data registers clobbered before their
      assigned WR/RD scoreboard barrier is waited across all branches & loops!)
"""
import argparse
import glob
import os
from pathlib import Path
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


def select_backend(disasm_mode="auto", nvdisasm_override=None):
    nv_exe = resolve_nvdisasm(nvdisasm_override)
    if disasm_mode == "nvdisasm":
        if not nv_exe:
            hint = nvdisasm_override or os.environ.get("NVDISASM") or "nvdisasm"
            raise FileNotFoundError(
                f"nvdisasm requested (--disasm nvdisasm) but not found: {hint}"
            )
        return "nvdisasm", nv_exe
    if disasm_mode == "builtin":
        return "builtin", None
    if disasm_mode == "auto":
        return ("nvdisasm", nv_exe) if nv_exe else ("builtin", None)
    raise ValueError(f"unsupported disasm mode: {disasm_mode}")


def disassemble_chunk(chunk, backend, nv_exe=None, tmp_dir=None, name="kernel"):
    """Disassemble a single Volta SM70 kernel chunk into `/*pc*/ OP operands ;` lines."""
    if len(chunk) % 16:
        raise ValueError(f"{name}: truncated 16-byte SM70 stream ({len(chunk)} bytes)")
    if backend == "nvdisasm":
        p = Path(tmp_dir) / f"{name}.bin"
        p.write_bytes(chunk)
        return subprocess.check_output([nv_exe, "-b", "SM70", str(p)], text=True)

    from codec import instructions as decode_instructions

    lines = []
    for ins in decode_instructions(chunk, base=0, arch="SM70"):
        op = ins.text("SM70").split(" | ", 1)[0]
        lines.append(f"/*{ins.pc:04x}*/ {op} ;")
    return "\n".join(lines) + "\n"


def _mio_store_data_regs(op, ops_str):
    """Return payload register indices read by an STG/STS instruction."""
    if not op.startswith(("STG", "STS")):
        return set()
    ops = [o.strip() for o in ops_str.split(",")] if ops_str else []
    if len(ops) < 2:
        return set()
    dm = re.search(r"\bR(\d+)\b", ops[1])
    if not dm:
        return set()
    rd = int(dm.group(1))
    op_parts = op.split(".")
    regs = {rd}
    if "64" in op_parts:
        regs.add(rd + 1)
    if "128" in op_parts:
        regs.update((rd + 1, rd + 2, rd + 3))
    return regs


def pipe_of(op):
    if op.startswith("HADD2"):
        return "HADD2"
    if op.startswith(("HMUL2", "HFMA2")):
        return "FP16X2"
    if op.startswith(("DMUL", "DADD", "DFMA")):
        return "FP64"
    if op.startswith("IMAD"):
        return "IMAD"
    # GV100 silicon law: FSEL (0x0208) and FMNMX (0x0209) run on ALU/FCMP, NOT FP32 FMA.
    if op.startswith(("FSEL", "FMNMX")):
        return "FALU"
    if op.startswith(("IADD", "LOP", "SHF", "MOV", "SEL", "PRMT", "LEA", "ISETP", "FSETP")):
        return "INT"
    if op.startswith(("FADD", "FSUB", "FMUL", "FFMA")):
        return "FP"
    if op.startswith(("LDG", "LDS", "STG", "STS", "SHFL")):
        return "MIO"
    return "OTHER"


def req_reg_lat(prod_op, cons_op, is_mio_addr, is_mio_data=False):
    pp, cp = pipe_of(prod_op), pipe_of(cons_op)
    if pp in ("HADD2", "FP16X2", "FP64"):
        return 9
    if is_mio_data and pp in ("INT", "IMAD", "FP", "FALU"):
        return 6
    if (pp == "INT" and cp == "IMAD") or (pp == "IMAD" and cp == "INT"):
        return 6
    if (pp == "FALU" and cp == "IMAD") or (pp == "IMAD" and cp == "FALU"):
        return 6
    if (pp == "FALU" and cp == "FP") or (pp == "FP" and cp == "FALU"):
        return 6
    if pp == "INT" and cp in ("FP", "FALU"):
        return 5 if prod_op.startswith("IADD") else 6
    if pp == "FALU" and (
        cp == "FALU"
        or cons_op.startswith(("F2F", "F2I", "MUFU", "SHFL", "LDG", "LDS", "STG", "STS"))
    ):
        return 6
    if pp in ("INT", "FALU") and cons_op.startswith(("HFMA2", "HMUL2", "HADD2", "HSET2", "HMNMX2")):
        return 6
    if (is_mio_addr or cons_op.startswith("SHFL")) and pp in ("INT", "IMAD", "FP", "FALU"):
        return 6
    return 4


def parse_rw(txt):
    pred_use = None
    body = txt
    pm = re.match(r"^@(!?P\d+)\s+(.*)", txt)
    if pm:
        pred_use = pm.group(1).lstrip("!")
        body = pm.group(2)
    parts = body.split(None, 1)
    op = parts[0]
    op_parts = op.split(".")
    ops_str = parts[1] if len(parts) > 1 else ""
    ops = [o.strip() for o in ops_str.split(",")] if ops_str else []
    w_regs, r_regs, mio_addr_regs, w_preds, r_preds = set(), set(), set(), set(), set()
    if pred_use:
        r_preds.add(pred_use)
    if op.startswith(("STG", "STS", "BRA", "EXIT", "BAR", "NOP", "MEMBAR", "ERRBAR", "WARPSYNC", "CCTL")):
        for o in ops:
            for r in re.findall(r"\bR(\d+)\b", o):
                ri = int(r)
                r_regs.add(ri)
                if op.startswith(("STG", "STS")) and f"[R{r}" in o:
                    mio_addr_regs.add(ri)
                    if op.startswith("STG"):
                        r_regs.add(ri + 1)
                        mio_addr_regs.add(ri + 1)
            for pr in re.findall(r"\bP(\d+)\b", o):
                r_preds.add(f"P{pr}")
        if op.startswith(("STG", "STS")) and len(ops) >= 2:
            dm = re.search(r"\bR(\d+)\b", ops[1])
            if dm:
                rd = int(dm.group(1))
                if "64" in op_parts:
                    r_regs.add(rd + 1)
                if "128" in op_parts:
                    r_regs.update([rd + 1, rd + 2, rd + 3])
    elif op.startswith("R2P"):
        for o in ops[1:]:
            for r in re.findall(r"\bR(\d+)\b", o):
                r_regs.add(int(r))
        mask = 0x7f
        if len(ops) >= 3:
            try:
                mask = int(ops[2], 0)
            except ValueError:
                mask = 0x7f
        for bit in range(7):
            if mask & (1 << bit):
                w_preds.add(f"P{bit}")
    elif op.startswith(("ISETP", "FSETP")):
        for o in ops[:2]:
            for pr in re.findall(r"\bP(\d+)\b", o):
                w_preds.add(f"P{pr}")
        for o in ops[2:]:
            for r in re.findall(r"\bR(\d+)\b", o):
                r_regs.add(int(r))
            for pr in re.findall(r"\bP(\d+)\b", o):
                r_preds.add(f"P{pr}")
    elif op.startswith("SHFL"):
        if ops:
            for pr in re.findall(r"\bP(\d+)\b", ops[0]):
                w_preds.add(f"P{pr}")
        if len(ops) >= 2:
            m1 = re.search(r"\bR(\d+)\b", ops[1])
            if m1:
                w_regs.add(int(m1.group(1)))
        for o in ops[2:]:
            for r in re.findall(r"\bR(\d+)\b", o):
                r_regs.add(int(r))
    elif op.startswith("HMMA"):
        if ops:
            m0 = re.search(r"\bR(\d+)\b", ops[0])
            if m0:
                rd = int(m0.group(1))
                w_regs.update([rd, rd + 1])
            for o in ops[1:]:
                m1 = re.search(r"\bR(\d+)\b", o)
                if m1:
                    rs = int(m1.group(1))
                    r_regs.update([rs, rs + 1])
    else:
        if ops:
            m0 = re.search(r"\bR(\d+)\b", ops[0])
            if m0:
                rd = int(m0.group(1))
                w_regs.add(rd)
                if "WIDE" in op_parts or "64" in op_parts or op.startswith(("DMUL", "DADD", "DFMA", "I2F.F64", "FRND.F64", "CS2R")):
                    w_regs.add(rd + 1)
                if "128" in op_parts:
                    w_regs.update([rd + 1, rd + 2, rd + 3])
        for o in ops[1:]:
            for r in re.findall(r"\bR(\d+)\b", o):
                ri = int(r)
                r_regs.add(ri)
                if op.startswith(("DMUL", "DADD", "DFMA", "FRND.F64", "F2F.F32.F64")):
                    r_regs.add(ri + 1)
                if op.startswith(("LDG", "LDS")) and f"[R{r}" in o:
                    mio_addr_regs.add(ri)
                    if op.startswith("LDG"):
                        r_regs.add(ri + 1)
                        mio_addr_regs.add(ri + 1)
            for pr in re.findall(r"\bP(\d+)\b", o):
                r_preds.add(f"P{pr}")
    return op, w_regs, r_regs, mio_addr_regs, w_preds, r_preds, ops_str


def analyze_kernel(chunk, dis):
    """Run Pass 1 (CFG fixed-latency RAW) and Pass 2 (CFG MIO addr/src WAR) on one kernel."""
    insns = []
    pc_to_idx = {}
    for line in dis.splitlines():
        m = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s+(.*);", line)
        if not m:
            continue
        pc = int(m.group(1), 16)
        txt = m.group(2).strip()
        hi = int.from_bytes(chunk[pc + 8:pc + 16], "little")
        stall = (hi >> 41) & 0xF
        wr_bar = (hi >> 46) & 0x7
        rd_bar = (hi >> 49) & 0x7
        wait_mask = (hi >> 52) & 0x3F
        pc_to_idx[pc] = len(insns)
        insns.append((pc, txt, stall, wr_bar, rd_bar, wait_mask))

    if len(insns) * 16 != len(chunk):
        raise ValueError(
            f"incomplete SM70 disassembly ({len(insns)}/{len(chunk)//16} slots)"
        )

    end_idx = len(insns)
    for idx, (pc, txt, *_) in enumerate(insns):
        bm = re.match(r"^BRA\s+0x([0-9a-fA-F]+)", txt)
        if bm and int(bm.group(1), 16) == pc:
            end_idx = idx
            break
    k_insns = insns[:end_idx]

    # Build CFG once for both passes
    parsed = []
    mio_data_map = []
    succs_map = {}
    for idx, (pc, txt, stall, wr_bar, rd_bar, wait_mask) in enumerate(k_insns):
        op, wr, rr, mar, wp, rp, ops_str = parse_rw(txt)
        parsed.append((op, wr, rr, mar, wp, rp, ops_str))
        mio_data_map.append(_mio_store_data_regs(op, ops_str))
        is_pred = txt.startswith("@")
        s = []
        if op == "EXIT":
            if is_pred and idx + 1 < len(k_insns):
                s.append(idx + 1)
        elif op == "BRA":
            bm = re.search(r"0x([0-9a-fA-F]+)", ops_str)
            if bm:
                tpc = int(bm.group(1), 16)
                if tpc in pc_to_idx and pc_to_idx[tpc] < len(k_insns):
                    s.append(pc_to_idx[tpc])
            if is_pred and idx + 1 < len(k_insns):
                s.append(idx + 1)
        else:
            if idx + 1 < len(k_insns):
                s.append(idx + 1)
        succs_map[idx] = s

    # --- Pass 1: CFG-aware fixed-latency RAW check (ALU/cross-pipe/MIO-addr/HADD2/pred) ---
    errs = set()
    for idx, (pc, txt, stall, wr_bar, rd_bar, wait_mask) in enumerate(k_insns):
        op, wr, rr, mar, wp, rp, _ = parsed[idx]
        if wr_bar != 7 or op.startswith("HMMA") or (not wr and not wp):
            continue
        stack = [(s, max(stall, 1), set(wr), set(wp)) for s in succs_map[idx]]
        visited = set()
        while stack:
            ci, cyc, lr, lp = stack.pop()
            if cyc >= 12 or (not lr and not lp):
                continue
            key = (ci, cyc, frozenset(lr), frozenset(lp))
            if key in visited:
                continue
            visited.add(key)
            cpc, ctxt, cstall, cwb, crb, cwm = k_insns[ci]
            cop, cwr, crr, cmar, cwp, crp, _ = parsed[ci]
            cmdr = mio_data_map[ci]
            for r in (lr & crr):
                rl = req_reg_lat(op, cop, r in cmar, r in cmdr)
                if cyc < rl:
                    errs.add((cpc, ctxt, f"R{r} from 0x{pc:x}({op}) gap={cyc}c < {rl}c"))
            for pr in (lp & crp):
                pl = 6 if cop.startswith("SEL") else 12
                if cyc < pl:
                    errs.add((cpc, ctxt, f"{pr} from 0x{pc:x}({op}) gap={cyc}c < {pl}c"))
            nlr, nlp = set(lr), set(lp)
            if not ctxt.startswith("@"):
                nlr -= cwr
                nlp -= cwp
            if cop.startswith("BAR"):
                continue
            for s in succs_map[ci]:
                stack.append((s, cyc + max(cstall, 1), nlr, nlp))

    # --- Pass 1b: CFG scoreboard barrier arm-window check (stall >= 2 before immediate wait) ---
    # On Volta SM70 (GV100), rd_bar < 6 or wr_bar < 6 with stall < 2 immediately before
    # a direct CFG successor waiting on (1 << bar) races the barrier arm window.
    for idx, (pc, txt, stall, wr_bar, rd_bar, wait_mask) in enumerate(k_insns):
        if stall >= 2 or (rd_bar >= 6 and wr_bar >= 6):
            continue
        op = parsed[idx][0]
        for si in succs_map[idx]:
            spc, stxt, _, _, _, swm = k_insns[si]
            if rd_bar < 6 and (swm & (1 << rd_bar)):
                errs.add((spc, stxt, f"B{rd_bar} rd_bar from 0x{pc:x}({op}) arm-window stall={stall}c < 2c before wait"))
            if wr_bar < 6 and (swm & (1 << wr_bar)):
                errs.add((spc, stxt, f"B{wr_bar} wr_bar from 0x{pc:x}({op}) arm-window stall={stall}c < 2c before wait"))

    # --- Pass 2: Full CFG dataflow MIO address/source WAR check ---
    war_findings = set()
    if k_insns:
        EMPTY = tuple(frozenset() for _ in range(6))
        in_state = [None] * len(k_insns)
        in_state[0] = EMPTY
        wl = [0]
        while wl:
            idx = wl.pop()
            pc, txt, stall, wr_bar, rd_bar, wait_mask = k_insns[idx]
            st = list(in_state[idx])
            for b in range(6):
                if wait_mask & (1 << b):
                    st[b] = frozenset()
            op, w_regs, _, _, _, _, ops_str = parsed[idx]
            op_parts = op.split(".")
            ops = [o.strip() for o in ops_str.split(",")] if ops_str else []

            for b in range(6):
                for (r, spc, skind) in st[b]:
                    if r in w_regs:
                        war_findings.add((pc, txt, f"clobbers R{r} while {skind} from 0x{spc:x} live on B{b}"))

            if op.startswith(("LDG", "LDS")):
                am = re.search(r"\[R(\d+)", ops_str)
                if am:
                    ra = int(am.group(1))
                    aregs = (ra, ra + 1) if op.startswith("LDG") else (ra,)
                    bar = rd_bar if rd_bar < 6 else (wr_bar if wr_bar < 6 else None)
                    if bar is not None:
                        st[bar] = st[bar] | frozenset((r, pc, f"{op}-addr") for r in aregs)
            elif op.startswith(("STG", "STS")):
                aregs = set()
                am = re.search(r"\[R(\d+)", ops_str)
                if am:
                    ra = int(am.group(1))
                    aregs.update((ra, ra + 1) if op.startswith("STG") else (ra,))
                if len(ops) >= 2:
                    dm = re.search(r"\bR(\d+)\b", ops[1])
                    if dm:
                        rd = int(dm.group(1))
                        aregs.add(rd)
                        if "64" in op_parts:
                            aregs.add(rd + 1)
                        if "128" in op_parts:
                            aregs.update([rd + 1, rd + 2, rd + 3])
                if rd_bar < 6:
                    st[rd_bar] = st[rd_bar] | frozenset((r, pc, f"{op}-src") for r in aregs)

            out_st = tuple(st)
            for sidx in succs_map[idx]:
                prev = in_state[sidx]
                if prev is None:
                    in_state[sidx] = out_st
                    wl.append(sidx)
                else:
                    merged = tuple(prev[b] | out_st[b] for b in range(6))
                    if merged != prev:
                        in_state[sidx] = merged
                        wl.append(sidx)

    return errs, war_findings


def audit_object(obj, disasm_mode="auto", nvdisasm_override=None):
    backend, nv_exe = select_backend(disasm_mode, nvdisasm_override)
    if backend == "builtin":
        print(
            "[disasm=builtin-codec; pass --disasm nvdisasm for independent CUDA 12.x oracle]",
            flush=True,
        )

    nm = subprocess.check_output(["nm", "-n", str(obj)], text=True)
    syms = []
    end = None
    for line in nm.splitlines():
        p = line.split()
        if len(p) == 3 and p[1] == "R" and p[2].startswith("k_"):
            syms.append((int(p[0], 16), p[2]))
        if line.endswith(" sass_kernels_end"):
            end = int(p[0], 16)
    if not syms:
        raise ValueError(f"{obj}: no k_* kernel symbols found in .rodata")

    hard_errs = 0
    mio_war_errs = 0

    with tempfile.TemporaryDirectory(prefix="rawchk_") as td:
        tdp = Path(td)
        ro_path = tdp / "ro.bin"
        subprocess.check_call(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro_path)])
        blob = ro_path.read_bytes()
        if end is None:
            end = len(blob)

        for i, (off, name) in enumerate(syms):
            nxt = syms[i + 1][0] if i + 1 < len(syms) else end
            chunk = blob[off:nxt]
            dis = disassemble_chunk(chunk, backend, nv_exe=nv_exe, tmp_dir=tdp, name=name)
            errs, war_findings = analyze_kernel(chunk, dis)
            hard_errs += len(errs)
            mio_war_errs += len(war_findings)
            if errs:
                print(f"FAIL {name}: {len(errs)} CFG RAW errors!")
                for pc, txt, msg in sorted(errs)[:10]:
                    print(f"  0x{pc:04x}: {txt} <-- {msg}")
            if war_findings:
                print(f"FAIL {name}: {len(war_findings)} CFG MIO-addr/src WAR errors!")
                for pc, txt, msg in sorted(war_findings)[:10]:
                    print(f"  0x{pc:04x}: {txt} <-- {msg}")

    print(
        f"check_raw_sm70: {len(syms)} kernels checked, {hard_errs} CFG RAW errors "
        f"(<2c bar-arm / <4c ALU / <5c IADD->FP/FALU / <6c cross-pipe/INT->FP/FALU/IMAD.MOV/FSEL/FMNMX/INT->FP16x2/MIO-addr/MIO-data/SHFL "
        f"/ <9c FP16x2/FP64 / <12c pred), "
        f"{mio_war_errs} CFG MIO-addr/src WAR errors."
    )
    return len(syms), hard_errs, mio_war_errs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object", type=Path)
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
        _, hard_errs, mio_war_errs = audit_object(
            args.object,
            disasm_mode=args.disasm,
            nvdisasm_override=args.nvdisasm,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"check_raw_sm70: FAIL: {exc}", file=sys.stderr)
        return 2
    return 1 if (hard_errs or mio_war_errs) else 0


if __name__ == "__main__":
    sys.exit(main())
