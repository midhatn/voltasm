# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator and static auditor test suite for
GQA-4 cooperative HMMA.884 DFlash2 SWA Ring Attention:
  - `k_df2_swa_attn_b8_hmma_sm70` (Br=32, Bc=32, D=128, 128 thr, regs=96, smem=0x4800)
  - `k_df2_swa_attn_b8_hmma_red_sm70` (generalized split-K / ring_cap / Far-KV reducer)

Coverage (`check_scoreboard=True`, `smem_size=0x4800`, 0 SMEM bank conflicts):
1. All 4 static auditors: `sass.py verify`, `hazards.py`, `audit_sass_sm70.py`,
   and `check_raw_sm70.py` (0 errors, 0 warnings, 0 notes), plus MaxR/SMEM
   occupancy (`3 CTAs/SM` under `0x11` 64 KiB carveout), inner KV loop `< 768`
   slots (12 KiB L0I$ cliff), `DF2SWAH_` macro hygiene, and `ACT_SK_OFF`/L2 caps.
2. Direct drop-in parity vs existing scalar `k_df2_swa_attn_b8_splitk_sm70` and
   unmodified `k_df2_swa_attn_b8_splitk_red_sm70` + FP64 reference across
   `ctx_len in {0, 1, 17, 31, 32, 33, 256, 2048}` (incl. `state_va` vs `s_imm`
   bit-identity and fused Q8_1_F32 output parity).
3. Batch sweep `B = 1..8` with tight global allocations (OOB read safety),
   untouched NaN canaries for `i >= B` and inactive splits, and both
   `is_causal = 0` (bidirectional draft block) and `is_causal = 1` (causal).
4. Circular ring wraparound at `W = 2048` (`s = 2060, 11319, 19600`),
   `W = 8192` (`s = 8210`), and non-power-of-two `W` (`300`, `19`).
5. Generalized `split_k` invariance (`1, 16, 20, 32, 40`), exact Stage-1
   log-sum-exp partial sum check, and byte-exact reducer parity at defaults.
6. Optional Pre-RoPE Far-KV splice (`--df2-retrieve`): bit-identity when off /
   `s <= W` / `n_far == 0`, odd `n_far = 1` mixed far+ring inside one `Bc=32`
   tile, `n_far = 35` clamp to 32, and intra-warp mixed far+ring (`chunk=103`).
7. Extreme logits, zero Q/K/V (`1e-30f` Q8_1 guard), and dynamic confirmation
   that `VOTE.ANY` O-rescale skip executes fewer instructions when `corr == 1`.
"""
from __future__ import annotations

import heapq
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70
import check_raw_sm70
import codec
import emu_sm70
import hazards
from isa import FIELDS
import sass

SMEM_BYTES = 0x4800               # 18,432 B = 18.0 KiB (3 CTAs/SM @ 64 KiB)
RED_SMEM_BYTES = 0x400            # 1,024 B
SCALAR_SMEM_BYTES = 0x2000        # 8,192 B (existing k_df2_swa_attn_b8_splitk_sm70)
L0_ICACHE_SLOTS = 768             # 12.00 KiB GV100 L0I$ cliff
ACT_SK_CAP_BYTES = 0xA00000       # 10.00 MiB
GV100_L2_BYTES = 6 * 1024 * 1024  # 6.00 MiB
NAN_CANARY_U32 = 0x7FC01234
INV_SQRT128 = 1.0 / math.sqrt(128.0)


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _to_wsl_path(p: Path) -> str:
    out = subprocess.check_output(["wsl", "--", "wslpath", "-a", p.resolve().as_posix()], text=True)
    return out.strip()


def _assemble_nasm_elf64(wrapper_asm: Path, out_obj: Path, inc_dir: Path) -> None:
    nasm_exe = shutil.which("nasm")
    if nasm_exe:
        subprocess.check_call(
            [nasm_exe, "-Werror", "-f", "elf64", f"-I{inc_dir}", "-o", str(out_obj), str(wrapper_asm)]
        )
        return
    if shutil.which("wsl"):
        w_inc = _to_wsl_path(inc_dir)
        w_out = _to_wsl_path(out_obj)
        w_src = _to_wsl_path(wrapper_asm)
        subprocess.check_call(
            ["wsl", "nasm", "-Werror", "-f", "elf64", f"-I{w_inc}", "-o", w_out, w_src]
        )
        return
    raise unittest.SkipTest("neither native nasm nor wsl nasm is available")


def _extract_elf_rodata_and_symbols(obj_path: Path) -> tuple[bytes, dict[str, int]]:
    """Pure-Python ELF64 .rodata + symbol table reader (zero external nm/objcopy)."""
    raw = obj_path.read_bytes()
    e_shoff, = struct.unpack_from("<Q", raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    shdrs = [
        struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr_off = shdrs[e_shstrndx][4]

    def _cstr(tbl_off: int, idx: int) -> str:
        end = raw.index(b"\x00", tbl_off + idx)
        return raw[tbl_off + idx : end].decode("utf-8", errors="replace")

    rodata_idx = -1
    rodata = b""
    symtab_hdr = None
    for idx, sh in enumerate(shdrs):
        name = _cstr(shstr_off, sh[0])
        if name == ".rodata":
            rodata_idx = idx
            rodata = raw[sh[4] : sh[4] + sh[5]]
        elif sh[1] == 2:  # SHT_SYMTAB
            symtab_hdr = sh
    if rodata_idx < 0 or symtab_hdr is None:
        raise AssertionError(f"{obj_path}: missing .rodata or .symtab")

    str_off = shdrs[symtab_hdr[6]][4]
    sym_off, sym_sz, sym_ent = symtab_hdr[4], symtab_hdr[5], symtab_hdr[9]
    syms: dict[str, int] = {}
    for pos in range(sym_off, sym_off + sym_sz, sym_ent):
        st_name, _st_info, _st_other, st_shndx, st_value, _st_size = struct.unpack_from("<IBBHQQ", raw, pos)
        if st_shndx == rodata_idx and st_name != 0:
            syms[_cstr(str_off, st_name)] = st_value
    return rodata, syms


def _write_cbuf(cb0_bytes: bytes) -> emu_sm70.ConstantMemory:
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    return cbuf


def _pack_hmma_cb0(
    sk_va: int,
    q_va: int,
    rk_va: int,
    rv_va: int,
    bk_va: int,
    bv_va: int,
    state_va: int,
    s_imm: int,
    b_imm: int = 0,
    fk_va: int = 0,
    fv_va: int = 0,
    nfar_va: int = 0,
    ring_cap: int = 0,
    split_k: int = 0,
    flags: int = 0,
) -> bytes:
    return struct.pack(
        "<QQQQQQQIIQQQIII",
        sk_va, q_va, rk_va, rv_va, bk_va, bv_va,
        state_va, s_imm, b_imm,
        fk_va, fv_va, nfar_va,
        ring_cap, split_k, flags,
    )


def _pack_scalar_cb0(
    sk_va: int,
    q_va: int,
    rk_va: int,
    rv_va: int,
    bk_va: int,
    bv_va: int,
    state_va: int,
    s_imm: int,
    fk_va: int = 0,
    fv_va: int = 0,
    nfar_va: int = 0,
) -> bytes:
    return struct.pack(
        "<QQQQQQQIIQQQ",
        sk_va, q_va, rk_va, rv_va, bk_va, bv_va,
        state_va, s_imm, 0,
        fk_va, fv_va, nfar_va,
    )


def _pack_red_cb0(
    out_f32_va: int,
    out_qs_va: int,
    out_d_va: int,
    sk_va: int,
    state_va: int,
    s_imm: int,
    ring_cap: int = 0,
    split_k: int = 0,
    nfar_va: int = 0,
) -> bytes:
    return struct.pack(
        "<QQQQQIIIIQ",
        out_f32_va, out_qs_va, out_d_va, sk_va, state_va,
        s_imm, ring_cap, split_k, 0, nfar_va,
    )


def _gmem_write(mem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    end = addr + len(payload)
    for r in mem._regions:
        if r.base <= addr and end <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"unmapped write at {addr:#x} (+{len(payload)})")


def _split_params(s: int, ring_cap: int, split_k: int, n_far: int = 0, far_enabled: bool = False):
    nf = min(n_far, 32) if (far_enabled and s > ring_cap) else 0
    if nf > 0:
        far_lo = s - ring_cap
        n_far_tok = min(nf * 16, ring_cap)
        p_far_end = far_lo + n_far_tok
        lo = far_lo
        n_ctx = ring_cap
    else:
        far_lo = 0
        p_far_end = 0
        lo = (s - (ring_cap - 1)) if s > (ring_cap - 1) else 0
        n_ctx = s - lo
    chunk = max(16, (n_ctx + split_k - 1) // split_k)
    return lo, n_ctx, chunk, far_lo, p_far_end


def _fp64_swa_split_ref(
    q_vec: list[float],
    ring_k: dict[int, list[float]],
    ring_v: dict[int, list[float]],
    blk_k: list[list[float]],
    blk_v: list[list[float]],
    s: int,
    i: int,
    b: int,
    ring_cap: int,
    p_start: int,
    p_end: int,
    include_blk: bool,
    is_causal: bool = False,
    far_k: list[list[float]] | None = None,
    far_v: list[list[float]] | None = None,
    far_lo: int = 0,
    p_far_end: int = 0,
) -> tuple[list[float], float, float]:
    keys: list[list[float]] = []
    vals: list[list[float]] = []
    pos_q = s + i
    for pk in range(p_start, p_end):
        if pk < p_far_end:
            assert far_k is not None and far_v is not None
            keys.append(far_k[pk - far_lo])
            vals.append(far_v[pk - far_lo])
        elif (pos_q - pk) < ring_cap:
            slot = pk % ring_cap
            keys.append(ring_k[slot])
            vals.append(ring_v[slot])
    if include_blk:
        lim = min(i + 1, b) if is_causal else b
        for j in range(lim):
            keys.append(blk_k[j])
            vals.append(blk_v[j])
    assert keys, f"empty visible key set for i={i}, s={s}, [{p_start},{p_end})"
    scores = [sum(float(q_vec[d]) * float(k[d]) for d in range(128)) * INV_SQRT128 for k in keys]
    m_ref = max(scores)
    ws = [math.exp(x - m_ref) for x in scores]
    l_ref = sum(ws)
    o_ref = [sum(ws[t] * float(vals[t][d]) for t in range(len(keys))) for d in range(128)]
    return o_ref, m_ref, l_ref


def _fp64_swa_full_ref(
    q_vec: list[float],
    ring_k: dict[int, list[float]],
    ring_v: dict[int, list[float]],
    blk_k: list[list[float]],
    blk_v: list[list[float]],
    s: int,
    i: int,
    b: int,
    ring_cap: int,
    is_causal: bool = False,
    far_k: list[list[float]] | None = None,
    far_v: list[list[float]] | None = None,
    n_far: int = 0,
    far_enabled: bool = False,
) -> list[float]:
    lo, _, _, far_lo, p_far_end = _split_params(s, ring_cap, 1, n_far=n_far, far_enabled=far_enabled)
    o_sum, _, l_sum = _fp64_swa_split_ref(
        q_vec, ring_k, ring_v, blk_k, blk_v,
        s=s, i=i, b=b, ring_cap=ring_cap,
        p_start=lo, p_end=s, include_blk=True, is_causal=is_causal,
        far_k=far_k, far_v=far_v, far_lo=far_lo, p_far_end=p_far_end,
    )
    return [x / l_sum for x in o_sum]


def _make_fixture(
    rng: random.Random,
    s: int,
    b: int = 8,
    ring_cap: int = 2048,
    split_k: int = 16,
    kh_list: tuple[int, ...] = (0, 1, 2, 3),
    slots_to_fill: set[int] | None = None,
    mode: str = "normal",
    n_far_by_kh: tuple[int, int, int, int] = (0, 0, 0, 0),
    tight_b: bool = False,
):
    hd = 128
    mem = emu_sm70.GlobalMemory()
    sk_va = 0x0100000
    sk_bytes = split_k * 0x10000 + 16 * 8 * split_k * 8
    canary = struct.pack("<I", NAN_CANARY_U32)
    mem.map_region(sk_va, canary * (sk_bytes // 4))

    q_rows = b if tight_b else 8
    q_va = 0x1000000
    q_blk = [[[0.0] * hd for _ in range(16)] for _ in range(q_rows)]
    for i in range(q_rows):
        for qh in range(16):
            if mode == "zero_q":
                vec = [0.0] * hd
            elif mode == "extreme":
                vec = [_f32(rng.uniform(-6.0, 6.0)) for _ in range(hd)]
            else:
                vec = [_f32(rng.uniform(-0.8, 0.8)) for _ in range(hd)]
            q_blk[i][qh] = vec
    mem.map_region(
        q_va,
        struct.pack(f"<{q_rows * 16 * hd}f", *[x for row in q_blk for h in row for x in h]),
        readonly=True,
    )

    rk_va = 0x2000000
    rv_va = 0x4000000
    rk_raw = bytearray(ring_cap * 4 * hd * 2)
    rv_raw = bytearray(ring_cap * 4 * hd * 2)
    ring_k: list[dict[int, list[float]]] = [{} for _ in range(4)]
    ring_v: list[dict[int, list[float]]] = [{} for _ in range(4)]
    if slots_to_fill is None:
        lo = max(0, s - ring_cap)
        slots_to_fill = {p % ring_cap for p in range(lo, s)}
    for slot in sorted(slots_to_fill):
        for kh in kh_list:
            if mode == "zero_k":
                kb = [_f16_bits(0.0)] * hd
                vb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            elif mode == "zero_kv":
                kb = [_f16_bits(0.0)] * hd
                vb = [_f16_bits(0.0)] * hd
            elif mode == "extreme":
                kb = [_f16_bits(rng.uniform(-4.0, 4.0)) for _ in range(hd)]
                vb = [_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(hd)]
            else:
                kb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
                vb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            off = (slot * 4 + kh) * 256
            struct.pack_into("<128H", rk_raw, off, *kb)
            struct.pack_into("<128H", rv_raw, off, *vb)
            ring_k[kh][slot] = [_f16_to_f32(v) for v in kb]
            ring_v[kh][slot] = [_f16_to_f32(v) for v in vb]
    mem.map_region(rk_va, bytes(rk_raw), readonly=True)
    mem.map_region(rv_va, bytes(rv_raw), readonly=True)

    bk_va = 0x6000000
    bv_va = 0x6100000
    bk_raw = bytearray(q_rows * 4 * hd * 2)
    bv_raw = bytearray(q_rows * 4 * hd * 2)
    blk_k: list[list[list[float]]] = [[] for _ in range(4)]
    blk_v: list[list[list[float]]] = [[] for _ in range(4)]
    for j in range(q_rows):
        for kh in range(4):
            if mode == "zero_k":
                kb = [_f16_bits(0.0)] * hd
                vb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            elif mode == "zero_kv":
                kb = [_f16_bits(0.0)] * hd
                vb = [_f16_bits(0.0)] * hd
            elif mode == "extreme":
                kb = [_f16_bits(rng.uniform(-4.0, 4.0)) for _ in range(hd)]
                vb = [_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(hd)]
            else:
                kb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
                vb = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            off = (j * 4 + kh) * 256
            struct.pack_into("<128H", bk_raw, off, *kb)
            struct.pack_into("<128H", bv_raw, off, *vb)
            blk_k[kh].append([_f16_to_f32(v) for v in kb])
            blk_v[kh].append([_f16_to_f32(v) for v in vb])
    mem.map_region(bk_va, bytes(bk_raw), readonly=True)
    mem.map_region(bv_va, bytes(bv_raw), readonly=True)

    fk_va = 0x7000000
    fv_va = 0x7100000
    nfar_va = 0x7200000
    fk_raw = bytearray(4 * 512 * hd * 2)
    fv_raw = bytearray(4 * 512 * hd * 2)
    far_k: list[list[list[float]]] = [[] for _ in range(4)]
    far_v: list[list[list[float]]] = [[] for _ in range(4)]
    for kh in range(4):
        nf = min(n_far_by_kh[kh], 32)
        for idx in range(nf * 16):
            kb = [_f16_bits(rng.uniform(-1.2, 1.2)) for _ in range(hd)]
            vb = [_f16_bits(1.5 if d == 0 else rng.uniform(-0.8, 0.8)) for d in range(hd)]
            off = (kh * 512 + idx) * 256
            struct.pack_into("<128H", fk_raw, off, *kb)
            struct.pack_into("<128H", fv_raw, off, *vb)
            far_k[kh].append([_f16_to_f32(v) for v in kb])
            far_v[kh].append([_f16_to_f32(v) for v in vb])
    mem.map_region(fk_va, bytes(fk_raw), readonly=True)
    mem.map_region(fv_va, bytes(fv_raw), readonly=True)
    mem.map_region(nfar_va, struct.pack("<4I", *n_far_by_kh))

    out_f32_va = 0x8000000
    out_qs_va = 0x8100000
    out_d_va = 0x8200000
    state_va = 0x8300000
    mem.map_region(out_f32_va, 8 * 2048 * 4)
    mem.map_region(out_qs_va, 8 * 2048)
    mem.map_region(out_d_va, 8 * 64 * 4)
    st = bytearray(64)
    struct.pack_into("<I", st, 44, s)
    mem.map_region(state_va, bytes(st), readonly=True)

    return mem, {
        "sk_va": sk_va, "sk_bytes": sk_bytes,
        "q_va": q_va, "rk_va": rk_va, "rv_va": rv_va,
        "bk_va": bk_va, "bv_va": bv_va,
        "fk_va": fk_va, "fv_va": fv_va, "nfar_va": nfar_va,
        "out_f32_va": out_f32_va, "out_qs_va": out_qs_va, "out_d_va": out_d_va,
        "state_va": state_va,
        "q_blk": q_blk, "ring_k": ring_k, "ring_v": ring_v,
        "blk_k": blk_k, "blk_v": blk_v, "far_k": far_k, "far_v": far_v,
    }


def _load_module_artifacts():
    """Assemble/load standalone HMMA .o plus scalar reference kernels."""
    tmp_dir = tempfile.TemporaryDirectory(prefix="voltasm_df2_swa_")
    try:
        td = Path(tmp_dir.name)
        inc_dir = REPO_ROOT / "engine" / "kernels"

        hmma_env = os.environ.get("DF2_SWA_HMMA_OBJ")
        if hmma_env and Path(hmma_env).is_file():
            hmma_obj = Path(hmma_env)
        else:
            wrap = td / "wrap_hmma.asm"
            wrap.write_text(
                'bits 64\ndefault rel\n%include "sass_sm70.inc"\n'
                "%macro S_PAD_256 0\n  %rep 16\n    %if (($ - sass_kernels_start) & 255) != 0\n"
                "      S_NOP CTRL_YLD(0)\n    %endif\n  %endrep\n%endmacro\n"
                "section .rodata\nalign 256\nglobal sass_kernels_start, sass_kernels_end\n"
                'sass_kernels_start:\n%include "kernels_df2_swa_hmma_sm70.asm"\n'
                "S_PAD_256\nsass_kernels_end:\n",
                encoding="utf-8",
            )
            hmma_obj = td / "hmma.o"
            _assemble_nasm_elf64(wrap, hmma_obj, inc_dir)

        ref_env = os.environ.get("DF2_SWA_REF_OBJ")
        repo_all_obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if ref_env and Path(ref_env).is_file():
            ref_obj = Path(ref_env)
        elif repo_all_obj.is_file():
            ref_obj = repo_all_obj
        else:
            wrap_ref = td / "wrap_ref.asm"
            wrap_ref.write_text(
                'bits 64\ndefault rel\n%include "sass_sm70.inc"\n'
                "%macro S_PAD_256 0\n  %rep 16\n    %if (($ - sass_kernels_start) & 255) != 0\n"
                "      S_NOP CTRL_YLD(0)\n    %endif\n  %endrep\n%endmacro\n"
                "section .rodata\nalign 256\nglobal sass_kernels_start, sass_kernels_end\n"
                'sass_kernels_start:\n%include "kernels_decode_hmma_sm70.asm"\n'
                "S_PAD_256\nsass_kernels_end:\n",
                encoding="utf-8",
            )
            ref_obj = td / "ref.o"
            _assemble_nasm_elf64(wrap_ref, ref_obj, inc_dir)

        hmma_kernels = emu_sm70.load_elf_rodata_kernels(hmma_obj)
        ref_kernels = emu_sm70.load_elf_rodata_kernels(ref_obj)
        rodata, syms = _extract_elf_rodata_and_symbols(hmma_obj)
        return tmp_dir, hmma_obj, hmma_kernels, ref_kernels, rodata, syms
    except BaseException:
        tmp_dir.cleanup()
        raise


_ARTIFACTS = None


def setUpModule() -> None:
    global _ARTIFACTS
    _ARTIFACTS = _load_module_artifacts()


def tearDownModule() -> None:
    global _ARTIFACTS
    if _ARTIFACTS is not None:
        _ARTIFACTS[0].cleanup()
        _ARTIFACTS = None


def _run_hmma_ctas(code: bytes, ctas, cb0: bytes, mem: emu_sm70.GlobalMemory) -> emu_sm70.EmuStats:
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=_write_cbuf(cb0), gmem=mem, smem_size=SMEM_BYTES, check_scoreboard=True
    )
    total = emu_sm70.EmuStats()
    for kh, sk in ctas:
        _, st = sim.run_cta(block=(128, 1, 1), ctaid=(kh, sk, 0))
        total.instructions_executed += st.instructions_executed
        total.smem_transactions += st.smem_transactions
        total.smem_bank_conflicts += st.smem_bank_conflicts
        total.smem_max_way = max(total.smem_max_way, st.smem_max_way)
        total.hmma_steps += st.hmma_steps
        total.bar_syncs += st.bar_syncs
    return total


def _run_scalar_ctas(code: bytes, ctas, cb0: bytes, mem: emu_sm70.GlobalMemory) -> None:
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=_write_cbuf(cb0), gmem=mem, smem_size=SCALAR_SMEM_BYTES, check_scoreboard=True
    )
    for qh, sk in ctas:
        sim.run_cta(block=(256, 1, 1), ctaid=(qh, sk, 0))


def _run_red_ctas(code: bytes, qh_list, b: int, cb0: bytes, mem: emu_sm70.GlobalMemory) -> None:
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=_write_cbuf(cb0), gmem=mem, smem_size=RED_SMEM_BYTES, check_scoreboard=True
    )
    for qh in qh_list:
        for i in range(b):
            sim.run_cta(block=(32, 1, 1), ctaid=(qh, i, 0))


def _read_partial(mem: emu_sm70.GlobalMemory, sk_va: int, qh: int, i: int, sk: int, split_k: int):
    slot = (qh * 8 + i) * split_k + sk
    o_vals = struct.unpack("<128f", mem.read_raw(sk_va + slot * 512, 512))
    m_val, l_val = struct.unpack("<2f", mem.read_raw(sk_va + split_k * 0x10000 + slot * 8, 8))
    return o_vals, m_val, l_val


def _max_reg_used(insns) -> int:
    max_r = -1
    for ins in insns:
        for k, v in ins.values.items():
            if FIELDS[k].kind == "reg" and v < 255:
                max_r = max(max_r, v)
        ef = hazards.operands(ins)
        bits = (ef.reads | ef.writes) & ((1 << 255) - 1)
        if bits:
            max_r = max(max_r, bits.bit_length() - 1)
    return max_r


class TestStaticAuditorsAndResources(unittest.TestCase):
    def test_all_four_static_auditors_zero_findings(self) -> None:
        _, hmma_obj, hmma_k, _, rodata, syms = _ARTIFACTS
        entries = sorted((off, n) for n, off in syms.items() if n.startswith("k_") and "." not in n)
        # 1. sass.py verify (full textual round-trip + 0 errors, 0 warnings, 0 notes)
        img_obj = types.SimpleNamespace(path=hmma_obj, data=rodata, entries=entries, raw=False)
        report = sass.verify(img_obj, "SM70")
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["counts"], {})

        # 2. hazards.py per-kernel (0 errors, 0 warnings, 0 notes)
        for name in ("k_df2_swa_attn_b8_hmma_sm70", "k_df2_swa_attn_b8_hmma_red_sm70"):
            insns = list(codec.instructions(hmma_k[name].code, base=0, arch="SM70"))
            self.assertEqual(hazards.audit(insns), [], f"{name} reported hazards")

        # 3. audit_sass_sm70.py --disasm builtin
        nk, nslots, nbytes, backend = audit_sass_sm70.audit_blob(rodata, entries, disasm_mode="builtin")
        self.assertEqual(nk, 2)
        self.assertEqual(nbytes, nslots * 16)
        self.assertEqual(backend, "builtin")

        # 4. check_raw_sm70.py --disasm builtin (Pass 1 RAW + Pass 2 MIO WAR)
        for name in ("k_df2_swa_attn_b8_hmma_sm70", "k_df2_swa_attn_b8_hmma_red_sm70"):
            chunk = hmma_k[name].code
            dis = check_raw_sm70.disassemble_chunk(chunk, "builtin", name=name)
            raw_errs, war_errs = check_raw_sm70.analyze_kernel(chunk, dis)
            self.assertEqual(raw_errs, set(), f"{name} CFG RAW errors: {raw_errs}")
            self.assertEqual(war_errs, set(), f"{name} CFG WAR errors: {war_errs}")

    def test_resource_budget_occupancy_and_l0_icache(self) -> None:
        _, _, hmma_k, _, _, syms = _ARTIFACTS
        ins_main = list(codec.instructions(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, base=0, arch="SM70"))
        ins_red = list(codec.instructions(hmma_k["k_df2_swa_attn_b8_hmma_red_sm70"].code, base=0, arch="SM70"))
        self.assertLessEqual(_max_reg_used(ins_main), 93)  # regs=96 (+2 hidden <= 96)
        self.assertLessEqual(_max_reg_used(ins_red), 43)   # regs=48 (+2 hidden <= 48)

        # Law 5: inner KV tile loop strictly < 768 slots (12.00 KiB L0I$)
        lp_start = syms["k_df2_swa_attn_b8_hmma_sm70.df2swah_ctx_lp"]
        lp_end = syms["k_df2_swa_attn_b8_hmma_sm70.df2swah_blk_chk"]
        lp_slots = (lp_end - lp_start) // 16
        self.assertGreater(lp_slots, 0)
        self.assertLess(lp_slots, L0_ICACHE_SLOTS)

        # Law 7: uniform 0x11 (64 KiB SMEM) -> 3 CTAs/SM = 240 CTAs/wave on 80 SMs
        self.assertEqual(SMEM_BYTES % 256, 0)
        self.assertLessEqual(3 * SMEM_BYTES, 65536)
        self.assertLessEqual(3 * 128 * 96, 65536)
        self.assertLessEqual(3 * 128, 2048)

        # ACT_SK_OFF (10 MiB) & GV100 L2 (6 MiB) fit across split_k = 1..60
        for sk in (1, 16, 20, 32, 40, 60):
            total_bytes = sk * 0x10000 + 16 * 8 * sk * 8
            self.assertLessEqual(total_bytes, GV100_L2_BYTES)
            self.assertLessEqual(total_bytes, ACT_SK_CAP_BYTES)
            if sk == 16:
                self.assertEqual(sk * 0x10000, 0x100000)

    def test_strict_cross_pipe_silicon_hazards(self) -> None:
        """Full-CFG Dijkstra check splitting FALU (FSEL/FMNMX/FSETP) from FMA:
        - FALU -> ANY consumer >= 6c; any pipe_A != pipe_B >= 6c (incl. MIO data regs)
        - same-pipe fixed-latency >= 4c; FP16x2/FP64 >= 9c; HMMA -> non-HMMA >= 30c
        - F2F.F16.F32 >= 4c; PRED -> SEL >= 6c, PRED -> @P/BRA/FSEL >= 12c
        - no_yield stall <= 6 (Law 1 strict legality)
        """
        _, _, hmma_k, _, _, _ = _ARTIFACTS

        def _pipe(op: str) -> str:
            if op.startswith(("LDG", "LDS", "STG", "STS", "SHFL", "S2R", "CS2R")):
                return "MIO"
            if op.startswith(("HADD2", "HMUL2", "HFMA2", "HSET2", "HMNMX2")):
                return "FP16"
            if op.startswith(("DMUL", "DADD", "DFMA")):
                return "FP64"
            if op.startswith("HMMA"):
                return "HMMA"
            if op.startswith(("FSEL", "FMNMX", "FSETP")):
                return "FALU"
            if op.startswith(("FADD", "FMUL", "FFMA")):
                return "FMA"
            if op.startswith("IMAD"):
                return "IMAD"
            if op.startswith(("IADD", "LOP", "SHF", "MOV", "SEL", "PRMT", "LEA", "ISETP", "R2P", "VOTE")):
                return "INT"
            if op.startswith(("MUFU", "F2F", "F2I", "I2F", "FRND", "POPC")):
                return "XU_SFU"
            if op.startswith(("BRA", "EXIT", "BAR", "NOP", "WARPSYNC", "MEMBAR", "ERRBAR", "CCTL")):
                return "CTRL"
            raise AssertionError(f"unclassified opcode: {op}")

        def _req(prod_op: str, pp: str, cp: str, same_hmma_acc: bool) -> int:
            if pp == "MIO":
                return 0
            if pp == "XU_SFU":
                return 4 if prod_op.startswith("F2F.F16.F32") else 0
            if pp == "HMMA":
                return 0 if (cp == "HMMA" and same_hmma_acc) else 30
            if pp in ("FP16", "FP64"):
                return 9
            if pp == "FALU":
                return 6
            if pp in ("FMA", "INT", "IMAD"):
                return 6 if cp != pp else 4
            return 0

        for name in ("k_df2_swa_attn_b8_hmma_sm70", "k_df2_swa_attn_b8_hmma_red_sm70"):
            insns = list(codec.instructions(hmma_k[name].code, base=0, arch="SM70"))
            n = len(insns)
            succs, meta = [], []
            for idx, ins in enumerate(insns):
                c = ins.control
                if not c.yield_hint:
                    self.assertLessEqual(c.stall, 6, f"{name} {ins.pc:#x}: no_yield stall={c.stall} > 6")
                op = ins.form.name
                ef = hazards.operands(ins)
                w_r = {r for r in range(255) if (ef.writes >> r) & 1}
                r_r = {r for r in range(255) if (ef.reads >> r) & 1}
                w_p = {p for p in range(7) if (ef.writes >> (256 + p)) & 1}
                r_p = {p for p in range(7) if (ef.reads >> (256 + p)) & 1}
                acc = {r for r in range(255) if (ef.accumulator >> r) & 1}
                non_acc = r_r - acc
                if op.startswith("HMMA.884."):
                    for key in ("A", "B"):
                        rv = ins.values[key]
                        if rv < 255:
                            non_acc.update((rv, rv + 1))
                is_pred = (ins.guard & 7) != 7
                is_dead = ins.guard == 15
                meta.append((ins.pc, op, _pipe(op), c.stall, w_r, r_r, w_p, r_p, acc, non_acc, is_pred, is_dead, ins.guard & 7))
                sl = []
                if op == "BRA" and not is_dead:
                    tgt = ins.branch_target()
                    if 0 <= tgt < n * 16 and tgt % 16 == 0:
                        sl.append(tgt // 16)
                if (op not in ("BRA", "EXIT") or ins.guard != 7) and idx + 1 < n:
                    sl.append(idx + 1)
                succs.append(sl)

            viols = []
            for pi in range(n):
                pc, op, pp, st, w_r, _, w_p, _, _, _, _, dead, _ = meta[pi]
                if dead:
                    continue
                lim = 32 if pp == "HMMA" else 14
                for r in w_r:
                    if pp == "MIO" or (pp == "XU_SFU" and not op.startswith("F2F.F16.F32")):
                        continue
                    dist: dict[int, int] = {}
                    pq = [(max(st, 1), si) for si in succs[pi]]
                    heapq.heapify(pq)
                    while pq:
                        d, ci = heapq.heappop(pq)
                        if d >= lim or ci in dist:
                            continue
                        dist[ci] = d
                        cpc, cop, cp, cst, cw, crr, _, _, cacc, cnonacc, cpred, cdead, _ = meta[ci]
                        if not cdead:
                            if r in crr:
                                same_acc = pp == "HMMA" and cp == "HMMA" and r in cacc and r not in cnonacc
                                req = _req(op, pp, cp, same_acc)
                                if d < req:
                                    viols.append(f"{pc:#x}({pp}:{op})->{cpc:#x}({cp}:{cop}) R{r} {d}c<{req}c")
                            if not cpred and r in cw:
                                continue
                        for si in succs[ci]:
                            if si not in dist:
                                heapq.heappush(pq, (d + max(cst, 1), si))
                for p in w_p:
                    dist_p: dict[int, int] = {}
                    pq_p = [(max(st, 1), si) for si in succs[pi]]
                    heapq.heapify(pq_p)
                    while pq_p:
                        d, ci = heapq.heappop(pq_p)
                        if d >= 14 or ci in dist_p:
                            continue
                        dist_p[ci] = d
                        cpc, cop, cp, cst, _, _, cwp, crp, _, _, cpred, cdead, gp = meta[ci]
                        if not cdead:
                            if p in crp:
                                preq = 6 if (cop == "SEL" and gp != p) else 12
                                if d < preq:
                                    viols.append(f"{pc:#x}({pp}:{op})->{cpc:#x}({cp}:{cop}) P{p} {d}c<{preq}c")
                            if not cpred and p in cwp:
                                continue
                        for si in succs[ci]:
                            if si not in dist_p:
                                heapq.heappush(pq_p, (d + max(cst, 1), si))
            self.assertEqual(viols, [], f"{name} strict cross-pipe violations: {viols}")

    def test_macro_prefix_and_spdx_hygiene(self) -> None:
        src = (REPO_ROOT / "engine" / "kernels" / "kernels_df2_swa_hmma_sm70.asm").read_text(encoding="utf-8")
        self.assertTrue(src.startswith("; SPDX-License-Identifier: MIT\n"))
        for m in re.finditer(r"^\s*%macro\s+(\w+)", src, re.M):
            self.assertTrue(m.group(1).startswith("DF2SWAH_"), f"unprefixed macro: {m.group(1)}")
        for m in re.finditer(r"^\s*%define\s+(\w+)", src, re.M):
            name = m.group(1)
            self.assertTrue(
                name.startswith("DF2SWAH_") or name.startswith("F32_"),
                f"unprefixed define: {name}",
            )


class TestDropInParityVsScalarReference(unittest.TestCase):
    def _assert_dropin_case(self, s: int, kh_list: tuple[int, ...], seed: int, check_q81: bool = False) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        rng = random.Random(seed)
        mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=2048, split_k=16, kh_list=kh_list)
        sk_ref_va = 0x9000000
        out_ref_va = 0x9300000
        canary = struct.pack("<I", NAN_CANARY_U32)
        mem.map_region(sk_ref_va, canary * (fx["sk_bytes"] // 4))
        mem.map_region(out_ref_va, 8 * 2048 * 4)

        cb_h = _pack_hmma_cb0(
            fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s
        )
        cb_s = _pack_scalar_cb0(
            sk_ref_va, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s
        )
        qh_list = [kh * 4 + g for kh in kh_list for g in range(4)]

        st = _run_hmma_ctas(
            hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code,
            [(kh, sk) for kh in kh_list for sk in range(16)],
            cb_h, mem,
        )
        self.assertEqual(st.smem_bank_conflicts, 0, f"s={s}: bank conflicts detected")
        self.assertEqual(st.smem_max_way, 1, f"s={s}: max_way={st.smem_max_way}")
        self.assertGreater(st.hmma_steps, 0)

        # Inactive splits must leave NaN canary completely untouched
        lo, _, chunk, _, _ = _split_params(s, 2048, 16)
        for sk in range(1, 16):
            if lo + sk * chunk >= s:
                for qh in qh_list:
                    for i in range(8):
                        slot = (qh * 8 + i) * 16 + sk
                        self.assertEqual(mem.read_raw(fx["sk_va"] + slot * 512, 4), canary)
                        self.assertEqual(mem.read_raw(fx["sk_va"] + 0x100000 + slot * 8, 4), canary)

        # Compare via UNMODIFIED stock reducer k_df2_swa_attn_b8_splitk_red_sm70
        qs_va = fx["out_qs_va"] if check_q81 else 0
        d_va = fx["out_d_va"] if check_q81 else 0
        cb_rh = _pack_red_cb0(fx["out_f32_va"], qs_va, d_va, fx["sk_va"], 0, s)
        _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, qh_list, 8, cb_rh, mem)

        # Run existing scalar kernel on all splits for small s; representative splits for s >= 2048
        if s <= 33:
            scalar_qhs = qh_list
            scalar_splits = list(range(16))
        elif s <= 256:
            scalar_qhs = [qh_list[0]]
            scalar_splits = list(range(16))
        else:
            scalar_qhs = [qh_list[0]]
            scalar_splits = [0, 7, 15]
        _run_scalar_ctas(
            ref_k["k_df2_swa_attn_b8_splitk_sm70"].code,
            [(qh, sk) for qh in scalar_qhs for sk in scalar_splits],
            cb_s, mem,
        )
        full_scalar = len(scalar_splits) == 16
        if full_scalar:
            cb_rs = _pack_red_cb0(out_ref_va, 0, 0, sk_ref_va, 0, s)
            _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, scalar_qhs, 8, cb_rs, mem)

        max_err_fp64 = 0.0
        max_err_scalar = 0.0
        for qh in qh_list:
            kh = qh // 4
            for i in range(8):
                off = (i * 2048 + qh * 128) * 4
                got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + off, 512))
                ref64 = _fp64_swa_full_ref(
                    fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                    fx["blk_k"][kh], fx["blk_v"][kh], s=s, i=i, b=8, ring_cap=2048,
                )
                for d in range(128):
                    self.assertTrue(math.isfinite(got[d]))
                    max_err_fp64 = max(max_err_fp64, abs(got[d] - ref64[d]))
                if full_scalar and qh in scalar_qhs:
                    got_s = struct.unpack("<128f", mem.read_raw(out_ref_va + off, 512))
                    for d in range(128):
                        max_err_scalar = max(max_err_scalar, abs(got[d] - got_s[d]))
        if not full_scalar:
            for qh in scalar_qhs:
                for sk in scalar_splits:
                    for i in range(8):
                        og, _, lg = _read_partial(mem, fx["sk_va"], qh, i, sk, 16)
                        os_, _, ls_ = _read_partial(mem, sk_ref_va, qh, i, sk, 16)
                        for d in range(128):
                            max_err_scalar = max(max_err_scalar, abs(og[d] / lg - os_[d] / ls_))

        self.assertLessEqual(max_err_fp64, 5e-4, f"s={s}: FP64 max_err={max_err_fp64:.3e}")
        self.assertLessEqual(max_err_scalar, 5e-4, f"s={s}: scalar max_err={max_err_scalar:.3e}")

        if check_q81:
            for qh in qh_list:
                for i in range(8):
                    elem0 = i * 2048 + qh * 128
                    got_f = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + elem0 * 4, 512))
                    got_q = struct.unpack("<128b", mem.read_raw(fx["out_qs_va"] + elem0, 128))
                    got_d = struct.unpack("<4f", mem.read_raw(fx["out_d_va"] + (elem0 // 32) * 4, 16))
                    for g in range(4):
                        blk = got_f[g * 32 : (g + 1) * 32]
                        amax = max(abs(x) for x in blk)
                        d_exp = amax / 127.0 if amax > 1e-30 else 0.0
                        self.assertAlmostEqual(got_d[g], d_exp, delta=1e-6)
                        for j in range(32):
                            deq = got_q[g * 32 + j] * got_d[g]
                            self.assertAlmostEqual(deq, blk[j], delta=max(d_exp * 0.55, 1e-6))

    def test_ctx_len_0_1_17_31_32_33_256(self) -> None:
        self._assert_dropin_case(0, (0, 1, 2, 3), seed=100, check_q81=True)
        self._assert_dropin_case(1, (0, 3), seed=101)
        self._assert_dropin_case(17, (1, 2), seed=102, check_q81=True)
        self._assert_dropin_case(31, (0,), seed=103)
        self._assert_dropin_case(32, (2,), seed=104)
        self._assert_dropin_case(33, (3,), seed=105)
        self._assert_dropin_case(256, (1,), seed=106)

    def test_ctx_len_2048_full_window_and_stock_reducer(self) -> None:
        self._assert_dropin_case(2048, (2,), seed=2048)

    def test_state_va_vs_s_imm_bit_identical(self) -> None:
        _, _, hmma_k, _, _, _ = _ARTIFACTS
        rng = random.Random(303)
        s = 37
        mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=2048, split_k=16, kh_list=(1,))
        sk_b = 0x9000000
        mem.map_region(sk_b, fx["sk_bytes"])
        cb_imm = _pack_hmma_cb0(fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s)
        cb_st = _pack_hmma_cb0(sk_b, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], fx["state_va"], 999)
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(1, 0), (1, 1), (1, 2)], cb_imm, mem)
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(1, 0), (1, 1), (1, 2)], cb_st, mem)
        for qh in range(4, 8):
            for i in range(8):
                for sk in (0, 1, 2):
                    slot = (qh * 8 + i) * 16 + sk
                    self.assertEqual(
                        mem.read_raw(fx["sk_va"] + slot * 512, 512),
                        mem.read_raw(sk_b + slot * 512, 512),
                    )
                    self.assertEqual(
                        mem.read_raw(fx["sk_va"] + 0x100000 + slot * 8, 8),
                        mem.read_raw(sk_b + 0x100000 + slot * 8, 8),
                    )


class TestBatchSizesAndCausalModes(unittest.TestCase):
    def test_batch_b1_to_b8_tight_alloc_and_oob_canaries(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        canary = struct.pack("<I", NAN_CANARY_U32)
        for b in range(1, 9):
            rng = random.Random(500 + b)
            s = 19 if (b & 1) else 0
            mem, fx = _make_fixture(rng, s=s, b=b, ring_cap=2048, split_k=16, kh_list=(0,), tight_b=True)
            cb = _pack_hmma_cb0(
                fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"],
                0, s, b_imm=b,
            )
            st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(0, 0), (0, 1)], cb, mem)
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)

            # Rows i >= b MUST stay untouched NaN canaries
            for qh in range(4):
                for i in range(b, 8):
                    for sk in (0, 1):
                        slot = (qh * 8 + i) * 16 + sk
                        self.assertEqual(mem.read_raw(fx["sk_va"] + slot * 512, 512), canary * 128)
                        self.assertEqual(mem.read_raw(fx["sk_va"] + 0x100000 + slot * 8, 8), canary * 2)

            cb_r = _pack_red_cb0(fx["out_f32_va"], 0, 0, fx["sk_va"], 0, s)
            _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, range(4), b, cb_r, mem)
            for qh in range(4):
                for i in range(b):
                    got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + (i * 2048 + qh * 128) * 4, 512))
                    ref = _fp64_swa_full_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][0], fx["ring_v"][0],
                        fx["blk_k"][0], fx["blk_v"][0], s=s, i=i, b=b, ring_cap=2048, is_causal=False,
                    )
                    self.assertLessEqual(max(abs(got[d] - ref[d]) for d in range(128)), 5e-4)

    def test_causal_vs_bidirectional_block_mode(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        for s, b in ((0, 8), (17, 5), (35, 1), (35, 8)):
            rng = random.Random(600 + s * 13 + b)
            mem, fx = _make_fixture(rng, s=s, b=b, ring_cap=2048, split_k=16, kh_list=(2,), tight_b=True)
            cb = _pack_hmma_cb0(
                fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"],
                0, s, b_imm=b, flags=1,
            )
            st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(2, sk) for sk in range(4)], cb, mem)
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)
            cb_r = _pack_red_cb0(fx["out_f32_va"], 0, 0, fx["sk_va"], 0, s)
            _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, range(8, 12), b, cb_r, mem)
            for qh in range(8, 12):
                for i in range(b):
                    got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + (i * 2048 + qh * 128) * 4, 512))
                    ref = _fp64_swa_full_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][2], fx["ring_v"][2],
                        fx["blk_k"][2], fx["blk_v"][2], s=s, i=i, b=b, ring_cap=2048, is_causal=True,
                    )
                    self.assertLessEqual(max(abs(got[d] - ref[d]) for d in range(128)), 5e-4)


class TestCircularRingWraparoundAndArbitraryCap(unittest.TestCase):
    def test_w2048_ring_wraparound_2060_11319_19600(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        for s, kh, full_reduce in ((2060, 0, True), (11319, 1, False), (19600, 3, False)):
            rng = random.Random(7000 + s)
            lo, _, chunk, _, _ = _split_params(s, 2048, 16)
            wrap_p = (s // 2048) * 2048
            wrap_sk = max(0, min(15, (wrap_p - lo) // chunk))
            scalar_splits = sorted({0, wrap_sk, 15})
            if full_reduce:
                splits = list(range(16))
                slots = set(range(2048))
            else:
                # Split 0 (SWA edge), split crossing 2047->0 wrap, and split 15 (tail)
                splits = scalar_splits
                slots = set()
                for sk in splits:
                    ps = lo + sk * chunk
                    pe = min(s, ps + chunk)
                    slots.update(p & 2047 for p in range(ps, pe))
            mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=2048, split_k=16, kh_list=(kh,), slots_to_fill=slots)
            sk_ref_va = 0x9000000
            mem.map_region(sk_ref_va, fx["sk_bytes"])
            cb_h = _pack_hmma_cb0(fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s)
            cb_s = _pack_scalar_cb0(sk_ref_va, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s)

            st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, sk) for sk in splits], cb_h, mem)
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)

            qh0 = kh * 4
            _run_scalar_ctas(ref_k["k_df2_swa_attn_b8_splitk_sm70"].code, [(qh0, sk) for sk in scalar_splits], cb_s, mem)

            for sk in splits:
                ps = lo + sk * chunk
                pe = min(s, ps + chunk)
                for qh in range(kh * 4, kh * 4 + 4):
                    for i in range(8):
                        og, mg, lg = _read_partial(mem, fx["sk_va"], qh, i, sk, 16)
                        or64, mr64, lr64 = _fp64_swa_split_ref(
                            fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                            fx["blk_k"][kh], fx["blk_v"][kh],
                            s=s, i=i, b=8, ring_cap=2048, p_start=ps, p_end=pe, include_blk=(sk == 0),
                        )
                        self.assertAlmostEqual(mg, mr64, delta=5e-4)
                        self.assertAlmostEqual(lg, lr64, delta=max(5e-3, lr64 * 5e-4))
                        self.assertLessEqual(
                            max(abs(og[d] / lg - or64[d] / lr64) for d in range(128)), 5e-4
                        )
                        if qh == qh0 and sk in scalar_splits:
                            os_, _, ls_ = _read_partial(mem, sk_ref_va, qh, i, sk, 16)
                            self.assertLessEqual(
                                max(abs(og[d] / lg - os_[d] / ls_) for d in range(128)), 5e-4
                            )

            if full_reduce:
                cb_r = _pack_red_cb0(fx["out_f32_va"], 0, 0, fx["sk_va"], 0, s)
                _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, range(kh * 4, kh * 4 + 4), 8, cb_r, mem)
                for qh in range(kh * 4, kh * 4 + 4):
                    for i in range(8):
                        got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + (i * 2048 + qh * 128) * 4, 512))
                        ref = _fp64_swa_full_ref(
                            fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                            fx["blk_k"][kh], fx["blk_v"][kh], s=s, i=i, b=8, ring_cap=2048,
                        )
                        self.assertLessEqual(max(abs(got[d] - ref[d]) for d in range(128)), 5e-4)

    def test_w8192_future_ring_wraparound(self) -> None:
        _, _, hmma_k, _, _, _ = _ARTIFACTS
        rng = random.Random(8192)
        w = 8192
        s = 8210  # lo = 19, wraps 8191 -> 0 inside split 39!
        split_k = 40
        lo, _, chunk, _, _ = _split_params(s, w, split_k)
        # Test split 0 (SWA edge + block) and split 39 (crosses 8191 -> 0 wrap + tail)
        splits = (0, split_k - 1)
        slots = set()
        for sk in splits:
            ps = lo + sk * chunk
            pe = min(s, ps + chunk)
            slots.update(p % w for p in range(ps, pe))
        mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=w, split_k=split_k, kh_list=(1,), slots_to_fill=slots)
        cb = _pack_hmma_cb0(
            fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"],
            0, s, ring_cap=w, split_k=split_k,
        )
        st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(1, sk) for sk in splits], cb, mem)
        self.assertEqual(st.smem_bank_conflicts, 0)
        self.assertEqual(st.smem_max_way, 1)
        for sk in splits:
            ps = lo + sk * chunk
            pe = min(s, ps + chunk)
            for qh in range(4, 8):
                for i in range(8):
                    og, mg, lg = _read_partial(mem, fx["sk_va"], qh, i, sk, split_k)
                    or64, mr64, lr64 = _fp64_swa_split_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][1], fx["ring_v"][1],
                        fx["blk_k"][1], fx["blk_v"][1],
                        s=s, i=i, b=8, ring_cap=w, p_start=ps, p_end=pe, include_blk=(sk == 0),
                    )
                    self.assertAlmostEqual(mg, mr64, delta=5e-4)
                    self.assertLessEqual(max(abs(og[d] / lg - or64[d] / lr64) for d in range(128)), 5e-4)

    def test_non_power_of_two_ring_cap_300_and_19(self) -> None:
        _, _, hmma_k, _, _, _ = _ARTIFACTS
        for w, s, split_k in ((300, 615, 8), (19, 50, 2)):
            rng = random.Random(900 + w)
            mem, fx = _make_fixture(rng, s=s, b=6, ring_cap=w, split_k=split_k, kh_list=(2,))
            cb = _pack_hmma_cb0(
                fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"],
                0, s, b_imm=6, ring_cap=w, split_k=split_k,
            )
            st = _run_hmma_ctas(
                hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code,
                [(2, sk) for sk in range(split_k)],
                cb, mem,
            )
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)
            cb_r = _pack_red_cb0(fx["out_f32_va"], 0, 0, fx["sk_va"], 0, s, ring_cap=w, split_k=split_k)
            _run_red_ctas(hmma_k["k_df2_swa_attn_b8_hmma_red_sm70"].code, range(8, 12), 6, cb_r, mem)
            for qh in range(8, 12):
                for i in range(6):
                    got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + (i * 2048 + qh * 128) * 4, 512))
                    ref = _fp64_swa_full_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][2], fx["ring_v"][2],
                        fx["blk_k"][2], fx["blk_v"][2], s=s, i=i, b=6, ring_cap=w,
                    )
                    self.assertLessEqual(max(abs(got[d] - ref[d]) for d in range(128)), 5e-4)


class TestSplitKInvarianceAndGeneralizedReducer(unittest.TestCase):
    def test_split_k_sum_and_cross_invariance_1_16_20_32_40(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        s = 135
        outputs: dict[int, list[float]] = {}
        for split_k in (1, 16, 20, 32, 40):
            rng = random.Random(4242)
            mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=2048, split_k=split_k, kh_list=(0,))
            cb = _pack_hmma_cb0(
                fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"],
                0, s, split_k=split_k,
            )
            st = _run_hmma_ctas(
                hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code,
                [(0, sk) for sk in range(split_k)],
                cb, mem,
            )
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)

            # Manual exact FP64 log-sum-exp partial sum check
            lo, _, chunk, _, _ = _split_params(s, 2048, split_k)
            active_splits = [0] + [sk for sk in range(1, split_k) if lo + sk * chunk < s]
            for qh in range(4):
                for i in range(8):
                    parts = [_read_partial(mem, fx["sk_va"], qh, i, sk, split_k) for sk in active_splits]
                    m_all = max(p[1] for p in parts)
                    l_all = sum(math.exp(p[1] - m_all) * p[2] for p in parts)
                    o_all = [
                        sum(math.exp(p[1] - m_all) * p[0][d] for p in parts) / l_all
                        for d in range(128)
                    ]
                    ref = _fp64_swa_full_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][0], fx["ring_v"][0],
                        fx["blk_k"][0], fx["blk_v"][0], s=s, i=i, b=8, ring_cap=2048,
                    )
                    self.assertLessEqual(max(abs(o_all[d] - ref[d]) for d in range(128)), 5e-4)

            cb_r = _pack_red_cb0(fx["out_f32_va"], fx["out_qs_va"], fx["out_d_va"], fx["sk_va"], 0, s, split_k=split_k)
            _run_red_ctas(hmma_k["k_df2_swa_attn_b8_hmma_red_sm70"].code, range(4), 8, cb_r, mem)
            flat = []
            for i in range(8):
                flat.extend(struct.unpack("<512f", mem.read_raw(fx["out_f32_va"] + i * 2048 * 4, 2048)))
            outputs[split_k] = flat

            if split_k == 16:
                # Generalized reducer w/ defaults == unmodified stock reducer BYTE-FOR-BYTE!
                o2, qs2, d2 = 0x9000000, 0x9100000, 0x9200000
                mem.map_region(o2, 8 * 2048 * 4)
                mem.map_region(qs2, 8 * 2048)
                mem.map_region(d2, 8 * 64 * 4)
                cb_r_stock = _pack_red_cb0(o2, qs2, d2, fx["sk_va"], 0, s)
                _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, range(4), 8, cb_r_stock, mem)
                for i in range(8):
                    self.assertEqual(
                        mem.read_raw(fx["out_f32_va"] + i * 2048 * 4, 2048),
                        mem.read_raw(o2 + i * 2048 * 4, 2048),
                    )
                    self.assertEqual(
                        mem.read_raw(fx["out_qs_va"] + i * 2048, 512),
                        mem.read_raw(qs2 + i * 2048, 512),
                    )
                    self.assertEqual(
                        mem.read_raw(fx["out_d_va"] + i * 64 * 4, 64),
                        mem.read_raw(d2 + i * 64 * 4, 64),
                    )

        base = outputs[1]
        for sk in (16, 20, 32, 40):
            diff = max(abs(outputs[sk][k] - base[k]) for k in range(len(base)))
            self.assertLessEqual(diff, 1e-4, f"split_k={sk} vs 1 diff={diff:.3e}")


class TestFarKVRetrieveSplice(unittest.TestCase):
    def test_far_kv_bit_identity_and_mixed_tiles(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        rng = random.Random(1904)
        kh = 1
        slots = set(range(0, 260)) | set(range(2020, 2048))
        mem, fx = _make_fixture(
            rng, s=2100, b=8, ring_cap=2048, split_k=16, kh_list=(kh,),
            slots_to_fill=slots, n_far_by_kh=(0, 35, 0, 0),
        )
        sk_b = 0x9000000
        sk_ref = 0x9300000
        mem.map_region(sk_b, fx["sk_bytes"])
        mem.map_region(sk_ref, fx["sk_bytes"])

        def _snap(base: int, sk: int):
            return [
                (
                    mem.read_raw(base + ((qh * 8 + i) * 16 + sk) * 512, 512),
                    mem.read_raw(base + 0x100000 + ((qh * 8 + i) * 16 + sk) * 8, 8),
                )
                for qh in range(4, 8) for i in range(8)
            ]

        # (a1) s = 35 (<= 2048) with n_far = 1 -> BIT-EXACT vs disabled
        _gmem_write(mem, fx["nfar_va"], struct.pack("<4I", 1, 1, 1, 1))
        cb_off = _pack_hmma_cb0(fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 35)
        cb_on = _pack_hmma_cb0(
            sk_b, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 35,
            fk_va=fx["fk_va"], fv_va=fx["fv_va"], nfar_va=fx["nfar_va"],
        )
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 0)], cb_off, mem)
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 0)], cb_on, mem)
        self.assertEqual(_snap(fx["sk_va"], 0), _snap(sk_b, 0))

        # (a2) s = 2100 (> 2048) with n_far == 0 -> BIT-EXACT vs disabled
        _gmem_write(mem, fx["nfar_va"], struct.pack("<4I", 0, 0, 0, 0))
        cb_off2 = _pack_hmma_cb0(fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 2100)
        cb_on2 = _pack_hmma_cb0(
            sk_b, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 2100,
            fk_va=fx["fk_va"], fv_va=fx["fv_va"], nfar_va=fx["nfar_va"],
        )
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 0)], cb_off2, mem)
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 0)], cb_on2, mem)
        self.assertEqual(_snap(fx["sk_va"], 0), _snap(sk_b, 0))

        # (b) Odd n_far = 1 (16 far + 16 ring inside the SAME Bc=32 tile!) + scalar cross-check
        _gmem_write(mem, fx["nfar_va"], struct.pack("<4I", 0, 1, 0, 0))
        st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 0)], cb_on2, mem)
        self.assertEqual(st.smem_bank_conflicts, 0)
        self.assertEqual(st.smem_max_way, 1)
        self.assertNotEqual(_snap(fx["sk_va"], 0), _snap(sk_b, 0))

        cb_sc = _pack_scalar_cb0(
            sk_ref, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 2100,
            fk_va=fx["fk_va"], fv_va=fx["fv_va"], nfar_va=fx["nfar_va"],
        )
        _run_scalar_ctas(ref_k["k_df2_swa_attn_b8_splitk_sm70"].code, [(5, 0)], cb_sc, mem)
        far_lo = 2100 - 2048
        for qh in range(4, 8):
            for i in range(8):
                og, mg, lg = _read_partial(mem, sk_b, qh, i, 0, 16)
                or64, mr64, lr64 = _fp64_swa_split_ref(
                    fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                    fx["blk_k"][kh], fx["blk_v"][kh],
                    s=2100, i=i, b=8, ring_cap=2048, p_start=far_lo, p_end=far_lo + 128,
                    include_blk=True, far_k=fx["far_k"][kh], far_v=fx["far_v"][kh],
                    far_lo=far_lo, p_far_end=far_lo + 16,
                )
                self.assertAlmostEqual(mg, mr64, delta=5e-4)
                self.assertLessEqual(max(abs(og[d] / lg - or64[d] / lr64) for d in range(128)), 5e-4)
                if qh == 5:
                    os_, _, ls_ = _read_partial(mem, sk_ref, qh, i, 0, 16)
                    self.assertLessEqual(max(abs(og[d] / lg - os_[d] / ls_) for d in range(128)), 5e-4)

        # (c) n_far = 35 clamps to 32 (512 far tokens; split 3 covers [384..512))
        _gmem_write(mem, fx["nfar_va"], struct.pack("<4I", 0, 35, 0, 0))
        _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 3)], cb_on2, mem)
        for qh in range(4, 8):
            for i in range(8):
                og, _, lg = _read_partial(mem, sk_b, qh, i, 3, 16)
                or64, _, lr64 = _fp64_swa_split_ref(
                    fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                    fx["blk_k"][kh], fx["blk_v"][kh],
                    s=2100, i=i, b=8, ring_cap=2048, p_start=far_lo + 384, p_end=far_lo + 512,
                    include_blk=False, far_k=fx["far_k"][kh], far_v=fx["far_v"][kh],
                    far_lo=far_lo, p_far_end=far_lo + 512,
                )
                self.assertLessEqual(max(abs(og[d] / lg - or64[d] / lr64) for d in range(128)), 5e-4)

        # (d) Intra-warp mixed far+ring boundary (split_k=20 -> odd chunk=103, n_far=7 -> 112)
        #     sk=1 starts at far_lo+103 -> row 8 is tok=111 (FAR) & row 9 is tok=112 (RING) in warp 0!
        sk20 = 0xA000000
        mem.map_region(sk20, 20 * 0x10000 + 16 * 8 * 20 * 8)
        _gmem_write(mem, fx["nfar_va"], struct.pack("<4I", 0, 7, 0, 0))
        cb_odd = _pack_hmma_cb0(
            sk20, fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, 2100,
            fk_va=fx["fk_va"], fv_va=fx["fv_va"], nfar_va=fx["nfar_va"], split_k=20,
        )
        st_odd = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(kh, 1)], cb_odd, mem)
        self.assertEqual(st_odd.smem_bank_conflicts, 0)
        self.assertEqual(st_odd.smem_max_way, 1)
        for qh in range(4, 8):
            for i in range(8):
                og, _, lg = _read_partial(mem, sk20, qh, i, 1, 20)
                or64, _, lr64 = _fp64_swa_split_ref(
                    fx["q_blk"][i][qh], fx["ring_k"][kh], fx["ring_v"][kh],
                    fx["blk_k"][kh], fx["blk_v"][kh],
                    s=2100, i=i, b=8, ring_cap=2048, p_start=far_lo + 103, p_end=far_lo + 206,
                    include_blk=False, far_k=fx["far_k"][kh], far_v=fx["far_v"][kh],
                    far_lo=far_lo, p_far_end=far_lo + 112,
                )
                self.assertLessEqual(max(abs(og[d] / lg - or64[d] / lr64) for d in range(128)), 5e-4)


class TestExtremeLogitsAndEdgeCases(unittest.TestCase):
    def test_extreme_logits_and_zero_q_k_v_guards(self) -> None:
        _, _, hmma_k, ref_k, _, _ = _ARTIFACTS
        for mode, seed in (("extreme", 9001), ("zero_q", 9002), ("zero_k", 9003), ("zero_kv", 9004)):
            rng = random.Random(seed)
            s = 40
            mem, fx = _make_fixture(rng, s=s, b=8, ring_cap=2048, split_k=16, kh_list=(0,), mode=mode)
            cb = _pack_hmma_cb0(fx["sk_va"], fx["q_va"], fx["rk_va"], fx["rv_va"], fx["bk_va"], fx["bv_va"], 0, s)
            st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(0, 0), (0, 1), (0, 2)], cb, mem)
            self.assertEqual(st.smem_bank_conflicts, 0)
            self.assertEqual(st.smem_max_way, 1)
            cb_r = _pack_red_cb0(fx["out_f32_va"], fx["out_qs_va"], fx["out_d_va"], fx["sk_va"], 0, s)
            _run_red_ctas(ref_k["k_df2_swa_attn_b8_splitk_red_sm70"].code, range(4), 8, cb_r, mem)
            tol_raw = 5e-3 if mode == "extreme" else 5e-4
            for qh in range(4):
                for i in range(8):
                    got = struct.unpack("<128f", mem.read_raw(fx["out_f32_va"] + (i * 2048 + qh * 128) * 4, 512))
                    ref = _fp64_swa_full_ref(
                        fx["q_blk"][i][qh], fx["ring_k"][0], fx["ring_v"][0],
                        fx["blk_k"][0], fx["blk_v"][0], s=s, i=i, b=8, ring_cap=2048,
                    )
                    for d in range(128):
                        self.assertTrue(math.isfinite(got[d]), f"mode={mode} non-finite output")
                        self.assertAlmostEqual(got[d], ref[d], delta=tol_raw)
                    if mode == "extreme":
                        # Against FP16-quantized scaled Q (exact HMMA A-operand), error stays <= 5e-4!
                        q_f16 = [_f16_to_f32(_f16_bits(_f32(x * _f32(INV_SQRT128)))) / INV_SQRT128 for x in fx["q_blk"][i][qh]]
                        ref_q16 = _fp64_swa_full_ref(
                            q_f16, fx["ring_k"][0], fx["ring_v"][0],
                            fx["blk_k"][0], fx["blk_v"][0], s=s, i=i, b=8, ring_cap=2048,
                        )
                        self.assertLessEqual(max(abs(got[d] - ref_q16[d]) for d in range(128)), 5e-4)
                    if mode == "zero_kv":
                        elem0 = i * 2048 + qh * 128
                        self.assertEqual(mem.read_raw(fx["out_qs_va"] + elem0, 128), b"\x00" * 128)
                        self.assertEqual(mem.read_raw(fx["out_d_va"] + (elem0 // 32) * 4, 16), b"\x00" * 16)

    def test_vote_any_o_rescale_skip_executes_fewer_instructions(self) -> None:
        _, _, hmma_k, _, _, _ = _ARTIFACTS
        hd = 128
        s = 64  # split_k=1 -> 2 full Bc=32 context tiles (+ 1 block tile)

        def _run_with_spike(spike_pos: int) -> tuple[int, emu_sm70.GlobalMemory, int]:
            mem = emu_sm70.GlobalMemory()
            sk_va, q_va, rk_va, rv_va, bk_va, bv_va = (
                0x100000, 0x200000, 0x300000, 0x500000, 0x700000, 0x710000
            )
            mem.map_region(sk_va, 0x10000 + 16 * 8 * 8)
            q_one = struct.pack(f"<{8 * 16 * hd}f", *([1.0] * (8 * 16 * hd)))
            mem.map_region(q_va, q_one, readonly=True)
            rk = bytearray(64 * 4 * hd * 2)
            rv = bytearray(64 * 4 * hd * 2)
            for p in range(64):
                kv = _f16_bits(4.0 if p == spike_pos else 0.0)
                vv = _f16_bits(2.0 if p == spike_pos else -1.0)
                struct.pack_into("<128H", rk, (p * 4) * 256, *([kv] * hd))
                struct.pack_into("<128H", rv, (p * 4) * 256, *([vv] * hd))
            mem.map_region(rk_va, bytes(rk), readonly=True)
            mem.map_region(rv_va, bytes(rv), readonly=True)
            mem.map_region(bk_va, b"\x00" * (8 * 4 * hd * 2), readonly=True)
            mem.map_region(bv_va, struct.pack("<128H", *([_f16_bits(-1.0)] * hd)) * (8 * 4), readonly=True)
            cb = _pack_hmma_cb0(sk_va, q_va, rk_va, rv_va, bk_va, bv_va, 0, s, ring_cap=64, split_k=1)
            st = _run_hmma_ctas(hmma_k["k_df2_swa_attn_b8_hmma_sm70"].code, [(0, 0)], cb, mem)
            self.assertEqual(st.smem_bank_conflicts, 0)
            return st.instructions_executed, mem, sk_va

        # Spike on tile 0 (pos=10, inside SWA window [1..63] for all i=0..7)
        # -> tile 1 has m_new == m_old -> VOTE.ANY skips 2x (6 + 16) rescale ops/warp!
        insn_early, mem_e, sk_e = _run_with_spike(10)
        # Spike on tile 1 (pos=40) -> tile 1 increases max -> executes full O-rescale path
        insn_late, mem_l, sk_l = _run_with_spike(40)
        self.assertLess(insn_early, insn_late)
        # Both outputs must match the exact same sharp spike value ~2.0!
        oe, _, le = _read_partial(mem_e, sk_e, 0, 0, 0, 1)
        ol, _, ll = _read_partial(mem_l, sk_l, 0, 0, 0, 1)
        self.assertAlmostEqual(oe[0] / le, 2.0, delta=1e-4)
        self.assertAlmostEqual(ol[0] / ll, 2.0, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
