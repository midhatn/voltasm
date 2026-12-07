#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline static-auditor & emu_sm70 verification suite for k_fa_verify_hmma_fp4_nope_sm70.

Zero third-party dependencies (pure Python stdlib + nasm/objcopy/nm or WSL equivalents
+ voltasm toolchain). Verifies without touching live GPUs:
  1. Standalone, wrapped, and full-engine-co-included `nasm -Werror` assembly
     (byte-identical `.rodata`, zero macro/symbol collisions).
  2. All 4 static SM70 auditors with 0 errors, 0 warnings, 0 notes:
     - toolchain/sass.py verify --arch SM70
     - toolchain/hazards.py
     - toolchain/audit_sass_sm70.py --disasm builtin
     - toolchain/check_raw_sm70.py --disasm builtin
  3. Resource invariants: MaxR <= R92 (regs=96), SMEM=0xFA00 <= 0xFC00 <= 64 KiB
     (uniform 0x11 carveout), inner KV loop < 768 slots (12 KiB L0I$, Law 5),
     0 SHFL inside KV unpack / QK^T, 0 SMEM bank conflicts (max_way == 1).
  4. Exhaustive bit-exact tables: all 16 E2M1 nibble codes & 256 packed bytes,
     all 65,536 binary16 scale clamp patterns (<= 10912.0h, NaN -> +0), and
     all 256 signed int8 values [-128..+127].
  5. Full batch sweep B=1..8 (+ B=0 early exit, B>8 clamp, dynamic state_va,
     split_k=0 -> 32) with exact tight-bounds GlobalMemory & OOB canary checks.
  6. Boundary sequence lengths L=1, 17, 31, 32, 33 (incl. 2-tile SW pipeline).
  7. Long-context L=640, 4097, 65536, 262143, 524287 (512K mode!) including
     >4 GiB VA wrap across all 6 KV buffers, q_f32_va, and sk_buf_va (both
     1-tile and 2-tile pointer advances).
  8. Numerical edge cases: live emu_sm70 all-16 E2M1 nibbles & all-256 s8 codes,
     amax=0, tiny subnormal FP16 scales (non-FTZ HMUL2), clamped/Inf/NaN binary16
     scales (10912.0h exact threshold), huge/NaN FP32 K_rope_sc, extreme logits
     (+300/-inf & all -inf split), and VOTE.ANY O-rescale skip count verification.
  9. Live drop-in split-K merge via k_flash_decode_q8_0_64_red_sm70 (ungated &
     gated, both uncentered and --kv-v-center mu != 0).
 10. Direct end-to-end cross-check against k_pr7_flash_decode_q8rope_fp4nope_sm70
     (with identical cbuf0 payload!) + k_pr7_kv_pack_fp4_nope_sm70 + FP64 ref.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
KERNELS_DIR = REPO_ROOT / "engine" / "kernels"
KERNEL_ASM = KERNELS_DIR / "kernels_fa_verify_hmma_fp4_sm70.asm"

if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70 as emu  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402
import sass  # noqa: E402

KERNEL_NAME = "k_fa_verify_hmma_fp4_nope_sm70"
FAVFP4_SMEM_BYTES = 0xFA00
FAVFP4_BLOCK = (384, 1, 1)
FAVFP4_MAX_REG_ALLOWED = 92  # regs=96 minus >=3 Volta ITS reserved regs
FAVFP4_L0I_MAX_SLOTS = 768   # Law 5: 12 KiB L0I$ cliff

N_QH = 12
N_KH = 2
GQA = 6
HD = 256
ATTN_SCALE = 1.0 / math.sqrt(HD)
CANARY_U32 = 0xDEADBEEF
CANARY_WORD = struct.pack("<I", CANARY_U32)

F16_SC_MAX_BITS = 0x7154  # +10912.0h (6 * 10912 = 65472 <= 65504)
F16_INF_BITS = 0x7C00

E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(u: int) -> float:
    return emu.u16_to_f32(u & 0xFFFF)


def _clamp_f16_scale_bits(bits: int) -> int:
    mag = bits & 0x7FFF
    sgn = bits & 0x8000
    if mag > F16_INF_BITS:
        return 0
    if mag > F16_SC_MAX_BITS:
        mag = F16_SC_MAX_BITS
    return sgn | mag


def _quant_e2m1_nibble(x: float, inv_scale: float) -> int:
    scaled = abs(float(x) * float(inv_scale))
    mag = 0
    if scaled > 0.25:
        mag += 1
    if scaled >= 0.75:
        mag += 1
    if scaled > 1.25:
        mag += 1
    if scaled >= 1.75:
        mag += 1
    if scaled > 2.5:
        mag += 1
    if scaled >= 3.5:
        mag += 1
    if scaled > 5.0:
        mag += 1
    if mag == 0:
        return 0
    return (8 if math.copysign(1.0, float(x)) < 0.0 else 0) | mag


def _swar_unpack_u32_fp4(q_u32: int, sc_u16: int) -> list[int]:
    sc_clamped = _clamp_f16_scale_bits(sc_u16)
    sc_f = _f16_to_f32(sc_clamped)
    b_lo = (((q_u32 << 4) & 0x80808080) | ((q_u32 << 1) & 0x0E0E0E0E)) & 0xFFFFFFFF
    b_hi = ((q_u32 & 0x80808080) | ((q_u32 >> 3) & 0x0E0E0E0E)) & 0xFFFFFFFF
    out: list[int] = []
    for i in range(4):
        lo_h = ((b_lo >> (i * 8)) & 0xFF) << 8
        hi_h = ((b_hi >> (i * 8)) & 0xFF) << 8
        lo_e = _f16_bits(_f16_to_f32(lo_h) * 16384.0)
        hi_e = _f16_bits(_f16_to_f32(hi_h) * 16384.0)
        out.append(_f16_bits(_f16_to_f32(lo_e) * sc_f))
        out.append(_f16_bits(_f16_to_f32(hi_e) * sc_f))
    return out


def _pr7_unpack_byte_fp4(byte_val: int, sc_u16: int) -> tuple[int, int]:
    sc_f = _f16_to_f32(sc_u16)
    lo_raw = ((byte_val & 0x08) << 12) | ((byte_val & 0x07) << 9)
    hi_raw = ((byte_val & 0x80) << 8) | ((byte_val & 0x70) << 5)
    lo_e = _f16_bits(_f16_to_f32(lo_raw) * 16384.0)
    hi_e = _f16_bits(_f16_to_f32(hi_raw) * 16384.0)
    return (
        _f16_bits(_f16_to_f32(lo_e) * sc_f),
        _f16_bits(_f16_to_f32(hi_e) * sc_f),
    )


def _use_wsl() -> bool:
    return (
        sys.platform == "win32"
        and shutil.which("nasm") is None
        and shutil.which("wsl") is not None
    )


def _tool_path(p: Path, via_wsl: bool) -> str:
    if not via_wsl:
        return str(p)
    posix_win = str(p.resolve()).replace("\\", "/")
    out = subprocess.check_output(["wsl", "wslpath", "-a", posix_win], text=True)
    return out.strip()


def _run_binutil(args: list[str], via_wsl: bool) -> str:
    cmd = (["wsl"] + args) if via_wsl else args
    return subprocess.check_output(cmd, text=True)


def _assemble_and_extract(
    asm_src: Path, out_obj: Path, out_bin: Path, via_wsl: bool
) -> tuple[bytes, dict[str, int]]:
    inc = _tool_path(KERNELS_DIR, via_wsl) + "/"
    obj_s = _tool_path(out_obj, via_wsl)
    src_s = _tool_path(asm_src, via_wsl)
    bin_s = _tool_path(out_bin, via_wsl)
    _run_binutil(["nasm", "-Werror", "-f", "elf64", "-I", inc, "-o", obj_s, src_s], via_wsl)
    _run_binutil(["objcopy", "-O", "binary", "-j", ".rodata", obj_s, bin_s], via_wsl)
    nm_out = _run_binutil(["nm", "-n", obj_s], via_wsl)
    syms: dict[str, int] = {}
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    return out_bin.read_bytes(), syms


def _chunk_size(start_pos: int, batch: int, split_k: int) -> int:
    sk = 32 if split_k == 0 else split_k
    max_end = start_pos + batch
    return max(16, (max_end + sk - 1) // sk)


def _make_cbuf(
    sk_va: int,
    q_va: int,
    kr_q8_va: int,
    kr_sc_va: int,
    kn_fp4_va: int,
    kn_sc_va: int,
    v_fp4_va: int,
    v_sc_va: int,
    state_va: int,
    split_k: int,
    start_pos: int,
    batch: int,
) -> emu.ConstantMemory:
    """Exact drop-in cbuf0 matching fill_kv_fp4_ptrs @ 0x170 & k_pr7_flash_decode_q8rope_fp4nope_sm70."""
    cb = emu.ConstantMemory()
    payload = struct.pack(
        "<QQQQQQQQQIII",
        sk_va,
        q_va,
        kr_q8_va,
        kr_sc_va,
        kn_fp4_va,
        kn_sc_va,
        v_fp4_va,
        v_sc_va,
        state_va,
        split_k,
        start_pos,
        batch,
    )
    cb.set_bank(0, bytes(0x160) + payload + bytes(0x1000 - 0x160 - len(payload)))
    return cb


def _gen_fp4_nope_kv_slice(
    rng: random.Random,
    n_tok: int,
    *,
    lo: float = -1.5,
    hi: float = 1.5,
    scale_mul: float = 1.0,
):
    """Generate asymmetric FP4-NoPE KV buffers + exact dequantized FP64 K/V tables."""
    kr_q8 = bytearray()
    kr_sc: list[float] = []
    kn_fp4 = bytearray()
    kn_sc: list[int] = []
    v_fp4 = bytearray()
    v_sc: list[int] = []
    kdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    vdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]

    for p in range(n_tok):
        for kh in range(N_KH):
            # K RoPE dims [0..63]: Q8_0_64 (f32 scale)
            kv0 = [rng.uniform(lo, hi) for _ in range(64)]
            ks0 = _f32((max(abs(x) for x in kv0) / 127.0) * scale_mul)
            kr_sc.append(ks0)
            ik0 = 0.0 if ks0 == 0.0 else (scale_mul / ks0)
            for d in range(64):
                qk = max(-127, min(127, int(round(kv0[d] * ik0))))
                kr_q8.append(qk & 0xFF)
                kdeq[p][kh][d] = float(qk) * float(ks0)

            # K NoPE dims [64..255]: 6 groups of 32 FP4-E2M1 (f16 scale)
            for g in range(6):
                seg = [rng.uniform(lo, hi) for _ in range(32)]
                amax = max(abs(x) for x in seg)
                sc_u16 = _f16_bits((amax / 6.0) * scale_mul)
                sc_eff = _f16_to_f32(_clamp_f16_scale_bits(sc_u16))
                kn_sc.append(sc_u16)
                inv = 0.0 if amax == 0.0 else (6.0 / amax)
                for i in range(0, 32, 2):
                    n0 = _quant_e2m1_nibble(seg[i], inv)
                    n1 = _quant_e2m1_nibble(seg[i + 1], inv)
                    kn_fp4.append((n0 & 0xF) | ((n1 & 0xF) << 4))
                    d_base = 64 + g * 32 + i
                    kdeq[p][kh][d_base] = _f16_to_f32(_f16_bits(E2M1_TABLE[n0] * sc_eff))
                    kdeq[p][kh][d_base + 1] = _f16_to_f32(_f16_bits(E2M1_TABLE[n1] * sc_eff))

            # V dims [0..255]: 8 groups of 32 FP4-E2M1 (f16 scale)
            for g in range(8):
                seg = [rng.uniform(lo, hi) for _ in range(32)]
                amax = max(abs(x) for x in seg)
                sc_u16 = _f16_bits((amax / 6.0) * scale_mul)
                sc_eff = _f16_to_f32(_clamp_f16_scale_bits(sc_u16))
                v_sc.append(sc_u16)
                inv = 0.0 if amax == 0.0 else (6.0 / amax)
                for i in range(0, 32, 2):
                    n0 = _quant_e2m1_nibble(seg[i], inv)
                    n1 = _quant_e2m1_nibble(seg[i + 1], inv)
                    v_fp4.append((n0 & 0xF) | ((n1 & 0xF) << 4))
                    d_base = g * 32 + i
                    vdeq[p][kh][d_base] = _f16_to_f32(_f16_bits(E2M1_TABLE[n0] * sc_eff))
                    vdeq[p][kh][d_base + 1] = _f16_to_f32(_f16_bits(E2M1_TABLE[n1] * sc_eff))

    return (
        bytes(kr_q8),
        struct.pack(f"<{len(kr_sc)}f", *kr_sc),
        bytes(kn_fp4),
        struct.pack(f"<{len(kn_sc)}H", *kn_sc),
        bytes(v_fp4),
        struct.pack(f"<{len(v_sc)}H", *v_sc),
        kdeq,
        vdeq,
    )


def _dequant_fp4_nope_buffers(
    kr_q8: bytes,
    kr_sc_b: bytes,
    kn_fp4: bytes,
    kn_sc_b: bytes,
    v_fp4: bytes,
    v_sc_b: bytes,
    n_tok: int,
):
    """Dequantize packed FP4-NoPE KV buffers to exact FP64 K/V tables (matching HW)."""
    kr_sc = struct.unpack(f"<{n_tok * N_KH}f", kr_sc_b)
    kn_sc = struct.unpack(f"<{n_tok * N_KH * 6}H", kn_sc_b)
    v_sc = struct.unpack(f"<{n_tok * N_KH * 8}H", v_sc_b)
    kdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    vdeq = [[[0.0] * HD for _ in range(N_KH)] for _ in range(n_tok)]
    for p in range(n_tok):
        for kh in range(N_KH):
            ks0 = kr_sc[p * 2 + kh]
            if math.isnan(ks0):
                ks0 = 0.0
            for d in range(64):
                b = kr_q8[p * 128 + kh * 64 + d]
                sb = b - 256 if b >= 128 else b
                kdeq[p][kh][d] = float(sb) * float(ks0)
            for g in range(6):
                sc_eff = _f16_to_f32(_clamp_f16_scale_bits(kn_sc[(p * 2 + kh) * 6 + g]))
                for i in range(16):
                    bv = kn_fp4[p * 192 + kh * 96 + g * 16 + i]
                    n0, n1 = bv & 0xF, (bv >> 4) & 0xF
                    d_base = 64 + g * 32 + i * 2
                    kdeq[p][kh][d_base] = _f16_to_f32(_f16_bits(E2M1_TABLE[n0] * sc_eff))
                    kdeq[p][kh][d_base + 1] = _f16_to_f32(_f16_bits(E2M1_TABLE[n1] * sc_eff))
            for g in range(8):
                sc_eff = _f16_to_f32(_clamp_f16_scale_bits(v_sc[(p * 2 + kh) * 8 + g]))
                for i in range(16):
                    bv = v_fp4[p * 256 + kh * 128 + g * 16 + i]
                    n0, n1 = bv & 0xF, (bv >> 4) & 0xF
                    d_base = g * 32 + i * 2
                    vdeq[p][kh][d_base] = _f16_to_f32(_f16_bits(E2M1_TABLE[n0] * sc_eff))
                    vdeq[p][kh][d_base + 1] = _f16_to_f32(_f16_bits(E2M1_TABLE[n1] * sc_eff))
    return kdeq, vdeq


def _fp64_attn_slice(
    q_row: list[float],
    kdeq: list,
    vdeq: list,
    kh: int,
    p_lo: int,
    p_hi: int,
) -> tuple[list[float], float, float]:
    scores = [
        sum(float(q_row[d]) * float(kdeq[p][kh][d]) for d in range(HD)) * ATTN_SCALE
        for p in range(p_lo, p_hi)
    ]
    m_val = max(scores)
    if math.isinf(m_val) and m_val < 0:
        return [0.0] * HD, float("-inf"), 0.0
    ws = [0.0 if (math.isinf(s) and s < 0) else math.exp(s - m_val) for s in scores]
    l_val = sum(ws)
    o_val = [
        sum(ws[i] * float(vdeq[p_lo + i][kh][d]) for i in range(p_hi - p_lo))
        for d in range(HD)
    ]
    return o_val, m_val, l_val


def _merge_splits_fp64(parts: list[tuple[list[float], float, float]]) -> list[float]:
    m_all = max(m for _, m, _ in parts)
    l_all = 0.0
    acc = [0.0] * HD
    for o_p, m_p, l_p in parts:
        if l_p <= 0.0:
            continue
        w = math.exp(m_p - m_all)
        l_all += l_p * w
        for d in range(HD):
            acc[d] += o_p[d] * w
    return [x / l_all for x in acc]


def _read_slot(mem: emu.GlobalMemory, sk_va: int, sk: int, t: int, qh: int, sp: int):
    slot = (t * N_QH + qh) * sk + sp
    o_p = list(struct.unpack("<256f", mem.read_raw(sk_va + slot * 1024, 1024)))
    m_p, l_p = struct.unpack("<2f", mem.read_raw(sk_va + sk * 98304 + slot * 8, 8))
    return o_p, m_p, l_p


def _slice_sym(raw: bytes, syms: dict[str, int], name: str) -> bytes:
    ks = sorted(
        (addr, s) for s, addr in syms.items() if s.startswith("k_") and "." not in s
    )
    for idx, (addr, s) in enumerate(ks):
        if s == name:
            end = ks[idx + 1][0] if idx + 1 < len(ks) else len(raw)
            return raw[addr:end]
    raise KeyError(name)


class TestFaVerifyHmmaFp4Sm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.via_wsl = _use_wsl()
        if not cls.via_wsl and shutil.which("nasm") is None:
            raise unittest.SkipTest("nasm (native or WSL) not available")
        cls._td = tempfile.TemporaryDirectory(prefix="fav_hmma_fp4_")
        try:
            td = Path(cls._td.name)

            # 1. Wrapped build (%include sass_sm70.inc + kernel module)
            wrap_asm = td / "wrap_favfp4.asm"
            wrap_asm.write_text(
                "bits 64\n"
                "default rel\n"
                '%include "sass_sm70.inc"\n'
                "section .rodata\n"
                "align 256\n"
                "global sass_kernels_start, sass_kernels_end\n"
                "sass_kernels_start:\n"
                '%include "kernels_fa_verify_hmma_fp4_sm70.asm"\n'
                "sass_kernels_end:\n",
                encoding="utf-8",
                newline="\n",
            )
            cls.wrap_obj = td / "wrap_favfp4.o"
            cls.wrap_bin = td / "wrap_favfp4.bin"
            cls.fav_raw, cls.fav_syms = _assemble_and_extract(
                wrap_asm, cls.wrap_obj, cls.wrap_bin, cls.via_wsl
            )

            # 2. Standalone build
            cls.standalone_obj = td / "standalone_favfp4.o"
            cls.standalone_bin = td / "standalone_favfp4.bin"
            cls.standalone_raw, _ = _assemble_and_extract(
                KERNEL_ASM, cls.standalone_obj, cls.standalone_bin, cls.via_wsl
            )

            # 3. Full kernels_all_q38.asm + our new module co-inclusion check (0 collisions!)
            all_src = (KERNELS_DIR / "kernels_all_q38.asm").read_text(encoding="utf-8")
            co_asm = td / "co_all_favfp4.asm"
            if "kernels_fa_verify_hmma_fp4_sm70.asm" not in all_src:
                all_src = all_src.replace(
                    "S_PAD_256\nsass_kernels_end:",
                    '%include "kernels_fa_verify_hmma_fp4_sm70.asm"\nS_PAD_256\nsass_kernels_end:',
                )
            co_asm.write_text(all_src, encoding="utf-8", newline="\n")
            co_obj = td / "co_all.o"
            co_bin = td / "co_all.bin"
            cls.co_raw, cls.co_syms = _assemble_and_extract(
                co_asm, co_obj, co_bin, cls.via_wsl
            )
        except Exception:
            cls._td.cleanup()
            raise

        cls.red_raw = _slice_sym(cls.co_raw, cls.co_syms, "k_flash_decode_q8_0_64_red_sm70")
        cls.pack_raw = _slice_sym(cls.co_raw, cls.co_syms, "k_pr7_kv_pack_fp4_nope_sm70")
        cls.pr7_fd_raw = _slice_sym(
            cls.co_raw, cls.co_syms, "k_pr7_flash_decode_q8rope_fp4nope_sm70"
        )
        cls.co_fav_raw = _slice_sym(cls.co_raw, cls.co_syms, KERNEL_NAME)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _run_fav_grid(
        self,
        mem: emu.GlobalMemory,
        cb: emu.ConstantMemory,
        split_k: int,
        *,
        max_steps: int = 1200000,
    ) -> emu.EmuStats:
        em = emu.Sm70Emulator(
            self.fav_raw,
            gmem=mem,
            cbuf=cb,
            smem_size=FAVFP4_SMEM_BYTES,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        return em.run_grid((N_KH, split_k, 1), FAVFP4_BLOCK)

    def _run_fav_cta(
        self,
        mem: emu.GlobalMemory,
        cb: emu.ConstantMemory,
        kh: int,
        split_id: int,
        *,
        max_steps: int = 1200000,
    ) -> emu.EmuStats:
        em = emu.Sm70Emulator(
            self.fav_raw,
            gmem=mem,
            cbuf=cb,
            smem_size=FAVFP4_SMEM_BYTES,
            check_scoreboard=True,
            max_steps=max_steps,
        )
        _, st = em.run_cta(FAVFP4_BLOCK, (kh, split_id, 0))
        return st

    # ------------------------------------------------------------------
    # 1. All 4 Static Auditors + L0I$ / Reg / SMEM / Zero-SHFL Invariants
    # ------------------------------------------------------------------
    def test_01_static_auditors_and_hardware_laws(self) -> None:
        self.assertEqual(
            self.fav_raw, self.standalone_raw, "Wrapped vs standalone .rodata mismatch"
        )
        self.assertEqual(
            self.fav_raw, self.co_fav_raw, "Wrapped vs kernels_all_q38 co-included slice mismatch"
        )
        self.assertEqual(len(self.fav_raw) % 256, 0, "Kernel not 256B-aligned")
        self.assertLessEqual(FAVFP4_SMEM_BYTES, 0xFC00, "SMEM exceeds 0xFC00 budget")
        self.assertLessEqual(FAVFP4_SMEM_BYTES, 65536, "SMEM exceeds 0x11 64 KiB carveout")

        # Auditor 1: sass.py verify --arch SM70
        img = images.read_image(self.wrap_bin)
        ev = sass.verify(img, "SM70")
        self.assertEqual(ev["roundtrip_bytes"], len(self.fav_raw))
        self.assertEqual(ev["findings"], [], f"sass.py findings: {ev['findings']}")

        # Auditor 2: hazards.py (0 errors, 0 warnings, 0 notes)
        insns = list(codec.instructions(self.fav_raw, 0, "SM70"))
        fs = hazards.audit(insns)
        self.assertEqual(fs, [], f"hazards.py findings: {fs}")

        # Auditor 3: audit_sass_sm70.py --disasm builtin
        entries = [(0, KERNEL_NAME)]
        n_k, n_slots, n_bytes, backend = audit_sass_sm70.audit_blob(
            self.fav_raw, entries, disasm_mode="builtin"
        )
        self.assertEqual(
            (n_k, n_slots, n_bytes, backend),
            (1, len(insns), len(self.fav_raw), "builtin"),
        )

        # Auditor 4: check_raw_sm70.py --disasm builtin
        dis = check_raw_sm70.disassemble_chunk(self.fav_raw, "builtin", name=KERNEL_NAME)
        raw_errs, war_errs = check_raw_sm70.analyze_kernel(self.fav_raw, dis)
        self.assertEqual(raw_errs, set(), f"check_raw_sm70 RAW errors: {raw_errs}")
        self.assertEqual(war_errs, set(), f"check_raw_sm70 WAR errors: {war_errs}")

        # Resource checks: MaxR <= R92 (regs=96), L0I$ inner loop < 768 slots
        max_r = max(
            v for ins in insns for k, v in ins.values.items() if k in "DABC" and v != 255
        )
        self.assertLessEqual(
            max_r, FAVFP4_MAX_REG_ALLOWED, f"MaxR=R{max_r} exceeds R{FAVFP4_MAX_REG_ALLOWED}"
        )

        loop_start = self.fav_syms[f"{KERNEL_NAME}.favfp4_tilelp"]
        loop_end = self.fav_syms[f"{KERNEL_NAME}.favfp4_ep"]
        loop_slots = (loop_end - loop_start) // 16
        self.assertLess(
            loop_slots,
            FAVFP4_L0I_MAX_SLOTS,
            f"Inner loop {loop_slots} >= 768 L0I$ slots",
        )

        # Zero SHFL inside KV unpack and QK^T
        kv_ready = self.fav_syms[f"{KERNEL_NAME}.favfp4_kv_ready"]
        upk_shfl = [
            ins
            for ins in insns
            if loop_start <= ins.pc < kv_ready and ins.form.name.startswith("SHFL")
        ]
        self.assertEqual(upk_shfl, [], f"Forbidden SHFL inside KV unpack: {upk_shfl}")

        g0_lp = self.fav_syms[f"{KERNEL_NAME}.favfp4_g0_lp"]
        g1_lp = self.fav_syms[f"{KERNEL_NAME}.favfp4_g1_lp"]
        qk_shfl = [
            ins
            for ins in insns
            if kv_ready <= ins.pc < g1_lp + 0x200 and ins.form.name.startswith("SHFL")
        ]
        self.assertEqual(qk_shfl, [], f"Forbidden SHFL inside QK^T: {qk_shfl}")
        self.assertGreater(g1_lp, g0_lp)

        # CLI smoke check for sass.py
        cli_out = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(TOOLCHAIN_DIR / "sass.py"),
                "verify",
                "--arch",
                "SM70",
                str(self.wrap_bin),
            ],
            text=True,
        )
        self.assertIn("'errors': 0, 'warnings': 0, 'notes': 0", cli_out)
        print(
            f"[STATIC] total_slots={len(insns)} ({len(self.fav_raw)} B), "
            f"inner_loop_slots={loop_slots} ({loop_slots * 16} B < 12288 B), "
            f"MaxR=R{max_r} (regs=96), SMEM={FAVFP4_SMEM_BYTES:#x}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Exhaustive SWAR E2M1 + Binary16 Scale Clamp + Q8_0_64 Reference Tables
    # ------------------------------------------------------------------
    def test_02_exhaustive_codec_tables(self) -> None:
        # All 256 packed FP4 bytes cross-checked against PR7_UNPACK_FP4_BYTE_H2
        test_scales = [
            0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7154, 0xF154
        ]
        for sc in test_scales:
            for b0 in range(0, 256, 4):
                q_u32 = b0 | ((b0 + 1) << 8) | ((b0 + 2) << 16) | ((b0 + 3) << 24)
                got = _swar_unpack_u32_fp4(q_u32, sc)
                for i in range(4):
                    e0, e1 = _pr7_unpack_byte_fp4(b0 + i, sc)
                    self.assertEqual(got[2 * i], e0)
                    self.assertEqual(got[2 * i + 1], e1)

        # Exhaustive 65,536 binary16 scale clamp patterns
        for u in range(65536):
            c = _clamp_f16_scale_bits(u)
            mag = u & 0x7FFF
            sgn = u & 0x8000
            if mag > F16_INF_BITS:
                self.assertEqual(c, 0)
            elif mag > F16_SC_MAX_BITS:
                self.assertEqual(c, sgn | F16_SC_MAX_BITS)
            else:
                self.assertEqual(c, u)
            cf = _f16_to_f32(c)
            self.assertTrue(math.isfinite(cf))
            self.assertLessEqual(abs(cf) * 6.0, 65504.0)

        # Exhaustive 256 signed int8 values [-128..+127] -> exact q_s8/128.0
        for q in range(-128, 128):
            u = (q & 0xFF) ^ 0x80
            h_raw = 0x4800 | u
            val = _f16_to_f32(h_raw) - 9.0
            self.assertEqual(val, q / 128.0)

    # ------------------------------------------------------------------
    # 3. Full Batch Sweep B=1..8 + B=0 early exit + B>8 clamp + state_va + sk=0
    # ------------------------------------------------------------------
    def test_03_batch_sweep_b1_to_b8_and_controls(self) -> None:
        rng = random.Random(101)
        worst_err = 0.0
        for batch in range(1, 9):
            ctx_len = 20 + batch
            start_pos = ctx_len - batch
            split_k = 2
            chunk = _chunk_size(start_pos, batch, split_k)

            q_f32 = [
                [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc, kdeq, vdeq = _gen_fp4_nope_kv_slice(
                rng, ctx_len
            )

            mem = emu.GlobalMemory()
            sk_va = 0x100000
            sk_bytes = split_k * 98304 + split_k * 96 * 8
            guard = 256
            mem.map_region(sk_va - guard, CANARY_WORD * ((sk_bytes + 2 * guard) // 4))
            q_va = 0x400000
            kr_q8_va, kr_sc_va = 0x500000, 0x580000
            kn_fp4_va, kn_sc_va = 0x600000, 0x680000
            v_fp4_va, v_sc_va = 0x700000, 0x780000
            q_flat = [x for row in q_f32 for h in row for x in h]
            # Exact tight byte mappings (0 padding -> traps any 1-byte OOB LDG!)
            mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
            mem.map_region(kr_q8_va, kr_q8, readonly=True)
            mem.map_region(kr_sc_va, kr_sc, readonly=True)
            mem.map_region(kn_fp4_va, kn_fp4, readonly=True)
            mem.map_region(kn_sc_va, kn_sc, readonly=True)
            mem.map_region(v_fp4_va, v_fp4, readonly=True)
            mem.map_region(v_sc_va, v_sc, readonly=True)

            if batch % 2 == 0:
                st_va = 0x900000
                mem.map_region(
                    st_va, struct.pack("<5I", start_pos, 0, 0, 0, batch), readonly=True
                )
                cb = _make_cbuf(
                    sk_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va,
                    v_fp4_va, v_sc_va, st_va, split_k, 99999, 99,
                )
            else:
                cb = _make_cbuf(
                    sk_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va,
                    v_fp4_va, v_sc_va, 0, split_k, start_pos, batch,
                )

            st = self._run_fav_grid(mem, cb, split_k)
            self.assertEqual(
                st.smem_bank_conflicts, 0, f"B={batch}: bank conflicts={st.smem_bank_conflicts}"
            )
            self.assertEqual(st.smem_max_way, 1, f"B={batch}: max_way={st.smem_max_way}")
            self.assertGreater(st.hmma_steps, 0)

            self.assertEqual(mem.read_raw(sk_va - guard, guard), CANARY_WORD * (guard // 4))
            self.assertEqual(mem.read_raw(sk_va + sk_bytes, guard), CANARY_WORD * (guard // 4))

            for t in range(8):
                for qh in range(N_QH):
                    kh = qh // GQA
                    if t >= batch:
                        for sp in range(split_k):
                            slot = (t * N_QH + qh) * split_k + sp
                            self.assertEqual(
                                mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256
                            )
                            self.assertEqual(
                                mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8),
                                CANARY_WORD * 2,
                            )
                        continue
                    end_pos = start_pos + t + 1
                    parts = []
                    for sp in range(split_k):
                        p_lo = sp * chunk
                        slot = (t * N_QH + qh) * split_k + sp
                        if p_lo >= end_pos:
                            self.assertEqual(
                                mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256
                            )
                            self.assertEqual(
                                mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8),
                                CANARY_WORD * 2,
                            )
                            continue
                        parts.append(_read_slot(mem, sk_va, split_k, t, qh, sp))
                    o_got = _merge_splits_fp64(parts)
                    o_ref_u, _, l_ref = _fp64_attn_slice(
                        q_f32[t][qh], kdeq, vdeq, kh, 0, end_pos
                    )
                    o_ref = [x / l_ref for x in o_ref_u]
                    err = max(abs(a - b) for a, b in zip(o_got, o_ref))
                    worst_err = max(worst_err, err)
                    self.assertLessEqual(err, 1e-3, f"B={batch} t={t} qh={qh}: err={err:.6e}")

        # B=0 early exit (zero memory touched)
        mem0 = emu.GlobalMemory()
        mem0.map_region(0x100000, CANARY_WORD * 256)
        cb0 = _make_cbuf(0x100000, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0)
        st0 = self._run_fav_cta(mem0, cb0, 0, 0)
        self.assertEqual(st0.hmma_steps, 0)
        self.assertEqual(mem0.read_raw(0x100000, 1024), CANARY_WORD * 256)

        # B=13 clamped to 8 + split_k=0 defaults to 32
        mem_c = emu.GlobalMemory()
        sk_def = 32
        sk_sz = sk_def * 98304 + sk_def * 96 * 8
        mem_c.map_region(0x100000, CANARY_WORD * (sk_sz // 4))
        q8 = [0.25] * (8 * N_QH * HD)  # exact B=8 bytes (rows 8..12 unmapped!)
        kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc, _, _ = _gen_fp4_nope_kv_slice(rng, 8)
        mem_c.map_region(0x500000, struct.pack(f"<{len(q8)}f", *q8), readonly=True)
        mem_c.map_region(0x600000, kr_q8, readonly=True)
        mem_c.map_region(0x680000, kr_sc, readonly=True)
        mem_c.map_region(0x700000, kn_fp4, readonly=True)
        mem_c.map_region(0x780000, kn_sc, readonly=True)
        mem_c.map_region(0x800000, v_fp4, readonly=True)
        mem_c.map_region(0x880000, v_sc, readonly=True)
        cb_c = _make_cbuf(
            0x100000, 0x500000, 0x600000, 0x680000, 0x700000, 0x780000,
            0x800000, 0x880000, 0, 0, 0, 13,
        )
        st_c = self._run_fav_cta(mem_c, cb_c, 0, 0)
        self.assertEqual(st_c.smem_bank_conflicts, 0)
        st_empty = self._run_fav_cta(mem_c, cb_c, 0, 1)
        self.assertEqual(st_empty.hmma_steps, 0)
        o_t7, m_t7, l_t7 = _read_slot(mem_c, 0x100000, sk_def, 7, 0, 0)
        self.assertTrue(all(math.isfinite(x) for x in o_t7) and math.isfinite(m_t7) and l_t7 > 0.0)
        print(f"[B=1..8 SWEEP] worst max_abs_err={worst_err:.6e} (0 bank conflicts)", flush=True)

    # ------------------------------------------------------------------
    # 4. Short & Tile-Boundary Lengths L=1, 17, 31, 32, 33 (incl. 2-tile pipe)
    # ------------------------------------------------------------------
    def test_04_short_and_boundary_lengths(self) -> None:
        rng = random.Random(202)
        cases = [
            (1, 1, 2),
            (17, 3, 2),
            (31, 5, 1),
            (32, 8, 1),
            (33, 8, 1),   # 2-tile SW-pipelined loop (32 + 1)
            (33, 8, 2),   # non-pow2 split (17 + 16)
        ]
        for ctx_len, batch, split_k in cases:
            start_pos = ctx_len - batch
            chunk = _chunk_size(start_pos, batch, split_k)
            q_f32 = [
                [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc, kdeq, vdeq = _gen_fp4_nope_kv_slice(
                rng, ctx_len
            )
            mem = emu.GlobalMemory()
            sk_va = 0x100000
            mem.map_region(sk_va, CANARY_WORD * ((split_k * 98304 + split_k * 96 * 8) // 4))
            q_flat = [x for row in q_f32 for h in row for x in h]
            mem.map_region(0x400000, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
            mem.map_region(0x500000, kr_q8, readonly=True)
            mem.map_region(0x580000, kr_sc, readonly=True)
            mem.map_region(0x600000, kn_fp4, readonly=True)
            mem.map_region(0x680000, kn_sc, readonly=True)
            mem.map_region(0x700000, v_fp4, readonly=True)
            mem.map_region(0x780000, v_sc, readonly=True)
            cb = _make_cbuf(
                sk_va, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
                0x700000, 0x780000, 0, split_k, start_pos, batch,
            )
            st = self._run_fav_grid(mem, cb, split_k)
            self.assertEqual(st.smem_bank_conflicts, 0, f"L={ctx_len} sk={split_k}: bank conflicts")
            self.assertEqual(st.smem_max_way, 1)

            max_err = 0.0
            for t in range(batch):
                end_pos = start_pos + t + 1
                for qh in range(N_QH):
                    kh = qh // GQA
                    parts = [
                        _read_slot(mem, sk_va, split_k, t, qh, sp)
                        for sp in range(split_k)
                        if sp * chunk < end_pos
                    ]
                    o_got = _merge_splits_fp64(parts)
                    o_ref_u, _, l_ref = _fp64_attn_slice(
                        q_f32[t][qh], kdeq, vdeq, kh, 0, end_pos
                    )
                    o_ref = [x / l_ref for x in o_ref_u]
                    max_err = max(max_err, max(abs(a - b) for a, b in zip(o_got, o_ref)))
            self.assertLessEqual(
                max_err, 1e-3, f"L={ctx_len} B={batch} sk={split_k}: max_err={max_err:.6e}"
            )
            print(f"[LEN] L={ctx_len} B={batch} sk={split_k}: max_abs_err={max_err:.6e}", flush=True)

    # ------------------------------------------------------------------
    # 5. Long-Context L=640, 4097, 65536, 262143, 524287 (512K!) + >4 GiB VA Wrap
    # ------------------------------------------------------------------
    def test_05_long_context_512k_and_4gib_va_wrap(self) -> None:
        rng = random.Random(303)
        cases = [
            (640, 8, 40, [0, 19, 39], False),
            (4097, 8, 129, [0, 64, 128], False),
            (65536, 8, 2048, [0, 1023, 2047], False),
            # 256K tail (31 tok) straddling 4 GiB boundaries on all 6 KV buffers
            (262143, 8, 8192, [8191], True),
            # 512K 1-tile tail (31 tok) straddling 4 GiB boundaries on all 6 KV buffers
            (524287, 8, 16384, [16383], True),
            # 512K 2-tile tail (32 + 31 = 63 tok) straddling 4 GiB across 64-bit tile advance!
            (524287, 8, 8192, [8191], True),
        ]
        for ctx_len, batch, split_k, split_ids, wrap_4g in cases:
            start_pos = ctx_len - batch
            chunk = _chunk_size(start_pos, batch, split_k)
            q_f32 = [
                [[_f32(rng.uniform(-0.8, 0.8)) for _ in range(HD)] for _ in range(N_QH)]
                for _ in range(batch)
            ]
            q_flat = [x for row in q_f32 for h in row for x in h]

            for sp in split_ids:
                p_lo = sp * chunk
                p_hi = min(p_lo + chunk, ctx_len)
                n_tok = p_hi - p_lo
                kr_q8, kr_sc, kn_fp4, kn_sc, v_fp4, v_sc, kdeq, vdeq = (
                    _gen_fp4_nope_kv_slice(rng, n_tok)
                )

                mem = emu.GlobalMemory()
                if wrap_4g:
                    mid = p_lo + (n_tok // 2)
                    kr_q8_va = (0x1_0000_0000 - mid * 128) & ~0xFF
                    kr_sc_va = (0x2_0000_0000 - mid * 8) & ~0xF
                    kn_fp4_va = (0x3_0000_0000 - mid * 192) & ~0xFF
                    kn_sc_va = (0x4_0000_0000 - mid * 24) & ~0xF
                    v_fp4_va = (0x5_0000_0000 - mid * 256) & ~0xFF
                    v_sc_va = (0x6_0000_0000 - mid * 32) & ~0xF
                    q_va = 0x7_0000_0000 - 4096
                    sk_va = 0x8_0000_0000 - (sp * 1024 + 512)
                    for base, stride, boundary in (
                        (kr_q8_va, 128, 0x1_0000_0000),
                        (kr_sc_va, 8, 0x2_0000_0000),
                        (kn_fp4_va, 192, 0x3_0000_0000),
                        (kn_sc_va, 24, 0x4_0000_0000),
                        (v_fp4_va, 256, 0x5_0000_0000),
                        (v_sc_va, 32, 0x6_0000_0000),
                    ):
                        self.assertLess(base + p_lo * stride, boundary)
                        self.assertGreater(base + p_hi * stride, boundary)
                else:
                    kr_q8_va = 0x1_0000_0000
                    kr_sc_va = 0x1_2000_0000
                    kn_fp4_va = 0x1_4000_0000
                    kn_sc_va = 0x1_6000_0000
                    v_fp4_va = 0x1_8000_0000
                    v_sc_va = 0x1_A000_0000
                    q_va = 0x0_0040_0000
                    sk_va = 0x2_0000_0000

                mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
                mem.map_region(kr_q8_va + p_lo * 128, kr_q8, readonly=True)
                mem.map_region(kr_sc_va + p_lo * 8, kr_sc, readonly=True)
                mem.map_region(kn_fp4_va + p_lo * 192, kn_fp4, readonly=True)
                mem.map_region(kn_sc_va + p_lo * 24, kn_sc, readonly=True)
                mem.map_region(v_fp4_va + p_lo * 256, v_fp4, readonly=True)
                mem.map_region(v_sc_va + p_lo * 32, v_sc, readonly=True)

                for t in range(batch):
                    for qh in range(N_QH):
                        slot = (t * N_QH + qh) * split_k + sp
                        mem.map_region(sk_va + slot * 1024, CANARY_WORD * 256)
                        mem.map_region(sk_va + split_k * 98304 + slot * 8, CANARY_WORD * 2)

                cb = _make_cbuf(
                    sk_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va,
                    v_fp4_va, v_sc_va, 0, split_k, start_pos, batch,
                )
                kh_check = 1 if (sp % 2 == 1) else 0
                st = self._run_fav_cta(mem, cb, kh_check, sp)
                self.assertEqual(st.smem_bank_conflicts, 0)
                self.assertEqual(st.smem_max_way, 1)

                max_err = 0.0
                for t in range(batch):
                    end_pos = start_pos + t + 1
                    loc_hi = min(n_tok, end_pos - p_lo)
                    for qh in range(kh_check * GQA, (kh_check + 1) * GQA):
                        if loc_hi <= 0:
                            slot = (t * N_QH + qh) * split_k + sp
                            self.assertEqual(
                                mem.read_raw(sk_va + slot * 1024, 1024), CANARY_WORD * 256
                            )
                            self.assertEqual(
                                mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8),
                                CANARY_WORD * 2,
                            )
                            continue
                        o_got, m_got, l_got = _read_slot(mem, sk_va, split_k, t, qh, sp)
                        o_ref, m_ref, l_ref = _fp64_attn_slice(
                            q_f32[t][qh], kdeq, vdeq, kh_check, 0, loc_hi
                        )
                        err = max(abs(a / l_got - b / l_ref) for a, b in zip(o_got, o_ref))
                        max_err = max(max_err, err)
                        self.assertAlmostEqual(
                            m_got, m_ref, delta=max(2e-3, abs(m_ref) * 1e-3)
                        )
                        self.assertLessEqual(abs(l_got - l_ref) / max(l_ref, 1e-12), 5e-3)
                self.assertLessEqual(
                    max_err, 1e-3, f"L={ctx_len} sk={split_k} sp={sp}: max_err={max_err:.6e}"
                )
                print(
                    f"[LONG] L={ctx_len} B={batch} sk={split_k} sp={sp} wrap4g={wrap_4g}: "
                    f"max_abs_err={max_err:.6e}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # 6. Numerical Edge Cases: All-16 E2M1, All-256 s8, Subnormal/Clamped/NaN
    #    Scales, Extreme Logits (+300 / -inf), and VOTE.ANY O-Rescale Skip!
    # ------------------------------------------------------------------
    def test_06_numerical_edge_cases_and_rescale_skip(self) -> None:
        # 6a. Live emu_sm70: all 16 E2M1 codes (even & odd nibbles across all 6 K_nope
        #     & 8 V groups) + all 256 s8 codes (incl. -128) + amax=0 with dirty payloads
        ctx_len, batch, split_k = 20, 2, 1
        start_pos = ctx_len - batch
        q_f32 = [
            [[0.5 if (d % 3 == 0) else -0.25 for d in range(HD)] for _ in range(N_QH)]
            for _ in range(batch)
        ]
        kr_q8 = bytearray()
        kr_sc: list[float] = []
        kn_fp4 = bytearray()
        kn_sc: list[int] = []
        v_fp4 = bytearray()
        v_sc: list[int] = []
        sc_quarter = _f16_bits(0.25)  # exact power of 2
        for p in range(ctx_len):
            for kh in range(N_KH):
                if p == 1:
                    kr_sc.append(0.0)
                    kr_q8.extend([0x80] * 64)  # -128 with sc=0
                    kn_sc.extend([0x0000] * 6)
                    kn_fp4.extend([0xFF] * 96)  # (-6, -6) with sc=0
                    v_sc.extend([0x8000] * 8)  # -0.0h scale with dirty payload
                    v_fp4.extend([0xFF] * 128)
                    continue
                kr_sc.append(_f32(1.0 / 128.0))
                for d in range(64):
                    q_val = -128 if p == 0 else (((p * 64 + d) & 0xFF) - 128)
                    kr_q8.append(q_val & 0xFF)
                kn_sc.extend([sc_quarter] * 6)
                for i in range(96):
                    n0 = (p + i) & 0xF
                    n1 = (p * 3 + 15 - i) & 0xF
                    kn_fp4.append(n0 | (n1 << 4))
                v_sc.extend([sc_quarter] * 8)
                for i in range(128):
                    n0 = (p * 5 + i) & 0xF
                    n1 = (p * 7 + 15 - i) & 0xF
                    v_fp4.append(n0 | (n1 << 4))

        kr_sc_b = struct.pack(f"<{len(kr_sc)}f", *kr_sc)
        kn_sc_b = struct.pack(f"<{len(kn_sc)}H", *kn_sc)
        v_sc_b = struct.pack(f"<{len(v_sc)}H", *v_sc)
        kdeq, vdeq = _dequant_fp4_nope_buffers(
            bytes(kr_q8), kr_sc_b, bytes(kn_fp4), kn_sc_b, bytes(v_fp4), v_sc_b, ctx_len
        )
        mem = emu.GlobalMemory()
        mem.map_region(0x100000, 98304 + 96 * 8)
        mem.map_region(
            0x400000,
            struct.pack(f"<{batch * N_QH * HD}f", *[x for r in q_f32 for h in r for x in h]),
            readonly=True,
        )
        mem.map_region(0x500000, bytes(kr_q8), readonly=True)
        mem.map_region(0x580000, kr_sc_b, readonly=True)
        mem.map_region(0x600000, bytes(kn_fp4), readonly=True)
        mem.map_region(0x680000, kn_sc_b, readonly=True)
        mem.map_region(0x700000, bytes(v_fp4), readonly=True)
        mem.map_region(0x780000, v_sc_b, readonly=True)
        cb = _make_cbuf(
            0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
            0x700000, 0x780000, 0, split_k, start_pos, batch,
        )
        st = self._run_fav_grid(mem, cb, split_k)
        self.assertEqual(st.smem_bank_conflicts, 0)
        max_err_codes = 0.0
        for t in range(batch):
            for qh in range(N_QH):
                og, _, lg = _read_slot(mem, 0x100000, 1, t, qh, 0)
                or_, _, lr = _fp64_attn_slice(
                    q_f32[t][qh], kdeq, vdeq, qh // GQA, 0, start_pos + t + 1
                )
                max_err_codes = max(
                    max_err_codes, max(abs(a / lg - b / lr) for a, b in zip(og, or_))
                )
        self.assertLessEqual(max_err_codes, 5e-4)
        print(f"[EDGE] all-16 E2M1 + all-256 s8 + amax=0: max_abs_err={max_err_codes:.6e}", flush=True)

        # 6b. Tiny subnormal FP16 scales (non-FTZ HMUL2: 0x0010 = 16 * 2^-24 = 2^-20)
        #     + tiny FP32 K_rope_sc = 1e-12
        sub_u16 = 0x0010  # 2^-20 ~= 9.5367e-7 (FP16 subnormal!)
        sub_val = _f16_to_f32(sub_u16)
        mem_t = emu.GlobalMemory()
        mem_t.map_region(0x100000, 98304 + 96 * 8)
        mem_t.map_region(0x400000, struct.pack(f"<{N_QH * HD}f", *([1.0] * (N_QH * HD))), readonly=True)
        mem_t.map_region(0x500000, bytes([64] * (4 * N_KH * 64)), readonly=True)
        mem_t.map_region(0x580000, struct.pack(f"<{4 * N_KH}f", *([1e-12] * (4 * N_KH))), readonly=True)
        mem_t.map_region(0x600000, bytes([0x22] * (4 * N_KH * 96)), readonly=True)  # +1.0, +1.0
        mem_t.map_region(0x680000, struct.pack(f"<{4 * N_KH * 6}H", *([sub_u16] * (4 * N_KH * 6))), readonly=True)
        mem_t.map_region(0x700000, bytes([0xFF] * (4 * N_KH * 128)), readonly=True)  # -6.0, -6.0
        mem_t.map_region(0x780000, struct.pack(f"<{4 * N_KH * 8}H", *([sub_u16] * (4 * N_KH * 8))), readonly=True)
        cb_t = _make_cbuf(
            0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
            0x700000, 0x780000, 0, 1, 3, 1,
        )
        self._run_fav_cta(mem_t, cb_t, 0, 0)
        og_t, _, lg_t = _read_slot(mem_t, 0x100000, 1, 0, 0, 0)
        expected_sub = -6.0 * sub_val
        self.assertLess(og_t[0] / lg_t, -5.0e-6, "Subnormal FP16 scale flushed to zero!")
        self.assertAlmostEqual(og_t[0] / lg_t, expected_sub, delta=1e-7)

        # 6c. Clamped binary16 scales (10912.0h exact vs 10920.0h clamped vs +-Inf vs NaN -> 0)
        #     + exact FP32 K_rope_sc = 1000.0 (no FP16 clamp!) & NaN K_rope_sc -> 0.0f
        mem_h = emu.GlobalMemory()
        mem_h.map_region(0x100000, 98304 + 96 * 8)
        mem_h.map_region(0x400000, struct.pack(f"<{N_QH * HD}f", *([0.01] * (N_QH * HD))), readonly=True)
        mem_h.map_region(0x500000, bytes([1] * (4 * N_KH * 64)), readonly=True)
        # Token 0,2,3 have K_rope_sc=1000.0; Token 1 has NaN -> guarded to 0.0f!
        kr_sc_h = [1000.0, 1000.0, float("nan"), float("nan"), 1000.0, 1000.0, 1000.0, 1000.0]
        mem_h.map_region(0x580000, struct.pack("<8f", *kr_sc_h), readonly=True)
        mem_h.map_region(0x600000, bytes([0x00] * (4 * N_KH * 96)), readonly=True)  # 0.0 E2M1
        # K_nope_sc includes >10912, +Inf, -Inf, qNaN, sNaN (0 * clamped must be 0, never NaN!)
        kn_sc_h = [0x7154, 0x7155, 0x7C00, 0xFC00, 0x7E00, 0x7C01] * (4 * N_KH)
        mem_h.map_region(0x680000, struct.pack(f"<{len(kn_sc_h)}H", *kn_sc_h), readonly=True)
        mem_h.map_region(0x700000, bytes([0x77] * (4 * N_KH * 128)), readonly=True)  # +6.0, +6.0
        # 8 V groups: 10912 exact, 10920->10912, 65504->10912, +Inf->10912, -Inf->-10912, qNaN->0, sNaN->0, -qNaN->0
        v_sc_pat = [0x7154, 0x7155, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFFFF]
        v_sc_h = v_sc_pat * (4 * N_KH)
        mem_h.map_region(0x780000, struct.pack(f"<{len(v_sc_h)}H", *v_sc_h), readonly=True)
        cb_h = _make_cbuf(
            0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
            0x700000, 0x780000, 0, 1, 3, 1,
        )
        self._run_fav_cta(mem_h, cb_h, 0, 0)
        og_h, mg_h, lg_h = _read_slot(mem_h, 0x100000, 1, 0, 0, 0)
        self.assertTrue(all(math.isfinite(x) for x in og_h) and math.isfinite(mg_h) and lg_h > 0.0)
        # Exact FP32 K_rope_sc=1000: 64 * 0.01 * 1 * 1000 / 16 = 40.0!
        self.assertAlmostEqual(mg_h, 40.0, delta=0.1)
        # Check clamped V outputs (6 * 10912 = 65472.0 exact!)
        for g_pos in (0, 1, 2, 3):
            self.assertAlmostEqual(og_h[g_pos * 32] / lg_h, 65472.0, delta=32.0)
        self.assertAlmostEqual(og_h[4 * 32] / lg_h, -65472.0, delta=32.0)
        for g_nan in (5, 6, 7):
            self.assertEqual(og_h[g_nan * 32], 0.0)

        # 6d. Extreme logits: Tile 0 all -inf (K_rope_sc=1e38, q_s8=-1), Tile 1 peak +300 on tok 35
        n_ext = 40
        kr_q8_e = bytearray()
        kr_sc_e: list[float] = []
        v_fp4_e = bytearray()
        for p in range(n_ext):
            for _kh in range(N_KH):
                if p < 32:
                    kb, ks_v, vb = (-1) & 0xFF, 1e38, 0x11  # +0.5
                elif p == 35:
                    # 64 * 1.0 * 100 * 0.75 / 16 = +300.0 exact!
                    kb, ks_v, vb = 0x64, 0.75, 0x55  # +3.0
                else:
                    kb, ks_v, vb = (-100) & 0xFF, 0.75, 0xFF  # -6.0
                kr_q8_e.extend([kb] * 64)
                kr_sc_e.append(ks_v)
                v_fp4_e.extend([vb] * 128)
        mem_e = emu.GlobalMemory()
        mem_e.map_region(0x100000, 98304 + 96 * 8)
        mem_e.map_region(0x400000, struct.pack(f"<{N_QH * HD}f", *([1.0] * (N_QH * HD))), readonly=True)
        mem_e.map_region(0x500000, bytes(kr_q8_e), readonly=True)
        mem_e.map_region(0x580000, struct.pack(f"<{len(kr_sc_e)}f", *kr_sc_e), readonly=True)
        mem_e.map_region(0x600000, bytes(n_ext * N_KH * 96), readonly=True)
        mem_e.map_region(0x680000, bytes(n_ext * N_KH * 12), readonly=True)
        mem_e.map_region(0x700000, bytes(v_fp4_e), readonly=True)
        mem_e.map_region(
            0x780000,
            struct.pack(f"<{n_ext * N_KH * 8}H", *([_f16_bits(0.5)] * (n_ext * N_KH * 8))),
            readonly=True,
        )
        cb_e = _make_cbuf(
            0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
            0x700000, 0x780000, 0, 1, n_ext - 1, 1,
        )
        self._run_fav_cta(mem_e, cb_e, 0, 0)
        og_e, mg_e, lg_e = _read_slot(mem_e, 0x100000, 1, 0, 0, 0)
        self.assertAlmostEqual(mg_e, 300.0, delta=1e-3)
        self.assertAlmostEqual(lg_e, 1.0, delta=1e-5)
        self.assertAlmostEqual(og_e[0] / lg_e, 1.5, delta=1e-4)  # +3.0 * 0.5

        # All -inf split (tokens 0..15 only) -> safe F32_NEG_BIG & l=0
        cb_ni = _make_cbuf(
            0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
            0x700000, 0x780000, 0, 1, 15, 1,
        )
        self._run_fav_cta(mem_e, cb_ni, 0, 0)
        og_ni, mg_ni, lg_ni = _read_slot(mem_e, 0x100000, 1, 0, 0, 0)
        self.assertTrue(all(x == 0.0 for x in og_ni))
        self.assertEqual(lg_ni, 0.0)
        self.assertTrue(math.isfinite(mg_ni) and mg_ni < -1e29)

        # 6e. VOTE.ANY O-rescale skip count verification (Tile 0 max > Tile 1 max)
        def _run_2tile_insts(hi_first: bool) -> int:
            kr2 = bytearray()
            for p in range(64):
                v = 100 if ((p < 32) == hi_first) else 10
                kr2.extend([v] * (N_KH * 64))
            m2 = emu.GlobalMemory()
            m2.map_region(0x100000, 98304 + 96 * 8)
            m2.map_region(
                0x400000, struct.pack(f"<{8 * N_QH * HD}f", *([0.5] * (8 * N_QH * HD))), readonly=True
            )
            m2.map_region(0x500000, bytes(kr2), readonly=True)
            m2.map_region(0x580000, struct.pack(f"<{64 * N_KH}f", *([0.05] * (64 * N_KH))), readonly=True)
            m2.map_region(0x600000, bytes(64 * N_KH * 96), readonly=True)
            m2.map_region(0x680000, bytes(64 * N_KH * 12), readonly=True)
            m2.map_region(0x700000, bytes([0x22] * (64 * N_KH * 128)), readonly=True)
            m2.map_region(
                0x780000,
                struct.pack(f"<{64 * N_KH * 8}H", *([_f16_bits(0.25)] * (64 * N_KH * 8))),
                readonly=True,
            )
            c2 = _make_cbuf(
                0x100000, 0x400000, 0x500000, 0x580000, 0x600000, 0x680000,
                0x700000, 0x780000, 0, 1, 56, 8,
            )
            return self._run_fav_cta(m2, c2, 0, 0).instructions_executed

        inst_skip = _run_2tile_insts(hi_first=True)
        inst_rescale = _run_2tile_insts(hi_first=False)
        self.assertEqual(inst_rescale - inst_skip, 12 * 32)
        print(
            f"[VOTE.ANY] skipped_insns={inst_rescale - inst_skip} (12 warps x 32 FMULs exact!)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 7. End-to-End Pack + Drop-In Red (Uncentered & --kv-v-center mu!=0,
    #    Ungated & Gated) + Direct Cross-Check vs k_pr7_flash_decode_q8rope_fp4nope_sm70!
    # ------------------------------------------------------------------
    def test_07_e2e_pack_dropin_red_vcenter_and_pr7_crosscheck(self) -> None:
        rng = random.Random(404)
        ctx_len, batch, split_k = 33, 4, 2
        start_pos = ctx_len - batch

        q_f32 = [
            [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(HD)] for _ in range(N_QH)]
            for _ in range(batch)
        ]
        qg_f32 = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(batch * 6144)]
        k_in = [
            _f32(rng.uniform(-1.5, 1.5)) for _ in range(ctx_len * N_KH * HD)
        ]
        v_noise = [
            _f32(rng.uniform(-1.2, 1.2)) for _ in range(ctx_len * N_KH * HD)
        ]
        # Test uncentered (mu=0), centered moderate (|mu|<=0.5), and centered large (|mu|<=6.0)
        modes = [
            (False, 0.0, "uncentered"),
            (True, 0.5, "vcenter_mod"),
            (True, 6.0, "vcenter_big"),
        ]
        for use_vcenter, mu_amp, mode_lbl in modes:
            mu_f32 = [
                _f32(rng.uniform(-mu_amp, mu_amp)) if use_vcenter else 0.0
                for _ in range(N_KH * HD)
            ]
            v_in = []
            for p in range(ctx_len):
                for kh in range(N_KH):
                    for d in range(HD):
                        idx = (p * N_KH + kh) * HD + d
                        v_in.append(_f32(mu_f32[kh * HD + d] + v_noise[idx]))
            mem = emu.GlobalMemory()
            sk_new_va = 0x100000
            sk_pr7_va = 0x180000
            out_new_va = 0x200000
            out_pr7_va = 0x240000
            q_va = 0x300000
            qg_va = 0x380000
            k_in_va = 0x400000
            v_in_va = 0x480000
            mu_va = 0x4E0000
            kr_q8_va, kr_sc_va = 0x500000, 0x580000
            kn_fp4_va, kn_sc_va = 0x600000, 0x680000
            v_fp4_va, v_sc_va = 0x700000, 0x780000

            sk_sz = split_k * 98304 + split_k * 96 * 8
            mem.map_region(sk_new_va, sk_sz)
            mem.map_region(sk_pr7_va, sk_sz)
            mem.map_region(out_new_va, batch * N_QH * HD * 2)
            mem.map_region(out_pr7_va, batch * N_QH * HD * 2)
            mem.map_region(
                q_va,
                struct.pack(f"<{batch * N_QH * HD}f", *[x for r in q_f32 for h in r for x in h]),
                readonly=True,
            )
            mem.map_region(qg_va, struct.pack(f"<{len(qg_f32)}f", *qg_f32), readonly=True)
            mem.map_region(k_in_va, struct.pack(f"<{len(k_in)}f", *k_in), readonly=True)
            mem.map_region(v_in_va, struct.pack(f"<{len(v_in)}f", *v_in), readonly=True)
            mem.map_region(mu_va, struct.pack(f"<{len(mu_f32)}f", *mu_f32), readonly=True)
            mem.map_region(kr_q8_va, ctx_len * 128)
            mem.map_region(kr_sc_va, ctx_len * 8)
            mem.map_region(kn_fp4_va, ctx_len * 192)
            mem.map_region(kn_sc_va, ctx_len * 24)
            mem.map_region(v_fp4_va, ctx_len * 256)
            mem.map_region(v_sc_va, ctx_len * 32)

            # Pack all ctx_len tokens using REAL k_pr7_kv_pack_fp4_nope_sm70 (raw K, optional -mu on V)
            cb_pk = emu.ConstantMemory()
            pk_p = struct.pack(
                "<QQQQQQQQQIIQQQQ",
                k_in_va,
                v_in_va,
                kr_q8_va,
                kr_sc_va,
                kn_fp4_va,
                kn_sc_va,
                v_fp4_va,
                v_sc_va,
                0,              # state_va = 0 -> imm
                0,              # start_pos_imm = 0
                ctx_len,        # B_imm = ctx_len
                0,              # k_norm_va = 0 (skip norm)
                0,              # rope_cos_va = 0 (skip rope)
                0,              # rope_sin_va = 0
                mu_va if use_vcenter else 0,
            )
            cb_pk.set_bank(0, bytes(0x160) + pk_p + bytes(0x1000 - 0x160 - len(pk_p)))
            em_pk = emu.Sm70Emulator(
                self.pack_raw, gmem=mem, cbuf=cb_pk, smem_size=0x400, check_scoreboard=True
            )
            em_pk.run_grid((N_KH, ctx_len, 1), (256, 1, 1))

            kdeq, vdeq = _dequant_fp4_nope_buffers(
                mem.read_raw(kr_q8_va, ctx_len * 128),
                mem.read_raw(kr_sc_va, ctx_len * 8),
                mem.read_raw(kn_fp4_va, ctx_len * 192),
                mem.read_raw(kn_sc_va, ctx_len * 24),
                mem.read_raw(v_fp4_va, ctx_len * 256),
                mem.read_raw(v_sc_va, ctx_len * 32),
                ctx_len,
            )

            # Run NEW cooperative HMMA.884 kernel
            cb_new = _make_cbuf(
                sk_new_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va,
                v_fp4_va, v_sc_va, 0, split_k, start_pos, batch,
            )
            st_new = self._run_fav_grid(mem, cb_new, split_k)
            self.assertEqual(st_new.smem_bank_conflicts, 0)
            self.assertEqual(st_new.smem_max_way, 1)

            # Run LEGACY 1-warp baseline kernel with IDENTICAL cbuf0 ABI layout!
            cb_pr7 = _make_cbuf(
                sk_pr7_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va,
                v_fp4_va, v_sc_va, 0, split_k, start_pos, batch,
            )
            em_pr7 = emu.Sm70Emulator(
                self.pr7_fd_raw, gmem=mem, cbuf=cb_pr7, smem_size=0x100, check_scoreboard=True
            )
            em_pr7.run_grid((N_QH, split_k, 1), (32, 1, 1))

            # Run REAL k_flash_decode_q8_0_64_red_sm70 on both (ungated & gated)
            for gated in (False, True):
                for sk_va_i, out_va_i in ((sk_new_va, out_new_va), (sk_pr7_va, out_pr7_va)):
                    cb_r = emu.ConstantMemory()
                    red_p = struct.pack(
                        "<QQQQIIIIQ",
                        out_va_i,
                        sk_va_i,
                        qg_va if gated else 0,
                        0,
                        split_k,
                        start_pos,
                        batch,
                        0,
                        mu_va if use_vcenter else 0,
                    )
                    cb_r.set_bank(0, bytes(0x160) + red_p + bytes(0x1000 - 0x160 - len(red_p)))
                    em_r = emu.Sm70Emulator(
                        self.red_raw, gmem=mem, cbuf=cb_r, smem_size=0x400, check_scoreboard=True
                    )
                    em_r.run_grid((N_QH, batch, 1), (32, 1, 1))

                out_new = struct.unpack(
                    f"<{batch * N_QH * HD}H", mem.read_raw(out_new_va, batch * N_QH * HD * 2)
                )
                out_pr7 = struct.unpack(
                    f"<{batch * N_QH * HD}H", mem.read_raw(out_pr7_va, batch * N_QH * HD * 2)
                )

                max_err_ref = 0.0
                max_err_ref_h = 0.0
                max_err_pr7 = 0.0
                for t in range(batch):
                    for qh in range(N_QH):
                        kh = qh // GQA
                        o_ref_u, _, l_ref = _fp64_attn_slice(
                            q_f32[t][qh], kdeq, vdeq, kh, 0, start_pos + t + 1
                        )
                        for d in range(HD):
                            ref = o_ref_u[d] / l_ref
                            if use_vcenter:
                                ref += mu_f32[kh * HD + d]
                            if gated:
                                g_val = qg_f32[t * 6144 + qh * 512 + 256 + d]
                                ref *= 1.0 / (1.0 + math.exp(-g_val))
                            ref_h = _f16_to_f32(_f16_bits(ref))
                            got_new = _f16_to_f32(out_new[(t * N_QH + qh) * HD + d])
                            got_pr7 = _f16_to_f32(out_pr7[(t * N_QH + qh) * HD + d])
                            max_err_ref = max(max_err_ref, abs(got_new - ref))
                            max_err_ref_h = max(max_err_ref_h, abs(got_new - ref_h))
                            max_err_pr7 = max(max_err_pr7, abs(got_new - got_pr7))

                # Compare FP32 split-K merged outputs vs FP64 ref AND vs legacy PR7 kernel (<= 1e-3!)
                max_fp32_ref = 0.0
                max_fp32_pr7 = 0.0
                for t in range(batch):
                    for qh in range(N_QH):
                        kh = qh // GQA
                        og = _merge_splits_fp64(
                            [_read_slot(mem, sk_new_va, split_k, t, qh, sp) for sp in range(split_k)]
                        )
                        op = _merge_splits_fp64(
                            [_read_slot(mem, sk_pr7_va, split_k, t, qh, sp) for sp in range(split_k)]
                        )
                        or_, _, lr = _fp64_attn_slice(
                            q_f32[t][qh], kdeq, vdeq, kh, 0, start_pos + t + 1
                        )
                        max_fp32_ref = max(
                            max_fp32_ref, max(abs(a - b / lr) for a, b in zip(og, or_))
                        )
                        max_fp32_pr7 = max(
                            max_fp32_pr7, max(abs(a - b) for a, b in zip(og, op))
                        )
                self.assertLessEqual(max_fp32_ref, 1e-3)
                self.assertLessEqual(max_fp32_pr7, 1e-3)
                if mu_amp <= 0.5:
                    self.assertLessEqual(
                        max_err_ref,
                        1e-3,
                        f"{mode_lbl} gated={gated}: err_vs_ref={max_err_ref:.6e}",
                    )
                    self.assertLessEqual(
                        max_err_pr7,
                        1e-3,
                        f"{mode_lbl} gated={gated}: err_vs_pr7={max_err_pr7:.6e}",
                    )
                else:
                    # For |y| <= 7.2, IEEE-754 binary16 1 ULP = 2^-8 = 0.00390625
                    self.assertLessEqual(
                        max_err_ref_h,
                        4e-3,
                        f"{mode_lbl} gated={gated}: err_vs_ref_f16={max_err_ref_h:.6e}",
                    )
                    self.assertLessEqual(
                        max_err_pr7,
                        4e-3,
                        f"{mode_lbl} gated={gated}: err_vs_pr7={max_err_pr7:.6e}",
                    )
                print(
                    f"[E2E RED] {mode_lbl} gated={gated}: "
                    f"fp32_vs_ref={max_fp32_ref:.6e} fp32_vs_pr7={max_fp32_pr7:.6e} "
                    f"f16_vs_ref={max_err_ref:.6e} f16_vs_pr7={max_err_pr7:.6e}",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
