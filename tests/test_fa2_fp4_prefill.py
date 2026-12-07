#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & reference-math tests for native asymmetric
FP4-NoPE KV D=256 causal gated FlashAttention-2 prefill (512K mode,
`k_attn_gate_256_fa2_fp4_nope_32_sm70`):

1. Exhaustive OCP FP4-E2M1 bit-exact unpack verification across all 16 nibble
   codes (0x0..0xF -> +-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6) and all 256
   packed bytes (0x00..0xFF), cross-checked against `PR7_UNPACK_FP4_BYTE_H2`.
2. Exhaustive 65,536-pattern FP16 scale clamp verification (`|sc| <= 10912.0h`
   bit-identical, `10912.0h < |sc| <= Inf` clamped to `+-10912.0h`, `NaN -> +0`).
3. Exhaustive `[-128..+127]` signed int8 -> FP16x2 `(^0x80, PRMT +8.0h,
   HADD2 -9.0h)` zero-rounding verification for K RoPE `Q8_0_64`.
4. Paired reverse-causal LPT CTA mapping bijection across odd/full `B`.
5. Static SM70 invariants: `codec.py` 128-bit round-trip, `hazards.py`
   (0 errors / 0 warnings / 0 notes), `audit_sass_sm70.audit_blob`, max GP reg
   <= 124, and L0I$ loop budget (< 768 slots for outer loop & all sub-loops).
6. Live `emu_sm70` silicon verification:
   - All 16 E2M1 nibbles in both K NoPE (even/odd nibbles, all 6 g=32 groups)
     and V (all 8 g=32 groups).
   - Direct end-to-end cross-check: `k_pr7_kv_pack_fp4_nope_sm70` ->
     `k_attn_gate_256_fa2_fp4_nope_32_sm70` vs
     `k_pr7_flash_decode_q8rope_fp4nope_sm70` + `k_flash_decode_q8_0_64_red_sm70`
     + FP64 reference, both `v_mu_va == 0` AND `v_mu_va != 0` (`--kv-v-center`,
     moderate and large per-head `mu` verifying exact `+mu` after `1/l` and
     strictly before `sigmoid(gate)`).
   - `pos = 0` odd tails (`B = 8, 13`, GQA 6:1 `kh = 0, 1`, OOB canary).
   - Multi-tile `pos = 37, B = 35` (3 `Bc=32` tiles, causal split, half-1 skip,
     odd tail + OOB canary, both centered & uncentered).
   - High-context `pos in {4096, 11005, 262143, 524287}` (512K!) crossing the
     `0x1_0000_0000` (4 GiB) VA boundary on all 6 KV buffers + RoPE tables.
   - Extreme logits, zero/tiny/subnormal/huge-clamped/NaN scales, extreme gates
     (`-100, 0, +100, +0.5`), `B = 0` early exit, and empty-range
     `kv_start_imm > max_kv_cta` zero-output guard (suppressing `+mu`).
"""
from __future__ import annotations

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
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402

KERNEL_NAME = "k_attn_gate_256_fa2_fp4_nope_32_sm70"
KERNEL_SRC = REPO_ROOT / "engine" / "kernels" / "kernels_fa2_fp4_prefill_sm70.asm"

ROPE_THETA = 10_000_000.0
INV_FREQ_64 = [math.exp(j * (-2.0 / 64.0) * math.log(ROPE_THETA)) for j in range(32)]
INV_SQRT_256 = 1.0 / 16.0

E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

F16_SC_MAX_BITS = 0x7154  # +10912.0h (10912 * 6 = 65472 <= 65504)
F16_INF_BITS = 0x7C00


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _clamp_f16_scale_bits(bits: int) -> int:
    """Exact mirror of the integer binary16 scale clamp in FA2FP4_UNPACK_8_E2M1."""
    mag = bits & 0x7FFF
    sgn = bits & 0x8000
    if mag > F16_INF_BITS:
        return 0
    if mag > F16_SC_MAX_BITS:
        mag = F16_SC_MAX_BITS
    return sgn | mag


def _swar_unpack_u32_fp4(q_u32: int, sc_u16: int) -> list[int]:
    """Exact bit-level mirror of FA2FP4_UNPACK_8_E2M1 (returns 8 FP16 u16 words)."""
    sc_clamped = _clamp_f16_scale_bits(sc_u16)
    sc_f = _f16_to_f32(sc_clamped)
    b_lo = (((q_u32 << 4) & 0x80808080) | ((q_u32 << 1) & 0x0E0E0E0E)) & 0xFFFFFFFF
    b_hi = ((q_u32 & 0x80808080) | ((q_u32 >> 3) & 0x0E0E0E0E)) & 0xFFFFFFFF
    out = []
    for i in range(4):
        lo_h = ((b_lo >> (i * 8)) & 0xFF) << 8
        hi_h = ((b_hi >> (i * 8)) & 0xFF) << 8
        lo_e = _f16_bits(_f16_to_f32(lo_h) * 16384.0)
        hi_e = _f16_bits(_f16_to_f32(hi_h) * 16384.0)
        out.append(_f16_bits(_f16_to_f32(lo_e) * sc_f))
        out.append(_f16_bits(_f16_to_f32(hi_e) * sc_f))
    return out


def _pr7_unpack_byte_fp4(byte_val: int, sc_u16: int) -> tuple[int, int]:
    """Exact bit-level mirror of PR7_UNPACK_FP4_BYTE_H2 from kernels_v100_ext_sm70.asm."""
    sc_f = _f16_to_f32(sc_u16)
    lo_raw = ((byte_val & 0x08) << 12) | ((byte_val & 0x07) << 9)
    hi_raw = ((byte_val & 0x80) << 8) | ((byte_val & 0x70) << 5)
    lo_e = _f16_bits(_f16_to_f32(lo_raw) * 16384.0)
    hi_e = _f16_bits(_f16_to_f32(hi_raw) * 16384.0)
    return (
        _f16_bits(_f16_to_f32(lo_e) * sc_f),
        _f16_bits(_f16_to_f32(hi_e) * sc_f),
    )


def _quant_e2m1_nibble(x: float, inv_scale: float) -> int:
    """Exact OCP FP4-E2M1 round-to-nearest-even matching PR7_QUANT_FP4_E2M1."""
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
    sign_bit = 8 if math.copysign(1.0, float(x)) < 0.0 else 0
    return sign_bit | mag


def _quant_k_fp4_nope(vec256):
    """Quantize K[256] -> (rope_q8[64], rope_sc f32, nope_fp4[96] u8, nope_sc[6] u16)."""
    seg0 = vec256[:64]
    amax0 = max(abs(float(v)) for v in seg0)
    rope_sc = _f32(amax0 / 127.0)
    if amax0 > 0.0:
        inv0 = 127.0 / amax0
        rope_q8 = [max(-127, min(127, int(round(float(v) * inv0)))) for v in seg0]
    else:
        rope_q8 = [0] * 64

    nope_fp4 = bytearray(96)
    nope_sc = [0] * 6
    for ng in range(6):
        seg = vec256[64 + ng * 32 : 64 + (ng + 1) * 32]
        amax = max(abs(float(v)) for v in seg)
        sc_f = max(-65504.0, min(65504.0, _f32(amax / 6.0)))
        nope_sc[ng] = _f16_bits(sc_f)
        inv_s = (6.0 / amax) if amax > 0.0 else 0.0
        for b in range(16):
            lo = _quant_e2m1_nibble(seg[2 * b], inv_s)
            hi = _quant_e2m1_nibble(seg[2 * b + 1], inv_s)
            nope_fp4[ng * 16 + b] = lo | (hi << 4)
    return rope_q8, rope_sc, bytes(nope_fp4), nope_sc


def _quant_v_fp4(vec256, mu256=None):
    """Quantize V[256] (optionally centered V - mu) -> (v_fp4[128] u8, v_sc[8] u16)."""
    src = [float(vec256[d]) - (float(mu256[d]) if mu256 is not None else 0.0) for d in range(256)]
    v_fp4 = bytearray(128)
    v_sc = [0] * 8
    for g in range(8):
        seg = src[g * 32 : (g + 1) * 32]
        amax = max(abs(v) for v in seg)
        sc_f = max(-65504.0, min(65504.0, _f32(amax / 6.0)))
        v_sc[g] = _f16_bits(sc_f)
        inv_s = (6.0 / amax) if amax > 0.0 else 0.0
        for b in range(16):
            lo = _quant_e2m1_nibble(seg[2 * b], inv_s)
            hi = _quant_e2m1_nibble(seg[2 * b + 1], inv_s)
            v_fp4[g * 16 + b] = lo | (hi << 4)
    return bytes(v_fp4), v_sc


def _dequant_k_fp4_nope_f64(rope_q8, rope_sc: float, nope_fp4: bytes, nope_sc_u16) -> list[float]:
    out = [float(rope_q8[d]) * float(rope_sc) for d in range(64)]
    for ng in range(6):
        sc = float(_f16_to_f32(nope_sc_u16[ng]))
        for b in range(16):
            bv = nope_fp4[ng * 16 + b]
            out.append(E2M1_TABLE[bv & 0xF] * sc)
            out.append(E2M1_TABLE[(bv >> 4) & 0xF] * sc)
    return out


def _dequant_v_fp4_f64(v_fp4: bytes, v_sc_u16) -> list[float]:
    out = []
    for g in range(8):
        sc = float(_f16_to_f32(v_sc_u16[g]))
        for b in range(16):
            bv = v_fp4[g * 16 + b]
            out.append(E2M1_TABLE[bv & 0xF] * sc)
            out.append(E2M1_TABLE[(bv >> 4) & 0xF] * sc)
    return out


def _gmem_write(mem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    end = addr + len(payload)
    for r in mem._regions:
        if r.base <= addr and end <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"unmapped write at {addr:#x} (+{len(payload)})")


def _cta_map(B: int, cta_x: int, cta_y: int):
    """Mirror of paired reverse-causal CTA mapping in k_attn_gate_256_fa2_fp4_nope_32_sm70."""
    n_q = ((B - 1) >> 5) + 1
    G = n_q * 12
    g = cta_y * 12 + cta_x
    if g >= G:
        return None
    rev = G - 1 - g
    rem_tail = (G - 160) if G > 160 else 0
    paired = rem_tail + (g - 80)
    lin = paired if (80 <= g < 160) else rev
    q_blk = (lin * 0xAAAAAAAB) >> 35
    h = lin - q_blk * 12
    return q_blk, h


def _find_cta_for(B: int, target_q_blk: int, target_h: int):
    n_q = ((B - 1) >> 5) + 1
    for cy in range(n_q):
        for cx in range(12):
            if _cta_map(B, cx, cy) == (target_q_blk, target_h):
                return (cx, cy, 0)
    raise AssertionError(f"no CTA maps to (q_blk={target_q_blk}, h={target_h}) for B={B}")


def _rmsnorm_256(x, w):
    ss = sum(float(v) * float(v) for v in x)
    inv = 1.0 / math.sqrt(ss / 256.0 + 1e-6)
    return [float(x[d]) * inv * float(w[d]) for d in range(256)]


def _apply_rope64(x, cos32, sin32):
    out = list(x)
    for j in range(32):
        x0 = out[j]
        x1 = out[j + 32]
        c = cos32[j]
        s = sin32[j]
        out[j] = x0 * c - x1 * s
        out[j + 32] = x0 * s + x1 * c
    return out


def _rope64_f64(pos: int):
    cos32 = []
    sin32 = []
    for j in range(32):
        ang = (pos * INV_FREQ_64[j]) % (2.0 * math.pi)
        cos32.append(_f32(math.cos(ang)))
        sin32.append(_f32(math.sin(ang)))
    return cos32, sin32


def _sigmoid_f64(g: float) -> float:
    if g >= 0.0:
        z = math.exp(-g)
        return 1.0 / (1.0 + z)
    z = math.exp(g)
    return z / (1.0 + z)


def _ref_attn_gate_f64(
    q_raw,
    gate,
    q_norm,
    cos32,
    sin32,
    k_deq_rows,
    v_deq_rows,
    q_pos: int,
    kv_start: int,
    v_mu=None,
):
    qn = _apply_rope64(_rmsnorm_256(q_raw, q_norm), cos32, sin32)
    qs = [v * INV_SQRT_256 for v in qn]
    if q_pos < kv_start:
        return [0.0] * 256
    logits = [
        sum(qs[d] * k_deq_rows[p][d] for d in range(256))
        for p in range(kv_start, q_pos + 1)
    ]
    m = max(logits)
    exps = [math.exp(max(s - m, -150.0 * math.log(2.0))) for s in logits]
    inv_l = 1.0 / sum(exps)
    out = [0.0] * 256
    for idx, p in enumerate(range(kv_start, q_pos + 1)):
        w = exps[idx] * inv_l
        vr = v_deq_rows[p]
        for d in range(256):
            out[d] += w * vr[d]
    if v_mu is not None:
        for d in range(256):
            out[d] += float(v_mu[d])
    for d in range(256):
        out[d] *= _sigmoid_f64(float(gate[d]))
    return out


def _pack_cb_fp4(
    out_va: int,
    qg_va: int,
    qn_va: int,
    kr_q8_va: int,
    kr_sc_va: int,
    kn_fp4_va: int,
    kn_sc_va: int,
    v_fp4_va: int,
    v_sc_va: int,
    st_va: int,
    cos_va: int,
    sin_va: int,
    v_mu_va: int = 0,
    kv_start: int = 0,
) -> bytes:
    return struct.pack(
        "<QQQQQQQQQQQQQII",
        out_va, qg_va, qn_va,
        kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va, v_fp4_va, v_sc_va,
        st_va, cos_va, sin_va, v_mu_va, kv_start, 0,
    )


def _run_cta(kernels, name, cta_xyz, block, cb0_bytes, gmem, smem_size=0x8000):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    alloc_smem = max(smem_size, 256)
    smem = emu_sm70.SharedMemory(alloc_smem)
    sim = emu_sm70.Sm70Emulator(
        kernels[name].code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=alloc_smem,
    )
    res = sim.run_cta(block=block, ctaid=cta_xyz, smem=smem)
    return res, smem


def _load_test_kernels():
    """Locate ELF containing k_attn_gate_256_fa2_fp4_nope_32_sm70 (and optional ref kernels)."""
    tmpdir = None
    kernels = {}
    for env_key in ("VOLTASM_KERNELS_OBJ", "VOLTASM_FP4_PREFILL_OBJ"):
        val = os.environ.get(env_key)
        if val and Path(val).is_file():
            loaded = emu_sm70.load_elf_rodata_kernels(Path(val))
            kernels.update(loaded)
    default_obj = REPO_ROOT / "build" / "kernels_all_q38.o"
    if default_obj.is_file():
        loaded = emu_sm70.load_elf_rodata_kernels(default_obj)
        for name, k in loaded.items():
            kernels.setdefault(name, k)
    if KERNEL_NAME not in kernels and shutil.which("nasm"):
        tmpdir = tempfile.TemporaryDirectory(prefix="voltasm_fa2_fp4_")
        out_obj = Path(tmpdir.name) / "kernels_fa2_fp4_prefill_sm70.o"
        subprocess.run(
            [
                "nasm", "-Werror", "-f", "elf64",
                f"-I{REPO_ROOT / 'engine' / 'kernels'}",
                str(KERNEL_SRC),
                "-o", str(out_obj),
            ],
            check=True,
        )
        kernels.update(emu_sm70.load_elf_rodata_kernels(out_obj))
    return kernels, tmpdir


class TestFa2Fp4PrefillMathAndStatic(unittest.TestCase):
    def test_exhaustive_all_16_e2m1_nibbles_and_256_bytes_vs_pr7(self) -> None:
        """SWAR unpack matches OCP FP4-E2M1 table & PR7_UNPACK_FP4_BYTE_H2 bit-for-bit."""
        unit_sc = _f16_bits(1.0)
        # Verify all 16 single nibbles (including signed -0.0 = 0x8)
        for n in range(16):
            lo_bits, hi_bits = _swar_unpack_u32_fp4(n | (n << 4), unit_sc)[:2]
            exp_val = E2M1_TABLE[n]
            exp_bits = 0x8000 if n == 8 else _f16_bits(exp_val)
            self.assertEqual(lo_bits, exp_bits, f"lo nibble {n:#x}: got {lo_bits:#x} != {exp_bits:#x}")
            self.assertEqual(hi_bits, exp_bits, f"hi nibble {n:#x}: got {hi_bits:#x} != {exp_bits:#x}")

        # Verify all 256 packed bytes across representative normal & subnormal scales
        for sc_bits in (0x0000, 0x0001, 0x0200, 0x3C00, 0x4580, 0xBC00, 0x7154):
            for bv in range(256):
                q = bv | (((bv + 17) & 0xFF) << 8) | (((bv + 91) & 0xFF) << 16) | (((bv ^ 0xA5) & 0xFF) << 24)
                got = _swar_unpack_u32_fp4(q, sc_bits)
                for i in range(4):
                    bi = (q >> (i * 8)) & 0xFF
                    exp_lo, exp_hi = _pr7_unpack_byte_fp4(bi, sc_bits)
                    self.assertEqual((got[2 * i], got[2 * i + 1]), (exp_lo, exp_hi))

    def test_exhaustive_65536_f16_scale_clamp(self) -> None:
        """All 65,536 binary16 scale patterns stay finite after * 6.0 and preserve |sc|<=10912."""
        for bits in range(65536):
            c = _clamp_f16_scale_bits(bits)
            mag = bits & 0x7FFF
            if mag > F16_INF_BITS:
                self.assertEqual(c, 0, f"NaN {bits:#06x} should map to +0.0h")
            elif mag > F16_SC_MAX_BITS:
                self.assertEqual(c, (bits & 0x8000) | F16_SC_MAX_BITS)
            else:
                self.assertEqual(c, bits, f"in-range {bits:#06x} altered to {c:#06x}")
            prod = _f16_to_f32(c) * 6.0
            self.assertFalse(math.isnan(prod) or math.isinf(prod))
            self.assertLessEqual(abs(prod), 65504.0)

    def test_exhaustive_s8_rope_to_fp16_unpack_zero_rounding(self) -> None:
        """All 256 signed int8 values decode to exact q/128.0 via XOR 0x80 + 8.0h - 9.0h."""
        for q_s8 in range(-128, 128):
            u8 = (q_s8 & 0xFF) ^ 0x80
            h_biased = 0x4800 | u8
            val = _f16_to_f32(_f16_bits(_f16_to_f32(h_biased) - 9.0))
            self.assertEqual(val, q_s8 / 128.0, f"q_s8={q_s8}: got {val}")

    def test_paired_reverse_causal_cta_bijection(self) -> None:
        """Paired reverse-causal CTA schedule is a 1:1 bijection for odd & full B."""
        for B in (1, 7, 8, 9, 13, 31, 32, 33, 65, 192, 193, 256, 257, 416, 417, 480, 511, 512, 1024):
            n_q = ((B - 1) >> 5) + 1
            seen = set()
            for cy in range(n_q):
                for cx in range(12):
                    pair = _cta_map(B, cx, cy)
                    self.assertIsNotNone(pair)
                    self.assertNotIn(pair, seen, f"duplicate {pair} for B={B}")
                    seen.add(pair)
            expected = {(qb, h) for qb in range(n_q) for h in range(12)}
            self.assertEqual(seen, expected, f"bijection mismatch for B={B}")

    def test_source_sm70_invariants(self) -> None:
        """Standalone guard, exported symbol, engine wiring, 0 CRLF, 0 IMNMX, 0 barrier-6."""
        raw = KERNEL_SRC.read_bytes()
        self.assertNotIn(b"\r\n", raw, "CRLF detected in kernel source")
        src = raw.decode("utf-8")
        self.assertIn(f"global {KERNEL_NAME}", src)
        self.assertIn("%ifndef SASS_SM70_INC", src)
        self.assertNotRegex(src, r"\bIMNMX\b")
        self.assertNotRegex(src, r"CTRL_(?:WR|RD)(?:_WAIT)?\(\s*6\s*,")

        all_src = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")
        self.assertIn('%include "kernels_fa2_fp4_prefill_sm70.asm"', all_src)

        eng_src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        self.assertIn(f"extern {KERNEL_NAME}", eng_src)
        self.assertIn(f"EMIT_Q  {KERNEL_NAME}, 12, 1, 128, 128, 0x8000", eng_src)
        self.assertIn("mov     dword [rdx + 0x1c8], 0", eng_src)
        m_fp4 = re.search(r"\.fb_no_loop:.*?\.fb_no_fp4_chunk:", eng_src, re.S)
        self.assertIsNotNone(m_fp4)
        self.assertIn("cmp     r15d, 512", m_fp4.group(0))
        self.assertIn("mov     eax, 512", m_fp4.group(0))
        self.assertNotIn("mov     eax, 8", m_fp4.group(0))

        main_src = (REPO_ROOT / "engine/qwen38/main.asm").read_text(encoding="utf-8")
        m_pp = re.search(r"\.pp_sz2:.*?\.pp_sz3:", main_src, re.S)
        self.assertIsNotNone(m_pp)
        self.assertNotIn("mov     rax, 8", m_pp.group(0))

        srv_src = (REPO_ROOT / "engine/qwen38/serve_runtime.inc").read_text(encoding="utf-8")
        m_sho = re.search(r"\.sho_pp_c2:.*?\.sho_pp_go:", srv_src, re.S)
        self.assertIsNotNone(m_sho)
        self.assertNotIn("mov     eax, 8", m_sho.group(0))


class TestFa2Fp4PrefillSm70Emulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels, cls._tmpdir = _load_test_kernels()
        if KERNEL_NAME not in cls.kernels:
            raise unittest.SkipTest(
                "requires VOLTASM_KERNELS_OBJ / VOLTASM_FP4_PREFILL_OBJ, "
                "built build/kernels_all_q38.o, or nasm on PATH"
            )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def test_codec_roundtrip_hazards_audit_and_l0i_budget(self) -> None:
        """128-bit round-trip, 0 hazard findings, audit_blob pass, max reg <= 124, L0I$ < 768."""
        k = self.kernels[KERNEL_NAME]
        insns = list(codec.instructions(k.code, base=k.offset, arch="SM70"))
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=k.offset), k.code)

        findings = hazards.audit(insns)
        self.assertEqual(findings, [], f"unexpected hazard findings: {findings}")

        n_k, n_slots, _, _ = audit_sass_sm70.audit_blob(
            k.code, [(0, KERNEL_NAME)], disasm_mode="builtin"
        )
        self.assertEqual(n_k, 1)
        self.assertEqual(n_slots, len(insns))

        max_reg = max(
            int(m.group(1))
            for ins in insns
            for m in re.finditer(r"\bR(\d+)\b", ins.text("SM70"))
            if int(m.group(1)) < 255
        )
        self.assertLessEqual(max_reg, 124, f"max GP reg R{max_reg} exceeds 124 limit")

        max_loop_slots = 0
        for ins in insns:
            t = ins.text("SM70")
            if "BRA " in t or t.startswith("BRA "):
                m = re.search(r"0x([0-9a-fA-F]+)", t)
                if m:
                    tgt = int(m.group(1), 16)
                    if tgt < ins.pc:
                        span = (ins.pc - tgt) // 16 + 1
                        if span > 1:
                            max_loop_slots = max(max_loop_slots, span)
        self.assertGreater(max_loop_slots, 200, "expected outer KV loop back-edge")
        self.assertLess(max_loop_slots, 768, f"outer loop {max_loop_slots} slots >= 768 L0I$ cliff!")

    def test_all_16_e2m1_nibbles_live_in_k_nope_and_v(self) -> None:
        """Exercise all 16 E2M1 nibble values (incl. -0.0=0x8) in even & odd lanes across every g=32."""
        rng = random.Random(1001)
        B = 4
        q_norm = [_f32(1.0) for _ in range(256)]
        qg = [[0.0] * 6144 for _ in range(B)]
        for t in range(B):
            for h in (0, 6):
                for d in range(256):
                    qg[t][h * 512 + d] = _f32(rng.uniform(-0.8, 0.8))
                    qg[t][h * 512 + 256 + d] = _f32(rng.uniform(-1.0, 1.5))

        cos_tbl = [[_f32(1.0)] * 32 for _ in range(B)]
        sin_tbl = [[_f32(0.0)] * 32 for _ in range(B)]

        kr_q8 = bytearray(B * 128)
        kr_sc = bytearray(B * 8)
        kn_fp4 = bytearray(B * 192)
        kn_sc = bytearray(B * 24)
        v_fp4 = bytearray(B * 256)
        v_sc = bytearray(B * 32)
        k_deq = [{}, {}]
        v_deq = [{}, {}]

        for p in range(B):
            for kh in range(2):
                rq = [((d * 7 + p * 13 + kh * 31) % 255) - 127 for d in range(64)]
                rs = _f32(0.004 * (p + 1) * (1.0 + 0.25 * kh))
                struct.pack_into("<64b", kr_q8, p * 128 + kh * 64, *rq)
                struct.pack_into("<f", kr_sc, p * 8 + kh * 4, rs)

                # Pack every nibble 0..15 in both lo (even dim) and hi (odd dim) positions
                kn_bytes = bytearray(96)
                kn_scales = []
                for ng in range(6):
                    sc_bits = _f16_bits(0.05 + 0.015 * ((ng + p + kh) % 6))
                    kn_scales.append(sc_bits)
                    for b in range(16):
                        lo = (b + ng + p) & 0xF
                        hi = (15 - b + ng + kh) & 0xF
                        kn_bytes[ng * 16 + b] = lo | (hi << 4)
                kn_fp4[p * 192 + kh * 96 : p * 192 + (kh + 1) * 96] = kn_bytes
                struct.pack_into("<6H", kn_sc, p * 24 + kh * 12, *kn_scales)

                vb = bytearray(128)
                v_scales = []
                for g in range(8):
                    sc_bits = _f16_bits(0.04 + 0.012 * ((g + p * 2 + kh) % 8))
                    v_scales.append(sc_bits)
                    for b in range(16):
                        lo = (b + g * 3 + kh) & 0xF
                        hi = (b * 5 + g + p) & 0xF
                        vb[g * 16 + b] = lo | (hi << 4)
                v_fp4[p * 256 + kh * 128 : p * 256 + (kh + 1) * 128] = vb
                struct.pack_into("<8H", v_sc, p * 32 + kh * 16, *v_scales)

                k_deq[kh][p] = _dequant_k_fp4_nope_f64(rq, rs, bytes(kn_bytes), kn_scales)
                v_deq[kh][p] = _dequant_v_fp4_f64(bytes(vb), v_scales)

        mem = emu_sm70.GlobalMemory()
        out_va, qg_va, qn_va = 0x100000, 0x200000, 0x300000
        krq_va, krs_va = 0x310000, 0x320000
        knf_va, kns_va = 0x330000, 0x340000
        vf_va, vs_va = 0x350000, 0x360000
        st_va, cos_va, sin_va = 0x370000, 0x380000, 0x390000
        mem.map_region(out_va, 32 * 12 * 256 * 2)
        mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for r in qg for x in r]), readonly=True)
        mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
        mem.map_region(krq_va, bytes(kr_q8), readonly=True)
        mem.map_region(krs_va, bytes(kr_sc), readonly=True)
        mem.map_region(knf_va, bytes(kn_fp4), readonly=True)
        mem.map_region(kns_va, bytes(kn_sc), readonly=True)
        mem.map_region(vf_va, bytes(v_fp4), readonly=True)
        mem.map_region(vs_va, bytes(v_sc), readonly=True)
        st = bytearray(256)
        struct.pack_into("<I", st, 16, B)
        mem.map_region(st_va, bytes(st), readonly=True)
        mem.map_region(cos_va, struct.pack(f"<{B * 32}f", *[x for r in cos_tbl for x in r]), readonly=True)
        mem.map_region(sin_va, struct.pack(f"<{B * 32}f", *[x for r in sin_tbl for x in r]), readonly=True)

        cb = _pack_cb_fp4(
            out_va, qg_va, qn_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
            st_va, cos_va, sin_va, v_mu_va=0, kv_start=0,
        )
        max_err = 0.0
        for h in (0, 6):
            kh = 1 if h >= 6 else 0
            _, smem = _run_cta(self.kernels, KERNEL_NAME, _find_cta_for(B, 0, h), (128, 1, 1), cb, mem, 0x8000)
            self.assertEqual(smem.bank_conflicts, 0, f"expected 0 SMEM bank conflicts, got {smem.bank_conflicts}")
            for t in range(B):
                off = (t * 3072 + h * 256) * 2
                got = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + off, 512))]
                ref = _ref_attn_gate_f64(
                    qg[t][h * 512 : h * 512 + 256],
                    qg[t][h * 512 + 256 : h * 512 + 512],
                    q_norm, cos_tbl[t], sin_tbl[t],
                    k_deq[kh], v_deq[kh], q_pos=t, kv_start=0,
                )
                for d in range(256):
                    max_err = max(max_err, abs(got[d] - ref[d]))
        self.assertLessEqual(max_err, 1.0e-3, f"all-16-E2M1 max_err={max_err:.4e}")

    def test_e2e_pack_and_cross_check_flash_decode_uncentered_and_centered(self) -> None:
        """Cross-check vs k_pr7_kv_pack_fp4_nope_sm70 + k_pr7_flash_decode_q8rope_fp4nope_sm70
        + k_flash_decode_q8_0_64_red_sm70 + FP64 ref for v_mu == 0 AND v_mu != 0."""
        has_ref = all(
            n in self.kernels
            for n in (
                "k_pr7_kv_pack_fp4_nope_sm70",
                "k_pr7_flash_decode_q8rope_fp4nope_sm70",
                "k_flash_decode_q8_0_64_red_sm70",
            )
        )
        rng = random.Random(1002)
        B = 8
        q_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]
        k_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]
        k_raw = [[[_f32(rng.uniform(-1.0, 1.0)) for _ in range(256)] for _ in range(2)] for _ in range(B)]
        v_res = [[[_f32(rng.uniform(-0.8, 0.8)) for _ in range(256)] for _ in range(2)] for _ in range(B)]
        qg = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(6144)] for _ in range(B)]
        cos_tbl, sin_tbl = zip(*[_rope64_f64(p) for p in range(B)])

        mu_mod = [
            [_f32(rng.uniform(-0.6, 0.6)) for _ in range(256)],
            [_f32(rng.uniform(-0.6, 0.6)) for _ in range(256)],
        ]
        # Deep-layer large per-head channel means (L59/L63 regime)
        mu_big = [
            [_f32(-40.0 if d == 0 else 24.0 if d == 17 else rng.uniform(-5.0, 5.0)) for d in range(256)],
            [_f32(28.0 if d == 0 else -35.0 if d == 17 else rng.uniform(-5.0, 5.0)) for d in range(256)],
        ]

        for mode, mu_pair, abs_tol, rel_tol in (
            ("uncentered", None, 1.0e-3, None),
            ("centered_mod", mu_mod, 1.0e-3, None),
            ("centered_big", mu_big, None, 1.5e-3),
        ):
            v_in = [
                [
                    [_f32(v_res[t][kh][d] + (mu_pair[kh][d] if mu_pair is not None else 0.0)) for d in range(256)]
                    for kh in range(2)
                ]
                for t in range(B)
            ]
            mem = emu_sm70.GlobalMemory()
            out_va, out_fd_va, qg_va, qf_va = 0x100000, 0x180000, 0x200000, 0x280000
            qn_va, kn_va, kin_va, vin_va = 0x300000, 0x310000, 0x320000, 0x340000
            krq_va, krs_va = 0x400000, 0x410000
            knf_va, kns_va = 0x420000, 0x430000
            vf_va, vs_va = 0x440000, 0x450000
            st_va, cos_va, sin_va = 0x460000, 0x470000, 0x480000
            mu_va = 0x490000 if mu_pair is not None else 0
            sk_va = 0x500000

            canary = 0x7B1D
            mem.map_region(out_va, struct.pack(f"<{32 * 12 * 256}H", *([canary] * (32 * 12 * 256))))
            mem.map_region(out_fd_va, B * 12 * 256 * 2)
            mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for r in qg for x in r]), readonly=True)
            mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
            mem.map_region(kn_va, struct.pack("<256f", *k_norm), readonly=True)
            mem.map_region(
                kin_va,
                struct.pack(f"<{B * 512}f", *[x for t in range(B) for kh in range(2) for x in k_raw[t][kh]]),
                readonly=True,
            )
            mem.map_region(
                vin_va,
                struct.pack(f"<{B * 512}f", *[x for t in range(B) for kh in range(2) for x in v_in[t][kh]]),
                readonly=True,
            )
            mem.map_region(krq_va, B * 128)
            mem.map_region(krs_va, B * 8)
            mem.map_region(knf_va, B * 192)
            mem.map_region(kns_va, B * 24)
            mem.map_region(vf_va, B * 256)
            mem.map_region(vs_va, B * 32)
            st = bytearray(256)
            struct.pack_into("<I", st, 16, B)
            mem.map_region(st_va, bytes(st), readonly=True)
            mem.map_region(cos_va, struct.pack(f"<{B * 32}f", *[x for r in cos_tbl for x in r]), readonly=True)
            mem.map_region(sin_va, struct.pack(f"<{B * 32}f", *[x for r in sin_tbl for x in r]), readonly=True)
            if mu_pair is not None:
                mem.map_region(mu_va, struct.pack("<512f", *(mu_pair[0] + mu_pair[1])), readonly=True)

            if has_ref:
                cb_pk = struct.pack(
                    "<QQQQQQQQQIIQQQQ",
                    kin_va, vin_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
                    st_va, 0, 0, kn_va, cos_va, sin_va, mu_va,
                )
                for t in range(B):
                    for kh in range(2):
                        _run_cta(
                            self.kernels, "k_pr7_kv_pack_fp4_nope_sm70",
                            (kh, t, 0), (256, 1, 1), cb_pk, mem, 0x400,
                        )
            else:
                for t in range(B):
                    for kh in range(2):
                        kn = _apply_rope64(_rmsnorm_256(k_raw[t][kh], k_norm), cos_tbl[t], sin_tbl[t])
                        rq, rs, knb, kns = _quant_k_fp4_nope(kn)
                        vb, vs = _quant_v_fp4(v_in[t][kh], mu_pair[kh] if mu_pair is not None else None)
                        _gmem_write(mem, krq_va + t * 128 + kh * 64, struct.pack("<64b", *rq))
                        _gmem_write(mem, krs_va + t * 8 + kh * 4, struct.pack("<f", rs))
                        _gmem_write(mem, knf_va + t * 192 + kh * 96, knb)
                        _gmem_write(mem, kns_va + t * 24 + kh * 12, struct.pack("<6H", *kns))
                        _gmem_write(mem, vf_va + t * 256 + kh * 128, vb)
                        _gmem_write(mem, vs_va + t * 32 + kh * 16, struct.pack("<8H", *vs))

            k_deq = [{}, {}]
            v_deq = [{}, {}]
            for p in range(B):
                for kh in range(2):
                    rq = struct.unpack("<64b", mem.read_raw(krq_va + p * 128 + kh * 64, 64))
                    rs = struct.unpack("<f", mem.read_raw(krs_va + p * 8 + kh * 4, 4))[0]
                    knb = mem.read_raw(knf_va + p * 192 + kh * 96, 96)
                    kns = struct.unpack("<6H", mem.read_raw(kns_va + p * 24 + kh * 12, 12))
                    vb = mem.read_raw(vf_va + p * 256 + kh * 128, 128)
                    vs = struct.unpack("<8H", mem.read_raw(vs_va + p * 32 + kh * 16, 16))
                    k_deq[kh][p] = _dequant_k_fp4_nope_f64(rq, rs, knb, kns)
                    v_deq[kh][p] = _dequant_v_fp4_f64(vb, vs)

            # Prepare normed+RoPE Q for FlashDecode cross-check
            if has_ref:
                split_k = 1
                mem.map_region(sk_va, split_k * (98304 + 96 * 8))
                qf_flat = [0.0] * (B * 12 * 256)
                for t in range(B):
                    for h in (0, 5, 6, 11):
                        qn = _apply_rope64(
                            _rmsnorm_256(qg[t][h * 512 : h * 512 + 256], q_norm),
                            cos_tbl[t], sin_tbl[t],
                        )
                        base = t * 3072 + h * 256
                        qf_flat[base : base + 256] = [_f32(v) for v in qn]
                mem.map_region(qf_va, struct.pack(f"<{len(qf_flat)}f", *qf_flat), readonly=True)
                cb_fd = struct.pack(
                    "<QQQQQQQQQIII",
                    sk_va, qf_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
                    st_va, split_k, 0, 0,
                )
                cb_red = struct.pack(
                    "<QQQQIIIIQ",
                    out_fd_va, sk_va, qg_va, st_va, split_k, 0, 0, 0, mu_va,
                )

            cb_fa2 = _pack_cb_fp4(
                out_va, qg_va, qn_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
                st_va, cos_va, sin_va, v_mu_va=mu_va, kv_start=0,
            )

            max_err_f64 = 0.0
            max_rel_f64 = 0.0
            max_err_fd = 0.0
            max_rel_fd = 0.0
            for h in (0, 5, 6, 11):
                kh = 1 if h >= 6 else 0
                _run_cta(self.kernels, KERNEL_NAME, _find_cta_for(B, 0, h), (128, 1, 1), cb_fa2, mem, 0x8000)
                if has_ref:
                    _run_cta(
                        self.kernels, "k_pr7_flash_decode_q8rope_fp4nope_sm70",
                        (h, 0, 0), (32, 1, 1), cb_fd, mem, 0,
                    )
                    for t in range(B):
                        _run_cta(
                            self.kernels, "k_flash_decode_q8_0_64_red_sm70",
                            (h, t, 0), (32, 1, 1), cb_red, mem, 0,
                        )
                for t in range(B):
                    off = (t * 3072 + h * 256) * 2
                    got = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + off, 512))]
                    ref = _ref_attn_gate_f64(
                        qg[t][h * 512 : h * 512 + 256],
                        qg[t][h * 512 + 256 : h * 512 + 512],
                        q_norm, cos_tbl[t], sin_tbl[t],
                        k_deq[kh], v_deq[kh], q_pos=t, kv_start=0,
                        v_mu=mu_pair[kh] if mu_pair is not None else None,
                    )
                    fd = (
                        [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_fd_va + off, 512))]
                        if has_ref else None
                    )
                    for d in range(256):
                        self.assertFalse(math.isnan(got[d]) or math.isinf(got[d]))
                        e_f64 = abs(got[d] - ref[d])
                        max_err_f64 = max(max_err_f64, e_f64)
                        max_rel_f64 = max(max_rel_f64, e_f64 / max(1.0, abs(ref[d])))
                        if fd is not None:
                            e_fd = abs(got[d] - fd[d])
                            max_err_fd = max(max_err_fd, e_fd)
                            max_rel_fd = max(max_rel_fd, e_fd / max(1.0, abs(fd[d])))
                # Canary preserved on rows B..31
                for t in range(B, 32):
                    off = (t * 3072 + h * 256) * 2
                    bits = struct.unpack("<256H", mem.read_raw(out_va + off, 512))
                    self.assertTrue(all(b == canary for b in bits), f"OOB write t={t}, h={h}")

            if abs_tol is not None:
                self.assertLessEqual(max_err_f64, abs_tol, f"{mode}: max_err_f64={max_err_f64:.4e}")
                if has_ref:
                    self.assertLessEqual(max_err_fd, abs_tol, f"{mode}: max_err_fd={max_err_fd:.4e}")
            else:
                self.assertLessEqual(max_rel_f64, rel_tol, f"{mode}: max_rel_f64={max_rel_f64:.4e}")
                if has_ref:
                    self.assertLessEqual(max_rel_fd, rel_tol, f"{mode}: max_rel_fd={max_rel_fd:.4e}")

    def test_pos0_odd_tail_b13_and_multitile_pos37_b35(self) -> None:
        """pos=0 B=13 odd tail AND multi-tile pos=37 B=35 (3 Bc=32 tiles, half-1 skip, canary)."""
        rng = random.Random(1003)
        for start_pos, B, targets, use_mu in (
            (0, 13, ((0, 0), (0, 5), (0, 6), (0, 11)), False),
            (0, 13, ((0, 3), (0, 8)), True),
            (37, 35, ((0, 2), (1, 9)), False),
            (37, 35, ((0, 4), (1, 10)), True),
        ):
            kv_len = start_pos + B
            n_q_pad = (((B - 1) >> 5) + 1) * 32
            q_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]
            qg = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(6144)] for _ in range(B)]
            cos_tbl, sin_tbl = zip(*[_rope64_f64(p) for p in range(kv_len)])
            mu_pair = (
                [[_f32(rng.uniform(-0.5, 0.5)) for _ in range(256)] for _ in range(2)]
                if use_mu else None
            )

            kr_q8 = bytearray(kv_len * 128)
            kr_sc = bytearray(kv_len * 8)
            kn_fp4 = bytearray(kv_len * 192)
            kn_sc = bytearray(kv_len * 24)
            v_fp4 = bytearray(kv_len * 256)
            v_sc = bytearray(kv_len * 32)
            k_deq = [{}, {}]
            v_deq = [{}, {}]
            for p in range(kv_len):
                for kh in range(2):
                    rq, rs, knb, kns = _quant_k_fp4_nope([rng.uniform(-1.0, 1.0) for _ in range(256)])
                    vb, vs = _quant_v_fp4([rng.uniform(-0.8, 0.8) for _ in range(256)])
                    struct.pack_into("<64b", kr_q8, p * 128 + kh * 64, *rq)
                    struct.pack_into("<f", kr_sc, p * 8 + kh * 4, rs)
                    kn_fp4[p * 192 + kh * 96 : p * 192 + (kh + 1) * 96] = knb
                    struct.pack_into("<6H", kn_sc, p * 24 + kh * 12, *kns)
                    v_fp4[p * 256 + kh * 128 : p * 256 + (kh + 1) * 128] = vb
                    struct.pack_into("<8H", v_sc, p * 32 + kh * 16, *vs)
                    k_deq[kh][p] = _dequant_k_fp4_nope_f64(rq, rs, knb, kns)
                    v_deq[kh][p] = _dequant_v_fp4_f64(vb, vs)

            mem = emu_sm70.GlobalMemory()
            out_va, qg_va, qn_va = 0x100000, 0x200000, 0x400000
            krq_va, krs_va = 0x410000, 0x420000
            knf_va, kns_va = 0x430000, 0x440000
            vf_va, vs_va = 0x450000, 0x460000
            st_va, cos_va, sin_va = 0x470000, 0x480000, 0x490000
            mu_va = 0x4A0000 if use_mu else 0

            canary = 0x5A3C
            mem.map_region(out_va, struct.pack(f"<{n_q_pad * 12 * 256}H", *([canary] * (n_q_pad * 12 * 256))))
            mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for r in qg for x in r]), readonly=True)
            mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
            mem.map_region(krq_va, bytes(kr_q8), readonly=True)
            mem.map_region(krs_va, bytes(kr_sc), readonly=True)
            mem.map_region(knf_va, bytes(kn_fp4), readonly=True)
            mem.map_region(kns_va, bytes(kn_sc), readonly=True)
            mem.map_region(vf_va, bytes(v_fp4), readonly=True)
            mem.map_region(vs_va, bytes(v_sc), readonly=True)
            st = bytearray(256)
            struct.pack_into("<I", st, 0, start_pos)
            struct.pack_into("<I", st, 16, B)
            mem.map_region(st_va, bytes(st), readonly=True)
            mem.map_region(cos_va, struct.pack(f"<{kv_len * 32}f", *[x for r in cos_tbl for x in r]), readonly=True)
            mem.map_region(sin_va, struct.pack(f"<{kv_len * 32}f", *[x for r in sin_tbl for x in r]), readonly=True)
            if use_mu:
                mem.map_region(mu_va, struct.pack("<512f", *(mu_pair[0] + mu_pair[1])), readonly=True)

            cb = _pack_cb_fp4(
                out_va, qg_va, qn_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
                st_va, cos_va, sin_va, v_mu_va=mu_va, kv_start=0,
            )
            max_err = 0.0
            for q_blk, h in targets:
                kh = 1 if h >= 6 else 0
                _run_cta(self.kernels, KERNEL_NAME, _find_cta_for(B, q_blk, h), (128, 1, 1), cb, mem, 0x8000)
                r_lo = q_blk * 32
                r_hi = min(r_lo + 32, B)
                for t in range(r_lo, r_hi):
                    off = (t * 3072 + h * 256) * 2
                    got = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + off, 512))]
                    ref = _ref_attn_gate_f64(
                        qg[t][h * 512 : h * 512 + 256],
                        qg[t][h * 512 + 256 : h * 512 + 512],
                        q_norm, cos_tbl[start_pos + t], sin_tbl[start_pos + t],
                        k_deq[kh], v_deq[kh], q_pos=start_pos + t, kv_start=0,
                        v_mu=mu_pair[kh] if use_mu else None,
                    )
                    for d in range(256):
                        max_err = max(max_err, abs(got[d] - ref[d]))
                for t in range(r_hi, r_lo + 32):
                    off = (t * 3072 + h * 256) * 2
                    bits = struct.unpack("<256H", mem.read_raw(out_va + off, 512))
                    self.assertTrue(all(b == canary for b in bits), f"OOB write pos={start_pos} B={B} t={t}")
            self.assertLessEqual(
                max_err, 1.0e-3,
                f"pos={start_pos} B={B} mu={use_mu}: max_err={max_err:.4e}",
            )

    def test_high_context_512k_and_4gib_va_wrap(self) -> None:
        """Verify 64-bit IMAD.WIDE addressing at pos=4096, 11005, 262143, 524287 crossing 4 GiB VA."""
        rng = random.Random(1004)
        cases = [
            # (start_pos, B, kv_win, q_blk, h, cross_4g, use_mu)
            (4096,   13,  36, 0,  1, False, False),
            (11005,  257, 36, 8,  7, True,  True),   # odd B=257 tail crossing 0x1_0000_0000
            (262143, 1,   35, 0,  4, True,  False),  # final token of 256K crossing 4 GiB
            (524287, 1,   35, 0, 11, True,  True),   # final token of 512K crossing 4 GiB + v_mu!
            (523776, 511, 36, 15, 6, True,  False),  # odd B=511 tail @ 512K crossing 4 GiB!
        ]
        q_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]

        for start_pos, B, kv_win, q_blk, h, cross_4g, use_mu in cases:
            kh = 1 if h >= 6 else 0
            r_lo = q_blk * 32
            r_hi = min(r_lo + 32, B)
            kv_start = start_pos + r_lo - kv_win
            kv_end = start_pos + r_hi
            n_kv = kv_end - kv_start

            kr_q8 = bytearray(n_kv * 128)
            kr_sc = bytearray(n_kv * 8)
            kn_fp4 = bytearray(n_kv * 192)
            kn_sc = bytearray(n_kv * 24)
            v_fp4 = bytearray(n_kv * 256)
            v_sc = bytearray(n_kv * 32)
            k_deq = {}
            v_deq = {}
            for i in range(n_kv):
                p = kv_start + i
                rq, rs, knb, kns = _quant_k_fp4_nope([rng.uniform(-1.0, 1.0) for _ in range(256)])
                vb, vs = _quant_v_fp4([rng.uniform(-0.8, 0.8) for _ in range(256)])
                struct.pack_into("<64b", kr_q8, i * 128 + kh * 64, *rq)
                struct.pack_into("<f", kr_sc, i * 8 + kh * 4, rs)
                kn_fp4[i * 192 + kh * 96 : i * 192 + (kh + 1) * 96] = knb
                struct.pack_into("<6H", kn_sc, i * 24 + kh * 12, *kns)
                v_fp4[i * 256 + kh * 128 : i * 256 + (kh + 1) * 128] = vb
                struct.pack_into("<8H", v_sc, i * 32 + kh * 16, *vs)
                k_deq[p] = _dequant_k_fp4_nope_f64(rq, rs, knb, kns)
                v_deq[p] = _dequant_v_fp4_f64(vb, vs)

            n_q_rows = r_hi - r_lo
            qg_rows = [[_f32(rng.uniform(-1.0, 1.0)) for _ in range(512)] for _ in range(n_q_rows)]
            qg_slice = bytearray(n_q_rows * 24576)
            cos_slice = bytearray(n_q_rows * 128)
            sin_slice = bytearray(n_q_rows * 128)
            cos_map, sin_map = {}, {}
            for i in range(n_q_rows):
                p = start_pos + r_lo + i
                struct.pack_into("<512f", qg_slice, i * 24576 + h * 2048, *qg_rows[i])
                c, s = _rope64_f64(p)
                cos_map[p], sin_map[p] = c, s
                struct.pack_into("<32f", cos_slice, i * 128, *c)
                struct.pack_into("<32f", sin_slice, i * 128, *s)

            # Straddle 4 GiB (2^32) boundaries on EVERY single KV buffer & RoPE table
            if cross_4g:
                krq_base = 0x0_FFFF_FF00 - kv_start * 128
                krs_base = 0x1_FFFF_FFF0 - kv_start * 8
                knf_base = 0x2_FFFF_FE80 - kv_start * 192
                kns_base = 0x3_FFFF_FFD0 - kv_start * 24
                vf_base  = 0x4_FFFF_FE00 - kv_start * 256
                vs_base  = 0x5_FFFF_FFC0 - kv_start * 32
                cos_base = 0x6_FFFF_FF80 - (start_pos + r_lo) * 128
                sin_base = 0x7_FFFF_FF80 - (start_pos + r_lo) * 128
            else:
                krq_base = 0x0100_0000
                krs_base = 0x0800_0000
                knf_base = 0x1000_0000
                kns_base = 0x1800_0000
                vf_base  = 0x2000_0000
                vs_base  = 0x2800_0000
                cos_base = 0x7000_0000
                sin_base = 0x7800_0000

            out_base = 0x4000_0000
            qg_base = 0x5000_0000
            qn_va = 0x6000_0000
            st_va = 0x6001_0000
            mu_va = 0x8_FFFF_FC00 if (use_mu and cross_4g) else (0x6002_0000 if use_mu else 0)
            mu_pair = (
                [[_f32(rng.uniform(-0.5, 0.5)) for _ in range(256)] for _ in range(2)]
                if use_mu else None
            )

            mem = emu_sm70.GlobalMemory()
            mem.map_region(krq_base + kv_start * 128, bytes(kr_q8), readonly=True)
            mem.map_region(krs_base + kv_start * 8, bytes(kr_sc), readonly=True)
            mem.map_region(knf_base + kv_start * 192, bytes(kn_fp4), readonly=True)
            mem.map_region(kns_base + kv_start * 24, bytes(kn_sc), readonly=True)
            mem.map_region(vf_base + kv_start * 256, bytes(v_fp4), readonly=True)
            mem.map_region(vs_base + kv_start * 32, bytes(v_sc), readonly=True)
            mem.map_region(cos_base + (start_pos + r_lo) * 128, bytes(cos_slice), readonly=True)
            mem.map_region(sin_base + (start_pos + r_lo) * 128, bytes(sin_slice), readonly=True)
            mem.map_region(out_base + r_lo * 6144, n_q_rows * 6144)
            mem.map_region(qg_base + r_lo * 24576, bytes(qg_slice), readonly=True)
            mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
            st = bytearray(256)
            struct.pack_into("<I", st, 0, start_pos)
            struct.pack_into("<I", st, 16, B)
            mem.map_region(st_va, bytes(st), readonly=True)
            if use_mu:
                mem.map_region(mu_va, struct.pack("<512f", *(mu_pair[0] + mu_pair[1])), readonly=True)

            cb = _pack_cb_fp4(
                out_base, qg_base, qn_va,
                krq_base, krs_base, knf_base, kns_base, vf_base, vs_base,
                st_va, cos_base, sin_base, v_mu_va=mu_va, kv_start=kv_start,
            )
            _run_cta(self.kernels, KERNEL_NAME, _find_cta_for(B, q_blk, h), (128, 1, 1), cb, mem, 0x8000)

            max_err = 0.0
            for i in range(n_q_rows):
                t = r_lo + i
                p = start_pos + t
                off = out_base + (t * 3072 + h * 256) * 2
                got = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(off, 512))]
                ref = _ref_attn_gate_f64(
                    qg_rows[i][:256], qg_rows[i][256:], q_norm,
                    cos_map[p], sin_map[p], k_deq, v_deq, q_pos=p, kv_start=kv_start,
                    v_mu=mu_pair[kh] if use_mu else None,
                )
                for d in range(256):
                    self.assertFalse(math.isnan(got[d]) or math.isinf(got[d]))
                    max_err = max(max_err, abs(got[d] - ref[d]))
            self.assertLessEqual(
                max_err, 1.0e-3,
                f"pos={start_pos} B={B} q_blk={q_blk} h={h} wrap={cross_4g} mu={use_mu}: max_err={max_err:.4e}",
            )

    def test_extreme_logits_scales_nan_gates_and_empty_guards(self) -> None:
        """Zero/subnormal/huge-clamped/NaN scales, extreme logits & gates, B=0 & empty+mu guards."""
        B = 4
        q_norm = [1.0] * 256
        qg = [[0.0] * 6144 for _ in range(B)]
        gates = [-100.0, 0.0, 100.0, 0.5]
        for t in range(B):
            for d in range(256):
                qg[t][d] = 1.0 if (d % 2 == 0) else -1.0
                qg[t][256 + d] = gates[t]

        cos_tbl = [[1.0] * 32 for _ in range(B)]
        sin_tbl = [[0.0] * 32 for _ in range(B)]
        mu = [0.25 if (d < 128) else -0.5 for d in range(256)] + [0.0] * 256

        kr_q8 = bytearray(B * 128)
        kr_sc = bytearray(B * 8)
        kn_fp4 = bytearray(B * 192)
        kn_sc = bytearray(B * 24)
        v_fp4 = bytearray(B * 256)
        v_sc = bytearray(B * 32)

        # p=0: NaN scales on BOTH K-RoPE (f32 qNaN) and K-NoPE / V (f16 qNaN) -> sanitized to 0!
        for b in range(64):
            kr_q8[0 * 128 + b] = 127
        struct.pack_into("<I", kr_sc, 0, 0x7FC00000)
        for b in range(96):
            kn_fp4[0 * 192 + b] = 0x77
        struct.pack_into("<6H", kn_sc, 0, *([0x7E00] * 6))
        for b in range(128):
            v_fp4[0 * 256 + b] = 0x77
        struct.pack_into("<8H", v_sc, 0, *([0x7E00] * 8))

        # p=1: tiny subnormal FP16 scale (0x0010)
        for d in range(64):
            struct.pack_into("<b", kr_q8, 1 * 128 + d, 127 if (d % 2 == 0) else -127)
        struct.pack_into("<f", kr_sc, 1 * 8, 1e-4 / 127.0)
        for b in range(96):
            kn_fp4[1 * 192 + b] = 0xF7  # lo=+6, hi=-6
        struct.pack_into("<6H", kn_sc, 1 * 24, *([0x0010] * 6))
        for b in range(128):
            v_fp4[1 * 256 + b] = 0x44   # lo=+2, hi=+2
        struct.pack_into("<8H", v_sc, 1 * 32, *([0x0010] * 8))

        # p=2: huge positive logit (+300+) with exact V = {+2.0 (d<128), -1.0 (d>=128)}
        for d in range(64):
            struct.pack_into("<b", kr_q8, 2 * 128 + d, 127 if (d % 2 == 0) else -127)
        struct.pack_into("<f", kr_sc, 2 * 8, 0.15)
        for b in range(96):
            kn_fp4[2 * 192 + b] = 0xF7  # lo=+6, hi=-6 (aligned with q = +1,-1)
        struct.pack_into("<6H", kn_sc, 2 * 24, *([_f16_bits(4.0)] * 6))
        for b in range(64):
            v_fp4[2 * 256 + b] = 0x44   # +2.0 * 1.0 = +2.0
        for b in range(64, 128):
            v_fp4[2 * 256 + b] = 0xAA   # -1.0 * 1.0 = -1.0
        struct.pack_into("<8H", v_sc, 2 * 32, *([_f16_bits(1.0)] * 8))

        # p=3: huge negative logit with overflow-clamped scales (f32 1e6, f16 0x7BFF=65504 & +Inf)
        for d in range(64):
            struct.pack_into("<b", kr_q8, 3 * 128 + d, -127 if (d % 2 == 0) else 127)
        struct.pack_into("<f", kr_sc, 3 * 8, 1e6)
        for b in range(96):
            kn_fp4[3 * 192 + b] = 0x7F  # lo=-6, hi=+6 (anti-aligned with q = +1,-1)
        struct.pack_into("<6H", kn_sc, 3 * 24, *([0x7BFF, 0x7C00, 0x7BFF, 0x7C00, 0x7BFF, 0x7C00]))
        for b in range(128):
            v_fp4[3 * 256 + b] = 0x77
        struct.pack_into("<8H", v_sc, 3 * 32, *([0x7BFF] * 8))

        mem = emu_sm70.GlobalMemory()
        out_va, qg_va, qn_va = 0x100000, 0x200000, 0x300000
        krq_va, krs_va = 0x310000, 0x320000
        knf_va, kns_va = 0x330000, 0x340000
        vf_va, vs_va = 0x350000, 0x360000
        st_va, cos_va, sin_va, mu_va = 0x370000, 0x380000, 0x390000, 0x3A0000

        canary = 0x3C3C
        mem.map_region(out_va, struct.pack(f"<{B * 3072}H", *([canary] * (B * 3072))))
        mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for r in qg for x in r]), readonly=True)
        mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
        mem.map_region(krq_va, bytes(kr_q8), readonly=True)
        mem.map_region(krs_va, bytes(kr_sc), readonly=True)
        mem.map_region(knf_va, bytes(kn_fp4), readonly=True)
        mem.map_region(kns_va, bytes(kn_sc), readonly=True)
        mem.map_region(vf_va, bytes(v_fp4), readonly=True)
        mem.map_region(vs_va, bytes(v_sc), readonly=True)
        mem.map_region(st_va, 256)
        mem.map_region(cos_va, struct.pack(f"<{B * 32}f", *[x for r in cos_tbl for x in r]), readonly=True)
        mem.map_region(sin_va, struct.pack(f"<{B * 32}f", *[x for r in sin_tbl for x in r]), readonly=True)
        mem.map_region(mu_va, struct.pack("<512f", *mu), readonly=True)

        # (a) B == 0 early exit preserves canary
        _gmem_write(mem, st_va, struct.pack("<IIIII", 0, 0, 0, 0, 0))
        cb = _pack_cb_fp4(
            out_va, qg_va, qn_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
            st_va, cos_va, sin_va, v_mu_va=mu_va, kv_start=0,
        )
        _run_cta(self.kernels, KERNEL_NAME, (0, 0, 0), (128, 1, 1), cb, mem, 0x8000)
        self.assertEqual(struct.unpack("<H", mem.read_raw(out_va, 2))[0], canary)

        # (b) Empty range (kv_start_imm=16 > max_kv_cta=3) stores exact 0.0h EVEN with v_mu != 0!
        _gmem_write(mem, st_va, struct.pack("<IIIII", 0, 0, 0, 0, B))
        cb_empty = _pack_cb_fp4(
            out_va, qg_va, qn_va, krq_va, krs_va, knf_va, kns_va, vf_va, vs_va,
            st_va, cos_va, sin_va, v_mu_va=mu_va, kv_start=16,
        )
        cta = _find_cta_for(B, 0, 0)
        _run_cta(self.kernels, KERNEL_NAME, cta, (128, 1, 1), cb_empty, mem, 0x8000)
        for t in range(B):
            vals = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + t * 6144, 512))]
            self.assertTrue(all(v == 0.0 for v in vals), f"expected exact 0.0 for empty range row {t}")

        # (c) Extreme logits / NaN & clamped scales / extreme gates WITH v_mu != 0
        _run_cta(self.kernels, KERNEL_NAME, cta, (128, 1, 1), cb, mem, 0x8000)
        for t in range(B):
            vals = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + t * 6144, 512))]
            for v in vals:
                self.assertFalse(math.isnan(v) or math.isinf(v), f"row {t}: non-finite {v}")
        # Row 0 (gate=-100 -> sigmoid=0.0, NaN scales sanitized -> (0 + mu) * 0 = 0.0)
        r0 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 0 * 6144, 512))]
        self.assertTrue(all(v == 0.0 for v in r0))
        # Row 1 (gate=0.0 -> sigmoid=0.5, tiny subnormal V -> (0 + mu) * 0.5)
        r1 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 1 * 6144, 512))]
        self.assertAlmostEqual(r1[0], 0.125, delta=1.0e-3)
        self.assertAlmostEqual(r1[128], -0.25, delta=1.0e-3)
        # Row 2 (gate=+100 -> sigmoid=1.0, p=2 dominates -> (2.0 + 0.25) = 2.25, (-1.0 - 0.5) = -1.5)
        r2 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 2 * 6144, 512))]
        self.assertAlmostEqual(r2[0], 2.25, delta=1.0e-3)
        self.assertAlmostEqual(r2[128], -1.5, delta=1.0e-3)
        # Row 3 (p=3 huge negative clamped logit -> p=2 still dominates, gate=0.5)
        r3 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 3 * 6144, 512))]
        sig05 = _sigmoid_f64(0.5)
        self.assertAlmostEqual(r3[0], 2.25 * sig05, delta=2.0e-3)
        self.assertAlmostEqual(r3[128], -1.5 * sig05, delta=2.0e-3)


if __name__ == "__main__":
    unittest.main()
