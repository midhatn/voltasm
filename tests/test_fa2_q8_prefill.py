#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & reference-math tests for native Q8_0_64
D=256 causal gated FlashAttention-2 prefill (`k_attn_gate_256_fa2_q8_32_sm70`):

1. Exact exhaustive `[-128..+127]` signed int8 -> FP16x2 `(^0x80, PRMT +8.0h,
   HADD2 -9.0h)` zero-rounding verification and `S_eff = clamp(sc * 128, +-65504)`
   dynamic range / NaN-free clamping tests.
2. Paired reverse-causal CTA mapping bijection across odd and full `B in 1..512`.
3. Static wiring, barrier hygiene (0 bar-6, 0 IMNMX), L0I$ loop budget (<768 slots),
   `codec.py` 128-bit round-trip, and `hazards.py` (0 errors, 0 warnings).
4. End-to-end `k_kv_write_q8_0_64_sm70` -> `k_attn_gate_256_fa2_q8_32_sm70`
   numerical parity vs FP64 reference (and cross-check vs `k_attn_gate_256_fa2_v2_32_sm70`):
   - `pos = 0`, odd tail `B = 13`, both KV heads (`kh = 0, 1`, GQA 6:1).
   - Multi-tile `pos = 37, B = 35` (3 `Bc=32` tiles, causal split, half-1 skip, OOB canary).
   - High-context `start_pos in {4096, 8192, 11005, 131072, 262143}` including
     64-bit pointer carry crossing `0x1_0000_0000` (`4 GiB` boundary) with `IMAD.WIDE`.
   - Odd large-`B` tail CTAs (`B = 65, 257, 511`), `B = 0` early exit, and
     empty-range `kv_start_imm > max_kv_cta` zero-output guard.
   - Extreme logits, zero-scale / tiny-scale / clamped huge-scale KV blocks,
     and extreme attention gate values (`-100, 0, +100`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random
import re
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402

ROPE_THETA = 10_000_000.0
INV_FREQ_64 = [math.exp(j * (-2.0 / 64.0) * math.log(ROPE_THETA)) for j in range(32)]
INV_SQRT_256 = 1.0 / 16.0


def _kernels_obj_path() -> Path:
    override = os.environ.get("VOLTASM_KERNELS_OBJ")
    if override:
        return Path(override)
    return REPO_ROOT / "build" / "kernels_all_q38.o"


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _gmem_write(mem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    end = addr + len(payload)
    for r in mem._regions:
        if r.base <= addr and end <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"unmapped write at {addr:#x} (+{len(payload)})")


def _cta_map(B: int, cta_x: int, cta_y: int):
    """Mirror of paired reverse-causal CTA mapping in k_attn_gate_256_fa2_q8_32_sm70."""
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
            m = _cta_map(B, cx, cy)
            if m == (target_q_blk, target_h):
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


def _quant_q8_0_64(vec256):
    """Exact Q8_0_64 reference matching k_kv_write_q8_0_64_sm70 (4 x g=64 groups)."""
    q = [0] * 256
    sc = [0.0] * 4
    for grp in range(4):
        seg = vec256[grp * 64 : (grp + 1) * 64]
        amax = max(abs(float(v)) for v in seg)
        s = _f32(amax / 127.0)
        sc[grp] = s
        if amax > 0.0:
            inv_s = 127.0 / amax
            for i, v in enumerate(seg):
                r = int(round(float(v) * inv_s))
                q[grp * 64 + i] = max(-127, min(127, r))
    return q, sc


def _dequant_q8_0_64_f64(q256, sc4):
    out = [0.0] * 256
    for grp in range(4):
        s = float(sc4[grp])
        for i in range(64):
            out[grp * 64 + i] = float(q256[grp * 64 + i]) * s
    return out


def _sigmoid_f64(g: float) -> float:
    if g >= 0.0:
        z = math.exp(-g)
        return 1.0 / (1.0 + z)
    z = math.exp(g)
    return z / (1.0 + z)


def _ref_attn_gate_f64(
    q_raw, gate, q_norm, cos32, sin32, k_deq_rows, v_deq_rows, q_pos: int, kv_start: int
):
    qn = _apply_rope64(_rmsnorm_256(q_raw, q_norm), cos32, sin32)
    qs = [v * INV_SQRT_256 for v in qn]
    n_kv = q_pos - kv_start + 1
    if n_kv <= 0:
        return [0.0] * 256
    logits = []
    for p in range(kv_start, q_pos + 1):
        kr = k_deq_rows[p]
        logits.append(sum(qs[d] * kr[d] for d in range(256)))
    m = max(logits)
    exps = [math.exp(max(s - m, -150.0 * math.log(2.0))) for s in logits]
    inv_l = 1.0 / sum(exps)
    out = [0.0] * 256
    for idx, p in enumerate(range(kv_start, q_pos + 1)):
        w = exps[idx] * inv_l
        vr = v_deq_rows[p]
        for d in range(256):
            out[d] += w * vr[d]
    for d in range(256):
        out[d] *= _sigmoid_f64(float(gate[d]))
    return out


def _run_cta(kernels, name, cta_xyz, block, cb0_bytes, gmem, smem_size=0x8000):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        kernels[name].code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=smem_size,
    )
    return sim.run_cta(block=block, ctaid=cta_xyz)


class TestFa2Q8PrefillMathAndWiring(unittest.TestCase):
    def test_exhaustive_s8_to_fp16_unpack_zero_rounding(self) -> None:
        """All 256 signed int8 values decode to exact q/128.0 via XOR 0x80 + 8.0h - 9.0h."""
        for q_s8 in range(-128, 128):
            u8 = (q_s8 & 0xFF) ^ 0x80
            h_biased = 0x4800 | u8
            val = _f16_to_f32(_f16_bits(_f16_to_f32(h_biased) - 9.0))
            self.assertEqual(val, q_s8 / 128.0, f"q_s8={q_s8}: got {val}")

    def test_scaled_fp16_dynamic_range_and_clamp(self) -> None:
        """S_eff = clamp(sc * 128, +-65504) avoids subnormal loss & prevents Inf/NaN."""
        # Tiny block: amax = 1e-4 -> sc = 7.87e-7 (FP16 subnormal if unscaled!)
        sc_tiny = _f32(1e-4 / 127.0)
        s_eff_bits = _f16_bits(max(-65504.0, min(65504.0, sc_tiny * 128.0)))
        self.assertGreater((s_eff_bits >> 10) & 0x1F, 0, "S_eff should be normal FP16")
        got = _f16_to_f32(_f16_bits((127.0 / 128.0) * _f16_to_f32(s_eff_bits)))
        self.assertLess(abs(got - 1e-4) / 1e-4, 1e-3)

        # Extreme / zero scales stay finite
        for sc in (0.0, -0.0, 500.0, 1e5, -1e5):
            clamped = max(-65504.0, min(65504.0, sc * 128.0))
            val = _f16_to_f32(_f16_bits(clamped))
            self.assertFalse(math.isnan(val) or math.isinf(val))

    def test_paired_reverse_causal_cta_bijection(self) -> None:
        """Reverse-causal CTA schedule is a 1:1 bijection for all odd/full B in 1..512."""
        for B in (1, 7, 8, 9, 13, 31, 32, 33, 65, 256, 257, 416, 480, 511, 512):
            n_q = ((B - 1) >> 5) + 1
            seen = set()
            for cy in range(n_q):
                for cx in range(12):
                    pair = _cta_map(B, cx, cy)
                    self.assertIsNotNone(pair)
                    self.assertNotIn(pair, seen, f"duplicate mapping {pair} for B={B}")
                    seen.add(pair)
            expected = {(qb, h) for qb in range(n_q) for h in range(12)}
            self.assertEqual(seen, expected, f"bijection mismatch for B={B}")

    def test_source_wiring_and_sm70_invariants(self) -> None:
        """Verify kernel include, engine wiring, FP4 fallback intact, 0 bar-6, 0 IMNMX."""
        k_src = (REPO_ROOT / "engine/kernels/kernels_fa2_q8_prefill_sm70.asm").read_text(encoding="utf-8")
        self.assertIn("global k_attn_gate_256_fa2_q8_32_sm70", k_src)
        self.assertNotRegex(k_src, r"\bIMNMX\b")
        self.assertNotRegex(k_src, r"CTRL_(?:WR|RD)(?:_WAIT)?\(\s*6\s*,")

        all_src = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")
        self.assertIn('%include "kernels_fa2_q8_prefill_sm70.asm"', all_src)

        eng_src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        self.assertIn("extern k_kv_norm_rope_256_sm70, k_attn_gate_256_fa2_v2_32_sm70, k_attn_gate_256_fa2_q8_32_sm70", eng_src)
        self.assertIn("EMIT_Q  k_attn_gate_256_fa2_q8_32_sm70, 12, 1, 128, 128, 0x8000", eng_src)
        self.assertIn("mov     dword [rdx + 0x1b0], 0", eng_src)
        # --kv-fp4-nope keeps its exact B<=8 fallback untouched
        self.assertIn(".fb_fp4_lp:", eng_src)
        m_q8 = re.search(r"\.fb_no_fp4_chunk:.*?\.fb_no_lc_chunk:", eng_src, re.S)
        self.assertIsNotNone(m_q8)
        self.assertIn("cmp     r15d, 512", m_q8.group(0))
        self.assertIn("mov     eax, 512", m_q8.group(0))
        self.assertNotIn("mov     eax, 8", m_q8.group(0))

        srv_src = (REPO_ROOT / "engine/qwen38/serve_runtime.inc").read_text(encoding="utf-8")
        self.assertNotIn(".sho_pp_chk_q8:", srv_src)
        self.assertIn("g_kv_fp4_nope", srv_src)

        main_src = (REPO_ROOT / "engine/qwen38/main.asm").read_text(encoding="utf-8")
        self.assertNotIn(".pp_chk_q8:", main_src)
        self.assertIn("g_kv_fp4_nope", main_src)


@unittest.skipUnless(
    _kernels_obj_path().is_file(),
    "requires built build/kernels_all_q38.o (or VOLTASM_KERNELS_OBJ)",
)
class TestFa2Q8PrefillSm70Emulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.obj_path = _kernels_obj_path()
        cls.kernels = emu_sm70.load_elf_rodata_kernels(cls.obj_path)

    def test_codec_roundtrip_hazards_and_l0i_budget(self) -> None:
        """Exact 128-bit round-trip, 0 errors/0 warnings in hazards.py, outer loop < 768 slots."""
        k = self.kernels["k_attn_gate_256_fa2_q8_32_sm70"]
        insns = list(codec.instructions(k.code, base=k.offset, arch="SM70"))
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=k.offset), k.code)

        findings = hazards.audit(insns)
        self.assertEqual(findings, [], f"unexpected hazard findings: {findings}")

        # Verify every backward branch span (including outer .q8_kv_lp) is < 768 slots (12 KiB L0I$)
        max_loop_slots = 0
        for i, ins in enumerate(insns):
            t = ins.text("SM70")
            if "BRA " in t or t.startswith("BRA "):
                m = re.search(r"0x([0-9a-fA-F]+)", t)
                if m:
                    tgt = int(m.group(1), 16)
                    if tgt < ins.pc:
                        span_slots = (ins.pc - tgt) // 16 + 1
                        if span_slots > 1:  # exclude S_END_KERNEL self-branch
                            max_loop_slots = max(max_loop_slots, span_slots)
        self.assertGreater(max_loop_slots, 200, "expected outer KV loop back-edge")
        self.assertLess(max_loop_slots, 768, f"outer loop {max_loop_slots} slots >= 768 L0I$ cliff!")

    def test_e2e_kv_write_and_fa2_pos0_odd_tail_both_kv_heads(self) -> None:
        """End-to-end k_kv_write_q8_0_64_sm70 -> k_attn_gate_256_fa2_q8_32_sm70 at pos=0, B=13."""
        rng = random.Random(2601)
        B = 13
        start_pos = 0
        max_seq = 32

        q_norm = [_f32(rng.uniform(0.6, 1.4)) for _ in range(256)]
        k_norm = [_f32(rng.uniform(0.6, 1.4)) for _ in range(256)]
        k_raw = [[[_f32(rng.uniform(-1.5, 1.5)) for _ in range(256)] for _ in range(2)] for _ in range(B)]
        v_raw = [[[_f32(rng.uniform(-1.5, 1.5)) for _ in range(256)] for _ in range(2)] for _ in range(B)]
        qg = [[_f32(rng.uniform(-1.5, 1.5)) for _ in range(6144)] for _ in range(B)]

        cos_tbl = []
        sin_tbl = []
        for p in range(max_seq):
            c, s = _rope64_f64(p)
            cos_tbl.append(c)
            sin_tbl.append(s)

        mem = emu_sm70.GlobalMemory()
        out_va = 0x100000
        qg_va = 0x200000
        qn_va = 0x300000
        kn_va = 0x310000
        kin_va = 0x320000
        vin_va = 0x340000
        kq_va = 0x400000
        ks_va = 0x420000
        vq_va = 0x440000
        vs_va = 0x460000
        st_va = 0x480000
        cos_va = 0x490000
        sin_va = 0x4A0000

        canary = 0x7B1D
        mem.map_region(out_va, struct.pack(f"<{32 * 12 * 256}H", *([canary] * (32 * 12 * 256))))
        mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for row in qg for x in row]), readonly=True)
        mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
        mem.map_region(kn_va, struct.pack("<256f", *k_norm), readonly=True)
        mem.map_region(
            kin_va,
            struct.pack(f"<{B * 512}f", *[x for t in range(B) for kh in range(2) for x in k_raw[t][kh]]),
            readonly=True,
        )
        mem.map_region(
            vin_va,
            struct.pack(f"<{B * 512}f", *[x for t in range(B) for kh in range(2) for x in v_raw[t][kh]]),
            readonly=True,
        )
        mem.map_region(kq_va, max_seq * 512)
        mem.map_region(ks_va, max_seq * 32)
        mem.map_region(vq_va, max_seq * 512)
        mem.map_region(vs_va, max_seq * 32)
        st_buf = bytearray(256)
        struct.pack_into("<I", st_buf, 0, start_pos)
        struct.pack_into("<I", st_buf, 16, B)
        mem.map_region(st_va, bytes(st_buf), readonly=True)
        mem.map_region(cos_va, struct.pack(f"<{max_seq * 32}f", *[x for row in cos_tbl for x in row]), readonly=True)
        mem.map_region(sin_va, struct.pack(f"<{max_seq * 32}f", *[x for row in sin_tbl for x in row]), readonly=True)

        # 1. Populate real Q8_0_64 KV cache using k_kv_write_q8_0_64_sm70
        cb_wr = struct.pack(
            "<QQQQQQQQQQII",
            kin_va, vin_va, kq_va, ks_va, vq_va, vs_va, kn_va, cos_va, sin_va, st_va, 0, 0,
        )
        for t in range(B):
            for kh in range(2):
                _run_cta(self.kernels, "k_kv_write_q8_0_64_sm70", (kh, t, 0), (128, 1, 1), cb_wr, mem, 0x400)

        # Read back exact silicon Q8_0_64 KV tensors for FP64 oracle & FP16 FA2 v2 cross-check
        k_deq = [{}, {}]
        v_deq = [{}, {}]
        kf16_buf = bytearray(max_seq * 1024)
        vf16_buf = bytearray(max_seq * 1024)
        for p in range(B):
            for kh in range(2):
                kq = struct.unpack("<256b", mem.read_raw(kq_va + p * 512 + kh * 256, 256))
                ks = struct.unpack("<4f", mem.read_raw(ks_va + p * 32 + kh * 16, 16))
                vq = struct.unpack("<256b", mem.read_raw(vq_va + p * 512 + kh * 256, 256))
                vs = struct.unpack("<4f", mem.read_raw(vs_va + p * 32 + kh * 16, 16))
                kd = _dequant_q8_0_64_f64(kq, ks)
                vd = _dequant_q8_0_64_f64(vq, vs)
                k_deq[kh][p] = kd
                v_deq[kh][p] = vd
                struct.pack_into("<256H", kf16_buf, p * 1024 + kh * 512, *[_f16_bits(v) for v in kd])
                struct.pack_into("<256H", vf16_buf, p * 1024 + kh * 512, *[_f16_bits(v) for v in vd])

        # 2. Run k_attn_gate_256_fa2_q8_32_sm70 on representative heads covering GQA kh=0 & kh=1
        cb_q8 = struct.pack(
            "<QQQQQQQQQQI",
            out_va, qg_va, qn_va, kq_va, ks_va, vq_va, vs_va, st_va, cos_va, sin_va, 0,
        )
        out_v2_va = 0x500000
        kf16_va = 0x580000
        vf16_va = 0x5A0000
        mem.map_region(out_v2_va, 32 * 12 * 256 * 2)
        mem.map_region(kf16_va, bytes(kf16_buf), readonly=True)
        mem.map_region(vf16_va, bytes(vf16_buf), readonly=True)
        cb_v2 = struct.pack(
            "<QQQQQQQQ",
            out_v2_va, qg_va, qn_va, kf16_va, vf16_va, st_va, cos_va, sin_va,
        )

        max_err_f64 = 0.0
        max_err_v2 = 0.0
        for h in (0, 5, 6, 11):
            kh = 1 if h >= 6 else 0
            cta = _find_cta_for(B, 0, h)
            _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", cta, (128, 1, 1), cb_q8, mem, 0x8000)
            _run_cta(self.kernels, "k_attn_gate_256_fa2_v2_32_sm70", cta, (128, 1, 1), cb_v2, mem, 0x8000)
            for t in range(B):
                off = (t * 3072 + h * 256) * 2
                got_q8 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + off, 512))]
                got_v2 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_v2_va + off, 512))]
                ref = _ref_attn_gate_f64(
                    qg[t][h * 512 : h * 512 + 256],
                    qg[t][h * 512 + 256 : h * 512 + 512],
                    q_norm, cos_tbl[t], sin_tbl[t],
                    k_deq[kh], v_deq[kh], q_pos=t, kv_start=0,
                )
                for d in range(256):
                    self.assertFalse(math.isnan(got_q8[d]) or math.isinf(got_q8[d]))
                    max_err_f64 = max(max_err_f64, abs(got_q8[d] - ref[d]))
                    max_err_v2 = max(max_err_v2, abs(got_q8[d] - got_v2[d]))
            # Verify rows B..31 untouched (canary preserved)
            for t in range(B, 32):
                off = (t * 3072 + h * 256) * 2
                got_bits = struct.unpack("<256H", mem.read_raw(out_va + off, 512))
                self.assertTrue(all(b == canary for b in got_bits), f"OOB write at row t={t}, h={h}")

        self.assertLess(max_err_f64, 3.0e-3, f"max_err vs FP64 too high: {max_err_f64:.4e}")
        self.assertLess(max_err_v2, 2.5e-3, f"max_err vs FA2 v2 FP16 too high: {max_err_v2:.4e}")

    def test_multitile_causal_and_half1_skip(self) -> None:
        """Multi-tile start_pos=37, B=35 (3 Bc=32 tiles, q_blk=0 & tail q_blk=1 rows 32..34)."""
        rng = random.Random(2602)
        start_pos = 37
        B = 35
        kv_len = start_pos + B  # 72 tokens -> tiles [0..31], [32..63], [64..71] (half-1 skip!)

        q_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]
        qg = [[_f32(rng.uniform(-1.2, 1.2)) for _ in range(6144)] for _ in range(B)]
        cos_tbl = []
        sin_tbl = []
        for p in range(kv_len):
            c, s = _rope64_f64(p)
            cos_tbl.append(c)
            sin_tbl.append(s)

        kq_buf = bytearray(kv_len * 512)
        ks_buf = bytearray(kv_len * 32)
        vq_buf = bytearray(kv_len * 512)
        vs_buf = bytearray(kv_len * 32)
        k_deq = [{}, {}]
        v_deq = [{}, {}]
        for p in range(kv_len):
            for kh in range(2):
                kv = [rng.uniform(-1.2, 1.2) for _ in range(256)]
                vv = [rng.uniform(-1.2, 1.2) for _ in range(256)]
                kq, ks = _quant_q8_0_64(kv)
                vq, vs = _quant_q8_0_64(vv)
                struct.pack_into("<256b", kq_buf, p * 512 + kh * 256, *kq)
                struct.pack_into("<4f", ks_buf, p * 32 + kh * 16, *ks)
                struct.pack_into("<256b", vq_buf, p * 512 + kh * 256, *vq)
                struct.pack_into("<4f", vs_buf, p * 32 + kh * 16, *vs)
                k_deq[kh][p] = _dequant_q8_0_64_f64(kq, ks)
                v_deq[kh][p] = _dequant_q8_0_64_f64(vq, vs)

        mem = emu_sm70.GlobalMemory()
        out_va = 0x100000
        qg_va = 0x200000
        qn_va = 0x400000
        kq_va = 0x410000
        ks_va = 0x430000
        vq_va = 0x440000
        vs_va = 0x460000
        st_va = 0x470000
        cos_va = 0x480000
        sin_va = 0x490000

        canary = 0x5A3C
        mem.map_region(out_va, struct.pack(f"<{64 * 12 * 256}H", *([canary] * (64 * 12 * 256))))
        mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for row in qg for x in row]), readonly=True)
        mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
        mem.map_region(kq_va, bytes(kq_buf), readonly=True)
        mem.map_region(ks_va, bytes(ks_buf), readonly=True)
        mem.map_region(vq_va, bytes(vq_buf), readonly=True)
        mem.map_region(vs_va, bytes(vs_buf), readonly=True)
        st_buf = bytearray(256)
        struct.pack_into("<I", st_buf, 0, start_pos)
        struct.pack_into("<I", st_buf, 16, B)
        mem.map_region(st_va, bytes(st_buf), readonly=True)
        mem.map_region(cos_va, struct.pack(f"<{kv_len * 32}f", *[x for row in cos_tbl for x in row]), readonly=True)
        mem.map_region(sin_va, struct.pack(f"<{kv_len * 32}f", *[x for row in sin_tbl for x in row]), readonly=True)

        cb_q8 = struct.pack(
            "<QQQQQQQQQQI",
            out_va, qg_va, qn_va, kq_va, ks_va, vq_va, vs_va, st_va, cos_va, sin_va, 0,
        )

        max_err = 0.0
        for q_blk, h in ((0, 2), (1, 9)):
            kh = 1 if h >= 6 else 0
            cta = _find_cta_for(B, q_blk, h)
            _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", cta, (128, 1, 1), cb_q8, mem, 0x8000)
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
                )
                for d in range(256):
                    max_err = max(max_err, abs(got[d] - ref[d]))
            for t in range(r_hi, r_lo + 32):
                off = (t * 3072 + h * 256) * 2
                got_bits = struct.unpack("<256H", mem.read_raw(out_va + off, 512))
                self.assertTrue(all(b == canary for b in got_bits), f"OOB write at tail row t={t}")

        self.assertLess(max_err, 3.0e-3, f"multi-tile max_err={max_err:.4e}")

    def test_high_context_positions_and_64bit_va_carry(self) -> None:
        """Verify 64-bit IMAD.WIDE addressing at pos=4096..262143 crossing 4 GiB VA boundary."""
        rng = random.Random(2603)
        cases = [
            # (start_pos, B, kv_win, q_blk, h, cross_4g)
            (4096, 13, 36, 0, 1, False),
            (8192, 65, 36, 2, 7, False),     # odd B=65 tail row 64
            (11005, 257, 36, 8, 4, True),    # odd B=257 tail crossing 0x1_0000_0000!
            (131072, 511, 36, 15, 10, True), # odd B=511 tail @ 128K crossing 4 GiB!
            (262143, 1, 35, 0, 6, True),     # final token of 256K context crossing 4 GiB!
        ]
        q_norm = [_f32(rng.uniform(0.7, 1.3)) for _ in range(256)]

        for start_pos, B, kv_win, q_blk, h, cross_4g in cases:
            kh = 1 if h >= 6 else 0
            r_lo = q_blk * 32
            r_hi = min(r_lo + 32, B)
            # Only allocate the active slice of KV/RoPE/QG at its exact virtual address!
            kv_start = start_pos + r_lo - kv_win
            kv_end = start_pos + r_hi  # exclusive
            n_kv = kv_end - kv_start

            kq_slice = bytearray(n_kv * 512)
            ks_slice = bytearray(n_kv * 32)
            vq_slice = bytearray(n_kv * 512)
            vs_slice = bytearray(n_kv * 32)
            k_deq = {}
            v_deq = {}
            for i in range(n_kv):
                p = kv_start + i
                kq, ks = _quant_q8_0_64([rng.uniform(-1.3, 1.3) for _ in range(256)])
                vq, vs = _quant_q8_0_64([rng.uniform(-1.3, 1.3) for _ in range(256)])
                struct.pack_into("<256b", kq_slice, i * 512 + kh * 256, *kq)
                struct.pack_into("<4f", ks_slice, i * 32 + kh * 16, *ks)
                struct.pack_into("<256b", vq_slice, i * 512 + kh * 256, *vq)
                struct.pack_into("<4f", vs_slice, i * 32 + kh * 16, *vs)
                k_deq[p] = _dequant_q8_0_64_f64(kq, ks)
                v_deq[p] = _dequant_q8_0_64_f64(vq, vs)

            n_q_rows = r_hi - r_lo
            qg_rows = [[_f32(rng.uniform(-1.2, 1.2)) for _ in range(512)] for _ in range(n_q_rows)]
            qg_slice = bytearray(n_q_rows * 6144 * 4)
            cos_slice = bytearray(n_q_rows * 32 * 4)
            sin_slice = bytearray(n_q_rows * 32 * 4)
            cos_map = {}
            sin_map = {}
            for i in range(n_q_rows):
                p = start_pos + r_lo + i
                struct.pack_into("<512f", qg_slice, i * 24576 + h * 2048, *qg_rows[i])
                c, s = _rope64_f64(p)
                cos_map[p] = c
                sin_map[p] = s
                struct.pack_into("<32f", cos_slice, i * 128, *c)
                struct.pack_into("<32f", sin_slice, i * 128, *s)

            # Place bases so active slices cross 0x1_0000_0000 when cross_4g=True
            if cross_4g:
                kq_slice_va = 0xFFFF_FE00
                kq_base_va = kq_slice_va - kv_start * 512
                ks_slice_va = 0x1_000F_FFE0
                ks_base_va = ks_slice_va - kv_start * 32
                vq_slice_va = 0x1_FFFF_FE00
                vq_base_va = vq_slice_va - kv_start * 512
                vs_slice_va = 0x2_000F_FFE0
                vs_base_va = vs_slice_va - kv_start * 32
            else:
                kq_base_va = 0x0100_0000
                ks_base_va = 0x1000_0000
                vq_base_va = 0x2000_0000
                vs_base_va = 0x3000_0000

            out_base_va = 0x4000_0000
            qg_base_va = 0x5000_0000
            qn_va = 0x6000_0000
            st_va = 0x6001_0000
            cos_base_va = 0x7000_0000
            sin_base_va = 0x8000_0000

            mem = emu_sm70.GlobalMemory()
            mem.map_region(kq_base_va + kv_start * 512, bytes(kq_slice), readonly=True)
            mem.map_region(ks_base_va + kv_start * 32, bytes(ks_slice), readonly=True)
            mem.map_region(vq_base_va + kv_start * 512, bytes(vq_slice), readonly=True)
            mem.map_region(vs_base_va + kv_start * 32, bytes(vs_slice), readonly=True)
            mem.map_region(out_base_va + r_lo * 6144, n_q_rows * 6144)
            mem.map_region(qg_base_va + r_lo * 24576, bytes(qg_slice), readonly=True)
            mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
            st_buf = bytearray(256)
            struct.pack_into("<I", st_buf, 0, start_pos)
            struct.pack_into("<I", st_buf, 16, B)
            mem.map_region(st_va, bytes(st_buf), readonly=True)
            mem.map_region(cos_base_va + (start_pos + r_lo) * 128, bytes(cos_slice), readonly=True)
            mem.map_region(sin_base_va + (start_pos + r_lo) * 128, bytes(sin_slice), readonly=True)

            cb = struct.pack(
                "<QQQQQQQQQQI",
                out_base_va, qg_base_va, qn_va,
                kq_base_va, ks_base_va, vq_base_va, vs_base_va,
                st_va, cos_base_va, sin_base_va, kv_start,
            )
            cta = _find_cta_for(B, q_blk, h)
            _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", cta, (128, 1, 1), cb, mem, 0x8000)

            max_err = 0.0
            for i in range(n_q_rows):
                t = r_lo + i
                p = start_pos + t
                off = out_base_va + (t * 3072 + h * 256) * 2
                got = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(off, 512))]
                ref = _ref_attn_gate_f64(
                    qg_rows[i][:256], qg_rows[i][256:], q_norm,
                    cos_map[p], sin_map[p], k_deq, v_deq, q_pos=p, kv_start=kv_start,
                )
                for d in range(256):
                    self.assertFalse(math.isnan(got[d]) or math.isinf(got[d]))
                    max_err = max(max_err, abs(got[d] - ref[d]))
            self.assertLess(
                max_err, 3.0e-3,
                f"pos={start_pos}, B={B}, q_blk={q_blk}, h={h}: max_err={max_err:.4e}",
            )

    def test_extreme_logits_scales_gates_and_empty_guards(self) -> None:
        """Zero/tiny/huge-clamped scales, extreme logits & gates, B=0 and empty-range guards."""
        B = 4
        q_norm = [1.0] * 256
        # Row 0..3 queries with extreme gate values (-100, 0, +100, +0.5)
        qg = [[0.0] * 6144 for _ in range(B)]
        gates = [-100.0, 0.0, 100.0, 0.5]
        for t in range(B):
            for d in range(256):
                qg[t][d] = 1.0 if (d % 2 == 0) else -1.0
                qg[t][256 + d] = gates[t]

        cos_tbl = [[1.0] * 32 for _ in range(B)]
        sin_tbl = [[0.0] * 32 for _ in range(B)]

        kq_buf = bytearray(B * 512)
        ks_buf = bytearray(B * 32)
        vq_buf = bytearray(B * 512)
        vs_buf = bytearray(B * 32)
        # p=0: zero block (amax=0, sc=0)
        # p=1: tiny scale (amax=1e-4)
        for d in range(256):
            struct.pack_into("<b", kq_buf, 1 * 512 + d, 127 if (d % 2 == 0) else -127)
            struct.pack_into("<b", vq_buf, 1 * 512 + d, 64)
        struct.pack_into("<4f", ks_buf, 1 * 32, *([1e-4 / 127.0] * 4))
        struct.pack_into("<4f", vs_buf, 1 * 32, *([1e-4 / 127.0] * 4))
        # p=2: huge positive logit (+200+)
        for d in range(256):
            struct.pack_into("<b", kq_buf, 2 * 512 + d, 127 if (d % 2 == 0) else -127)
            struct.pack_into("<b", vq_buf, 2 * 512 + d, 100 if (d < 128) else -50)
        struct.pack_into("<4f", ks_buf, 2 * 32, *([0.15] * 4))
        struct.pack_into("<4f", vs_buf, 2 * 32, *([0.02] * 4))
        # p=3: huge negative logit + overflow-clamped K scale (1e5 -> clamped to 65504/128)
        for d in range(256):
            struct.pack_into("<b", kq_buf, 3 * 512 + d, -127 if (d % 2 == 0) else 127)
            struct.pack_into("<b", vq_buf, 3 * 512 + d, 127)
        struct.pack_into("<4f", ks_buf, 3 * 32, *([1e5] * 4))
        struct.pack_into("<4f", vs_buf, 3 * 32, *([0.01] * 4))

        mem = emu_sm70.GlobalMemory()
        out_va = 0x100000
        qg_va = 0x200000
        qn_va = 0x300000
        kq_va = 0x310000
        ks_va = 0x320000
        vq_va = 0x330000
        vs_va = 0x340000
        st_va = 0x350000
        cos_va = 0x360000
        sin_va = 0x370000

        canary = 0x3C3C
        mem.map_region(out_va, struct.pack(f"<{B * 3072}H", *([canary] * (B * 3072))))
        mem.map_region(qg_va, struct.pack(f"<{B * 6144}f", *[x for row in qg for x in row]), readonly=True)
        mem.map_region(qn_va, struct.pack("<256f", *q_norm), readonly=True)
        mem.map_region(kq_va, bytes(kq_buf), readonly=True)
        mem.map_region(ks_va, bytes(ks_buf), readonly=True)
        mem.map_region(vq_va, bytes(vq_buf), readonly=True)
        mem.map_region(vs_va, bytes(vs_buf), readonly=True)
        mem.map_region(st_va, 256)
        mem.map_region(cos_va, struct.pack(f"<{B * 32}f", *[x for row in cos_tbl for x in row]), readonly=True)
        mem.map_region(sin_va, struct.pack(f"<{B * 32}f", *[x for row in sin_tbl for x in row]), readonly=True)

        # (a) B == 0 early exit leaves out_va untouched
        _gmem_write(mem, st_va, struct.pack("<IIIII", 0, 0, 0, 0, 0))
        cb = struct.pack(
            "<QQQQQQQQQQI",
            out_va, qg_va, qn_va, kq_va, ks_va, vq_va, vs_va, st_va, cos_va, sin_va, 0,
        )
        _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", (0, 0, 0), (128, 1, 1), cb, mem, 0x8000)
        self.assertEqual(struct.unpack("<H", mem.read_raw(out_va, 2))[0], canary)

        # (b) Empty range (kv_start_imm=16 > max_kv_cta=3) stores exact 0.0h (no NaN!)
        _gmem_write(mem, st_va, struct.pack("<IIIII", 0, 0, 0, 0, B))
        cb_empty = struct.pack(
            "<QQQQQQQQQQI",
            out_va, qg_va, qn_va, kq_va, ks_va, vq_va, vs_va, st_va, cos_va, sin_va, 16,
        )
        cta = _find_cta_for(B, 0, 0)
        _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", cta, (128, 1, 1), cb_empty, mem, 0x8000)
        for t in range(B):
            vals = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + t * 6144, 512))]
            self.assertTrue(all(v == 0.0 for v in vals), f"expected exact 0.0 for empty range row {t}")

        # (c) Extreme logits / scales / gates: zero NaN/Inf, exact dominant token & gate behavior
        _run_cta(self.kernels, "k_attn_gate_256_fa2_q8_32_sm70", cta, (128, 1, 1), cb, mem, 0x8000)
        for t in range(B):
            vals = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + t * 6144, 512))]
            for v in vals:
                self.assertFalse(math.isnan(v) or math.isinf(v), f"row {t}: non-finite {v}")
        # Row 0 (gate=-100, zero block): output == 0.0
        r0 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 0 * 6144, 512))]
        self.assertTrue(all(v == 0.0 for v in r0))
        # Row 2 (gate=+100 -> sigmoid=1.0, p=2 dominates with logit ~+304 -> V[2] = {+2.0, -1.0})
        r2 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 2 * 6144, 512))]
        self.assertAlmostEqual(r2[0], 2.0, delta=5e-3)
        self.assertAlmostEqual(r2[128], -1.0, delta=5e-3)
        # Row 3 (p=3 has huge negative clamped logit -> p=2 still dominates, gate=0.5)
        r3 = [_f16_to_f32(b) for b in struct.unpack("<256H", mem.read_raw(out_va + 3 * 6144, 512))]
        sig05 = _sigmoid_f64(0.5)
        self.assertAlmostEqual(r3[0], 2.0 * sig05, delta=5e-3)
        self.assertAlmostEqual(r3[128], -1.0 * sig05, delta=5e-3)


if __name__ == "__main__":
    unittest.main()
