#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator & static regression tests for Diamond v3 fused prefill GEMMs.

Validates both strictly tail-appended kernels in engine/kernels/kernels_diamond_v3_fast_sm70.asm:
  1. k_gemm_i3g128_rd32_h884_sm70         (256x128 8w HMMA.884.F16.F16 HSK, 1/2/3-way fusion)
  2. k_gemm_i3g128_rd32_swiglu_h884_sm70  (256x(64+64) Dual-GEMM + exact FP32 SwiGLU -> FP16)

Covers:
  - Strict .rodata prefix invariance (196 prior kernels / 102,048 slots / 1,632,768 B)
  - Exact tail size/SHA-256, 256B alignment, maxR=R183 (<192), 128-bit round-trip,
    0 hazards.audit errors/warnings, 0 cumulative <2c barrier arm-window hits, non-FTZ HMUL2
  - Bit-exact (0 ULP) differential parity against k_dq_i3g128_f16_sm70 + FP16 HSK kernels
    and independent FP32 reference across:
      * Single GEMM out_flag = 0 (F32), 1 (F32 add), 2 (F16)
      * Half-N warp-gated helper path (B=16, 32, 128) & full-N path (B=256, 512)
      * Multi-superblock K=512 crossing sub=3 (g=128 scale) and sub=7 (3,200 B tile wrap)
      * Subnormal FP16 scales (0x001F, 0x0001) & >4 GiB device VAs
      * 2-way (GDN QKV+gate) and 3-way (Full-Attn Q+K+V) CTA fusion
      * Deterministic atomicAdd Stream-K with non-aligned odd k_start (0, 3, 6, 9, 12, 15)
        and k_len=1 tail-only split, verifying sk_ctr self-reset to 0
      * Dual SwiGLU half-N, full-N, extreme +/- gate/up saturation, subnormal scale, Stream-K
      * B=0 early exit for both kernels
  - Host runtime prefill dispatch wiring (0 runtime DQ QMDs for homogeneous QT_I3G128_RD32)
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "toolchain"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402
import pack_diamond_v3_gsq as p3  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
ENG_OBJ_PATH = REPO_ROOT / "build" / "qwen38_engine.o"

# Exact prefix ending right after kernels_lmhead_1bit_sm70.asm (196 kernels, 102,048 slots)
PRIOR_PREFIX_BYTES = 1_632_768
PRIOR_PREFIX_SHA256 = "b2ee9f2bc40f2cc62c76ac27c823c7c14d06dbb7106a7bc86d602c0f2965b211"
EXPECTED_TAIL_BYTES = 102_144
EXPECTED_TAIL_SHA256 = "730ae6d254cf8f2b6a242665c0d621ff11ea8fea628ba0d86b01e20c67015cde"

NEW_FAST_KERNELS: dict[str, int] = {
    "k_gemm_i3g128_rd32_h884_sm70": 183,
    "k_gemm_i3g128_rd32_swiglu_h884_sm70": 183,
}

SUBNORMAL_SCALE_U16 = 0x001F  # 31 * 2^-24 (IEEE-754 binary16 subnormal)
MIN_SUBNORMAL_U16 = 0x0001    # 1 * 2^-24 (smallest binary16 subnormal)
SK_TILE_BYTES = 131_072       # 256 rows x 128 cols x 4 B (FP32 partial)


def _cbuf_u64(cb: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cb.write_u32(off, val & 0xFFFFFFFF)
    cb.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


def _f16_bits(val: float) -> int:
    return p3.f32_to_f16_bits_strict(val)


def _f16_val(bits: int) -> float:
    return p3.f16_bits_to_f32(bits & 0xFFFF)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _make_i3_rows(m: int, k: int, seed: int) -> list[list[int]]:
    rows: list[list[int]] = []
    for r in range(m):
        if r == 0:
            row = [c & 7 for c in range(k)]  # exhaustive 0..7 in every 8-col window
        elif r == 1:
            row = [4] * k                    # exact zero (q - 4 == 0)
        elif r == 2:
            row = [0 if (c & 1) == 0 else 7 for c in range(k)]  # extremes -4 / +3
        elif r == 32:
            row = [7 - (c & 7) for c in range(k)]  # row5=1 boundary (loaded by warps 4..7!)
        else:
            row = [(r * 13 + c * 5 + (c // 32) * 3 + seed) & 7 for c in range(k)]
        rows.append(row)
    return rows


def _make_i3_scales(
    m: int, k: int, seed: int = 0, base: float = 0.03125, step: float = 0.015625
) -> list[list[int]]:
    n_grp = k // 128
    out: list[list[int]] = []
    for r in range(m):
        sr: list[int] = []
        for g in range(n_grp):
            val = (base + step * ((r * 3 + g * 5 + seed) % 7)) * (1.0 if (g & 1) == 0 else 1.5)
            sr.append(_f16_bits(val))
        out.append(sr)
    return out


def _make_x_f16(b: int, k: int, scale: float = 0.0625, seed: int = 0) -> list[list[int]]:
    rows: list[list[int]] = []
    for bi in range(b):
        rows.append(
            [_f16_bits((((bi * 19 + c * 7 + 3 + seed) % 11) - 5) * scale) for c in range(k)]
        )
    return rows


def _pack_f16_rows(rows: list[list[int]]) -> bytes:
    return b"".join(struct.pack(f"<{len(r)}H", *r) for r in rows)


def _ref_i3_f16_rows(q_rows: list[list[int]], sc_rows: list[list[int]]) -> list[list[int]]:
    return [
        [p3.ref_unpack_i3_f16_bits(qr[c], sr[c >> 7]) for c in range(len(qr))]
        for qr, sr in zip(q_rows, sc_rows)
    ]


def _ref_matmul_f32(x_bits: list[list[int]], w_bits: list[list[int]]) -> list[list[float]]:
    wf = [[_f16_val(h) for h in wr] for wr in w_bits]
    out: list[list[float]] = []
    for xb in x_bits:
        xf = [_f16_val(h) for h in xb]
        out.append([sum(a * b for a, b in zip(xf, wr)) for wr in wf])
    return out


def _ref_silu(g: float) -> float:
    if g < -40.0:
        return 0.0
    if g > 40.0:
        return g
    return g / (1.0 + math.exp(-g))


def _check_cumulative_bar_stall_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    hits: list[tuple[int, str, int, int]] = []
    n = len(blob) // 16
    for i in range(n):
        _, hi = struct.unpack_from("<QQ", blob, i * 16)
        ctrl = hi >> 41
        stall = ctrl & 0xF
        wr_bar = (ctrl >> 5) & 0x7
        rd_bar = (ctrl >> 8) & 0x7
        for kind, bar in (("wr", wr_bar), ("rd", rd_bar)):
            if bar >= 6:
                continue
            cum = stall
            j = i + 1
            while j < n and cum < 2:
                _, jhi = struct.unpack_from("<QQ", blob, j * 16)
                jc = jhi >> 41
                jwait = (jc >> 11) & 0x3F
                if jwait & (1 << bar):
                    hits.append((i, kind, bar, cum))
                    break
                cum += jc & 0xF
                j += 1
    return hits


def _load_image_and_map() -> tuple[images.Image, dict[str, tuple[int, bytes]]]:
    if not OBJ_PATH.is_file():
        raise unittest.SkipTest(f"missing {OBJ_PATH}; run `make all` first")
    img = images.read_image(OBJ_PATH)
    kmap: dict[str, tuple[int, bytes]] = {}
    for idx, (off, name) in enumerate(img.entries):
        end = img.entries[idx + 1][0] if idx + 1 < len(img.entries) else len(img.data)
        kmap[name] = (off, img.data[off:end])
    return img, kmap


class TestDiamondV3FastPrefillSm70(unittest.TestCase):
    """Static audit and emu_sm70 bit-exact validation for fused INT3 g=128 prefill GEMMs."""

    img: images.Image
    kmap: dict[str, tuple[int, bytes]]
    _emu_cache: dict[str, emu_sm70.Sm70Emulator]

    @classmethod
    def setUpClass(cls) -> None:
        cls.img, cls.kmap = _load_image_and_map()
        cls._emu_cache = {}

    def _run_cta(
        self,
        name: str,
        gmem: emu_sm70.GlobalMemory,
        cbuf: emu_sm70.ConstantMemory,
        ctaid: tuple[int, int, int] = (0, 0, 0),
        smem_size: int = 0xC400,
    ) -> None:
        emu = self._emu_cache.get(name)
        if emu is None:
            off, chunk = self.kmap[name]
            emu = emu_sm70.Sm70Emulator(
                chunk, base_pc=off, gmem=gmem, cbuf=cbuf, check_scoreboard=True
            )
            self._emu_cache[name] = emu
        else:
            emu.gmem = gmem
            emu.cbuf = cbuf
        emu.run_cta(block=(256, 1, 1), ctaid=ctaid, smem=emu_sm70.SharedMemory(smem_size))

    def _dequant_via_kernel(self, w_i3: bytes, m: int, k: int) -> bytes:
        g = emu_sm70.GlobalMemory()
        out_va = 0x2000_0000
        src_va = 0x3000_0000
        g.map_region(out_va, bytearray(m * k * 2))
        g.map_region(src_va, bytearray(w_i3))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, out_va)
        _cbuf_u64(cb, 0x168, src_va)
        n_sb = k // 256
        m_tiles = m // 32
        cb.write_u32(0x170, n_sb)
        cb.write_u32(0x174, m_tiles)
        for bm in range(m_tiles):
            for sb in range(n_sb):
                self._run_cta("k_dq_i3g128_f16_sm70", g, cb, ctaid=(bm, sb, 0), smem_size=0x4000)
        return bytes(g.read_bytes(out_va, m * k * 2))

    def _make_single_cbuf(
        self,
        *,
        y0_va: int,
        w0_va: int,
        x_va: int,
        m_total: int,
        k: int,
        out_flag: int,
        ld_y0: int,
        b_imm: int = 0,
        state_va: int = 0,
        ld_x_bytes: int = 0,
        sk_part_va: int = 0,
        sk_head_va: int = 0,
        sk_ctr_va: int = 0,
        bm_split1: int = 0,
        bm_split2: int = 0,
        w1_va: int = 0,
        y1_va: int = 0,
        ld_y1: int = 0,
        w2_va: int = 0,
        y2_va: int = 0,
        ld_y2: int = 0,
    ) -> emu_sm70.ConstantMemory:
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, y0_va)
        _cbuf_u64(cb, 0x168, w0_va)
        _cbuf_u64(cb, 0x170, x_va)
        _cbuf_u64(cb, 0x178, state_va)
        cb.write_u32(0x180, m_total)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, ld_x_bytes)
        cb.write_u32(0x18C, out_flag)
        cb.write_u32(0x190, ld_y0)
        cb.write_u32(0x194, 0)
        _cbuf_u64(cb, 0x198, sk_part_va)
        _cbuf_u64(cb, 0x1A0, sk_head_va)
        _cbuf_u64(cb, 0x1A8, sk_ctr_va)
        cb.write_u32(0x1B0, bm_split1)
        cb.write_u32(0x1B4, bm_split2)
        _cbuf_u64(cb, 0x1B8, w1_va)
        _cbuf_u64(cb, 0x1C0, y1_va)
        cb.write_u32(0x1C8, ld_y1)
        cb.write_u32(0x1CC, 0)
        _cbuf_u64(cb, 0x1D0, w2_va)
        _cbuf_u64(cb, 0x1D8, y2_va)
        cb.write_u32(0x1E0, ld_y2)
        cb.write_u32(0x1E4, b_imm)
        _cbuf_u64(cb, 0x1E8, 0)  # ag_flag_va = 0 (SP-TP disabled in unit test)
        cb.write_u32(0x1F0, 0)
        cb.write_u32(0x1F4, 0)
        return cb

    def _make_dual_cbuf(
        self,
        *,
        out_va: int,
        w_gate_va: int,
        w_up_va: int,
        x_va: int,
        m_total: int,
        k: int,
        ld_y: int = 0,
        b_imm: int = 0,
        state_va: int = 0,
        ld_x_bytes: int = 0,
        sk_part_va: int = 0,
        sk_head_va: int = 0,
        sk_ctr_va: int = 0,
    ) -> emu_sm70.ConstantMemory:
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, out_va)
        _cbuf_u64(cb, 0x168, w_gate_va)
        _cbuf_u64(cb, 0x170, x_va)
        _cbuf_u64(cb, 0x178, state_va)
        cb.write_u32(0x180, m_total)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, ld_x_bytes)
        cb.write_u32(0x18C, ld_y)
        _cbuf_u64(cb, 0x190, w_up_va)
        _cbuf_u64(cb, 0x198, sk_part_va)
        _cbuf_u64(cb, 0x1A0, sk_head_va)
        _cbuf_u64(cb, 0x1A8, sk_ctr_va)
        cb.write_u32(0x1B0, 0)
        cb.write_u32(0x1B4, 0)
        cb.write_u32(0x1B8, 0)
        cb.write_u32(0x1BC, b_imm)
        _cbuf_u64(cb, 0x1C0, 0)  # ag_flag_va = 0
        cb.write_u32(0x1C8, 0)
        cb.write_u32(0x1CC, 0)
        return cb

    def test_01_static_invariants_prefix_tail_and_hazards(self) -> None:
        self.assertGreaterEqual(len(self.img.entries), 196 + len(NEW_FAST_KERNELS))
        self.assertGreaterEqual(len(self.img.data), PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES)
        prefix_sha = hashlib.sha256(self.img.data[:PRIOR_PREFIX_BYTES]).hexdigest()
        self.assertEqual(prefix_sha, PRIOR_PREFIX_SHA256, "prior 196 kernels modified!")
        tail_sha = hashlib.sha256(
            self.img.data[PRIOR_PREFIX_BYTES : PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES]
        ).hexdigest()
        self.assertEqual(tail_sha, EXPECTED_TAIL_SHA256, "Diamond v3 fast tail changed!")

        for name, max_allowed_r in NEW_FAST_KERNELS.items():
            self.assertIn(name, self.kmap)
            off, chunk = self.kmap[name]
            self.assertGreaterEqual(off, PRIOR_PREFIX_BYTES, f"{name} not appended at tail")
            self.assertEqual(off % 256, 0, f"{name} not 256B aligned")
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
            self.assertEqual(max_r, max_allowed_r, f"{name}: maxR=R{max_r} != R{max_allowed_r}")
            bad_h = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
            self.assertEqual(bad_h, [], f"{name}: hazards={bad_h}")
            dis = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk, f"{name}: rt fail")
            self.assertEqual(_check_cumulative_bar_stall_lt2(chunk), [], f"{name}: <2c arm window")
            self.assertNotIn("HMUL2.FTZ", dis, f"{name}: HMUL2 must be non-FTZ")

        ka = (REPO_ROOT / "engine" / "kernels" / "kernels_all_q38.asm").read_text(encoding="utf-8")
        inc_lines = [ln.strip() for ln in ka.splitlines() if ln.strip().startswith("%include ")]
        lmh_idx = inc_lines.index('%include "kernels_lmhead_1bit_sm70.asm"')
        self.assertEqual(inc_lines[lmh_idx + 1], '%include "kernels_diamond_v3_fast_sm70.asm"')

    def test_02_single_gemm_dp_out_flags_half_n_and_multi_sb_k512(self) -> None:
        # K=512 (2 superblocks = 16 K-tiles) crosses sub=3 (g=128) and sub=7 (3,200 B wrap).
        # B in {16, 32, 128} executes the warp-gated half-N helper path (warps 4..7 fill row5=1).
        m_cta, m_total, k = 128, 128 * 80, 512
        q_rows = _make_i3_rows(m_cta, k, seed=541)
        sc_rows = _make_i3_scales(m_cta, k, seed=3)
        w_i3 = p3.pack_i3g128_rd32_matrix(q_rows, sc_rows, m_cta, k)
        w_f16_ref_rows = _ref_i3_f16_rows(q_rows, sc_rows)
        w_f16_dq = self._dequant_via_kernel(w_i3, m_cta, k)
        self.assertEqual(w_f16_dq, _pack_f16_rows(w_f16_ref_rows))

        cases = [
            # (B, out_flag, use_state_va, base_hi, check_dq_bitexact)
            (16, 0, False, 0x0_1000_0000, True),
            (32, 1, True, 0x0_1000_0000, False),
            (128, 2, False, 0x1_1000_0000, True),  # >4 GiB VA + exact half-N boundary B=128
        ]
        for b, out_flag, use_state, base_va, check_dq in cases:
            x_bits = _make_x_f16(b, k, scale=0.0625, seed=b)
            x_raw = _pack_f16_rows(x_bits)
            elem_b = 2 if out_flag == 2 else 4
            ld_y = m_cta  # explicit compact ldY0 exercises c0[0x190] != 0
            y_init = (
                b"".join(
                    struct.pack("<f", ((bi * 7 + r * 3) % 17 - 8) * 0.25)
                    for bi in range(b)
                    for r in range(m_cta)
                )
                if out_flag == 1
                else bytes(b * ld_y * elem_b)
            )
            y_va = base_va
            w_va = base_va + 0x0100_0000
            x_va = base_va + 0x0200_0000
            st_va = (base_va + 0x0300_0000) if use_state else 0

            def run_one(kname: str, w_bytes: bytes) -> bytes:
                g = emu_sm70.GlobalMemory()
                g.map_region(y_va, bytearray(y_init))
                g.map_region(w_va, bytearray(w_bytes))
                g.map_region(x_va, bytearray(x_raw))
                if use_state:
                    st = bytearray(64)
                    struct.pack_into("<I", st, 16, b)
                    g.map_region(st_va, st)
                cb = self._make_single_cbuf(
                    y0_va=y_va, w0_va=w_va, x_va=x_va,
                    m_total=m_total, k=k, out_flag=out_flag, ld_y0=ld_y,
                    b_imm=0 if use_state else b, state_va=st_va,
                )
                self._run_cta(kname, g, cb, ctaid=(0, 0, 0))
                return bytes(g.read_bytes(y_va, b * ld_y * elem_b))

            got_i3 = run_one("k_gemm_i3g128_rd32_h884_sm70", w_i3)
            if check_dq:
                got_dq = run_one("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", w_f16_dq)
                self.assertEqual(got_i3, got_dq, f"0-ULP mismatch for B={b} out_flag={out_flag}")

            # Independent FP32 reference check (spot rows incl. row 0, 1, 2, 32, 127)
            ref = _ref_matmul_f32(x_bits, w_f16_ref_rows)
            for bi in (0, 1, b // 2, b - 1):
                for r in range(m_cta):
                    off = (bi * ld_y + r) * elem_b
                    if out_flag == 2:
                        got_v = _f16_val(struct.unpack_from("<H", got_i3, off)[0])
                        exp_v = ref[bi][r]
                    else:
                        got_v = struct.unpack_from("<f", got_i3, off)[0]
                        exp_v = ref[bi][r] + (
                            struct.unpack_from("<f", y_init, off)[0] if out_flag == 1 else 0.0
                        )
                    self.assertAlmostEqual(
                        got_v, exp_v, delta=max(0.05, abs(exp_v) * 0.02),
                        msg=f"B={b} out_flag={out_flag} row={bi} col={r}",
                    )

    def test_03_single_gemm_full_n_b256_b512_and_subnormal_scales(self) -> None:
        m_cta, k = 128, 256
        q_rows = _make_i3_rows(m_cta, k, seed=543)
        sc_rows = _make_i3_scales(m_cta, k, seed=9)
        w_i3 = p3.pack_i3g128_rd32_matrix(q_rows, sc_rows, m_cta, k)
        w_f16_rows = _ref_i3_f16_rows(q_rows, sc_rows)
        w_f16 = _pack_f16_rows(w_f16_rows)

        # Full-N B=256 (N_tiles=1, CTA 0 rows 0..255) & B=512 (N_tiles=2, CTA 1 rows 256..511)
        for b, m_total, cta_x, bn, check_f16 in (
            (256, 128 * 80, 0, 0, True),
            (512, 128 * 40, 1, 1, False),
        ):
            x_bits = _make_x_f16(b, k, scale=0.0625, seed=b)
            x_raw = _pack_f16_rows(x_bits)
            row_start = bn * 256
            out_bytes = b * m_cta * 2

            def run_one(kname: str, w_bytes: bytes) -> bytes:
                g = emu_sm70.GlobalMemory()
                g.map_region(0x1000_0000, bytearray(out_bytes))
                g.map_region(0x1100_0000, bytearray(w_bytes))
                g.map_region(0x1200_0000, bytearray(x_raw))
                cb = self._make_single_cbuf(
                    y0_va=0x1000_0000, w0_va=0x1100_0000, x_va=0x1200_0000,
                    m_total=m_total, k=k, out_flag=2, ld_y0=m_cta, b_imm=b,
                )
                self._run_cta(kname, g, cb, ctaid=(cta_x, 0, 0))
                return bytes(
                    g.read_bytes(0x1000_0000 + row_start * m_cta * 2, 256 * m_cta * 2)
                )

            got_i3 = run_one("k_gemm_i3g128_rd32_h884_sm70", w_i3)
            if check_f16:
                got_f16 = run_one("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", w_f16)
                self.assertEqual(got_i3, got_f16, f"full-N 0-ULP mismatch at B={b} bn={bn}")
            # Spot-check both halves (rows 0..127 and rows 128..255 of the N-tile)
            ref_slice = _ref_matmul_f32(
                [x_bits[row_start + 3], x_bits[row_start + 131], x_bits[row_start + 255]],
                w_f16_rows,
            )
            for idx_s, local_r in enumerate((3, 131, 255)):
                vals = struct.unpack_from(f"<{m_cta}H", got_i3, local_r * m_cta * 2)
                for c in (0, 1, 2, 32, 63, 96, 127):
                    self.assertAlmostEqual(
                        _f16_val(vals[c]), ref_slice[idx_s][c],
                        delta=max(0.05, abs(ref_slice[idx_s][c]) * 0.02),
                    )

        # Subnormal FP16 scale preservation (0x001F & 0x0001): non-FTZ HMUL2 exact 0-ULP!
        sc_sub = [
            [SUBNORMAL_SCALE_U16 if (r + g) % 2 == 0 else MIN_SUBNORMAL_U16 for g in range(k // 128)]
            for r in range(m_cta)
        ]
        w_sub_i3 = p3.pack_i3g128_rd32_matrix(q_rows, sc_sub, m_cta, k)
        w_sub_f16 = _pack_f16_rows(_ref_i3_f16_rows(q_rows, sc_sub))
        b_sub = 8
        x_sub = [[_f16_bits(4.0 if ((bi + c) & 1) == 0 else -2.0) for c in range(k)] for bi in range(b_sub)]
        x_sub_raw = _pack_f16_rows(x_sub)
        outs = []
        for kname, wb in (
            ("k_gemm_i3g128_rd32_h884_sm70", w_sub_i3),
            ("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", w_sub_f16),
        ):
            g = emu_sm70.GlobalMemory()
            g.map_region(0x1000_0000, bytearray(b_sub * m_cta * 4))
            g.map_region(0x1100_0000, bytearray(wb))
            g.map_region(0x1200_0000, bytearray(x_sub_raw))
            cb = self._make_single_cbuf(
                y0_va=0x1000_0000, w0_va=0x1100_0000, x_va=0x1200_0000,
                m_total=128 * 80, k=k, out_flag=0, ld_y0=m_cta, b_imm=b_sub,
            )
            self._run_cta(kname, g, cb, ctaid=(0, 0, 0))
            outs.append(bytes(g.read_bytes(0x1000_0000, b_sub * m_cta * 4)))
        self.assertEqual(outs[0], outs[1], "subnormal scale non-FTZ mismatch")
        # Confirm output is genuinely non-zero (subnormals were NOT flushed to zero!)
        f32_vals = struct.unpack(f"<{b_sub * m_cta}f", outs[0])
        self.assertGreater(max(abs(v) for v in f32_vals), 0.0)

    def test_04_single_gemm_2way_and_3way_cta_fusion(self) -> None:
        # 2-way QKV+gate (bm_split1=40) & 3-way Q+K+V (bm_split1=40, bm_split2=60), K=512
        m_cta, m_total, k, b = 128, 128 * 80, 512, 16
        x_bits = _make_x_f16(b, k, scale=0.0625, seed=77)
        x_raw = _pack_f16_rows(x_bits)

        segs_i3, segs_f16 = [], []
        for s in range(3):
            qr = _make_i3_rows(m_cta, k, seed=100 + s * 31)
            sr = _make_i3_scales(m_cta, k, seed=s * 7)
            segs_i3.append(p3.pack_i3g128_rd32_matrix(qr, sr, m_cta, k))
            segs_f16.append(_pack_f16_rows(_ref_i3_f16_rows(qr, sr)))

        def run_fused(kname: str, w_list: list[bytes], bm2: int, out_flag: int, ctas: tuple[int, ...]) -> list[bytes]:
            elem_b = 2 if out_flag == 2 else 4
            g = emu_sm70.GlobalMemory()
            g.map_region(0x1200_0000, bytearray(x_raw))
            y_vas = [0x1000_0000, 0x1010_0000, 0x1020_0000]
            w_vas = [0x1100_0000, 0x1110_0000, 0x1120_0000]
            lds = [160, 192, 128]  # distinct non-default ldY strides
            for s in range(3):
                g.map_region(y_vas[s], bytearray(b * lds[s] * elem_b))
                g.map_region(w_vas[s], bytearray(w_list[s]))
            cb = self._make_single_cbuf(
                y0_va=y_vas[0], w0_va=w_vas[0], x_va=0x1200_0000,
                m_total=m_total, k=k, out_flag=out_flag, ld_y0=lds[0], b_imm=b,
                bm_split1=40, bm_split2=bm2,
                w1_va=w_vas[1], y1_va=y_vas[1], ld_y1=lds[1],
                w2_va=w_vas[2] if bm2 else 0, y2_va=y_vas[2] if bm2 else 0, ld_y2=lds[2] if bm2 else 0,
            )
            for cx in ctas:
                self._run_cta(kname, g, cb, ctaid=(cx, 0, 0))
            return [bytes(g.read_bytes(y_vas[s], b * lds[s] * elem_b)) for s in range(3)]

        # 2-way (GDN QKV+gate, out_flag=2 FP16): CTA 0 -> seg 0, CTA 40 -> seg 1, seg 2 untouched
        g2_i3 = run_fused("k_gemm_i3g128_rd32_h884_sm70", segs_i3, 0, 2, (0, 40))
        g2_f16 = run_fused("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", segs_f16, 0, 2, (0, 40))
        self.assertEqual(g2_i3, g2_f16)
        self.assertNotEqual(g2_i3[0][:256], g2_i3[1][:256])
        self.assertEqual(g2_i3[2], bytes(len(g2_i3[2])))

        # 3-way (Full-Attn Q+K+V, out_flag=0 FP32): CTA 60 -> seg 2 (segs 0 & 1 verified above)
        g3_i3 = run_fused("k_gemm_i3g128_rd32_h884_sm70", segs_i3, 60, 0, (60,))
        g3_f16 = run_fused("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", segs_f16, 60, 0, (60,))
        self.assertEqual(g3_i3, g3_f16)
        self.assertTrue(any(v != 0 for v in g3_i3[2]))

    def test_05_single_gemm_streamk_nonaligned_k_and_reduction(self) -> None:
        # M_total = 15 * 128 = 1920, K = 512 (K_tiles=16), B = 20 (exercises both row8_lp & scalar row_lp!)
        # sk_total_iters = 240, sk_ctas = 80 -> 3 K-tiles/CTA:
        #   CTA 0: [0..2], CTA 1: [3..5] (crosses sub=3!), CTA 2: [6..8] (crosses sub=7!),
        #   CTA 3: [9..11] (crosses sub=11!), CTA 4: [12..14], CTA 5: [15] (k_len=1 tail) + tile1 [0..1].
        m_map, m_total, k, b = 256, 15 * 128, 512, 20
        q_rows = _make_i3_rows(m_map, k, seed=545)
        sc_rows = _make_i3_scales(m_map, k, seed=13)
        w_i3 = p3.pack_i3g128_rd32_matrix(q_rows, sc_rows, m_map, k)
        w_f16_rows = _ref_i3_f16_rows(q_rows, sc_rows)
        w_f16 = _pack_f16_rows(w_f16_rows)
        x_bits = _make_x_f16(b, k, scale=0.0625, seed=19)
        x_raw = _pack_f16_rows(x_bits)

        for out_flag, direct_head, check_f16 in ((2, False, True), (0, True, False), (1, False, False)):
            elem_b = 2 if out_flag == 2 else 4
            ld_y = m_map
            y_init = (
                b"".join(
                    struct.pack("<f", ((bi * 5 + r) % 13 - 6) * 0.5)
                    for bi in range(b)
                    for r in range(ld_y)
                )
                if out_flag == 1
                else bytes(b * ld_y * elem_b)
            )

            def run_sk(kname: str, wb: bytes) -> tuple[bytes, int]:
                g = emu_sm70.GlobalMemory()
                g.map_region(0x1000_0000, bytearray(y_init))
                g.map_region(0x1100_0000, bytearray(wb))
                g.map_region(0x1200_0000, bytearray(x_raw))
                g.map_region(0x1300_0000, bytearray(6 * SK_TILE_BYTES))  # sk_part_va
                if not direct_head:
                    g.map_region(0x1400_0000, bytearray(2 * SK_TILE_BYTES))  # sk_head_va
                g.map_region(0x1500_0000, bytearray(64))  # sk_ctr_va
                cb = self._make_single_cbuf(
                    y0_va=0x1000_0000, w0_va=0x1100_0000, x_va=0x1200_0000,
                    m_total=m_total, k=k, out_flag=out_flag, ld_y0=ld_y, b_imm=b,
                    sk_part_va=0x1300_0000,
                    sk_head_va=0 if direct_head else 0x1400_0000,
                    sk_ctr_va=0x1500_0000,
                )
                for cx in range(6):
                    self._run_cta(kname, g, cb, ctaid=(cx, 0, 0))
                tile0 = b"".join(
                    bytes(g.read_bytes(0x1000_0000 + bi * ld_y * elem_b, 128 * elem_b))
                    for bi in range(b)
                )
                ctr0 = struct.unpack("<I", g.read_bytes(0x1500_0000, 4))[0]
                return tile0, ctr0

            got_i3, ctr_i3 = run_sk("k_gemm_i3g128_rd32_h884_sm70", w_i3)
            self.assertEqual(ctr_i3, 0, f"sk_ctr[0] did not self-reset (out_flag={out_flag})")
            if check_f16:
                got_f16, ctr_f16 = run_sk("k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70", w_f16)
                self.assertEqual(ctr_f16, 0)
                self.assertEqual(got_i3, got_f16, f"SK 0-ULP mismatch out_flag={out_flag}")

            # Independent FP32 check on rows covering both row8_lp (0, 15) and scalar row_lp (16, 19)
            ref = _ref_matmul_f32([x_bits[i] for i in (0, 15, 16, 19)], w_f16_rows[:128])
            for idx_r, bi in enumerate((0, 15, 16, 19)):
                for c in range(128):
                    off = (bi * 128 + c) * elem_b
                    if out_flag == 2:
                        gv = _f16_val(struct.unpack_from("<H", got_i3, off)[0])
                        ev = ref[idx_r][c]
                    else:
                        gv = struct.unpack_from("<f", got_i3, off)[0]
                        ev = ref[idx_r][c] + (
                            struct.unpack_from("<f", y_init, (bi * ld_y + c) * 4)[0]
                            if out_flag == 1
                            else 0.0
                        )
                    self.assertAlmostEqual(gv, ev, delta=max(0.05, abs(ev) * 0.02))

    def test_06_swiglu_dp_half_n_full_n_extremes_and_subnormal(self) -> None:
        m_cta, k = 64, 512
        qg = _make_i3_rows(m_cta, k, seed=601)
        qu = _make_i3_rows(m_cta, k, seed=709)
        sg = _make_i3_scales(m_cta, k, seed=2)
        su = _make_i3_scales(m_cta, k, seed=5)
        # Inject extreme negative & positive gate/up rows (row 10: strong +gate, row 11: strong -gate)
        qg[10] = [7] * k
        sg[10] = [_f16_bits(0.5)] * (k // 128)
        qu[10] = [7] * k
        su[10] = [_f16_bits(0.0625)] * (k // 128)
        qg[11] = [0] * k
        sg[11] = [_f16_bits(0.5)] * (k // 128)
        qu[11] = [0] * k
        su[11] = [_f16_bits(0.25)] * (k // 128)
        # Inject subnormal scale row 33 (inside row5=1 half loaded by warps 4..7!)
        sg[33] = [SUBNORMAL_SCALE_U16] * (k // 128)
        su[33] = [SUBNORMAL_SCALE_U16 + 5] * (k // 128)

        wg_i3 = p3.pack_i3g128_rd32_matrix(qg, sg, m_cta, k)
        wu_i3 = p3.pack_i3g128_rd32_matrix(qu, su, m_cta, k)
        wg_f16_rows = _ref_i3_f16_rows(qg, sg)
        wu_f16_rows = _ref_i3_f16_rows(qu, su)
        wg_f16 = self._dequant_via_kernel(wg_i3, m_cta, k)
        wu_f16 = self._dequant_via_kernel(wu_i3, m_cta, k)
        self.assertEqual(wg_f16, _pack_f16_rows(wg_f16_rows))
        self.assertEqual(wu_f16, _pack_f16_rows(wu_f16_rows))

        # Half-N B=16 (with positive bias row 0 for +/- gate extremes) & B=128 (>4 GiB VA, state_va)
        for b, use_state, base_va, check_dq in (
            (16, False, 0x0_1000_0000, True),
            (128, True, 0x1_2000_0000, False),
        ):
            x_bits = _make_x_f16(b, k, scale=0.0625, seed=b + 1)
            x_bits[0] = [_f16_bits(0.125)] * k  # drives row 10 gate >> 0, row 11 gate << 0!
            x_raw = _pack_f16_rows(x_bits)
            y_va = base_va
            wg_va = base_va + 0x0100_0000
            wu_va = base_va + 0x0200_0000
            x_va = base_va + 0x0300_0000
            st_va = (base_va + 0x0400_0000) if use_state else 0

            def run_dual(kname: str, wgb: bytes, wub: bytes) -> bytes:
                g = emu_sm70.GlobalMemory()
                g.map_region(y_va, bytearray(b * m_cta * 2))
                g.map_region(wg_va, bytearray(wgb))
                g.map_region(wu_va, bytearray(wub))
                g.map_region(x_va, bytearray(x_raw))
                if use_state:
                    st = bytearray(64)
                    struct.pack_into("<I", st, 16, b)
                    g.map_region(st_va, st)
                cb = self._make_dual_cbuf(
                    out_va=y_va, w_gate_va=wg_va, w_up_va=wu_va, x_va=x_va,
                    m_total=64 * 80, k=k, ld_y=m_cta,
                    b_imm=0 if use_state else b, state_va=st_va, ld_x_bytes=k * 2,
                )
                self._run_cta(kname, g, cb, ctaid=(0, 0, 0))
                return bytes(g.read_bytes(y_va, b * m_cta * 2))

            got_i3 = run_dual("k_gemm_i3g128_rd32_swiglu_h884_sm70", wg_i3, wu_i3)
            if check_dq:
                got_dq = run_dual("k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70", wg_f16, wu_f16)
                self.assertEqual(got_i3, got_dq, f"SwiGLU 0-ULP mismatch at B={b}")

            rg = _ref_matmul_f32([x_bits[0], x_bits[b - 1]], wg_f16_rows)
            ru = _ref_matmul_f32([x_bits[0], x_bits[b - 1]], wu_f16_rows)
            for idx_r, bi in enumerate((0, b - 1)):
                vals = struct.unpack_from(f"<{m_cta}H", got_i3, bi * m_cta * 2)
                for c in range(m_cta):
                    exp_v = _ref_silu(rg[idx_r][c]) * ru[idx_r][c]
                    self.assertAlmostEqual(
                        _f16_val(vals[c]), exp_v, delta=max(0.05, abs(exp_v) * 0.03),
                        msg=f"SwiGLU B={b} row={bi} col={c}",
                    )
            # Confirm negative gate extreme (row 0, col 11) saturates to ~0.0, positive (col 10) >> 1
            r0 = struct.unpack_from(f"<{m_cta}H", got_i3, 0)
            self.assertLess(abs(_f16_val(r0[11])), 1e-3)
            self.assertGreater(_f16_val(r0[10]), 100.0)

        # Full-N B=256 (CTA 0) and B=512 (CTA 1, bn=1) at K=256
        k2 = 256
        qg2, qu2 = _make_i3_rows(m_cta, k2, seed=811), _make_i3_rows(m_cta, k2, seed=919)
        sg2, su2 = _make_i3_scales(m_cta, k2, seed=4), _make_i3_scales(m_cta, k2, seed=6)
        wg2_i3 = p3.pack_i3g128_rd32_matrix(qg2, sg2, m_cta, k2)
        wu2_i3 = p3.pack_i3g128_rd32_matrix(qu2, su2, m_cta, k2)
        wg2_f16 = _pack_f16_rows(_ref_i3_f16_rows(qg2, sg2))
        wu2_f16 = _pack_f16_rows(_ref_i3_f16_rows(qu2, su2))
        for b, m_total, cta_x, bn, check_f16 in (
            (256, 64 * 80, 0, 0, True),
            (512, 64 * 40, 1, 1, False),
        ):
            x_bits2 = _make_x_f16(b, k2, scale=0.0625, seed=b)
            x_raw = _pack_f16_rows(x_bits2)
            row_start = bn * 256
            runners = [("k_gemm_i3g128_rd32_swiglu_h884_sm70", wg2_i3, wu2_i3)]
            if check_f16:
                runners.append(("k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70", wg2_f16, wu2_f16))
            outs = []
            for kname, wgb, wub in runners:
                g = emu_sm70.GlobalMemory()
                g.map_region(0x1000_0000, bytearray(b * m_cta * 2))
                g.map_region(0x1100_0000, bytearray(wgb))
                g.map_region(0x1180_0000, bytearray(wub))
                g.map_region(0x1200_0000, bytearray(x_raw))
                cb = self._make_dual_cbuf(
                    out_va=0x1000_0000, w_gate_va=0x1100_0000, w_up_va=0x1180_0000,
                    x_va=0x1200_0000, m_total=m_total, k=k2, ld_y=m_cta, b_imm=b,
                )
                self._run_cta(kname, g, cb, ctaid=(cta_x, 0, 0))
                outs.append(bytes(g.read_bytes(0x1000_0000 + row_start * m_cta * 2, 256 * m_cta * 2)))
            if check_f16:
                self.assertEqual(outs[0], outs[1], f"SwiGLU full-N 0-ULP mismatch at B={b}")
            else:
                rg2 = _ref_matmul_f32([x_bits2[row_start + 5], x_bits2[row_start + 250]], _ref_i3_f16_rows(qg2, sg2))
                ru2 = _ref_matmul_f32([x_bits2[row_start + 5], x_bits2[row_start + 250]], _ref_i3_f16_rows(qu2, su2))
                for idx_s, lr in enumerate((5, 250)):
                    vals = struct.unpack_from(f"<{m_cta}H", outs[0], lr * m_cta * 2)
                    for c in (0, 1, 2, 32, 63):
                        ev = _ref_silu(rg2[idx_s][c]) * ru2[idx_s][c]
                        self.assertAlmostEqual(_f16_val(vals[c]), ev, delta=max(0.05, abs(ev) * 0.03))

    def test_07_swiglu_streamk_reduction_and_zero_batch_exit(self) -> None:
        # M_total = 15 * 64 = 960, K = 512 (K_tiles=16), B = 20 (hits row4_lp + scalar row_lp!)
        m_map, m_total, k, b = 128, 15 * 64, 512, 20
        qg = _make_i3_rows(m_map, k, seed=71)
        qu = _make_i3_rows(m_map, k, seed=97)
        sg = _make_i3_scales(m_map, k, seed=1)
        su = _make_i3_scales(m_map, k, seed=8)
        wg_i3 = p3.pack_i3g128_rd32_matrix(qg, sg, m_map, k)
        wu_i3 = p3.pack_i3g128_rd32_matrix(qu, su, m_map, k)
        wg_f16_rows = _ref_i3_f16_rows(qg, sg)
        wu_f16_rows = _ref_i3_f16_rows(qu, su)
        wg_f16 = _pack_f16_rows(wg_f16_rows)
        wu_f16 = _pack_f16_rows(wu_f16_rows)
        x_bits = _make_x_f16(b, k, scale=0.0625, seed=31)
        x_raw = _pack_f16_rows(x_bits)

        def run_sk(kname: str, wgb: bytes, wub: bytes) -> tuple[bytes, int]:
            g = emu_sm70.GlobalMemory()
            g.map_region(0x1000_0000, bytearray(b * m_map * 2))
            g.map_region(0x1100_0000, bytearray(wgb))
            g.map_region(0x1180_0000, bytearray(wub))
            g.map_region(0x1200_0000, bytearray(x_raw))
            g.map_region(0x1300_0000, bytearray(6 * SK_TILE_BYTES))
            g.map_region(0x1400_0000, bytearray(2 * SK_TILE_BYTES))
            g.map_region(0x1500_0000, bytearray(64))
            cb = self._make_dual_cbuf(
                out_va=0x1000_0000, w_gate_va=0x1100_0000, w_up_va=0x1180_0000,
                x_va=0x1200_0000, m_total=m_total, k=k, ld_y=m_map, b_imm=b,
                sk_part_va=0x1300_0000, sk_head_va=0x1400_0000, sk_ctr_va=0x1500_0000,
            )
            for cx in range(6):
                self._run_cta(kname, g, cb, ctaid=(cx, 0, 0))
            tile0 = b"".join(
                bytes(g.read_bytes(0x1000_0000 + bi * m_map * 2, 64 * 2)) for bi in range(b)
            )
            ctr0 = struct.unpack("<I", g.read_bytes(0x1500_0000, 4))[0]
            return tile0, ctr0

        got_i3, ctr_i3 = run_sk("k_gemm_i3g128_rd32_swiglu_h884_sm70", wg_i3, wu_i3)
        got_f16, ctr_f16 = run_sk("k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70", wg_f16, wu_f16)
        self.assertEqual(ctr_i3, 0, "SwiGLU sk_ctr[0] did not self-reset")
        self.assertEqual(ctr_f16, 0)
        self.assertEqual(got_i3, got_f16, "SwiGLU Stream-K 0-ULP mismatch")

        rg = _ref_matmul_f32([x_bits[0], x_bits[19]], wg_f16_rows[:64])
        ru = _ref_matmul_f32([x_bits[0], x_bits[19]], wu_f16_rows[:64])
        for idx_r, bi in enumerate((0, 19)):
            vals = struct.unpack_from("<64H", got_i3, bi * 64 * 2)
            for c in range(64):
                ev = _ref_silu(rg[idx_r][c]) * ru[idx_r][c]
                self.assertAlmostEqual(_f16_val(vals[c]), ev, delta=max(0.05, abs(ev) * 0.03))

        # B == 0 early exit (no memory mapped!) must exit cleanly without touching global memory
        empty_g = emu_sm70.GlobalMemory()
        self._run_cta(
            "k_gemm_i3g128_rd32_h884_sm70", empty_g,
            self._make_single_cbuf(y0_va=0, w0_va=0, x_va=0, m_total=128, k=256, out_flag=2, ld_y0=128, b_imm=0),
        )
        self._run_cta(
            "k_gemm_i3g128_rd32_swiglu_h884_sm70", empty_g,
            self._make_dual_cbuf(out_va=0, w_gate_va=0, w_up_va=0, x_va=0, m_total=64, k=256, b_imm=0),
        )

    def test_08_host_prefill_dispatch_wiring_zero_dq(self) -> None:
        eng = (REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm").read_text(encoding="utf-8")

        self.assertIn("extern k_gemm_i3g128_rd32_h884_sm70", eng)
        self.assertIn("extern k_gemm_i3g128_rd32_swiglu_h884_sm70", eng)

        # 1. Single GEMM helper (emit_dq_and_gemm): skips DQ & dispatches fused kernel (48x ffn_down)
        m_dq = re.search(
            r"cmp\s+eax,\s*QT_I8G64_RD32\s+je\s+\.chk_rd32_skip\s+"
            r"cmp\s+eax,\s*QT_I3G128_RD32\s+je\s+\.chk_rd32_skip",
            eng,
        )
        self.assertIsNotNone(m_dq, "emit_dq_and_gemm missing QT_I3G128_RD32 skip_dq guard")
        self.assertIn("lea     rsi, [rel k_gemm_i3g128_rd32_h884_sm70]", eng)

        # 2. GDN 2-way fused QKV+gate (48x gdn_qkv + 48x gdn_gate = 96 DQ QMDs eliminated)
        gq_block = eng.split(".gq_std_path:", 1)[0].rsplit("g_prof_tmp_dq", 1)[1]
        self.assertIn("SL_GDN_QKV*GSLOT_SIZE", gq_block)
        self.assertIn("SL_GDN_GATE*GSLOT_SIZE", gq_block)
        self.assertIn("QT_I3G128_RD32", gq_block)
        self.assertIn("EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400", gq_block)
        self.assertNotIn("emit_dq_slot_qmd", gq_block)

        # 3. Full-Attn 3-way fused Q+K+V (generalized for homogeneous QT_I3G128_RD32)
        aq_block = eng.split(".aq_std_path:", 1)[0].rsplit("g_prof_tmp_dq", 1)[1]
        self.assertIn("SL_ATT_Q*GSLOT_SIZE", aq_block)
        self.assertIn("SL_ATT_K*GSLOT_SIZE", aq_block)
        self.assertIn("SL_ATT_V*GSLOT_SIZE", aq_block)
        self.assertIn("QT_I3G128_RD32", aq_block)
        self.assertIn("EMIT_Q  k_gemm_i3g128_rd32_h884_sm70, 80, 1, 256, 192, 0xc400", aq_block)
        self.assertNotIn("emit_dq_slot_qmd", aq_block)

        # 4. FFN Dual-SwiGLU (64x ffn_gate + 64x ffn_up = 128 DQ QMDs eliminated)
        ffn_block = eng.split(".ffn_std_path:", 1)[0].rsplit("2a. ffn_gate (8704 x 5120):", 1)[1]
        self.assertIn("QT_I3G128_RD32", ffn_block)
        self.assertIn("mark_prof_dq", ffn_block)
        self.assertIn("EMIT_Q  k_gemm_i3g128_rd32_swiglu_h884_sm70, 80, 1, 256, 192, 0xc400", ffn_block)
        self.assertNotIn("emit_dq_slot_qmd", ffn_block)

        # Verify built host object references both new symbols (when built on Linux x86-64)
        if ENG_OBJ_PATH.is_file():
            nm_out = subprocess.check_output(["nm", "-u", str(ENG_OBJ_PATH)], text=True)
            self.assertIn("k_gemm_i3g128_rd32_h884_sm70", nm_out)
            self.assertIn("k_gemm_i3g128_rd32_swiglu_h884_sm70", nm_out)


if __name__ == "__main__":
    unittest.main()
