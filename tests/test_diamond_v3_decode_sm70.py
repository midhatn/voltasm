#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator & static regression tests for Diamond v3 fused decode GEMVs.

Validates all three strictly tail-appended kernels in
engine/kernels/kernels_diamond_v3_decode_sm70.asm:
  1. k_gemv_bn8_ffn_swiglu_i3g128_sm70   (Split-Lane BM=16, 8w, gate+up+SwiGLU -> FP16)
  2. k_gemv_bn8_i3g128_bm32_multi_sm70   (BM=32, 8w, 1/2/3-way fused QKV+gate / Q+K+V)
  3. k_gemv_bn8_i3g128_16w_sm70          (BM=32, 16w, K_STEP=512, 32 warps/SM on M=5120)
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

# Exact prefix ending right after kernels_diamond_v3_fast_sm70.asm (198 kernels, 108,432 slots)
PRIOR_PREFIX_BYTES = 1_734_912
PRIOR_PREFIX_SHA256 = "fe20a4cedb63cd14550fccbd25b119f77e5ed588779bc809923fbde6ef54761d"
EXPECTED_TAIL_BYTES = 17_408
EXPECTED_TAIL_SHA256 = "b099d0c16a807075e8134b76355e9025418056dc55d1115f85a9a7f2c8fe1918"

NEW_DECODE_KERNELS: dict[str, int] = {
    "k_gemv_bn8_ffn_swiglu_i3g128_sm70": 59,
    "k_gemv_bn8_i3g128_bm32_multi_sm70": 59,
    "k_gemv_bn8_i3g128_16w_sm70": 59,
}

SUBNORMAL_SCALE_U16 = 0x001F  # 31 * 2^-24 (IEEE-754 binary16 subnormal)
MIN_SUBNORMAL_U16 = 0x0001    # 1 * 2^-24 (smallest binary16 subnormal)
F32_NEG_LOG2E = struct.unpack("<f", struct.pack("<I", 0xBFB8AA3B))[0]


def _cbuf_u64(cb: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cb.write_u32(off, val & 0xFFFFFFFF)
    cb.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


def _f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def _f16_bits(val: float) -> int:
    return p3.f32_to_f16_bits_strict(val)


def _f16_ulp(a: int, b: int) -> int:
    a &= 0xFFFF
    b &= 0xFFFF
    if (a & 0x7FFF) == 0 and (b & 0x7FFF) == 0:
        return 0
    if a == b:
        return 0
    ia = -(a & 0x7FFF) if (a & 0x8000) else a
    ib = -(b & 0x7FFF) if (b & 0x8000) else b
    return abs(ia - ib)


def _f32_ulp(a: int, b: int) -> int:
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    if (a & 0x7FFFFFFF) == 0 and (b & 0x7FFFFFFF) == 0:
        return 0
    if a == b:
        return 0
    ia = -(a & 0x7FFFFFFF) if (a & 0x80000000) else a
    ib = -(b & 0x7FFFFFFF) if (b & 0x80000000) else b
    return abs(ia - ib)


def _f32_swiglu_to_f16_bits(gate_u32: int, up_u32: int) -> int:
    g = struct.unpack("<f", struct.pack("<I", gate_u32))[0]
    u = struct.unpack("<f", struct.pack("<I", up_u32))[0]
    t = _f32(g * F32_NEG_LOG2E)
    if t > 128.0:
        ex = float("inf")
    elif t < -150.0:
        ex = 0.0
    else:
        ex = _f32(math.pow(2.0, t))
    denom = _f32(ex + 1.0)
    sig = 0.0 if math.isinf(denom) else _f32(1.0 / denom)
    silu = _f32(g * sig)
    prod = _f32(silu * u)
    try:
        return struct.unpack("<H", struct.pack("<e", prod))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, prod) < 0 else 0x7C00


def _make_i3_rows(m: int, k: int, seed: int) -> list[list[int]]:
    rows: list[list[int]] = []
    for r in range(m):
        if r == 0:
            row = [c & 7 for c in range(k)]
        elif r == 1:
            row = [4] * k  # exact zero (q - 4 == 0)
        elif r == 2:
            row = [0 if (c & 1) == 0 else 7 for c in range(k)]
        elif r == 16:
            row = [7 - (c & 7) for c in range(k)]  # odd half boundary inside 32-row tile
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
    return [
        [_f16_bits((((bi * 19 + c * 7 + 3 + seed) % 11) - 5) * scale) for c in range(k)]
        for bi in range(b)
    ]


def _pack_f16_rows(rows: list[list[int]]) -> bytes:
    return b"".join(struct.pack(f"<{len(r)}H", *r) for r in rows)


def _check_cumulative_bar_stall_lt2(blob: bytes) -> list[tuple[int, str, int, int]]:
    n = len(blob) // 16
    hits: list[tuple[int, str, int, int]] = []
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


class TestDiamondV3DecodeSm70(unittest.TestCase):
    """Static audit and emu_sm70 verification for fused INT3 g=128 B<=8 decode GEMVs."""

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
        *,
        block_x: int = 256,
        ctaid: tuple[int, int, int] = (0, 0, 0),
        smem_size: int = 0x2400,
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
        emu.run_cta(block=(block_x, 1, 1), ctaid=ctaid, smem=emu_sm70.SharedMemory(smem_size))

    def _run_ref_8w(
        self,
        w_bytes: bytes,
        x_raw: bytes,
        *,
        m: int,
        k: int,
        b: int,
        out_flag: int = 0,
        ctaid_xs: tuple[int, ...] = (0,),
        y_init: bytes | None = None,
    ) -> bytes:
        elem_b = 2 if out_flag == 2 else 4
        out_sz = b * m * elem_b
        out_va = 0x1000_0000
        w_va = 0x1100_0000
        x_va = 0x1200_0000
        g = emu_sm70.GlobalMemory()
        g.map_region(out_va, bytearray(y_init if y_init is not None else out_sz))
        g.map_region(w_va, bytearray(w_bytes))
        g.map_region(x_va, bytearray(x_raw))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, out_va)
        _cbuf_u64(cb, 0x168, w_va)
        _cbuf_u64(cb, 0x170, x_va)
        _cbuf_u64(cb, 0x178, 0)
        cb.write_u32(0x180, m)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, m)
        cb.write_u32(0x18C, out_flag)
        cb.write_u32(0x190, 1)  # split_k = 1
        cb.write_u32(0x194, m)  # m_active = m
        cb.write_u32(0x198, b)
        for cx in ctaid_xs:
            self._run_cta("k_gemv_bn8_hmma_i3g128_sm70", g, cb, ctaid=(cx, 0, 0), smem_size=0x2400)
        return bytes(g.read_bytes(out_va, out_sz))

    def test_01_static_invariants_prefix_tail_and_hazards(self) -> None:
        self.assertGreaterEqual(len(self.img.entries), 198 + len(NEW_DECODE_KERNELS))
        self.assertGreaterEqual(len(self.img.data), PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES)
        prefix_sha = hashlib.sha256(self.img.data[:PRIOR_PREFIX_BYTES]).hexdigest()
        self.assertEqual(prefix_sha, PRIOR_PREFIX_SHA256, "prior 198 kernels modified!")
        tail_sha = hashlib.sha256(
            self.img.data[PRIOR_PREFIX_BYTES : PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES]
        ).hexdigest()
        self.assertEqual(tail_sha, EXPECTED_TAIL_SHA256, "Diamond v3 decode tail changed!")

        for name, expected_max_r in NEW_DECODE_KERNELS.items():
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
            self.assertLessEqual(max_r, 63, f"{name}: maxR=R{max_r} exceeds regs=64")
            self.assertEqual(max_r, expected_max_r, f"{name}: maxR=R{max_r} != R{expected_max_r}")
            bad_h = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
            self.assertEqual(bad_h, [], f"{name}: hazards={bad_h}")
            dis = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk, f"{name}: rt fail")
            self.assertEqual(_check_cumulative_bar_stall_lt2(chunk), [], f"{name}: <2c arm window")
            self.assertNotIn("HMUL2.FTZ", dis, f"{name}: HMUL2 must be non-FTZ")

        ka = (REPO_ROOT / "engine" / "kernels" / "kernels_all_q38.asm").read_text(encoding="utf-8")
        inc_lines = [ln.strip() for ln in ka.splitlines() if ln.strip().startswith("%include ")]
        fast_idx = inc_lines.index('%include "kernels_diamond_v3_fast_sm70.asm"')
        self.assertEqual(inc_lines[fast_idx + 1], '%include "kernels_diamond_v3_decode_sm70.asm"')

    def test_02_ffn_swiglu_b1_b3_b8_even_odd_swap_and_high_va(self) -> None:
        m, k = 64, 512
        wg = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(m, k, seed=11), _make_i3_scales(m, k, seed=2), m, k
        )
        wu = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(m, k, seed=37), _make_i3_scales(m, k, seed=5), m, k
        )

        cases = [
            # (B, swap_gu, tiles, use_state, base_va)
            (1, 0, (0, 1, 3), False, 0x0_1000_0000),
            (3, 1, (0, 1), True, 0x1_1000_0000),   # >4 GiB VA + swap_gu=1 + state_va
            (8, 0, (0, 1), False, 0x0_1000_0000),
        ]
        max_ulp = 0
        for b, swap_gu, tiles, use_state, base_va in cases:
            x_raw = _pack_f16_rows(_make_x_f16(b, k, scale=0.0625, seed=b * 7 + swap_gu))
            bm_set = tuple(sorted({t >> 1 for t in tiles}))
            ref_g = struct.unpack(
                f"<{b * m}I", self._run_ref_8w(wg, x_raw, m=m, k=k, b=b, out_flag=0, ctaid_xs=bm_set)
            )
            ref_u = struct.unpack(
                f"<{b * m}I", self._run_ref_8w(wu, x_raw, m=m, k=k, b=b, out_flag=0, ctaid_xs=bm_set)
            )
            out_va = base_va
            w0_va = base_va + 0x0100_0000
            w1_va = base_va + 0x0200_0000
            x_va = base_va + 0x0300_0000
            st_va = (base_va + 0x0400_0000) if use_state else 0
            sentinel = bytes([0x5A, 0xA5]) * (b * m)
            g = emu_sm70.GlobalMemory()
            g.map_region(out_va, bytearray(sentinel))
            g.map_region(w0_va, bytearray(wu if swap_gu else wg))
            g.map_region(w1_va, bytearray(wg if swap_gu else wu))
            g.map_region(x_va, bytearray(x_raw))
            if use_state:
                st = bytearray(64)
                struct.pack_into("<I", st, 16, b)
                g.map_region(st_va, st)

            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, out_va)
            _cbuf_u64(cb, 0x168, w0_va)
            _cbuf_u64(cb, 0x170, x_va)
            _cbuf_u64(cb, 0x178, st_va)
            cb.write_u32(0x180, m)
            cb.write_u32(0x184, k)
            cb.write_u32(0x188, swap_gu)
            cb.write_u32(0x198, 0 if use_state else b)
            _cbuf_u64(cb, 0x1A0, w1_va)

            for tid in tiles:
                self._run_cta("k_gemv_bn8_ffn_swiglu_i3g128_sm70", g, cb, ctaid=(tid, 0, 0))

            got = struct.unpack(f"<{b * m}H", g.read_bytes(out_va, b * m * 2))
            touched_rows = {r for t in tiles for r in range(t * 16, t * 16 + 16)}
            for bi in range(b):
                for r in range(m):
                    idx = bi * m + r
                    if r in touched_rows:
                        exp = _f32_swiglu_to_f16_bits(ref_g[idx], ref_u[idx])
                        ulp = _f16_ulp(got[idx], exp)
                        max_ulp = max(max_ulp, ulp)
                        self.assertLessEqual(
                            ulp, 1,
                            f"swiglu B={b} swap={swap_gu} b={bi} r={r}: "
                            f"got=0x{got[idx]:04x} exp=0x{exp:04x} ulp={ulp}",
                        )
                    else:
                        self.assertEqual(got[idx], 0xA55A, f"untouched ({bi},{r}) clobbered")

        # B == 0 and OOB tile_id early exits touch zero memory
        empty_g = emu_sm70.GlobalMemory()
        cb_z = emu_sm70.ConstantMemory()
        cb_z.write_u32(0x180, 32)
        cb_z.write_u32(0x184, 256)
        cb_z.write_u32(0x198, 0)
        self._run_cta("k_gemv_bn8_ffn_swiglu_i3g128_sm70", empty_g, cb_z, ctaid=(0, 0, 0))
        cb_z.write_u32(0x198, 1)
        self._run_cta("k_gemv_bn8_ffn_swiglu_i3g128_sm70", empty_g, cb_z, ctaid=(2, 0, 0))
        self.assertLessEqual(max_ulp, 1)

    def test_03_ffn_swiglu_subnormal_scales_saturation_and_b_clamp(self) -> None:
        m, k = 32, 256
        qg = [[7] * k for _ in range(m)]
        qu = [[7] * k for _ in range(m)]
        sg = [[_f16_bits(1.0), _f16_bits(1.0)] for _ in range(m)]
        su = [[_f16_bits(1.0), _f16_bits(1.0)] for _ in range(m)]

        # Row 0: min subnormal 0x0001 on gate & up (with large X -> non-zero iff non-FTZ!)
        sg[0] = [MIN_SUBNORMAL_U16, MIN_SUBNORMAL_U16]
        su[0] = [_f16_bits(4.0), _f16_bits(4.0)]
        # Row 1: subnormal 0x001F on g=0, min subnormal 0x0001 on g=1
        sg[1] = [SUBNORMAL_SCALE_U16, MIN_SUBNORMAL_U16]
        su[1] = [_f16_bits(2.0), _f16_bits(2.0)]
        # Row 2: extreme negative gate (q=0 -> -4) -> SiLU -> exact 0.0h, zero NaN
        qg[2] = [0] * k
        sg[2] = [_f16_bits(4.0), _f16_bits(4.0)]
        su[2] = [_f16_bits(4.0), _f16_bits(4.0)]
        # Row 3: extreme positive gate + positive up -> +inf FP16 saturation
        sg[3] = [_f16_bits(16.0), _f16_bits(16.0)]
        su[3] = [_f16_bits(16.0), _f16_bits(16.0)]
        # Row 4: extreme positive gate + negative up -> -inf FP16 saturation
        qu[4] = [0] * k
        sg[4] = [_f16_bits(16.0), _f16_bits(16.0)]
        su[4] = [_f16_bits(16.0), _f16_bits(16.0)]
        # Row 17 (odd half): subnormal 0x001F scale
        sg[17] = [SUBNORMAL_SCALE_U16, SUBNORMAL_SCALE_U16]
        su[17] = [_f16_bits(8.0), _f16_bits(8.0)]

        wg = p3.pack_i3g128_rd32_matrix(qg, sg, m, k)
        wu = p3.pack_i3g128_rd32_matrix(qu, su, m, k)
        x_bits = [[_f16_bits(4.0)] * k]  # large positive X keeps subnormal dot products in FP16 range
        x_raw = _pack_f16_rows(x_bits)

        ref_g = struct.unpack("<32I", self._run_ref_8w(wg, x_raw, m=m, k=k, b=1, out_flag=0))
        ref_u = struct.unpack("<32I", self._run_ref_8w(wu, x_raw, m=m, k=k, b=1, out_flag=0))

        g = emu_sm70.GlobalMemory()
        g.map_region(0x1000_0000, bytearray(m * 2))
        g.map_region(0x1100_0000, bytearray(wg))
        g.map_region(0x1200_0000, bytearray(wu))
        g.map_region(0x1300_0000, bytearray(x_raw))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, 0x1000_0000)
        _cbuf_u64(cb, 0x168, 0x1100_0000)
        _cbuf_u64(cb, 0x170, 0x1300_0000)
        _cbuf_u64(cb, 0x178, 0)
        cb.write_u32(0x180, m)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, 0)
        cb.write_u32(0x198, 1)
        _cbuf_u64(cb, 0x1A0, 0x1200_0000)
        for tid in (0, 1):
            self._run_cta("k_gemv_bn8_ffn_swiglu_i3g128_sm70", g, cb, ctaid=(tid, 0, 0))
        got = struct.unpack("<32H", g.read_bytes(0x1000_0000, m * 2))

        for r in range(m):
            exp = _f32_swiglu_to_f16_bits(ref_g[r], ref_u[r])
            self.assertFalse((got[r] & 0x7FFF) > 0x7C00, f"NaN at row {r}: 0x{got[r]:04x}")
            if (exp & 0x7FFF) == 0x7C00:
                self.assertEqual(got[r], exp, f"inf sign mismatch at row {r}")
            else:
                self.assertLessEqual(_f16_ulp(got[r], exp), 1, f"row {r}: 0x{got[r]:04x} vs 0x{exp:04x}")
        self.assertNotEqual(got[0] & 0x7FFF, 0, "0x0001 min subnormal flushed to zero!")
        self.assertNotEqual(got[1] & 0x7FFF, 0, "0x001F subnormal flushed to zero!")
        self.assertNotEqual(got[17] & 0x7FFF, 0, "odd-half 0x001F subnormal flushed to zero!")
        self.assertEqual(got[2] & 0x7FFF, 0, "extreme negative gate must yield 0.0h")
        self.assertEqual(got[3], 0x7C00, "extreme positive overflow must yield +inf")
        self.assertEqual(got[4], 0xFC00, "extreme negative overflow must yield -inf")

        # B > 8 via state_va clamps to B = 8 and never writes past batch slot 7
        g_cl = emu_sm70.GlobalMemory()
        g_cl.map_region(0x1000_0000, bytearray(bytes([0x5A, 0xA5]) * (9 * m)))
        g_cl.map_region(0x1100_0000, bytearray(wg))
        g_cl.map_region(0x1200_0000, bytearray(wu))
        g_cl.map_region(0x1300_0000, bytearray(_pack_f16_rows(_make_x_f16(8, k, seed=9))))
        st = bytearray(64)
        struct.pack_into("<I", st, 16, 12)
        g_cl.map_region(0x1400_0000, st)
        _cbuf_u64(cb, 0x178, 0x1400_0000)
        cb.write_u32(0x198, 0)
        self._run_cta("k_gemv_bn8_ffn_swiglu_i3g128_sm70", g_cl, cb, ctaid=(0, 0, 0))
        row8 = struct.unpack(f"<{m}H", g_cl.read_bytes(0x1000_0000 + 8 * m * 2, m * 2))
        self.assertEqual(row8, (0xA55A,) * m, "B > 8 clamp failed (wrote batch slot 8)")

    def test_04_bm32_multi_1way_2way_3way_out_flags_subnormal_and_high_va(self) -> None:
        k = 512
        w0 = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(64, k, seed=3), _make_i3_scales(64, k, seed=1), 64, k
        )
        w1 = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(32, k, seed=17), _make_i3_scales(32, k, seed=4), 32, k
        )
        w2 = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(32, k, seed=41), _make_i3_scales(32, k, seed=6), 32, k
        )

        # 1-way: B=1, out_flag=0 (F32), ldY0=0 -> defaults to M_total=64, ctaid=1
        x1 = _pack_f16_rows(_make_x_f16(1, k, scale=0.0625, seed=1))
        ref_1w = self._run_ref_8w(w0, x1, m=64, k=k, b=1, out_flag=0, ctaid_xs=(1,))
        g = emu_sm70.GlobalMemory()
        g.map_region(0x1000_0000, bytearray(64 * 4))
        g.map_region(0x1100_0000, bytearray(w0))
        g.map_region(0x1200_0000, bytearray(x1))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, 0x1000_0000)
        _cbuf_u64(cb, 0x168, 0x1100_0000)
        _cbuf_u64(cb, 0x170, 0x1200_0000)
        _cbuf_u64(cb, 0x178, 0)
        cb.write_u32(0x180, 64)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, 0)   # ldY0=0 -> M_total
        cb.write_u32(0x18C, 0)   # out_flag=0 (F32)
        cb.write_u32(0x190, 0)   # 1-way
        cb.write_u32(0x194, 0)
        cb.write_u32(0x198, 1)
        self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", g, cb, ctaid=(1, 0, 0))
        self.assertEqual(bytes(g.read_bytes(0x1000_0000, 64 * 4)), ref_1w, "1-way F32 0-ULP mismatch")

        # 2-way (GDN qkv+gate): B=5 via state_va, out_flag=1 (F32 add), >4 GiB VA
        b2 = 5
        x5 = _pack_f16_rows(_make_x_f16(b2, k, scale=0.0625, seed=5))
        y0_init = b"".join(struct.pack("<f", ((i * 7) % 13 - 6) * 0.25) for i in range(b2 * 64))
        y1_init = b"".join(struct.pack("<f", ((i * 5) % 11 - 5) * 0.5) for i in range(b2 * 32))
        ref_y0 = self._run_ref_8w(w0, x5, m=64, k=k, b=b2, out_flag=1, ctaid_xs=(1,), y_init=y0_init)
        ref_y1 = self._run_ref_8w(w1, x5, m=32, k=k, b=b2, out_flag=1, ctaid_xs=(0,), y_init=y1_init)
        base = 0x1_2000_0000
        g = emu_sm70.GlobalMemory()
        g.map_region(base + 0x0000_0000, bytearray(y0_init))
        g.map_region(base + 0x0100_0000, bytearray(y1_init))
        g.map_region(base + 0x0200_0000, bytearray(w0))
        g.map_region(base + 0x0300_0000, bytearray(w1))
        g.map_region(base + 0x0400_0000, bytearray(x5))
        st = bytearray(64)
        struct.pack_into("<I", st, 16, b2)
        g.map_region(base + 0x0500_0000, st)
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, base + 0x0000_0000)
        _cbuf_u64(cb, 0x168, base + 0x0200_0000)
        _cbuf_u64(cb, 0x170, base + 0x0400_0000)
        _cbuf_u64(cb, 0x178, base + 0x0500_0000)
        cb.write_u32(0x180, 96)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, 64)
        cb.write_u32(0x18C, 1)   # out_flag=1 (F32 add)
        cb.write_u32(0x190, 2)   # bm_split1 = 64 / 32
        cb.write_u32(0x194, 0)   # 2-way
        cb.write_u32(0x198, 0)
        _cbuf_u64(cb, 0x1A0, base + 0x0300_0000)
        _cbuf_u64(cb, 0x1A8, base + 0x0100_0000)
        cb.write_u32(0x1B0, 32)
        for cx in (1, 2):
            self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", g, cb, ctaid=(cx, 0, 0))
        self.assertEqual(bytes(g.read_bytes(base, len(ref_y0))), ref_y0, "2-way Y0 0-ULP mismatch")
        self.assertEqual(bytes(g.read_bytes(base + 0x0100_0000, len(ref_y1))), ref_y1, "2-way Y1 0-ULP mismatch")

        # 3-way (Attn Q+K+V): B=8, out_flag=2 (F16)
        b3 = 8
        x8 = _pack_f16_rows(_make_x_f16(b3, k, scale=0.0625, seed=8))
        ref_q = self._run_ref_8w(w0, x8, m=64, k=k, b=b3, out_flag=2, ctaid_xs=(0,))
        ref_k = self._run_ref_8w(w1, x8, m=32, k=k, b=b3, out_flag=2, ctaid_xs=(0,))
        ref_v = self._run_ref_8w(w2, x8, m=32, k=k, b=b3, out_flag=2, ctaid_xs=(0,))
        g = emu_sm70.GlobalMemory()
        g.map_region(0x1000_0000, bytearray(b3 * 64 * 2))
        g.map_region(0x1010_0000, bytearray(b3 * 32 * 2))
        g.map_region(0x1020_0000, bytearray(b3 * 32 * 2))
        g.map_region(0x1100_0000, bytearray(w0))
        g.map_region(0x1110_0000, bytearray(w1))
        g.map_region(0x1120_0000, bytearray(w2))
        g.map_region(0x1200_0000, bytearray(x8))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, 0x1000_0000)
        _cbuf_u64(cb, 0x168, 0x1100_0000)
        _cbuf_u64(cb, 0x170, 0x1200_0000)
        _cbuf_u64(cb, 0x178, 0)
        cb.write_u32(0x180, 128)
        cb.write_u32(0x184, k)
        cb.write_u32(0x188, 64)
        cb.write_u32(0x18C, 2)   # out_flag=2 (F16)
        cb.write_u32(0x190, 2)   # bm_split1 = 64 / 32
        cb.write_u32(0x194, 3)   # bm_split2 = 96 / 32
        cb.write_u32(0x198, b3)
        _cbuf_u64(cb, 0x1A0, 0x1110_0000)
        _cbuf_u64(cb, 0x1A8, 0x1010_0000)
        cb.write_u32(0x1B0, 32)
        cb.write_u32(0x1B4, 32)
        _cbuf_u64(cb, 0x1B8, 0x1120_0000)
        _cbuf_u64(cb, 0x1C0, 0x1020_0000)
        for cx in (0, 2, 3):
            self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", g, cb, ctaid=(cx, 0, 0))
        self.assertEqual(bytes(g.read_bytes(0x1000_0000, len(ref_q))), ref_q, "3-way Q 0-ULP mismatch")
        self.assertEqual(bytes(g.read_bytes(0x1010_0000, len(ref_k))), ref_k, "3-way K 0-ULP mismatch")
        self.assertEqual(bytes(g.read_bytes(0x1020_0000, len(ref_v))), ref_v, "3-way V 0-ULP mismatch")

        # Subnormal scales (0x0001, 0x001F) -> 0-ULP bit-exact & non-zero
        ws = p3.pack_i3g128_rd32_matrix(
            [[7] * 256 for _ in range(32)],
            [[MIN_SUBNORMAL_U16, SUBNORMAL_SCALE_U16] for _ in range(32)],
            32, 256,
        )
        xs = _pack_f16_rows([[_f16_bits(2.0)] * 256])
        ref_s = self._run_ref_8w(ws, xs, m=32, k=256, b=1, out_flag=0)
        gs = emu_sm70.GlobalMemory()
        gs.map_region(0x1000_0000, bytearray(32 * 4))
        gs.map_region(0x1100_0000, bytearray(ws))
        gs.map_region(0x1200_0000, bytearray(xs))
        cbs = emu_sm70.ConstantMemory()
        _cbuf_u64(cbs, 0x160, 0x1000_0000)
        _cbuf_u64(cbs, 0x168, 0x1100_0000)
        _cbuf_u64(cbs, 0x170, 0x1200_0000)
        cbs.write_u32(0x180, 32)
        cbs.write_u32(0x184, 256)
        cbs.write_u32(0x198, 1)
        self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", gs, cbs, ctaid=(0, 0, 0))
        got_s = bytes(gs.read_bytes(0x1000_0000, 32 * 4))
        self.assertEqual(got_s, ref_s, "multi subnormal 0-ULP mismatch")
        self.assertGreater(struct.unpack_from("<f", got_s, 0)[0], 0.0)

        # B == 0 & OOB early exit touch zero memory
        empty_g = emu_sm70.GlobalMemory()
        cbs.write_u32(0x198, 0)
        self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", empty_g, cbs, ctaid=(0, 0, 0))
        cbs.write_u32(0x198, 1)
        self._run_cta("k_gemv_bn8_i3g128_bm32_multi_sm70", empty_g, cbs, ctaid=(1, 0, 0))

    def test_05_16w_k512_k1024_out_flags_subnormal_and_high_va(self) -> None:
        max_f32_ulp = 0
        max_f16_ulp = 0

        # 1. K=512 (1 even+odd SB pair), M=64, ctaid=1, B=1, out_flag=0 (F32), >4 GiB VA
        m1, k1 = 64, 512
        w512 = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(m1, k1, seed=23), _make_i3_scales(m1, k1, seed=3), m1, k1
        )
        x1 = _pack_f16_rows(_make_x_f16(1, k1, scale=0.0625, seed=11))
        ref1 = struct.unpack("<64I", self._run_ref_8w(w512, x1, m=m1, k=k1, b=1, out_flag=0, ctaid_xs=(1,)))
        base = 0x1_3000_0000
        g = emu_sm70.GlobalMemory()
        g.map_region(base, bytearray(m1 * 4))
        g.map_region(base + 0x0100_0000, bytearray(w512))
        g.map_region(base + 0x0200_0000, bytearray(x1))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, base)
        _cbuf_u64(cb, 0x168, base + 0x0100_0000)
        _cbuf_u64(cb, 0x170, base + 0x0200_0000)
        _cbuf_u64(cb, 0x178, 0)
        cb.write_u32(0x180, m1)
        cb.write_u32(0x184, k1)
        cb.write_u32(0x188, 0)  # stride=0 -> M
        cb.write_u32(0x18C, 0)
        cb.write_u32(0x198, 1)
        self._run_cta(
            "k_gemv_bn8_i3g128_16w_sm70", g, cb, block_x=512, ctaid=(1, 0, 0), smem_size=0x4800
        )
        got1 = struct.unpack("<64I", g.read_bytes(base, m1 * 4))
        self.assertEqual(got1[:32], (0,) * 32)
        for r in range(32, 64):
            ulp = _f32_ulp(got1[r], ref1[r])
            max_f32_ulp = max(max_f32_ulp, ulp)
            self.assertLessEqual(ulp, 8, f"16w K=512 B=1 r={r}: ulp={ulp}")

        # 2. K=512, B=4 via state_va, out_flag=1 (F32 add)
        x4 = _pack_f16_rows(_make_x_f16(4, k1, scale=0.0625, seed=14))
        y_init = b"".join(struct.pack("<f", ((i * 9) % 15 - 7) * 0.25) for i in range(4 * m1))
        ref4 = struct.unpack(
            f"<{4 * m1}I",
            self._run_ref_8w(w512, x4, m=m1, k=k1, b=4, out_flag=1, ctaid_xs=(0,), y_init=y_init),
        )
        g = emu_sm70.GlobalMemory()
        g.map_region(0x1000_0000, bytearray(y_init))
        g.map_region(0x1100_0000, bytearray(w512))
        g.map_region(0x1200_0000, bytearray(x4))
        st = bytearray(64)
        struct.pack_into("<I", st, 16, 4)
        g.map_region(0x1300_0000, st)
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, 0x1000_0000)
        _cbuf_u64(cb, 0x168, 0x1100_0000)
        _cbuf_u64(cb, 0x170, 0x1200_0000)
        _cbuf_u64(cb, 0x178, 0x1300_0000)
        cb.write_u32(0x180, m1)
        cb.write_u32(0x184, k1)
        cb.write_u32(0x188, m1)
        cb.write_u32(0x18C, 1)
        cb.write_u32(0x198, 0)
        self._run_cta(
            "k_gemv_bn8_i3g128_16w_sm70", g, cb, block_x=512, ctaid=(0, 0, 0), smem_size=0x4800
        )
        got4 = struct.unpack(f"<{4 * m1}I", g.read_bytes(0x1000_0000, 4 * m1 * 4))
        for bi in range(4):
            for r in range(32):
                idx = bi * m1 + r
                ulp = _f32_ulp(got4[idx], ref4[idx])
                max_f32_ulp = max(max_f32_ulp, ulp)
                self.assertLessEqual(ulp, 8, f"16w K=512 B=4 add ({bi},{r}): ulp={ulp}")
            for r in range(32, 64):
                self.assertEqual(got4[bi * m1 + r], ref4[bi * m1 + r])

        # 3. K=1024 (2 even+odd SB pairs -> exercises +6400 B W stride, +1024 B X stride, 0x2000 xor)
        #    B=8, out_flag=0 (F32) and out_flag=2 (F16)
        m2, k2 = 32, 1024
        w1024 = p3.pack_i3g128_rd32_matrix(
            _make_i3_rows(m2, k2, seed=53), _make_i3_scales(m2, k2, seed=7), m2, k2
        )
        x8 = _pack_f16_rows(_make_x_f16(8, k2, scale=0.0625, seed=19))
        for out_flag in (0, 2):
            elem_b = 2 if out_flag == 2 else 4
            fmt = f"<{8 * m2}{'H' if out_flag == 2 else 'I'}"
            ref8 = struct.unpack(
                fmt, self._run_ref_8w(w1024, x8, m=m2, k=k2, b=8, out_flag=out_flag)
            )
            g = emu_sm70.GlobalMemory()
            g.map_region(0x1000_0000, bytearray(8 * m2 * elem_b))
            g.map_region(0x1100_0000, bytearray(w1024))
            g.map_region(0x1200_0000, bytearray(x8))
            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, 0x1000_0000)
            _cbuf_u64(cb, 0x168, 0x1100_0000)
            _cbuf_u64(cb, 0x170, 0x1200_0000)
            cb.write_u32(0x180, m2)
            cb.write_u32(0x184, k2)
            cb.write_u32(0x188, m2)
            cb.write_u32(0x18C, out_flag)
            cb.write_u32(0x198, 8)
            self._run_cta(
                "k_gemv_bn8_i3g128_16w_sm70", g, cb, block_x=512, ctaid=(0, 0, 0), smem_size=0x4800
            )
            got8 = struct.unpack(fmt, g.read_bytes(0x1000_0000, 8 * m2 * elem_b))
            for i in range(8 * m2):
                if out_flag == 2:
                    ulp = _f16_ulp(got8[i], ref8[i])
                    max_f16_ulp = max(max_f16_ulp, ulp)
                    self.assertLessEqual(ulp, 1, f"16w K=1024 B=8 F16 idx={i}: ulp={ulp}")
                else:
                    ulp = _f32_ulp(got8[i], ref8[i])
                    max_f32_ulp = max(max_f32_ulp, ulp)
                    self.assertLessEqual(ulp, 16, f"16w K=1024 B=8 F32 idx={i}: ulp={ulp}")

        # 4. Subnormal scales across BOTH even SB (warps 0..7) and odd SB (warps 8..15)
        q_sub = [[7] * 512 for _ in range(32)]
        sc_sub = [[MIN_SUBNORMAL_U16, SUBNORMAL_SCALE_U16, SUBNORMAL_SCALE_U16, MIN_SUBNORMAL_U16] for _ in range(32)]
        ws = p3.pack_i3g128_rd32_matrix(q_sub, sc_sub, 32, 512)
        xs = _pack_f16_rows([[_f16_bits(2.0)] * 512])
        ref_sub = struct.unpack("<32f", self._run_ref_8w(ws, xs, m=32, k=512, b=1, out_flag=0))
        gs = emu_sm70.GlobalMemory()
        gs.map_region(0x1000_0000, bytearray(32 * 4))
        gs.map_region(0x1100_0000, bytearray(ws))
        gs.map_region(0x1200_0000, bytearray(xs))
        cbs = emu_sm70.ConstantMemory()
        _cbuf_u64(cbs, 0x160, 0x1000_0000)
        _cbuf_u64(cbs, 0x168, 0x1100_0000)
        _cbuf_u64(cbs, 0x170, 0x1200_0000)
        cbs.write_u32(0x180, 32)
        cbs.write_u32(0x184, 512)
        cbs.write_u32(0x198, 1)
        self._run_cta(
            "k_gemv_bn8_i3g128_16w_sm70", gs, cbs, block_x=512, ctaid=(0, 0, 0), smem_size=0x4800
        )
        got_sub = struct.unpack("<32f", gs.read_bytes(0x1000_0000, 32 * 4))
        expected_sub = 2.0 * 3.0 * 256.0 * ((1 + 31) * math.ldexp(1.0, -24))
        for r in range(32):
            self.assertEqual(got_sub[r], ref_sub[r], f"16w subnormal mismatch at r={r}")
            self.assertAlmostEqual(got_sub[r], expected_sub, delta=1e-7)

        # 5. B == 0 & OOB ctaid early exit touch zero memory
        empty_g = emu_sm70.GlobalMemory()
        cbs.write_u32(0x198, 0)
        self._run_cta(
            "k_gemv_bn8_i3g128_16w_sm70", empty_g, cbs, block_x=512, ctaid=(0, 0, 0), smem_size=0x4800
        )
        cbs.write_u32(0x198, 1)
        self._run_cta(
            "k_gemv_bn8_i3g128_16w_sm70", empty_g, cbs, block_x=512, ctaid=(1, 0, 0), smem_size=0x4800
        )
        self.assertLessEqual(max_f16_ulp, 1)

    def test_06_host_decode_dispatch_wiring_and_profile_marks(self) -> None:
        eng = (REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm").read_text(encoding="utf-8")
        loop_inc = (REPO_ROOT / "engine" / "qwen38" / "loop_engine.inc").read_text(encoding="utf-8")

        for kname in NEW_DECODE_KERNELS:
            self.assertIn(f"extern {kname}", eng)

        # 1. emit_bn8_gemm 16-warp M=5120 K%512==0 guard with 8w fallback
        m_16w = re.search(
            r"\.bn8_i3g128:\s+"
            r"cmp\s+ecx,\s*5120\s+jne\s+\.bn8_i3g128_8w\s+"
            r"test\s+r8d,\s*511\s+jnz\s+\.bn8_i3g128_8w\s+"
            r"(?:%ifdef\s+I3G128_V2_LEGACY\s+)?"
            r"lea\s+rbx,\s*\[rel k_gemv_bn8_i3g128_16w_sm70\]",
            eng,
        )
        self.assertIsNotNone(m_16w, ".bn8_i3g128 missing 16w M=5120 K%512==0 guard")
        i3_blk = eng.split(".bn8_i3g128:", 1)[1].split("%ifndef Q21_SK_8K", 1)[0]
        self.assertIn("mov     dword [rsp + 40], 512", i3_blk)
        self.assertIn("mov     r14d, 1", i3_blk)
        self.assertIn("mov     r15d, 0x4800", i3_blk)
        self.assertIn("lea     rbx, [rel k_gemv_bn8_hmma_i3g128_sm70]", i3_blk)

        # 2. qwen38_engine.asm B<=8 (also used for DFlash2 verify g_building_b8==2):
        #    GDN 2-way QKV+gate + PROFILE_QMD marks 3 & 5
        gdn_blk = eng.split("B<=8 GDN LAYER", 1)[1].split(".b8_gdn_qkv_unfused:", 1)[0]
        self.assertIn("SL_GDN_QKV*GSLOT_SIZE", gdn_blk)
        self.assertIn("SL_GDN_GATE*GSLOT_SIZE", gdn_blk)
        self.assertIn("QT_I3G128_RD32", gdn_blk)
        self.assertIn("EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400", gdn_blk)
        self.assertIn("mov     edi, 3", gdn_blk)
        self.assertIn("mov     edi, 5", gdn_blk)

        #    Full-Attn 3-way Q+K+V + PROFILE_QMD marks 21 & 22
        att_blk = eng.split(".b8_full_attn:", 1)[1].split(".b8_att_qkv_unfused:", 1)[0]
        self.assertIn("SL_ATT_Q*GSLOT_SIZE", att_blk)
        self.assertIn("SL_ATT_K*GSLOT_SIZE", att_blk)
        self.assertIn("SL_ATT_V*GSLOT_SIZE", att_blk)
        self.assertIn("QT_I3G128_RD32", att_blk)
        self.assertIn("EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400", att_blk)
        self.assertIn("mov     edi, 21", att_blk)
        self.assertIn("mov     edi, 22", att_blk)

        #    FFN Dual-SwiGLU + PROFILE_QMD marks 15, 30, 16
        ffn_blk = eng.split("B<=8 DENSE SWIGLU FFN", 1)[1].split(".b8_ffn_unfused:", 1)[0]
        self.assertIn("QT_I3G128_RD32", ffn_blk)
        self.assertIn("lea     rsi, [rel k_gemv_bn8_ffn_swiglu_i3g128_sm70]", ffn_blk)
        self.assertIn("mov     edi, 15", ffn_blk)
        self.assertIn("mov     edi, 30", ffn_blk)
        self.assertIn("mov     edi, 16", ffn_blk)

        # 3. loop_engine.inc matching 3 fused B<=8 sites
        self.assertIn(
            "EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400", loop_inc
        )
        self.assertIn(
            "EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400", loop_inc
        )
        self.assertIn(
            "EMIT_Q  k_gemv_bn8_ffn_swiglu_i3g128_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x2400",
            loop_inc,
        )

        # 4. Built host object references all three symbols
        if ENG_OBJ_PATH.is_file():
            nm_out = subprocess.check_output(["nm", "-u", str(ENG_OBJ_PATH)], text=True)
            for kname in NEW_DECODE_KERNELS:
                self.assertIn(kname, nm_out)


if __name__ == "__main__":
    unittest.main()
