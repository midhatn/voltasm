#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator and static contract tests for DFlash2 QMD pruning and split-K grids.

Verifies:
  1. Direct clamped FP16 output ([-65504, +65504] + NaN->+0.0f, -0.0f preserved) in
     k_df2_ar_conv_res_norm_f32_sm70 (c0[0x1d0]), k_df2_conv_prepare_q8_sm70 (c0[0x1a8]),
     and k_df2_swa_attn_b8_splitk_red_sm70 (c0[0x1a0]) is 0-ULP bit-exact against
     k_pr7_tap_f32_to_f16_clamped_sm70 while leaving FP32/Q8_1 outputs untouched.
  2. Fused split-K partial reduction in k_df2_conv_prepare_q8_sm70 (c0[0x1a4], fast sk=4
     parallel tree + generic sk>=2 loop) and k_df2_selector_walk_fast_sm70 (c0[0x1a0],
     fast overlapped sk=10 tree + generic sk>=2 loop) with 64-bit >4 GiB VAs.
  3. Exact [sk, B, M] partial layout compatibility from k_gemv_bn8_hmma_vfp6_db_sm70
     directly into k_df2_conv_prepare_q8_sm70 (zero extra reduce QMD).
  4. ABI non-interference with k_df2_swa_attn_b8_splitk_red_sm70 reserved slots c0[0x18c..0x19f].
  5. dflash2_runtime.inc static QMD-pruning contract and ablation-define assembly.
"""

from __future__ import annotations

import math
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
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (TOOLCHAIN_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import emu_sm70  # noqa: E402
import vfp6_v2_codec as v2_codec  # noqa: E402


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _f32_to_f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _pack_vfp6_tile_const(val_sign_code: int, scale_f16: int) -> bytes:
    """Build a 6400-byte QT_VFP6_RD32 [32 rows x 256 K] tile with uniform 6-bit code."""
    c = val_sign_code & 0x3F
    lo4 = c & 0xF
    hi2 = (c >> 4) & 0x3
    lo_byte = lo4 | (lo4 << 4)
    hi_byte = hi2 | (hi2 << 2) | (hi2 << 4) | (hi2 << 6)
    buf = bytearray(6400)
    for sb in range(8):
        base = sb * 768
        buf[base : base + 512] = bytes([lo_byte]) * 512
        buf[base + 512 : base + 768] = bytes([hi_byte]) * 256
    sc_bytes = struct.pack("<H", scale_f16 & 0xFFFF)
    for i in range(128):
        buf[6144 + i * 2 : 6144 + i * 2 + 2] = sc_bytes
    return bytes(buf)


class DFlash2QmdPruneAndGridTests(unittest.TestCase):
    """Bit-exact SM70 emulator and wiring verification for DFlash2 QMD pruning & split-K."""

    kernels: dict[str, object] = {}
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if not obj.is_file():
            if not shutil.which("nasm"):
                raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="df2_qmd_prune_")
            obj = Path(cls._tmpdir.name) / "kernels_all_q38.o"
            subprocess.run(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{REPO_ROOT / 'engine/driver'}",
                    f"-I{REPO_ROOT / 'engine/runtime'}",
                    f"-I{REPO_ROOT / 'engine/kernels'}",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    "-o",
                    str(obj),
                    str(REPO_ROOT / "engine/kernels/kernels_all_q38.asm"),
                ],
                check=True,
            )
        cls.kernels = emu_sm70.load_elf_rodata_kernels(obj)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    @classmethod
    def _run(
        cls,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        cb0_bytes: bytes,
        mem: emu_sm70.GlobalMemory,
        smem_size: int = 0x4000,
    ) -> object:
        cbuf = emu_sm70.ConstantMemory()
        for off in range(0, len(cb0_bytes), 4):
            cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
        sim = emu_sm70.Sm70Emulator(
            cls.kernels[name].code,
            gmem=mem,
            cbuf=cbuf,
            smem_size=smem_size,
            max_steps=1_000_000,
            check_scoreboard=True,
        )
        return sim.run_grid(grid=grid, block=block)

    def _run_pr7_clamp(self, src_bytes: bytes, n_rows_5120: int) -> tuple[int, ...]:
        mem = emu_sm70.GlobalMemory()
        src_va, dst_va = 0x100000, 0x300000
        need = n_rows_5120 * 5120 * 4
        padded = src_bytes + bytes(max(0, need - len(src_bytes)))
        mem.map_region(src_va, padded, readonly=True)
        mem.map_region(dst_va, n_rows_5120 * 5120 * 2)
        cb0 = struct.pack("<QQI", dst_va, src_va, 0)
        self._run("k_pr7_tap_f32_to_f16_clamped_sm70", (n_rows_5120, 1, 1), (256, 1, 1), cb0, mem)
        return struct.unpack(f"<{n_rows_5120 * 5120}H", mem.read_raw(dst_va, n_rows_5120 * 5120 * 2))

    def test_ar_conv_res_norm_clamped_f16_edges_bit_exact(self) -> None:
        edge_u32 = [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            _f32_bits(1.0),
            _f32_bits(-1.0),
            _f32_bits(65504.0),
            _f32_bits(-65504.0),
            _f32_bits(65505.0),
            _f32_bits(65519.0),
            _f32_bits(1.0e6),
            _f32_bits(1.0e20),
            0x7F800000,  # +Inf
            _f32_bits(-65505.0),
            _f32_bits(-65519.0),
            _f32_bits(-1.0e6),
            _f32_bits(-1.0e20),
            0xFF800000,  # -Inf
            0x7FC00000,  # +qNaN
            0xFFC00000,  # -qNaN
            0x7F800001,  # +sNaN
            0x7FC12345,  # payload qNaN
            _f32_bits(6.0e-8),
            _f32_bits(-5.9604645e-8),
            _f32_bits(3.0e-5),
            _f32_bits(3.25),
        ]
        vals_u32 = edge_u32 + [_f32_bits(math.sin(i * 0.17) * 500.0) for i in range(5120 - len(edge_u32))]
        src_bytes = struct.pack("<5120I", *vals_u32)
        ref_h = self._run_pr7_clamp(src_bytes, 1)

        mem = emu_sm70.GlobalMemory()
        self_va = 0x1_0010_0000
        f16_va = 0x1_0020_0000
        mem.map_region(self_va, src_bytes, readonly=True)
        mem.map_region(f16_va, 5120 * 2)
        # c0[0x160..0x1d7]: out_qs, out_d, out_f32, res, self, peer, cbase, dyn, norm_w,
        #                   state, my_flag, peer_flag, ar_slot, flags, B_imm, rsvd, out_f16
        cb0 = struct.pack(
            "<QQQQQQQQQQQQIIIIQ",
            0, 0, 0, 0, self_va, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, f16_va,
        )
        self._run("k_df2_ar_conv_res_norm_f32_sm70", (1, 1, 1), (640, 1, 1), cb0, mem)
        got_h = struct.unpack("<5120H", mem.read_raw(f16_va, 5120 * 2))
        self.assertEqual(got_h, ref_h)
        # Spot-check key bit patterns explicitly
        self.assertEqual(got_h[0], 0x0000)   # +0.0
        self.assertEqual(got_h[1], 0x8000)   # -0.0 preserved
        self.assertEqual(got_h[10], 0x7BFF)  # +Inf -> +65504
        self.assertEqual(got_h[15], 0xFBFF)  # -Inf -> -65504
        for idx in (16, 17, 18, 19):
            self.assertEqual(got_h[idx], 0x0000, f"NaN at {idx} did not flush to +0.0h")

    def test_ar_conv_res_norm_full_fuse_dual_triple_and_legacy_skip(self) -> None:
        rng = random.Random(101)
        B, D = 2, 5120
        self_p = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(B * D)]
        peer_p = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(B * D)]
        res_init = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(B * D)]
        cbase = [_f32(rng.uniform(-0.5, 0.5)) for _ in range(4 * D)]  # [2, 2, 5120]
        dyn = [_f32(rng.uniform(-0.25, 0.25)) for _ in range(B * 640)]  # side1_only (flags=1)
        norm_w = [_f32(rng.uniform(0.5, 1.5)) for _ in range(D)]
        # Inject large norm_w on a few channels to exercise clamp while preserving Q8_1 inputs
        norm_w[0] = _f32(1.0e6)
        norm_w[1] = _f32(-1.0e6)

        def run_case(want_f32: bool, want_f16: bool, want_q8: bool):
            mem = emu_sm70.GlobalMemory()
            va_self = 0x100000
            va_peer = 0x200000
            va_res = 0x300000
            va_cb = 0x400000
            va_dyn = 0x500000
            va_nw = 0x600000
            va_f32 = 0x700000
            va_qs = 0x800000
            va_d = 0x900000
            va_f16 = 0x1_0040_0000
            canary_f32 = bytes([0xA5]) * (B * D * 4)
            canary_f16 = bytes([0x5A]) * (B * D * 2)
            mem.map_region(va_self, struct.pack(f"<{B * D}f", *self_p), readonly=True)
            mem.map_region(va_peer, struct.pack(f"<{B * D}f", *peer_p), readonly=True)
            mem.map_region(va_res, struct.pack(f"<{B * D}f", *res_init))
            mem.map_region(va_cb, struct.pack(f"<{4 * D}f", *cbase), readonly=True)
            mem.map_region(va_dyn, struct.pack(f"<{B * 640}f", *dyn), readonly=True)
            mem.map_region(va_nw, struct.pack(f"<{D}f", *norm_w), readonly=True)
            mem.map_region(va_f32, canary_f32)
            mem.map_region(va_qs, B * D)
            mem.map_region(va_d, B * 160 * 4)
            mem.map_region(va_f16, canary_f16)
            cb0 = struct.pack(
                "<QQQQQQQQQQQQIIIIQ",
                va_qs if want_q8 else 0,
                va_d if want_q8 else 0,
                va_f32 if want_f32 else 0,
                va_res,
                va_self,
                va_peer,
                va_cb,
                va_dyn,
                va_nw,
                0, 0, 0,
                0, 1, B, 0,
                va_f16 if want_f16 else 0,
            )
            self._run("k_df2_ar_conv_res_norm_f32_sm70", (B, 1, 1), (640, 1, 1), cb0, mem)
            return (
                mem.read_raw(va_f32, B * D * 4),
                mem.read_raw(va_f16, B * D * 2),
                mem.read_raw(va_qs, B * D),
                mem.read_raw(va_d, B * 160 * 4),
                canary_f32,
                canary_f16,
            )

        leg_f32, leg_f16, leg_qs, leg_d, c_f32, c_f16 = run_case(True, False, True)
        self.assertEqual(leg_f16, c_f16, "out_f16_va=0 must not touch FP16 buffer")
        ref_h = self._run_pr7_clamp(leg_f32, B)

        # Triple output: f32 + f16 + q8_1 all exact; R0..R7 preserved across clamped f16!
        tri_f32, tri_f16, tri_qs, tri_d, _, _ = run_case(True, True, True)
        self.assertEqual(tri_f32, leg_f32)
        self.assertEqual(tri_qs, leg_qs, "clamped FP16 path must preserve R0..R7 for Q8_1")
        self.assertEqual(tri_d, leg_d, "clamped FP16 path must preserve R0..R7 scales for Q8_1")
        self.assertEqual(struct.unpack(f"<{B * D}H", tri_f16), ref_h)

        # Layer-4 GGUF mode: out_f32_va=0 (skip!), out_f16_va!=0, Q8_1!=0
        l4_f32, l4_f16, l4_qs, l4_d, _, _ = run_case(False, True, True)
        self.assertEqual(l4_f32, c_f32, "out_f32_va=0 must not touch FP32 buffer")
        self.assertEqual(struct.unpack(f"<{B * D}H", l4_f16), ref_h)
        self.assertEqual(l4_qs, leg_qs)
        self.assertEqual(l4_d, leg_d)

    def test_conv_prepare_sk4_fast_path_and_clamped_f16_bit_exact(self) -> None:
        rng = random.Random(202)
        B, D, sk = 2, 5120, 4
        x_in = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(B * D)]
        x_in[0] = _f32(1.0e6)
        x_in[1] = _f32(-1.0e6)
        x_in[2] = float("nan")
        x_in[3] = -0.0
        cbase = [_f32(rng.uniform(-0.5, 0.5)) for _ in range(2 * D)]
        cbase[0] = _f32(2.0)
        cbase[1] = _f32(2.0)
        cbase[3] = _f32(1.0)
        partials = [
            [_f32(rng.uniform(-0.4, 0.4)) for _ in range(B * 1280)]
            for _ in range(sk)
        ]
        # Force group 0 (ch 0..15) dyn0 positive so -0.0 stays -0.0 and +-1e6 clamps
        for s in range(sk):
            partials[s][0] = _f32(0.25)
        # Exact tree sum matching fast sk=4 path: (s0 + s1) + (s2 + s3)
        dyn_sum = [
            _f32(_f32(partials[0][i] + partials[1][i]) + _f32(partials[2][i] + partials[3][i]))
            for i in range(B * 1280)
        ]

        def run_cp(dyn_buf: list[float], dyn_sk: int, want_f32: bool, want_f16: bool, want_q8: bool, want_fin: bool = True):
            mem = emu_sm70.GlobalMemory()
            va_qs = 0x100000
            va_d = 0x200000
            va_f32 = 0x300000
            va_x = 0x400000
            va_cb = 0x500000
            va_dyn = 0x1_0060_0000
            va_fin = 0x700000
            va_f16 = 0x1_0080_0000
            c_f32 = bytes([0xCC]) * (B * D * 4)
            c_f16 = bytes([0x33]) * (B * D * 2)
            mem.map_region(va_qs, B * D)
            mem.map_region(va_d, B * 160 * 4)
            mem.map_region(va_f32, c_f32)
            mem.map_region(va_x, struct.pack(f"<{B * D}f", *x_in), readonly=True)
            mem.map_region(va_cb, struct.pack(f"<{2 * D}f", *cbase), readonly=True)
            mem.map_region(va_dyn, struct.pack(f"<{len(dyn_buf)}f", *dyn_buf), readonly=True)
            mem.map_region(va_fin, B * 640 * 4)
            mem.map_region(va_f16, c_f16)
            cb0 = struct.pack(
                "<QQQQQQQQIIQ",
                va_qs if want_q8 else 0,
                va_d if want_q8 else 0,
                va_f32 if want_f32 else 0,
                va_x,
                va_cb,
                va_dyn,
                va_fin if want_fin else 0,
                0,
                B,
                dyn_sk,
                va_f16 if want_f16 else 0,
            )
            self._run("k_df2_conv_prepare_q8_sm70", (B, 1, 1), (640, 1, 1), cb0, mem)
            return (
                mem.read_raw(va_f32, B * D * 4),
                mem.read_raw(va_f16, B * D * 2),
                mem.read_raw(va_fin, B * 640 * 4),
                mem.read_raw(va_qs, B * D),
                mem.read_raw(va_d, B * 160 * 4),
                c_f32,
                c_f16,
            )

        ref_f32, ref_f16_c, ref_fin, ref_qs, ref_d, c_f32, c_f16 = run_cp(dyn_sum, 1, True, False, True)
        self.assertEqual(ref_f16_c, c_f16)
        ref_h = self._run_pr7_clamp(ref_f32, B)

        flat_sk4 = [v for part in partials for v in part]
        # Production Diamond mode: out_f32=0, out_q8=0, out_f16!=0, dyn_sk=4
        got_f32_c, got_f16, got_fin, _, _, _, _ = run_cp(flat_sk4, 4, False, True, False)
        self.assertEqual(got_f32_c, c_f32, "out_f32_va=0 must skip ACT_X_OFF write")
        self.assertEqual(got_fin, ref_fin, "dyn_finish sk=4 mismatch vs reference")
        got_h = struct.unpack(f"<{B * D}H", got_f16)
        self.assertEqual(got_h, ref_h, "conv_prepare sk=4 clamped FP16 mismatch vs PR7 clamp")
        self.assertEqual(got_h[0], 0x7BFF)
        self.assertEqual(got_h[1], 0xFBFF)
        self.assertEqual(got_h[2], 0x0000)
        self.assertEqual(got_h[3], 0x8000)

        # Triple mode with sk=4: f32 + f16 + Q8_1 preserved
        t_f32, t_f16, t_fin, t_qs, t_d, _, _ = run_cp(flat_sk4, 4, True, True, True)
        self.assertEqual(t_f32, ref_f32)
        self.assertEqual(t_f16, got_f16)
        self.assertEqual(t_fin, ref_fin)
        self.assertEqual(t_qs, ref_qs)
        self.assertEqual(t_d, ref_d)

    def test_conv_prepare_generic_sk_and_no_dyn_finish(self) -> None:
        rng = random.Random(303)
        B, D = 2, 5120
        x_in = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(B * D)]
        cbase = [_f32(rng.uniform(-0.5, 0.5)) for _ in range(2 * D)]

        for sk, want_fin in ((0, True), (2, True), (5, False)):
            n_parts = 1 if sk == 0 else sk
            partials = [
                [_f32(rng.uniform(-0.25, 0.25)) for _ in range(B * 1280)]
                for _ in range(n_parts)
            ]
            # Sequential accumulation matching generic loop (((s0+s1)+s2)...)
            dyn_seq = list(partials[0])
            for s in range(1, n_parts):
                for i in range(B * 1280):
                    dyn_seq[i] = _f32(dyn_seq[i] + partials[s][i])

            mem_ref = emu_sm70.GlobalMemory()
            mem_got = emu_sm70.GlobalMemory()
            for mem, dbuf, dsk in ((mem_ref, dyn_seq, 1), (mem_got, [v for p in partials for v in p], sk)):
                mem.map_region(0x300000, B * D * 4)
                mem.map_region(0x400000, struct.pack(f"<{B * D}f", *x_in), readonly=True)
                mem.map_region(0x500000, struct.pack(f"<{2 * D}f", *cbase), readonly=True)
                mem.map_region(0x600000, struct.pack(f"<{len(dbuf)}f", *dbuf), readonly=True)
                mem.map_region(0x700000, B * 640 * 4)
                mem.map_region(0x800000, B * D * 2)
                cb0 = struct.pack(
                    "<QQQQQQQQIIQ",
                    0, 0, 0x300000, 0x400000, 0x500000, 0x600000,
                    0x700000 if want_fin else 0,
                    0, B, dsk, 0x800000,
                )
                self._run("k_df2_conv_prepare_q8_sm70", (B, 1, 1), (640, 1, 1), cb0, mem)
            self.assertEqual(mem_got.read_raw(0x300000, B * D * 4), mem_ref.read_raw(0x300000, B * D * 4), f"sk={sk} f32")
            self.assertEqual(mem_got.read_raw(0x800000, B * D * 2), mem_ref.read_raw(0x800000, B * D * 2), f"sk={sk} f16")
            if want_fin:
                self.assertEqual(mem_got.read_raw(0x700000, B * 640 * 4), mem_ref.read_raw(0x700000, B * 640 * 4), f"sk={sk} fin")

    def test_swa_splitk_red_clamped_f16_and_reserved_cbuf_compat(self) -> None:
        rng = random.Random(404)
        s_len = 256  # chunk = 16 -> all 16 splits active
        n_qh, n_i = 2, 2
        sk_va = 0x100000
        sk_size = 0x100000 + 16 * 8 * 16 * 8
        sk_buf = bytearray(sk_size)
        for qh in range(n_qh):
            for i in range(n_i):
                slot_base = (qh * 8 + i) * 16
                for sk in range(16):
                    slot = slot_base + sk
                    m = _f32(rng.uniform(-2.0, 2.0))
                    l_val = _f32(rng.uniform(0.5, 4.0))
                    o_vals = [_f32(rng.uniform(-3.0, 3.0)) for _ in range(128)]
                    if qh == 1 and i == 1 and sk == 0:
                        m = _f32(50.0)  # dominates other splits cleanly
                        l_val = _f32(1.0)
                        o_vals[0] = _f32(1.0e6)
                        o_vals[1] = _f32(-1.0e6)
                        o_vals[2] = float("nan")
                        o_vals[3] = -0.0
                    struct.pack_into("<128f", sk_buf, slot * 512, *o_vals)
                    struct.pack_into("<2f", sk_buf, 0x100000 + slot * 8, m, l_val)

        def run_red(want_f32: bool, want_f16: bool, want_q8: bool, fill_reserved: bool):
            mem = emu_sm70.GlobalMemory()
            va_f32 = 0x400000
            va_qs = 0x500000
            va_d = 0x600000
            va_f16 = 0x1_00A0_0000
            c_f32 = bytes([0x77]) * (8 * 2048 * 4)
            c_f16 = bytes([0x88]) * (8 * 2048 * 2)
            mem.map_region(sk_va, bytes(sk_buf), readonly=True)
            mem.map_region(va_f32, c_f32)
            mem.map_region(va_qs, 8 * 2048)
            mem.map_region(va_d, 8 * 64 * 4)
            mem.map_region(va_f16, c_f16)
            # c0[0x160..0x1a7]: f32, qs, d, sk_buf, state, s_imm(0x188),
            #   ring_cap(0x18c), split_k(0x190), rsvd(0x194), ws_far_nfar_va(0x198), out_f16(0x1a0)
            r_u32 = 0xDEADBEEF if fill_reserved else 0
            r_u64 = 0xCAFEBABE12345678 if fill_reserved else 0
            cb0 = struct.pack(
                "<QQQQQIIIIQQ",
                va_f32 if want_f32 else 0,
                va_qs if want_q8 else 0,
                va_d if want_q8 else 0,
                sk_va,
                0,
                s_len,
                r_u32,
                r_u32,
                r_u32,
                r_u64,
                va_f16 if want_f16 else 0,
            )
            self._run("k_df2_swa_attn_b8_splitk_red_sm70", (n_qh, n_i, 1), (32, 1, 1), cb0, mem)
            return (
                mem.read_raw(va_f32, 8 * 2048 * 4),
                mem.read_raw(va_f16, 8 * 2048 * 2),
                mem.read_raw(va_qs, 8 * 2048),
                mem.read_raw(va_d, 8 * 64 * 4),
                c_f32,
                c_f16,
            )

        leg_f32, leg_f16_c, leg_qs, leg_d, c_f32, c_f16 = run_red(True, False, True, False)
        self.assertEqual(leg_f16_c, c_f16)

        # Diamond mode: out_f32=0, out_q8=0, out_f16!=0, non-zero reserved c0[0x18c..0x19f]
        got_f32_c, got_f16, _, _, _, _ = run_red(False, True, False, True)
        self.assertEqual(got_f32_c, c_f32)
        for i in range(n_i):
            for qh in range(n_qh):
                off = i * 2048 + qh * 128
                row_f32 = struct.unpack_from("<128f", leg_f32, off * 4)
                row_h = struct.unpack_from("<128H", got_f16, off * 2)
                for k in range(128):
                    exp = v2_codec.f32_to_f16_bits_clamped(row_f32[k])
                    self.assertEqual(row_h[k], exp, f"i={i} qh={qh} k={k}: got={row_h[k]:04x} exp={exp:04x}")
        # Verify edge head (i=1, qh=1)
        edge_off = (1 * 2048 + 1 * 128) * 2
        e0, e1, e2 = struct.unpack_from("<3H", got_f16, edge_off)
        self.assertEqual((e0, e1, e2), (0x7BFF, 0xFBFF, 0x0000))

        # Triple mode preserves R36..R39 for Q8_1
        tri_f32, tri_f16, tri_qs, tri_d, _, _ = run_red(True, True, True, True)
        self.assertEqual(tri_f32, leg_f32)
        self.assertEqual(tri_f16, got_f16)
        self.assertEqual(tri_qs, leg_qs)
        self.assertEqual(tri_d, leg_d)

    def test_selector_walk_fast_sk10_fast_path_and_generic_sk(self) -> None:
        rng = random.Random(505)
        vocab = 32
        anchor = 5
        unary = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(7 * 16)]
        cands = [rng.randrange(vocab) for _ in range(7 * 16)]
        # Planar Q8_0 pred_cb: [vocab, 256] s8 + [vocab, 8] f16 scales
        pred_q = [rng.randint(-120, 120) for _ in range(vocab * 256)]
        pred_d = [_f32_to_f16_bits(rng.uniform(0.01, 0.2)) for _ in range(vocab * 8)]
        pred_cb = struct.pack(f"<{vocab * 256}b", *pred_q) + struct.pack(f"<{vocab * 8}H", *pred_d)
        succ_emb = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(7 * 16 * 256)]

        # Create 10 split-K partials of [7, 256] f32 with generous margin in unary/h_proj
        h_parts10 = [[_f32(rng.uniform(-0.5, 0.5)) for _ in range(7 * 256)] for _ in range(10)]
        h_sum = [
            _f32(sum(h_parts10[s][i] for s in range(10)))
            for i in range(7 * 256)
        ]
        # Independent Python FP32 reference walk
        exp_ids = [anchor]
        pred = anchor
        for step in range(7):
            q_vec = []
            for r in range(256):
                a_r = pred_q[pred * 256 + r] * _f16_to_f32(pred_d[pred * 8 + (r >> 5)])
                q_vec.append(a_r * h_sum[step * 256 + r])
            best_j, best_sc = 0, -1e30
            for j in range(16):
                base = (step * 16 + j) * 256
                dot = sum(q_vec[r] * succ_emb[base + r] for r in range(256))
                sc = dot + unary[step * 16 + j]
                if sc > best_sc:
                    best_sc, best_j = sc, j
            pred = cands[step * 16 + best_j]
            exp_ids.append(pred)

        # Also split h_sum into 4 parts for generic loop test
        h_parts4 = [[_f32(rng.uniform(-0.5, 0.5)) for _ in range(7 * 256)] for _ in range(3)]
        h_parts4.append([_f32(h_sum[i] - (h_parts4[0][i] + h_parts4[1][i] + h_parts4[2][i])) for i in range(7 * 256)])

        for label, h_buf, h_sk in (
            ("legacy_0", h_sum, 0),
            ("single_1", h_sum, 1),
            ("fast_10", [v for p in h_parts10 for v in p], 10),
            ("gen_4", [v for p in h_parts4 for v in p], 4),
        ):
            mem = emu_sm70.GlobalMemory()
            va_out = 0x100000
            va_un = 0x200000
            va_cid = 0x300000
            va_h = 0x1_00C0_0000
            va_pcb = 0x500000
            va_succ = 0x600000
            mem.map_region(va_out, 8 * 4)
            mem.map_region(va_un, struct.pack(f"<{7 * 16}f", *unary), readonly=True)
            mem.map_region(va_cid, struct.pack(f"<{7 * 16}I", *cands), readonly=True)
            mem.map_region(va_h, struct.pack(f"<{len(h_buf)}f", *h_buf), readonly=True)
            mem.map_region(va_pcb, pred_cb, readonly=True)
            mem.map_region(va_succ, struct.pack(f"<{7 * 16 * 256}f", *succ_emb), readonly=True)
            cb0 = struct.pack(
                "<QQQQQQQIII",
                va_out, va_un, va_cid, va_h, va_pcb, va_succ, 0, vocab, anchor, h_sk,
            )
            self._run("k_df2_selector_walk_fast_sm70", (1, 1, 1), (256, 1, 1), cb0, mem, smem_size=0x1000)
            got_ids = list(struct.unpack("<8I", mem.read_raw(va_out, 8 * 4)))
            self.assertEqual(got_ids, exp_ids, f"{label}: got={got_ids} exp={exp_ids}")

    def test_vfp6_gemv_splitk4_layout_feeds_conv_prepare(self) -> None:
        """Prove k_gemv_bn8_hmma_vfp6_db_sm70 [sk, B, M] layout matches conv_prepare dyn_sk=4."""
        M, K, B, sk = 1280, 1024, 2, 4  # n_sb = 4 -> 1 SB per split for fast emu
        rng = random.Random(606)
        x_f16 = [_f32_to_f16_bits(rng.uniform(-0.5, 0.5)) for _ in range(B * K)]
        # Populate only bm=0 (rows 0..31) tiles: 4 distinct SBs
        codes = [0x0C, 0x0E, 0x2C, 0x10]
        scales = [_f32_to_f16_bits(s) for s in (0.5, 1.0, 0.75, 0.25)]
        w_bm0 = b"".join(_pack_vfp6_tile_const(c, sc) for c, sc in zip(codes, scales))

        va_w, va_x, va_o1, va_o4 = 0x100000, 0x200000, 0x300000, 0x400000
        mem = emu_sm70.GlobalMemory()
        mem.map_region(va_w, w_bm0, readonly=True)
        mem.map_region(va_x, struct.pack(f"<{B * K}H", *x_f16), readonly=True)
        mem.map_region(va_o1, B * M * 4)
        mem.map_region(va_o4, sk * B * M * 4)

        cb_sk1 = struct.pack("<QQQQIIIIIII", va_o1, va_w, va_x, 0, M, K, M, 0, 1, 0, B)
        cb_sk4 = struct.pack("<QQQQIIIIIII", va_o4, va_w, va_x, 0, M, K, M, 0, sk, 0, B)
        self._run("k_gemv_bn8_hmma_vfp6_db_sm70", (1, 1, 1), (256, 1, 1), cb_sk1, mem, smem_size=0x2400)
        self._run("k_gemv_bn8_hmma_vfp6_db_sm70", (1, sk, 1), (256, 1, 1), cb_sk4, mem, smem_size=0x2400)

        # Feed va_o1 (sk=1) and va_o4 (sk=4) directly into k_df2_conv_prepare_q8_sm70!
        x_norm = [_f32(1.0) for _ in range(B * 5120)]
        cbase = [_f32(0.0) for _ in range(2 * 5120)]
        mem.map_region(0x500000, struct.pack(f"<{B * 5120}f", *x_norm), readonly=True)
        mem.map_region(0x600000, struct.pack(f"<{2 * 5120}f", *cbase), readonly=True)
        mem.map_region(0x700000, B * 5120 * 4)
        mem.map_region(0x800000, B * 5120 * 4)
        mem.map_region(0x900000, B * 5120 * 2)
        cb_cp1 = struct.pack("<QQQQQQQQIIQ", 0, 0, 0x700000, 0x500000, 0x600000, va_o1, 0, 0, B, 1, 0)
        cb_cp4 = struct.pack("<QQQQQQQQIIQ", 0, 0, 0x800000, 0x500000, 0x600000, va_o4, 0, 0, B, sk, 0x900000)
        self._run("k_df2_conv_prepare_q8_sm70", (B, 1, 1), (640, 1, 1), cb_cp1, mem)
        self._run("k_df2_conv_prepare_q8_sm70", (B, 1, 1), (640, 1, 1), cb_cp4, mem)

        # Groups 0..31 cover channels 0..511 (written by bm=0)
        for t in range(B):
            r1 = struct.unpack_from("<512f", mem.read_raw(0x700000 + t * 5120 * 4, 512 * 4))
            r4 = struct.unpack_from("<512f", mem.read_raw(0x800000 + t * 5120 * 4, 512 * 4))
            h4 = struct.unpack_from("<512H", mem.read_raw(0x900000 + t * 5120 * 2, 512 * 2))
            for ch in range(512):
                self.assertAlmostEqual(r4[ch], r1[ch], delta=1e-4, msg=f"t={t} ch={ch}")
                self.assertEqual(h4[ch], v2_codec.f32_to_f16_bits_clamped(r4[ch]))

    def test_swa_splitk_red_matches_hmma_red_bit_exact_at_sk16(self) -> None:
        """Prove splitk_red (out_f16_va) is 0-ULP bit-exact to hmma_red+clamp at W=2048, sk=16 (stock & Far-KV)."""
        if "k_df2_swa_attn_b8_hmma_red_sm70" not in self.kernels:
            self.skipTest("requires k_df2_swa_attn_b8_hmma_red_sm70")
        rng = random.Random(707)
        sk = 16
        va_sk = 0x100000
        va_st = 0x280000
        va_nfar = 0x290000
        va_f32_ref = 0x300000
        va_f16_got = 0x340000
        va_qs_ref, va_d_ref = 0x380000, 0x3A0000
        va_qs_got, va_d_got = 0x3C0000, 0x3E0000

        # Populate (qh, tok) in {0,1}x{0,1} across all 16 splits with finite varied m/l/O values
        sk_buf = bytearray(0x100000 + 16 * 8 * sk * 8)
        for qh in (0, 1):
            for tok in (0, 1):
                slot_base = (qh * 8 + tok) * sk
                for s_idx in range(sk):
                    slot = slot_base + s_idx
                    o_vals = [rng.uniform(-4.0, 4.0) for _ in range(128)]
                    if s_idx == 0:
                        o_vals[0] = 90000.0   # exercises +65504.0f clamp
                        o_vals[1] = -90000.0  # exercises -65504.0f clamp
                    m_val = rng.uniform(-6.0, 6.0)
                    l_val = rng.uniform(0.5, 4.0)
                    struct.pack_into("<128f", sk_buf, slot * 512, *o_vals)
                    struct.pack_into("<2f", sk_buf, 0x100000 + slot * 8, m_val, l_val)

        for ctx_len, n_far in ((1, 0), (17, 0), (2047, 0), (2048, 0), (2049, 128), (12214, 128), (31482, 256)):
            mem = emu_sm70.GlobalMemory()
            mem.map_region(va_sk, bytes(sk_buf), readonly=True)
            st_buf = bytearray(64)
            struct.pack_into("<I", st_buf, 44, ctx_len)
            mem.map_region(va_st, bytes(st_buf), readonly=True)
            mem.map_region(va_nfar, struct.pack("<4I", n_far, n_far, n_far, n_far), readonly=True)
            mem.map_region(va_f32_ref, 8 * 2048 * 4)
            mem.map_region(va_f16_got, 8 * 2048 * 2)
            mem.map_region(va_qs_ref, 8 * 2048)
            mem.map_region(va_d_ref, 8 * 64 * 4)
            mem.map_region(va_qs_got, 8 * 2048)
            mem.map_region(va_d_got, 8 * 64 * 4)

            cb_ref = struct.pack(
                "<QQQQQIIIIQ",
                va_f32_ref, va_qs_ref, va_d_ref, va_sk, va_st,
                0, 0, sk, 0, va_nfar if n_far else 0,
            )
            cb_got = struct.pack(
                "<QQQQQIIIIQQ",
                0, va_qs_got, va_d_got, va_sk, va_st,
                0, 0, 0, 0, 0, va_f16_got,
            )
            self._run("k_df2_swa_attn_b8_hmma_red_sm70", (2, 2, 1), (32, 1, 1), cb_ref, mem, smem_size=0x400)
            self._run("k_df2_swa_attn_b8_splitk_red_sm70", (2, 2, 1), (32, 1, 1), cb_got, mem, smem_size=0x400)

            for qh in (0, 1):
                for tok in (0, 1):
                    off_e = tok * 2048 + qh * 128
                    ref_f32 = struct.unpack_from("<128f", mem.read_raw(va_f32_ref + off_e * 4, 128 * 4))
                    exp_f16 = [v2_codec.f32_to_f16_bits_clamped(x) for x in ref_f32]
                    got_f16 = list(struct.unpack_from("<128H", mem.read_raw(va_f16_got + off_e * 2, 128 * 2)))
                    self.assertEqual(got_f16, exp_f16, f"FP16 mismatch at ctx_len={ctx_len} n_far={n_far} qh={qh} tok={tok}")
                    self.assertEqual(
                        mem.read_raw(va_qs_got + off_e, 128),
                        mem.read_raw(va_qs_ref + off_e, 128),
                        f"Q8_1 qs mismatch at ctx_len={ctx_len} n_far={n_far} qh={qh} tok={tok}",
                    )
                    self.assertEqual(
                        mem.read_raw(va_d_got + (off_e // 32) * 4, 16),
                        mem.read_raw(va_d_ref + (off_e // 32) * 4, 16),
                        f"Q8_1 d mismatch at ctx_len={ctx_len} n_far={n_far} qh={qh} tok={tok}",
                    )

    def test_dflash2_runtime_qmd_pruning_contract(self) -> None:
        src = (REPO_ROOT / "engine/qwen38/dflash2_runtime.inc").read_text(encoding="utf-8")
        # Strip the non-default DF2_SWA_SPLITK != 16 %else branch when checking default QMD pruning
        m_swa = re.search(
            r"(?ms)^%if\s+DF2_SWA_SPLITK\s*==\s*16\b(.*?)^%else\b(.*?)^%endif\b",
            src,
        )
        self.assertIsNotNone(m_swa, "expected %if DF2_SWA_SPLITK == 16 ... %else ... %endif reducer dispatch")
        self.assertIn("k_df2_swa_attn_b8_splitk_red_sm70", m_swa.group(1))
        self.assertIn("k_df2_swa_attn_b8_hmma_red_sm70", m_swa.group(2))
        default_src = src[: m_swa.start(2)] + src[m_swa.end(2) :]
        # Default build: exactly 1 call site to emit_df2_f32_to_f16 remains (Phase 2A QMD 0 tap conversion)
        f16_calls = re.findall(r"^\s*call\s+emit_df2_f32_to_f16\b", default_src, re.M)
        self.assertEqual(len(f16_calls), 1, f"expected 1 remaining emit_df2_f32_to_f16 call, got {len(f16_calls)}")
        # Zero direct EMIT_Q k_pr7_tap_f32_to_f16_clamped_sm70 (GGUF Phase 2C conversion pruned too)
        direct_emits = re.findall(r"^\s*EMIT_Q\s+k_pr7_tap_f32_to_f16_clamped_sm70\b", src, re.M)
        self.assertEqual(len(direct_emits), 0)
        # Default split-K factors fill all 80 Volta SMs evenly
        self.assertRegex(src, r"(?m)^%define\s+DF2_CPROJ_SK\s+4\b")
        self.assertRegex(src, r"(?m)^%define\s+DF2_SELH_SK\s+10\b")
        sk_calls = re.findall(r"^\s*call\s+emit_df2_rd32_gemm_sk\b", src, re.M)
        self.assertEqual(len(sk_calls), 3, "expected attn_conv_proj, ffn_conv_proj, sel_hidden to use split-K")
        # All 6 Phase 2C FP16 consumers (4 baseline + 1-bit quant_q & rerank_i8g64) read rows [1..7] at ACT_XF16_OFF + 10240 (256B-aligned)
        p2c_reads = re.findall(r"^\s*(?:lea|add)\b[^;\n]*ACT_XF16_OFF\s*\+\s*10240\b", src, re.M)
        self.assertEqual(len(p2c_reads), 6)

    @unittest.skipUnless(shutil.which("nasm"), "requires nasm")
    def test_ablation_splitk_defines_assemble_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="df2_sk_abl_") as td:
            for cproj_sk, selh_sk, swa_sk in ((1, 1, 16), (2, 5, 16), (4, 10, 8)):
                out_o = Path(td) / f"eng_{cproj_sk}_{selh_sk}_{swa_sk}.o"
                subprocess.run(
                    [
                        "nasm",
                        "-Werror",
                        "-f",
                        "elf64",
                        f"-DDF2_CPROJ_SK={cproj_sk}",
                        f"-DDF2_SELH_SK={selh_sk}",
                        f"-DDF2_SWA_SPLITK={swa_sk}",
                        f"-I{REPO_ROOT / 'engine/driver'}",
                        f"-I{REPO_ROOT / 'engine/runtime'}",
                        f"-I{REPO_ROOT / 'engine/kernels'}",
                        f"-I{REPO_ROOT / 'engine/qwen38'}",
                        "-o",
                        str(out_o),
                        str(REPO_ROOT / "engine/qwen38/qwen38_engine.asm"),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    unittest.main()
