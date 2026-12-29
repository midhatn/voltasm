#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU functional Volta SM70 SASS warp emulator oracle & adversarial trap suite."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


STAGE_ROOT = Path(__file__).resolve().parent.parent
VOLTASM_ROOT = Path(os.environ.get("VOLTASM_ROOT", str(STAGE_ROOT))).resolve()

for _p in (STAGE_ROOT / "toolchain", VOLTASM_ROOT / "toolchain"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import codec  # noqa: E402
import isa  # noqa: E402
from emu_sm70 import (  # noqa: E402
    K_CB,
    K_IMM,
    K_REG,
    ConstantMemory,
    DeadlockError,
    DecodeError,
    GlobalMemory,
    InvalidAddrSpaceError,
    MisalignedAddrError,
    MisalignedRegError,
    OOBMemoryError,
    ScoreboardHazardError,
    SharedMemory,
    Sm70Emulator,
    UninitRegError,
    decode_program,
    decode_word,
    disassemble_instr,
    f32_to_u16,
    f32_to_u32,
    hmma_v100_dot4_f16,
    hmma_v100_dot4_f32,
    hmma_v100_dot4_f32_f16,
    load_elf_rodata_kernels,
    u16_to_f32,
    u32_to_f32,
)


def _w(lo: int, hi: int) -> bytes:
    """Pack raw 128-bit SM70 instruction word (lo, hi) little-endian."""
    return struct.pack("<QQ", lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF)


def _ctrl(stall: int = 1, yld: int = 1, wr: int = 7, rd: int = 7, wait: int = 0) -> int:
    return (
        ((stall & 15) << 41)
        | ((yld & 1) << 45)
        | ((wr & 7) << 46)
        | ((rd & 7) << 49)
        | ((wait & 63) << 52)
    )


def _enc_bssy(bar: int, rel_bytes: int, pred: int = 7) -> bytes:
    lo = 0x0945 | ((pred & 15) << 12) | ((bar & 15) << 16) | ((rel_bytes & 0xFFFFFFFF) << 32)
    hi = 0x03800000 | _ctrl(5)
    return _w(lo, hi)


def _enc_bsync(bar: int, pred: int = 7) -> bytes:
    lo = 0x0941 | ((pred & 15) << 12) | ((bar & 15) << 16)
    hi = 0x03800000 | _ctrl(5)
    return _w(lo, hi)


def _enc_bmov_clear(dst: int, bar: int, pred: int = 7) -> bytes:
    lo = 0x0355 | ((pred & 15) << 12) | ((dst & 255) << 16) | ((bar & 15) << 24)
    hi = (1 << 20) | _ctrl(2)  # bit 84 = hi bit 20 = CLEAR
    return _w(lo, hi)


def _enc_ldc_b32(dst: int, bank: int, off: int, reg_off: int = 255) -> bytes:
    lo = (
        0x0B82
        | (7 << 12)
        | ((dst & 255) << 16)
        | ((reg_off & 255) << 24)
        | ((off & 0xFFFF) << 38)
        | ((bank & 31) << 54)
    )
    hi = (4 << 9) | _ctrl(4)
    return _w(lo, hi)


def _enc_lea_imm(dst: int, ra: int, imm: int, shift: int) -> bytes:
    lo = 0x0811 | (7 << 12) | ((dst & 255) << 16) | ((ra & 255) << 24) | ((imm & 0xFFFFFFFF) << 32)
    hi = 0x078E00FF | ((shift & 31) << 11) | _ctrl(4)
    return _w(lo, hi)


def _enc_imad_hi_u32(dst: int, ra: int, rb: int, rc: int) -> bytes:
    lo = 0x0227 | (7 << 12) | ((dst & 255) << 16) | ((ra & 255) << 24) | ((rb & 255) << 32)
    hi = 0x078E0000 | (rc & 255) | _ctrl(4)
    return _w(lo, hi)


def _enc_i2f_s32(dst: int, rb: int) -> bytes:
    lo = 0x0306 | (7 << 12) | ((dst & 255) << 16) | ((rb & 255) << 32)
    hi = 0x00201400 | _ctrl(4)
    return _w(lo, hi)


class RealVoltasmKernelOracleTests(unittest.TestCase):
    """End-to-end CPU functional oracle on examples/*.sass & real NASM ELF kernels."""

    _tmp_dir: tempfile.TemporaryDirectory[str]
    _elf_kernels: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="voltasm_emu_test_")
        kernels_asm = VOLTASM_ROOT / "engine" / "kernels" / "kernels_all_q38.asm"
        if not kernels_asm.is_file():
            raise RuntimeError(
                f"cannot find {kernels_asm}; set VOLTASM_ROOT when running from staging dir"
            )
        obj_path = Path(cls._tmp_dir.name) / "kernels_all_q38.o"
        cmd = [
            "nasm",
            "-Werror",
            "-f",
            "elf64",
            f"-I{VOLTASM_ROOT / 'engine' / 'driver'}",
            f"-I{VOLTASM_ROOT / 'engine' / 'runtime'}",
            f"-I{VOLTASM_ROOT / 'engine' / 'kernels'}",
            f"-I{VOLTASM_ROOT / 'engine' / 'qwen38'}",
            "-o",
            str(obj_path),
            str(kernels_asm),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        cls._elf_kernels = load_elf_rodata_kernels(obj_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_example_hello_sass_end_to_end_and_corruption_oracle(self) -> None:
        src = (VOLTASM_ROOT / "examples" / "hello.sass").read_text(encoding="utf-8")
        # hello.sass uses STG.E [R6.64], R5 (SM86 encoding with URZ=0x3f)
        code = codec.assemble(src, arch="SM86")

        out_va = 0x10_0000_0000
        addend = 42
        gmem = GlobalMemory()
        gmem.map_region(out_va, 32 * 4, name="hello_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u32(0x168, addend)

        emu = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True)
        stats = emu.run_grid(grid=(1, 1, 1), block=(32, 1, 1))
        self.assertEqual(stats.global_stores, 32)

        got = struct.unpack("<32I", gmem.read_raw(out_va, 32 * 4))
        expected = tuple(3 * tid + addend for tid in range(32))
        self.assertEqual(got, expected)

        # Adversarial oracle check: corrupting the IMAD multiplier (3 -> 4) MUST fail reference
        corrupt_src = src.replace("IMAD.U32 R5, R0, 0x3, R4", "IMAD.U32 R5, R0, 0x4, R4")
        gmem_bad = GlobalMemory()
        gmem_bad.map_region(out_va, 32 * 4, name="hello_out_bad")
        Sm70Emulator(codec.assemble(corrupt_src, arch="SM86"), gmem=gmem_bad, cbuf=cbuf).run_grid(
            grid=(1, 1, 1), block=(32, 1, 1)
        )
        got_bad = struct.unpack("<32I", gmem_bad.read_raw(out_va, 32 * 4))
        self.assertNotEqual(got_bad, expected)

    def test_example_hmma_884_sm70_f32_and_f16_exact_oracle(self) -> None:
        src = (VOLTASM_ROOT / "examples" / "hmma_884_sm70.sass").read_text(encoding="utf-8")
        code = codec.assemble(src, arch="SM70")

        smem = SharedMemory(4096)
        # Populate 4 independent 8x4 A (ROW) and 4x8 B (COL) tiles into SMEM
        # Lane l reads A from [l*8] (4x FP16) and B from [l*8 + 0x100] (4x FP16)
        ref_a = [[[0.0] * 4 for _ in range(8)] for _ in range(4)]
        ref_b = [[[0.0] * 8 for _ in range(4)] for _ in range(4)]
        for qp in range(4):
            for t in range(8):
                lane = qp * 4 + (t & 3) + (t >> 2) * 16
                a_vals = [((qp + 1) * 0.25 + t * 0.125 - k * 0.5) for k in range(4)]
                b_vals = [(0.5 * (k + 1) - 0.125 * t + 0.25 * qp) for k in range(4)]
                a_h = [u16_to_f32(f32_to_u16(v)) for v in a_vals]
                b_h = [u16_to_f32(f32_to_u16(v)) for v in b_vals]
                for k in range(4):
                    ref_a[qp][t][k] = a_h[k]
                    ref_b[qp][k][t] = b_h[k]
                smem.write_bytes(lane * 8, struct.pack("<4H", *(f32_to_u16(v) for v in a_h)))
                smem.write_bytes(
                    0x100 + lane * 8, struct.pack("<4H", *(f32_to_u16(v) for v in b_h))
                )

        emu = Sm70Emulator(code, check_scoreboard=True)
        out_smem, stats = emu.run_cta(block=(32, 1, 1), smem=smem)
        self.assertEqual(stats.hmma_steps, 6)  # 4x F32.F32 + 2x F16.F16
        self.assertEqual(stats.smem_bank_conflicts, 0)

        max_err_f32 = 0.0
        max_err_f16 = 0.0
        for qp in range(4):
            # Reference 8x8 dot product in FP64
            ref_d = [
                [sum(ref_a[qp][m][k] * ref_b[qp][k][n] for k in range(4)) for n in range(8)]
                for m in range(8)
            ]
            for t in range(8):
                lane = qp * 4 + (t & 3) + (t >> 2) * 16
                # STEP0 of F32.F32 stored in R16:R17 -> SMEM[lane*8 + 0x200]
                got_f32 = struct.unpack("<2f", out_smem.read_bytes(0x200 + lane * 8, 8))
                m32 = (t & 1) + ((t >> 2) * 4)
                n32 = t & 2
                max_err_f32 = max(
                    max_err_f32,
                    abs(got_f32[0] - ref_d[m32][n32]),
                    abs(got_f32[1] - ref_d[m32][n32 + 1]),
                )
                # STEP0 of F16.F16 stored in R24:R25 -> SMEM[lane*8 + 0x300]
                got_h16 = struct.unpack("<4H", out_smem.read_bytes(0x300 + lane * 8, 8))
                for col in range(4):
                    max_err_f16 = max(max_err_f16, abs(u16_to_f32(got_h16[col]) - ref_d[t][col]))

        self.assertLess(max_err_f32, 1e-5)
        self.assertLess(max_err_f16, 1e-2)

        # Adversarial negative check: corrupting STEP0 to use R4.ROW, R4.COL (wrong B) mismatches
        bad_src = src.replace(
            "HMMA.884.F32.F32.STEP0 R16, R4.ROW, R6.COL, R16",
            "HMMA.884.F32.F32.STEP0 R16, R4.ROW, R4.COL, R16",
        )
        smem_bad = SharedMemory(4096)
        smem_bad.data[:] = smem.data[:]
        out_bad, _ = Sm70Emulator(codec.assemble(bad_src, arch="SM70")).run_cta(
            block=(32, 1, 1), smem=smem_bad
        )
        self.assertNotEqual(out_bad.data[0x200:0x300], out_smem.data[0x200:0x300])

    def test_example_nvlink_add1_sm70_multi_warp_bar_sync_and_release_flag(self) -> None:
        src = (VOLTASM_ROOT / "examples" / "nvlink_add1_sm70.sass").read_text(encoding="utf-8")
        code = codec.assemble(src, arch="SM70")

        buf_va = 0x20_0000_0000
        flag_va = 0x20_0010_0000
        n_threads = 64  # 2 warps exercising BAR.SYNC 0x0 + thread-0 release
        init_floats = [float(i) * 0.25 - 10.0 for i in range(n_threads * 4)]

        gmem = GlobalMemory()
        gmem.map_region(buf_va, struct.pack(f"<{len(init_floats)}f", *init_floats), name="f4_buf")
        gmem.map_region(flag_va, 4, name="nvlink_flag")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, buf_va)
        cbuf.write_u64(0x168, flag_va)

        stats = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_grid(
            grid=(1, 1, 1), block=(n_threads, 1, 1)
        )
        self.assertEqual(stats.bar_syncs, 1)

        got = struct.unpack(f"<{len(init_floats)}f", gmem.read_raw(buf_va, len(init_floats) * 4))
        max_err = max(abs(g - (x + 1.0)) for g, x in zip(got, init_floats))
        self.assertEqual(max_err, 0.0)
        flag_val, = struct.unpack("<I", gmem.read_raw(flag_va, 4))
        self.assertEqual(flag_val, 1)

    def test_production_kernel_mrope_3d_interleaved_sm70_from_nasm_elf(self) -> None:
        self.assertIn("k_mrope_3d_interleaved_sm70", self._elf_kernels)
        code = self._elf_kernels["k_mrope_3d_interleaved_sm70"].code

        n_tokens = 5
        start_slot = 3
        max_1d_pos = 10
        src_positions = 12
        dst_slots = start_slot + n_tokens

        dst_cos_va = 0x30_0000_0000
        dst_sin_va = 0x30_0008_0000
        src_cos_va = 0x30_0010_0000
        src_sin_va = 0x30_0018_0000
        pos_thw_va = 0x30_0020_0000

        src_cos = [math.cos(0.1 * (p * 32 + l)) for p in range(src_positions) for l in range(32)]
        src_sin = [math.sin(0.1 * (p * 32 + l)) for p in range(src_positions) for l in range(32)]
        # Include positions >= max_1d_pos (15, 22) to exercise clamping to max_1d_pos - 1 = 9
        pos_thw = [
            (0, 1, 2),
            (3, 15, 4),
            (9, 22, 0),
            (5, 6, 7),
            (10, 2, 8),
        ]

        gmem = GlobalMemory()
        gmem.map_region(dst_cos_va, dst_slots * 32 * 4, name="dst_cos")
        gmem.map_region(dst_sin_va, dst_slots * 32 * 4, name="dst_sin")
        gmem.map_region(src_cos_va, struct.pack(f"<{len(src_cos)}f", *src_cos), readonly=True, name="src_cos")
        gmem.map_region(src_sin_va, struct.pack(f"<{len(src_sin)}f", *src_sin), readonly=True, name="src_sin")
        flat_pos = [v for trip in pos_thw for v in trip]
        gmem.map_region(pos_thw_va, struct.pack(f"<{len(flat_pos)}I", *flat_pos), readonly=True, name="pos_thw")

        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, dst_cos_va)
        cbuf.write_u64(0x168, dst_sin_va)
        cbuf.write_u64(0x170, src_cos_va)
        cbuf.write_u64(0x178, src_sin_va)
        cbuf.write_u64(0x180, pos_thw_va)
        cbuf.write_u32(0x188, start_slot)
        cbuf.write_u32(0x18C, n_tokens)
        cbuf.write_u32(0x190, max_1d_pos)

        Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_grid(grid=(1, 1, 1), block=(256, 1, 1))

        got_cos = struct.unpack(f"<{dst_slots * 32}f", gmem.read_raw(dst_cos_va, dst_slots * 32 * 4))
        got_sin = struct.unpack(f"<{dst_slots * 32}f", gmem.read_raw(dst_sin_va, dst_slots * 32 * 4))
        for t in range(n_tokens):
            for lane in range(32):
                p = min(pos_thw[t][lane % 3], max_1d_pos - 1)
                exp_c = u32_to_f32(f32_to_u32(src_cos[p * 32 + lane]))
                exp_s = u32_to_f32(f32_to_u32(src_sin[p * 32 + lane]))
                self.assertEqual(got_cos[(start_slot + t) * 32 + lane], exp_c)
                self.assertEqual(got_sin[(start_slot + t) * 32 + lane], exp_s)

    def test_production_kernel_rmsnorm_swiglu_heads_f16_q38_from_nasm_elf(self) -> None:
        self.assertIn("k_rmsnorm_swiglu_heads_f16_q38", self._elf_kernels)
        code = self._elf_kernels["k_rmsnorm_swiglu_heads_f16_q38"].code

        batch_b = 2
        n_heads_run = 2
        stride_row = 3072
        out_va = 0x40_0000_0000
        y_va = 0x40_0010_0000
        z_va = 0x40_0020_0000
        w_va = 0x40_0030_0000
        state_va = 0x40_0040_0000

        y_vals = [0.0] * (batch_b * stride_row)
        z_vals = [0.0] * (batch_b * stride_row)
        w_vals = [0.75 + 0.005 * ((i * 7) % 31) for i in range(128)]
        for t in range(batch_b):
            for vh in range(n_heads_run):
                for j in range(128):
                    idx = t * stride_row + vh * 128 + j
                    y_vals[idx] = math.sin(0.13 * (idx + 1)) * 1.5
                    z_vals[idx] = math.cos(0.09 * (idx + 3)) * 2.0

        state_buf = bytearray(32)
        struct.pack_into("<I", state_buf, 16, batch_b)

        gmem = GlobalMemory()
        gmem.map_region(out_va, batch_b * stride_row * 2, name="out_f16")
        gmem.map_region(y_va, struct.pack(f"<{len(y_vals)}f", *y_vals), readonly=True, name="y")
        gmem.map_region(z_va, struct.pack(f"<{len(z_vals)}f", *z_vals), readonly=True, name="z")
        gmem.map_region(w_va, struct.pack(f"<{len(w_vals)}f", *w_vals), readonly=True, name="w")
        gmem.map_region(state_va, state_buf, readonly=True, name="state")

        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u64(0x168, y_va)
        cbuf.write_u64(0x170, z_va)
        cbuf.write_u64(0x178, w_va)
        cbuf.write_u64(0x180, state_va)

        Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_grid(
            grid=(n_heads_run, batch_b, 1), block=(32, 1, 1)
        )

        got_h16 = struct.unpack(
            f"<{batch_b * stride_row}H", gmem.read_raw(out_va, batch_b * stride_row * 2)
        )
        max_err = 0.0
        for t in range(batch_b):
            for vh in range(n_heads_run):
                base = t * stride_row + vh * 128
                sq_mean = sum(y_vals[base + j] ** 2 for j in range(128)) / 128.0
                inv_rms = 1.0 / math.sqrt(sq_mean + 1e-6)
                for j in range(128):
                    y_norm = y_vals[base + j] * inv_rms * w_vals[j]
                    zv = z_vals[base + j]
                    silu = zv / (1.0 + math.exp(-zv))
                    ref = y_norm * silu
                    got = u16_to_f32(got_h16[base + j])
                    max_err = max(max_err, abs(got - ref))
        self.assertLess(max_err, 2.5e-3)

    def test_production_kernel_vit_bias_gelu_tanh_sm70_both_input_modes(self) -> None:
        self.assertIn("k_vit_bias_gelu_tanh_sm70", self._elf_kernels)
        code = self._elf_kernels["k_vit_bias_gelu_tanh_sm70"].code

        def gelu_tanh_ref(x: float) -> float:
            k = math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))
            return 0.5 * x * (1.0 + math.tanh(k))

        n_p = 2
        c_real = 120
        c_pad = 128  # cols 120..127 must be zero-padded by .vis_gt_zero

        for flags in (0, 1):
            with self.subTest(in_f16=bool(flags)):
                out_va = 0x50_0000_0000
                in_va = 0x50_0010_0000
                bias_va = 0x50_0020_0000

                xs = [
                    ((p * 0.7 - 0.35) + math.sin(0.17 * c) * 2.5)
                    for p in range(n_p)
                    for c in range(c_pad)
                ]
                biases = [0.05 * math.cos(0.11 * c) for c in range(c_pad)]
                if flags == 1:
                    in_bytes = struct.pack(f"<{len(xs)}H", *(f32_to_u16(v) for v in xs))
                    xs_eff = [u16_to_f32(f32_to_u16(v)) for v in xs]
                else:
                    in_bytes = struct.pack(f"<{len(xs)}f", *xs)
                    xs_eff = [u32_to_f32(f32_to_u32(v)) for v in xs]

                gmem = GlobalMemory()
                gmem.map_region(out_va, n_p * c_pad * 2, name="vit_out_f16")
                gmem.map_region(in_va, in_bytes, readonly=True, name="vit_in")
                gmem.map_region(bias_va, struct.pack(f"<{len(biases)}f", *biases), readonly=True, name="vit_bias")

                cbuf = ConstantMemory()
                cbuf.write_u64(0x160, out_va)
                cbuf.write_u64(0x168, in_va)
                cbuf.write_u64(0x170, bias_va)
                cbuf.write_u32(0x178, n_p)
                cbuf.write_u32(0x17C, c_real)
                cbuf.write_u32(0x180, c_pad)
                cbuf.write_u32(0x184, flags)

                Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_grid(
                    grid=(1, n_p, 1), block=(256, 1, 1)
                )

                got_h16 = struct.unpack(f"<{n_p * c_pad}H", gmem.read_raw(out_va, n_p * c_pad * 2))
                max_err = 0.0
                for p in range(n_p):
                    for c in range(c_pad):
                        got = u16_to_f32(got_h16[p * c_pad + c])
                        if c >= c_real:
                            self.assertEqual(got_h16[p * c_pad + c], 0)
                        else:
                            ref = gelu_tanh_ref(xs_eff[p * c_pad + c] + biases[c])
                            max_err = max(max_err, abs(got - ref))
                self.assertLess(max_err, 3.0e-3)

    def test_production_kernel_gemm_f16_64x64_sm70_from_nasm_elf(self) -> None:
        """Execute real 4-warp 128-thread XOR-swizzled HMMA.884 GEMM with check_scoreboard=True."""
        self.assertIn("k_gemm_f16_64x64_sm70", self._elf_kernels)
        code = self._elf_kernels["k_gemm_f16_64x64_sm70"].code

        rng = random.Random(42)
        m_dim, b_dim, k_dim, ld_y = 40, 17, 64, 64  # non-multiple-of-64 M & B exercises predication
        w_h = [f32_to_u16((rng.random() - 0.5) * 2.0) for _ in range(m_dim * k_dim)]
        x_h = [f32_to_u16((rng.random() - 0.5) * 2.0) for _ in range(b_dim * k_dim)]
        w_f = [u16_to_f32(h) for h in w_h]
        x_f = [u16_to_f32(h) for h in x_h]

        y_va, w_va, x_va, st_va = 0xA0_0000_0000, 0xA0_0010_0000, 0xA0_0020_0000, 0xA0_0030_0000
        gmem = GlobalMemory()
        gmem.map_region(y_va, b_dim * ld_y * 4, name="gemm_Y")
        gmem.map_region(w_va, struct.pack(f"<{len(w_h)}H", *w_h), readonly=True, name="gemm_W")
        gmem.map_region(x_va, struct.pack(f"<{len(x_h)}H", *x_h), readonly=True, name="gemm_X")
        st_buf = bytearray(32)
        struct.pack_into("<I", st_buf, 16, b_dim)
        gmem.map_region(st_va, st_buf, readonly=True, name="gemm_state")

        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, y_va)
        cbuf.write_u64(0x168, w_va)
        cbuf.write_u64(0x170, x_va)
        cbuf.write_u64(0x178, st_va)
        cbuf.write_u32(0x180, m_dim)
        cbuf.write_u32(0x184, k_dim)
        cbuf.write_u32(0x188, k_dim * 2)
        cbuf.write_u32(0x18C, 0)
        cbuf.write_u32(0x190, ld_y)
        cbuf.write_u32(0x194, 0)

        emu = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, smem_size=16384, check_scoreboard=True)
        stats = emu.run_grid(grid=(1, 1, 1), block=(128, 1, 1))
        self.assertEqual(stats.hmma_steps, 1024)
        self.assertEqual(stats.bar_syncs, 2)

        got = struct.unpack(f"<{b_dim * ld_y}f", gmem.read_raw(y_va, b_dim * ld_y * 4))
        max_err = 0.0
        for b in range(b_dim):
            for m in range(m_dim):
                ref = sum(x_f[b * k_dim + k] * w_f[m * k_dim + k] for k in range(k_dim))
                max_err = max(max_err, abs(got[b * ld_y + m] - ref))
        self.assertLess(max_err, 1e-4)

    def test_production_kernel_dq_q4_k_f16_from_nasm_elf(self) -> None:
        """Execute real 4-warp GGUF Q4_K -> FP16 dequantizer with check_scoreboard=True."""
        self.assertIn("k_dq_q4_k_f16", self._elf_kernels)
        code = self._elf_kernels["k_dq_q4_k_f16"].code

        rng = random.Random(123)
        total_sb = 2
        src_bytes = bytearray()
        ref_vals = []
        for sb in range(total_sb):
            d_h = f32_to_u16(0.125 * (sb + 1))
            dmin_h = f32_to_u16(0.0625 * (sb + 1))
            d_f, dmin_f = u16_to_f32(d_h), u16_to_f32(dmin_h)
            sc = [rng.randint(1, 63) for _ in range(8)]
            mn = [rng.randint(0, 63) for _ in range(8)]
            scales = bytearray(12)
            for j in range(4):
                scales[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
                scales[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6)
                scales[j + 8] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4)
            qs = bytes(rng.randint(0, 255) for _ in range(128))
            src_bytes += struct.pack("<HH", d_h, dmin_h) + scales + qs
            for chunk in range(4):
                s_lo, m_lo = d_f * sc[chunk * 2], dmin_f * mn[chunk * 2]
                s_hi, m_hi = d_f * sc[chunk * 2 + 1], dmin_f * mn[chunk * 2 + 1]
                for j in range(32):
                    ref_vals.append(u16_to_f32(f32_to_u16(s_lo * (qs[chunk * 32 + j] & 0xF) - m_lo)))
                for j in range(32):
                    ref_vals.append(u16_to_f32(f32_to_u16(s_hi * ((qs[chunk * 32 + j] >> 4) & 0xF) - m_hi)))

        out_va, src_va = 0xA1_0000_0000, 0xA1_0010_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, total_sb * 256 * 2, name="dq_out")
        gmem.map_region(src_va, bytes(src_bytes), readonly=True, name="dq_src")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u64(0x168, src_va)
        cbuf.write_u32(0x170, total_sb)

        Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_grid(
            grid=(1, 1, 1), block=(128, 1, 1)
        )
        got = struct.unpack(f"<{total_sb * 256}H", gmem.read_raw(out_va, total_sb * 256 * 2))
        max_err = max(abs(u16_to_f32(g) - r) for g, r in zip(got, ref_vals))
        self.assertEqual(max_err, 0.0)

    def test_all_production_kernels_in_nasm_elf_decode_100_percent(self) -> None:
        """Decode all 231 NASM production kernels (168,960 slots) with 0 diffs vs codec.py."""
        prov_path = VOLTASM_ROOT / "toolchain" / "PROVENANCE.json"
        expected_kernels = 231
        expected_slots = 168_960
        if prov_path.is_file():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            expected_kernels = prov["kernels"]["kernel_count"]
            expected_slots = prov["kernels"]["instruction_slots"]

        self.assertEqual(len(self._elf_kernels), expected_kernels)
        total_ins = 0
        for name, img in sorted(self._elf_kernels.items()):
            prog = decode_program(img.code)
            self.assertGreater(len(prog), 0, f"empty kernel {name}")
            self.assertEqual(len(prog) * 16, len(img.code), f"truncated decode in {name}")
            for idx, di in enumerate(prog):
                pc = idx * 16
                lo, hi = struct.unpack_from("<QQ", img.code, pc)
                ci = codec.decode(lo | (hi << 64), pc, arch="SM70")
                c_ctrl = ci.control
                c_no_yield = 0 if c_ctrl.yield_hint else 1
                self.assertEqual(
                    (di.ctrl.stall, di.ctrl.no_yield, di.ctrl.wr, di.ctrl.rd, di.ctrl.wait, di.ctrl.reuse),
                    (c_ctrl.stall, c_no_yield, c_ctrl.wr, c_ctrl.rd, c_ctrl.wait, c_ctrl.reuse),
                    f"ctrl diff at {name}+0x{pc:x}",
                )
                self.assertEqual(
                    di.guard | (8 if di.guard_inv else 0),
                    ci.guard,
                    f"guard diff at {name}+0x{pc:x}",
                )
                e_base = "IDP" if di.op == "IDP4A" else di.op.split(".")[0]
                c_base = ci.form.name.split(".")[0]
                self.assertEqual(
                    e_base,
                    c_base,
                    f"opcode diff at {name}+0x{pc:x}: emu={di.op} codec={ci.form.name}",
                )
                vals = ci.values
                tmpl = ci.form.template
                if "D" in vals:
                    self.assertEqual(di.dst, vals["D"], f"dst diff at {name}+0x{pc:x}")
                if "P" in vals:
                    self.assertEqual(di.pdst, vals["P"], f"pdst diff at {name}+0x{pc:x}")
                if "Q" in vals:
                    self.assertEqual(di.psrc, vals["Q"], f"psrc diff at {name}+0x{pc:x}")
                if "S" in vals:
                    self.assertEqual(di.imm_a, vals["S"], f"special diff at {name}+0x{pc:x}")
                if "O" in vals:
                    exp_off = vals["O"] - (1 << 24) if (vals["O"] >> 23) else vals["O"]
                    self.assertEqual(di.offset, exp_off, f"offset diff at {name}+0x{pc:x}")
                if "T" in vals:
                    self.assertEqual(di.target, ci.branch_target(), f"target diff at {name}+0x{pc:x}")
                if "L" in vals:
                    self.assertEqual(di.imm_a, vals["L"], f"lut diff at {name}+0x{pc:x}")
                if "J" in vals:
                    self.assertEqual(di.imm_b, vals["J"], f"shfl imm diff at {name}+0x{pc:x}")
                src_regs = [s.reg for s in di.srcs if s.kind == K_REG]
                src_imms = [s.imm for s in di.srcs if s.kind == K_IMM]
                src_cbs = [(s.reg, s.imm) for s in di.srcs if s.kind == K_CB]
                for rk in ("A", "B", "C"):
                    if rk in vals:
                        self.assertIn(vals[rk], src_regs, f"src {rk} diff at {name}+0x{pc:x}")
                if "I" in vals:
                    if ci.form.name.startswith(("P2R", "R2P")):
                        self.assertEqual(di.imm_a, vals["I"], f"p2r/r2p mask diff at {name}+0x{pc:x}")
                    else:
                        self.assertIn(vals["I"], src_imms, f"imm diff at {name}+0x{pc:x}")
                for ik in ("F", "H", "N"):
                    if ik in vals:
                        self.assertIn(vals[ik], src_imms, f"src {ik} diff at {name}+0x{pc:x}")
                if "K" in vals:
                    self.assertIn((0, vals["K"] * 4), src_cbs, f"cbuf diff at {name}+0x{pc:x}")
                for neg_tok, key in (("-{A}", "A"), ("-{B}", "B"), ("-{C}", "C")):
                    if neg_tok in tmpl:
                        self.assertTrue(
                            any(s.kind == K_REG and s.reg == vals[key] and s.neg for s in di.srcs),
                            f"neg modifier diff on {neg_tok} at {name}+0x{pc:x}",
                        )
                for abs_tok, key in (("|{A}|", "A"), ("|{B}|", "B"), ("|{C}|", "C")):
                    if abs_tok in tmpl:
                        self.assertTrue(
                            any(s.kind == K_REG and s.reg == vals[key] and s.abs for s in di.srcs),
                            f"abs modifier diff on {abs_tok} at {name}+0x{pc:x}",
                        )
            total_ins += len(prog)
        self.assertEqual(total_ins, expected_slots)

        # Also cross-check all 168 SM70 ISA forms in isa.py directly (covering unused forms too)
        sample_vals = {
            "D": 12, "A": 14, "B": 16, "C": 18, "I": 0x12345678, "F": 0x3F800000,
            "O": 0x20, "K": 0x160 // 4, "L": 0xCA, "H": 0x3210, "N": 7, "J": 5,
            "T": 0x20, "P": 3, "Q": 4, "S": 33,
        }
        sm70_forms = [f for fl in isa.FORMS.values() for f in fl if "SM70" in f.arches]
        self.assertGreaterEqual(len(sm70_forms), 168)
        ctrl = codec.Control(stall=3, yield_hint=0, wr=2, rd=4, wait=0x15, reuse=0x3)
        for form in sm70_forms:
            vals = {k: sample_vals[k] for k in form.keys}
            word = form.base | ctrl.word() | ((5 << 12) if form.guarded else 0)
            for k, v in vals.items():
                fld = isa.FIELDS[k]
                word |= (v & ((1 << fld.width) - 1)) << fld.pos
            di = decode_program(struct.pack("<QQ", word & ((1 << 64) - 1), word >> 64), base_pc=0x100)[0]
            if "D" in vals:
                self.assertEqual(di.dst, vals["D"], f"isa form {form.name} dst")
            for neg_tok, key in (("-{A}", "A"), ("-{B}", "B"), ("-{C}", "C")):
                if neg_tok in form.template:
                    self.assertTrue(
                        any(s.kind == K_REG and s.reg == vals[key] and s.neg for s in di.srcs),
                        f"isa form {form.name} neg {neg_tok}",
                    )


class EmulatorInstructionAndSafetyTrapTests(unittest.TestCase):
    """Comprehensive ISA coverage + adversarial negative trap verification."""

    def test_core_alu_fp16_fp64_ldc_lea_imad_hi_atomg_p2r_vote_and_bank_conflicts(self) -> None:
        # 1. LDC + LEA + IMAD.HI + I2F.F32 + F2I + POPC + IDP4A + ATOMG + HADD2/HMUL2/HFMA2
        out_va = 0x60_0000_0000
        atom_va = 0x60_0010_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 32 * 4 * 8, name="misc_out")
        gmem.map_region(atom_va, struct.pack("<I", 100), name="atom_cnt")

        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u64(0x168, atom_va)
        cbuf.write_u32(0x200, 0x12345678)

        # Build SM70 sequence mixing text-assembled & raw-word LDC/LEA/IMAD.HI/I2F
        prog = bytearray()
        prog += codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_LANEID | wr=0 stall=4",
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                    "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2",
                    "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2",
                    "IMAD.MOV.U32 R6, RZ, RZ, 0x00000001 | stall=2",
                    "ATOMG.E.ADD.STRONG.GPU PT, R7, [R4], R6 | wr=1 stall=4",
                    "IMAD.MOV.U32 R8, RZ, RZ, 0x01020304 | stall=2",
                    "IMAD.MOV.U32 R9, RZ, RZ, 0xfffefdfc | stall=2",
                    "IDP.4A.S8.S8 R10, R8, R9, RZ | stall=4",
                    "POPC R11, R8 | wr=2 stall=4",
                    # Non-FTZ FP16 subnormal test via HMUL2: 0x0001 (2^-24) * 2^14 (0x7400) = 2^-10 (0x1400)
                    "IMAD.MOV.U32 R12, RZ, RZ, 0x00010001 | stall=2",
                    "IMAD.MOV.U32 R13, RZ, RZ, 0x74007400 | stall=2",
                    "HMUL2 R14, R12, R13 | stall=4",
                    "HADD2 R15, R14, R14 | stall=4",
                    "HFMA2 R15, R14, R13, R15 | stall=4",
                    # Carry-chain IADD3 + IADD3.X: (0xffffffff + 5) -> lo=4, P0=1 -> hi=1
                    "IMAD.MOV.U32 R16, RZ, RZ, 0xffffffff | stall=2",
                    "IADD3 R17, P0, R16, 0x5, RZ | stall=4",
                    "IADD3.X R18, RZ, RZ, RZ, P0, !PT | stall=4",
                    # P2R / R2P roundtrip
                    "P2R R19, PR, RZ, 0x1 | stall=4",
                    "R2P PR, R19, 0x1 | stall=4",
                    "VOTE.ANY R20, P1, P0 | stall=4",
                ]
            ),
            arch="SM70",
        )
        # Append raw LDC, LEA, IMAD.HI, I2F.F32
        prog += _enc_ldc_b32(dst=21, bank=0, off=0x200)
        prog += _enc_lea_imm(dst=22, ra=0, imm=10, shift=2)  # lane*4 + 10
        prog += _enc_imad_hi_u32(dst=23, ra=16, rb=16, rc=0)  # ((0xffffffff^2)>>32) + lane = 0xfffffffe + lane
        prog += _enc_i2f_s32(dst=24, rb=0)
        # Store R10, R11, R14, R17, R18, R20, R21, R22 for lane 0
        prog += codec.assemble(
            "\n".join(
                [
                    "ISETP.EQ.U32.AND P2, PT, R0, RZ, PT | stall=12 yield=1",
                    "@P2 STG.E.SYS [R2+0x0], R10 | stall=4",
                    "@P2 STG.E.SYS [R2+0x4], R11 | stall=4",
                    "@P2 STG.E.SYS [R2+0x8], R14 | stall=4",
                    "@P2 STG.E.SYS [R2+0xc], R17 | stall=4",
                    "@P2 STG.E.SYS [R2+0x10], R18 | stall=4",
                    "@P2 STG.E.SYS [R2+0x14], R20 | stall=4",
                    "@P2 STG.E.SYS [R2+0x18], R21 | stall=4",
                    "@P2 STG.E.SYS [R2+0x1c], R22 | stall=4",
                    "@P2 STG.E.SYS [R2+0x20], R23 | stall=4",
                    "@P2 STG.E.SYS [R2+0x24], R24 | stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )

        # Verify independent disassembler works on all decoded instructions
        decoded = decode_program(bytes(prog))
        self.assertGreater(len(decoded), 25)
        self.assertIn("ATOMG", disassemble_instr(decoded[6]))

        Sm70Emulator(bytes(prog), gmem=gmem, cbuf=cbuf).run_grid(grid=(1, 1, 1), block=(32, 1, 1))

        atom_after, = struct.unpack("<I", gmem.read_raw(atom_va, 4))
        self.assertEqual(atom_after, 132)  # 100 + 32 lanes
        vals = struct.unpack("<10I", gmem.read_raw(out_va, 40))
        # IDP4A: 4*(-4) + 3*(-3) + 2*(-2) + 1*(-1) = -30 = 0xffffffe2
        self.assertEqual(vals[0], (-30) & 0xFFFFFFFF)
        # POPC(0x01020304) = 1 + 1 + 2 + 1 = 5
        self.assertEqual(vals[1], 5)
        # Non-FTZ HMUL2: 2^-24 * 2^14 = 2^-10 = 0x1400 in both halves!
        self.assertEqual(vals[2], 0x14001400)
        # IADD3 + IADD3.X carry
        self.assertEqual(vals[3], 4)
        self.assertEqual(vals[4], 1)
        # VOTE.ANY ballot = all 32 lanes true
        self.assertEqual(vals[5], 0xFFFFFFFF)
        # LDC c[0x0][0x200]
        self.assertEqual(vals[6], 0x12345678)
        # LEA lane0*4 + 10 = 10
        self.assertEqual(vals[7], 10)
        # IMAD.HI(0xffffffff, 0xffffffff, 0) = 0xfffffffe
        self.assertEqual(vals[8], 0xFFFFFFFE)
        # I2F.F32(0) = 0.0f
        self.assertEqual(vals[9], 0)

    def test_fp64_pipeline_i2f_dmul_dadd_dfma_frnd_f2f(self) -> None:
        out_va = 0x61_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 32 * 4, name="fp64_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)

        code = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_LANEID | wr=0 stall=4",
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                    "IMAD.WIDE.U32 R4, R0, 0x4, R2 | wait=1 stall=6",
                    "I2F.F64.U32 R8, R0 | wr=1 stall=4",
                    "IMAD.MOV.U32 R10, RZ, RZ, 0x00000000 | stall=2",
                    "IMAD.MOV.U32 R11, RZ, RZ, 0x3ff80000 | stall=2",  # 1.5 in FP64
                    "DMUL R12, R8, R10 | wait=2 stall=9",
                    "FRND.F64 R14, R12 | wr=2 stall=4",
                    "DADD R16, R12, -R14 | wait=4 stall=9",
                    "DFMA R18, R16, R10, R14 | stall=9",
                    "F2F.F32.F64 R20, R18 | wr=3 stall=4",
                    "STG.E.SYS [R4], R20 | wait=8 stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )
        Sm70Emulator(code, gmem=gmem, cbuf=cbuf).run_grid(grid=(1, 1, 1), block=(32, 1, 1))
        got = struct.unpack("<32f", gmem.read_raw(out_va, 32 * 4))
        for lane in range(32):
            v = float(lane) * 1.5
            r = float(round(v))
            exp = (v - r) * 1.5 + r
            self.assertAlmostEqual(got[lane], exp, places=5)

    def test_smem_32_bank_conflict_counter(self) -> None:
        # Stride-4 (1 word/lane) -> 0 conflicts (1-way); Stride-128 (32 words/lane) -> 32-way (31 conflicts)!
        code_clean = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_LANEID | wr=0 stall=4",
                    "IMAD.U32 R2, R0, 0x4, RZ | wait=1 stall=6",
                    "STS [R2], R0 | stall=4",
                    "LDS R4, [R2] | wr=1 stall=4",
                    "EXIT | wait=2 stall=5",
                ]
            ),
            arch="SM70",
        )
        _, st_clean = Sm70Emulator(code_clean).run_cta(block=(32, 1, 1))
        self.assertEqual(st_clean.smem_bank_conflicts, 0)
        self.assertEqual(st_clean.smem_max_way, 1)

        code_32way = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_LANEID | wr=0 stall=4",
                    "IMAD.U32 R2, R0, 0x80, RZ | wait=1 stall=6",
                    "STS [R2], R0 | stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )
        _, st_bad = Sm70Emulator(code_32way).run_cta(block=(32, 1, 1))
        self.assertEqual(st_bad.smem_max_way, 32)
        self.assertEqual(st_bad.smem_bank_conflicts, 31)

    def test_clean_bssy_bsync_divergent_diamond_reconvergence(self) -> None:
        # Lanes < 16 write 100, lanes >= 16 write 200, reconverge at BSYNC B0, then store
        out_va = 0x62_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 32 * 4, name="diamond_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)

        # pc=0x00: S2R R0, SR_LANEID
        # pc=0x10: ISETP.LT.U32.AND P0, PT, R0, 16, PT
        # pc=0x20: BSSY B0, target=0x70 (rel = 0x70 - 0x30 = 0x40)
        # pc=0x30: @P0 BRA 0x60 (rel = 0x60 - 0x40 = 0x20)
        # pc=0x40: MOV R4, 200
        # pc=0x50: BRA 0x70 (rel = 0x70 - 0x60 = 0x10)
        # pc=0x60: MOV R4, 100
        # pc=0x70: BSYNC B0
        # pc=0x80..: store R4 to out[lane] + BMOV.32.CLEAR B0 + EXIT
        head = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "ISETP.LT.U32.AND P0, PT, R0, 0x10, PT | wait=1 stall=12 yield=1\n",
            arch="SM70",
        )
        mid = (
            _enc_bssy(bar=0, rel_bytes=0x40)
            + codec.assemble("@P0 BRA 0x60 | stall=5\n", base=0x30, arch="SM70")
            + codec.assemble("IMAD.MOV.U32 R4, RZ, RZ, 200 | stall=2\n", base=0x40, arch="SM70")
            + codec.assemble("BRA 0x70 | stall=5\n", base=0x50, arch="SM70")
            + codec.assemble("IMAD.MOV.U32 R4, RZ, RZ, 100 | stall=2\n", base=0x60, arch="SM70")
            + _enc_bsync(bar=0)
            + _enc_bmov_clear(dst=255, bar=0)
        )
        tail = codec.assemble(
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "IMAD.WIDE.U32 R6, R0, 0x4, R2 | stall=6\n"
            "STG.E.SYS [R6], R4 | stall=4\n"
            "EXIT | stall=5\n",
            base=0x90,
            arch="SM70",
        )
        Sm70Emulator(head + mid + tail, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))
        got = struct.unpack("<32I", gmem.read_raw(out_va, 32 * 4))
        self.assertEqual(got, tuple(100 if i < 16 else 200 for i in range(32)))

    # --- Adversarial Negative Hardware Trap Tests ---

    def test_trap_uninitialized_gpr_and_predicate_reads(self) -> None:
        # (a1) Reading uninitialized R7
        code_gpr = codec.assemble("IADD3 R0, R7, RZ, RZ | stall=4\nEXIT | stall=5\n", arch="SM70")
        with self.assertRaises(UninitRegError):
            Sm70Emulator(code_gpr).run_cta(block=(32, 1, 1))

        # (a2) Guarding on uninitialized P3
        code_pred = codec.assemble("@P3 EXIT | stall=5\nEXIT | stall=5\n", arch="SM70")
        with self.assertRaises(UninitRegError):
            Sm70Emulator(code_pred).run_cta(block=(32, 1, 1))

    def test_trap_misaligned_register_pairs_and_sm8x_ur_space(self) -> None:
        va = 0x70_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(va, 256, name="align_buf")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, va)

        # (b1) Odd destination register LDG.E.64.SYS R3, [R4]
        code_odd_ldg = codec.assemble(
            "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "LDG.E.64.SYS R3, [R4] | wr=0 stall=4\n"
            "EXIT | wait=1 stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(MisalignedRegError):
            Sm70Emulator(code_odd_ldg, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))

        # (b2) Odd register on CS2R R5, SRZ
        code_odd_cs2r = codec.assemble("CS2R R5, SRZ | stall=2\nEXIT | stall=5\n", arch="SM70")
        with self.assertRaises(MisalignedRegError):
            Sm70Emulator(code_odd_cs2r).run_cta(block=(32, 1, 1))

        # (b3) Non-4-aligned LDG.E.128.SYS R2, [R4]
        code_128_unaligned = codec.assemble(
            "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "LDG.E.128.SYS R2, [R4] | wr=0 stall=4\n"
            "EXIT | wait=1 stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(MisalignedRegError):
            Sm70Emulator(code_128_unaligned, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))

        # (b4) Non-URZ hidden UR operand on SM86 LDG.E -> InvalidAddrSpaceError
        bad_ur_ldg = _w(
            0x00000004_04007981,  # op=0x981, dst=R0, addr=R4, ur=UR4 (bits 37:32 = 4 != 63!)
            0x0C1E1900 | _ctrl(4),
        )
        prog_ur = (
            codec.assemble(
                "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x164] | stall=2\n",
                arch="SM70",
            )
            + bad_ur_ldg
            + codec.assemble("EXIT | stall=5\n", arch="SM70")
        )
        with self.assertRaises(InvalidAddrSpaceError):
            Sm70Emulator(prog_ur, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))

    def test_trap_oob_and_misaligned_memory_accesses(self) -> None:
        va = 0x80_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(va, 16, name="tiny_16b")  # only 4 floats!
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, va)

        # (c1) 32 lanes write 128B into 16B region -> OOBMemoryError
        code_oob = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "IMAD.WIDE.U32 R4, R0, 0x4, R2 | wait=1 stall=6\n"
            "STG.E.SYS [R4], R0 | stall=4\n"
            "EXIT | stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(OOBMemoryError):
            Sm70Emulator(code_oob, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))

        # (c2) Misaligned 4B load at va + 2 -> MisalignedAddrError
        code_mis = codec.assemble(
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "LDG.E.SYS R6, [R2+0x2] | wr=0 stall=4\n"
            "EXIT | wait=1 stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(MisalignedAddrError):
            Sm70Emulator(code_mis, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))

    def test_trap_convergence_deadlocks_and_infinite_loop_watchdog(self) -> None:
        # (d1) Reaching BSYNC without prior BSSY -> DeadlockError
        code_unarmed = _enc_bsync(bar=0) + codec.assemble("EXIT | stall=5\n", arch="SM70")
        with self.assertRaises(DeadlockError):
            Sm70Emulator(code_unarmed).run_cta(block=(32, 1, 1))

        # (d2) BSSY B0 twice without clearing -> DeadlockError
        code_double_bssy = (
            _enc_bssy(bar=0, rel_bytes=0x10)
            + _enc_bssy(bar=0, rel_bytes=0x00)
            + _enc_bsync(bar=0)
            + codec.assemble("EXIT | stall=5\n", arch="SM70")
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(code_double_bssy).run_cta(block=(32, 1, 1))

        # (d3) Divergent BAR.SYNC (lanes < 16 EXIT before BAR.SYNC) -> DeadlockError
        code_div_bar = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "ISETP.LT.U32.AND P0, PT, R0, 0x10, PT | wait=1 stall=12 yield=1\n"
            "@P0 EXIT | stall=5\n"
            "BAR.SYNC 0x0 | stall=6\n"
            "EXIT | stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(code_div_bar).run_cta(block=(32, 1, 1))

        # (d4) Infinite loop trapped cleanly by step watchdog -> DeadlockError
        code_inf = codec.assemble("loop: NOP | stall=1\nBRA loop | stall=5\n", arch="SM70")
        with self.assertRaises(DeadlockError):
            Sm70Emulator(code_inf, max_steps=128).run_cta(block=(32, 1, 1))

        # (d5) Corrupt/illegal opcode rejected by independent decoder -> DecodeError
        with self.assertRaises(DecodeError):
            Sm70Emulator(bytes(16))

    def test_adversarial_iadd3_64bit_sub_zero_borrow_sat_nan_fp16swiz_atomg_f32_and_partial_warp(
        self,
    ) -> None:
        """Regression tests for 64-bit IADD3/IADD3.X borrow when b==0, .SAT, NaN FMNMX/FSETP,
        FP16x2 H0_H0/H1_H1 swizzles, ATOMG.E.ADD.F32, sub-warp SHFL.UP, and partial warp block=13.
        """
        out_va = 0x90_0000_0000
        atom_va = 0x90_0010_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 256, name="adv_out")
        gmem.map_region(atom_va, struct.pack("<f", 1.5), name="atom_f32")

        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u64(0x168, atom_va)
        # (a_lo, a_hi) = (10, 5), (b_lo, b_hi) = (0, 2) -> diff = (10, 3) (must NOT borrow!)
        # (c_lo, c_hi) = (3, 5),  (d_lo, d_hi) = (10, 2) -> diff = (0xfffffff9, 2) (MUST borrow!)
        cbuf.write_u32(0x170, 10)
        cbuf.write_u32(0x174, 5)
        cbuf.write_u32(0x178, 0)
        cbuf.write_u32(0x17C, 2)
        cbuf.write_u32(0x180, 3)
        cbuf.write_u32(0x184, 0x7FC00000)  # qNaN
        cbuf.write_f32(0x188, 2.5)
        cbuf.write_f32(0x18C, -3.0)
        # Packed FP16x2: h0 = 1.5, h1 = -2.0
        cbuf.write_u32(0x190, f32_to_u16(1.5) | (f32_to_u16(-2.0) << 16))
        cbuf.write_u32(0x194, f32_to_u16(4.0) | (f32_to_u16(0.5) << 16))

        def _iadd3_sub_lo(dst: int, pdst: int, ra: int, rb: int) -> bytes:
            # IADD3 Rd, Pdst, Ra, -Rb, RZ (op=0x210, bit 63=neg Rb)
            lo = 0x0210 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32) | (1 << 63)
            hi = 255 | ((pdst & 7) << 17) | (7 << 20) | (7 << 23) | _ctrl(2)
            return _w(lo, hi)

        def _iadd3_x_sub_hi(dst: int, ra: int, rb: int, pin: int) -> bytes:
            # IADD3.X Rd, Ra, -Rb, RZ, Pin, !PT (op=0x210, bit 74=X, bit 63=neg Rb, psrc2=!PT -> 0)
            lo = 0x0210 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32) | (1 << 63)
            hi = (
                255
                | (1 << 10)  # bit 74 = .X
                | (7 << 13) | (1 << 16)  # psrc2 = !PT (0)
                | (7 << 17) | (7 << 20)  # pdst=PT, pdst2=PT
                | ((pin & 7) << 23)
                | _ctrl(2)
            )
            return _w(lo, hi)

        # FADD.SAT Rd, Ra, Rb (op=0x221, bit 77 = hi bit 13 = SAT)
        def _fadd_sat(dst: int, ra: int, rb: int) -> bytes:
            lo = 0x0221 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32)
            hi = (1 << 13) | _ctrl(4)
            return _w(lo, hi)

        # HADD2 Rd, Ra.H0_H0, Rb.H1_H1 (op=0x230, bits 75:74=2 (H0_H0), bits 61:60=3 (H1_H1))
        def _hadd2_swiz(dst: int, ra: int, rb: int) -> bytes:
            lo = 0x0230 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32) | (3 << 60)
            hi = (2 << 10) | _ctrl(4)
            return _w(lo, hi)

        # FSETP.LTU.AND Pdst, PT, Ra, Rb, PT (op=0x20b, cmp=0x9 (LTU), bop=0 (AND))
        def _fsetp_ltu(pdst: int, ra: int, rb: int) -> bytes:
            lo = 0x020B | (7 << 12) | (ra << 24) | (rb << 32)
            hi = (9 << 12) | ((pdst & 7) << 17) | (7 << 20) | (7 << 23) | _ctrl(4)
            return _w(lo, hi)

        # ATOMG.E.ADD.F32.STRONG.GPU PT, RZ, [Raddr], Rval (op=0x3a8, dtype=5 at bits 75:73 -> hi[11:9])
        def _atomg_f32(raddr: int, rval: int) -> bytes:
            lo = 0x03A8 | (7 << 12) | (255 << 16) | (raddr << 24) | (rval << 32)
            hi = (5 << 9) | _ctrl(4)
            return _w(lo, hi)

        prog = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_LANEID | wr=0 stall=4",
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                    "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2",
                    "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2",
                    "IMAD.MOV.U32 R10, RZ, RZ, c[0x0][0x170] | stall=2",  # 10
                    "IMAD.MOV.U32 R11, RZ, RZ, c[0x0][0x174] | stall=2",  # 5
                    "IMAD.MOV.U32 R12, RZ, RZ, c[0x0][0x178] | stall=2",  # 0
                    "IMAD.MOV.U32 R13, RZ, RZ, c[0x0][0x17c] | stall=2",  # 2
                    "IMAD.MOV.U32 R14, RZ, RZ, c[0x0][0x180] | stall=2",  # 3
                    "IMAD.MOV.U32 R15, RZ, RZ, c[0x0][0x184] | stall=2",  # NaN
                    "IMAD.MOV.U32 R16, RZ, RZ, c[0x0][0x188] | stall=2",  # 2.5
                    "IMAD.MOV.U32 R17, RZ, RZ, c[0x0][0x18c] | stall=2",  # -3.0
                    "IMAD.MOV.U32 R18, RZ, RZ, c[0x0][0x190] | stall=2",  # (1.5, -2.0)
                    "IMAD.MOV.U32 R19, RZ, RZ, c[0x0][0x194] | stall=2",  # (4.0, 0.5)
                    # FMNMX(NaN, 2.5) -> 2.5 (both min and max drop NaN!)
                    "FMNMX R24, R15, R16, PT | stall=4",
                    "FMNMX R25, R15, R16, !PT | stall=4",
                ]
            ),
            arch="SM70",
        )
        # Raw SHFL.DOWN (mode=2, delta=2, clamp=12 for 13-thread partial warp) -> R28
        shfl_down_c12 = _w(
            0x0F89 | (7 << 12) | (28 << 16) | (0 << 24) | (12 << 40) | (2 << 53) | (2 << 58),
            (7 << 17) | _ctrl(4),
        )
        # Raw SHFL.UP (mode=1, delta=1, seg_mask=0x10 width=16, clamp=0) -> R29
        shfl_up_w16 = _w(
            0x0F89 | (7 << 12) | (29 << 16) | (0 << 24) | (0x1000 << 40) | (1 << 53) | (1 << 58),
            (7 << 17) | _ctrl(4),
        )
        prog += (
            _iadd3_sub_lo(20, 0, 10, 12)          # 10 - 0 -> R20=10, P0=1
            + _iadd3_x_sub_hi(21, 11, 13, 0)      # 5 - 2 + borrow(0) -> R21=3
            + _iadd3_sub_lo(22, 1, 14, 10)        # 3 - 10 -> R22=0xfffffff9, P1=0
            + _iadd3_x_sub_hi(23, 11, 13, 1)      # 5 - 2 - 1 -> R23=2
            + _fadd_sat(26, 16, 16)               # sat(2.5 + 2.5) = 1.0
            + _fadd_sat(27, 16, 17)               # sat(2.5 + -3.0) = 0.0
            + _fadd_sat(30, 15, 16)               # sat(NaN + 2.5) = 0.0
            + _hadd2_swiz(31, 18, 19)             # (1.5,1.5) + (0.5,0.5) = (2.0, 2.0)
            + _fsetp_ltu(2, 15, 16)               # LTU(NaN, 2.5) = True
            + shfl_down_c12
            + shfl_up_w16
            + _atomg_f32(4, 16)                   # 13 active lanes each add 2.5 to 1.5 -> 34.0
        )
        prog += codec.assemble(
            "\n".join(
                [
                    "SEL R32, R10, RZ, P2 | stall=4",
                    "ISETP.EQ.U32.AND P3, PT, R0, RZ, PT | stall=12 yield=1",
                    "@P3 STG.E.SYS [R2+0x0], R20 | stall=4",
                    "@P3 STG.E.SYS [R2+0x4], R21 | stall=4",
                    "@P3 STG.E.SYS [R2+0x8], R22 | stall=4",
                    "@P3 STG.E.SYS [R2+0xc], R23 | stall=4",
                    "@P3 STG.E.SYS [R2+0x10], R24 | stall=4",
                    "@P3 STG.E.SYS [R2+0x14], R25 | stall=4",
                    "@P3 STG.E.SYS [R2+0x18], R26 | stall=4",
                    "@P3 STG.E.SYS [R2+0x1c], R27 | stall=4",
                    "@P3 STG.E.SYS [R2+0x20], R30 | stall=4",
                    "@P3 STG.E.SYS [R2+0x24], R31 | stall=4",
                    "@P3 STG.E.SYS [R2+0x28], R32 | stall=4",
                    "ISETP.EQ.U32.AND P4, PT, R0, 0x5, PT | stall=12 yield=1",
                    "@P4 STG.E.SYS [R2+0x2c], R29 | stall=4",
                    "@P4 STG.E.SYS [R2+0x30], R28 | stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )
        # Execute as a partial warp (only 13 threads active!)
        Sm70Emulator(prog, gmem=gmem, cbuf=cbuf).run_cta(block=(13, 1, 1))
        out = struct.unpack("<13I", gmem.read_raw(out_va, 52))
        self.assertEqual(out[0], 10)
        self.assertEqual(out[1], 3)  # 5 - 2 with b_lo==0 MUST NOT borrow!
        self.assertEqual(out[2], 0xFFFFFFF9)
        self.assertEqual(out[3], 2)  # 5 - 2 - borrow(1) = 2
        self.assertEqual(u32_to_f32(out[4]), 2.5)
        self.assertEqual(u32_to_f32(out[5]), 2.5)
        self.assertEqual(u32_to_f32(out[6]), 1.0)  # sat(5.0)
        self.assertEqual(u32_to_f32(out[7]), 0.0)  # sat(-0.5)
        self.assertEqual(u32_to_f32(out[8]), 0.0)  # sat(NaN)
        self.assertEqual(u16_to_f32(out[9] & 0xFFFF), 2.0)
        self.assertEqual(u16_to_f32(out[9] >> 16), 2.0)
        self.assertEqual(out[10], 10)  # LTU(NaN, 2.5) == True
        self.assertEqual(out[11], 4)   # lane 5 SHFL.UP delta=1 -> lane 4's value = 4
        self.assertEqual(out[12], 7)   # lane 5 SHFL.DOWN delta=2 -> lane 7's value = 7
        atom_res = struct.unpack("<f", gmem.read_raw(atom_va, 4))[0]
        self.assertAlmostEqual(atom_res, 1.5 + 13 * 2.5, places=5)

    def test_hmma_884_all_four_matrix_layouts_row_col_f32_and_f16(self) -> None:
        """Verify HMMA.884 ROW.ROW, ROW.COL, COL.ROW, COL.COL in F32.F32 and F16.F16."""
        def _enc_hmma(dst: int, ra: int, rb: int, rc: int, step: int, a_col: int, b_col: int, f32: int) -> bytes:
            lo = 0x0236 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32)
            hi = (
                rc
                | ((a_col & 1) << 9)
                | ((b_col & 1) << 10)
                | ((f32 & 1) << 12)
                | ((f32 & 1) << 14)
                | ((step & 3) << 15)
                | _ctrl(6)
            )
            return _w(lo, hi)

        # Deterministic 8x4 A and 4x8 B (exact representable half floats)
        mat_a = [[0.25 * ((m * 3 + k + 1) % 7 - 3) for k in range(4)] for m in range(8)]
        mat_b = [[0.5 * ((k * 5 + n + 2) % 5 - 2) for n in range(8)] for k in range(4)]
        ref = [[sum(mat_a[m][k] * mat_b[k][n] for k in range(4)) for n in range(8)] for m in range(8)]

        for a_col in (0, 1):
            for b_col in (0, 1):
                for f32 in (0, 1):
                    # Pack A (32 lanes x 8B) and B (32 lanes x 8B) per CuTe SM70_8x8x4 quadpair layout
                    in_a = bytearray(32 * 8)
                    in_b = bytearray(32 * 8)
                    for qp in range(4):
                        for t in range(8):
                            lid = qp * 4 + (t & 3) + (t >> 2) * 16
                            if not a_col:
                                av = [mat_a[t][k] for k in range(4)]
                            else:
                                m0, k = (t >> 2) * 4, t & 3
                                av = [mat_a[m0 + v][k] for v in range(4)]
                            if b_col:
                                bv = [mat_b[k][t] for k in range(4)]
                            else:
                                n0, k = (t >> 2) * 4, t & 3
                                bv = [mat_b[k][n0 + v] for v in range(4)]
                            struct.pack_into("<4H", in_a, lid * 8, *(f32_to_u16(v) for v in av))
                            struct.pack_into("<4H", in_b, lid * 8, *(f32_to_u16(v) for v in bv))

                    va_a, va_b, va_out = 0x92_0000_0000, 0x92_0010_0000, 0x92_0020_0000
                    gmem = GlobalMemory()
                    gmem.map_region(va_a, bytes(in_a), readonly=True)
                    gmem.map_region(va_b, bytes(in_b), readonly=True)
                    n_steps = 4 if f32 else 2
                    gmem.map_region(va_out, 32 * n_steps * 8)
                    cbuf = ConstantMemory()
                    cbuf.write_u64(0x160, va_a)
                    cbuf.write_u64(0x168, va_b)
                    cbuf.write_u64(0x170, va_out)

                    prog = codec.assemble(
                        "\n".join(
                            [
                                "S2R R0, SR_LANEID | wr=0 stall=4",
                                "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                                "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                                "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2",
                                "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2",
                                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x170] | stall=2",
                                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x174] | stall=2",
                                "IMAD.WIDE.U32 R8, R0, 0x8, R2 | wait=1 stall=6",
                                "IMAD.WIDE.U32 R10, R0, 0x8, R4 | stall=6",
                                "LDG.E.64.SYS R12, [R8] | wr=0 stall=4",
                                "LDG.E.64.SYS R14, [R10] | wr=1 stall=4",
                                f"IMAD.WIDE.U32 R16, R0, {n_steps * 8:#x}, R6 | wait=3 stall=6",
                            ]
                        ),
                        arch="SM70",
                    )
                    for step in range(n_steps):
                        prog += _enc_hmma(20, 12, 14, 255, step, a_col, b_col, f32)
                        prog += codec.assemble(
                            f"STG.E.64.SYS [R16+{step * 8:#x}], R20 | stall=4\n",
                            arch="SM70",
                        )
                    prog += codec.assemble("EXIT | stall=5\n", arch="SM70")

                    Sm70Emulator(prog, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))
                    raw = gmem.read_raw(va_out, 32 * n_steps * 8)
                    for t in range(8):
                        lid = (t & 3) + (t >> 2) * 16  # qp=0
                        for step in range(n_steps):
                            off = (lid * n_steps + step) * 8
                            if f32:
                                g0, g1 = struct.unpack_from("<ff", raw, off)
                                m = (t & 1) + ((step & 1) * 2) + ((t >> 2) * 4)
                                n0 = (t & 2) + ((step >> 1) * 4)
                                self.assertAlmostEqual(g0, ref[m][n0], places=4)
                                self.assertAlmostEqual(g1, ref[m][n0 + 1], places=4)
                            else:
                                hs = struct.unpack_from("<4H", raw, off)
                                m = t
                                n0 = step * 4
                                for k in range(4):
                                    self.assertAlmostEqual(u16_to_f32(hs[k]), ref[m][n0 + k], places=2)


    def test_adversarial_hfma2_swizzle_hadd2_f32_cbuf_neg_rnd_bar_id_its_and_scoreboard(self) -> None:
        """Regression tests for HFMA2 swizzle/Rc aliasing, 2-op HADD2.F32, IADD3 cbuf neg,
        FADD.RM -0.0, I2F.F32 rounding, F2F.F32.F16, BAR.SYNC ID mismatch, BSYNC target check,
        WARPSYNC sub-warp masks, divergent SHFL, and dynamic scoreboard RAW/WAR/bar6 traps.
        """
        out_va = 0x95_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 64, name="reg_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u32(0x170, f32_to_u16(2.0) | (f32_to_u16(-99.0) << 16))
        cbuf.write_u32(0x174, f32_to_u16(3.0) | (f32_to_u16(4.0) << 16))
        cbuf.write_u32(0x178, f32_to_u16(10.0) | (f32_to_u16(20.0) << 16))
        cbuf.write_u32(0x17C, 3)

        # HFMA2 R4, R1.H0_H0, R2, R3 (bits[75:74]=2 must NOT negate R3!)
        hfma2_swiz = _w(0x0231 | (7 << 12) | (4 << 16) | (1 << 24) | (2 << 32), 3 | (2 << 10) | _ctrl(4))
        # HADD2.F32 R5, R1.H0_H0, R2.H1_H1 -> 2.0 + 4.0 = 6.0f
        hadd2_f32 = _w(
            0x0230 | (7 << 12) | (5 << 16) | (1 << 24) | (2 << 32) | (3 << 60),
            (1 << 14) | (2 << 10) | _ctrl(4),
        )
        # IADD3 R8, R9, -c[0x0][0x17c], RZ (form=5, bit 63=neg) -> 10 - 3 = 7
        iadd3_cb_neg = _w(
            0x0A10 | (7 << 12) | (8 << 16) | (9 << 24) | (0x17C << 38) | (1 << 63),
            0x07FFE0FF | _ctrl(4),
        )
        # FADD.RM R10, R11 (+1.0), R12 (-1.0) -> -0.0 (0x80000000)
        fadd_rm = _w(0x0221 | (7 << 12) | (10 << 16) | (11 << 24) | (12 << 32), (1 << 14) | _ctrl(4))
        # I2F.F32.S32.RP R13, R14 (16777217 = 0x01000001) -> 16777218.0f
        i2f_rp = _w(0x0306 | (7 << 12) | (13 << 16) | (14 << 32), 0x00201400 | (2 << 14) | _ctrl(4))
        # F2F.F32.F16 R15, R1 (src_sz=1 at bits[85:84], dst_sz=2 at bits[76:75]) -> 2.0f
        f2f_f32_f16 = _w(0x0304 | (7 << 12) | (15 << 16) | (1 << 32), (1 << 20) | (2 << 11) | _ctrl(4))

        prog = (
            codec.assemble(
                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x164] | stall=2\n"
                "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x170] | stall=2\n"
                "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x174] | stall=2\n"
                "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x178] | stall=2\n"
                "IMAD.MOV.U32 R9, RZ, RZ, 0xa | stall=2\n"
                "IMAD.MOV.U32 R11, RZ, RZ, 0x3f800000 | stall=2\n"
                "IMAD.MOV.U32 R12, RZ, RZ, 0xbf800000 | stall=2\n"
                "IMAD.MOV.U32 R14, RZ, RZ, 0x01000001 | stall=2\n",
                arch="SM70",
            )
            + hfma2_swiz
            + hadd2_f32
            + iadd3_cb_neg
            + fadd_rm
            + i2f_rp
            + f2f_f32_f16
            + codec.assemble(
                "STG.E.SYS [R6+0x0], R4 | stall=4\n"
                "STG.E.SYS [R6+0x4], R5 | stall=4\n"
                "STG.E.SYS [R6+0x8], R8 | stall=4\n"
                "STG.E.SYS [R6+0xc], R10 | stall=4\n"
                "STG.E.SYS [R6+0x10], R13 | stall=4\n"
                "STG.E.SYS [R6+0x14], R15 | stall=4\n"
                "EXIT | stall=5\n",
                arch="SM70",
            )
        )
        Sm70Emulator(prog, gmem=gmem, cbuf=cbuf).run_cta(block=(1, 1, 1))
        out = struct.unpack("<6I", gmem.read_raw(out_va, 24))
        self.assertEqual((u16_to_f32(out[0] & 0xFFFF), u16_to_f32(out[0] >> 16)), (16.0, 28.0))
        self.assertEqual(u32_to_f32(out[1]), 6.0)
        self.assertEqual(out[2], 7)
        self.assertEqual(out[3], 0x80000000)  # -0.0 under RM
        self.assertEqual(u32_to_f32(out[4]), 16777218.0)
        self.assertEqual(u32_to_f32(out[5]), 2.0)

        # Mismatched CTA BAR.SYNC barrier IDs (warp 0 bar 0 vs warp 1 bar 1) -> DeadlockError
        bar0 = _w(0x0000_0000_0000_7B1D, _ctrl(6))
        bar1 = _w(0x0000_0001_0000_7B1D, _ctrl(6))
        prog_bar = (
            codec.assemble(
                "S2R R0, SR_TID.X | wr=0 stall=4\n"
                "ISETP.LT.U32.AND P0, PT, R0, 0x20, PT | wait=1 stall=12 yield=1\n"
                "@P0 BRA 0x50 | stall=5\n",
                base=0,
                arch="SM70",
            )
            + bar1
            + codec.assemble("EXIT | stall=5\n", base=0x40, arch="SM70")
            + bar0
            + codec.assemble("EXIT | stall=5\n", base=0x60, arch="SM70")
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(prog_bar).run_cta(block=(64, 1, 1))

        # BSYNC executed at wrong PC (!= BSSY armed target) -> DeadlockError (DIVERGENT_REC_PC)
        prog_rec = (
            _enc_bssy(bar=0, rel_bytes=0x20)  # target=0x30
            + _enc_bsync(bar=0)               # wrong PC 0x10!
            + codec.assemble("EXIT | stall=5\n", base=0x20, arch="SM70")
            + _enc_bsync(bar=0)
            + codec.assemble("EXIT | stall=5\n", base=0x40, arch="SM70")
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(prog_rec).run_cta(block=(32, 1, 1))

        # WARPSYNC disjoint sub-warp masks where lane 31 exited -> DeadlockError
        warpsync_reg = _w(0x0348 | (7 << 12) | (4 << 24), 0x03800000 | _ctrl(5))
        prog_ws = (
            codec.assemble(
                "S2R R0, SR_LANEID | wr=0 stall=4\n"
                "ISETP.LT.U32.AND P0, PT, R0, 0x10, PT | wait=1 stall=12 yield=1\n"
                "IMAD.MOV.U32 R2, RZ, RZ, 0x0000ffff | stall=2\n"
                "IMAD.MOV.U32 R3, RZ, RZ, 0xffff0000 | stall=2\n"
                "SEL R4, R2, R3, P0 | stall=4\n"
                "ISETP.EQ.U32.AND P1, PT, R0, 0x1f, PT | stall=12 yield=1\n"
                "@P1 EXIT | stall=5\n",
                base=0,
                arch="SM70",
            )
            + warpsync_reg
            + codec.assemble("EXIT | stall=5\n", base=0x80, arch="SM70")
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(prog_ws).run_cta(block=(32, 1, 1))

        # SHFL reading from an absent lane in a partial warp -> DeadlockError
        prog_shfl_bad = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "SHFL.BFLY PT, R1, R0, 0x10, 0x1f | wait=1 wr=1 stall=4\n"
            "EXIT | wait=2 stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(DeadlockError):
            Sm70Emulator(prog_shfl_bad).run_cta(block=(13, 1, 1))

        # Dynamic scoreboard traps: RAW missing wait, WAR missing wait, reserved bar 6
        prog_raw = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "IADD3 R1, R0, RZ, RZ | stall=4\n"  # missing wait=1!
            "EXIT | stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(ScoreboardHazardError):
            Sm70Emulator(prog_raw, check_scoreboard=True).run_cta(block=(32, 1, 1))

        prog_war = codec.assemble(
            "S2R R0, SR_LANEID | wr=0 stall=4\n"
            "STS [RZ], R0 | wait=1 rd=1 stall=4\n"
            "IMAD.MOV.U32 R0, RZ, RZ, 0x1 | stall=2\n"  # overwrites R0 without wait=2!
            "EXIT | stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(ScoreboardHazardError):
            Sm70Emulator(prog_war, check_scoreboard=True).run_cta(block=(32, 1, 1))

        prog_bar6 = codec.assemble(
            "S2R R0, SR_LANEID | wr=6 stall=4\nEXIT | stall=5\n",
            arch="SM70",
        )
        with self.assertRaises(ScoreboardHazardError):
            Sm70Emulator(prog_bar6, check_scoreboard=True).run_cta(block=(32, 1, 1))

    def test_wide_rz_stores_bundle_bounds_h2_imm_and_f2f_f16_rounding(self) -> None:
        """Regression tests for RZ wide stores/HMMA, R254/R252 bundle overflow,
        FP16x2 immediate swizzle isolation, and F2F.F16.F32 directed rounding modes.
        """
        out_va = 0x98_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, b"\xAA" * 64, name="wide_rz_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u32(0x168, f32_to_u16(2.0) | (f32_to_u16(4.0) << 16))
        cbuf.write_u32(0x16C, f32_to_u16(10.0) | (f32_to_u16(20.0) << 16))
        cbuf.write_f32(0x170, 1.0 + 2**-12)  # strictly between FP16 0x3c00 and 0x3c01
        cbuf.write_f32(0x174, 70000.0)       # exceeds FP16 max 65504.0 (0x7bff)

        # (1) Legal STG.E.64/128 and STS.64/128 with RZ source must write all zeros (no IndexError)
        #     and HMMA.884 with RZ in A/B/D must execute cleanly.
        hmma_rz = _w(0x0236 | (7 << 12) | (255 << 16) | (255 << 24) | (255 << 32), 0x54FF | _ctrl(6))
        # (2) HMUL2 / HADD2 / HFMA2 immediate forms with packed (0.5, 1.0) = 0x3C003800
        #     (bits[61:60] == 3 must NOT trigger .H1_H1 swizzle!)
        imm_h2 = f32_to_u16(0.5) | (f32_to_u16(1.0) << 16)
        hmul2_imm = _w(0x0832 | (7 << 12) | (10 << 16) | (4 << 24) | (imm_h2 << 32), _ctrl(4))
        hadd2_imm = _w(0x0830 | (7 << 12) | (11 << 16) | (4 << 24) | (imm_h2 << 32), _ctrl(4))
        hfma2_imm = _w(0x0831 | (7 << 12) | (12 << 16) | (4 << 24) | (imm_h2 << 32), 5 | _ctrl(4))
        # HFMA2 form=2 (0x431): R13 = R4.H0_H0 * R5 + (0.5, 1.0); bits[75:74]=2 must NOT neg/abs R5!
        hfma2_f2 = _w(0x0431 | (7 << 12) | (13 << 16) | (4 << 24) | (imm_h2 << 32), 5 | (2 << 10) | _ctrl(4))
        # (3) F2F.F16.F32 directed rounding: RP(1 + 2^-12)=0x3c01, RM(1 + 2^-12)=0x3c00,
        #     RZ(70000.0)=0x7bff (65504.0), RN(70000.0)=0x7c00 (+inf)
        f2f_rp = _w(0x0304 | (7 << 12) | (14 << 16) | (6 << 32), (2 << 20) | (1 << 11) | (2 << 14) | _ctrl(4))
        f2f_rm = _w(0x0304 | (7 << 12) | (15 << 16) | (6 << 32), (2 << 20) | (1 << 11) | (1 << 14) | _ctrl(4))
        f2f_rz_ovf = _w(0x0304 | (7 << 12) | (16 << 16) | (7 << 32), (2 << 20) | (1 << 11) | (3 << 14) | _ctrl(4))
        f2f_rn_ovf = _w(0x0304 | (7 << 12) | (17 << 16) | (7 << 32), (2 << 20) | (1 << 11) | (0 << 14) | _ctrl(4))

        prog = (
            codec.assemble(
                "IMAD.MOV.U32 R0, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x164] | stall=2\n"
                "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2\n"
                "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2\n"
                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x170] | stall=2\n"
                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x174] | stall=2\n"
                "STG.E.64.SYS [R0+0x0], RZ | stall=4\n"
                "STG.E.128.SYS [R0+0x10], RZ | stall=4\n"
                "STS.64 [RZ+0x0], RZ | stall=4\n"
                "STS.128 [RZ+0x10], RZ | stall=4\n",
                arch="SM70",
            )
            + hmma_rz
            + hmul2_imm
            + hadd2_imm
            + hfma2_imm
            + hfma2_f2
            + f2f_rp
            + f2f_rm
            + f2f_rz_ovf
            + f2f_rn_ovf
            + codec.assemble(
                "STG.E.SYS [R0+0x20], R10 | stall=4\n"
                "STG.E.SYS [R0+0x24], R11 | stall=4\n"
                "STG.E.SYS [R0+0x28], R12 | stall=4\n"
                "STG.E.SYS [R0+0x2c], R13 | stall=4\n"
                "STG.E.SYS [R0+0x30], R14 | stall=4\n"
                "STG.E.SYS [R0+0x34], R15 | stall=4\n"
                "STG.E.SYS [R0+0x38], R16 | stall=4\n"
                "STG.E.SYS [R0+0x3c], R17 | stall=4\n"
                "EXIT | stall=5\n",
                arch="SM70",
            )
        )
        smem, _ = Sm70Emulator(prog, gmem=gmem, cbuf=cbuf).run_cta(block=(32, 1, 1))
        self.assertEqual(gmem.read_raw(out_va, 8), b"\x00" * 8)
        self.assertEqual(gmem.read_raw(out_va + 0x10, 16), b"\x00" * 16)
        self.assertEqual(smem.read_bytes(0, 8), b"\x00" * 8)
        self.assertEqual(smem.read_bytes(0x10, 16), b"\x00" * 16)

        vals = struct.unpack("<8I", gmem.read_raw(out_va + 0x20, 32))
        self.assertEqual((u16_to_f32(vals[0] & 0xFFFF), u16_to_f32(vals[0] >> 16)), (1.0, 4.0))
        self.assertEqual((u16_to_f32(vals[1] & 0xFFFF), u16_to_f32(vals[1] >> 16)), (2.5, 5.0))
        self.assertEqual((u16_to_f32(vals[2] & 0xFFFF), u16_to_f32(vals[2] >> 16)), (11.0, 24.0))
        self.assertEqual((u16_to_f32(vals[3] & 0xFFFF), u16_to_f32(vals[3] >> 16)), (20.5, 41.0))
        self.assertEqual(vals[4], 0x3C01)
        self.assertEqual(vals[5], 0x3C00)
        self.assertEqual(vals[6], 0x7BFF)
        self.assertEqual(vals[7], 0x7C00)

        # (4) High-register bundle boundary overflow (R254:R255 for .64, R252..R255 for .128) -> MisalignedRegError
        for asm_line in ("LDG.E.64.SYS R254, [R0] | wr=0 stall=4", "LDG.E.128.SYS R252, [R0] | wr=0 stall=4"):
            bad = codec.assemble(
                "IMAD.MOV.U32 R0, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x164] | stall=2\n"
                + asm_line + "\nEXIT | wait=1 stall=5\n",
                arch="SM70",
            )
            with self.assertRaises(MisalignedRegError, msg=asm_line):
                Sm70Emulator(bad, gmem=gmem, cbuf=cbuf).run_cta(block=(1, 1, 1))

    def test_hmma_884_v100_bit_accurate_numerical_model(self) -> None:
        """Verify bit-accurate V100 (2, 23, 0) HMMA.884 model (Khattak & Mikaitis, TACO 2026):
        denormalized partial products, n_eab=0 alignment truncation, early c, N_FMA=4,
        FP32 RZ vs FP16 RNE, min_exp_limit=-19, subnormals, and NaN/Inf precedence.
        """
        from emu_sm70 import _u16_to_f32_bits_exact

        def h(v: float) -> int:
            return f32_to_u16(v)

        def f(v: float) -> int:
            return f32_to_u32(v)

        # 0. Exhaustive FP16 -> FP32 lossless widening across all 65,536 encodings.
        for bits in range(65536):
            self.assertEqual(_u16_to_f32_bits_exact(bits), f32_to_u32(u16_to_f32(bits)))

        u = 2.0 ** -23  # FP32 unit in last place at 1.0 (G = 2^-23 for V100 n_eab=0)

        # 1. Denormalized partial products (2, 23, 0) vs normalized product & early c:
        #    1.5 * 1.5 stays denormalized as 10.01_2 * 2^0, keeping 2^-23 terms on grid.
        self.assertEqual(
            hmma_v100_dot4_f32([h(1.5), h(2**-12), h(2**-12), 0], [h(1.5), h(2**-11), h(2**-11), 0], 0),
            f(2.25 + 2.0 * u),
        )
        #    1.0 * 2.25 is 01.001_2 * 2^1, shifting 2^-23 off the 23-bit fractional grid.
        self.assertEqual(
            hmma_v100_dot4_f32([h(1.0), h(2**-12), h(2**-12), 0], [h(2.25), h(2**-11), h(2**-11), 0], 0),
            f(2.25),
        )
        #    c = 2.25 (normalized exp=1) also shifts 2^-23 off the grid.
        self.assertEqual(
            hmma_v100_dot4_f32([h(2**-12), h(2**-12), 0, 0], [h(2**-11), h(2**-11), 0, 0], f(2.25)),
            f(2.25),
        )

        # 2. Alignment grid (n_eab=0) and truncation (no sticky bit):
        self.assertEqual(
            hmma_v100_dot4_f32([h(2**-12), h(2**-12), 0, 0], [h(2**-11), h(2**-11), 0, 0], f(1.0)),
            f(1.0 + 2.0 * u),
        )
        self.assertEqual(
            hmma_v100_dot4_f32([h(2**-12), h(2**-12), 0, 0], [h(2**-12), h(2**-12), 0, 0], f(1.0)),
            f(1.0),
        )
        self.assertEqual(
            hmma_v100_dot4_f32([h(-(2**-12)), 0, 0, 0], [h(2**-12), 0, 0, 0], f(1.0)),
            f(1.0),
        )

        # 3. FP32 final rounding is truncation (RZ), symmetric around zero:
        self.assertEqual(
            hmma_v100_dot4_f32([h(2**-11), 0, 0, 0], [h(2**-10), 0, 0, 0], f(2.0 - u)),
            f(2.0 + 2.0 * u),
        )
        self.assertEqual(
            hmma_v100_dot4_f32([h(-(2**-11)), 0, 0, 0], [h(2**-10), 0, 0, 0], f(-(2.0 - u))),
            f(-(2.0 + 2.0 * u)),
        )

        # 4. N_FMA = 4 block boundary: same block keeps 2 + 2u; split across 2 blocks truncates to 2.
        same_blk = hmma_v100_dot4_f32(
            [h(2**-11), 0, 0, h(2**-12)], [h(2**-11), 0, 0, h(2**-11)], f(2.0 - u)
        )
        self.assertEqual(same_blk, f(2.0 + 2.0 * u))
        blk0 = hmma_v100_dot4_f32([h(2**-11), 0, 0, 0], [h(2**-11), 0, 0, 0], f(2.0 - u))
        blk1 = hmma_v100_dot4_f32([h(2**-12), 0, 0, 0], [h(2**-11), 0, 0, 0], blk0)
        self.assertEqual(blk0, f(2.0))
        self.assertEqual(blk1, f(2.0))

        # 5. Cancellation and non-FTZ subnormals:
        self.assertEqual(
            hmma_v100_dot4_f32([h(-1.0), h(2**-12), 0, 0], [h(1.0), h(2**-11), 0, 0], f(1.0)),
            f(u),
        )
        self.assertEqual(
            hmma_v100_dot4_f32([h(-1.0), h(2**-12), 0, 0], [h(1.0), h(2**-12), 0, 0], f(1.0)),
            0,
        )
        self.assertEqual(hmma_v100_dot4_f32([0x0001, 0, 0, 0], [h(1.0), 0, 0, 0], 0), f(2**-24))
        self.assertEqual(hmma_v100_dot4_f32([0x0001, 0, 0, 0], [0x0001, 0, 0, 0], 0), f(2**-48))
        self.assertEqual(hmma_v100_dot4_f32([0, 0, 0, 0], [0, 0, 0, 0], 0x00000001), 0x00000001)

        # 6. FP16 output mode: RNE ties-to-even, overflow, subnormals, and min_exp_limit = -19:
        self.assertEqual(hmma_v100_dot4_f16([h(2**-5), 0, 0, 0], [h(2**-5), 0, 0, 0], h(1.0)), h(1.0 + 2**-10))
        self.assertEqual(hmma_v100_dot4_f16([h(2**-6), 0, 0, 0], [h(2**-5), 0, 0, 0], h(1.0)), h(1.0))
        self.assertEqual(
            hmma_v100_dot4_f16([h(1.5 * 2**-5), 0, 0, 0], [h(2**-5), 0, 0, 0], h(1.0)),
            h(1.0 + 2**-9),
        )
        self.assertEqual(
            hmma_v100_dot4_f16([h(-1.5 * 2**-5), 0, 0, 0], [h(2**-5), 0, 0, 0], h(-1.0)),
            h(-(1.0 + 2**-9)),
        )
        self.assertEqual(hmma_v100_dot4_f16([h(4.0), 0, 0, 0], [h(4.0), 0, 0, 0], h(65504.0)), 0x7C00)
        self.assertEqual(hmma_v100_dot4_f16([h(4.0), 0, 0, 0], [h(2.0), 0, 0, 0], h(65504.0)), h(65504.0))
        self.assertEqual(hmma_v100_dot4_f16([h(2**-9), 0, 0, 0], [h(2**-9), 0, 0, 0], 0), h(2**-18))
        #    min_exp_limit = -19 -> alignment grid floor is 2^(-19 - 23) = 2^-42:
        #    (A) E_max=-20 clamped to -19 drops 2^-43 -> 2^-20 + 2^-25 tie rounds to even (2^-20).
        self.assertEqual(
            hmma_v100_dot4_f16([h(2**-10), h(2**-12), h(2**-21), 0], [h(2**-10), h(2**-13), h(2**-22), 0], 0),
            h(2**-20),
        )
        #    (B) E_max=-19 keeps 2^-42 -> breaks tie upward to 2^-19 + 2^-24.
        self.assertEqual(
            hmma_v100_dot4_f16([h(2**-9), h(2**-12), h(2**-21), 0], [h(2**-10), h(2**-13), h(2**-21), 0], 0),
            h(2**-19 + 2**-24),
        )

        # 7. Exceptional values (NaN precedence, 0*Inf, +Inf + -Inf):
        self.assertEqual(hmma_v100_dot4_f32([0x7E00, 0, 0, 0], [h(1.0), 0, 0, 0], 0), 0x7FC00000)
        self.assertEqual(hmma_v100_dot4_f32([0x7C00, 0, 0, 0], [0, 0, 0, 0], 0), 0x7FC00000)
        self.assertEqual(hmma_v100_dot4_f32([0x7C00, 0xFC00, 0, 0], [h(1.0), h(1.0), 0, 0], 0), 0x7FC00000)
        self.assertEqual(hmma_v100_dot4_f32([0x7C00, 0, 0, 0], [h(2.0), 0, 0, 0], 0), 0x7F800000)
        self.assertEqual(hmma_v100_dot4_f32([0xFC00, 0, 0, 0], [h(1.0), 0, 0, 0], 0x7F800000), 0x7FC00000)
        self.assertEqual(hmma_v100_dot4_f16([0x7C00, 0, 0, 0], [0, 0, 0, 0], 0), 0x7E00)
        self.assertEqual(hmma_v100_dot4_f16([0xFC00, 0, 0, 0], [h(1.0), 0, 0, 0], 0), 0xFC00)

        # 8. End-to-end SM70 SASS verification via Sm70Emulator on HMMA.884.F32.F32.STEP0:
        #    Row 0 computes 1.5*1.5 + 2^-23 + 2^-23 -> 2.25 + 2^-22 (denormalized product),
        #    Row 1 computes 1.0*2.25 + 2^-23 + 2^-23 -> 2.25 (normalized product).
        in_a = bytearray(32 * 8)
        in_b = bytearray(32 * 8)
        for t in range(8):
            lid = (t & 3) + (t >> 2) * 16  # qp=0
            if t == 0:
                av = (h(1.5), h(2**-12), h(2**-12), 0)
                bv = (h(1.5), h(2**-11), h(2**-11), 0)
            elif t == 1:
                av = (h(1.0), h(2**-12), h(2**-12), 0)
                bv = (h(2.25), h(2**-11), h(2**-11), 0)
            else:
                av = (0, 0, 0, 0)
                bv = (0, 0, 0, 0)
            struct.pack_into("<4H", in_a, lid * 8, *av)
            struct.pack_into("<4H", in_b, lid * 8, *bv)

        va_a, va_b, va_out = 0x99_0000_0000, 0x99_0010_0000, 0x99_0020_0000
        gmem = GlobalMemory()
        gmem.map_region(va_a, bytes(in_a), readonly=True)
        gmem.map_region(va_b, bytes(in_b), readonly=True)
        gmem.map_region(va_out, 32 * 8)
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, va_a)
        cbuf.write_u64(0x168, va_b)
        cbuf.write_u64(0x170, va_out)

        prog = (
            codec.assemble(
                "S2R R0, SR_LANEID | wr=0 stall=4\n"
                "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
                "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2\n"
                "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2\n"
                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x170] | stall=2\n"
                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x174] | stall=2\n"
                "IMAD.WIDE.U32 R8, R0, 0x8, R2 | wait=1 stall=6\n"
                "IMAD.WIDE.U32 R10, R0, 0x8, R4 | stall=6\n"
                "IMAD.WIDE.U32 R16, R0, 0x8, R6 | stall=6\n"
                "LDG.E.64.SYS R12, [R8] | wr=0 stall=4\n"
                "LDG.E.64.SYS R14, [R10] | wr=1 stall=4\n",
                arch="SM70",
            )
            + _w(
                0x0236 | (7 << 12) | (20 << 16) | (12 << 24) | (14 << 32),
                0x54FF | (1 << 10) | _ctrl(6, wait=3),
            )
            + codec.assemble(
                "STG.E.64.SYS [R16], R20 | stall=4\n"
                "EXIT | stall=5\n",
                arch="SM70",
            )
        )
        Sm70Emulator(prog, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_cta(block=(32, 1, 1))
        # Lane 0 (t=0, m=0, n=0..1): d[0][0] = 1.5*1.5 + 2^-23 + 2^-23 -> 2.25 + 2^-22
        # Lane 1 (t=1, m=1, n=0..1): d[1][1] = 1.0*2.25 + 2^-23 + 2^-23 -> 2.25
        lane0_d0, _ = struct.unpack_from("<II", gmem.read_raw(va_out, 8), 0)
        _, lane1_d1 = struct.unpack_from("<II", gmem.read_raw(va_out + 8, 8), 0)
        self.assertEqual(lane0_d0, f(2.25 + 2.0 * u))
        self.assertEqual(lane1_d1, f(2.25))

    def test_hmma_884_mixed_precision_f32_f16_and_illegal_f16_f32(self) -> None:
        """Verify HMMA.884.F32.F16 decode + execution across all 4 layouts and 4 steps,
        and verify illegal SM70 HMMA.884.F16.F32 (d_f32=0, c_f32=1) raises DecodeError.
        """
        from emu_sm70 import _hmma_v100_dot4

        def _enc_hmma_raw(
            dst: int, ra: int, rb: int, rc: int, step: int,
            a_col: int, b_col: int, d_f32: int, c_f32: int,
        ) -> bytes:
            lo = 0x0236 | (7 << 12) | (dst << 16) | (ra << 24) | (rb << 32)
            hi = (
                rc
                | ((a_col & 1) << 9)
                | ((b_col & 1) << 10)
                | ((d_f32 & 1) << 12)
                | ((c_f32 & 1) << 14)
                | ((step & 3) << 15)
                | _ctrl(6)
            )
            return _w(lo, hi)

        # 1. Decode round-trip of all valid HMMA.884.F32.F16 STEP0..3 encodings (d_f32=1, c_f32=0)
        for step in range(4):
            raw = _enc_hmma_raw(12, 4, 6, 8, step, a_col=0, b_col=1, d_f32=1, c_f32=0)
            di = decode_word(int.from_bytes(raw, "little"), 0x60)
            self.assertEqual(di.op, "HMMA.884")
            self.assertEqual(di.dst, 12)
            self.assertEqual(di.imm_a, step)
            self.assertEqual(di.imm_b, 2)  # ROW.COL
            self.assertEqual(di.imm_c, 1)  # d_f32=1, c_f32=0

        # 2. Illegal SM70 HMMA.884.F16.F32 (d_f32=0, c_f32=1) and F16.F16 STEP2..3 -> DecodeError
        for step in range(4):
            bad_f16_f32 = _enc_hmma_raw(12, 4, 6, 8, step, a_col=0, b_col=1, d_f32=0, c_f32=1)
            with self.assertRaises(DecodeError):
                decode_word(int.from_bytes(bad_f16_f32, "little"), 0)
        for step in (2, 3):
            bad_f16_step = _enc_hmma_raw(12, 4, 6, 8, step, a_col=0, b_col=1, d_f32=0, c_f32=0)
            with self.assertRaises(DecodeError):
                decode_word(int.from_bytes(bad_f16_step, "little"), 0)

        # 3. Core _hmma_v100_dot4 decouples c (FP32) and d (FP16) cleanly for analytical models
        h = f32_to_u16
        f = f32_to_u32
        #    FP32 c = 1.0 + 2^-11 (exact FP16 midpoint), plus 2^-20 breaks tie upward -> 1.0 + 2^-10
        self.assertEqual(
            _hmma_v100_dot4([h(2**-10), 0, 0, 0], [h(2**-10), 0, 0, 0], f(1.0 + 2**-11), out_f16=True),
            h(1.0 + 2**-10),
        )
        #    HMMA.884.F32.F16 keeps full FP32 RZ output while accepting FP16 c
        self.assertEqual(
            hmma_v100_dot4_f32_f16([h(1.5), h(2**-12), h(2**-12), 0], [h(1.5), h(2**-11), h(2**-11), 0], h(0.0)),
            f(2.25 + 2.0 * (2.0**-23)),
        )

        # 4. End-to-end SM70 HMMA.884.F32.F16 across all 4 (A, B) layouts and non-symmetric FP16 C
        mat_a = [[0.25 * ((m * 3 + k + 1) % 7 - 3) for k in range(4)] for m in range(8)]
        mat_b = [[0.5 * ((k * 5 + n + 2) % 5 - 2) for n in range(8)] for k in range(4)]
        mat_c_h = [[f32_to_u16(10.0 * m + n + 0.25) for n in range(8)] for m in range(8)]

        for a_col in (0, 1):
            for b_col in (0, 1):
                in_a = bytearray(32 * 8)
                in_b = bytearray(32 * 8)
                in_c = bytearray(32 * 16)  # 4x .f16x2 regs per thread (PTX ISA Fig. 53)
                for qp in range(4):
                    for t in range(8):
                        lid = qp * 4 + (t & 3) + (t >> 2) * 16
                        if not a_col:
                            av = [mat_a[t][k] for k in range(4)]
                        else:
                            m0, k = (t >> 2) * 4, t & 3
                            av = [mat_a[m0 + v][k] for v in range(4)]
                        if b_col:
                            bv = [mat_b[k][t] for k in range(4)]
                        else:
                            n0, k = (t >> 2) * 4, t & 3
                            bv = [mat_b[k][n0 + v] for v in range(4)]
                        struct.pack_into("<4H", in_a, lid * 8, *(f32_to_u16(v) for v in av))
                        struct.pack_into("<4H", in_b, lid * 8, *(f32_to_u16(v) for v in bv))
                        struct.pack_into("<8H", in_c, lid * 16, *mat_c_h[t])

                va_a, va_b, va_c, va_out = 0x9A_0000_0000, 0x9A_0010_0000, 0x9A_0020_0000, 0x9A_0030_0000
                gmem = GlobalMemory()
                gmem.map_region(va_a, bytes(in_a), readonly=True)
                gmem.map_region(va_b, bytes(in_b), readonly=True)
                gmem.map_region(va_c, bytes(in_c), readonly=True)
                gmem.map_region(va_out, 32 * 32)
                cbuf = ConstantMemory()
                cbuf.write_u64(0x160, va_a)
                cbuf.write_u64(0x168, va_b)
                cbuf.write_u64(0x170, va_c)
                cbuf.write_u64(0x178, va_out)

                prog = (
                    codec.assemble(
                        "S2R R0, SR_LANEID | wr=0 stall=4\n"
                        "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
                        "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
                        "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2\n"
                        "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2\n"
                        "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x170] | stall=2\n"
                        "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x174] | stall=2\n"
                        "IMAD.MOV.U32 R26, RZ, RZ, c[0x0][0x178] | stall=2\n"
                        "IMAD.MOV.U32 R27, RZ, RZ, c[0x0][0x17c] | stall=2\n"
                        "IMAD.WIDE.U32 R8, R0, 0x8, R2 | wait=1 stall=6\n"
                        "IMAD.WIDE.U32 R10, R0, 0x8, R4 | stall=6\n"
                        "IMAD.WIDE.U32 R28, R0, 0x10, R6 | stall=6\n"
                        "IMAD.WIDE.U32 R30, R0, 0x20, R26 | stall=6\n"
                        "LDG.E.64.SYS R12, [R8] | wr=0 stall=4\n"
                        "LDG.E.64.SYS R14, [R10] | wr=1 stall=4\n"
                        "LDG.E.128.SYS R16, [R28] | wr=2 stall=4\n"
                        "NOP | wait=7 stall=1\n",
                        arch="SM70",
                    )
                    # STEP0 & STEP1 share C cols 0..3 in R16:R17; STEP2 & STEP3 share cols 4..7 in R18:R19
                    + _enc_hmma_raw(20, 12, 14, 16, 0, a_col, b_col, d_f32=1, c_f32=0)
                    + _enc_hmma_raw(22, 12, 14, 16, 1, a_col, b_col, d_f32=1, c_f32=0)
                    + _enc_hmma_raw(16, 12, 14, 18, 2, a_col, b_col, d_f32=1, c_f32=0)
                    + _enc_hmma_raw(18, 12, 14, 18, 3, a_col, b_col, d_f32=1, c_f32=0)
                    + codec.assemble(
                        "STG.E.128.SYS [R30+0x0], R20 | stall=4\n"
                        "STG.E.128.SYS [R30+0x10], R16 | stall=4\n"
                        "EXIT | stall=5\n",
                        arch="SM70",
                    )
                )
                Sm70Emulator(prog, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_cta(block=(32, 1, 1))
                raw_out = gmem.read_raw(va_out, 32 * 32)
                for t in range(8):
                    lid = (t & 3) + (t >> 2) * 16  # qp=0
                    for step in range(4):
                        g0, g1 = struct.unpack_from("<II", raw_out, lid * 32 + step * 8)
                        m = (t & 1) + ((step & 1) * 2) + ((t >> 2) * 4)
                        n0 = (t & 2) + ((step >> 1) * 4)
                        a_row = [f32_to_u16(mat_a[m][k]) for k in range(4)]
                        b_c0 = [f32_to_u16(mat_b[k][n0]) for k in range(4)]
                        b_c1 = [f32_to_u16(mat_b[k][n0 + 1]) for k in range(4)]
                        self.assertEqual(g0, hmma_v100_dot4_f32_f16(a_row, b_c0, mat_c_h[m][n0]))
                        self.assertEqual(g1, hmma_v100_dot4_f32_f16(a_row, b_c1, mat_c_h[m][n0 + 1]))

    def test_hmma_884_two_subnormal_alignment_and_signed_zero_hook(self) -> None:
        """Verify two-subnormal-product dynamic-range alignment (out_f16=False & True)
        and the preserve_neg_zero hook in _hmma_v100_dot4.
        """
        from emu_sm70 import _hmma_v100_dot4

        h = f32_to_u16
        f = f32_to_u32

        # 1. Two-subnormal products with out_f16=False (FP32 output):
        #    Unnormalized subnormal multiplier wire (exp_a=-14, exp_b=-14 -> prod_exp=-28):
        #    (a) 2^-15 * 2^-15 (2^-30) + 2^-24 * 2^-24 (2^-48) both sit on exp=-28 grid -> exact sum!
        self.assertEqual(
            hmma_v100_dot4_f32([0x0200, 0x0001, 0, 0], [0x0200, 0x0001, 0, 0], 0),
            f(2**-30 + 2**-48),
        )
        #    (b) 2^-24 * 2^-24 (exp=-28, sig=8) + c = 2^-47*(1 + 2^-20) (exp=-47):
        #        max_exp=-28 shifts c right by 19 bits, truncating c's 2^-20 tail -> 1.5 * 2^-47.
        self.assertEqual(
            hmma_v100_dot4_f32([0x0001, 0, 0, 0], [0x0001, 0, 0, 0], f(2**-47 * (1.0 + 2**-20))),
            f(1.5 * 2**-47),
        )
        #    (c) 2^-24 * 2^-24 + c = 2^-149 (FP32 min subnormal, shift=98 >= 32 -> truncated to 0)
        self.assertEqual(
            hmma_v100_dot4_f32([0x0001, 0, 0, 0], [0x0001, 0, 0, 0], 0x00000001),
            f(2**-48),
        )

        # 2. Two-subnormal products with out_f16=True (FP16 output, min_exp_limit=-19 -> 2^-42 grid):
        #    (a) 2^-20 * 2^-20 = 2^-40 survives on the 2^-42 grid and breaks a 2^-20 + 2^-25 tie upward!
        self.assertEqual(
            hmma_v100_dot4_f16([h(2**-10), h(2**-12), 0x0010, 0], [h(2**-10), h(2**-13), 0x0010, 0], 0),
            h(2**-20 + 2**-24),
        )
        #    (b) 2^-22 * 2^-21 = 2^-43 falls below the 2^-42 grid -> truncated; tie rounds to even 2^-20.
        self.assertEqual(
            hmma_v100_dot4_f16([h(2**-10), h(2**-12), 0x0004, 0], [h(2**-10), h(2**-13), 0x0008, 0], 0),
            h(2**-20),
        )
        #    (c) 2^-15 * 2^-15 (2^-30) + c = 2^-24 (FP16 min subnormal) -> 2^-24
        self.assertEqual(
            hmma_v100_dot4_f16([0x0200, 0, 0, 0], [0x0200, 0, 0, 0], 0x0001),
            0x0001,
        )

        # 3. Signed-zero hook (preserve_neg_zero=False default vs True):
        neg0_h = [0x8000, 0x8000, 0x8000, 0x8000]
        pos0_h = [0x0000, 0x0000, 0x0000, 0x0000]
        #    All 5 summands -0.0:
        self.assertEqual(_hmma_v100_dot4(neg0_h, pos0_h, 0x80000000, out_f16=False, preserve_neg_zero=False), 0)
        self.assertEqual(_hmma_v100_dot4(neg0_h, pos0_h, 0x80000000, out_f16=False, preserve_neg_zero=True), 0x80000000)
        self.assertEqual(_hmma_v100_dot4(neg0_h, pos0_h, 0x80000000, out_f16=True, preserve_neg_zero=False), 0)
        self.assertEqual(_hmma_v100_dot4(neg0_h, pos0_h, 0x80000000, out_f16=True, preserve_neg_zero=True), 0x8000)
        #    One +0.0 summand breaks all-neg-zero -> +0.0 under both modes:
        self.assertEqual(_hmma_v100_dot4(pos0_h, pos0_h, 0x80000000, out_f16=False, preserve_neg_zero=True), 0)
        #    Exact cancellation (-1)*1 + 1 -> +0.0 under both modes:
        self.assertEqual(_hmma_v100_dot4([h(-1.0), 0, 0, 0], [h(1.0), 0, 0, 0], f(1.0), out_f16=False, preserve_neg_zero=True), 0)
        #    Negative underflow to zero in FP16 (-2^-15 * 2^-15 = -2^-30 -> q=0):
        self.assertEqual(_hmma_v100_dot4([0x8200, 0, 0, 0], [0x0200, 0, 0, 0], 0, out_f16=True, preserve_neg_zero=False), 0)
        self.assertEqual(_hmma_v100_dot4([0x8200, 0, 0, 0], [0x0200, 0, 0, 0], 0, out_f16=True, preserve_neg_zero=True), 0x8000)

        # 4. Live Tesla V100-SXM2-16GB silicon regression vectors for HMMA.884.F32.F16 with
        #    subnormal FP16 c: V100 keeps subnormal FP16 c denormalized at exp=-14 (sig=fc<<13),
        #    increasing alignment shift on smaller products instead of normalizing c to -15..-24.
        v100_f32_f16_subnormal_c = [
            ([0x0CB6, 0x1433, 0x158E, 0x8C85], [0x84CE, 0x8B77, 0x0728, 0x09CC], 0x831B, 0xB84766CA),
            ([0x8F49, 0x8B6B, 0x09E5, 0x8DEF], [0x152D, 0x9A92, 0x8A52, 0x03A8], 0x0261, 0x3818B594),
            ([0x1B33, 0x08CE, 0x8D85, 0x072C], [0x071E, 0x9379, 0x0C01, 0x8FA8], 0x802E, 0xB6305040),
            ([0x06D6, 0x098A, 0x835D, 0x831F], [0x1327, 0x0D30, 0x9574, 0x870F], 0x01E4, 0x37F3D434),
            ([0x9BC5, 0x9265, 0x91C7, 0x0B19], [0x0F2F, 0x971F, 0x1AB2, 0x096B], 0x0210, 0x37F26400),
        ]
        for a_vec, b_vec, c_h, v100_bits in v100_f32_f16_subnormal_c:
            self.assertEqual(hmma_v100_dot4_f32_f16(a_vec, b_vec, c_h), v100_bits)

    def test_true_single_rounded_fma_dfma_ffma_and_hfma2(self) -> None:
        """Verify true single-rounded IEEE-754 FMA for DFMA, FFMA, and HFMA2
        (double-rounding traps, catastrophic cancellation, sticky bits, signed zeros, NaN/Inf, .SAT).
        """
        from emu_sm70 import _f16_fma_u16, _f32_fma_u32, _f64_fma_u64, _ieee_fma_bits

        def d2u(x: float) -> int:
            return struct.unpack("<Q", struct.pack("<d", x))[0]

        def u2d(u: int) -> float:
            return struct.unpack("<d", struct.pack("<Q", u))[0]

        # 1. Direct helper checks (testing BOTH _f64_fma_u64 and pure-integer _ieee_fma_bits fallback!)
        dfma_cases = [
            # Catastrophic cancellation: (1 + 2^-52)*(1 - 2^-52) - 1 = -2^-104 (unfused gives 0.0!)
            (d2u(1.0 + 2**-52), d2u(1.0 - 2**-52), d2u(-1.0), d2u(-(2**-104))),
            # 1 + 2^-53 / low-bit preservation: (1 + 2^-27)^2 - 1 = 2^-26 + 2^-54 (unfused drops 2^-54!)
            (d2u(1.0 + 2**-27), d2u(1.0 + 2**-27), d2u(-1.0), d2u(2**-26 + 2**-54)),
            # Exact double-rounding edge: (1 + 2^-52)^2 - (1 + 2^-51) = +2^-104 (unfused gives 0.0!)
            (d2u(1.0 + 2**-52), d2u(1.0 + 2**-52), d2u(-(1.0 + 2**-51)), d2u(2**-104)),
            # Intermediate FP64 overflow cancelled by c: 1e308 * 2.0 - 1e308 = 1e308
            (d2u(1e308), d2u(2.0), d2u(-1e308), d2u(1e308)),
            # Signed zeros & exact cancellation
            (0x8000000000000000, d2u(1.0), 0x8000000000000000, 0x8000000000000000),
            (0x8000000000000000, d2u(1.0), 0x0000000000000000, 0x0000000000000000),
            (d2u(-1.0), d2u(1.0), d2u(1.0), 0x0000000000000000),
            # NaN / Inf edge cases
            (0x0000000000000000, 0x7FF0000000000000, d2u(1.0), 0x7FF8000000000000),
            (0x7FF0000000000000, d2u(1.0), 0xFFF0000000000000, 0x7FF8000000000000),
        ]
        for a_u, b_u, c_u, exp_u in dfma_cases:
            self.assertEqual(_f64_fma_u64(a_u, b_u, c_u), exp_u)
            self.assertEqual(
                _ieee_fma_bits(
                    a_u, b_u, c_u,
                    exp_bits=11, frac_bits=52, bias=1023, canonical_nan=0x7FF8000000000000,
                ),
                exp_u,
            )

        # 2. FFMA double-rounding trap: FP64 (a*b + c) rounded to FP32 gives 0x3F800002 (+1 ULP wrong!),
        #    while true single-rounded FP32 FMA gives 0x3F800001!
        ff_a = f32_to_u32((2.0**-12) * (1.0 + 2.0**-15))
        ff_b = f32_to_u32((2.0**-12) * (1.0 - 2.0**-15))
        ff_c = 0x3F800001  # 1.0 + 2^-23 (odd significand)
        self.assertEqual(f32_to_u32(u32_to_f32(ff_a) * u32_to_f32(ff_b) + u32_to_f32(ff_c)), 0x3F800002)
        self.assertEqual(_f32_fma_u32(ff_a, ff_b, ff_c), 0x3F800001)
        #    Catastrophic cancellation & intermediate FP32 overflow cancelled by c:
        self.assertEqual(
            _f32_fma_u32(f32_to_u32(1.0 + 2**-23), f32_to_u32(1.0 - 2**-23), f32_to_u32(-1.0)),
            f32_to_u32(-(2.0**-46)),
        )
        self.assertEqual(
            _f32_fma_u32(f32_to_u32(3.0e38), f32_to_u32(2.0), f32_to_u32(-3.0e38)),
            f32_to_u32(3.0e38),
        )
        #    Negative underflow to -0.0:
        self.assertEqual(_f32_fma_u32(f32_to_u32(-(2.0**-100)), f32_to_u32(2.0**-100), 0), 0x80000000)

        # 3. HFMA2 sticky-bit preservation on extreme subnormal product 2^-24 * 2^-24 + c,
        #    exact FP16 midpoint tie-breaking via subnormal c=+-2^-24, cancellation, and overflow rescue:
        self.assertEqual(_f16_fma_u16(0x0001, 0x0001, 0x7BFF), 0x7BFF)  # 2^-48 + 65504 -> 65504
        self.assertEqual(_f16_fma_u16(0x0001, 0x0001, 0x8000), 0x0000)  # +2^-48 + (-0.0) -> +0.0
        self.assertEqual(_f16_fma_u16(0x8001, 0x0001, 0x0000), 0x8000)  # -2^-48 + (+0.0) -> -0.0
        #    112.0 * 439.0 = 49168.0 (exact midpoint between 0x7A00=49152 even & 0x7A01=49184 odd):
        self.assertEqual(_f16_fma_u16(f32_to_u16(112.0), f32_to_u16(439.0), 0x0000), 0x7A00)
        self.assertEqual(_f16_fma_u16(f32_to_u16(112.0), f32_to_u16(439.0), 0x0001), 0x7A01)
        #    256.25 * 192.0 = 49200.0 (exact midpoint between 0x7A01=49184 odd & 0x7A02=49216 even):
        self.assertEqual(_f16_fma_u16(0x5C01, 0x5A00, 0x0000), 0x7A02)
        self.assertEqual(_f16_fma_u16(0x5C01, 0x5A00, 0x8001), 0x7A01)
        #    Catastrophic cancellation & overflow rescue:
        #    (1 + 2^-10)*(1 - 2^-11) - 1 = 2^-11 - 2^-21 = 2^-12 * (1 + 1022/1024) = 0x0FFE
        self.assertEqual(_f16_fma_u16(0x3C01, 0x3BFF, f32_to_u16(-1.0)), 0x0FFE)
        self.assertEqual(_f16_fma_u16(0x7BFF, f32_to_u16(2.0), 0xFBFF), 0x7BFF)

        # 4. End-to-end SM70 SASS execution for DFMA, FFMA (+ .SAT), and HFMA2 (+ .SAT)
        out_va = 0x9B_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(out_va, 64, name="fma_out")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, out_va)
        cbuf.write_u64(0x168, d2u(1.0 + 2**-52))
        cbuf.write_u64(0x170, d2u(1.0 - 2**-52))
        cbuf.write_u64(0x178, d2u(-1.0))
        cbuf.write_u32(0x180, ff_a)
        cbuf.write_u32(0x184, ff_b)
        cbuf.write_u32(0x188, ff_c)
        cbuf.write_u32(0x18C, 0x80000000)  # -0.0f
        # Packed HFMA2 lanes: lo = 112.0 * 439.0 + 2^-24 -> 0x7A01; hi = (-2^-24)*(2^-24) + (+0.0) -> 0x8000
        cbuf.write_u32(0x190, f32_to_u16(112.0) | (0x8001 << 16))
        cbuf.write_u32(0x194, f32_to_u16(439.0) | (0x0001 << 16))
        cbuf.write_u32(0x198, 0x0001 | (0x0000 << 16))
        # Packed HFMA2.SAT lanes: lo = 0x7E00 (NaN -> +0.0); hi = 2^-24 * 1.0 + (-0.0) -> 0x0001 (subnormal preserved)
        cbuf.write_u32(0x19C, 0x7E00 | (0x0001 << 16))
        cbuf.write_u32(0x1A0, 0x3C00 | (0x3C00 << 16))
        cbuf.write_u32(0x1A4, 0x0000 | (0x8000 << 16))

        # FFMA.SAT R15, R12 (-0.0), R12 (-0.0? use R13=1.0 -> -0.0 * 1.0 + (-0.0) = -0.0 -> SAT -> +0.0)
        ffma_sat_neg0 = _w(0x0223 | (7 << 12) | (15 << 16) | (12 << 24) | (13 << 32), 12 | (1 << 13) | _ctrl(4))
        # HFMA2.SAT R23, R20, R21, R22 (op=0x231, bit 77 = hi bit 13 = .SAT)
        hfma2_sat = _w(0x0231 | (7 << 12) | (23 << 16) | (20 << 24) | (21 << 32), 22 | (1 << 13) | _ctrl(4))

        prog = (
            codec.assemble(
                "IMAD.MOV.U32 R0, RZ, RZ, c[0x0][0x160] | stall=2\n"
                "IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x164] | stall=2\n"
                "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x168] | stall=2\n"
                "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x16c] | stall=2\n"
                "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x170] | stall=2\n"
                "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x174] | stall=2\n"
                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x178] | stall=2\n"
                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x17c] | stall=2\n"
                "DFMA R8, R2, R4, R6 | stall=9\n"
                "IMAD.MOV.U32 R10, RZ, RZ, c[0x0][0x180] | stall=2\n"
                "IMAD.MOV.U32 R11, RZ, RZ, c[0x0][0x184] | stall=2\n"
                "IMAD.MOV.U32 R14, RZ, RZ, c[0x0][0x188] | stall=2\n"
                "FFMA R14, R10, R11, R14 | stall=4\n"
                "IMAD.MOV.U32 R12, RZ, RZ, c[0x0][0x18c] | stall=2\n"
                "IMAD.MOV.U32 R13, RZ, RZ, 0x3f800000 | stall=2\n"
                "IMAD.MOV.U32 R16, RZ, RZ, c[0x0][0x190] | stall=2\n"
                "IMAD.MOV.U32 R17, RZ, RZ, c[0x0][0x194] | stall=2\n"
                "IMAD.MOV.U32 R18, RZ, RZ, c[0x0][0x198] | stall=2\n"
                "HFMA2 R19, R16, R17, R18 | stall=4\n"
                "IMAD.MOV.U32 R20, RZ, RZ, c[0x0][0x19c] | stall=2\n"
                "IMAD.MOV.U32 R21, RZ, RZ, c[0x0][0x1a0] | stall=2\n"
                "IMAD.MOV.U32 R22, RZ, RZ, c[0x0][0x1a4] | stall=2\n",
                arch="SM70",
            )
            + ffma_sat_neg0
            + hfma2_sat
            + codec.assemble(
                "STG.E.64.SYS [R0+0x0], R8 | stall=4\n"
                "STG.E.SYS [R0+0x8], R14 | stall=4\n"
                "STG.E.SYS [R0+0xc], R15 | stall=4\n"
                "STG.E.SYS [R0+0x10], R19 | stall=4\n"
                "STG.E.SYS [R0+0x14], R23 | stall=4\n"
                "EXIT | stall=5\n",
                arch="SM70",
            )
        )
        Sm70Emulator(prog, gmem=gmem, cbuf=cbuf, check_scoreboard=True).run_cta(block=(1, 1, 1))
        dfma_u64, ffma_u32, ffma_sat_u32, hfma2_u32, hfma2_sat_u32 = struct.unpack(
            "<QIIII", gmem.read_raw(out_va, 24)
        )
        self.assertEqual(dfma_u64, d2u(-(2**-104)))
        self.assertEqual(u2d(dfma_u64), -(2**-104))
        self.assertEqual(ffma_u32, 0x3F800001)
        self.assertEqual(ffma_sat_u32, 0x00000000)  # SAT(-0.0) -> +0.0
        self.assertEqual(hfma2_u32, 0x7A01 | (0x8000 << 16))
        self.assertEqual(hfma2_sat_u32, 0x0000 | (0x0001 << 16))


if __name__ == "__main__":
    unittest.main()
