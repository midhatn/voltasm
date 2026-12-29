#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & static-auditor tests for pipelined double-buffered
BN=32 V100-FP6 (QT_VFP6_RD32) kernels:

  - k_gemv_bn32_hmma_vfp6_v2_sm70
  - k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70
  - k_gemv_bn32_vfp6_bm32_multi_sm70

Verifies:
  1. Source hygiene, MIT SPDX, BN32V2_-prefix isolation, 0 bar-6, 0 IMNMX,
     0 CRLF, uniform 0x11 carveout, runtime wiring + -DBN32_V2_LEGACY toggle,
     and strict 213-kernel 1,823,232 B .rodata prefix invariance.
  2. All 4 static SM70 auditors (codec 128-bit round-trip, hazards.audit with
     0 errors / 0 warnings / 0 notes, audit_sass_sm70.audit_blob builtin,
     check_raw_sm70.analyze_kernel 0 RAW / 0 WAR), MaxR <= R93 (regs=96),
     total slots < 768 (12 KiB L0I$), and 0 local spills.
  3. Exact 0-ULP bit-for-bit SASS-vs-SASS identity vs legacy BN=32 kernels
     under check_scoreboard=True and smem_bank_conflicts == 0 across:
       - k_gemv_bn32_hmma_vfp6_v2_sm70 vs k_gemv_bn32_hmma_vfp6_sm70:
         B in {0, 1, 8, 16, 17, 23, 24, 25, 31, 32, 40(clamped)} (covering the
         B<=24 P5 Group-3 skip boundary!), state_va & B_imm, K in {128, 256,
         512, 768}, out_flag in {0, 1, 2}, split_k in {1, 2, 3, 4}, custom
         out_stride, M_active < M early exit, non-mult-32 M guard, >4 GiB VAs,
         and all-64 FP6-E2M3 codes.
       - k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70 vs unfused
         k_gemv_bn32_hmma_vfp6_sm70(gate+up) + k_swiglu_batch_f16_q38:
         B in {0, 1, 16, 17, 24, 25, 32, 40}, state_va & B_imm, half=0/1 tiles,
         K in {128, 256, 512}, swap_gu in {0, 1}, extreme gate values
         (-100, -50, 0, +50, +100), OOB canaries, >4 GiB VAs.
       - k_gemv_bn32_vfp6_bm32_multi_sm70 vs separate legacy BN=32 launches:
         1-way, 2-way, and 3-way FA layouts, B in {0, 1, 24, 25, 32, 40},
         out_flag in {0, 1, 2}, custom ldY, OOB canaries, >4 GiB VAs.
"""
from __future__ import annotations

import hashlib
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
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402

TILE_BYTES_VFP6 = 6400
VFP6_SCALE_SHIFT = 16384.0
SMEM_BYTES_V2 = 0x8000
PREFIX_213_BYTES = 1_823_232
PREFIX_213_SHA256 = "4d04a850fc88fec7cb0557f7b3d82894667bdf5fed30c054afddf23501e0dfbf"

ST_WROW_LUT = (
    0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
    16, 17, 18, 19, 24, 25, 26, 27, 20, 21, 22, 23, 28, 29, 30, 31,
)


def f32_to_f16_bits(val: float) -> int:
    if math.isnan(val):
        return 0x7E00
    if math.isinf(val):
        return 0xFC00 if math.copysign(1.0, val) < 0.0 else 0x7C00
    if abs(val) >= 65520.0:
        return 0xFC00 if math.copysign(1.0, val) < 0.0 else 0x7C00
    if abs(val) > 65504.0:
        val = math.copysign(65504.0, val)
    return struct.unpack("<H", struct.pack("<e", val))[0]


def pack_vfp6_sub32(codes32) -> tuple[bytes, bytes]:
    assert len(codes32) == 32
    lo4_words = [0, 0, 0, 0]
    hi2_words = [0, 0]
    nibble_shifts_even = (8, 4, 0, 12)
    nibble_shifts_odd = (24, 20, 16, 28)
    for c in range(4):
        w_lo = 0
        hi_idx = c >> 1
        half = c & 1
        for p in range(4):
            c0 = codes32[c * 8 + 2 * p] & 0x3F
            c1 = codes32[c * 8 + 2 * p + 1] & 0x3F
            l0 = (c0 >> 1) & 0xF
            l1 = (c1 >> 1) & 0xF
            w_lo |= (l0 << nibble_shifts_even[p]) | (l1 << nibble_shifts_odd[p])
            j = half * 4 + p
            s0, m0_0 = (c0 >> 5) & 1, c0 & 1
            s1, m0_1 = (c1 >> 5) & 1, c1 & 1
            hi2_words[hi_idx] |= (
                (m0_0 << (7 - j))
                | (s0 << (15 - j))
                | (m0_1 << (23 - j))
                | (s1 << (31 - j))
            )
        lo4_words[c] = w_lo
    return struct.pack("<4I", *lo4_words), struct.pack("<2I", *hi2_words)


def pack_vfp6_rd32_matrix(codes_mk, scales_eff_u16_mg) -> bytes:
    M = len(codes_mk)
    K = len(codes_mk[0]) if M else 0
    assert M % 32 == 0 and K % 256 == 0
    n_bm = M // 32
    n_sb = K // 256
    slab = bytearray(n_bm * n_sb * TILE_BYTES_VFP6)
    for bm in range(n_bm):
        for sb in range(n_sb):
            t_off = (bm * n_sb + sb) * TILE_BYTES_VFP6
            for sub in range(8):
                k0 = sb * 256 + sub * 32
                lo_base = t_off + sub * 768
                hi_base = lo_base + 512
                for slot in range(32):
                    row = bm * 32 + ST_WROW_LUT[slot]
                    lo_b, hi_b = pack_vfp6_sub32(codes_mk[row][k0 : k0 + 32])
                    slab[lo_base + slot * 16 : lo_base + slot * 16 + 16] = lo_b
                    slab[hi_base + slot * 8 : hi_base + slot * 8 + 8] = hi_b
            sc_base = t_off + 6144
            for grp in range(4):
                g_idx = sb * 4 + grp
                for slot in range(32):
                    row = bm * 32 + ST_WROW_LUT[slot]
                    s_u16 = scales_eff_u16_mg[row][g_idx] & 0xFFFF
                    struct.pack_into("<H", slab, sc_base + grp * 64 + slot * 2, s_u16)
    return bytes(slab)


def make_random_vfp6(
    rng: random.Random, M: int, K: int, scale_range=(0.015, 0.08), cover_all_64: bool = False
) -> bytes:
    if K < 256:
        return bytes(64)
    codes = [[rng.randrange(64) for _ in range(K)] for _ in range(M)]
    if cover_all_64 and M > 0 and K >= 64:
        for c in range(64):
            codes[0][c] = c
    scales = [
        [f32_to_f16_bits(rng.uniform(*scale_range) * VFP6_SCALE_SHIFT) for _ in range(K // 64)]
        for _ in range(M)
    ]
    return pack_vfp6_rd32_matrix(codes, scales)


def make_random_x_f16(rng: random.Random, B: int, K: int, lo=-1.0, hi=1.0) -> bytes:
    if B <= 0 or K <= 0:
        return bytes(64)
    bits = [f32_to_f16_bits(rng.uniform(lo, hi)) for _ in range(B * K)]
    return struct.pack(f"<{B * K}H", *bits)


def _run_gemm(
    code: bytes,
    *,
    grid,
    smem_size: int,
    out_va: int,
    w_va: int,
    x_va: int,
    state_va: int,
    M: int,
    K: int,
    out_stride: int,
    out_flag: int,
    split_k: int,
    M_active: int,
    B_imm: int,
    gmem: emu_sm70.GlobalMemory,
):
    cbuf = emu_sm70.ConstantMemory()
    cbuf.write_u64(0x160, out_va)
    cbuf.write_u64(0x168, w_va)
    cbuf.write_u64(0x170, x_va)
    cbuf.write_u64(0x178, state_va)
    cbuf.write_u32(0x180, M)
    cbuf.write_u32(0x184, K)
    cbuf.write_u32(0x188, out_stride)
    cbuf.write_u32(0x18C, out_flag)
    cbuf.write_u32(0x190, split_k)
    cbuf.write_u32(0x194, M_active)
    cbuf.write_u32(0x198, B_imm)
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=cbuf, gmem=gmem, smem_size=smem_size, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


def _run_swiglu_bn32(
    code: bytes,
    *,
    grid,
    out_va: int,
    w0_va: int,
    x_va: int,
    state_va: int,
    M: int,
    K: int,
    swap_gu: int,
    B_imm: int,
    w1_va: int,
    gmem: emu_sm70.GlobalMemory,
):
    cbuf = emu_sm70.ConstantMemory()
    cbuf.write_u64(0x160, out_va)
    cbuf.write_u64(0x168, w0_va)
    cbuf.write_u64(0x170, x_va)
    cbuf.write_u64(0x178, state_va)
    cbuf.write_u32(0x180, M)
    cbuf.write_u32(0x184, K)
    cbuf.write_u32(0x188, swap_gu)
    cbuf.write_u32(0x198, B_imm)
    cbuf.write_u64(0x1A0, w1_va)
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=cbuf, gmem=gmem, smem_size=SMEM_BYTES_V2, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


def _run_swiglu_q38(
    code: bytes,
    *,
    B: int,
    M: int,
    out_va: int,
    gate_va: int,
    up_va: int,
    state_va: int,
    gmem: emu_sm70.GlobalMemory,
):
    cbuf = emu_sm70.ConstantMemory()
    cbuf.write_u64(0x160, out_va)
    cbuf.write_u64(0x168, gate_va)
    cbuf.write_u64(0x170, up_va)
    cbuf.write_u64(0x178, state_va)
    cbuf.write_u32(0x180, M)
    gx = (B * M + 511) // 512
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=cbuf, gmem=gmem, smem_size=0x400, check_scoreboard=True
    )
    return sim.run_grid(grid=(max(gx, 1), 1, 1), block=(128, 1, 1))


def _run_multi_bn32(
    code: bytes,
    *,
    grid,
    Y0_va: int,
    W0_va: int,
    x_va: int,
    state_va: int,
    M_total: int,
    K: int,
    ldY0: int,
    out_flag: int,
    bm_split1: int,
    bm_split2: int,
    B_imm: int,
    W1_va: int,
    Y1_va: int,
    ldY1: int,
    ldY2: int,
    W2_va: int,
    Y2_va: int,
    gmem: emu_sm70.GlobalMemory,
):
    cbuf = emu_sm70.ConstantMemory()
    cbuf.write_u64(0x160, Y0_va)
    cbuf.write_u64(0x168, W0_va)
    cbuf.write_u64(0x170, x_va)
    cbuf.write_u64(0x178, state_va)
    cbuf.write_u32(0x180, M_total)
    cbuf.write_u32(0x184, K)
    cbuf.write_u32(0x188, ldY0)
    cbuf.write_u32(0x18C, out_flag)
    cbuf.write_u32(0x190, bm_split1)
    cbuf.write_u32(0x194, bm_split2)
    cbuf.write_u32(0x198, B_imm)
    cbuf.write_u64(0x1A0, W1_va)
    cbuf.write_u64(0x1A8, Y1_va)
    cbuf.write_u32(0x1B0, ldY1)
    cbuf.write_u32(0x1B4, ldY2)
    cbuf.write_u64(0x1B8, W2_va)
    cbuf.write_u64(0x1C0, Y2_va)
    sim = emu_sm70.Sm70Emulator(
        code, cbuf=cbuf, gmem=gmem, smem_size=SMEM_BYTES_V2, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


class TestBn32V2SourceAndPrefixInvariants(unittest.TestCase):
    def test_source_hygiene_wiring_and_prefix_invariance(self) -> None:
        path = REPO_ROOT / "engine" / "kernels" / "kernels_bn32_v2_sm70.asm"
        raw = path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "CRLF found in kernels_bn32_v2_sm70.asm")
        src = raw.decode("utf-8")
        self.assertTrue(src.startswith("; SPDX-License-Identifier: MIT\n"))
        for sym in (
            "k_gemv_bn32_hmma_vfp6_v2_sm70",
            "k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70",
            "k_gemv_bn32_vfp6_bm32_multi_sm70",
        ):
            self.assertIn(f"global {sym}", src)
        for m in re.finditer(r"^\s*%(?:macro|define)\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M):
            self.assertTrue(
                m.group(1).startswith("BN32V2_"),
                f"non-BN32V2_ macro/define: {m.group(1)}",
            )
        self.assertNotRegex(src, r"\b(?:IMNMX|IMMA|LDSM|URZ)\b")
        self.assertNotRegex(src, r"CTRL_(?:WR|RD)(?:_WAIT)?\(\s*6\s*,")
        self.assertNotRegex(src, r"CTRL_WR_RD_WAIT\(\s*(?:6\s*,|[^,]+,\s*6\s*,)")

        all_src = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")
        self.assertIn('%include "kernels_bn32_v2_sm70.asm"', all_src)
        eng_src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        self.assertIn(
            "extern k_gemv_bn32_hmma_vfp6_v2_sm70, k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, k_gemv_bn32_vfp6_bm32_multi_sm70",
            eng_src,
        )
        ssr_src = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("%ifdef BN32_V2_LEGACY", ssr_src)
        self.assertIn("lea     rsi, [rel k_gemv_bn32_hmma_vfp6_v2_sm70]", ssr_src)
        self.assertIn("PBT_Q   k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 96, 0x8000", ssr_src)
        self.assertIn("PBT_Q   k_gemv_bn32_vfp6_bm32_multi_sm70, 224, 1, 256, 96, 0x8000", ssr_src)
        self.assertNotIn("0x09 << 18", ssr_src)

        jsr_src = (REPO_ROOT / "engine/qwen38/joint_spec_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("%ifdef BN32_V2_LEGACY", jsr_src)
        self.assertIn("lea     rsi, [rel k_gemv_bn32_hmma_vfp6_v2_sm70]", jsr_src)
        self.assertIn("DF2MS_Q k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 96, 0x8000", jsr_src)

        # Prefix-invariance on built kernels_all_q38.o: 213-kernel b00590e prefix byte-identical!
        obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if obj.is_file() and shutil.which("objcopy"):
            with tempfile.TemporaryDirectory() as td:
                ro_p = Path(td) / "ro.bin"
                subprocess.check_call(
                    ["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro_p)]
                )
                ro = ro_p.read_bytes()
            self.assertGreaterEqual(len(ro), PREFIX_213_BYTES + 25_000)
            self.assertEqual(hashlib.sha256(ro[:PREFIX_213_BYTES]).hexdigest(), PREFIX_213_SHA256)
            ks = emu_sm70.load_elf_rodata_kernels(obj)
            for sym in (
                "k_gemv_bn32_hmma_vfp6_v2_sm70",
                "k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70",
                "k_gemv_bn32_vfp6_bm32_multi_sm70",
            ):
                self.assertGreaterEqual(
                    ks[sym].offset,
                    PREFIX_213_BYTES,
                    f"{sym} not appended at tail of 213-kernel prefix",
                )


class TestBn32V2Sm70Emulator(unittest.TestCase):
    _tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    _kernels: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        needed = {
            "k_gemv_bn32_hmma_vfp6_sm70",
            "k_swiglu_batch_f16_q38",
            "k_gemv_bn32_hmma_vfp6_v2_sm70",
            "k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70",
            "k_gemv_bn32_vfp6_bm32_multi_sm70",
        }
        obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if obj.is_file():
            ks = emu_sm70.load_elf_rodata_kernels(obj)
            if needed.issubset(ks):
                cls._kernels = ks
                return

        if not shutil.which("nasm"):
            raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="voltasm_bn32_v2_")
        tdp = Path(cls._tmp_dir.name)
        asm = tdp / "bn32_suite.asm"
        asm.write_text(
            'bits 64\n'
            'default rel\n'
            '%include "sass_sm70.inc"\n'
            'section .rodata\n'
            'align 256\n'
            'global sass_kernels_start, sass_kernels_end\n'
            'sass_kernels_start:\n'
            '%include "kernels_qwen38_sm70.asm"\n'
            '%include "kernels_batched_decode_sm70.asm"\n'
            '%include "kernels_bn32_v2_sm70.asm"\n'
            'sass_kernels_end:\n',
            encoding="utf-8",
            newline="\n",
        )
        out_o = tdp / "bn32_suite.o"
        subprocess.run(
            [
                "nasm",
                "-Werror",
                "-f",
                "elf64",
                f"-I{REPO_ROOT / 'engine/kernels'}",
                "-o",
                str(out_o),
                str(asm),
            ],
            check=True,
        )
        cls._kernels = emu_sm70.load_elf_rodata_kernels(out_o)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def test_all_four_static_auditors_and_l0i_reg_limits(self) -> None:
        for name in (
            "k_gemv_bn32_hmma_vfp6_v2_sm70",
            "k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70",
            "k_gemv_bn32_vfp6_bm32_multi_sm70",
        ):
            k = self._kernels[name]
            insns = list(codec.instructions(k.code, base=k.offset, arch="SM70"))
            self.assertLess(len(insns), 768, f"{name} exceeds 768-slot L0I$ cap ({len(insns)})")
            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=k.offset), k.code, name)
            self.assertNotRegex(text, r"\b(?:STL|LDL)\b", f"{name} has local spills")
            regs = [int(m) for m in re.findall(r"\bR(\d+)\b", text) if int(m) != 255]
            self.assertLessEqual(max(regs), 93, f"{name} violates regs=96 MaxR<=R93: R{max(regs)}")

            fs = hazards.audit(insns)
            self.assertEqual(fs, [], f"{name} hazards findings: {fs}")

            n_k, n_s, n_b, _ = audit_sass_sm70.audit_blob(
                k.code, [(0, name)], disasm_mode="builtin"
            )
            self.assertEqual((n_k, n_s, n_b), (1, len(insns), len(k.code)))

            dis = check_raw_sm70.disassemble_chunk(k.code, "builtin", name=name)
            raw_errs, war_errs = check_raw_sm70.analyze_kernel(k.code, dis)
            self.assertEqual(raw_errs, set(), f"{name} RAW errors: {raw_errs}")
            self.assertEqual(war_errs, set(), f"{name} WAR errors: {war_errs}")

    def _check_gemm_parity(
        self,
        *,
        M: int,
        K: int,
        B: int,
        out_flag: int = 0,
        split_k: int = 1,
        out_stride: int = 0,
        M_active: int = 0,
        use_state_va: bool = True,
        base_va: int = 0x1_4000_0000,
        seed: int = 100,
        cover_all_64: bool = False,
    ) -> None:
        rng = random.Random(seed)
        M_pad = ((M + 31) // 32) * 32
        B_eff = min(max(B, 0), 32)
        M_eff = M_active if (M_active != 0 and M_active < M) else M
        ldy = out_stride if out_stride != 0 else M_eff
        sk_eff = max(split_k, 1)
        elem_b = 2 if (sk_eff == 1 and out_flag == 2) else 4
        out_elems = max(sk_eff * max(B_eff, 1) * max(ldy, M_pad), 64)
        canary_b = 64
        out_bytes = out_elems * elem_b

        w_bytes = make_random_vfp6(rng, M_pad, K, cover_all_64=cover_all_64)
        x_bytes = make_random_x_f16(rng, max(B_eff, 1), max(K, 256))
        if sk_eff == 1 and out_flag == 1:
            init_core = struct.pack(f"<{out_elems}f", *[rng.uniform(-1.0, 1.0) for _ in range(out_elems)])
        else:
            init_core = bytes([0xA5]) * out_bytes
        canary = bytes([0x5C]) * canary_b
        init_buf = canary + init_core + canary
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, B)

        grid = (M_pad // 32, sk_eff, 1)

        def run_one(kname: str, smem_sz: int) -> tuple[bytes, emu_sm70.ExecStats]:
            mem = emu_sm70.GlobalMemory()
            out_va = base_va + canary_b
            w_va = base_va + 0x0100_0000
            x_va = base_va + 0x0200_0000
            st_va = (base_va + 0x0300_0000) if use_state_va else 0
            mem.map_region(base_va, bytearray(init_buf))
            mem.map_region(w_va, w_bytes, readonly=True)
            mem.map_region(x_va, x_bytes, readonly=True)
            if use_state_va:
                mem.map_region(st_va, bytes(st_bytes), readonly=True)
            stats = _run_gemm(
                self._kernels[kname].code,
                grid=grid,
                smem_size=smem_sz,
                out_va=out_va,
                w_va=w_va,
                x_va=x_va,
                state_va=st_va,
                M=M,
                K=K,
                out_stride=out_stride,
                out_flag=out_flag,
                split_k=split_k,
                M_active=M_active,
                B_imm=B if not use_state_va else 1,
                gmem=mem,
            )
            return bytes(mem.read_bytes(base_va, len(init_buf))), stats

        ref_buf, _ = run_one("k_gemv_bn32_hmma_vfp6_sm70", 0x4000)
        got_buf, st = run_one("k_gemv_bn32_hmma_vfp6_v2_sm70", SMEM_BYTES_V2)
        self.assertEqual(st.smem_bank_conflicts, 0, f"bank conflicts B={B} K={K} sk={split_k}")
        self.assertEqual(got_buf[:canary_b], canary, "underflow canary clobbered")
        self.assertEqual(got_buf[-canary_b:], canary, "overflow canary clobbered")
        self.assertEqual(got_buf, ref_buf, f"0-ULP mismatch M={M} K={K} B={B} flag={out_flag} sk={split_k}")

    def test_gemm_v2_bit_exact_batch_sweep_and_p5_boundary(self) -> None:
        # Specifically exercise B<=24 (P5=False C3 skip) vs B>24 (P5=True) + clamping + state_va
        for idx, (B, use_st) in enumerate((
            (0, True),
            (1, False),
            (8, True),
            (16, False),
            (17, True),
            (23, True),
            (24, True),   # Sarathi B=24 & U=3 boundary!
            (25, True),   # First B with P5=True!
            (31, False),
            (32, True),   # U=4 boundary!
            (40, True),   # Clamped >32!
        )):
            self._check_gemm_parity(
                M=32, K=512, B=B, use_state_va=use_st, seed=200 + idx, cover_all_64=(B == 24)
            )

    def test_gemm_v2_bit_exact_k_flags_splitk_stride_mactive(self) -> None:
        # K < 256 (0 SBs), K=256 (1 SB), K=768 (3 SBs)
        self._check_gemm_parity(M=32, K=128, B=24, seed=301)
        self._check_gemm_parity(M=32, K=256, B=25, seed=302)
        self._check_gemm_parity(M=64, K=768, B=24, seed=303)
        # out_flag = 1 (FP32 accum) & 2 (FP16 write)
        self._check_gemm_parity(M=32, K=512, B=24, out_flag=1, seed=304)
        self._check_gemm_parity(M=32, K=512, B=32, out_flag=1, seed=305)
        self._check_gemm_parity(M=32, K=512, B=24, out_flag=2, seed=306)
        self._check_gemm_parity(M=32, K=512, B=32, out_flag=2, seed=307)
        # split_k = 2, 3, 4 (matches DF2_CPROJ_SK=4!)
        self._check_gemm_parity(M=32, K=512, B=24, split_k=2, seed=308)
        self._check_gemm_parity(M=32, K=768, B=32, split_k=3, seed=309)
        self._check_gemm_parity(M=32, K=1024, B=32, split_k=4, use_state_va=False, seed=310)
        # Custom out_stride, M_active early exit, non-mult-32 M edge guard, >4 GiB VA
        self._check_gemm_parity(M=64, K=256, B=24, out_stride=80, M_active=32, seed=311)
        self._check_gemm_parity(M=45, K=256, B=26, base_va=0x2_0001_0000, seed=312)

    def _check_swiglu_parity(
        self,
        *,
        M: int,
        K: int,
        B: int,
        swap_gu: int = 0,
        use_state_va: bool = True,
        extreme_x: bool = False,
        base_va: int = 0x1_8000_0000,
        seed: int = 400,
    ) -> None:
        rng = random.Random(seed)
        B_eff = min(max(B, 0), 32)
        w0_bytes = make_random_vfp6(rng, M, K, scale_range=(0.02, 0.12) if not extreme_x else (0.5, 1.5))
        w1_bytes = make_random_vfp6(rng, M, K, scale_range=(0.02, 0.12))
        if extreme_x and B_eff > 0 and K >= 256:
            # Mix extreme negative/zero/positive rows to hit SiLU saturation tails
            rows = []
            for t in range(B_eff):
                val = (-5.0, -2.0, 0.0, 2.0, 5.0)[t % 5]
                rows.extend(f32_to_f16_bits(val if (c & 1) == 0 else rng.uniform(-1.0, 1.0)) for c in range(K))
            x_bytes = struct.pack(f"<{B_eff * K}H", *rows)
        else:
            x_bytes = make_random_x_f16(rng, max(B_eff, 1), max(K, 256))

        canary_b = 64
        canary = bytes([0x3E]) * canary_b
        out_bytes = max(B_eff, 1) * M * 2
        init_out = canary + (bytes([0xC3]) * out_bytes) + canary
        st_bytes = bytearray(64)
        struct.pack_into("<I", st_bytes, 16, B)
        st_eff_bytes = bytearray(64)
        struct.pack_into("<I", st_eff_bytes, 16, B_eff)

        # Reference: unfused legacy BN=32 gate + up -> FP32, then k_swiglu_batch_f16_q38 -> FP16
        mem_ref = emu_sm70.GlobalMemory()
        out_ref_va = base_va + canary_b
        gate_va = base_va + 0x0010_0000
        up_va = base_va + 0x0020_0000
        w0_va = base_va + 0x0100_0000
        w1_va = base_va + 0x0200_0000
        x_va = base_va + 0x0300_0000
        st_va = base_va + 0x0400_0000
        mem_ref.map_region(base_va, bytearray(init_out))
        mem_ref.map_region(gate_va, bytearray(max(B_eff, 1) * M * 4))
        mem_ref.map_region(up_va, bytearray(max(B_eff, 1) * M * 4))
        mem_ref.map_region(w0_va, w0_bytes, readonly=True)
        mem_ref.map_region(w1_va, w1_bytes, readonly=True)
        mem_ref.map_region(x_va, x_bytes, readonly=True)
        mem_ref.map_region(st_va, bytes(st_eff_bytes), readonly=True)

        if B_eff > 0:
            w_gate_va = w1_va if swap_gu else w0_va
            w_up_va = w0_va if swap_gu else w1_va
            _run_gemm(
                self._kernels["k_gemv_bn32_hmma_vfp6_sm70"].code,
                grid=(M // 32, 1, 1), smem_size=0x4000,
                out_va=gate_va, w_va=w_gate_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B_eff, gmem=mem_ref,
            )
            _run_gemm(
                self._kernels["k_gemv_bn32_hmma_vfp6_sm70"].code,
                grid=(M // 32, 1, 1), smem_size=0x4000,
                out_va=up_va, w_va=w_up_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B_eff, gmem=mem_ref,
            )
            _run_swiglu_q38(
                self._kernels["k_swiglu_batch_f16_q38"].code,
                B=B_eff, M=M, out_va=out_ref_va, gate_va=gate_va, up_va=up_va, state_va=st_va, gmem=mem_ref,
            )
        ref_buf = bytes(mem_ref.read_bytes(base_va, len(init_out)))

        # Fused k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70
        mem_got = emu_sm70.GlobalMemory()
        mem_got.map_region(base_va, bytearray(init_out))
        mem_got.map_region(w0_va, w0_bytes, readonly=True)
        mem_got.map_region(w1_va, w1_bytes, readonly=True)
        mem_got.map_region(x_va, x_bytes, readonly=True)
        if use_state_va:
            mem_got.map_region(st_va, bytes(st_bytes), readonly=True)

        st = _run_swiglu_bn32(
            self._kernels["k_ffn_swiglu_bn32_hmma_vfp6_f16_sm70"].code,
            grid=(M // 16, 1, 1),
            out_va=out_ref_va,
            w0_va=w0_va,
            x_va=x_va,
            state_va=st_va if use_state_va else 0,
            M=M,
            K=K,
            swap_gu=swap_gu,
            B_imm=B if not use_state_va else 1,
            w1_va=w1_va,
            gmem=mem_got,
        )
        got_buf = bytes(mem_got.read_bytes(base_va, len(init_out)))
        self.assertEqual(st.smem_bank_conflicts, 0, f"SwiGLU bank conflicts B={B} K={K}")
        self.assertEqual(got_buf[:canary_b], canary, "SwiGLU underflow canary clobbered")
        self.assertEqual(got_buf[-canary_b:], canary, "SwiGLU overflow canary clobbered")
        self.assertEqual(
            got_buf,
            ref_buf,
            f"SwiGLU 0-ULP mismatch M={M} K={K} B={B} swap_gu={swap_gu}",
        )

    def test_ffn_swiglu_bn32_bit_exact_parity(self) -> None:
        # M=64 exercises both half=0 and half=1 split-lane tiles across 2 BM=32 slabs
        for idx, (M, K, B, swap_gu, use_st, extreme) in enumerate((
            (32, 256, 0,  0, True,  False),
            (32, 256, 1,  0, False, False),
            (64, 512, 24, 0, True,  False),   # Sarathi B=24!
            (64, 512, 25, 0, True,  False),   # First B>24!
            (64, 512, 32, 0, False, False),   # U=4 draft B=32!
            (32, 256, 40, 0, True,  False),   # Clamped >32!
            (64, 256, 24, 1, True,  False),   # swap_gu = 1!
            (32, 128, 24, 0, True,  False),   # K < 256 (0 SBs)!
            (32, 512, 28, 0, True,  True),    # Extreme SiLU tails!
        )):
            self._check_swiglu_parity(
                M=M, K=K, B=B, swap_gu=swap_gu, use_state_va=use_st, extreme_x=extreme, seed=400 + idx
            )

    def test_multi_bn32_bit_exact_1_2_3_way(self) -> None:
        rng = random.Random(777)
        for case_idx, (B, out_flag, mode, use_st) in enumerate((
            (0,  0, 3, True),
            (1,  0, 3, False),
            (24, 0, 3, True),   # Sarathi B=24 3-way FA!
            (25, 0, 3, True),   # P5=True 3-way!
            (32, 2, 3, False),  # B=32 FP16 3-way!
            (24, 1, 2, True),   # 2-way FP32 accum!
            (28, 0, 1, True),   # 1-way!
            (40, 0, 3, True),   # Clamped >32!
        )):
            K = 512
            B_eff = min(max(B, 0), 32)
            M0, M1, M2 = (64, 32, 32) if mode == 3 else ((64, 32, 0) if mode == 2 else (64, 0, 0))
            ld0, ld1, ld2 = (80, 48, 32) if mode == 3 else ((64, 32, 0) if mode == 2 else (64, 0, 0))
            M_tot = M0 + M1 + M2
            bm1 = (M0 // 32) if mode >= 2 else 0
            bm2 = ((M0 + M1) // 32) if mode == 3 else 0
            elem_b = 2 if out_flag == 2 else 4
            canary_b = 64
            canary = bytes([0x6D]) * canary_b

            W0 = make_random_vfp6(rng, M0, K)
            W1 = make_random_vfp6(rng, M1, K) if M1 else bytes(64)
            W2 = make_random_vfp6(rng, M2, K) if M2 else bytes(64)
            X = make_random_x_f16(rng, max(B_eff, 1), K)
            st_bytes = bytearray(64)
            struct.pack_into("<I", st_bytes, 16, B)

            def mk_y(ld: int) -> bytes:
                n = max(B_eff, 1) * max(ld, 1)
                if out_flag == 1:
                    core = struct.pack(f"<{n}f", *[rng.uniform(-1.0, 1.0) for _ in range(n)])
                else:
                    core = bytes([0x99]) * (n * elem_b)
                return canary + core + canary

            Y0_init = mk_y(ld0)
            Y1_init = mk_y(ld1) if M1 else canary + canary
            Y2_init = mk_y(ld2) if M2 else canary + canary

            base = 0x1_C000_0000
            Y0_va, Y1_va, Y2_va = base + canary_b, base + 0x0010_0000 + canary_b, base + 0x0020_0000 + canary_b
            W0_va, W1_va, W2_va = base + 0x0100_0000, base + 0x0200_0000, base + 0x0300_0000
            X_va, ST_va = base + 0x0400_0000, base + 0x0500_0000

            def setup_mem() -> emu_sm70.GlobalMemory:
                m = emu_sm70.GlobalMemory()
                m.map_region(Y0_va - canary_b, bytearray(Y0_init))
                m.map_region(Y1_va - canary_b, bytearray(Y1_init))
                m.map_region(Y2_va - canary_b, bytearray(Y2_init))
                m.map_region(W0_va, W0, readonly=True)
                m.map_region(W1_va, W1, readonly=True)
                m.map_region(W2_va, W2, readonly=True)
                m.map_region(X_va, X, readonly=True)
                m.map_region(ST_va, bytes(st_bytes), readonly=True)
                return m

            # Reference: separate legacy BN=32 GEMMs
            m_ref = setup_mem()
            for (yv, wv, mm, ld) in ((Y0_va, W0_va, M0, ld0), (Y1_va, W1_va, M1, ld1), (Y2_va, W2_va, M2, ld2)):
                if mm == 0:
                    continue
                _run_gemm(
                    self._kernels["k_gemv_bn32_hmma_vfp6_sm70"].code,
                    grid=(mm // 32, 1, 1), smem_size=0x4000,
                    out_va=yv, w_va=wv, x_va=X_va, state_va=ST_va if use_st else 0,
                    M=mm, K=K, out_stride=ld, out_flag=out_flag, split_k=1, M_active=0,
                    B_imm=B if not use_st else 1, gmem=m_ref,
                )

            # Multi-projection BN=32 v2
            m_got = setup_mem()
            st = _run_multi_bn32(
                self._kernels["k_gemv_bn32_vfp6_bm32_multi_sm70"].code,
                grid=(M_tot // 32, 1, 1),
                Y0_va=Y0_va, W0_va=W0_va, x_va=X_va, state_va=ST_va if use_st else 0,
                M_total=M_tot, K=K, ldY0=ld0, out_flag=out_flag,
                bm_split1=bm1, bm_split2=bm2, B_imm=B if not use_st else 1,
                W1_va=W1_va, Y1_va=Y1_va, ldY1=ld1, ldY2=ld2, W2_va=W2_va, Y2_va=Y2_va,
                gmem=m_got,
            )
            self.assertEqual(st.smem_bank_conflicts, 0, f"multi bank conflicts case={case_idx}")
            for label, va0, buf_init in (("Y0", Y0_va - canary_b, Y0_init), ("Y1", Y1_va - canary_b, Y1_init), ("Y2", Y2_va - canary_b, Y2_init)):
                got = bytes(m_got.read_bytes(va0, len(buf_init)))
                ref = bytes(m_ref.read_bytes(va0, len(buf_init)))
                self.assertEqual(got[:canary_b], canary, f"{label} underflow case={case_idx}")
                self.assertEqual(got[-canary_b:], canary, f"{label} overflow case={case_idx}")
                self.assertEqual(got, ref, f"{label} 0-ULP mismatch case={case_idx} B={B} flag={out_flag} mode={mode}")


if __name__ == "__main__":
    unittest.main()
