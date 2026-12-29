#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & static-auditor tests for pipelined BN=16
V100-FP6 (QT_VFP6_RD32) fused kernels:

  - k_gemv_bn16_hmma_vfp6_pipe_sm70
  - k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70
  - k_gemv_bn16_vfp6_bm32_multi_sm70

Covers:
  1. Source hygiene, MIT SPDX, BN16F_-prefix isolation, 0 bar-6, 0 IMNMX, 0 CRLF,
     engine/runtime wiring, ablation flags, and uniform 0x11 carveout invariant.
  2. All 4 static SM70 auditors (codec 128-bit round-trip, hazards.py with
     0 errors / 0 warnings / 0 notes, audit_sass_sm70.audit_blob builtin,
     check_raw_sm70.analyze_kernel), max_reg <= R77 (regs=80 -> 3 CTAs/SM),
     and L0I$ Law 5 inner loop < 768 slots.
  3. Exhaustive all-64 FP6-E2M3 code verification (incl. all 14 e=0 subnormals,
     +0.0, and -0.0) in QT_VFP6_RD32 Distance-8 non-FTZ packing.
  4. k_gemv_bn16_hmma_vfp6_pipe_sm70 with check_scoreboard=True & 0 bank conflicts:
     - B in {0, 1, 5, 8, 9, 12, 15, 16, 20(clamped)} + state_va override + OOB canaries.
     - K in {64, 128, 256, 512, 768}, exact bit parity vs legacy, out_flag={0,1,2},
       custom out_stride, M_active < M early exit, split_k in {2, 3}, >4 GiB VA.
  5. k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70 with check_scoreboard=True & 0 bank conflicts:
     - B in {0, 1, 4, 8, 9, 13, 16, 24(clamped)} + state_va override + OOB canaries.
     - half=0 & half=1 split-lane tiles, M=64, K in {64, 128, 256, 512}, swap_gu={0,1},
       extreme gate inputs (-100, -50, 0, +50, +100).
  6. k_gemv_bn16_vfp6_bm32_multi_sm70 with check_scoreboard=True & 0 bank conflicts:
     - 1-way, 2-way, and 3-way FA layouts, B in {0, 1, 8, 9, 16, 20(clamped)},
       state_va, out_flag={0,1,2}, padded/truncated ldY, OOB canaries, >4 GiB VA,
       exact bit parity vs separate k_gemv_bn16_hmma_vfp6_pipe_sm70 launches.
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
VFP6_SCALE_SHIFT = 16384.0  # 2^14 Distance-8 exponent alignment
ST_WROW_LUT = (
    0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15,
    16, 17, 18, 19, 24, 25, 26, 27, 20, 21, 22, 23, 28, 29, 30, 31,
)

# All 64 OCP FP6 E2M3 values (bias=1, no Inf/NaN): index = (s<<5)|(e<<3)|m
def fp6_e2m3_value(code: int) -> float:
    code &= 0x3F
    s = (code >> 5) & 1
    e = (code >> 3) & 3
    m = code & 7
    mag = (m / 8.0) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 1))
    return -mag if s else mag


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


def f16_bits_to_f64(bits: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0])


def f16_ulp_dist(a_bits: int, b_bits: int) -> int:
    """Signed-magnitude IEEE-754 binary16 ULP distance (treats +0 == -0)."""
    a = a_bits & 0xFFFF
    b = b_bits & 0xFFFF
    if (a & 0x7FFF) == 0 and (b & 0x7FFF) == 0:
        return 0
    if (a & 0x7FFF) > 0x7C00 or (b & 0x7FFF) > 0x7C00:
        return 0x7FFFFFFF
    sa = -(a & 0x7FFF) if (a & 0x8000) else (a & 0x7FFF)
    sb = -(b & 0x7FFF) if (b & 0x8000) else (b & 0x7FFF)
    return abs(sa - sb)


def silu_f64(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-x))
    if x < -700.0:
        return 0.0
    ex = math.exp(x)
    return x * (ex / (1.0 + ex))


def pack_vfp6_sub32(codes32) -> tuple[bytes, bytes]:
    """Pack 32 6-bit FP6 E2M3 codes into Distance-8 (lo4[16B], hi2[8B])."""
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


def pack_vfp6_rd32_matrix(codes_mk, scales_eff_u16_mg) -> tuple[bytes, list[list[float]]]:
    """Pack [M, K] FP6-E2M3 codes + [M, K//64] FP16 S_eff bits into QT_VFP6_RD32 slab.

    Returns `(slab_bytes, w_deq_f64[M][K])` where `w_deq_f64` mirrors exact
    non-FTZ FP16 `HMUL2(h_raw, S_eff)` reconstruction.
    """
    M = len(codes_mk)
    K = len(codes_mk[0]) if M else 0
    assert M % 32 == 0 and K % 256 == 0
    n_bm = M // 32
    n_sb = K // 256
    slab = bytearray(n_bm * n_sb * TILE_BYTES_VFP6)
    w_deq = [[0.0] * K for _ in range(M)]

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
                    s_f64 = f16_bits_to_f64(s_u16)
                    k0 = g_idx * 64
                    for dk in range(64):
                        c = codes_mk[row][k0 + dk] & 0x3F
                        s_bit = (c >> 5) & 1
                        lo4 = (c >> 1) & 0xF
                        m0 = c & 1
                        h_raw = (s_bit << 15) | (lo4 << 8) | (m0 << 7)
                        prod = f16_bits_to_f64(h_raw) * s_f64
                        w_deq[row][k0 + dk] = f16_bits_to_f64(f32_to_f16_bits(prod))
    return bytes(slab), w_deq


def make_random_vfp6(rng: random.Random, M: int, K: int, scale_range=(0.015, 0.08)):
    codes = [[rng.randrange(64) for _ in range(K)] for _ in range(M)]
    scales = [
        [f32_to_f16_bits(rng.uniform(*scale_range) * VFP6_SCALE_SHIFT) for _ in range(K // 64)]
        for _ in range(M)
    ]
    return pack_vfp6_rd32_matrix(codes, scales)


def make_random_x_f16(rng: random.Random, B: int, K: int, lo=-1.0, hi=1.0):
    bits = [[f32_to_f16_bits(rng.uniform(lo, hi)) for _ in range(K)] for _ in range(B)]
    vals = [[f16_bits_to_f64(b) for b in row] for row in bits]
    raw = struct.pack(f"<{B * K}H", *(b for row in bits for b in row))
    return raw, vals


def ref_gemm_f64(x_vals, w_deq):
    B = len(x_vals)
    M = len(w_deq)
    K = len(w_deq[0]) if M else 0
    return [
        [sum(x_vals[t][k] * w_deq[m][k] for k in range(K)) for m in range(M)]
        for t in range(B)
    ]


def _assemble_pair_obj(tmp_dir: Path) -> Path | None:
    """Assemble legacy kernels_batched_decode_sm70 + new kernels_bn16_fused_sm70."""
    wrapper = tmp_dir / "bn16_pair.asm"
    wrapper.write_text(
        'bits 64\n'
        'default rel\n'
        '%include "sass_sm70.inc"\n'
        'section .rodata\n'
        'align 256\n'
        'global sass_kernels_start, sass_kernels_end\n'
        'sass_kernels_start:\n'
        '%include "kernels_batched_decode_sm70.asm"\n'
        '%include "kernels_bn16_fused_sm70.asm"\n'
        'sass_kernels_end:\n',
        encoding="utf-8",
        newline="\n",
    )
    obj = tmp_dir / "bn16_pair.o"
    kdir = REPO_ROOT / "engine" / "kernels"

    nasm_exe = shutil.which("nasm")
    if nasm_exe:
        subprocess.run(
            [nasm_exe, "-Werror", "-f", "elf64", f"-I{kdir}", "-o", str(obj), str(wrapper)],
            check=True,
            capture_output=True,
            text=True,
        )
        return obj

    wsl_exe = shutil.which("wsl")
    if wsl_exe:
        def _to_wsl(p: Path) -> str:
            res = subprocess.run(
                [wsl_exe, "wslpath", "-a", str(p)],
                check=True,
                capture_output=True,
                text=True,
            )
            return res.stdout.strip()

        chk = subprocess.run([wsl_exe, "which", "nasm"], capture_output=True, text=True)
        if chk.returncode == 0:
            subprocess.run(
                [
                    wsl_exe, "nasm", "-Werror", "-f", "elf64",
                    f"-I{_to_wsl(kdir)}", "-o", _to_wsl(obj), _to_wsl(wrapper),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            return obj
    return None


def _run_gemm_grid(
    code: bytes,
    *,
    grid,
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
        code, cbuf=cbuf, gmem=gmem, smem_size=0x4000, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


def _run_multi_vfp6_grid(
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
        code, cbuf=cbuf, gmem=gmem, smem_size=0x4000, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


def _run_swiglu_grid(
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
        code, cbuf=cbuf, gmem=gmem, smem_size=0x4000, check_scoreboard=True
    )
    return sim.run_grid(grid=grid, block=(256, 1, 1))


class TestBn16FusedSourceInvariants(unittest.TestCase):
    def test_source_spdx_prefix_and_sm70_rules(self) -> None:
        path = REPO_ROOT / "engine" / "kernels" / "kernels_bn16_fused_sm70.asm"
        raw = path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "CRLF found in kernels_bn16_fused_sm70.asm")
        src = raw.decode("utf-8")
        self.assertTrue(src.startswith("; SPDX-License-Identifier: MIT\n"))
        self.assertIn("global k_gemv_bn16_hmma_vfp6_pipe_sm70", src)
        self.assertIn("global k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70", src)
        self.assertIn("global k_gemv_bn16_vfp6_bm32_multi_sm70", src)
        self.assertIn("global k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70", src)
        # Every macro & define must use BN16F_ prefix
        for m in re.finditer(r"^\s*%(?:macro|define)\s+([A-Za-z_][A-Za-z0-9_]*)", src, re.M):
            self.assertTrue(
                m.group(1).startswith("BN16F_"),
                f"non-BN16F_ macro/define: {m.group(1)}",
            )
        # No SM80+ / unavailable SM70 opcodes or reserved barrier 6
        self.assertNotRegex(src, r"\b(?:IMNMX|IMMA|LDSM|URZ)\b")
        self.assertNotRegex(src, r"CTRL_(?:WR|RD)(?:_WAIT)?\(\s*6\s*,")
        self.assertNotRegex(src, r"CTRL_WR_RD_WAIT\(\s*(?:6\s*,|[^,]+,\s*6\s*,)")
        # Zero banned post-Ampere architecture terms
        self.assertNotRegex(
            src,
            re.compile(
                r"\b(?:SM89|SM90|SM100|SM120|Hopper|Ada(?:\s+Lovelace)?|AD10\d"
                r"|H100|H200|B100|B200|GB200|Blackwell|RTX\s*(?:40[89]0|5090)|L40S)\b",
                re.I,
            ),
        )
        # Engine wiring & anti-alias invariants
        all_src = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")
        self.assertIn('%include "kernels_bn16_fused_sm70.asm"', all_src)
        eng_src = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        self.assertIn("extern k_gemv_bn16_hmma_vfp6_pipe_sm70, k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70", eng_src)
        self.assertIn("extern k_gemv_bn16_vfp6_bm32_multi_sm70, k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70", eng_src)
        ssr_src = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("lea     rsi, [rel k_gemv_bn16_hmma_vfp6_pipe_sm70]", ssr_src)
        self.assertIn("cmp     dword [rsp + 24], 7680", ssr_src)
        self.assertIn("ja      .pbg_16_vfp6_leg", ssr_src)
        self.assertIn("PBT_Q   k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x4000", ssr_src)
        self.assertIn("PBT_Q   k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 80, 0x4000", ssr_src)
        self.assertIn("PBT_Q   k_gemv_bn16_vfp6_bm32_multi_sm70, 224, 1, 256, 80, 0x4000", ssr_src)
        self.assertIn("%ifdef BN16_LEGACY", ssr_src)
        self.assertIn("%ifdef BN16_SWIGLU_R80", ssr_src)
        self.assertIn("%ifndef BN16_NO_MULTI", ssr_src)
        self.assertIn("or      eax, (0x11 << 18)", ssr_src)
        self.assertNotIn("0x09 << 18", ssr_src)
        self.assertIn("lea     rdx, [rcx + ACT_BUFA_OFF]", ssr_src)
        jsr_src = (REPO_ROOT / "engine/qwen38/joint_spec_runtime.inc").read_text(encoding="utf-8")
        self.assertIn("DF2MS_Q k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x4000", jsr_src)

        # Prefix-invariance check on built kernels_all_q38.o: first 204 kernels (1,762,816 B)
        # remain 100% byte-identical and k_gemv_bn16_vfp6_bm32_multi_sm70 appends cleanly at tail.
        obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if obj.is_file() and shutil.which("objcopy"):
            with tempfile.TemporaryDirectory() as td:
                ro_p = Path(td) / "ro.bin"
                subprocess.check_call(["objcopy", "-O", "binary", "-j", ".rodata", str(obj), str(ro_p)])
                ro = ro_p.read_bytes()
            prior_bytes = 1_762_816
            prior_sha = "977916ef2de64a6345cb2c127a6d234d05a0bdd13c2adf9df9fa6df3197460dd"
            self.assertGreaterEqual(len(ro), prior_bytes + 6_912)
            self.assertEqual(hashlib.sha256(ro[:prior_bytes]).hexdigest(), prior_sha)
            ks = emu_sm70.load_elf_rodata_kernels(obj)
            self.assertGreaterEqual(
                ks["k_gemv_bn16_vfp6_bm32_multi_sm70"].offset,
                prior_bytes,
                "k_gemv_bn16_vfp6_bm32_multi_sm70 not appended at tail",
            )
            prior_208_bytes = 1_777_408
            prior_208_sha = "90ebb11f67796d2b10c239c3b9f2113d67ac05b9bc238aea3bf73711dcbb2755"
            self.assertGreaterEqual(len(ro), prior_208_bytes + 6_400)
            self.assertEqual(hashlib.sha256(ro[:prior_208_bytes]).hexdigest(), prior_208_sha)
            self.assertGreaterEqual(
                ks["k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70"].offset,
                prior_208_bytes,
                "k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70 not appended at tail",
            )

    def test_vfp6_distance8_all_64_codes_math(self) -> None:
        """All 64 E2M3 codes (incl. 14 subnormals & -0.0) reconstruct with 0.0 error."""
        s_eff_u16 = f32_to_f16_bits(1.0 * VFP6_SCALE_SHIFT)  # S = 1.0 -> S_eff = 16384.0h
        s_eff = f16_bits_to_f64(s_eff_u16)
        self.assertEqual(s_eff, 16384.0)
        for code in range(64):
            s = (code >> 5) & 1
            lo4 = (code >> 1) & 0xF
            m0 = code & 1
            h_raw = (s << 15) | (lo4 << 8) | (m0 << 7)
            got = f16_bits_to_f64(f32_to_f16_bits(f16_bits_to_f64(h_raw) * s_eff))
            want = fp6_e2m3_value(code)
            self.assertEqual(got, want, f"code={code:#04x}: got {got}, want {want}")
            self.assertEqual(
                math.copysign(1.0, got),
                math.copysign(1.0, want),
                f"sign mismatch for code={code:#04x} (-0.0 preservation)",
            )


class TestBn16FusedSm70Emulator(unittest.TestCase):
    _tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    _kernels: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        needed = {
            "k_gemv_bn16_hmma_vfp6_sm70",
            "k_gemv_bn16_hmma_vfp6_pipe_sm70",
            "k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70",
            "k_gemv_bn16_vfp6_bm32_multi_sm70",
            "k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70",
        }
        candidates = []
        for env_key in ("VOLTASM_BN16_OBJ", "VOLTASM_KERNELS_OBJ"):
            v = os.environ.get(env_key)
            if v:
                candidates.append(Path(v))
        candidates.append(REPO_ROOT / "build" / "kernels_all_q38.o")

        for p in candidates:
            if p.is_file():
                ks = emu_sm70.load_elf_rodata_kernels(p)
                if needed.issubset(ks):
                    cls._kernels = ks
                    return

        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="voltasm_bn16_fused_")
        obj = _assemble_pair_obj(Path(cls._tmp_dir.name))
        if obj is None:
            raise unittest.SkipTest("requires nasm (or VOLTASM_BN16_OBJ) to assemble SM70 kernels")
        cls._kernels = emu_sm70.load_elf_rodata_kernels(obj)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp_dir is not None:
            cls._tmp_dir.cleanup()
            cls._tmp_dir = None

    def test_all_four_static_auditors_zero_findings(self) -> None:
        """codec round-trip, hazards.py (0 err/warn/note), audit_sass_sm70, check_raw_sm70."""
        for name, max_r_limit in (
            ("k_gemv_bn16_hmma_vfp6_pipe_sm70", 77),
            ("k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70", 77),
            ("k_gemv_bn16_vfp6_bm32_multi_sm70", 77),
            ("k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70", 61),
        ):
            k = self._kernels[name]
            # 1. Exact 128-bit round-trip (sass.py verify core)
            insns = list(codec.instructions(k.code, base=k.offset, arch="SM70"))
            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=k.offset), k.code, name)

            # 2. hazards.py: 0 errors, 0 warnings, AND 0 notes!
            fs = hazards.audit(insns)
            self.assertEqual(fs, [], f"{name} hazards findings: {fs}")

            # 3. audit_sass_sm70 (builtin disasm)
            n_k, n_s, n_b, _ = audit_sass_sm70.audit_blob(
                k.code, [(0, name)], disasm_mode="builtin"
            )
            self.assertEqual((n_k, n_s, n_b), (1, len(insns), len(k.code)))

            # 4. check_raw_sm70 (Pass 1 CFG RAW + Pass 2 CFG MIO-addr/src WAR)
            dis = check_raw_sm70.disassemble_chunk(k.code, "builtin", name=name)
            raw_errs, war_errs = check_raw_sm70.analyze_kernel(k.code, dis)
            self.assertEqual(raw_errs, set(), f"{name} RAW errors: {raw_errs}")
            self.assertEqual(war_errs, set(), f"{name} MIO WAR errors: {war_errs}")

            # Resource invariants: MaxR <= QMD_REGS - 3 (GV100 reserves 2 ITS regs),
            # 0 local spills (STL/LDL), and L0I$ < 768 slots
            max_r = -1
            max_loop_slots = 0
            for ins in insns:
                self.assertNotIn(ins.form.name, ("STL", "LDL"), f"{name} local spill: {ins.form.name}")
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
                if ins.form.name == "BRA" and ins.guard != 15:
                    tgt = ins.branch_target()
                    if tgt < ins.pc:
                        max_loop_slots = max(max_loop_slots, (ins.pc - tgt) // 16 + 1)
            self.assertLessEqual(max_r, max_r_limit, f"{name} MaxR=R{max_r} exceeds R{max_r_limit}")
            self.assertLess(len(insns), 768, f"{name} total slots {len(insns)} >= 768")
            self.assertGreater(max_loop_slots, 100)
            self.assertLess(max_loop_slots, 768, f"{name} loop slots {max_loop_slots} >= 768")
            self.assertLess(max_loop_slots, 768, f"{name} loop {max_loop_slots} >= 768 slots")

    def test_pipe_gemm_exhaustive_all_64_fp6_codes_and_neg_zero(self) -> None:
        """Verify all 64 E2M3 codes (subnormals + -0.0) decode exactly inside HMMA K-loop."""
        M, K = 32, 256
        # Pack codes 0..31 into col k=0 of rows 0..31, codes 32..63 into col k=1 of rows 0..31,
        # and also mirror across all 8 sub-blocks (k = sub*32 + {0,1,7,15,24,31}).
        codes = [[0] * K for _ in range(M)]
        for r in range(M):
            for c_idx in range(8):
                codes[r][c_idx * 32 + 0] = r          # 0..31 (+0.0, +subnormals, +normals)
                codes[r][c_idx * 32 + 1] = 32 + r     # 32..63 (-0.0, -subnormals, -normals)
        # Use S = 0.25 -> S_eff = 4096.0h (exact power of 2 -> zero FP16 rounding!)
        s_eff_u16 = f32_to_f16_bits(0.25 * VFP6_SCALE_SHIFT)
        scales = [[s_eff_u16] * (K // 64) for _ in range(M)]
        w_slab, w_deq = pack_vfp6_rd32_matrix(codes, scales)

        # 16 one-hot tokens probing col 0 and col 1 of every single warp's sub-block (0..7)
        B = 16
        x_bits = [[0] * K for _ in range(B)]
        for sub in range(8):
            x_bits[2 * sub][sub * 32 + 0] = f32_to_f16_bits(1.0)
            x_bits[2 * sub + 1][sub * 32 + 1] = f32_to_f16_bits(1.0)
        x_raw = struct.pack(f"<{B * K}H", *(b for row in x_bits for b in row))

        out_pipe_va, out_leg_va, w_va, x_va = 0x100000, 0x120000, 0x200000, 0x300000
        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(out_pipe_va, B * M * 4)
        gmem.map_region(out_leg_va, B * M * 4)
        gmem.map_region(w_va, w_slab, readonly=True)
        gmem.map_region(x_va, x_raw, readonly=True)

        st = _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
            grid=(1, 1, 1), out_va=out_pipe_va, w_va=w_va, x_va=x_va, state_va=0,
            M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
        )
        self.assertEqual(st.smem_bank_conflicts, 0)
        _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
            grid=(1, 1, 1), out_va=out_leg_va, w_va=w_va, x_va=x_va, state_va=0,
            M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
        )
        got_pipe = struct.unpack(f"<{B * M}f", gmem.read_raw(out_pipe_va, B * M * 4))
        got_leg = struct.unpack(f"<{B * M}f", gmem.read_raw(out_leg_va, B * M * 4))
        self.assertEqual(got_pipe, got_leg)
        for sub in range(8):
            for r in range(M):
                want_pos = fp6_e2m3_value(r) * 0.25
                want_neg = fp6_e2m3_value(32 + r) * 0.25
                self.assertEqual(got_pipe[(2 * sub) * M + r], want_pos)
                self.assertEqual(got_pipe[(2 * sub + 1) * M + r], want_neg)
                # Row 0, code 32 is -0.0 -> product is 0.0 (no NaN / subnormal garbage)
                if r == 0:
                    self.assertEqual(got_pipe[(2 * sub + 1) * M + 0], 0.0)

    def test_pipe_gemm_batch_sweep_parity_and_oob_canaries(self) -> None:
        """B in {0, 1, 5, 8, 9, 12, 15, 16, 20(clamped)} exact parity vs legacy & FP64."""
        rng = random.Random(3201)
        M, K = 32, 512  # 2 SBs -> exercises 1-SB-ahead X_g0/X_g1 + W prefetch & ping-pong LDS
        w_slab, w_deq = make_random_vfp6(rng, M, K)
        x_raw_16, x_vals_16 = make_random_x_f16(rng, 16, K)
        ref_16 = ref_gemm_f64(x_vals_16, w_deq)

        canary_u32 = 0xDEADBEEF
        guard_rows = 2
        total_rows = 16 + guard_rows
        for B_req in (0, 1, 5, 8, 9, 12, 15, 16, 20):
            B_eff = min(B_req, 16)
            use_state = (B_req in (0, 5, 9, 16, 20))
            out_pipe_va = 0x100000
            out_leg_va = 0x110000
            w_va = 0x200000
            x_va = 0x300000
            st_va = 0x400000
            gmem = emu_sm70.GlobalMemory()
            init_buf = struct.pack(f"<{total_rows * M}I", *([canary_u32] * (total_rows * M)))
            gmem.map_region(out_pipe_va, init_buf)
            gmem.map_region(out_leg_va, init_buf)
            gmem.map_region(w_va, w_slab, readonly=True)
            # Map EXACTLY max(B_eff, 1) rows so any OOB X read past B raises OOBMemoryError!
            x_slice = x_raw_16[: max(B_eff, 1) * K * 2]
            gmem.map_region(x_va, x_slice, readonly=True)
            if use_state:
                st_bytes = bytearray(64)
                struct.pack_into("<I", st_bytes, 16, B_req)
                gmem.map_region(st_va, bytes(st_bytes), readonly=True)

            st_pipe = _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(1, 1, 1), out_va=out_pipe_va, w_va=w_va, x_va=x_va,
                state_va=(st_va if use_state else 0),
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0,
                B_imm=(7 if use_state else B_req), gmem=gmem,
            )
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
                grid=(1, 1, 1), out_va=out_leg_va, w_va=w_va, x_va=x_va,
                state_va=(st_va if use_state else 0),
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0,
                B_imm=(7 if use_state else B_req), gmem=gmem,
            )
            self.assertEqual(st_pipe.smem_bank_conflicts, 0, f"B={B_req}")

            # Exact byte-for-byte parity vs legacy (including untouched canary rows!)
            raw_pipe = gmem.read_raw(out_pipe_va, total_rows * M * 4)
            raw_leg = gmem.read_raw(out_leg_va, total_rows * M * 4)
            self.assertEqual(raw_pipe, raw_leg, f"bit parity mismatch at B={B_req}")

            # Verify every OOB canary word past B_eff is intact
            if B_eff < total_rows:
                tail = struct.unpack_from(
                    f"<{(total_rows - B_eff) * M}I", raw_pipe, B_eff * M * 4
                )
                self.assertTrue(all(v == canary_u32 for v in tail), f"OOB write at B={B_req}")

            # Verify FP64 accuracy on all active rows
            if B_eff > 0:
                got = struct.unpack_from(f"<{B_eff * M}f", raw_pipe, 0)
                max_err = max(
                    abs(got[t * M + m] - ref_16[t][m])
                    for t in range(B_eff) for m in range(M)
                )
                self.assertLessEqual(max_err, 1e-3, f"B={B_req} max_err={max_err}")

    def test_pipe_gemm_multiple_k_sizes_and_active_g64_groups(self) -> None:
        """Test K in {64, 128, 256, 512, 768} + active-64/128 g=64 non-zero group masks."""
        rng = random.Random(3202)
        M, B = 32, 11

        # Sub-superblock K=64, 128: QT_VFP6_RD32 tiles are [32 x 256] (n_sb = K >> 8 = 0).
        # Verify exact parity with legacy (writes 0.0 with zero OOB reads on tiny X/W).
        for K_sub in (64, 128):
            out_p, out_l, w_va, x_va = 0x100000, 0x110000, 0x200000, 0x300000
            gmem = emu_sm70.GlobalMemory()
            sentinel = struct.pack(f"<{B * M}f", *([99.0] * (B * M)))
            gmem.map_region(out_p, sentinel)
            gmem.map_region(out_l, sentinel)
            gmem.map_region(w_va, 64, readonly=True)  # tiny region proves 0 W LDGs
            gmem.map_region(x_va, 64, readonly=True)  # tiny region proves 0 X LDGs
            st = _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(1, 1, 1), out_va=out_p, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K_sub, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
                grid=(1, 1, 1), out_va=out_l, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K_sub, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            self.assertEqual(st.global_loads, 0)
            self.assertEqual(gmem.read_raw(out_p, B * M * 4), gmem.read_raw(out_l, B * M * 4))
            vals = struct.unpack(f"<{B * M}f", gmem.read_raw(out_p, B * M * 4))
            self.assertTrue(all(v == 0.0 for v in vals))

        # Active width 64 and 128 inside a 256-padded RD32 tile (verifies g=64 group isolation)
        for active_k in (64, 128):
            codes = [
                [rng.randrange(64) if k < active_k else 0 for k in range(256)]
                for _ in range(M)
            ]
            scales = [
                [
                    f32_to_f16_bits(rng.uniform(0.02, 0.07) * VFP6_SCALE_SHIFT)
                    if g * 64 < active_k else 0
                    for g in range(4)
                ]
                for _ in range(M)
            ]
            w_slab, w_deq = pack_vfp6_rd32_matrix(codes, scales)
            x_raw, x_vals = make_random_x_f16(rng, B, 256)
            ref = ref_gemm_f64(x_vals, w_deq)
            out_p, out_l, w_va, x_va = 0x100000, 0x110000, 0x200000, 0x300000
            gmem = emu_sm70.GlobalMemory()
            gmem.map_region(out_p, B * M * 4)
            gmem.map_region(out_l, B * M * 4)
            gmem.map_region(w_va, w_slab, readonly=True)
            gmem.map_region(x_va, x_raw, readonly=True)
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(1, 1, 1), out_va=out_p, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=256, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
                grid=(1, 1, 1), out_va=out_l, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=256, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            self.assertEqual(gmem.read_raw(out_p, B * M * 4), gmem.read_raw(out_l, B * M * 4))
            got = struct.unpack(f"<{B * M}f", gmem.read_raw(out_p, B * M * 4))
            max_err = max(abs(got[t * M + m] - ref[t][m]) for t in range(B) for m in range(M))
            self.assertLessEqual(max_err, 1e-3, f"active_k={active_k} max_err={max_err}")

        # Full superblock multiples K in {256 (1 SB), 512 (2 SB), 768 (3 SB)}
        for K in (256, 512, 768):
            w_slab, w_deq = make_random_vfp6(rng, M, K)
            x_raw, x_vals = make_random_x_f16(rng, B, K)
            ref = ref_gemm_f64(x_vals, w_deq)
            out_p, out_l, w_va, x_va = 0x100000, 0x110000, 0x200000, 0x300000
            gmem = emu_sm70.GlobalMemory()
            gmem.map_region(out_p, B * M * 4)
            gmem.map_region(out_l, B * M * 4)
            gmem.map_region(w_va, w_slab, readonly=True)
            gmem.map_region(x_va, x_raw, readonly=True)
            st = _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(1, 1, 1), out_va=out_p, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
                grid=(1, 1, 1), out_va=out_l, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            self.assertEqual(st.smem_bank_conflicts, 0, f"K={K}")
            self.assertEqual(gmem.read_raw(out_p, B * M * 4), gmem.read_raw(out_l, B * M * 4), f"K={K}")
            got = struct.unpack(f"<{B * M}f", gmem.read_raw(out_p, B * M * 4))
            max_err = max(abs(got[t * M + m] - ref[t][m]) for t in range(B) for m in range(M))
            self.assertLessEqual(max_err, 1e-3, f"K={K} max_err={max_err}")

    def test_pipe_gemm_out_flags_stride_m_active_split_k_and_hi64_va(self) -> None:
        """Verify out_flag={1,2}, custom out_stride, M_active, split_k={2,3}, and >4GiB VAs."""
        rng = random.Random(3203)
        M, K, B = 64, 512, 10
        w_slab, w_deq = make_random_vfp6(rng, M, K)
        x_raw, x_vals = make_random_x_f16(rng, B, K)
        ref = ref_gemm_f64(x_vals, w_deq)

        # Place buffers across the 4 GiB (0x1_0000_0000) boundary for 64-bit carry test
        base_hi = 0xFFFF_F000
        out_va = base_hi + 0x0000
        w_va = base_hi + 0x10000
        x_va = base_hi + 0x40000

        # 1) out_flag=1 (FP32 accum) with M_active=40 (<64), out_stride=80 (>64)
        stride = 80
        m_act = 40
        bias = [rng.uniform(-2.0, 2.0) for _ in range(B * stride)]
        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(out_va, struct.pack(f"<{B * stride}f", *bias))
        gmem.map_region(w_va, w_slab, readonly=True)
        gmem.map_region(x_va, x_raw, readonly=True)
        # Launch 3 CTAs in x (cta_x=2 tests bm*32 >= M_active early exit!)
        st = _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
            grid=(3, 1, 1), out_va=out_va, w_va=w_va, x_va=x_va, state_va=0,
            M=M, K=K, out_stride=stride, out_flag=1, split_k=1, M_active=m_act, B_imm=B, gmem=gmem,
        )
        self.assertEqual(st.smem_bank_conflicts, 0)
        got = struct.unpack(f"<{B * stride}f", gmem.read_raw(out_va, B * stride * 4))
        for t in range(B):
            for c in range(stride):
                idx = t * stride + c
                if c < m_act:
                    self.assertLessEqual(abs(got[idx] - (bias[idx] + ref[t][c])), 1e-3)
                else:
                    self.assertEqual(got[idx], struct.unpack("<f", struct.pack("<f", bias[idx]))[0])

        # 2) out_flag=2 (FP16 write) with M=64, B=10
        canary_u16 = 0x5A5A
        gmem2 = emu_sm70.GlobalMemory()
        gmem2.map_region(out_va, struct.pack(f"<{(B + 1) * M}H", *([canary_u16] * ((B + 1) * M))))
        gmem2.map_region(w_va, w_slab, readonly=True)
        gmem2.map_region(x_va, x_raw, readonly=True)
        _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
            grid=(2, 1, 1), out_va=out_va, w_va=w_va, x_va=x_va, state_va=0,
            M=M, K=K, out_stride=0, out_flag=2, split_k=1, M_active=0, B_imm=B, gmem=gmem2,
        )
        got_h = struct.unpack(f"<{(B + 1) * M}H", gmem2.read_raw(out_va, (B + 1) * M * 2))
        for t in range(B):
            for m in range(M):
                want_h = f32_to_f16_bits(ref[t][m])
                self.assertLessEqual(f16_ulp_dist(got_h[t * M + m], want_h), 1)
        self.assertTrue(all(v == canary_u16 for v in got_h[B * M :]))

        # 3) split_k=3 on n_sb=2 (sk=0: SB0, sk=1: SB1, sk=2: sb_rem==0 -> 0.0!)
        sk = 3
        gmem3 = emu_sm70.GlobalMemory()
        gmem3.map_region(out_va, sk * B * M * 4)
        gmem3.map_region(w_va, w_slab, readonly=True)
        gmem3.map_region(x_va, x_raw, readonly=True)
        _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
            grid=(2, sk, 1), out_va=out_va, w_va=w_va, x_va=x_va, state_va=0,
            M=M, K=K, out_stride=0, out_flag=0, split_k=sk, M_active=0, B_imm=B, gmem=gmem3,
        )
        parts = struct.unpack(f"<{sk * B * M}f", gmem3.read_raw(out_va, sk * B * M * 4))
        for t in range(B):
            for m in range(M):
                s_val = sum(parts[(s * B + t) * M + m] for s in range(sk))
                self.assertEqual(parts[(2 * B + t) * M + m], 0.0)
                self.assertLessEqual(abs(s_val - ref[t][m]), 1e-3)

    def test_swiglu_bn16_batch_sweep_swap_gu_and_oob_canaries(self) -> None:
        """Fused gate+up+SwiGLU -> FP16 across B in {0,1,4,8,9,13,16,24}, half=0/1, swap_gu."""
        rng = random.Random(3204)
        M, K = 32, 512  # 2 CTAs (tile_id=0 half=0, tile_id=1 half=1), 2 SBs!
        wg_slab, wg_deq = make_random_vfp6(rng, M, K, scale_range=(0.015, 0.05))
        wu_slab, wu_deq = make_random_vfp6(rng, M, K, scale_range=(0.015, 0.05))
        x_raw_16, x_vals_16 = make_random_x_f16(rng, 16, K, lo=-1.0, hi=1.0)
        g_ref = ref_gemm_f64(x_vals_16, wg_deq)
        u_ref = ref_gemm_f64(x_vals_16, wu_deq)

        canary_u16 = 0x7B1D
        total_rows = 18
        for B_req in (0, 1, 4, 8, 9, 13, 16, 24):
            B_eff = min(B_req, 16)
            swap_gu = 1 if B_req in (4, 13) else 0
            use_state = B_req in (0, 8, 9, 16, 24)
            out_va, w0_va, w1_va, x_va, st_va = 0x100000, 0x200000, 0x240000, 0x300000, 0x400000
            gmem = emu_sm70.GlobalMemory()
            gmem.map_region(
                out_va, struct.pack(f"<{total_rows * M}H", *([canary_u16] * (total_rows * M)))
            )
            gmem.map_region(w0_va, wu_slab if swap_gu else wg_slab, readonly=True)
            gmem.map_region(w1_va, wg_slab if swap_gu else wu_slab, readonly=True)
            gmem.map_region(x_va, x_raw_16[: max(B_eff, 1) * K * 2], readonly=True)
            if use_state:
                sb = bytearray(64)
                struct.pack_into("<I", sb, 16, B_req)
                gmem.map_region(st_va, bytes(sb), readonly=True)

            # Launch 3 CTAs (tile_id=2 >= M/16 verifies OOB tile early exit!)
            st = _run_swiglu_grid(
                self._kernels["k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70"].code,
                grid=(3, 1, 1), out_va=out_va, w0_va=w0_va, x_va=x_va,
                state_va=(st_va if use_state else 0),
                M=M, K=K, swap_gu=swap_gu, B_imm=(3 if use_state else B_req),
                w1_va=w1_va, gmem=gmem,
            )
            self.assertEqual(st.smem_bank_conflicts, 0, f"B={B_req}")
            got_h = struct.unpack(f"<{total_rows * M}H", gmem.read_raw(out_va, total_rows * M * 2))

            max_ulp = 0
            max_abs = 0.0
            for t in range(B_eff):
                for m in range(M):
                    want_f64 = silu_f64(g_ref[t][m]) * u_ref[t][m]
                    want_h = f32_to_f16_bits(want_f64)
                    g_h = got_h[t * M + m]
                    ulp = f16_ulp_dist(g_h, want_h)
                    max_ulp = max(max_ulp, ulp)
                    max_abs = max(max_abs, abs(f16_bits_to_f64(g_h) - f16_bits_to_f64(want_h)))
            self.assertLessEqual(max_ulp, 1, f"B={B_req} swap={swap_gu} max_ulp={max_ulp}")
            self.assertLessEqual(max_abs, 1e-3, f"B={B_req} swap={swap_gu} max_abs={max_abs}")

            # Verify OOB canary rows past B_eff untouched
            self.assertTrue(
                all(v == canary_u16 for v in got_h[B_eff * M :]),
                f"OOB write past B={B_eff}",
            )

    def test_swiglu_bn16_multi_cta_and_extreme_gate_inputs(self) -> None:
        """Verify extreme gate values (-100, -50, 0, +50, +100), M=64, and K<256=0."""
        M, K, B = 64, 256, 12
        # Construct exact FP6 codes with code=0x10 (+2.0), code=0x30 (-2.0), code=0x00 (+0.0)
        # With x[t, 0..49] = 1.0 (sum=50), S=0.5 -> S_eff=8192h:
        #   w = +1.0 on 50 cols -> gate = +50.0; w = -1.0 -> -50.0; 100 cols -> +-100.0; 0 -> 0.0
        target_gates = [-100.0, -50.0, -10.0, -1.0, 0.0, 1.0, 10.0, 50.0, 100.0]
        target_ups = [1.5, -2.0, 0.75, -0.5, 3.0, 2.0, -1.25, 0.5, -0.25]
        wg_codes = [[0] * K for _ in range(M)]
        wu_codes = [[0] * K for _ in range(M)]
        s_half = f32_to_f16_bits(0.5 * VFP6_SCALE_SHIFT)  # code 0x10 (+2.0)*0.5 = +1.0
        s_qtr = f32_to_f16_bits(0.25 * VFP6_SCALE_SHIFT)  # code 0x08 (+1.0)*0.25 = +0.25
        wg_scales = [[s_half] * (K // 64) for _ in range(M)]
        wu_scales = [[s_qtr] * (K // 64) for _ in range(M)]
        for r in range(M):
            tg = target_gates[r % len(target_gates)]
            tu = target_ups[r % len(target_ups)]
            n_cols = int(abs(tg))
            g_code = 0x10 if tg > 0 else (0x30 if tg < 0 else 0x00)
            for k in range(n_cols):
                wg_codes[r][k] = g_code
            n_u = int(abs(tu) * 4)
            u_code = 0x08 if tu > 0 else (0x28 if tu < 0 else 0x00)
            for k in range(n_u):
                wu_codes[r][k] = u_code

        wg_slab, wg_deq = pack_vfp6_rd32_matrix(wg_codes, wg_scales)
        wu_slab, wu_deq = pack_vfp6_rd32_matrix(wu_codes, wu_scales)
        # Token t gets scale (-1)^t on first 100 cols to hit both signs across g=0 & g=1
        x_bits = [
            [f32_to_f16_bits(1.0 if (t % 2 == 0) else -1.0) if k < 100 else 0 for k in range(K)]
            for t in range(B)
        ]
        x_vals = [[f16_bits_to_f64(b) for b in row] for row in x_bits]
        x_raw = struct.pack(f"<{B * K}H", *(b for row in x_bits for b in row))
        g_ref = ref_gemm_f64(x_vals, wg_deq)
        u_ref = ref_gemm_f64(x_vals, wu_deq)

        # Sanity-check our construction hits exact {-100, -50, 0, +50, +100}
        seen_gates = {g_ref[0][r] for r in range(len(target_gates))}
        for expected_g in (-100.0, -50.0, 0.0, 50.0, 100.0):
            self.assertIn(expected_g, seen_gates)

        out_va, w0_va, w1_va, x_va = 0x100000, 0x200000, 0x240000, 0x300000
        gmem = emu_sm70.GlobalMemory()
        gmem.map_region(out_va, B * M * 2)
        gmem.map_region(w0_va, wg_slab, readonly=True)
        gmem.map_region(w1_va, wu_slab, readonly=True)
        gmem.map_region(x_va, x_raw, readonly=True)
        st = _run_swiglu_grid(
            self._kernels["k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70"].code,
            grid=(M // 16, 1, 1), out_va=out_va, w0_va=w0_va, x_va=x_va,
            state_va=0, M=M, K=K, swap_gu=0, B_imm=B, w1_va=w1_va, gmem=gmem,
        )
        self.assertEqual(st.smem_bank_conflicts, 0)
        got_h = struct.unpack(f"<{B * M}H", gmem.read_raw(out_va, B * M * 2))
        for t in range(B):
            for r in range(M):
                g_h = got_h[t * M + r]
                self.assertLessEqual(g_h & 0x7FFF, 0x7C00, f"NaN at t={t}, r={r}: {g_h:#06x}")
                want_h = f32_to_f16_bits(silu_f64(g_ref[t][r]) * u_ref[t][r])
                self.assertLessEqual(
                    f16_ulp_dist(g_h, want_h), 1,
                    f"t={t}, r={r}, gate={g_ref[t][r]}, up={u_ref[t][r]}: "
                    f"got={f16_bits_to_f64(g_h)} ({g_h:#06x}), "
                    f"want={f16_bits_to_f64(want_h)} ({want_h:#06x})",
                )

        # Sub-superblock K=64, 128 -> 0.0h output, 0 LDGs
        for K_sub in (64, 128):
            gmem_z = emu_sm70.GlobalMemory()
            gmem_z.map_region(out_va, struct.pack(f"<{B * 32}H", *([0x3C00] * (B * 32))))
            gmem_z.map_region(w0_va, 64, readonly=True)
            gmem_z.map_region(w1_va, 64, readonly=True)
            gmem_z.map_region(x_va, 64, readonly=True)
            st_z = _run_swiglu_grid(
                self._kernels["k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70"].code,
                grid=(2, 1, 1), out_va=out_va, w0_va=w0_va, x_va=x_va,
                state_va=0, M=32, K=K_sub, swap_gu=0, B_imm=B, w1_va=w1_va, gmem=gmem_z,
            )
            self.assertEqual(st_z.global_loads, 0)
            vals = struct.unpack(f"<{B * 32}H", gmem_z.read_raw(out_va, B * 32 * 2))
            self.assertTrue(all((v & 0x7FFF) == 0 for v in vals))

    def test_warp_steps_and_barrier_reduction_vs_legacy(self) -> None:
        """Pipelined BN=16 strictly reduces warp_steps and bar_syncs vs legacy."""
        rng = random.Random(3205)
        M, K = 32, 1024  # 4 superblocks
        w_slab, _ = make_random_vfp6(rng, M, K)
        x_raw, _ = make_random_x_f16(rng, 16, K)

        for B in (8, 16):
            out_p, out_l, w_va, x_va = 0x100000, 0x120000, 0x200000, 0x300000
            gmem = emu_sm70.GlobalMemory()
            gmem.map_region(out_p, B * M * 4)
            gmem.map_region(out_l, B * M * 4)
            gmem.map_region(w_va, w_slab, readonly=True)
            gmem.map_region(x_va, x_raw[: B * K * 2], readonly=True)

            st_pipe = _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(1, 1, 1), out_va=out_p, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            st_leg = _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_sm70"].code,
                grid=(1, 1, 1), out_va=out_l, w_va=w_va, x_va=x_va, state_va=0,
                M=M, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0, B_imm=B, gmem=gmem,
            )
            self.assertEqual(gmem.read_raw(out_p, B * M * 4), gmem.read_raw(out_l, B * M * 4))
            self.assertEqual(st_pipe.smem_bank_conflicts, 0)
            self.assertLess(
                st_pipe.warp_steps, st_leg.warp_steps,
                f"B={B}: pipe={st_pipe.warp_steps} not < leg={st_leg.warp_steps}",
            )
            self.assertEqual(
                st_pipe.bar_syncs, st_leg.bar_syncs - 1,
                f"B={B}: expected 1 fewer BAR.SYNC (pipe={st_pipe.bar_syncs}, leg={st_leg.bar_syncs})",
            )

    def test_multi_vfp6_1way_2way_and_3way_fa_hi64_va(self) -> None:
        """k_gemv_bn16_vfp6_bm32_multi_sm70: 1-way, 2-way GDN, 3-way FA, B={0,1,8,9,16,20}, >4GiB."""
        rng = random.Random(3213)
        canary_u32 = 0xBAD0CAFE

        # 1) 1-way mode (bm_split1=0, bm_split2=0, ldY0=0 -> M_total), B=9, K=512
        M0, K, B = 64, 512, 9
        w0_slab, _ = make_random_vfp6(rng, M0, K)
        x_raw, _ = make_random_x_f16(rng, B, K)
        gmem1 = emu_sm70.GlobalMemory()
        gmem1.map_region(0x100000, B * M0 * 4)
        gmem1.map_region(0x120000, B * M0 * 4)
        gmem1.map_region(0x200000, w0_slab, readonly=True)
        gmem1.map_region(0x300000, x_raw, readonly=True)
        st1 = _run_multi_vfp6_grid(
            self._kernels["k_gemv_bn16_vfp6_bm32_multi_sm70"].code,
            grid=(M0 // 32 + 1, 1, 1),  # +1 OOB CTA early-exit test
            Y0_va=0x100000, W0_va=0x200000, x_va=0x300000, state_va=0,
            M_total=M0, K=K, ldY0=0, out_flag=0, bm_split1=0, bm_split2=0,
            B_imm=B, W1_va=0, Y1_va=0, ldY1=0, ldY2=0, W2_va=0, Y2_va=0, gmem=gmem1,
        )
        _run_gemm_grid(
            self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
            grid=(M0 // 32, 1, 1), out_va=0x120000, w_va=0x200000, x_va=0x300000,
            state_va=0, M=M0, K=K, out_stride=0, out_flag=0, split_k=1, M_active=0,
            B_imm=B, gmem=gmem1,
        )
        self.assertEqual(st1.smem_bank_conflicts, 0)
        self.assertEqual(gmem1.read_raw(0x100000, B * M0 * 4), gmem1.read_raw(0x120000, B * M0 * 4))

        # 2) 2-way GDN pattern (M0=64, M1=32 -> bm_split1=2, bm_split2=0) across B={0,1,8,16,20}
        M0, M1, K = 64, 32, 256
        w0_slab, _ = make_random_vfp6(rng, M0, K)
        w1_slab, _ = make_random_vfp6(rng, M1, K)
        x_raw_16, _ = make_random_x_f16(rng, 16, K)
        for B_req in (0, 1, 8, 16, 20):
            B_eff = min(B_req, 16)
            use_state = B_req in (0, 8, 20)
            y0_m, y1_m, y0_r, y1_r = 0x100000, 0x120000, 0x140000, 0x160000
            w0_va, w1_va, x_va, st_va = 0x200000, 0x240000, 0x300000, 0x400000
            rows_alloc = 18
            gmem2 = emu_sm70.GlobalMemory()
            gmem2.map_region(y0_m, struct.pack(f"<{rows_alloc * M0}I", *([canary_u32] * (rows_alloc * M0))))
            gmem2.map_region(y1_m, struct.pack(f"<{rows_alloc * M1}I", *([canary_u32] * (rows_alloc * M1))))
            gmem2.map_region(y0_r, struct.pack(f"<{rows_alloc * M0}I", *([canary_u32] * (rows_alloc * M0))))
            gmem2.map_region(y1_r, struct.pack(f"<{rows_alloc * M1}I", *([canary_u32] * (rows_alloc * M1))))
            gmem2.map_region(w0_va, w0_slab, readonly=True)
            gmem2.map_region(w1_va, w1_slab, readonly=True)
            gmem2.map_region(x_va, x_raw_16[: max(B_eff, 1) * K * 2], readonly=True)
            if use_state:
                sb = bytearray(64)
                struct.pack_into("<I", sb, 16, B_req)
                gmem2.map_region(st_va, bytes(sb), readonly=True)

            st2 = _run_multi_vfp6_grid(
                self._kernels["k_gemv_bn16_vfp6_bm32_multi_sm70"].code,
                grid=((M0 + M1) // 32, 1, 1),
                Y0_va=y0_m, W0_va=w0_va, x_va=x_va, state_va=(st_va if use_state else 0),
                M_total=M0 + M1, K=K, ldY0=M0, out_flag=0, bm_split1=M0 // 32, bm_split2=0,
                B_imm=(4 if use_state else B_req),
                W1_va=w1_va, Y1_va=y1_m, ldY1=M1, ldY2=0, W2_va=0, Y2_va=0, gmem=gmem2,
            )
            self.assertEqual(st2.smem_bank_conflicts, 0, f"2-way B={B_req}")
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(M0 // 32, 1, 1), out_va=y0_r, w_va=w0_va, x_va=x_va,
                state_va=(st_va if use_state else 0), M=M0, K=K, out_stride=M0,
                out_flag=0, split_k=1, M_active=0, B_imm=(4 if use_state else B_req), gmem=gmem2,
            )
            _run_gemm_grid(
                self._kernels["k_gemv_bn16_hmma_vfp6_pipe_sm70"].code,
                grid=(M1 // 32, 1, 1), out_va=y1_r, w_va=w1_va, x_va=x_va,
                state_va=(st_va if use_state else 0), M=M1, K=K, out_stride=M1,
                out_flag=0, split_k=1, M_active=0, B_imm=(4 if use_state else B_req), gmem=gmem2,
            )
            self.assertEqual(gmem2.read_raw(y0_m, rows_alloc * M0 * 4), gmem2.read_raw(y0_r, rows_alloc * M0 * 4))
            self.assertEqual(gmem2.read_raw(y1_m, rows_alloc * M1 * 4), gmem2.read_raw(y1_r, rows_alloc * M1 * 4))

        # 3) 3-way FA pattern (M0=64, M1=32, M2=32 -> bm_split1=2, bm_split2=3), padded ldY,
        #    out_flag={0, 1, 2}, and >4 GiB 64-bit VA carry!
        M0, M1, M2, K, B = 64, 32, 32, 512, 16
        ld0, ld1, ld2 = 80, 48, 32  # padded ldY0 & ldY1 + exact ldY2
        w0_slab, w0_deq = make_random_vfp6(rng, M0, K)
        w1_slab, w1_deq = make_random_vfp6(rng, M1, K)
        w2_slab, w2_deq = make_random_vfp6(rng, M2, K)
        x_raw, x_vals = make_random_x_f16(rng, B, K)
        ref0 = ref_gemm_f64(x_vals, w0_deq)
        ref1 = ref_gemm_f64(x_vals, w1_deq)
        ref2 = ref_gemm_f64(x_vals, w2_deq)

        base_hi = 0xFFFF_E000
        y0_va, y1_va, y2_va = base_hi + 0x0000, base_hi + 0x10000, base_hi + 0x20000
        w0_va, w1_va, w2_va = base_hi + 0x40000, base_hi + 0x80000, base_hi + 0xC0000
        x_va = base_hi + 0x100000

        for out_flag in (0, 1, 2):
            elem_b = 2 if out_flag == 2 else 4
            gmem3 = emu_sm70.GlobalMemory()
            b0 = [rng.uniform(-1.0, 1.0) for _ in range(B * ld0)]
            b1 = [rng.uniform(-1.0, 1.0) for _ in range(B * ld1)]
            b2 = [rng.uniform(-1.0, 1.0) for _ in range(B * ld2)]
            if out_flag == 2:
                gmem3.map_region(y0_va, struct.pack(f"<{B * ld0}H", *([0x5A5A] * (B * ld0))))
                gmem3.map_region(y1_va, struct.pack(f"<{B * ld1}H", *([0x5A5A] * (B * ld1))))
                gmem3.map_region(y2_va, struct.pack(f"<{B * ld2}H", *([0x5A5A] * (B * ld2))))
            else:
                gmem3.map_region(y0_va, struct.pack(f"<{B * ld0}f", *b0))
                gmem3.map_region(y1_va, struct.pack(f"<{B * ld1}f", *b1))
                gmem3.map_region(y2_va, struct.pack(f"<{B * ld2}f", *b2))
            gmem3.map_region(w0_va, w0_slab, readonly=True)
            gmem3.map_region(w1_va, w1_slab, readonly=True)
            gmem3.map_region(w2_va, w2_slab, readonly=True)
            gmem3.map_region(x_va, x_raw, readonly=True)

            st3 = _run_multi_vfp6_grid(
                self._kernels["k_gemv_bn16_vfp6_bm32_multi_sm70"].code,
                grid=((M0 + M1 + M2) // 32, 1, 1),
                Y0_va=y0_va, W0_va=w0_va, x_va=x_va, state_va=0,
                M_total=M0 + M1 + M2, K=K, ldY0=ld0, out_flag=out_flag,
                bm_split1=M0 // 32, bm_split2=(M0 + M1) // 32, B_imm=B,
                W1_va=w1_va, Y1_va=y1_va, ldY1=ld1, ldY2=ld2,
                W2_va=w2_va, Y2_va=y2_va, gmem=gmem3,
            )
            self.assertEqual(st3.smem_bank_conflicts, 0, f"3-way out_flag={out_flag}")
            for y_va, M_k, ld_k, ref_k, bias_k in (
                (y0_va, M0, ld0, ref0, b0),
                (y1_va, M1, ld1, ref1, b1),
                (y2_va, M2, ld2, ref2, b2),
            ):
                raw_y = gmem3.read_raw(y_va, B * ld_k * elem_b)
                if out_flag == 2:
                    got_h = struct.unpack(f"<{B * ld_k}H", raw_y)
                    for t in range(B):
                        for c in range(ld_k):
                            if c < M_k:
                                self.assertLessEqual(f16_ulp_dist(got_h[t * ld_k + c], f32_to_f16_bits(ref_k[t][c])), 1)
                            else:
                                self.assertEqual(got_h[t * ld_k + c], 0x5A5A)
                else:
                    got_f = struct.unpack(f"<{B * ld_k}f", raw_y)
                    for t in range(B):
                        for c in range(ld_k):
                            idx = t * ld_k + c
                            if c < M_k:
                                want = ref_k[t][c] + (bias_k[idx] if out_flag == 1 else 0.0)
                                self.assertLessEqual(abs(got_f[idx] - want), 1e-3)
                            else:
                                self.assertEqual(got_f[idx], struct.unpack("<f", struct.pack("<f", bias_k[idx]))[0])


    def test_swiglu_bn16_r64_bit_exact_parity_vs_r80_and_edge_cases(self) -> None:
        """k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70 (regs=64, 4 CTAs/SM): 0-ULP bit-exact vs r80."""
        rng = random.Random(9091)
        M, K = 64, 512
        wg_slab, _ = make_random_vfp6(rng, M, K)
        wu_slab, _ = make_random_vfp6(rng, M, K)
        x_raw_16, _ = make_random_x_f16(rng, 16, K)
        canary_u16 = 0xBEEF
        total_rows = 18

        k_r80 = self._kernels["k_ffn_swiglu_bn16_hmma_vfp6_f16_sm70"].code
        k_r64 = self._kernels["k_ffn_swiglu_bn16_r64_hmma_vfp6_f16_sm70"].code

        # Covers B=0,1,2,4,8,9,10(TETRIS),12(U=4 JointSpec),16,24(clamped), state_va, swap_gu, >4 GiB VA
        cases = [
            (0, 0, True),
            (1, 0, False),
            (2, 1, False),
            (4, 0, False),
            (8, 1, True),
            (9, 0, True),
            (10, 1, False),
            (12, 0, False),
            (16, 0, True),
            (16, 1, False),
            (24, 0, True),
        ]
        for B_req, swap_gu, use_state in cases:
            B_eff = min(B_req, 16)
            base_hi = 0xFFFF_E000
            out_r80 = base_hi + 0x0000
            out_r64 = base_hi + 0x10000
            w0_va = base_hi + 0x40000
            w1_va = base_hi + 0x80000
            x_va = base_hi + 0xC0000
            st_va = base_hi + 0x100000

            gmem = emu_sm70.GlobalMemory()
            init_out = struct.pack(f"<{total_rows * M}H", *([canary_u16] * (total_rows * M)))
            gmem.map_region(out_r80, init_out)
            gmem.map_region(out_r64, init_out)
            gmem.map_region(w0_va, wu_slab if swap_gu else wg_slab, readonly=True)
            gmem.map_region(w1_va, wg_slab if swap_gu else wu_slab, readonly=True)
            gmem.map_region(x_va, x_raw_16[: max(B_eff, 1) * K * 2], readonly=True)
            if use_state:
                sb = bytearray(64)
                struct.pack_into("<I", sb, 16, B_req)
                gmem.map_region(st_va, bytes(sb), readonly=True)

            # +1 OOB CTA (grid=M//16 + 1) tests tile_id*16 >= M early exit
            st80 = _run_swiglu_grid(
                k_r80, grid=(M // 16 + 1, 1, 1), out_va=out_r80, w0_va=w0_va, x_va=x_va,
                state_va=(st_va if use_state else 0), M=M, K=K, swap_gu=swap_gu,
                B_imm=(5 if use_state else B_req), w1_va=w1_va, gmem=gmem,
            )
            st64 = _run_swiglu_grid(
                k_r64, grid=(M // 16 + 1, 1, 1), out_va=out_r64, w0_va=w0_va, x_va=x_va,
                state_va=(st_va if use_state else 0), M=M, K=K, swap_gu=swap_gu,
                B_imm=(5 if use_state else B_req), w1_va=w1_va, gmem=gmem,
            )
            self.assertEqual(st80.smem_bank_conflicts, 0)
            self.assertEqual(st64.smem_bank_conflicts, 0, f"r64 bank conflicts B={B_req}")
            self.assertEqual(
                gmem.read_raw(out_r64, total_rows * M * 2),
                gmem.read_raw(out_r80, total_rows * M * 2),
                f"r64 vs r80 bit mismatch B={B_req} swap={swap_gu} state={use_state}",
            )

        # Sub-superblock K=64, 128 -> 0.0h output, 0 LDGs, bit-exact vs r80
        for K_sub in (64, 128):
            gmem_z = emu_sm70.GlobalMemory()
            gmem_z.map_region(0x100000, struct.pack(f"<{12 * 32}H", *([0x3C00] * (12 * 32))))
            gmem_z.map_region(0x200000, 64, readonly=True)
            gmem_z.map_region(0x240000, 64, readonly=True)
            gmem_z.map_region(0x300000, 64, readonly=True)
            st_z = _run_swiglu_grid(
                k_r64, grid=(2, 1, 1), out_va=0x100000, w0_va=0x200000, x_va=0x300000,
                state_va=0, M=32, K=K_sub, swap_gu=0, B_imm=12, w1_va=0x240000, gmem=gmem_z,
            )
            self.assertEqual(st_z.global_loads, 0)
            vals = struct.unpack(f"<{12 * 32}H", gmem_z.read_raw(0x100000, 12 * 32 * 2))
            self.assertTrue(all((v & 0x7FFF) == 0 for v in vals))


if __name__ == "__main__":
    unittest.main()
