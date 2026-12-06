#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive offline verification suite for PR #7 (V100 Serving, T>0, SM70 & QA).

Zero third-party dependencies (pure Python stdlib + Linux nasm/ld + voltasm toolchain).
Verifies ALL 7 PR #7 deliverables end-to-end without touching live GPUs:
  1. SM70 SASS assembly (`nasm -Werror`), 100% `codec.py` round-trip (`sass.py verify`),
     `audit_sass_sm70.py`, and `check_raw_sm70.py` (0 errors, 0 warnings).
  2. 128-bit binary execution in `emu_sm70.py` (`check_scoreboard=True`) for ALL 7
     kernels in `engine/kernels/kernels_v100_ext_sm70.asm`.
  3. Native ELF64 x86-64 execution via `ctypes` for `urc_df2_ring.inc`,
     `serve_async_ttft.inc`, `frspec_special_pin.inc`, and `fast_divmod_x86.inc`.
  4. Pure-stdlib verification of `tools/vfp6_v2_codec.py` and `tools/v100_ops_qa_gate.py`.
  5. Strict tree-wide hygiene scan (0 CRLF, 0 banned arch tokens, 0 internal tags,
     0 local paths/hostnames/private IPs/secrets).

When run outside a merged `voltasm` checkout, set `VOLTASM_ROOT` (containing
`engine/kernels/sass_sm70.inc` and `toolchain/`) and optionally `EMU_SM70_DIR`
(containing `emu_sm70.py`).
"""

from __future__ import annotations

import ctypes
import json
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


PR7_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PR7_ROOT / "tools"))

import vfp6_v2_codec as v2_codec  # noqa: E402
import v100_ops_qa_gate as qa_gate  # noqa: E402


def _find_voltasm_root() -> Path | None:
    env = os.environ.get("VOLTASM_ROOT")
    if env:
        p = Path(env)
        if (p / "engine" / "kernels" / "sass_sm70.inc").is_file():
            return p
    if (PR7_ROOT / "engine" / "kernels" / "sass_sm70.inc").is_file():
        return PR7_ROOT
    return None


def _find_emu_sm70_dir(voltasm_root: Path | None) -> Path | None:
    env = os.environ.get("EMU_SM70_DIR")
    if env:
        p = Path(env)
        if (p / "emu_sm70.py").is_file():
            return p
    if voltasm_root and (voltasm_root / "toolchain" / "emu_sm70.py").is_file():
        return voltasm_root / "toolchain"
    if (PR7_ROOT / "toolchain" / "emu_sm70.py").is_file():
        return PR7_ROOT / "toolchain"
    return None


# ---------------------------------------------------------------------------
# Native x86-64 ctypes Structs Matching .inc Layouts
# ---------------------------------------------------------------------------
class Pr7Df2Meta(ctypes.Structure):
    _fields_ = [
        ("ctx_pos0", ctypes.c_uint32),
        ("ctx_len", ctypes.c_uint32),
        ("n_ctx", ctypes.c_uint32),
        ("prev_a", ctypes.c_uint32),
        ("log_slot", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint64),
    ]


class Pr7UrcDf2Ops(ctypes.Structure):
    _fields_ = [
        ("ce_submit_1d", ctypes.c_void_p),
        ("ce_wait", ctypes.c_void_p),
        ("memcpy_nt", ctypes.c_void_p),
        ("stage0_va", ctypes.c_uint64),
        ("stage1_va", ctypes.c_uint64),
        ("stage_half_bytes", ctypes.c_uint64),
        ("aux0_va", ctypes.c_uint64),
        ("aux1_va", ctypes.c_uint64),
        ("n_ranks", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64),
    ]


class Pr7AsyncKvOps(ctypes.Structure):
    _fields_ = [
        ("submit_kv_blk", ctypes.c_void_p),
        ("ce_wait", ctypes.c_void_p),
        ("get_kv_ddr_ptr", ctypes.c_void_p),
        ("memcpy_nt", ctypes.c_void_p),
        ("clear_inflight", ctypes.c_void_p),
        ("pfx_ctx", ctypes.c_void_p),
        ("stage0_va", ctypes.c_uint64),
        ("stage1_va", ctypes.c_uint64),
        ("stage_half_bytes", ctypes.c_uint64),
        ("sem0_ptr", ctypes.POINTER(ctypes.c_uint64)),
        ("sem1_ptr", ctypes.POINTER(ctypes.c_uint64)),
    ]


class Pr7AsyncKvState(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_uint32),
        ("slot_id", ctypes.c_uint32),
        ("cur_blk", ctypes.c_uint32),
        ("end_blk", ctypes.c_uint32),
        ("kv_raw_bytes", ctypes.c_uint64),
        ("seq0", ctypes.c_uint64),
        ("seq1", ctypes.c_uint64),
        ("blks_done", ctypes.c_uint32),
        ("poll_calls", ctypes.c_uint32),
        ("n_ranks", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64),
    ]


class Pr7FastDivmod(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_uint32),
        ("mul", ctypes.c_uint32),
        ("add", ctypes.c_uint32),
        ("shift", ctypes.c_uint32),
        ("shift_mul", ctypes.c_uint32),
        ("shift_add", ctypes.c_uint32),
    ]


def _build_native_x86_so(tmpdir: Path) -> ctypes.CDLL:
    inc_dir = PR7_ROOT / "engine" / "qwen38"
    mods = ("urc_df2_ring", "serve_async_ttft", "frspec_special_pin", "fast_divmod_x86")
    objs = []
    for name in mods:
        obj = tmpdir / f"{name}.o"
        subprocess.run(
            ["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(inc_dir / f"{name}.inc")],
            check=True,
        )
        objs.append(str(obj))
    so = tmpdir / "libpr7_runtime.so"
    subprocess.run(
        ["ld", "-shared", "-z", "noexecstack", "-o", str(so)] + objs,
        check=True,
    )
    return ctypes.CDLL(str(so))


# ---------------------------------------------------------------------------
# Suite 1: SM70 SASS Audit + 128-bit Binary Emulation of ALL 7 Kernels
# ---------------------------------------------------------------------------
_VOLTASM_ROOT = _find_voltasm_root()
_EMU_DIR = _find_emu_sm70_dir(_VOLTASM_ROOT)


@unittest.skipUnless(
    sys.platform.startswith("linux")
    and shutil.which("nasm")
    and _VOLTASM_ROOT is not None
    and _EMU_DIR is not None,
    "SM70 SASS assembly & emu_sm70 verification requires Linux + nasm + VOLTASM_ROOT + EMU_SM70_DIR",
)
class TestPr7Sm70KernelsAndAudit(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    obj_path: Path
    emu_mod: object
    x86_lib: ctypes.CDLL | None

    @classmethod
    def setUpClass(cls) -> None:
        assert _VOLTASM_ROOT is not None and _EMU_DIR is not None
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="pr7_sm70_")
        tmp = Path(cls._tmpdir.name)
        cls.obj_path = tmp / "kernels_v100_ext_sm70.o"
        asm_path = PR7_ROOT / "engine" / "kernels" / "kernels_v100_ext_sm70.asm"
        inc_dir = _VOLTASM_ROOT / "engine" / "kernels"

        subprocess.run(
            [
                "nasm",
                "-Werror",
                "-f",
                "elf64",
                "-DPR7_STANDALONE",
                f"-I{inc_dir}/",
                "-o",
                str(cls.obj_path),
                str(asm_path),
            ],
            check=True,
        )

        if str(_EMU_DIR) not in sys.path:
            sys.path.insert(0, str(_EMU_DIR))
        import emu_sm70  # type: ignore

        cls.emu_mod = emu_sm70
        cls.kernels = emu_sm70.load_elf_rodata_kernels(cls.obj_path)
        cls.x86_lib = _build_native_x86_so(tmp) if shutil.which("ld") else None

    @classmethod
    def _run_kernel(
        cls,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        cb0_bytes: bytes,
        gmem: object,
        smem_size: int = 65536,
    ) -> object:
        emu = cls.emu_mod
        cbuf = emu.ConstantMemory()
        for off in range(0, len(cb0_bytes), 4):
            val = struct.unpack_from("<I", cb0_bytes, off)[0]
            cbuf.write_u32(0x160 + off, val, bank=0)
        sim = emu.Sm70Emulator(
            cls.kernels[name].code,
            gmem=gmem,
            cbuf=cbuf,
            smem_size=smem_size,
            max_steps=500_000,
            check_scoreboard=True,
        )
        return sim.run_grid(grid=grid, block=block)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_triple_sass_audit_zero_errors_zero_warnings(self) -> None:
        assert _VOLTASM_ROOT is not None
        tc = _VOLTASM_ROOT / "toolchain"

        r1 = subprocess.run(
            [sys.executable, "-B", str(tc / "sass.py"), "verify", "--arch", "SM70", str(self.obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r1.returncode, 0, f"sass.py verify failed:\n{r1.stdout}\n{r1.stderr}")
        self.assertIn("'kernels': 7", r1.stdout)
        self.assertIn("'errors': 0, 'warnings': 0, 'notes': 0", r1.stdout)

        r2 = subprocess.run(
            [
                sys.executable,
                "-B",
                str(tc / "audit_sass_sm70.py"),
                "--disasm",
                "builtin",
                str(self.obj_path),
                str(self.obj_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r2.returncode, 0, f"audit_sass_sm70 failed:\n{r2.stdout}\n{r2.stderr}")
        self.assertIn("7 kernels, 1984 SM70 slots, 31744 bytes, 0 illegal opcodes, 0 stall/yield errors, 0 XU barrier reuses", r2.stdout)

        r3 = subprocess.run(
            [sys.executable, "-B", str(tc / "check_raw_sm70.py"), "--disasm", "builtin", str(self.obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r3.returncode, 0, f"check_raw_sm70 failed:\n{r3.stdout}\n{r3.stderr}")
        self.assertIn("check_raw_sm70: 7 kernels checked, 0 CFG RAW errors", r3.stdout)
        self.assertIn("0 CFG MIO-addr/src WAR errors", r3.stdout)

        # Also verify non-standalone %include into kernels_all_q38.asm assembles cleanly!
        k_all_path = _VOLTASM_ROOT / "engine" / "kernels" / "kernels_all_q38.asm"
        if k_all_path.is_file():
            tmp_dir = Path(self._tmpdir.name)
            wrapper = tmp_dir / "kernels_all_plus_pr7.asm"
            k_all_src = k_all_path.read_text(encoding="utf-8")
            if "kernels_v100_ext_sm70.asm" not in k_all_src:
                k_all_src = k_all_src.replace(
                    "sass_kernels_end:", '%include "kernels_v100_ext_sm70.asm"\nsass_kernels_end:', 1
                )
            wrapper.write_text(k_all_src, encoding="utf-8")
            r_inc = subprocess.run(
                [
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{_VOLTASM_ROOT / 'engine' / 'kernels'}/",
                    f"-I{PR7_ROOT / 'engine' / 'kernels'}/",
                    "-o", str(tmp_dir / "kernels_all_plus_pr7.o"),
                    str(wrapper),
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_inc.returncode, 0, f"%include into kernels_all_q38.asm failed:\n{r_inc.stderr}")

    def test_kernel1_tap_f32_to_f16_clamped_sm70(self) -> None:
        emu = self.emu_mod
        mem = emu.GlobalMemory()
        dst_va, src_va = 0x100000, 0x200000
        # Exact [B=1, 5120] tap vector with BOS / attention-sink spikes, +-Inf, +-NaN, -0.0
        edge_vals = [
            0.0, -0.0, 1.0, -1.0, 65504.0, -65504.0,
            65505.0, 1.0e5, 1.0e20, float("inf"),
            -65505.0, -1.0e5, -1.0e20, float("-inf"),
            float("nan"), -float("nan"), 3.25, -0.125,
        ]
        vals = edge_vals + [math.sin(i * 0.13) * 100.0 for i in range(5120 - len(edge_vals))]

        mem.map_region(dst_va, 5120 * 2)
        mem.map_region(src_va, struct.pack("<5120f", *vals), readonly=True)
        # c0[0x170] = 0 -> default clamp [+65504.0f, -65504.0f]
        cb0 = struct.pack("<QQI", dst_va, src_va, 0)
        self._run_kernel("k_pr7_tap_f32_to_f16_clamped_sm70", (1, 1, 1), (256, 1, 1), cb0, mem)
        got_bits = struct.unpack("<5120H", mem.read_raw(dst_va, 5120 * 2))

        for i, v in enumerate(vals):
            exp = v2_codec.f32_to_f16_bits_clamped(v)
            self.assertEqual(got_bits[i], exp, f"idx={i} val={v}: got=0x{got_bits[i]:04x}, exp=0x{exp:04x}")

        # Adversarial c0[0x170] clamp_max_f32: negative (-100.0) uses |val|=100.0; >65504 caps at 65504!
        cb_neg = struct.pack("<QQf", dst_va, src_va, -100.0)
        self._run_kernel("k_pr7_tap_f32_to_f16_clamped_sm70", (1, 1, 1), (256, 1, 1), cb_neg, mem)
        got_100 = struct.unpack("<16H", mem.read_raw(dst_va, 32))
        self.assertEqual(got_100[4], v2_codec.f32_to_f16_bits(100.0))
        self.assertEqual(got_100[5], v2_codec.f32_to_f16_bits(-100.0))
        cb_huge = struct.pack("<QQf", dst_va, src_va, 1.0e6)
        self._run_kernel("k_pr7_tap_f32_to_f16_clamped_sm70", (1, 1, 1), (256, 1, 1), cb_huge, mem)
        got_huge = struct.unpack("<16H", mem.read_raw(dst_va, 32))
        self.assertEqual(got_huge[9], 0x7BFF)

    def test_kernel2_fast_divmod_u32_with_native_x86_prepare(self) -> None:
        emu = self.emu_mod
        self.assertIsNotNone(self.x86_lib)
        assert self.x86_lib is not None

        self.x86_lib.pr7_fast_divmod_prepare.argtypes = [ctypes.c_uint32, ctypes.POINTER(Pr7FastDivmod)]
        self.x86_lib.pr7_fast_divmod_prepare.restype = ctypes.c_int32

        divisors = [
            1, 2, 3, 5, 7, 10, 14, 19, 48, 64, 768, 65535,
            0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF,
        ]
        dividends = [
            0, 1, 2, 6, 7, 8, 127, 65535, 1000003,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFA, 0xFFFFFFFB, 0xFFFFFFFE, 0xFFFFFFFF,
        ]
        n_cnt = len(dividends)

        for d in divisors:
            fdm = Pr7FastDivmod()
            rc = self.x86_lib.pr7_fast_divmod_prepare(d, ctypes.byref(fdm))
            self.assertEqual(rc, 0)

            mem = emu.GlobalMemory()
            q_va, r_va, in_va = 0x100000, 0x110000, 0x120000
            mem.map_region(q_va, n_cnt * 4)
            mem.map_region(r_va, n_cnt * 4)
            mem.map_region(in_va, struct.pack(f"<{n_cnt}I", *dividends), readonly=True)
            cb0 = struct.pack(
                "<QQQIIIIII",
                q_va, r_va, in_va,
                n_cnt, fdm.d, fdm.mul, fdm.add, fdm.shift_mul, fdm.shift_add,
            )
            self._run_kernel("k_pr7_fast_divmod_u32_sm70", (1, 1, 1), (32, 1, 1), cb0, mem)
            qs = struct.unpack(f"<{n_cnt}I", mem.read_raw(q_va, n_cnt * 4))
            rs = struct.unpack(f"<{n_cnt}I", mem.read_raw(r_va, n_cnt * 4))
            for n, q, r in zip(dividends, qs, rs):
                self.assertEqual((q, r), divmod(n, d), f"d={d}, n={n}: got=({q},{r}), exp={divmod(n, d)}")

    def test_kernel3_i8g64_v2_unpack_0x4800_vs_v1(self) -> None:
        emu = self.emu_mod

        # Tiny weight group (max|W|=1.5e-4): v1 scale (1.18e-6) collapses to 5-bit FP16 subnormal
        # while v2 scale (1.51e-4) retains full 10-bit normal FP16 precision!
        rng = random.Random(2026)
        weights = [rng.uniform(-1.5e-4, 1.5e-4) for _ in range(64)]

        errs = {}
        for v2_flag in (0, 1):
            q_bytes, sc_bits = v2_codec.quantize_i8g64_group(weights, v2_scale_shift=bool(v2_flag))
            ref_unpack = v2_codec.unpack_i8g64_group_sm70_exact(q_bytes, sc_bits, v2_scale_shift=bool(v2_flag))

            mem = emu.GlobalMemory()
            out_va, q_va, sc_va = 0x100000, 0x110000, 0x120000
            mem.map_region(out_va, 128)
            mem.map_region(q_va, q_bytes, readonly=True)
            mem.map_region(sc_va, struct.pack("<H", sc_bits), readonly=True)
            cb0 = struct.pack("<QQQII", out_va, q_va, sc_va, 1, v2_flag)
            self._run_kernel("k_pr7_i8g64_v2_unpack_test_sm70", (1, 1, 1), (32, 1, 1), cb0, mem)
            got_bits = struct.unpack("<64H", mem.read_raw(out_va, 128))
            got_f32 = [v2_codec.f16_bits_to_f32(b) for b in got_bits]
            # Bit-exact match between SM70 SASS and Python codec!
            for idx, (g, r) in enumerate(zip(got_f32, ref_unpack)):
                self.assertEqual(g, r, f"v2={v2_flag} idx={idx}: SASS={g} vs ref={r}")
            errs[v2_flag] = max(abs(g - w) for g, w in zip(got_f32, weights))

        # v2 must strictly outperform v1 in subnormal regime!
        self.assertLess(errs[1], errs[0])

    def test_kernel4_top20_merge_dual_stream_ties_nan(self) -> None:
        emu = self.emu_mod
        rng = random.Random(77)

        B, N_a, N_b, K = 3, 220, 140, 20
        mem = emu.GlobalMemory()
        ov, oi = 0x100000, 0x110000
        av, ai = 0x200000, 0x240000
        bv, bi = 0x300000, 0x340000
        buf_av, buf_ai, buf_bv, buf_bi = bytearray(), bytearray(), bytearray(), bytearray()

        expected_rows = []
        for b in range(B):
            row_a_v = [v2_codec.f32_round(rng.uniform(-10.0, 10.0)) for _ in range(N_a)]
            row_a_i = [b * 10000 + i for i in range(N_a)]
            row_b_v = [v2_codec.f32_round(rng.uniform(-10.0, 10.0)) for _ in range(N_b)]
            row_b_i = [b * 10000 + 5000 + i for i in range(N_b)]
            # Inject exact ties & NaNs
            row_a_v[3] = float("nan")
            row_b_v[5] = float("nan")
            row_a_v[10] = 15.0
            row_a_i[10] = 888
            row_b_v[12] = 15.0
            row_b_i[12] = 444  # Lower ID must win the exact tie!

            buf_av.extend(struct.pack(f"<{N_a}f", *row_a_v))
            buf_ai.extend(struct.pack(f"<{N_a}I", *row_a_i))
            buf_bv.extend(struct.pack(f"<{N_b}f", *row_b_v))
            buf_bi.extend(struct.pack(f"<{N_b}I", *row_b_i))

            all_pairs = [
                (float("-inf") if math.isnan(v) else v, idx)
                for v, idx in list(zip(row_a_v, row_a_i)) + list(zip(row_b_v, row_b_i))
            ]
            all_pairs.sort(key=lambda p: (-p[0], p[1]))
            expected_rows.append(all_pairs[:K])

        mem.map_region(ov, B * K * 4)
        mem.map_region(oi, B * K * 4)
        mem.map_region(av, buf_av, readonly=True)
        mem.map_region(ai, buf_ai, readonly=True)
        mem.map_region(bv, buf_bv, readonly=True)
        mem.map_region(bi, buf_bi, readonly=True)

        cb0 = struct.pack("<QQQQQQIIIII", ov, oi, av, ai, bv, bi, N_a, N_b, K, 0, 0)
        self._run_kernel("k_pr7_top20_merge_sm70", (B, 1, 1), (256, 1, 1), cb0, mem, smem_size=1024)

        for b in range(B):
            gv = struct.unpack(f"<{K}f", mem.read_raw(ov + b * K * 4, K * 4))
            gi = struct.unpack(f"<{K}I", mem.read_raw(oi + b * K * 4, K * 4))
            self.assertEqual(gi[0], 444)
            self.assertEqual(gi[1], 888)
            for k in range(K):
                self.assertEqual(gi[k], expected_rows[b][k][1], f"row={b} k={k}")
                self.assertEqual(gv[k], expected_rows[b][k][0], f"row={b} k={k}")

        # Regression: N_total < K with -Inf & NaN must NEVER emit duplicate IDs (pads with 0xFFFFFFFF)!
        mem_s = emu.GlobalMemory()
        mem_s.map_region(ov, 20); mem_s.map_region(oi, 20)
        mem_s.map_region(av, struct.pack("<4f", 1.0, float("-inf"), float("nan"), float("-inf")), readonly=True)
        mem_s.map_region(ai, struct.pack("<4I", 10, 20, 30, 40), readonly=True)
        cb_s = struct.pack("<QQQQQQIIIII", ov, oi, av, ai, 0, 0, 4, 0, 5, 0, 0)
        self._run_kernel("k_pr7_top20_merge_sm70", (1, 1, 1), (256, 1, 1), cb_s, mem_s, smem_size=1024)
        self.assertEqual(struct.unpack("<5I", mem_s.read_raw(oi, 20)), (10, 20, 30, 40, 0xFFFFFFFF))

        # Regression: Unbounded N_a + N_b > 7680 (4000 + 4000 = 8000) with implicit vocab_off IDs!
        mem_big = emu.GlobalMemory()
        mem_big.map_region(ov, 12); mem_big.map_region(oi, 12)
        va_big = [0.0] * 4000; va_big[123] = 50.0
        vb_big = [0.0] * 4000; vb_big[3999] = 99.0; vb_big[3998] = 50.0
        mem_big.map_region(av, struct.pack("<4000f", *va_big), readonly=True)
        mem_big.map_region(bv, struct.pack("<4000f", *vb_big), readonly=True)
        cb_big = struct.pack("<QQQQQQIIIII", ov, oi, av, 0, bv, 0, 4000, 4000, 3, 0, 124160)
        self._run_kernel("k_pr7_top20_merge_sm70", (1, 1, 1), (256, 1, 1), cb_big, mem_big, smem_size=1024)
        self.assertEqual(struct.unpack("<3I", mem_big.read_raw(oi, 12)), (124160 + 3999, 123, 124160 + 3998))

    def test_kernel5_flash_decode_fp16q_q8kv_hmma884(self) -> None:
        emu = self.emu_mod
        rng = random.Random(101)

        B, start_pos, split_k = 3, 10, 2
        ctx_max = start_pos + B
        n_qh, n_kh, hd = 12, 2, 256

        # Build FP16 Q [B, 12, 256] and Q8_0_64 KV [ctx_max, 2, 256]
        q_f32 = [[[v2_codec.f16_round(rng.uniform(-0.7, 0.7)) for _ in range(hd)] for _ in range(n_qh)] for _ in range(B)]
        k_q8_bytes = bytearray()
        k_sc_f32 = []
        v_q8_bytes = bytearray()
        v_sc_f32 = []
        k_deq = [[[0.0] * hd for _ in range(n_kh)] for _ in range(ctx_max)]
        v_deq = [[[0.0] * hd for _ in range(n_kh)] for _ in range(ctx_max)]

        for pos in range(ctx_max):
            for kh in range(n_kh):
                for g in range(4):
                    kv_vals = [rng.uniform(-1.0, 1.0) for _ in range(64)]
                    vv_vals = [rng.uniform(-1.0, 1.0) for _ in range(64)]
                    ks = v2_codec.f32_round(max(abs(x) for x in kv_vals) / 127.0)
                    vs = v2_codec.f32_round(max(abs(x) for x in vv_vals) / 127.0)
                    k_sc_f32.append(ks)
                    v_sc_f32.append(vs)
                    for d in range(64):
                        qk = max(-127, min(127, int(round(kv_vals[d] / ks))))
                        qv = max(-127, min(127, int(round(vv_vals[d] / vs))))
                        k_q8_bytes.append(qk & 0xFF)
                        v_q8_bytes.append(qv & 0xFF)
                        k_deq[pos][kh][g * 64 + d] = qk * ks
                        v_deq[pos][kh][g * 64 + d] = qv * vs

        mem = emu.GlobalMemory()
        sk_va, q_va = 0x100000, 0x300000
        kq_va, ksc_va = 0x400000, 0x500000
        vq_va, vsc_va = 0x600000, 0x700000

        q_flat = [x for row in q_f32 for h in row for x in h]
        mem.map_region(sk_va, split_k * 98304 + split_k * 8 * 12 * 8 + 4096)
        mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
        mem.map_region(kq_va, bytes(k_q8_bytes), readonly=True)
        mem.map_region(ksc_va, struct.pack(f"<{len(k_sc_f32)}f", *k_sc_f32), readonly=True)
        mem.map_region(vq_va, bytes(v_q8_bytes), readonly=True)
        mem.map_region(vsc_va, struct.pack(f"<{len(v_sc_f32)}f", *v_sc_f32), readonly=True)

        cb0 = struct.pack("<QQQQQQQIII", sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, 0, split_k, start_pos, B)
        # grid = (4, split_k, 1): ctaid.x encodes (kh = x>>1, qgrp = x&1), 3 Q-heads per CTA!
        stats = self._run_kernel("k_pr7_flash_decode_fp16q_q8kv_sm70", (4, split_k, 1), (128, 1, 1), cb0, mem)
        self.assertGreater(stats.hmma_steps, 0)

        # Combine split_k=2 outputs using exact sk_buf_va ABI and compare against FP64 reference!
        max_err = 0.0
        scale = 1.0 / math.sqrt(256.0)
        for t in range(B):
            n_valid = start_pos + t + 1
            for qh in range(n_qh):
                kh = qh // 6
                # FP64 reference
                scores = [
                    sum(q_f32[t][qh][d] * k_deq[p][kh][d] for d in range(hd)) * scale
                    for p in range(n_valid)
                ]
                m_ref = max(scores)
                ws = [math.exp(s - m_ref) for s in scores]
                l_ref = sum(ws)
                o_ref = [
                    sum(ws[p] * v_deq[p][kh][d] for p in range(n_valid)) / l_ref
                    for d in range(hd)
                ]

                # Combine split_k partials from sk_buf_va
                parts = []
                for sp in range(split_k):
                    slot = (t * 12 + qh) * split_k + sp
                    o_p = struct.unpack("<256f", mem.read_raw(sk_va + slot * 1024, 1024))
                    m_p, l_p = struct.unpack("<2f", mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8))
                    parts.append((o_p, m_p, l_p))
                m_all = max(p[1] for p in parts)
                l_all = sum(p[2] * math.exp(p[1] - m_all) for p in parts if p[2] > 0.0)
                o_got = [
                    sum(p[0][d] * math.exp(p[1] - m_all) for p in parts if p[2] > 0.0) / l_all
                    for d in range(hd)
                ]
                err = max(abs(a - b) for a, b in zip(o_got, o_ref))
                max_err = max(max_err, err)

        # Eliminates K9's 0.126 INT8-Q error by >200x!
        self.assertLess(max_err, 1.5e-3, f"FP16-Q HMMA.884 FlashDecode max_abs_err={max_err:.6e}")

        # Regression: extreme V_sc = 600.0 (V_sc * 128 > 65504) + dynamic state_va != 0 must stay finite!
        mem_ext = emu.GlobalMemory()
        st_va = 0x800000
        mem_ext.map_region(sk_va, 98304 + 4096)
        mem_ext.map_region(q_va, struct.pack("<3072f", *([0.1] * 3072)), readonly=True)
        mem_ext.map_region(kq_va, bytes([1] * 512), readonly=True)
        mem_ext.map_region(ksc_va, struct.pack("<8f", *([0.01] * 8)), readonly=True)
        mem_ext.map_region(vq_va, bytes([0, 1] * 256), readonly=True)
        mem_ext.map_region(vsc_va, struct.pack("<8f", *([600.0] * 8)), readonly=True)
        mem_ext.map_region(st_va, struct.pack("<5I", 0, 0, 0, 0, 1), readonly=True)  # start_pos=0, B=1
        cb_ext = struct.pack("<QQQQQQQIII", sk_va, q_va, kq_va, ksc_va, vq_va, vsc_va, st_va, 1, 99, 99)
        self._run_kernel("k_pr7_flash_decode_fp16q_q8kv_sm70", (4, 1, 1), (128, 1, 1), cb_ext, mem_ext)
        o_ext = struct.unpack("<8f", mem_ext.read_raw(sk_va, 32))
        self.assertTrue(all(math.isfinite(x) for x in o_ext), f"Non-finite output on V_sc=600: {o_ext}")

    def test_kernels6_and_7_kv_pack_and_flash_decode_q8rope_fp4nope(self) -> None:
        emu = self.emu_mod
        rng = random.Random(303)

        ctx_len, B_ver, split_k = 8, 2, 2
        start_pos = ctx_len - B_ver
        n_kh, hd = 2, 256

        k_in = [[[v2_codec.f32_round(rng.uniform(-1.5, 1.5)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(ctx_len)]
        v_in = [[[v2_codec.f32_round(rng.uniform(-1.5, 1.5)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(ctx_len)]

        mem = emu.GlobalMemory()
        k_in_va, v_in_va = 0x100000, 0x140000
        kr_q8_va, kr_sc_va = 0x200000, 0x220000
        kn_fp4_va, kn_sc_va = 0x240000, 0x260000
        v_fp4_va, v_sc_va = 0x280000, 0x2A0000

        mem.map_region(k_in_va, struct.pack(f"<{ctx_len * n_kh * hd}f", *[x for t in k_in for h in t for x in h]), readonly=True)
        mem.map_region(v_in_va, struct.pack(f"<{ctx_len * n_kh * hd}f", *[x for t in v_in for h in t for x in h]), readonly=True)
        mem.map_region(kr_q8_va, ctx_len * n_kh * 64)
        mem.map_region(kr_sc_va, ctx_len * n_kh * 4)
        mem.map_region(kn_fp4_va, ctx_len * n_kh * 96)
        mem.map_region(kn_sc_va, ctx_len * n_kh * 12)
        mem.map_region(v_fp4_va, ctx_len * n_kh * 128)
        mem.map_region(v_sc_va, ctx_len * n_kh * 16)

        # 1. Execute Kernel 6 (`k_pr7_kv_pack_fp4_nope_sm70`) for all ctx_len tokens
        cb_pack = struct.pack(
            "<QQQQQQQQQII",
            k_in_va, v_in_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va, v_fp4_va, v_sc_va,
            0, 0, ctx_len,
        )
        self._run_kernel("k_pr7_kv_pack_fp4_nope_sm70", (n_kh, ctx_len, 1), (256, 1, 1), cb_pack, mem)

        # Verify Kernel 6 output matches `vfp6_v2_codec.pack_kv_token_q8rope_fp4nope` BIT-FOR-BIT!
        k_hat_all = [[[] for _ in range(n_kh)] for _ in range(ctx_len)]
        v_hat_all = [[[] for _ in range(n_kh)] for _ in range(ctx_len)]
        for pos in range(ctx_len):
            for kh in range(n_kh):
                exp_k, exp_v = v2_codec.pack_kv_token_q8rope_fp4nope(k_in[pos][kh], v_in[pos][kh])
                got_kr_q8 = mem.read_raw(kr_q8_va + (pos * 2 + kh) * 64, 64)
                got_kr_sc = mem.read_raw(kr_sc_va + (pos * 2 + kh) * 4, 4)
                got_kn_fp4 = mem.read_raw(kn_fp4_va + (pos * 2 + kh) * 96, 96)
                got_kn_sc = mem.read_raw(kn_sc_va + (pos * 2 + kh) * 12, 12)
                got_v_fp4 = mem.read_raw(v_fp4_va + (pos * 2 + kh) * 128, 128)
                got_v_sc = mem.read_raw(v_sc_va + (pos * 2 + kh) * 16, 16)
                got_k = got_kr_q8 + got_kr_sc + got_kn_fp4 + got_kn_sc
                got_v = got_v_fp4 + got_v_sc
                self.assertEqual(got_k, exp_k, f"K pack mismatch at pos={pos}, kh={kh}")
                self.assertEqual(got_v, exp_v, f"V pack mismatch at pos={pos}, kh={kh}")
                kh_dec, vh_dec = v2_codec.unpack_kv_token_q8rope_fp4nope(got_k, got_v)
                k_hat_all[pos][kh] = kh_dec
                v_hat_all[pos][kh] = vh_dec

        # 2. Execute Kernel 7 (`k_pr7_flash_decode_q8rope_fp4nope_sm70`) with split_k=2, B=2
        sk_va, q_va = 0x300000, 0x500000
        q_in = [[[v2_codec.f32_round(rng.uniform(-0.8, 0.8)) for _ in range(hd)] for _ in range(12)] for _ in range(B_ver)]
        mem.map_region(sk_va, split_k * 98304 + split_k * 8 * 12 * 8 + 4096)
        mem.map_region(q_va, struct.pack(f"<{B_ver * 12 * hd}f", *[x for row in q_in for h in row for x in h]), readonly=True)
        cb_dec = struct.pack(
            "<QQQQQQQQQIII",
            sk_va, q_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va, v_fp4_va, v_sc_va,
            0, split_k, start_pos, B_ver,
        )
        self._run_kernel("k_pr7_flash_decode_q8rope_fp4nope_sm70", (12, split_k, 1), (32, 1, 1), cb_dec, mem)

        max_err = 0.0
        scale = 1.0 / math.sqrt(256.0)
        for t in range(B_ver):
            n_valid = start_pos + t + 1
            for qh in range(12):
                kh = qh // 6
                scores = [
                    sum(q_in[t][qh][d] * k_hat_all[p][kh][d] for d in range(hd)) * scale
                    for p in range(n_valid)
                ]
                m_ref = max(scores)
                ws = [math.exp(s - m_ref) for s in scores]
                l_ref = sum(ws)
                o_ref = [
                    sum(ws[p] * v_hat_all[p][kh][d] for p in range(n_valid)) / l_ref
                    for d in range(hd)
                ]
                parts = []
                for sp in range(split_k):
                    slot = (t * 12 + qh) * split_k + sp
                    o_p = struct.unpack("<256f", mem.read_raw(sk_va + slot * 1024, 1024))
                    m_p, l_p = struct.unpack("<2f", mem.read_raw(sk_va + split_k * 98304 + slot * 8, 8))
                    parts.append((o_p, m_p, l_p))
                m_all = max(p[1] for p in parts)
                l_all = sum(p[2] * math.exp(p[1] - m_all) for p in parts if p[2] > 0.0)
                o_got = [
                    sum(p[0][d] * math.exp(p[1] - m_all) for p in parts if p[2] > 0.0) / l_all
                    for d in range(hd)
                ]
                max_err = max(max_err, max(abs(a - b) for a, b in zip(o_got, o_ref)))

        self.assertLess(max_err, 5e-4, f"Asymmetric RoPE-Q8/NoPE-FP4 FlashDecode max_abs_err={max_err:.6e}")

        # 3. Fused K-RMSNorm(256, eps=1e-6) + split-half RoPE64(dims 0..63) mode (c0[0x1b0/0x1b8/0x1c0] != 0)
        B_fus, pos0_fus = 2, 5
        k_raw = [[[v2_codec.f32_round(rng.uniform(-2.0, 2.0)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(B_fus)]
        v_raw = [[[v2_codec.f32_round(rng.uniform(-1.5, 1.5)) for _ in range(hd)] for _ in range(n_kh)] for _ in range(B_fus)]
        k_norm_w = [v2_codec.f32_round(rng.uniform(0.5, 1.5)) for _ in range(hd)]
        rope_cos = [[v2_codec.f32_round(math.cos((p + 1) * (j + 1) * 0.03)) for j in range(32)] for p in range(pos0_fus + B_fus)]
        rope_sin = [[v2_codec.f32_round(math.sin((p + 1) * (j + 1) * 0.03)) for j in range(32)] for p in range(pos0_fus + B_fus)]
        mem_f = emu.GlobalMemory()
        knw_va, rcos_va, rsin_va = 0x600000, 0x610000, 0x620000
        mem_f.map_region(k_in_va, struct.pack(f"<{B_fus * n_kh * hd}f", *[x for t in k_raw for h in t for x in h]), readonly=True)
        mem_f.map_region(v_in_va, struct.pack(f"<{B_fus * n_kh * hd}f", *[x for t in v_raw for h in t for x in h]), readonly=True)
        mem_f.map_region(knw_va, struct.pack(f"<{hd}f", *k_norm_w), readonly=True)
        mem_f.map_region(rcos_va, struct.pack(f"<{(pos0_fus + B_fus) * 32}f", *[x for row in rope_cos for x in row]), readonly=True)
        mem_f.map_region(rsin_va, struct.pack(f"<{(pos0_fus + B_fus) * 32}f", *[x for row in rope_sin for x in row]), readonly=True)
        tot_pos = pos0_fus + B_fus
        for va, sz in [(kr_q8_va, tot_pos * 128), (kr_sc_va, tot_pos * 8), (kn_fp4_va, tot_pos * 192), (kn_sc_va, tot_pos * 24), (v_fp4_va, tot_pos * 256), (v_sc_va, tot_pos * 32)]:
            mem_f.map_region(va, sz)
        cb_fus = struct.pack(
            "<QQQQQQQQQIIQQQ",
            k_in_va, v_in_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va, v_fp4_va, v_sc_va,
            0, pos0_fus, B_fus, knw_va, rcos_va, rsin_va,
        )
        self._run_kernel("k_pr7_kv_pack_fp4_nope_sm70", (n_kh, B_fus, 1), (256, 1, 1), cb_fus, mem_f, smem_size=1024)
        for t in range(B_fus):
            pos = pos0_fus + t
            for kh in range(n_kh):
                vec = list(k_raw[t][kh])
                inv_rms = 1.0 / math.sqrt(sum(x * x for x in vec) / 256.0 + 1e-6)
                kn = [vec[d] * inv_rms * k_norm_w[d] for d in range(hd)]
                for j in range(32):
                    x0, x1 = kn[j], kn[j + 32]
                    c, s = rope_cos[pos][j], rope_sin[pos][j]
                    kn[j] = x0 * c - x1 * s
                    kn[j + 32] = x1 * c + x0 * s
                got_k = (
                    mem_f.read_raw(kr_q8_va + (pos * 2 + kh) * 64, 64)
                    + mem_f.read_raw(kr_sc_va + (pos * 2 + kh) * 4, 4)
                    + mem_f.read_raw(kn_fp4_va + (pos * 2 + kh) * 96, 96)
                    + mem_f.read_raw(kn_sc_va + (pos * 2 + kh) * 12, 12)
                )
                got_v = (
                    mem_f.read_raw(v_fp4_va + (pos * 2 + kh) * 128, 128)
                    + mem_f.read_raw(v_sc_va + (pos * 2 + kh) * 16, 16)
                )
                k_dec, _ = v2_codec.unpack_kv_token_q8rope_fp4nope(got_k, got_v)
                exp_k, exp_v = v2_codec.pack_kv_token_q8rope_fp4nope(kn, v_raw[t][kh])
                k_ref, _ = v2_codec.unpack_kv_token_q8rope_fp4nope(exp_k, exp_v)
                self.assertEqual(got_v, exp_v, f"Fused V mismatch at pos={pos}, kh={kh}")
                max_k_diff = max(abs(a - b) for a, b in zip(k_dec, k_ref))
                self.assertLess(max_k_diff, 5e-2, f"Fused K-RMSNorm+RoPE64 mismatch pos={pos}, kh={kh}: {max_k_diff}")
                max_rope_diff = max(abs(a - b) for a, b in zip(k_dec[:64], k_ref[:64]))
                self.assertLess(max_rope_diff, 5e-3, f"Fused RoPE64 Q8 mismatch pos={pos}, kh={kh}: {max_rope_diff}")

        # Regression: OCP FP4-E2M1 round-to-nearest-even midpoints & large amax=500000 FP16 scale clamp!
        mem_edge = emu.GlobalMemory()
        v_edge = [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] + [0.0] * 24 + [500000.0] + [0.0] * 223
        k_edge = [0.0] * 256
        mem_edge.map_region(k_in_va, struct.pack("<512f", *(k_edge * 2)), readonly=True)
        mem_edge.map_region(v_in_va, struct.pack("<512f", *(v_edge * 2)), readonly=True)
        for va, sz in [(kr_q8_va, 128), (kr_sc_va, 8), (kn_fp4_va, 192), (kn_sc_va, 24), (v_fp4_va, 256), (v_sc_va, 32)]:
            mem_edge.map_region(va, sz)
        cb_e = struct.pack(
            "<QQQQQQQQQII",
            k_in_va, v_in_va, kr_q8_va, kr_sc_va, kn_fp4_va, kn_sc_va, v_fp4_va, v_sc_va,
            0, 0, 1,
        )
        self._run_kernel("k_pr7_kv_pack_fp4_nope_sm70", (2, 1, 1), (256, 1, 1), cb_e, mem_edge)
        raw_vfp4 = mem_edge.read_raw(v_fp4_va, 4)
        nibbles = [(raw_vfp4[i // 2] >> (4 * (i % 2))) & 0xF for i in range(8)]
        self.assertEqual(nibbles, [7, 0, 2, 2, 4, 4, 6, 6])
        got_sc = struct.unpack("<8H", mem_edge.read_raw(v_sc_va, 16))
        _, exp_ve = v2_codec.pack_kv_token_q8rope_fp4nope(k_edge, v_edge)
        self.assertEqual(got_sc[1], 0x7BFF)
        self.assertEqual(mem_edge.read_raw(v_fp4_va, 128) + mem_edge.read_raw(v_sc_va, 16), exp_ve)


# ---------------------------------------------------------------------------
# Suite 2: Native x86-64 ELF64 Execution for Items #1, #2, #5, #6b
# ---------------------------------------------------------------------------
@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("nasm") and shutil.which("ld"),
    "Native Linux ELF64 execution requires Linux + nasm + ld",
)
class TestPr7NativeX86RuntimeModules(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="pr7_x86_")
        cls.lib = _build_native_x86_so(Path(cls._tmpdir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_urc_df2_ring_snapshot_restore_partial_wrapped_empty_and_guards(self) -> None:
        lib = self.lib
        lib.pr7_urc_df2_ring_plan.argtypes = [ctypes.c_uint32]
        lib.pr7_urc_df2_ring_plan.restype = ctypes.c_uint64  # low32=eax, high32=edx via abi? Wait: test via snapshot!

        lib.pr7_urc_df2_snapshot.argtypes = [
            ctypes.POINTER(Pr7UrcDf2Ops),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(Pr7Df2Meta),
        ]
        lib.pr7_urc_df2_snapshot.restype = ctypes.c_int32

        lib.pr7_urc_df2_restore.argtypes = [
            ctypes.POINTER(Pr7UrcDf2Ops),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(Pr7Df2Meta),
        ]
        lib.pr7_urc_df2_restore.restype = ctypes.c_int32

        # Allocate simulated GPU AUX (20 MiB/rank), staging (2 x 2 MiB/rank), DDR4 tail (20 MiB + 64B/rank)
        RING_SZ = 0x1400000
        STAGE_HALF = 0x200000
        DDR_SZ = RING_SZ + 64

        aux0 = (ctypes.c_ubyte * RING_SZ)()
        aux1 = (ctypes.c_ubyte * RING_SZ)()
        stage0 = (ctypes.c_ubyte * (2 * STAGE_HALF))()
        stage1 = (ctypes.c_ubyte * (2 * STAGE_HALF))()
        ddr0 = (ctypes.c_ubyte * DDR_SZ)()
        ddr1 = (ctypes.c_ubyte * DDR_SZ)()

        dma_fail_flag = [False]
        seq_ctr = [0]

        CE_SUBMIT_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)
        CE_WAIT_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_int64)
        MEMCPY_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)

        @CE_SUBMIT_CB
        def _ce_submit(rank: int, src_va: int, dst_va: int, nbytes: int) -> int:
            if dma_fail_flag[0]:
                return -1
            ctypes.memmove(dst_va, src_va, nbytes)
            seq_ctr[0] += 1
            return seq_ctr[0]

        @CE_WAIT_CB
        def _ce_wait(rank: int, seq: int) -> int:
            return 0 if seq >= 0 else -1

        @MEMCPY_CB
        def _memcpy_nt(dst: int, src: int, nbytes: int) -> None:
            ctypes.memmove(dst, src, nbytes)

        ops = Pr7UrcDf2Ops(
            ce_submit_1d=ctypes.cast(_ce_submit, ctypes.c_void_p),
            ce_wait=ctypes.cast(_ce_wait, ctypes.c_void_p),
            memcpy_nt=ctypes.cast(_memcpy_nt, ctypes.c_void_p),
            stage0_va=ctypes.addressof(stage0),
            stage1_va=ctypes.addressof(stage1),
            stage_half_bytes=STAGE_HALF,
            aux0_va=ctypes.addressof(aux0),
            aux1_va=ctypes.addressof(aux1),
            n_ranks=2,
        )

        # Case 1: Partial ring (ctx_len = 16 slots -> 16 KiB/layer) + exact byte round-trip
        for layer in range(5):
            k_off = layer * 0x200000
            v_off = 0xA00000 + layer * 0x200000
            for j in range(16 * 1024):
                aux0[k_off + j] = (layer * 31 + j) & 0xFF
                aux0[v_off + j] = (layer * 53 + j + 7) & 0xFF
                aux1[k_off + j] = (layer * 71 + j + 13) & 0xFF
                aux1[v_off + j] = (layer * 97 + j + 19) & 0xFF

        meta_in = Pr7Df2Meta(ctx_pos0=0, ctx_len=16, n_ctx=0, prev_a=5, log_slot=3)
        rc = lib.pr7_urc_df2_snapshot(ctypes.byref(ops), ddr0, ddr1, ctypes.byref(meta_in))
        self.assertEqual(rc, 0)

        # Wipe GPU AUX buffers before restore
        ctypes.memset(aux0, 0, RING_SZ)
        ctypes.memset(aux1, 0, RING_SZ)
        meta_out = Pr7Df2Meta()
        PFX_SLF_DMA_INFLIGHT = 1 << 4
        PFX_SLF_HAS_DF2_RING = 1 << 5

        rc_r = lib.pr7_urc_df2_restore(
            ctypes.byref(ops), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 16, ctypes.byref(meta_out)
        )
        self.assertEqual(rc_r, 1)  # DF2_URC_RESTORED
        self.assertEqual((meta_out.ctx_pos0, meta_out.ctx_len, meta_out.n_ctx, meta_out.prev_a, meta_out.log_slot), (0, 16, 0, 5, 3))
        for layer in range(5):
            k_off = layer * 0x200000
            v_off = 0xA00000 + layer * 0x200000
            for j in (0, 1023, 16 * 1024 - 1):
                self.assertEqual(aux0[k_off + j], (layer * 31 + j) & 0xFF)
                self.assertEqual(aux0[v_off + j], (layer * 53 + j + 7) & 0xFF)
                self.assertEqual(aux1[k_off + j], (layer * 71 + j + 13) & 0xFF)
                self.assertEqual(aux1[v_off + j], (layer * 97 + j + 19) & 0xFF)

        # Case 2: Unflushed guard (n_ctx != 0 -> DF2_URC_ERR_UNFLUSHED = -2)
        meta_bad = Pr7Df2Meta(ctx_pos0=0, ctx_len=16, n_ctx=3)
        self.assertEqual(lib.pr7_urc_df2_snapshot(ctypes.byref(ops), ddr0, ddr1, ctypes.byref(meta_bad)), -2)

        # Case 3: Inflight DMA race guard -> DF2_URC_ERR_INFLIGHT = -3
        self.assertEqual(
            lib.pr7_urc_df2_restore(
                ctypes.byref(ops), ddr0, ddr1, PFX_SLF_DMA_INFLIGHT | PFX_SLF_HAS_DF2_RING, 16, ctypes.byref(meta_out)
            ),
            -3,
        )

        # Case 4: Legacy slot without PFX_SLF_HAS_DF2_RING -> graceful fallback (0)
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops), ddr0, ddr1, 0, 16, ctypes.byref(meta_out)),
            0,
        )

        # Case 5: Mismatched expected_restored_len -> graceful fallback (0)
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 32, ctypes.byref(meta_out)),
            0,
        )

        # Case 6: Corrupted header checksum -> graceful fallback (0)
        ddr0[8] ^= 0xFF
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 16, ctypes.byref(meta_out)),
            0,
        )
        ddr0[8] ^= 0xFF

        # Case 7: Empty ring (ctx_len = 0) header-only snapshot & restore
        meta_empty = Pr7Df2Meta(ctx_pos0=0, ctx_len=0, n_ctx=0, prev_a=0, log_slot=0)
        self.assertEqual(lib.pr7_urc_df2_snapshot(ctypes.byref(ops), ddr0, ddr1, ctypes.byref(meta_empty)), 0)
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 0, ctypes.byref(meta_out)),
            1,
        )

        # Case 8: Wrapped full ring (ctx_len = 2500 -> 2048 slots)
        aux0[0x13FFFFF] = 0xA5
        aux1[0x13FFFFF] = 0x5A
        meta_wrap = Pr7Df2Meta(ctx_pos0=452, ctx_len=2500, n_ctx=0, prev_a=7, log_slot=1)
        self.assertEqual(lib.pr7_urc_df2_snapshot(ctypes.byref(ops), ddr0, ddr1, ctypes.byref(meta_wrap)), 0)
        aux0[0x13FFFFF] = 0
        aux1[0x13FFFFF] = 0
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 2500, ctypes.byref(meta_out)),
            1,
        )
        self.assertEqual((aux0[0x13FFFFF], aux1[0x13FFFFF]), (0xA5, 0x5A))
        self.assertEqual(meta_out.ctx_pos0, 452)

        # Case 9: Partial rank-1 DMA failure drains rank-0 cleanly AND invalidates stale header!
        inflight_cnt = {0: 0, 1: 0}
        fail_r1_only = [False]

        @CE_SUBMIT_CB
        def _ce_submit_trk(rank: int, src_va: int, dst_va: int, nbytes: int) -> int:
            if dma_fail_flag[0] or (rank == 1 and fail_r1_only[0]):
                return -1
            inflight_cnt[rank] += 1
            ctypes.memmove(dst_va, src_va, nbytes)
            seq_ctr[0] += 1
            return seq_ctr[0]

        @CE_WAIT_CB
        def _ce_wait_trk(rank: int, seq: int) -> int:
            inflight_cnt[rank] = max(0, inflight_cnt[rank] - 1)
            return 0 if seq >= 0 else -1

        ops_trk = Pr7UrcDf2Ops(
            ce_submit_1d=ctypes.cast(_ce_submit_trk, ctypes.c_void_p),
            ce_wait=ctypes.cast(_ce_wait_trk, ctypes.c_void_p),
            memcpy_nt=ctypes.cast(_memcpy_nt, ctypes.c_void_p),
            stage0_va=ctypes.addressof(stage0), stage1_va=ctypes.addressof(stage1),
            stage_half_bytes=STAGE_HALF,
            aux0_va=ctypes.addressof(aux0), aux1_va=ctypes.addressof(aux1),
            n_ranks=2,
        )
        fail_r1_only[0] = True
        self.assertEqual(lib.pr7_urc_df2_snapshot(ctypes.byref(ops_trk), ddr0, ddr1, ctypes.byref(meta_wrap)), -4)
        self.assertEqual(inflight_cnt, {0: 0, 1: 0})
        # Stale header from previous valid snapshot MUST be invalidated!
        fail_r1_only[0] = False
        self.assertEqual(
            lib.pr7_urc_df2_restore(ctypes.byref(ops_trk), ddr0, ddr1, PFX_SLF_HAS_DF2_RING, 2500, ctypes.byref(meta_out)),
            0,
        )
        # NULL callback in ops -> DF2_URC_ERR_INVALID (-1) without crash
        ops_null = Pr7UrcDf2Ops(
            ce_submit_1d=None, ce_wait=ctypes.cast(_ce_wait_trk, ctypes.c_void_p),
            memcpy_nt=ctypes.cast(_memcpy_nt, ctypes.c_void_p),
            stage0_va=ctypes.addressof(stage0), stage1_va=ctypes.addressof(stage1),
            stage_half_bytes=STAGE_HALF, aux0_va=ctypes.addressof(aux0), aux1_va=ctypes.addressof(aux1), n_ranks=2,
        )
        self.assertEqual(lib.pr7_urc_df2_snapshot(ctypes.byref(ops_null), ddr0, ddr1, ctypes.byref(meta_wrap)), -1)

    def test_serve_async_ttft_split_plan_poll_fence_and_dma_error(self) -> None:
        lib = self.lib
        lib.pr7_async_kv_split_plan.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.pr7_async_kv_split_plan.restype = ctypes.c_int32  # eax = sync_tail_blk
        lib.pr7_async_kv_init.argtypes = [ctypes.POINTER(Pr7AsyncKvState)]
        lib.pr7_async_kv_init.restype = None
        lib.pr7_async_kv_begin.argtypes = [
            ctypes.POINTER(Pr7AsyncKvState),
            ctypes.POINTER(Pr7AsyncKvOps),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        lib.pr7_async_kv_begin.restype = ctypes.c_int32
        lib.pr7_async_kv_poll.argtypes = [ctypes.POINTER(Pr7AsyncKvState), ctypes.POINTER(Pr7AsyncKvOps)]
        lib.pr7_async_kv_poll.restype = ctypes.c_int32
        lib.pr7_async_kv_fence.argtypes = [ctypes.POINTER(Pr7AsyncKvState), ctypes.POINTER(Pr7AsyncKvOps)]
        lib.pr7_async_kv_fence.restype = ctypes.c_int32

        # Exact split_plan boundary cases:
        self.assertEqual(lib.pr7_async_kv_split_plan(0, 256), -1)   # aligned -> no partial tail
        self.assertEqual(lib.pr7_async_kv_split_plan(0, 257), 4)    # partial tail = block 4!
        self.assertEqual(lib.pr7_async_kv_split_plan(0, 17), 0)     # < 64 toks -> partial tail = block 0
        self.assertEqual(lib.pr7_async_kv_split_plan(0, 0), -1)

        BLK_SZ = 4096
        N_BLKS = 4
        stage0 = (ctypes.c_ubyte * (2 * BLK_SZ))()
        stage1 = (ctypes.c_ubyte * (2 * BLK_SZ))()
        ddr_blks = {
            (r, b): (ctypes.c_ubyte * BLK_SZ)()
            for r in (0, 1)
            for b in range(N_BLKS)
        }
        sem0 = ctypes.c_uint64(0)
        sem1 = ctypes.c_uint64(0)
        seq_next = [0, 0]
        inflight_cleared = []
        fail_submit = [False]

        SUBMIT_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32)
        WAIT_CB = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_uint32, ctypes.c_int64)
        GETPTR_CB = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)
        MEMCPY_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
        CLR_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)

        @SUBMIT_CB
        def _submit(rank: int, stage_va: int, blk_idx: int, is_h2d: int) -> int:
            if fail_submit[0]:
                return -1
            # Write deterministic signature bytes into staging buffer for this (rank, blk_idx)
            pat = ((rank + 1) * 64 + blk_idx) & 0xFF
            ctypes.memset(stage_va, pat, BLK_SZ)
            seq_next[rank] += 1
            return seq_next[rank]

        @WAIT_CB
        def _wait(rank: int, seq: int) -> int:
            if rank == 0:
                sem0.value = max(sem0.value, seq)
            else:
                sem1.value = max(sem1.value, seq)
            return 0

        @GETPTR_CB
        def _get_ptr(pfx_ctx: int, slot_id: int, blk_idx: int, rank: int) -> int:
            return ctypes.addressof(ddr_blks[(rank, blk_idx)])

        @MEMCPY_CB
        def _memcpy(dst: int, src: int, nbytes: int) -> None:
            ctypes.memmove(dst, src, nbytes)

        @CLR_CB
        def _clear(pfx_ctx: int, slot_id: int) -> None:
            inflight_cleared.append(slot_id)

        ops = Pr7AsyncKvOps(
            submit_kv_blk=ctypes.cast(_submit, ctypes.c_void_p),
            ce_wait=ctypes.cast(_wait, ctypes.c_void_p),
            get_kv_ddr_ptr=ctypes.cast(_get_ptr, ctypes.c_void_p),
            memcpy_nt=ctypes.cast(_memcpy, ctypes.c_void_p),
            clear_inflight=ctypes.cast(_clear, ctypes.c_void_p),
            pfx_ctx=0x1234,
            stage0_va=ctypes.addressof(stage0),
            stage1_va=ctypes.addressof(stage1),
            stage_half_bytes=BLK_SZ,
            sem0_ptr=ctypes.pointer(sem0),
            sem1_ptr=ctypes.pointer(sem1),
        )
        st = Pr7AsyncKvState()
        lib.pr7_async_kv_init(ctypes.byref(st))

        # Empty range (start_blk == end_blk) -> clears inflight immediately & returns IDLE (0)
        rc0 = lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 7, 3, 3, BLK_SZ)
        self.assertEqual(rc0, 0)
        self.assertEqual(inflight_cleared, [7])
        self.assertEqual(st.active, 0)

        # Start async stream of blocks [0..4) for slot 9
        inflight_cleared.clear()
        rc1 = lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 9, 0, N_BLKS, BLK_SZ)
        self.assertEqual(rc1, 1)
        self.assertEqual(st.active, 1)
        self.assertEqual(inflight_cleared, [])

        # Re-entry while active must be rejected (-1)
        self.assertEqual(lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 10, 0, 2, BLK_SZ), -1)

        # Poll before semaphores advance -> stays INFLIGHT (1), 0 blocks drained
        self.assertEqual(lib.pr7_async_kv_poll(ctypes.byref(st), ctypes.byref(ops)), 1)
        self.assertEqual(st.blks_done, 0)

        # Advance GPU 0 only -> still waiting for GPU 1!
        sem0.value = st.seq0
        self.assertEqual(lib.pr7_async_kv_poll(ctypes.byref(st), ctypes.byref(ops)), 1)
        self.assertEqual(st.blks_done, 0)

        # Advance GPU 1 -> block 0 drains asynchronously & block 1 submits!
        sem1.value = st.seq1
        self.assertEqual(lib.pr7_async_kv_poll(ctypes.byref(st), ctypes.byref(ops)), 1)
        self.assertEqual(st.blks_done, 1)

        # Fence drains remaining blocks [1, 2, 3] and clears inflight flag on slot 9!
        self.assertEqual(lib.pr7_async_kv_fence(ctypes.byref(st), ctypes.byref(ops)), 0)
        self.assertEqual(st.active, 0)
        self.assertEqual(st.blks_done, N_BLKS)
        self.assertEqual(inflight_cleared, [9])

        # Verify every byte of every DDR4 block for both ranks!
        for r in (0, 1):
            for b in range(N_BLKS):
                exp_pat = ((r + 1) * 64 + b) & 0xFF
                self.assertTrue(all(x == exp_pat for x in ddr_blks[(r, b)]))

        # start_blk > full_blks returns -1 (no tail)
        self.assertEqual(lib.pr7_async_kv_split_plan(5, 100), -1)

        # kv_raw_bytes > stage_half_bytes rejected with -1 (no staging overflow!)
        self.assertEqual(lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 11, 0, 2, BLK_SZ + 64), -1)
        self.assertEqual(lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 11, 0, 2, 0), -1)

        # Burst-drain poll: when host semaphores are already ahead of all blocks, ONE poll drains ALL blocks!
        inflight_cleared.clear()
        sem0.value = 10000
        sem1.value = 10000
        self.assertEqual(lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops), 12, 0, N_BLKS, BLK_SZ), 1)
        self.assertEqual(lib.pr7_async_kv_poll(ctypes.byref(st), ctypes.byref(ops)), 0)
        self.assertEqual(st.blks_done, N_BLKS)
        self.assertEqual(st.active, 0)
        self.assertEqual(inflight_cleared, [12])

        # Rank-1 submit failure drains already-submitted rank-0 DMA & clears inflight cleanly!
        r0_inflight = [0]

        @SUBMIT_CB
        def _submit_r1_fail(rank: int, stage_va: int, blk_idx: int, is_h2d: int) -> int:
            if rank == 1:
                return -1
            r0_inflight[0] += 1
            seq_next[0] += 1
            return seq_next[0]

        @WAIT_CB
        def _wait_r0_trk(rank: int, seq: int) -> int:
            if rank == 0:
                r0_inflight[0] = max(0, r0_inflight[0] - 1)
            return 0

        ops_r1f = Pr7AsyncKvOps(
            submit_kv_blk=ctypes.cast(_submit_r1_fail, ctypes.c_void_p),
            ce_wait=ctypes.cast(_wait_r0_trk, ctypes.c_void_p),
            get_kv_ddr_ptr=ctypes.cast(_get_ptr, ctypes.c_void_p),
            memcpy_nt=ctypes.cast(_memcpy, ctypes.c_void_p),
            clear_inflight=ctypes.cast(_clear, ctypes.c_void_p),
            pfx_ctx=0x1234, stage0_va=ctypes.addressof(stage0), stage1_va=ctypes.addressof(stage1),
            stage_half_bytes=BLK_SZ, sem0_ptr=ctypes.pointer(sem0), sem1_ptr=ctypes.pointer(sem1),
        )
        inflight_cleared.clear()
        self.assertEqual(lib.pr7_async_kv_begin(ctypes.byref(st), ctypes.byref(ops_r1f), 11, 0, 2, BLK_SZ), -2)
        self.assertEqual(r0_inflight[0], 0)
        self.assertEqual(st.active, 0)
        self.assertEqual(inflight_cleared, [11])

    def test_frspec_special_pin_all_33_qwen38_ids(self) -> None:
        lib = self.lib
        table = (ctypes.c_uint32 * 33).in_dll(lib, "df2_qwen38_pinned_specials")
        self.assertEqual(list(table), list(range(248044, 248077)))

        captured: list[int] = []
        NOTE_CB = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32)

        @NOTE_CB
        def _note(ptr: ctypes.POINTER(ctypes.c_uint32), count: int) -> None:
            for i in range(count):
                captured.append(ptr[i])

        lib.pr7_df2_supp_pin_specials.argtypes = [ctypes.c_void_p]
        lib.pr7_df2_supp_pin_specials.restype = None

        # NULL callback must be a safe no-op
        lib.pr7_df2_supp_pin_specials(None)
        self.assertEqual(captured, [])

        # Live dispatch passes exact 33 Qwen3.8 special IDs
        lib.pr7_df2_supp_pin_specials(ctypes.cast(_note, ctypes.c_void_p))
        self.assertEqual(captured, list(range(248044, 248077)))
        for required_id in (248044, 248045, 248046, 248053, 248054, 248056, 248058, 248059, 248068, 248069):
            self.assertIn(required_id, captured)

    def test_fast_divmod_x86_exhaustive_divisors(self) -> None:
        lib = self.lib
        lib.pr7_fast_divmod_prepare.argtypes = [ctypes.c_uint32, ctypes.POINTER(Pr7FastDivmod)]
        lib.pr7_fast_divmod_prepare.restype = ctypes.c_int32

        fdm = Pr7FastDivmod()
        self.assertEqual(lib.pr7_fast_divmod_prepare(0, ctypes.byref(fdm)), -1)
        self.assertEqual(lib.pr7_fast_divmod_prepare(7, None), -1)

        test_divisors = list(range(1, 257)) + [
            (1 << k) - 1 for k in range(2, 33)
        ] + [
            (1 << k) for k in range(1, 32)
        ] + [
            (1 << k) + 1 for k in range(1, 32)
        ] + [768, 2048, 32768, 248320, 0x7FFFFFFE, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF]
        test_ns = [
            0, 1, 2, 6, 7, 8, 63, 64, 65, 255, 256, 1023, 65535, 65536,
            0x7FFFFFFF, 0x80000000, 0xFFFFFFFA, 0xFFFFFFFB, 0xFFFFFFFE, 0xFFFFFFFF,
        ]
        for d in sorted(set(test_divisors)):
            self.assertEqual(lib.pr7_fast_divmod_prepare(d, ctypes.byref(fdm)), 0)
            for n in test_ns:
                hi1 = (n * fdm.mul + fdm.add) >> 32
                q_imm = hi1 >> fdm.shift
                q_dyn = (hi1 * fdm.shift_mul + fdm.shift_add) >> 32
                r = n - q_dyn * d
                exp_q, exp_r = divmod(n, d)
                self.assertEqual(q_imm, exp_q, f"IMM failed d={d}, n={n}")
                self.assertEqual((q_dyn, r), (exp_q, exp_r), f"DYN failed d={d}, n={n}")


# ---------------------------------------------------------------------------
# Suite 3: Pure-Stdlib Codecs (`vfp6_v2_codec.py`) & QA Gate (`v100_ops_qa_gate.py`)
# ---------------------------------------------------------------------------
class TestPr7CodecsAndOpsQaGate(unittest.TestCase):
    def test_vfp6_v1_v2_metadata_backward_compat_and_subnormal_precision(self) -> None:
        # Missing metadata defaults safely to live diamond-vfp6-v1
        self.assertEqual(v2_codec.parse_vfp6_format_version(None), ("diamond-vfp6-v1", 0, 1.0))
        self.assertEqual(v2_codec.parse_vfp6_format_version({}), ("diamond-vfp6-v1", 0, 1.0))

        m1 = v2_codec.build_vfp6_metadata(v2_codec.VFP6_FORMAT_V1)
        m2 = v2_codec.build_vfp6_metadata(v2_codec.VFP6_FORMAT_V2)
        self.assertEqual(v2_codec.parse_vfp6_format_version(m1), ("diamond-vfp6-v1", 0, 1.0))
        self.assertEqual(v2_codec.parse_vfp6_format_version(m2), ("diamond-vfp6-v2", 1, 128.0))

        with self.assertRaises(ValueError):
            v2_codec.parse_vfp6_format_version({"format_version": "unknown-v9"})

        # At max|W| = 1.5e-4, v1's scale (1.18e-6) loses >5 bits to FP16 subnormals while v2 stays normal!
        rng = random.Random(55)
        w_tiny = [rng.uniform(-1.5e-4, 1.5e-4) for _ in range(64)]
        q1, s1 = v2_codec.quantize_i8g64_group(w_tiny, v2_scale_shift=False)
        q2, s2 = v2_codec.quantize_i8g64_group(w_tiny, v2_scale_shift=True)
        u1 = v2_codec.unpack_i8g64_group_sm70_exact(q1, s1, v2_scale_shift=False)
        u2 = v2_codec.unpack_i8g64_group_sm70_exact(q2, s2, v2_scale_shift=True)
        err1 = max(abs(a - b) for a, b in zip(u1, w_tiny))
        err2 = max(abs(a - b) for a, b in zip(u2, w_tiny))
        self.assertLess(err2, err1 * 0.25)

    def test_fp4_kv_codec_and_512k_vram_budget(self) -> None:
        rep512 = v2_codec.kv_footprint_report(524288)
        self.assertAlmostEqual(rep512["kv_reduction_pct"], 41.17647, places=3)
        self.assertAlmostEqual(rep512["asym_kv_gib_per_gpu"], 5.0, places=4)
        self.assertGreater(rep512["headroom_asym_embed_host_gib"], 0.35)

        # Zero vector edge case
        k_b, v_b = v2_codec.pack_kv_token_q8rope_fp4nope([0.0] * 256, [0.0] * 256)
        kh, vh = v2_codec.unpack_kv_token_q8rope_fp4nope(k_b, v_b)
        self.assertEqual(kh, [0.0] * 256)
        self.assertEqual(vh, [0.0] * 256)

    def test_ops_qa_gate_preflight_pass_warn_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pr7_sysfs_") as td:
            cpu_root = Path(td)
            for i in range(4):
                gdir = cpu_root / f"cpu{i}" / "cpufreq"
                gdir.mkdir(parents=True)
                (gdir / "scaling_governor").write_text("performance\n", encoding="utf-8")

            def _mock_ok(cmd: list[str] | tuple[str, ...]) -> tuple[int, str, str]:
                if any("query-compute-apps" in c for c in cmd):
                    return (0, "", "")
                return (
                    0,
                    "0, Tesla V100-PCIE-16GB, 1530, 1530, 1530, 52, 0, Not Active, 0, Not Active\n"
                    "1, Tesla V100-PCIE-16GB, 1530, 1530, 1530, 54, 0, Not Active, 0, Not Active\n",
                    "",
                )

            rep_ok = qa_gate.run_silicon_preflight(sysfs_cpu_root=cpu_root, cmd_runner=_mock_ok)
            self.assertTrue(rep_ok.ok)
            self.assertTrue(all(f.level == "PASS" for f in rep_ok.findings))

            # Regression: real `-lgc 1530,1530` sets cur_clk=1530 while app_clk stays 1380 -> MUST PASS!
            def _mock_lgc(cmd: list[str] | tuple[str, ...]) -> tuple[int, str, str]:
                if any("query-compute-apps" in c for c in cmd):
                    return (0, "", "")
                return (0, "0, Tesla V100-SXM2-16GB, 1530, 1380, 1530, 48, 0, Not Active, 0, Not Active\n", "")

            rep_lgc = qa_gate.run_silicon_preflight(sysfs_cpu_root=cpu_root, cmd_runner=_mock_lgc)
            self.assertTrue(rep_lgc.ok)
            self.assertTrue(all(f.level == "PASS" for f in rep_lgc.findings))

            # Switch one CPU to schedutil -> WARN (ok=True unless strict)
            (cpu_root / "cpu2" / "cpufreq" / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
            rep_warn = qa_gate.run_silicon_preflight(sysfs_cpu_root=cpu_root, cmd_runner=_mock_ok)
            self.assertTrue(rep_warn.ok)
            self.assertTrue(any(f.level == "WARN" and f.check == "cpu_governor" for f in rep_warn.findings))
            rep_strict = qa_gate.run_silicon_preflight(
                sysfs_cpu_root=cpu_root, cmd_runner=_mock_ok, require_performance_governor=True
            )
            self.assertFalse(rep_strict.ok)

            # SW Thermal Slowdown Active (83 C cliff) + non-idle + ECC -> FAIL!
            def _mock_fail(cmd: list[str] | tuple[str, ...]) -> tuple[int, str, str]:
                if any("query-compute-apps" in c for c in cmd):
                    return (0, "GPU-abc, 4242, python3, 12000 MiB\n", "")
                return (
                    0,
                    "0, Tesla V100-PCIE-16GB, 1380, 1380, 1530, 84, 42, Active, 1, Not Active\n",
                    "",
                )

            rep_bad = qa_gate.run_silicon_preflight(sysfs_cpu_root=cpu_root, cmd_runner=_mock_fail)
            self.assertFalse(rep_bad.ok)
            fail_checks = {f.check for f in rep_bad.findings if f.level == "FAIL"}
            self.assertIn("gpu0_thermal_throttle", fail_checks)
            self.assertIn("gpu0_idle_util", fail_checks)
            self.assertIn("gpu0_ecc", fail_checks)
            self.assertIn("gpu_compute_apps", fail_checks)

    def test_ops_qa_gate_kld_selfconsistency_and_long_ctx(self) -> None:
        ref = [[4.0, 2.0, 0.5, -1.0], [1.0, 3.5, 0.0, -2.0]]
        same = qa_gate.compute_kld_metrics(ref, ref, repeatability_floor_kl=0.0)
        self.assertTrue(same["passed"])
        self.assertEqual(same["mean_kl"], 0.0)
        self.assertEqual(same["top1_agree"], 1.0)

        # Analytic Bernoulli check: p=(0.75, 0.25), q=(0.5, 0.5)
        p_logits = [math.log(3.0), 0.0]
        q_logits = [0.0, 0.0]
        kl_got = qa_gate.kl_divergence_from_logits(p_logits, q_logits)
        kl_exp = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
        self.assertAlmostEqual(kl_got, kl_exp, places=12)

        # Divergent decode kernel fails threshold
        bad = [[-1.0, 5.0, 0.5, -1.0], [4.0, 0.0, 0.0, -2.0]]
        res_bad = qa_gate.compute_kld_metrics(ref, bad, max_mean_kl=0.015, min_top1_agree=0.99)
        self.assertFalse(res_bad["passed"])

        # NaN raises cleanly
        with self.assertRaises(ValueError):
            qa_gate.kl_divergence_from_logits([1.0, float("nan")], [1.0, 0.0])

        # Multi-context tier summary
        tiers = qa_gate.evaluate_long_context_kld_tiers(
            {
                "65K": {"mean_kl": 0.004, "p99_kl": 0.01, "top1_agree": 0.995},
                "131K": {"mean_kl": 0.007, "p99_kl": 0.018, "top1_agree": 0.992},
                "256K": {"mean_kl": 0.011, "p99_kl": 0.024, "top1_agree": 0.990},
            }
        )
        self.assertTrue(tiers["passed"])

    def test_ops_qa_gate_sse_gap_profiler(self) -> None:
        def _tok(text: str) -> str:
            return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})

        clean_trace = [
            (18.0, _tok("Hello")),
            (25.0, _tok(" world")),
            (29.0, _tok("!")),
            (31.0, "data: [DONE]"),
        ]
        res_ok = qa_gate.analyze_sse_trace(clean_trace)
        self.assertTrue(res_ok["passed"])
        self.assertAlmostEqual(res_ok["wire_ttft_ms"], 18.0)
        self.assertAlmostEqual(res_ok["tok1_to_tok2_ms"], 7.0)
        self.assertAlmostEqual(res_ok["last_tok_to_done_ms"], 2.0)

        # Synchronous post-Token-1 stall + [DONE] flush tail stall caught!
        stalled_trace = [
            (18.0, _tok("Hello")),
            (145.0, _tok(" world")),
            (150.0, _tok("!")),
            (195.0, "data: [DONE]"),
        ]
        res_bad = qa_gate.analyze_sse_trace(stalled_trace)
        self.assertFalse(res_bad["passed"])
        self.assertEqual(len(res_bad["violations"]), 3)

        # Regression: truncated stream missing [DONE] fails; tool_calls SSE chunks recognized!
        trunc = [(12.0, _tok("Hi"))]
        self.assertFalse(qa_gate.analyze_sse_trace(trunc)["passed"])
        tc_trace = [
            (10.0, "data: " + json.dumps({"choices": [{"delta": {"tool_calls": [{"id": "c1"}]}}]})),
            (15.0, "data: [DONE]"),
        ]
        self.assertTrue(qa_gate.analyze_sse_trace(tc_trace)["passed"])

    def test_ops_qa_gate_hf_audit_sha256_tokenizer_readme(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pr7_hf_") as td:
            d = Path(td)
            tok_data = {"version": "1.0", "truncation": None, "padding": None, "model": {}}
            (d / "tokenizer.json").write_text(json.dumps(tok_data), encoding="utf-8")
            (d / "README.md").write_text(
                "---\n"
                "base_model: Qwen/Qwen3.8-27B\n"
                "base_model_relation: quantized\n"
                "pipeline_tag: image-text-to-text\n"
                "license: mit\n"
                "---\n"
                "# V100 FP6-Diamond Checkpoint\n",
                encoding="utf-8",
            )
            (d / "weights.safetensors").write_bytes(b"mock-safetensors-payload")
            (d / "SHA256SUMS").write_text(qa_gate.generate_sha256sums(d), encoding="utf-8")

            self.assertTrue(qa_gate.verify_sha256sums(d)["passed"])
            self.assertTrue(qa_gate.audit_tokenizer_json(d / "tokenizer.json", d / "tokenizer.json")["passed"])
            self.assertTrue(qa_gate.audit_hf_readme(d / "README.md")["passed"])

            # Tamper weight file -> SHA256SUMS catches mismatch
            (d / "weights.safetensors").write_bytes(b"tampered")
            self.assertFalse(qa_gate.verify_sha256sums(d)["passed"])

            # Non-null truncation -> tokenizer audit fails!
            tok_bad = {"version": "1.0", "truncation": {"max_length": 4096}, "padding": None}
            (d / "tokenizer.json").write_text(json.dumps(tok_bad), encoding="utf-8")
            self.assertFalse(qa_gate.audit_tokenizer_json(d / "tokenizer.json")["passed"])

            # Regression: YAML list-form base_model passes; path traversal in SHA256SUMS fails!
            (d / "README.md").write_text(
                "---\nbase_model:\n  - Qwen/Qwen3.8-27B\nbase_model_relation: quantized\n"
                "pipeline_tag: image-text-to-text\nlicense: mit\n---\n# Card\n",
                encoding="utf-8",
            )
            self.assertTrue(qa_gate.audit_hf_readme(d / "README.md")["passed"])
            (d / "SHA256SUMS").write_text("0" * 64 + "  ../escape.bin\n", encoding="utf-8")
            self.assertFalse(qa_gate.verify_sha256sums(d)["passed"])

            # Missing base_model_relation -> README audit fails!
            (d / "README.md").write_text(
                "---\nbase_model: Qwen/Qwen3.8-27B\npipeline_tag: text-generation\nlicense: mit\n---\n",
                encoding="utf-8",
            )
            self.assertFalse(qa_gate.audit_hf_readme(d / "README.md")["passed"])


# ---------------------------------------------------------------------------
# Suite 4: Strict Staged-Tree Hygiene & Positioning Gate
# ---------------------------------------------------------------------------
class TestPr7StagedTreeHygiene(unittest.TestCase):
    def test_zero_crlf_zero_banned_tokens_zero_leaks(self) -> None:
        # Assemble banned patterns programmatically so this test file contains zero raw banned literals
        banned_arch = re.compile(
            r"\b(?:"
            + "|".join(
                (
                    "sm" + "89",
                    "sm" + "90",
                    "h1" + "00",
                    "h2" + "00",
                    "ad" + "a",
                    "hop" + "per",
                    "ad" + "10[0-9]",
                )
            )
            + r")\b",
            re.IGNORECASE,
        )
        internal_tags = re.compile(r"\b(?:Q[1-9][0-9][a-z]?|M6[- ]?Lite)\b", re.IGNORECASE)
        host_leak = re.compile(r"\b" + "ws" + "1\b", re.IGNORECASE)
        path_leak = re.compile(
            r"(?:/" + "home/[A-Za-z0-9_.-]+|/" + "mnt/[a-z]/|"
            + r"[A-Za-z]:[/\\]" + "Users" + r"[/\\]"
            + r"|\b192\.168\.\d+\.\d+\b|\b10\.\d+\.\d+\.\d+\b)"
        )
        secret_leak = re.compile(
            r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b"
        )

        text_exts = {".asm", ".inc", ".py", ".md", ".txt", ".json", ".yml", ".yaml", ".sh"}
        violations: list[str] = []
        checked = 0

        pr7_files = [
            "engine/kernels/kernels_v100_ext_sm70.asm",
            "engine/qwen38/urc_df2_ring.inc",
            "engine/qwen38/serve_async_ttft.inc",
            "engine/qwen38/sampler_x86.inc",
            "engine/qwen38/frspec_special_pin.inc",
            "engine/qwen38/fast_divmod_x86.inc",
            "tools/vfp6_v2_codec.py",
            "tools/v100_ops_qa_gate.py",
            "tests/test_sampler_x86.py",
            "tests/test_v100_ext_upgrades.py",
        ]
        scan_paths = [PR7_ROOT / f for f in pr7_files if (PR7_ROOT / f).is_file()]
        for path in sorted(scan_paths):
            raw = path.read_bytes()
            rel = path.relative_to(PR7_ROOT).as_posix()
            checked += 1
            if b"\r\n" in raw:
                violations.append(f"CRLF line ending in {rel}")
            text = raw.decode("utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                for tag, rx in (
                    ("banned-arch", banned_arch),
                    ("internal-tag", internal_tags),
                    ("hostname", host_leak),
                    ("local-path-or-ip", path_leak),
                    ("secret", secret_leak),
                ):
                    m = rx.search(line)
                    if m:
                        violations.append(f"[{tag}] {rel}:{lineno}: matched {m.group(0)!r}")

        self.assertGreaterEqual(checked, 10)
        self.assertEqual(violations, [], "Hygiene violations:\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main(verbosity=2)
