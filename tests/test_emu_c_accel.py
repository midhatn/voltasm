#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bit-exact differential tests for the portable C99 SM70 emulator accelerator.

Compares the compiled C99 offline accelerator (toolchain/_emu_sm70_fast.so)
against the pure-Python reference oracle (VOLTASM_EMU_PURE_PY=1) bit-for-bit across:
  - Direct C99 vs pure-Python Volta V100 (2, 23, 0) HMMA.884 math (F32.F32, F32.F16, F16.F16)
  - All 7 bit-exact Volta SM70 MUFU SFU ROM ops (COS, SIN, EX2, LG2, RCP, RSQ, SQRT)
  - True single-rounded IEEE-754 FMA for DFMA, FFMA, and HFMA2
  - Full ISA + scoreboard + 32-bank SMEM conflict + ITS barrier execution
  - Cooperative _Warp / _step_warp execution parity
  - All hardware safety trap classes (UninitReg, MisalignedReg, OOB/MisalignedAddr,
    InvalidAddrSpace, Deadlock, ScoreboardHazard, DecodeError)
  - Real compiled production kernels from build/kernels_all_q38.o
  - Subclass fallback safety (Sm70Emulator._step_warp & GlobalMemory.read_bytes hooks)
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import random
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "toolchain"))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
from emu_sm70 import (  # noqa: E402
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
    _FAST_LIB,
    _INSTR_C_STRUCT,
    _f16_fma_u16,
    _f32_fma_u32,
    _f64_fma_u64,
    c_accel_active,
    c_accel_available,
    f32_to_u16,
    f32_to_u32,
    hmma_v100_dot4_f16,
    hmma_v100_dot4_f32,
    hmma_v100_dot4_f32_f16,
    load_elf_rodata_kernels,
    mufu_v100_f32,
)

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"


def _w(lo: int, hi: int) -> bytes:
    return struct.pack("<QQ", lo & 0xFFFFFFFFFFFFFFFF, hi & 0xFFFFFFFFFFFFFFFF)


def _ctrl(stall: int = 1, yld: int = 1, wr: int = 7, rd: int = 7, wait: int = 0) -> int:
    return (
        ((stall & 15) << 41)
        | ((yld & 1) << 45)
        | ((wr & 7) << 46)
        | ((rd & 7) << 49)
        | ((wait & 63) << 52)
    )


def _with_pure_py(flag: bool):
    """Context manager toggling VOLTASM_EMU_PURE_PY cleanly."""
    class _Ctx:
        def __enter__(self) -> None:
            self._old = os.environ.get("VOLTASM_EMU_PURE_PY")
            os.environ["VOLTASM_EMU_PURE_PY"] = "1" if flag else "0"

        def __exit__(self, *_exc: object) -> None:
            if self._old is None:
                os.environ.pop("VOLTASM_EMU_PURE_PY", None)
            else:
                os.environ["VOLTASM_EMU_PURE_PY"] = self._old

    return _Ctx()


@unittest.skipUnless(c_accel_available(), "requires compiled toolchain/_emu_sm70_fast.so")
class TestEmuSm70CAccelerator(unittest.TestCase):
    """Bit-exact differential tests between C99 accelerator and pure-Python oracle."""

    def test_abi_layout_and_pure_py_env_toggle(self) -> None:
        self.assertEqual(_INSTR_C_STRUCT.size, 72)
        with _with_pure_py(True):
            self.assertFalse(c_accel_active())
        with _with_pure_py(False):
            self.assertTrue(c_accel_active())

    def test_direct_hmma_v100_dot4_bit_exact_all_modes(self) -> None:
        assert _FAST_LIB is not None
        rng = random.Random(20260401)
        edge_h = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
            0x3C00, 0xBC00, 0x3E00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00,
        ]
        edge_f = [
            0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF,
            0x00800000, 0x3F800000, 0xBF800000, 0x40000000, 0x7F7FFFFF,
            0x7F800000, 0xFF800000, 0x7FC00000,
        ]

        # Live V100 silicon subnormal-FP16-c vectors for HMMA.884.F32.F16
        v100_sub_c = [
            ([0x0CB6, 0x1433, 0x158E, 0x8C85], [0x84CE, 0x8B77, 0x0728, 0x09CC], 0x831B, 0xB84766CA),
            ([0x8F49, 0x8B6B, 0x09E5, 0x8DEF], [0x152D, 0x9A92, 0x8A52, 0x03A8], 0x0261, 0x3818B594),
            ([0x1B33, 0x08CE, 0x8D85, 0x072C], [0x071E, 0x9379, 0x0C01, 0x8FA8], 0x802E, 0xB6305040),
            ([0x06D6, 0x098A, 0x835D, 0x831F], [0x1327, 0x0D30, 0x9574, 0x870F], 0x01E4, 0x37F3D434),
            ([0x9BC5, 0x9265, 0x91C7, 0x0B19], [0x0F2F, 0x971F, 0x1AB2, 0x096B], 0x0210, 0x37F26400),
        ]
        for av, bv, ch, exp in v100_sub_c:
            a_c = (ctypes.c_uint16 * 4)(*av)
            b_c = (ctypes.c_uint16 * 4)(*bv)
            got = _FAST_LIB.emu_hmma_v100_dot4(a_c, b_c, ch, 0, 1)
            self.assertEqual(got, exp)
            self.assertEqual(got, hmma_v100_dot4_f32_f16(av, bv, ch))

        for i in range(1500):
            if i < 250:
                av = [rng.choice(edge_h) for _ in range(4)]
                bv = [rng.choice(edge_h) for _ in range(4)]
                cf = rng.choice(edge_f)
                ch = rng.choice(edge_h)
            elif i < 750:
                # Subnormal / small-exponent cluster exercising min_exp_limit=-19 & denorm c
                av = [(rng.randint(0, 1) << 15) | rng.randint(0, 0x1FFF) for _ in range(4)]
                bv = [(rng.randint(0, 1) << 15) | rng.randint(0, 0x1FFF) for _ in range(4)]
                cf = (rng.randint(0, 1) << 31) | rng.randint(0, 0x42000000)
                ch = (rng.randint(0, 1) << 15) | rng.randint(0, 0x1FFF)
            else:
                av = [rng.getrandbits(16) for _ in range(4)]
                bv = [rng.getrandbits(16) for _ in range(4)]
                cf = rng.getrandbits(32)
                ch = rng.getrandbits(16)

            a_c = (ctypes.c_uint16 * 4)(*av)
            b_c = (ctypes.c_uint16 * 4)(*bv)
            self.assertEqual(
                _FAST_LIB.emu_hmma_v100_dot4(a_c, b_c, cf, 0, 0),
                hmma_v100_dot4_f32(av, bv, cf),
                f"F32.F32 mismatch i={i}",
            )
            self.assertEqual(
                _FAST_LIB.emu_hmma_v100_dot4(a_c, b_c, ch, 0, 1),
                hmma_v100_dot4_f32_f16(av, bv, ch),
                f"F32.F16 mismatch i={i}",
            )
            self.assertEqual(
                _FAST_LIB.emu_hmma_v100_dot4(a_c, b_c, ch, 1, 1),
                hmma_v100_dot4_f16(av, bv, ch),
                f"F16.F16 mismatch i={i}",
            )

    def test_direct_mufu_all_7_ops_bit_exact(self) -> None:
        assert _FAST_LIB is not None
        rng = random.Random(20260402)
        edges = [
            0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF,
            0x00800000, 0x80800000, 0x3E800000, 0xBE800000, 0x3F000000, 0xBF000000,
            0x3F7FFFFF, 0x3F800000, 0x3F800001, 0xBF800000, 0x3FFFFFFF, 0x40000000,
            0xC2FC0000, 0xC2FC0001, 0x42FFFFFF, 0x43000000, 0x7E800000, 0x7E800001,
            0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000,
            0x7F800001, 0x7FFFFFFF, 0xFFFFFFFF,
        ]
        out = ctypes.c_uint32(0)
        for subop in (0, 1, 2, 3, 4, 5, 8):
            samples = list(edges) + [rng.getrandbits(32) for _ in range(1000)]
            for x_u in samples:
                rc = _FAST_LIB.emu_mufu_v100_f32(subop, x_u, ctypes.byref(out))
                self.assertEqual(rc, 0)
                self.assertEqual(
                    out.value,
                    mufu_v100_f32(subop, x_u),
                    f"MUFU subop={subop} x={x_u:#010x}",
                )
        self.assertNotEqual(_FAST_LIB.emu_mufu_v100_f32(15, 0x3F800000, ctypes.byref(out)), 0)

    def test_direct_single_rounded_fma_dfma_ffma_hfma2_bit_exact(self) -> None:
        assert _FAST_LIB is not None
        rng = random.Random(20260403)

        # Double-rounding traps & cancellation cases
        d2u = lambda x: struct.unpack("<Q", struct.pack("<d", x))[0]
        dfma_edges = [
            (d2u(1.0 + 2**-52), d2u(1.0 - 2**-52), d2u(-1.0)),
            (d2u(1.0 + 2**-27), d2u(1.0 + 2**-27), d2u(-1.0)),
            (d2u(1e308), d2u(2.0), d2u(-1e308)),
            (0x8000000000000000, d2u(1.0), 0x8000000000000000),
            (0x0000000000000000, 0x7FF0000000000000, d2u(1.0)),
            (0x7FF0000000000000, d2u(1.0), 0xFFF0000000000000),
        ]
        for a, b, c in dfma_edges + [
            (rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64)) for _ in range(500)
        ]:
            self.assertEqual(
                _FAST_LIB.emu_f64_fma_u64(a, b, c),
                _f64_fma_u64(a, b, c),
                f"DFMA a={a:#018x} b={b:#018x} c={c:#018x}",
            )

        ffma_edges = [
            (f32_to_u32((2.0**-12) * (1.0 + 2.0**-15)), f32_to_u32((2.0**-12) * (1.0 - 2.0**-15)), 0x3F800001),
            (f32_to_u32(1.0 + 2**-23), f32_to_u32(1.0 - 2**-23), f32_to_u32(-1.0)),
            (f32_to_u32(3.0e38), f32_to_u32(2.0), f32_to_u32(-3.0e38)),
            (f32_to_u32(-(2.0**-100)), f32_to_u32(2.0**-100), 0),
            (0x80000000, 0x3F800000, 0x80000000),
            (0x7F800000, 0x00000000, 0x3F800000),
        ]
        for a, b, c in ffma_edges + [
            (rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)) for _ in range(500)
        ]:
            self.assertEqual(
                _FAST_LIB.emu_f32_fma_u32(a, b, c),
                _f32_fma_u32(a, b, c),
                f"FFMA a={a:#010x} b={b:#010x} c={c:#010x}",
            )

        hfma_edges = [
            (0x0001, 0x0001, 0x7BFF),
            (0x0001, 0x0001, 0xFBFF),
            (0x8001, 0x0001, 0x7BFF),
            (0x0001, 0x0001, 0x3C00),
            (0x8001, 0x0001, 0x3C00),
            (0x0001, 0x0001, 0x8000),
            (0x8001, 0x0001, 0x0000),
            (f32_to_u16(112.0), f32_to_u16(439.0), 0x0000),
            (f32_to_u16(112.0), f32_to_u16(439.0), 0x0001),
            (0x5C01, 0x5A00, 0x0000),
            (0x5C01, 0x5A00, 0x8001),
            (0x3C01, 0x3BFF, f32_to_u16(-1.0)),
            (0x7BFF, f32_to_u16(2.0), 0xFBFF),
            (0x7C00, 0x0000, 0x3C00),
            (0x7C00, 0x3C00, 0xFC00),
        ]
        for a, b, c in hfma_edges + [
            (rng.getrandbits(16), rng.getrandbits(16), rng.getrandbits(16)) for _ in range(1500)
        ]:
            self.assertEqual(
                _FAST_LIB.emu_f16_fma_u16(a, b, c),
                _f16_fma_u16(a, b, c),
                f"HFMA2 a={a:#06x} b={b:#06x} c={c:#06x}",
            )

    def test_sass_kernel_isa_bank_conflicts_and_scoreboard_parity(self) -> None:
        out_va = 0x50_0000_0000
        atom_va = 0x50_0010_0000

        # Build a rich multi-warp SM70 kernel exercising MUFU, DFMA/FFMA/HFMA2, SHFL, VOTE,
        # ATOMG, BAR.SYNC, SMEM bank conflicts, and scoreboard waits.
        code = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_TID.X | wr=0 stall=4",
                    "S2R R1, SR_LANEID | wr=1 stall=4",
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                    "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x168] | stall=2",
                    "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x16c] | stall=2",
                    "I2F.F64.U32 R8, R0 | wait=1 wr=0 stall=4",
                    "IMAD.MOV.U32 R10, RZ, RZ, 0x33333333 | stall=2",
                    "IMAD.MOV.U32 R11, RZ, RZ, 0x3ff33333 | stall=2",
                    "DFMA R12, R8, R10, R8 | wait=1 stall=9",
                    "F2F.F32.F64 R14, R12 | wr=0 stall=4",
                    "MUFU.RSQ R15, R14 | wait=1 wr=0 stall=4",
                    "MUFU.EX2 R16, R15 | wait=1 wr=0 stall=4",
                    "MUFU.LG2 R17, R16 | wait=1 wr=0 stall=4",
                    "MUFU.RCP R18, R17 | wait=1 wr=0 stall=4",
                    "MUFU.SIN R19, R18 | wait=1 wr=0 stall=4",
                    "MUFU.COS R20, R19 | wait=1 wr=0 stall=4",
                    "FFMA R21, R19, R20, R15 | wait=1 stall=4",
                    "SHFL.BFLY PT, R22, R21, 0x1, 0x1f | wr=0 stall=4",
                    "FADD R23, R21, R22 | wait=1 stall=4",
                    # 2-way SMEM bank conflicts (stride 64 bytes = 16 words)
                    "IMAD.U32 R24, R0, 0x40, RZ | wait=2 stall=6",
                    "STS [R24], R23 | rd=0 stall=4",
                    "BAR.SYNC 0x0 | wait=1 stall=6",
                    "LDS R25, [R24] | wr=0 stall=4",
                    "IMAD.MOV.U32 R26, RZ, RZ, 0x3c013801 | stall=2",
                    "IMAD.MOV.U32 R27, RZ, RZ, 0x4001bc01 | stall=2",
                    "HFMA2 R28, R26, R27, R26 | stall=4",
                    "LOP3.LUT R29, R25, R28, R0, 0x96, !PT | wait=1 stall=4",
                    "IMAD.MOV.U32 R30, RZ, RZ, 0x1 | stall=2",
                    "ATOMG.E.ADD.STRONG.GPU PT, R31, [R4], R30 | wr=0 stall=4",
                    "IMAD.WIDE.U32 R6, R0, 0x4, R2 | wait=1 stall=6",
                    "STG.E.SYS [R6], R29 | stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )

        def _run_once(pure_py: bool):
            with _with_pure_py(pure_py):
                gmem = GlobalMemory()
                gmem.map_region(out_va, 64 * 4, name="out")
                gmem.map_region(atom_va, struct.pack("<I", 7), name="atom")
                cbuf = ConstantMemory()
                cbuf.write_u64(0x160, out_va)
                cbuf.write_u64(0x168, atom_va)
                sim = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, smem_size=8192, check_scoreboard=True)
                smem, st = sim.run_cta(block=(64, 1, 1), ctaid=(0, 0, 0))
                return gmem.read_raw(out_va, 64 * 4), gmem.read_raw(atom_va, 4), bytes(smem.data), st

        out_py, atom_py, smem_py, st_py = _run_once(True)
        out_c, atom_c, smem_c, st_c = _run_once(False)
        self.assertEqual(out_c, out_py)
        self.assertEqual(atom_c, atom_py)
        self.assertEqual(smem_c, smem_py)
        self.assertEqual(st_c, st_py)
        self.assertGreater(st_c.smem_bank_conflicts, 0)
        self.assertEqual(st_c.bar_syncs, 1)

    def test_step_warp_cooperative_parity(self) -> None:
        out_va = 0x52_0000_0000
        code = codec.assemble(
            "\n".join(
                [
                    "S2R R0, SR_TID.X | wr=0 stall=4",
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2",
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2",
                    "IMAD.U32 R4, R0, 0x4, RZ | wait=1 stall=6",
                    "STS [R4], R0 | rd=0 stall=4",
                    "BAR.SYNC 0x0 | wait=1 stall=6",
                    "IADD3 R5, R0, 0x1, RZ | stall=4",
                    "LOP3.LUT R5, R5, 0x3f, RZ, 0xc0, !PT | stall=4",
                    "IMAD.U32 R6, R5, 0x4, RZ | stall=6",
                    "LDS R7, [R6] | wr=0 stall=4",
                    "IMAD.WIDE.U32 R8, R0, 0x4, R2 | wait=1 stall=6",
                    "STG.E.SYS [R8], R7 | stall=4",
                    "EXIT | stall=5",
                ]
            ),
            arch="SM70",
        )

        def _run_coop(pure_py: bool):
            with _with_pure_py(pure_py):
                gmem = GlobalMemory()
                gmem.map_region(out_va, 64 * 4, name="out")
                cbuf = ConstantMemory()
                cbuf.write_u64(0x160, out_va)
                sim = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, smem_size=4096, check_scoreboard=True)
                smem = SharedMemory(4096)
                warps = [
                    emu_sm70._Warp(w, [(w * 32 + l, 0, 0) for l in range(32)], (0, 0, 0), 0)
                    for w in range(2)
                ]
                stats = emu_sm70.EmuStats()
                while not all(w.all_done() for w in warps):
                    prog = False
                    for w in warps:
                        if w.all_done() or w.at_cta_bar():
                            continue
                        if sim._step_warp(w, smem, stats):
                            prog = True
                    if not prog:
                        for w in warps:
                            for l in w.lanes:
                                if l.state == emu_sm70.ST_WAIT_BAR:
                                    l.state = emu_sm70.ST_RUN
                                    l.wait_bar = -1
                                    l.pc += 16
                        stats.bar_syncs += 1
                stats.smem_transactions = smem.transactions
                stats.smem_bank_conflicts = smem.bank_conflicts
                stats.smem_max_way = smem.max_way
                return gmem.read_raw(out_va, 64 * 4), stats

        out_py, st_py = _run_coop(True)
        out_c, st_c = _run_coop(False)
        self.assertEqual(out_c, out_py)
        self.assertEqual(st_c, st_py)
        self.assertEqual(struct.unpack("<64I", out_c), tuple((i + 1) & 63 for i in range(64)))

    def test_all_trap_classes_match_pure_python(self) -> None:
        va = 0x70_0000_0000
        gmem = GlobalMemory()
        gmem.map_region(va, 16, name="small")
        cbuf = ConstantMemory()
        cbuf.write_u64(0x160, va)

        cases = [
            (UninitRegError, codec.assemble("IADD3 R0, R7, RZ, RZ | stall=4\nEXIT | stall=5\n", arch="SM70"), False),
            (UninitRegError, codec.assemble("@P3 EXIT | stall=5\nEXIT | stall=5\n", arch="SM70"), False),
            (MisalignedRegError, codec.assemble("CS2R R5, SRZ | stall=2\nEXIT | stall=5\n", arch="SM70"), False),
            (
                OOBMemoryError,
                codec.assemble(
                    "S2R R0, SR_LANEID | wr=0 stall=4\n"
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
                    "IMAD.WIDE.U32 R4, R0, 0x4, R2 | wait=1 stall=6\n"
                    "STG.E.SYS [R4], R0 | stall=4\nEXIT | stall=5\n",
                    arch="SM70",
                ),
                False,
            ),
            (
                MisalignedAddrError,
                codec.assemble(
                    "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
                    "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
                    "LDG.E.SYS R6, [R2+0x2] | wr=0 stall=4\nEXIT | wait=1 stall=5\n",
                    arch="SM70",
                ),
                False,
            ),
            (
                InvalidAddrSpaceError,
                codec.assemble(
                    "IMAD.MOV.U32 R4, RZ, RZ, c[0x0][0x160] | stall=2\n"
                    "IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x164] | stall=2\n",
                    arch="SM70",
                )
                + _w(0x00000004_04007981, 0x0C1E1900 | _ctrl(4))
                + codec.assemble("EXIT | stall=5\n", arch="SM70"),
                False,
            ),
            (
                DeadlockError,
                codec.assemble("loop: NOP | stall=1\nBRA loop | stall=5\n", arch="SM70"),
                False,
            ),
            (
                ScoreboardHazardError,
                codec.assemble("S2R R0, SR_LANEID | wr=0 stall=4\nIADD3 R1, R0, RZ, RZ | stall=4\nEXIT | stall=5\n", arch="SM70"),
                True,
            ),
            (
                ScoreboardHazardError,
                codec.assemble("S2R R0, SR_LANEID | wr=6 stall=4\nEXIT | stall=5\n", arch="SM70"),
                True,
            ),
        ]

        for exc_cls, prog, chk_sb in cases:
            for pure_py in (True, False):
                with _with_pure_py(pure_py):
                    with self.assertRaises(exc_cls, msg=f"exc={exc_cls.__name__} pure_py={pure_py}"):
                        Sm70Emulator(
                            prog, gmem=gmem, cbuf=cbuf, max_steps=64, check_scoreboard=chk_sb
                        ).run_cta(block=(32, 1, 1))

    def test_subclass_hooks_preserved_with_c_accel_enabled(self) -> None:
        out_va = 0x55_0000_0000
        code = codec.assemble(
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=2\n"
            "IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x164] | stall=2\n"
            "LDG.E.SYS R4, [R2] | wr=0 stall=4\n"
            "STG.E.SYS [R2], R4 | wait=1 stall=4\n"
            "EXIT | stall=5\n",
            arch="SM70",
        )

        class _HookGmem(GlobalMemory):
            def __init__(self) -> None:
                super().__init__()
                self.reads = 0

            def read_bytes(self, addr: int, nbytes: int, ctx: str = "global") -> bytes:
                self.reads += 1
                return super().read_bytes(addr, nbytes, ctx)

        class _HookEmu(Sm70Emulator):
            def __init__(self, *a, **kw) -> None:
                super().__init__(*a, **kw)
                self.hooked_steps = 0

            def _step_warp(self, warp, smem, stats):
                self.hooked_steps += 1
                return super()._step_warp(warp, smem, stats)

        with _with_pure_py(False):
            gm = _HookGmem()
            gm.map_region(out_va, struct.pack("<I", 0x12345678))
            cb = ConstantMemory()
            cb.write_u64(0x160, out_va)
            Sm70Emulator(code, gmem=gm, cbuf=cb).run_grid(grid=(1, 1, 1), block=(1, 1, 1))
            self.assertEqual(gm.reads, 1)

            gm2 = GlobalMemory()
            gm2.map_region(out_va, struct.pack("<I", 0x12345678))
            he = _HookEmu(code, gmem=gm2, cbuf=cb)
            he.run_grid(grid=(1, 1, 1), block=(1, 1, 1))
            self.assertGreater(he.hooked_steps, 0)

    @unittest.skipUnless(OBJ_PATH.is_file(), "requires build/kernels_all_q38.o")
    def test_real_production_kernels_bit_exact_vs_pure_python(self) -> None:
        kernels = load_elf_rodata_kernels(OBJ_PATH)

        # 1. k_gemm_f16_64x64_sm70 (4-warp HMMA.884 + XOR-swizzled SMEM + BAR.SYNC + scoreboard)
        rng = random.Random(42)
        m_dim, b_dim, k_dim, ld_y = 40, 17, 64, 64
        w_h = [f32_to_u16((rng.random() - 0.5) * 2.0) for _ in range(m_dim * k_dim)]
        x_h = [f32_to_u16((rng.random() - 0.5) * 2.0) for _ in range(b_dim * k_dim)]
        y_va, w_va, x_va, st_va = 0xA0_0000_0000, 0xA0_0010_0000, 0xA0_0020_0000, 0xA0_0030_0000

        def _run_gemm(pure_py: bool):
            with _with_pure_py(pure_py):
                gm = GlobalMemory()
                gm.map_region(y_va, b_dim * ld_y * 4, name="Y")
                gm.map_region(w_va, struct.pack(f"<{len(w_h)}H", *w_h), readonly=True, name="W")
                gm.map_region(x_va, struct.pack(f"<{len(x_h)}H", *x_h), readonly=True, name="X")
                stb = bytearray(32)
                struct.pack_into("<I", stb, 16, b_dim)
                gm.map_region(st_va, stb, readonly=True, name="st")
                cb = ConstantMemory()
                cb.write_u64(0x160, y_va)
                cb.write_u64(0x168, w_va)
                cb.write_u64(0x170, x_va)
                cb.write_u64(0x178, st_va)
                cb.write_u32(0x180, m_dim)
                cb.write_u32(0x184, k_dim)
                cb.write_u32(0x188, k_dim * 2)
                cb.write_u32(0x18C, 0)
                cb.write_u32(0x190, ld_y)
                cb.write_u32(0x194, 0)
                st = Sm70Emulator(
                    kernels["k_gemm_f16_64x64_sm70"].code,
                    gmem=gm, cbuf=cb, smem_size=16384, check_scoreboard=True,
                ).run_grid(grid=(1, 1, 1), block=(128, 1, 1))
                return gm.read_raw(y_va, b_dim * ld_y * 4), st

        g_py, st_py = _run_gemm(True)
        g_c, st_c = _run_gemm(False)
        self.assertEqual(g_c, g_py)
        self.assertEqual(st_c, st_py)

        # 2. k_rmsnorm_swiglu_heads_f16_q38 (MUFU.RSQ/EX2/RCP + SHFL.BFLY + FFMA + F2F)
        batch_b, n_heads_run, stride_row = 2, 2, 3072
        out_va, y_va2, z_va, w_va2, state_va = (
            0x40_0000_0000, 0x40_0010_0000, 0x40_0020_0000, 0x40_0030_0000, 0x40_0040_0000
        )
        y_vals = [0.0] * (batch_b * stride_row)
        z_vals = [0.0] * (batch_b * stride_row)
        w_vals = [0.75 + 0.005 * ((i * 7) % 31) for i in range(128)]
        for t in range(batch_b):
            for vh in range(n_heads_run):
                for j in range(128):
                    idx = t * stride_row + vh * 128 + j
                    y_vals[idx] = math.sin(0.13 * (idx + 1)) * 1.5
                    z_vals[idx] = math.cos(0.09 * (idx + 3)) * 2.0

        def _run_rms(pure_py: bool):
            with _with_pure_py(pure_py):
                gm = GlobalMemory()
                gm.map_region(out_va, batch_b * stride_row * 2)
                gm.map_region(y_va2, struct.pack(f"<{len(y_vals)}f", *y_vals), readonly=True)
                gm.map_region(z_va, struct.pack(f"<{len(z_vals)}f", *z_vals), readonly=True)
                gm.map_region(w_va2, struct.pack(f"<{len(w_vals)}f", *w_vals), readonly=True)
                sb = bytearray(32)
                struct.pack_into("<I", sb, 16, batch_b)
                gm.map_region(state_va, sb, readonly=True)
                cb = ConstantMemory()
                cb.write_u64(0x160, out_va)
                cb.write_u64(0x168, y_va2)
                cb.write_u64(0x170, z_va)
                cb.write_u64(0x178, w_va2)
                cb.write_u64(0x180, state_va)
                st = Sm70Emulator(
                    kernels["k_rmsnorm_swiglu_heads_f16_q38"].code,
                    gmem=gm, cbuf=cb, check_scoreboard=True,
                ).run_grid(grid=(n_heads_run, batch_b, 1), block=(32, 1, 1))
                return gm.read_raw(out_va, batch_b * stride_row * 2), st

        r_py, rst_py = _run_rms(True)
        r_c, rst_c = _run_rms(False)
        self.assertEqual(r_c, r_py)
        self.assertEqual(rst_c, rst_py)


if __name__ == "__main__":
    unittest.main()
