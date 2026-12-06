#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit and adversarial tests for toolchain/qmd_ampere.py.

Verifies:
  - Multi-word MW(hi:lo) bitfield pack/unpack across 32-bit word boundaries.
  - Zero field bit-overlap across V03_FIELDS (NVC7C0_QMDV03_00) and V02_FIELDS.
  - Bit-exact NVC7C0_QMDV03_00 (SM80/SM86) pack/unpack/pretty-print against
    NVIDIA clc7c0qmd.h dword offsets and ewokos/kuda/qmd.c.
  - Bit-exact NVC3C0_QMDV02_02 (SM70) pack/unpack matching voltasm's
    engine/driver/nvrm_consts.inc constants verbatim.
  - Hardware reg_count >= max_gpr + 3 guard (preventing warp_esr 0xd OOR_REG).
  - gv100_get_hw_smem_sizes (kb//4)+1 encoder across SM70/SM80/SM86/SM87.
  - Zero-stall release0 16B PTIMER + release1 semaphore ring parser.
  - warp_esr[15:0] enum decoder (explicitly rejecting bitmask misreading).
  - Minimal NVK Ampere 0xC7C0 pushbuffer emitter, decoder, and SLM formula.
  - Randomized lossless pack -> unpack -> pack fuzzing on both QMD versions.
"""

from __future__ import annotations

import random
from pathlib import Path
import struct
import sys
import unittest

STAGE_ROOT = Path(__file__).resolve().parents[1]
if str(STAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(STAGE_ROOT))

from toolchain.qmd_ampere import (
    AMPERE_COMPUTE_B,
    CWD_MEMBAR_L1_MEMBAR,
    CWD_MEMBAR_L1_SYSMEMBAR,
    DEP_ACTION_DECREMENT_DEPENDENCE,
    DEP_ACTION_INVALIDATE_COPY_SCHEDULE,
    MAX_DECLARED_REGS,
    MAX_USABLE_GPR,
    MEMBAR_FE_NONE,
    MEMBAR_FE_SYSMEMBAR,
    NVC7C0_SEND_PCAS_A,
    NVC7C0_SEND_SIGNALING_PCAS2_B,
    NVC7C0_SET_OBJECT,
    NVC7C0_SET_SHADER_LOCAL_MEMORY_A,
    NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A,
    NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A,
    NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A,
    NVC7C0_WAIT_FOR_IDLE,
    PCAS2_ACTION_INVALIDATE_COPY_SCHEDULE,
    QMD_NUM_DWORDS,
    QMD_SIZE_BYTES,
    REL_STRUCT_FOUR_WORDS,
    REL_STRUCT_ONE_WORD,
    REL_STRUCT_TWO_WORDS,
    SUBCH_COMPUTE,
    SUBCH_GPFIFO,
    V02_FIELDS,
    V03_FIELDS,
    QmdV02_02,
    QmdV03_00,
    ConstantBufferDesc,
    QmdValidationError,
    ReleaseDesc,
    build_ampere_compute_pushbuffer,
    calc_slm_non_throttled_per_tpc,
    configure_ptimer_profiling,
    decode_pushbuffer,
    decode_warp_esr,
    get_mw,
    gv100_get_hw_smem_sizes,
    hw_to_smem_kb,
    nvm_inc_header,
    pack_ptimer_record,
    parse_ptimer_record,
    parse_ptimer_ring,
    required_reg_count,
    set_mw,
    smem_kb_to_hw,
    validate_reg_count,
)


class TestMultiWordPrimitives(unittest.TestCase):
    def test_mw_single_word_and_cross_word_straddle(self) -> None:
        w = [0] * QMD_NUM_DWORDS
        # Straddles DW17 (bits 544..575) and DW18 (bits 576..607)
        set_mw(w, 581, 570, 0xABC)
        self.assertEqual(get_mw(w, 581, 570), 0xABC)
        # Adjacent bits untouched
        self.assertEqual(get_mw(w, 569, 560), 0)
        self.assertEqual(get_mw(w, 591, 582), 0)
        # 49-bit field spanning 2 dwords
        set_mw(w, 1584, 1536, 0x1_2345_6789_ABCD)
        self.assertEqual(get_mw(w, 1584, 1536), 0x1_2345_6789_ABCD)
        self.assertEqual(w[48], 0x6789_ABCD)
        self.assertEqual(w[49], 0x1_2345)

    def test_mw_rejects_overflow_and_invalid_bounds(self) -> None:
        w = [0] * QMD_NUM_DWORDS
        with self.assertRaises(QmdValidationError):
            set_mw(w, 133, 128, 0x40)  # 6-bit max is 0x3f
        with self.assertRaises(QmdValidationError):
            set_mw(w, 133, 128, -1)
        with self.assertRaises(ValueError):
            set_mw(w, 100, 101, 0)
        with self.assertRaises(ValueError):
            get_mw(w, 2048, 2040)

    def test_v03_and_v02_field_maps_have_zero_bit_overlaps(self) -> None:
        for table_name, table in (("V03_FIELDS", V03_FIELDS), ("V02_FIELDS", V02_FIELDS)):
            claimed: dict[int, str] = {}
            for name, (hi, lo) in table.items():
                self.assertGreaterEqual(lo, 0, f"{table_name}.{name}")
                self.assertGreaterEqual(hi, lo, f"{table_name}.{name}")
                self.assertLess(hi, QMD_NUM_DWORDS * 32, f"{table_name}.{name}")
                for bit in range(lo, hi + 1):
                    self.assertNotIn(
                        bit,
                        claimed,
                        f"{table_name}: bit {bit} overlaps between {claimed.get(bit)} and {name}",
                    )
                    claimed[bit] = name
            # Also check cbuf valid bits (640..647) and cbuf descriptors (1024..1535)
            for i in range(8):
                self.assertNotIn(640 + i, claimed, f"{table_name}: cbuf valid {i} overlaps")
                for b in range(1024 + 64 * i, 1088 + 64 * i):
                    self.assertNotIn(b, claimed, f"{table_name}: cbuf[{i}] bit {b} overlaps")


class TestRegGuardAndSmemCarveout(unittest.TestCase):
    def test_reg_count_max_gpr_plus_3_guard(self) -> None:
        self.assertEqual(required_reg_count(0), 3)
        self.assertEqual(required_reg_count(54), 57)
        self.assertEqual(required_reg_count(MAX_USABLE_GPR), MAX_DECLARED_REGS)
        self.assertEqual(validate_reg_count(57, max_gpr=54), 57)
        self.assertEqual(validate_reg_count(64, max_gpr=54), 64)

        # Rejects max_gpr + 1 and max_gpr + 2 (would fault warp_esr 0xd OOR_REG)
        with self.assertRaises(QmdValidationError):
            validate_reg_count(55, max_gpr=54)
        with self.assertRaises(QmdValidationError):
            validate_reg_count(56, max_gpr=54)
        with self.assertRaises(QmdValidationError):
            required_reg_count(253)
        with self.assertRaises(QmdValidationError):
            validate_reg_count(256)

    def test_gv100_hw_smem_sizes_across_volta_and_ampere(self) -> None:
        self.assertEqual(smem_kb_to_hw(0), 1)
        self.assertEqual(smem_kb_to_hw(64), 0x11)
        self.assertEqual(smem_kb_to_hw(96), 0x19)
        self.assertEqual(smem_kb_to_hw(100), 26)
        self.assertEqual(smem_kb_to_hw(164), 42)
        for kb in (0, 8, 16, 32, 64, 96, 100, 132, 164):
            self.assertEqual(hw_to_smem_kb(smem_kb_to_hw(kb)), kb)

        # SM70: 128 threads = 4 warps -> 64/4 = 16 CTAs/SM; 4 KiB/CTA -> 64 KiB target
        c70 = gv100_get_hw_smem_sizes(4096, 128, arch="SM70")
        self.assertEqual(c70.min_kb, 8)
        self.assertEqual(c70.target_kb, 64)
        self.assertEqual(c70.max_kb, 96)
        self.assertEqual((c70.min_hw, c70.target_hw, c70.max_hw), (3, 0x11, 0x19))

        # SM70 uniform 64 KiB carveout (eliminates inter-QMD repartitioning stalls)
        c70_u = gv100_get_hw_smem_sizes(1024, 256, arch="SM70", uniform_carveout_kb=64)
        self.assertEqual((c70_u.min_hw, c70_u.target_hw, c70_u.max_hw), (0x11, 0x11, 0x19))

        # SM80: up to 164 KiB carveout
        c80 = gv100_get_hw_smem_sizes(128 * 1024, 256, arch="SM80")
        self.assertEqual(c80.min_kb, 132)
        self.assertEqual(c80.target_kb, 132)
        self.assertEqual(c80.max_kb, 164)
        self.assertEqual((c80.min_hw, c80.target_hw, c80.max_hw), (34, 34, 42))

        # SM86: 48 warps/SM, max 100 KiB
        c86 = gv100_get_hw_smem_sizes(16 * 1024, 256, arch="SM86")
        self.assertEqual(c86.min_kb, 16)
        self.assertEqual(c86.target_kb, 100)  # 48/8=6 CTAs * 16 KiB = 96 KiB -> 100 KiB
        self.assertEqual(c86.max_kb, 100)
        self.assertEqual((c86.min_hw, c86.target_hw, c86.max_hw), (5, 26, 26))

        # SM87: 48 warps/SM, max 164 KiB
        c87 = gv100_get_hw_smem_sizes(160 * 1024, 256, arch="SM87")
        self.assertEqual((c87.min_kb, c87.max_kb, c87.max_hw), (164, 164, 42))

    def test_gv100_smem_negative_validation(self) -> None:
        with self.assertRaises(QmdValidationError):
            gv100_get_hw_smem_sizes(101 * 1024, 128, arch="SM86")  # exceeds 100 KiB
        with self.assertRaises(QmdValidationError):
            gv100_get_hw_smem_sizes(1024, 128, arch="SM60")  # unsupported arch
        with self.assertRaises(QmdValidationError):
            gv100_get_hw_smem_sizes(1024, 0, arch="SM86")
        with self.assertRaises(QmdValidationError):
            gv100_get_hw_smem_sizes(1024, 2048, arch="SM86")
        with self.assertRaises(QmdValidationError):
            gv100_get_hw_smem_sizes(32 * 1024, 128, arch="SM70", uniform_carveout_kb=16)
        with self.assertRaises(QmdValidationError):
            smem_kb_to_hw(6)  # not multiple of 4
        with self.assertRaises(QmdValidationError):
            hw_to_smem_kb(0)


class TestQmdV03Ampere(unittest.TestCase):
    def test_v03_bit_exact_layout_and_roundtrip(self) -> None:
        q = QmdV03_00(
            grid=(128, 4, 2),
            block=(256, 1, 1),
            program_address=0x0000_0040_1234_5600,
            register_count=57,
            max_gpr=54,
            barrier_count=2,
            sass_version=0x86,
            dependence_counter=3,
            local_mem_low_size=4096,
            local_mem_high_size=0,
            debug_id=0x11223344_55667788,
        )
        q.set_smem_auto(16384, arch="SM86")
        q.set_cbuf(0, 0x0000_0010_0002_0000, 0x1000, invalidate=True)
        q.set_cbuf(2, 0x0000_0020_ABCD_EF00, 0x0400, invalidate=False)
        q.set_dependent(0x0000_0010_0005_0100, action=DEP_ACTION_DECREMENT_DEPENDENCE, prefetch=True)
        configure_ptimer_profiling(
            q,
            ts_record_va=0x0000_0010_0008_0020,
            ts_payload=0xCAFE0001,
            sem_va=0x0000_0010_0009_0004,
            sem_payload=42,
        )

        raw = q.pack()
        self.assertEqual(len(raw), QMD_SIZE_BYTES)
        w = list(struct.unpack(f"<{QMD_NUM_DWORDS}I", raw))

        # Verify raw hardware dwords directly against clc7c0qmd.h
        self.assertEqual(w[4] & 0x7F, 0x7F)  # GROUP_ID=0x3f | SM_GLOBAL_CACHING=1
        self.assertEqual((w[4] >> 14) & 0xFFFF, 3)  # DEPENDENCE_COUNTER MW(157:142)
        self.assertEqual(w[12], 128)  # CTA_RASTER_WIDTH MW(415:384)
        self.assertEqual(w[13] & 0xFFFF, 4)  # CTA_RASTER_HEIGHT MW(431:416)
        self.assertEqual(w[14] & 0xFFFF, 2)  # CTA_RASTER_DEPTH MW(463:448)
        self.assertEqual(w[15], 0x0000_0010_0005_0100 >> 8)  # DEPENDENT_QMD0_POINTER
        self.assertEqual(w[16] & 1, 1)  # DEPENDENT_QMD0_ENABLE MW(512:512)
        self.assertEqual((w[16] >> 1) & 7, DEP_ACTION_DECREMENT_DEPENDENCE)  # MW(515:513)
        self.assertEqual((w[16] >> 4) & 1, 1)  # PREFETCH MW(516:516)
        self.assertEqual(w[17] & 0x3FFFF, 16384)  # SHARED_MEMORY_SIZE MW(561:544)
        self.assertEqual(w[18] & 0xFF, 0x30)  # major=3, minor=0 -> 0x30
        self.assertEqual((w[18] >> 16) & 0xFFFF, 256)  # CTA_THREAD_DIMENSION0
        self.assertEqual(w[20] & 0xFF, (1 << 0) | (1 << 2))  # cbuf 0 and 2 valid
        self.assertEqual((w[20] >> 8) & 0x1FF, 57)  # REGISTER_COUNT_V MW(656:648)
        self.assertEqual(w[24], 0x0008_0020)  # RELEASE0_ADDRESS_LOWER MW(799:768)
        self.assertEqual(w[25] & 0xFF, 0x10)  # RELEASE0_ADDRESS_UPPER MW(807:800)
        self.assertEqual((w[25] >> 23) & 1, 1)  # RELEASE0_ENABLE MW(823:823)
        self.assertEqual((w[25] >> 30) & 3, REL_STRUCT_FOUR_WORDS)  # MW(831:830)
        self.assertEqual(w[26], 0xCAFE0001)  # RELEASE0_PAYLOAD_LOWER
        self.assertEqual(w[28], 0x0009_0004)  # RELEASE1_ADDRESS_LOWER
        self.assertEqual((w[29] >> 23) & 1, 1)  # RELEASE1_ENABLE
        self.assertEqual((w[29] >> 30) & 3, REL_STRUCT_ONE_WORD)
        self.assertEqual(w[30], 42)  # RELEASE1_PAYLOAD_LOWER
        self.assertEqual(w[48], 0x1234_5600)  # PROGRAM_ADDRESS_LOWER
        self.assertEqual(w[49] & 0x1FFFF, 0x40)  # PROGRAM_ADDRESS_UPPER
        self.assertEqual((w[51] >> 24) & 0xFF, 0x86)  # SASS_VERSION MW(1663:1656)
        self.assertEqual(w[62], 0x11223344)  # DEBUG_ID_UPPER
        self.assertEqual(w[63], 0x55667788)  # DEBUG_ID_LOWER

        # Lossless unpack & byte-identical re-pack
        q2 = QmdV03_00.unpack(raw)
        self.assertEqual(q2.pack(), raw)
        self.assertEqual(q2.grid, (128, 4, 2))
        self.assertEqual(q2.block, (256, 1, 1))
        self.assertEqual(q2.register_count, 57)
        self.assertEqual(q2.program_address, 0x0000_0040_1234_5600)
        self.assertEqual(q2.dependent_qmd0_addr, 0x0000_0010_0005_0100)
        self.assertEqual(q2.dependent_qmd0_action, DEP_ACTION_DECREMENT_DEPENDENCE)
        self.assertTrue(q2.cbufs[0].valid and q2.cbufs[0].invalidate)
        self.assertEqual(q2.cbufs[0].size, 0x1000)
        self.assertTrue(q2.release0.enable and q2.release1.enable)
        self.assertEqual(q2.release0.structure_size, REL_STRUCT_FOUR_WORDS)
        self.assertEqual(q2.release1.structure_size, REL_STRUCT_ONE_WORD)

        pretty = q2.pretty_format()
        self.assertIn("NVC7C0_QMDV03_00", pretty)
        self.assertIn("dep_qmd0=", pretty)
        self.assertIn("release0=", pretty)
        self.assertIn("release1=", pretty)

    def test_v03_validation_traps(self) -> None:
        # OOR_REG guard
        bad_reg = QmdV03_00(register_count=55, max_gpr=54)
        with self.assertRaises(QmdValidationError):
            bad_reg.pack()
        # Unaligned dependent QMD
        q = QmdV03_00()
        with self.assertRaises(QmdValidationError):
            q.set_dependent(0x1000_0080, action=DEP_ACTION_INVALIDATE_COPY_SCHEDULE)
        # Invalid dependent action
        with self.assertRaises(QmdValidationError):
            q.set_dependent(0x1000_0100, action=7)
        # Unaligned cbuf size
        with self.assertRaises(QmdValidationError):
            q.set_cbuf(0, 0x1000, 0x15)
        # Unaligned FOUR_WORDS release0 addr
        q.release0 = ReleaseDesc(enable=True, addr=0x1004, structure_size=REL_STRUCT_FOUR_WORDS)
        with self.assertRaises(QmdValidationError):
            q.pack()
        # Wrong version during unpack
        v02_raw = QmdV02_02().pack()
        with self.assertRaises(QmdValidationError):
            QmdV03_00.unpack(v02_raw)
        # Wrong byte length
        with self.assertRaises(QmdValidationError):
            QmdV03_00.unpack(b"\x00" * 128)
        # Direct dataclass mutation must NOT bypass validate()
        with self.assertRaises(QmdValidationError):
            QmdV03_00(dependent_qmd0_enable=True, dependent_qmd0_addr=0x1000, dependent_qmd0_action=7).pack()
        with self.assertRaises(QmdValidationError):
            QmdV03_00(dependent_qmd0_enable=True, dependent_qmd0_addr=1 << 42).pack()
        with self.assertRaises(QmdValidationError):
            QmdV03_00(local_mem_low_size=5).pack()
        q_mut = QmdV03_00()
        q_mut.cbufs[0] = ConstantBufferDesc(addr=0x1000, size=15, valid=True)
        with self.assertRaises(QmdValidationError):
            q_mut.pack()
        q_mut2 = QmdV03_00()
        q_mut2.release0 = ReleaseDesc(enable=True, addr=0x1000, structure_size=3)
        with self.assertRaises(QmdValidationError):
            q_mut2.pack()
        # Extra V03 fields & set_local_mem roundtrip losslessly
        q_full = QmdV03_00(
            run_cta_in_one_sm_partition=True,
            is_queue=True,
            require_scheduling_pcas=True,
            sm_disable_mask=0xDEAD_BEEF_1234_5678,
        )
        q_full.set_local_mem(5, high_bytes=0x200)
        self.assertEqual(q_full.local_mem_low_size, 16)
        raw_full = q_full.pack()
        q_rt = QmdV03_00.unpack(raw_full)
        self.assertEqual(q_rt.pack(), raw_full)
        self.assertTrue(q_rt.run_cta_in_one_sm_partition and q_rt.is_queue and q_rt.require_scheduling_pcas)
        self.assertEqual(q_rt.sm_disable_mask, 0xDEAD_BEEF_1234_5678)


class TestQmdV02VoltaParity(unittest.TestCase):
    def test_v02_matches_voltasm_nvrm_consts_exact_dwords(self) -> None:
        """Cross-check packed dwords against voltasm engine/driver/nvrm_consts.inc."""
        q = QmdV02_02(
            grid=(80, 1, 1),
            block=(128, 1, 1),
            program_address=0x0000_0010_0400_0000,
            register_count=64,
            max_gpr=60,
            barrier_count=1,
            sass_version=0x70,
            shared_memory_size=0x400,
            min_sm_config_smem=0x11,
            target_sm_config_smem=0x11,
            max_sm_config_smem=0x19,
            dependent_qmd_enable=True,
            dependent_qmd_addr=0x0000_0010_0100_0400,
            dependent_qmd_type_grid=True,
            invalidate_shader_data=True,
            invalidate_shader_constant=True,
            cwd_membar_type=CWD_MEMBAR_L1_MEMBAR,
        )
        q.set_cbuf(0, 0x0000_0010_0200_0000, 0x400, invalidate=True)
        configure_ptimer_profiling(
            q,
            ts_record_va=0x0000_0010_0300_0040,
            ts_payload=7,
            sem_va=0x0000_0010_0300_1000,
            sem_payload=99,
        )

        raw = q.pack()
        w = list(struct.unpack(f"<{QMD_NUM_DWORDS}I", raw))

        # Match exact hex constants from engine/driver/nvrm_consts.inc:
        # QMD_DW4_FLAGS(0x7f) | QMD_DW4_REL0_EN(0x400) | REL1_EN(0x800) | QMD_DW4_DEP_LINK(0x6000)
        self.assertEqual(w[4], 0x0000_007F | 0x0000_0400 | 0x0000_0800 | 0x0000_6000)
        # QMD_DW5_INVALIDATE(0x20000000) | QMD_DW5_INV_CONST(0x80000000)
        self.assertEqual(w[5], 0x2000_0000 | 0x8000_0000)
        # QMD_DW11_FLAGS = 0x44034000
        self.assertEqual(w[11], 0x4403_4000)
        # QMD_DEP0_PTR_OFF = DW15
        self.assertEqual(w[15], 0x0000_0010_0100_0400 >> 8)
        # QMD_MAX_SMEM_CFG_VOLTA = 0x19 at DW17[31:25]
        self.assertEqual((w[17] >> 25) & 0x7F, 0x19)
        # QMD_VERSION_V02_02 = 0x22 at DW18[7:0]
        self.assertEqual(w[18] & 0xFF, 0x22)
        # QMD_REL0: DW23=addr_lo, DW24=addr_hi|(0<<31) for 4W, DW25=payload
        self.assertEqual(w[23], 0x0300_0040)
        self.assertEqual(w[24], 0x0000_0010)  # bit 31 == 0 -> QMD_REL0_STRUCT_4W
        self.assertEqual(w[25], 7)
        # QMD_REL1: DW26=addr_lo, DW27=addr_hi|(1<<31) for 1W, DW28=payload
        self.assertEqual(w[26], 0x0300_1000)
        self.assertEqual(w[27], 0x8000_0010)  # bit 31 == 1 -> QMD_REL1_STRUCT_1W
        self.assertEqual(w[28], 99)
        # QMD_SASS_SM70 = 0x70 at DW31[31:24]
        self.assertEqual((w[31] >> 24) & 0xFF, 0x70)
        # QMD_DW33_CBUF0_INV = 0x00040000
        self.assertTrue(w[33] & 0x0004_0000)

        # Also verify QMD_DW11_SYSMEMBAR = 0x44014000
        q_sys = QmdV02_02(cwd_membar_type=CWD_MEMBAR_L1_SYSMEMBAR)
        self.assertEqual(q_sys.pack_dwords()[11], 0x4401_4000)

        # Round-trip & pretty format
        q2 = QmdV02_02.unpack(raw)
        self.assertEqual(q2.pack(), raw)
        self.assertIn("NVC3C0_QMDV02_02", q2.pretty_format())

    def test_v02_rejects_two_words_release(self) -> None:
        q = QmdV02_02()
        q.release0 = ReleaseDesc(enable=True, addr=0x1000, structure_size=REL_STRUCT_TWO_WORDS)
        with self.assertRaises(QmdValidationError):
            q.pack()

    def test_v02_local_mem_roundtrip_and_validation_traps(self) -> None:
        q = QmdV02_02(local_mem_low_size=0x100, local_mem_high_size=0x200, local_mem_crs_size=0x300)
        raw = q.pack()
        q2 = QmdV02_02.unpack(raw)
        self.assertEqual(q2.pack(), raw)
        self.assertEqual((q2.local_mem_low_size, q2.local_mem_high_size, q2.local_mem_crs_size), (0x100, 0x200, 0x300))
        with self.assertRaises(QmdValidationError):
            QmdV02_02(local_mem_low_size=5).pack()
        q_bad_cb = QmdV02_02()
        with self.assertRaises(QmdValidationError):
            q_bad_cb.set_cbuf(0, 1 << 50, 0x100)


class TestPtimerProfilingRing(unittest.TestCase):
    def test_ptimer_ring_parse_and_deltas(self) -> None:
        t0 = 1_700_000_000_000
        records = b"".join(
            [
                pack_ptimer_record(1, t0),
                pack_ptimer_record(2, t0 + 12_500),
                pack_ptimer_record(3, t0 + 18_750),
                pack_ptimer_record(4, t0 + 18_750),  # equal timestamp allowed (0 ns delta)
            ]
        )
        samples = parse_ptimer_ring(records, 4, first_payload=1)
        self.assertEqual(len(samples), 4)
        self.assertIsNone(samples[0].delta_ns)
        self.assertEqual([s.delta_ns for s in samples[1:]], [12_500, 6_250, 0])
        self.assertEqual([s.payload for s in samples], [1, 2, 3, 4])

    def test_ptimer_negative_traps(self) -> None:
        # Unaligned VA rejected during QMD config
        q = QmdV03_00()
        with self.assertRaises(QmdValidationError):
            configure_ptimer_profiling(q, ts_record_va=0x1008, ts_payload=1)
        # Zero payload rejected
        with self.assertRaises(QmdValidationError):
            configure_ptimer_profiling(q, ts_record_va=0x1000, ts_payload=0)
        # Non-zero payload_hi rejected
        bad_hi = struct.pack("<IIII", 1, 99, 1000, 0)
        with self.assertRaises(QmdValidationError):
            parse_ptimer_record(bad_hi, expected_payload=1)
        # Payload mismatch rejected
        with self.assertRaises(QmdValidationError):
            parse_ptimer_record(pack_ptimer_record(2, 5000), expected_payload=1)
        # Zero timestamp rejected (QMD not yet retired)
        with self.assertRaises(QmdValidationError):
            parse_ptimer_record(pack_ptimer_record(1, 0), expected_payload=1)
        # Non-monotonic PTIMER rejected
        non_mono = pack_ptimer_record(1, 10_000) + pack_ptimer_record(2, 9_999)
        with self.assertRaises(QmdValidationError):
            parse_ptimer_ring(non_mono, 2, first_payload=1)


class TestWarpEsrEnumDecoder(unittest.TestCase):
    def test_exact_enum_decoding_not_bitmask(self) -> None:
        # 0x0005000d: enum 0x0d = OOR_REG (NOT bits 0, 2, 3!)
        d = decode_warp_esr(0x0005000D)
        self.assertEqual(d.error_code, 0x000D)
        self.assertEqual(d.name, "OOR_REG")
        self.assertEqual(d.upper_bits, 0x0005)
        self.assertIn("max_gpr + 3", d.remediation)
        self.assertIn("OOR_REG", d.format_diagnostic(pc=0x120))

        cases = [
            (0x00000000, "NONE"),
            (0x00000008, "MISALIGNED_REG"),
            (0x00000009, "ILLEGAL_INSTR_ENCODING"),
            (0x0000000B, "ILLEGAL_INSTR_PARAM"),
            (0x0000000E, "OOR_ADDR"),
            (0x051A000F, "MISALIGNED_ADDR"),
            (0x00070010, "INVALID_ADDR_SPACE"),
            (0x00000014, "DIVERGENT_REC_PC"),
            (0x00000015, "WARP_EXIT"),
            (0x00000016, "STACK_OVERFLOW"),
            (0x00000017, "MMU_FAULT"),
            (0x00000021, "ARRIVE"),
        ]
        for raw, expected_name in cases:
            dec = decode_warp_esr(raw)
            self.assertEqual(dec.name, expected_name, f"raw={raw:#x}")

        unk = decode_warp_esr(0x123400FE)
        self.assertEqual(unk.name, "UNKNOWN_0x00FE")
        self.assertEqual(unk.upper_bits, 0x1234)


class TestAmperePushbufferAndSlm(unittest.TestCase):
    def test_slm_per_tpc_formula(self) -> None:
        self.assertEqual(calc_slm_non_throttled_per_tpc(0), 0)
        # 16B/lane -> 512B/warp (aligned 0x200) -> *48*2 = 49152 -> aligned 0x8000 = 65536
        self.assertEqual(calc_slm_non_throttled_per_tpc(16, warps_per_sm=48, sms_per_tpc=2), 0x10000)
        # 1B/lane -> 32B -> aligned 0x200 = 512 -> *96 = 49152 -> aligned 0x8000 = 65536
        self.assertEqual(calc_slm_non_throttled_per_tpc(1, warps_per_sm=48, sms_per_tpc=2), 0x10000)

    def test_build_and_decode_pushbuffer(self) -> None:
        qmd_va = 0x0000_0010_0020_0100
        lmem_va = 0x0000_0010_0400_0000
        pb = build_ampere_compute_pushbuffer(
            qmd_va,
            lmem_va,
            local_per_lane=16,
            tpc_count=4,
            local_mem_pool_bytes=4 * 0x10000,
            emit_wfi=True,
        )
        pkts = decode_pushbuffer(pb)
        self.assertEqual(len(pkts), 8)
        self.assertEqual(pkts[0], (SUBCH_COMPUTE, NVC7C0_SET_OBJECT, [AMPERE_COMPUTE_B]))
        self.assertEqual(
            pkts[1], (SUBCH_COMPUTE, NVC7C0_SET_SHADER_LOCAL_MEMORY_A, [0x10, 0x0400_0000])
        )
        self.assertEqual(
            pkts[2], (SUBCH_COMPUTE, NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, [0xFE, 0])
        )
        self.assertEqual(
            pkts[3], (SUBCH_COMPUTE, NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, [0xFF, 0])
        )
        self.assertEqual(
            pkts[4],
            (SUBCH_COMPUTE, NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, [0, 0x10000, 0xFF]),
        )
        self.assertEqual(pkts[5], (SUBCH_COMPUTE, NVC7C0_SEND_PCAS_A, [qmd_va >> 8]))
        self.assertEqual(
            pkts[6],
            (SUBCH_COMPUTE, NVC7C0_SEND_SIGNALING_PCAS2_B, [PCAS2_ACTION_INVALIDATE_COPY_SCHEDULE]),
        )
        self.assertEqual(pkts[7], (SUBCH_COMPUTE, NVC7C0_WAIT_FOR_IDLE, [0]))

    def test_pushbuffer_negative_traps(self) -> None:
        # Subchannel 0 must be rejected (causes fe_hww_esr=0x80000002)
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(0x1000, 0x2000, subc=SUBCH_GPFIFO)
        # Unaligned QMD VA rejected
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(0x1080, 0x2000)
        # Insufficient SLM pool rejected
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(
                0x1000, 0x2000, local_per_lane=16, tpc_count=8, local_mem_pool_bytes=0x40000
            )
        # Truncated pushbuffer packet rejected by decoder
        with self.assertRaises(QmdValidationError):
            decode_pushbuffer([nvm_inc_header(1, NVC7C0_SET_SHADER_LOCAL_MEMORY_A, 2), 0])

    def test_negative_va_carveout_ordering_and_ptimer_bounds_rejected(self) -> None:
        q3 = QmdV03_00()
        with self.assertRaises(QmdValidationError):
            q3.set_cbuf(0, 0x1000, -16)
        with self.assertRaises(QmdValidationError):
            q3.set_dependent(-256)
        with self.assertRaises(QmdValidationError):
            QmdV03_00(min_sm_config_smem=0).pack()
        with self.assertRaises(QmdValidationError):
            QmdV03_00(min_sm_config_smem=17, target_sm_config_smem=5, max_sm_config_smem=26).pack()
        with self.assertRaises(QmdValidationError):
            QmdV02_02(cwd_membar_type=2).pack()
        with self.assertRaises(QmdValidationError):
            QmdV02_02(min_sm_config_smem=0x19, target_sm_config_smem=0x11, max_sm_config_smem=0x19).pack()
        with self.assertRaises(QmdValidationError):
            configure_ptimer_profiling(q3, -16, 1)
        with self.assertRaises(QmdValidationError):
            configure_ptimer_profiling(q3, 0x1000, 1, sem_va=-4)
        with self.assertRaises(QmdValidationError):
            configure_ptimer_profiling(QmdV02_02(), 0x1000, 1, sem_va=0x2000, sem_payload=1 << 33)
        with self.assertRaises(QmdValidationError):
            pack_ptimer_record(-1, 1000)
        with self.assertRaises(QmdValidationError):
            pack_ptimer_record(1, -1)
        with self.assertRaises(QmdValidationError):
            calc_slm_non_throttled_per_tpc(16, warps_per_sm=0)
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(-256, 0x2000)
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(0x1000, -16)
        with self.assertRaises(QmdValidationError):
            build_ampere_compute_pushbuffer(0x1000, 0x2000, pcas2_action=0x10)


class TestRandomizedQmdFuzz(unittest.TestCase):
    def test_random_v03_and_v02_lossless_roundtrip_100_cases(self) -> None:
        rng = random.Random(0x5EED_C7C0)
        for _ in range(50):
            bx = rng.choice([32, 64, 128, 256, 512])
            by = rng.choice([1, 2]) if bx <= 512 else 1
            max_gpr = rng.randint(0, MAX_USABLE_GPR)
            regs = rng.randint(required_reg_count(max_gpr), MAX_DECLARED_REGS)
            q3 = QmdV03_00(
                grid=(rng.randint(1, 65535), rng.randint(1, 255), rng.randint(1, 16)),
                block=(bx, by, 1),
                program_address=rng.randrange(0, 1 << 48, 256),
                register_count=regs,
                max_gpr=max_gpr,
                barrier_count=rng.randint(0, 16),
                sass_version=rng.choice([0x80, 0x86, 0x87]),
                dependence_counter=rng.randint(0, 1024),
                local_mem_low_size=rng.randrange(0, 8192, 16),
                local_mem_high_size=rng.randrange(0, 4096, 16),
                debug_id=rng.getrandbits(64),
                cwd_membar_type=rng.choice([0, 1, 3]),
            )
            q3.set_smem_auto(rng.randrange(0, 96 * 1024, 256), arch="SM86")
            for idx in rng.sample(range(8), rng.randint(0, 4)):
                q3.set_cbuf(
                    idx,
                    rng.randrange(0, 1 << 48, 256),
                    rng.randrange(16, 0x4000, 16),
                    invalidate=bool(rng.getrandbits(1)),
                )
            if rng.getrandbits(1):
                q3.set_dependent(
                    rng.randrange(0, 1 << 39, 256),
                    action=rng.choice([0, 1, 3, 4]),
                    prefetch=bool(rng.getrandbits(1)),
                )
            if rng.getrandbits(1):
                configure_ptimer_profiling(
                    q3,
                    ts_record_va=rng.randrange(0, 1 << 39, 16),
                    ts_payload=rng.randint(1, 0xFFFFFFFF),
                    sem_va=rng.randrange(0, 1 << 39, 4),
                    sem_payload=rng.randint(1, 0xFFFFFFFF),
                )
            b3 = q3.pack()
            self.assertEqual(QmdV03_00.unpack(b3).pack(), b3)

            # QMD v2.2 Volta fuzz
            q2 = QmdV02_02(
                grid=(rng.randint(1, 65535), rng.randint(1, 255), rng.randint(1, 16)),
                block=(bx, by, 1),
                program_address=rng.randrange(0, 1 << 48, 256),
                register_count=regs,
                max_gpr=max_gpr,
                barrier_count=rng.randint(0, 16),
                sass_version=0x70,
                dependent_qmd_enable=bool(rng.getrandbits(1)),
                dependent_qmd_addr=rng.randrange(0, 1 << 39, 256),
                dependent_qmd_type_grid=bool(rng.getrandbits(1)),
                release_membar_type=rng.choice([MEMBAR_FE_NONE, MEMBAR_FE_SYSMEMBAR]),
                cwd_membar_type=rng.choice([0, 1, 3]),
            )
            q2.set_smem_auto(rng.randrange(0, 64 * 1024, 256), uniform_carveout_kb=64)
            for idx in rng.sample(range(8), rng.randint(0, 3)):
                q2.set_cbuf(
                    idx,
                    rng.randrange(0, 1 << 48, 256),
                    rng.randrange(16, 0x4000, 16),
                    invalidate=bool(rng.getrandbits(1)),
                )
            if rng.getrandbits(1):
                configure_ptimer_profiling(
                    q2,
                    ts_record_va=rng.randrange(0, 1 << 39, 16),
                    ts_payload=rng.randint(1, 0xFFFFFFFF),
                    sem_va=rng.randrange(0, 1 << 39, 4),
                    sem_payload=rng.randint(1, 0xFFFFFFFF),
                )
            b2 = q2.pack()
            self.assertEqual(QmdV02_02.unpack(b2).pack(), b2)


if __name__ == "__main__":
    unittest.main()
