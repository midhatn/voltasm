#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU native x86-64, SM70 emulator, and structural regression tests for
DFlash2 host-sync, Async CE DMA overlap, zero-D2H G_CTRL_VA mirror, CPU t20
perm_lut remap, odd/even EV-tau selection, and G_SPEC_NPATCH delta-caching.

Zero third-party dependencies (pure Python stdlib + Linux nasm & GNU ld).
"""

from __future__ import annotations

import ctypes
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
ENGINE_DIR = REPO_ROOT / "engine" / "qwen38"
DRIVER_DIR = REPO_ROOT / "engine" / "driver"
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

DFLASH2_INC = ENGINE_DIR / "dflash2_runtime.inc"
EV_TAU_INC = ENGINE_DIR / "ev_tau_runtime.inc"
ENGINE_ASM = ENGINE_DIR / "qwen38_engine.asm"
TP1_INC = ENGINE_DIR / "tp1_engine.inc"
JSPEC_INC = ENGINE_DIR / "joint_spec_runtime.inc"
NVRM_CONSTS = DRIVER_DIR / "nvrm_consts.inc"

VOCAB_SIZE = 248320
VOCAB_HALF = VOCAB_SIZE // 2
FFN_LOCAL = 8704
G_STRIDE = 256
G_SPEC_FIRST_QMD_OFF = 128
G_SPEC_NPATCH_OFF = 160
QSLOT_STRIDE = 0x400
QSLOT_CBUF_OFF = 0x100
PT_GRID_X_B = 1
PT_GRID_Y_B = 2
PT_GRID_Y_CEIL4 = 5
PT_GRID_X_SWIGLU = 6
QMD_DW5_INV_CONST = 0x10000000
QMD_DW33_CBUF0_INV = 0x00040000
SENTINEL_U32 = 0xCAFEBABE


def _find_nasm() -> str | None:
    env_nasm = os.environ.get("NASM")
    if env_nasm and Path(env_nasm).is_file():
        return env_nasm
    found = shutil.which("nasm")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "nasm"
    if local.is_file():
        return str(local)
    return None


_NASM_BIN = _find_nasm()
_HAS_LINUX_X86 = (
    sys.platform.startswith("linux")
    and _NASM_BIN is not None
    and shutil.which("ld") is not None
)


def _ref_step_cost_ms(b: int, pos: int, cost_flags: int, prev_b: int) -> float:
    b_c = max(1, min(8, int(b)))
    pos_u = int(pos) & 0xFFFFFFFF
    lk = pos_u * 0.001
    t_ver = 12.97 + 0.046 * lk + 0.162 * (b_c - 1) + (0.113 if b_c >= 2 else 0.0)
    t_drf = (1.69 if pos_u < 1024 else 1.93) + (0.35 if (cost_flags & 2) else 0.0)
    t_post = 0.28 if (cost_flags & 1) else 0.0
    t_sw = 0.020 if (1 <= prev_b <= 8 and b_c != prev_b) else 0.0
    return t_ver + t_drf + t_post + t_sw


def _ref_select_b_full(
    probs: list[float], max_b: int, pos: int, cost_flags: int, prev_b: int
) -> int:
    if max_b < 1:
        return 1
    mb = min(8, max_b)
    if mb <= 2:
        return mb
    etok = [1.0]
    surv = 1.0
    for j in range(mb - 1):
        p = probs[j]
        p = 1.0 if math.isnan(p) else max(0.0, min(1.0, p))
        surv *= p
        etok.append(etok[-1] + surv)
    best_b = mb
    best_rate = -1.0
    for b in range(2, mb + 1):
        rate = etok[b - 1] / _ref_step_cost_ms(b, pos, cost_flags, prev_b)
        if not math.isnan(rate) and rate >= best_rate:
            best_rate = rate
            best_b = b
    return best_b


class TestDFlash2HostTrimContracts(unittest.TestCase):
    """Cross-platform structural, offset-disjointness, and wiring contracts."""

    def test_pure_lf_endings(self) -> None:
        for path in (DFLASH2_INC, EV_TAU_INC, ENGINE_ASM, TP1_INC, JSPEC_INC, Path(__file__)):
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {path.name}")

    def test_dead_idp4a_patcher_removed_from_dflash2(self) -> None:
        df2 = DFLASH2_INC.read_text(encoding="utf-8")
        self.assertNotIn("PT_FD_Q8_IDP4A", df2)
        self.assertNotIn("PT_FD_Q8_RED", df2)
        self.assertNotIn(".sp_pfd:", df2)
        self.assertNotIn(".sp_pfdr:", df2)
        self.assertIn("df2_patch_spec_qmds:", df2)
        self.assertIn("df2_reset_spec_patch_cache:", df2)

    def test_async_ce_dma_overlap_and_disjoint_offsets(self) -> None:
        df2 = DFLASH2_INC.read_text(encoding="utf-8")
        self.assertRegex(df2, r"(?m)^%define\s+DF2_ACE_PB_OFF\s+0x7000\b")
        self.assertRegex(df2, r"(?m)^%define\s+DF2_ACE_SEM_OFF\s+0x8400\b")

        # Verify DF2_ACE_PB_OFF (0x7000) and DF2_ACE_SEM_OFF (0x8400) do not collide
        # with any other ACE_PB_VA / ACE_SEM_OFF constants across the engine.
        used_pb_offs: set[int] = {0x0000}  # SP-TP static PB occupies 0x0000..0x25D4
        used_sem_offs: set[int] = set()
        for inc in sorted((REPO_ROOT / "engine").rglob("*")):
            if inc.suffix not in (".asm", ".inc") or inc == DFLASH2_INC:
                continue
            txt = inc.read_text(encoding="utf-8")
            for m in re.finditer(r"(?m)^%define\s+\w*ACE_PB\w*_OFF\s+(0x[0-9a-fA-F]+|\d+)", txt):
                used_pb_offs.add(int(m.group(1), 0))
            for m in re.finditer(r"(?m)^%define\s+\w*ACE_(?:HOST_)?SEM\w*_OFF\s+(0x[0-9a-fA-F]+|\d+)", txt):
                used_sem_offs.add(int(m.group(1), 0))
        self.assertNotIn(0x7000, used_pb_offs)
        self.assertNotIn(0x8400, used_sem_offs)
        # Confirm Mind-Git / Prefix slots remain disjoint from DFlash2 Async CE slots
        self.assertIn(0x5000, used_pb_offs)
        self.assertIn(0x8200, used_sem_offs)

        # Verify sync_df2_state_to_vram / df2_sync_state_and_far_rope submits both
        # ranks before waiting in TP=2, supports Far-KV piggyback + gpu_dma_copy fallback,
        # and guards g_tp1_mode so TP=1 never accesses g_dev[1] or ace_ctx_ptr(1).
        m = re.search(r"(?ms)^sync_df2_state_to_vram:.*?^submit_and_wait_dual:", df2)
        self.assertIsNotNone(m)
        body = m.group(0)
        self.assertIn("ace_pb_emit_dma_1d_bare", body)
        self.assertIn("ace_pb_emit_flush_rel_overwrite", body)
        self.assertIn("ace_submit", body)
        self.assertIn("gpu_wait_u64", body)
        self.assertIn(".sd_fallback:", body)
        self.assertGreaterEqual(body.count("g_tp1_mode"), 2)
        self.assertLess(body.index("g_tp1_mode"), body.index("g_async_ce"))
        self.assertLess(body.index("call    ace_submit"), body.index("call    gpu_wait_u64"))
        self.assertIn("call    df2_far_fill_base_rope_ctrl", df2)
        self.assertIn("call    df2_sync_state_and_far_rope", df2)

    def test_zero_d2h_dma_ctrl_va_mirror_and_disjoint_offsets(self) -> None:
        df2 = DFLASH2_INC.read_text(encoding="utf-8")
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        tp1 = TP1_INC.read_text(encoding="utf-8")
        jspec = JSPEC_INC.read_text(encoding="utf-8")

        # Verify CTRL_DF2_T16_VAL_OFF (0x9800, 448 B) and CTRL_DF2_T16_ID_OFF (0x9C00, 448 B)
        # sit cleanly inside G_CTRL_VA with zero overlap against neighbor slots (incl. TP=1 & serve-slots).
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_T20_VAL_OFF\s+0x9000\b")
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_T20_ID_OFF\s+0x9400\b")
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_DF2_T16_VAL_OFF\s+0x9800\b")
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_DF2_T16_ID_OFF\s+0x9C00\b")
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_DF2_FAR_ROPE_OFF\s+0xA000\b")
        self.assertRegex(eng, r"(?m)^%define\s+CTRL_DF2_SUPP_ROWS_TP1_OFF\s+0xA800\b")

        # GPU 0 k_df2_top16_merge_sm70 writes directly to CTRL_DF2_T16_{VAL,ID}_OFF with SYSMEMBAR (TP=2 & TP=1!).
        m_mrg = re.search(r"(?ms)EMIT_Q\s+k_df2_top16_merge_sm70.*?\.df2_t16_no_remap:", df2)
        self.assertIsNotNone(m_mrg)
        mrg_body = m_mrg.group(0)
        self.assertIn("CTRL_DF2_T16_VAL_OFF", mrg_body)
        self.assertIn("CTRL_DF2_T16_ID_OFF", mrg_body)
        self.assertGreaterEqual(mrg_body.count("QMD_DW11_SYSMEMBAR"), 2)

        m_tp1_mrg = re.search(r"(?ms)EMIT_Q\s+k_df2_top16_merge_sm70.*?\.t1_p2c_no_remap:", tp1)
        self.assertIsNotNone(m_tp1_mrg)
        tp1_mrg_body = m_tp1_mrg.group(0)
        self.assertIn("CTRL_DF2_T16_VAL_OFF", tp1_mrg_body)
        self.assertIn("CTRL_DF2_T16_ID_OFF", tp1_mrg_body)
        self.assertGreaterEqual(tp1_mrg_body.count("QMD_DW11_SYSMEMBAR"), 2)
        self.assertNotIn("DF2_LOGITS_OFF", tp1)

        # Zero gpu_dma_copy calls remain inside df2_sample_draft_block, df2_maybe_apply_ev_tau,
        # and joint_spec_runtime.inc single-slot sampled fallback (.jst_full_samp_drf)!
        m_samp = re.search(r"(?ms)^df2_sample_draft_block:.*?^df2_verify_reject_block:", df2)
        self.assertIsNotNone(m_samp)
        self.assertNotIn("gpu_dma_copy", m_samp.group(0))

        m_ev = re.search(r"(?ms)^df2_maybe_apply_ev_tau:.*?^section \.bss", df2)
        self.assertIsNotNone(m_ev)
        self.assertNotIn("gpu_dma_copy", m_ev.group(0))

        m_jsd = re.search(r"(?ms)^\.jst_full_samp_drf:.*?^\.jst_full_clr_ctx:", jspec)
        self.assertIsNotNone(m_jsd)
        self.assertNotIn("gpu_dma_copy", m_jsd.group(0))
        self.assertNotIn("DF2_LOGITS_OFF", m_jsd.group(0))

    def test_t20_cpu_remap_wiring_and_reset_hooks(self) -> None:
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        df2 = DFLASH2_INC.read_text(encoding="utf-8")

        self.assertIn("g_t20_host_remap_active:", eng)
        self.assertIn("q38_t20_remap_ids_cpu:", eng)
        self.assertIn("call    q38_t20_remap_ids_cpu", eng)

        # q38_engine_reset, .graphs_built, and q38_df2_begin_decode all reset delta-cache cleanly.
        m_rst = re.search(r"(?ms)^q38_engine_reset:.*?^\s*ret\b", eng)
        self.assertIsNotNone(m_rst)
        self.assertIn("call    df2_reset_spec_patch_cache", m_rst.group(0))
        self.assertIn("mov     dword [rel g_t20_last_B], 0", m_rst.group(0))

        self.assertIn("call    df2_reset_spec_patch_cache", df2)

        # submit_and_wait_dual overlaps both BAR1 readbacks after a single sfence in TP=2,
        # and guards g_tp1_mode so TP=1 flushes/submits/waits rank 0 only.
        m_sub = re.search(r"(?ms)^submit_and_wait_dual:.*?^q38_df2_ingest_tap_slice:", df2)
        self.assertIsNotNone(m_sub)
        sub_body = m_sub.group(0)
        self.assertNotIn("mfence", sub_body)
        self.assertIn("sfence", sub_body)
        self.assertIn("lfence", sub_body)
        self.assertIn(".swd_tp1_sub:", sub_body)
        self.assertIn(".swd_wait0:", sub_body)
        self.assertIn(".w1_ok:", sub_body)

        # .sp_dlsa_ready guards rank-1 CTRL_TOKS_OFF copy under g_tp1_mode!
        m_tok = re.search(r"(?ms)^\.sp_dlsa_ready:.*?call\s+df2_patch_spec_qmds", df2)
        self.assertIsNotNone(m_tok)
        self.assertIn("g_tp1_mode", m_tok.group(0))


@unittest.skipUnless(_HAS_LINUX_X86, "Native Linux ELF64 execution requires Linux + nasm + ld")
class TestEvTauOddEvenSelectB(unittest.TestCase):
    """Native x86-64 execution tests verifying odd & even B in {2..8} in ev_tau_select_b."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="df2_host_trim_ev_")
        tmp = Path(cls._tmpdir.name)
        asm = tmp / "ev_unit.asm"
        asm.write_text(
            'bits 64\ndefault rel\n%include "sampler_x86.inc"\n%include "ev_tau_runtime.inc"\n',
            encoding="utf-8",
            newline="\n",
        )
        obj = tmp / "ev_unit.o"
        so = tmp / "libev_unit.so"
        assert _NASM_BIN is not None
        subprocess.run(
            [_NASM_BIN, "-Werror", "-f", "elf64", f"-I{ENGINE_DIR}", "-o", str(obj), str(asm)],
            check=True,
        )
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", str(so), str(obj)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.ev_tau_select_b.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.ev_tau_select_b.restype = ctypes.c_uint32
        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_every_odd_and_even_b_2_to_8_is_selectable(self) -> None:
        """Construct step-drop profiles proving B* = 2, 3, 4, 5, 6, 7, 8 are ALL reachable."""
        D7 = ctypes.c_double * 7
        seen: set[int] = set()
        for target_b in range(2, 9):
            # High confidence on first (target_b - 1) draft slots, near-zero after
            vec = [0.95 if j < (target_b - 1) else 0.01 for j in range(7)]
            got = self.lib.ev_tau_select_b(D7(*vec), 8, 11000, 1, 0)
            exp = _ref_select_b_full(vec, 8, 11000, 1, 0)
            self.assertEqual(got, target_b, f"expected B*={target_b}, got {got} (ref={exp})")
            self.assertEqual(got, exp)
            seen.add(got)
        self.assertEqual(seen, {2, 3, 4, 5, 6, 7, 8})
        # Explicitly confirm odd widths {3, 5, 7} are selected cleanly at T=0 too
        for odd_b in (3, 5, 7):
            vec = [0.95 if j < (odd_b - 1) else 0.01 for j in range(7)]
            got = self.lib.ev_tau_select_b(D7(*vec), 8, 16384, 0, 0)
            self.assertEqual(got, odd_b)

    def test_monotonicity_bounds_hysteresis_and_random_sweep(self) -> None:
        D7 = ctypes.c_double * 7
        positions = (64, 1024, 2048, 8192, 16384, 32768, 65536)
        ps = [round(0.05 * i, 2) for i in range(1, 20)] + [0.99]

        table: dict[tuple[int, float], int] = {}
        for pos in positions:
            prev_sel = 2
            for p in ps:
                vec = [p] * 7
                got = self.lib.ev_tau_select_b(D7(*vec), 8, pos, 1, 0)
                exp = _ref_select_b_full(vec, 8, pos, 1, 0)
                self.assertEqual(got, exp)
                self.assertGreaterEqual(got, 2)
                self.assertLessEqual(got, 8)
                self.assertGreaterEqual(got, prev_sel, f"non-monotone in p at pos={pos}, p={p}")
                prev_sel = got
                table[(pos, p)] = got

        long_pos = (1024, 2048, 8192, 16384, 32768, 65536)
        for p in ps:
            for a, b in zip(long_pos, long_pos[1:]):
                self.assertLessEqual(table[(a, p)], table[(b, p)], f"non-monotone in pos for p={p}")

        # Bounds across max_b in {0..10, 100} and NULL pointer safety
        null_d = ctypes.POINTER(ctypes.c_double)()
        for mb in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100):
            bound = max(1, min(8, mb))
            self.assertEqual(self.lib.ev_tau_select_b(null_d, mb, 11000, 1, 0), bound)
            for vec in ([0.0] * 7, [0.5] * 7, [0.99] * 7):
                got = self.lib.ev_tau_select_b(D7(*vec), mb, 11000, 1, 0)
                self.assertGreaterEqual(got, 1)
                self.assertLessEqual(got, bound)
                self.assertEqual(got, _ref_select_b_full(vec, mb, 11000, 1, 0))

        # 1,000 randomized heterogeneous profiles (odd & even optima, NaN/OOB, hysteresis)
        rng = random.Random(20261212)
        odd_hits_b8: set[int] = set()
        odd_count_b8 = 0
        for _ in range(1000):
            vec = [rng.choice([float("nan"), -0.25, 1.25, rng.random(), rng.random()]) for _ in range(7)]
            mb = rng.randint(1, 8)
            pos = rng.choice([0, 256, 1024, 2048, 8192, 16384, 65536])
            flags = rng.randint(0, 3)
            prev_b = rng.choice([0, 2, 3, 4, 5, 6, 7, 8])
            got = self.lib.ev_tau_select_b(D7(*vec), mb, pos, flags, prev_b)
            exp = _ref_select_b_full(vec, mb, pos, flags, prev_b)
            self.assertEqual(got, exp)
            if mb == 8 and got in (3, 5, 7):
                odd_hits_b8.add(got)
                odd_count_b8 += 1
        self.assertEqual(odd_hits_b8, {3, 5, 7}, f"Expected all odd B in {{3,5,7}} at mb=8, saw {odd_hits_b8}")
        self.assertGreaterEqual(odd_count_b8, 25, "Expected substantial odd-B selections at mb=8")


@unittest.skipUnless(_HAS_LINUX_X86, "Native Linux ELF64 execution requires Linux + nasm + ld")
class TestT20CpuPermLutRemap(unittest.TestCase):
    """Native x86-64 execution + SM70 differential parity for q38_t20_remap_ids_cpu."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL
    host_lut: ctypes.Array[ctypes.c_uint32]

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="df2_host_trim_t20_")
        tmp = Path(cls._tmpdir.name)
        eng_src = ENGINE_ASM.read_text(encoding="utf-8")

        i_start = eng_src.index("q38_b8_init_perm_host_lut:")
        i_end = eng_src.index("\n; q38_run_target_top20_merge", i_start)
        init_fn_asm = eng_src[i_start:i_end]

        r_start = eng_src.index("q38_t20_remap_ids_cpu:")
        r_end = eng_src.index("\n; q38_sample_target_row", r_start)
        remap_fn_asm = eng_src[r_start:r_end]

        asm = tmp / "t20_remap_unit.asm"
        asm.write_text(
            f"""bits 64
default rel
%define VOCAB_SIZE {VOCAB_SIZE}
%define VOCAB_HALF {VOCAB_HALF}
global q38_b8_init_perm_host_lut
global q38_t20_remap_ids_cpu
global g_b8_perm_host_lut
global g_b8_perm_lut_ready
global g_b8_host_remap_active

section .bss
alignb 64
g_b8_perm_host_lut:     resd VOCAB_SIZE
g_b8_perm_lut_ready:    resd 1
g_b8_host_remap_active: resd 1

section .text
{init_fn_asm}

{remap_fn_asm}
""",
            encoding="utf-8",
            newline="\n",
        )
        obj = tmp / "t20_remap_unit.o"
        so = tmp / "libt20_remap_unit.so"
        assert _NASM_BIN is not None
        subprocess.run([_NASM_BIN, "-Werror", "-f", "elf64", "-o", str(obj), str(asm)], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", str(so), str(obj)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.q38_b8_init_perm_host_lut.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        lib.q38_b8_init_perm_host_lut.restype = None
        lib.q38_t20_remap_ids_cpu.argtypes = [
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.q38_t20_remap_ids_cpu.restype = None
        cls.lib = lib
        cls.host_lut = (ctypes.c_uint32 * VOCAB_SIZE).in_dll(lib, "g_b8_perm_host_lut")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_null_guards_oob_duplicates_and_canaries(self) -> None:
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        # Build deterministic bijection perm_lut
        raw_lut = [((i * 2654435761) ^ 0x5A3C19) % VOCAB_SIZE for i in range(VOCAB_SIZE)]
        c_raw = (ctypes.c_uint32 * VOCAB_SIZE)(*raw_lut)

        for pre_sharded in (0, 1):
            self.lib.q38_b8_init_perm_host_lut(c_raw, pre_sharded)
            expected_lut = list(self.host_lut)

            # Edge 1: NULL ids, NULL perm_lut, n_ids == 0 are all safe no-ops
            self.lib.q38_t20_remap_ids_cpu(null_u32, 20, self.host_lut, VOCAB_SIZE)
            buf = (ctypes.c_uint32 * 22)(SENTINEL_U32, *range(20), SENTINEL_U32)
            ptr_mid = ctypes.cast(ctypes.addressof(buf) + 4, ctypes.POINTER(ctypes.c_uint32))
            self.lib.q38_t20_remap_ids_cpu(ptr_mid, 20, null_u32, VOCAB_SIZE)
            self.assertEqual(list(buf), [SENTINEL_U32, *range(20), SENTINEL_U32])
            self.lib.q38_t20_remap_ids_cpu(ptr_mid, 0, self.host_lut, VOCAB_SIZE)
            self.assertEqual(list(buf), [SENTINEL_U32, *range(20), SENTINEL_U32])

            # Edge 2: Duplicates + OOB boundary values + 0xFFFFFFFF pad across B in {1,2,3,5,7,8}
            rng = random.Random(7700 + pre_sharded)
            for b in (1, 2, 3, 5, 7, 8):
                n_ids = b * 20
                ids_in = [rng.randrange(VOCAB_SIZE) for _ in range(n_ids)]
                # Inject boundary valid, duplicates, and OOB/pad entries
                specials = [
                    0,
                    1,
                    31,
                    32,
                    42,
                    42,
                    42,
                    VOCAB_HALF - 1,
                    VOCAB_HALF,
                    VOCAB_SIZE - 1,
                    VOCAB_SIZE - 1,
                    VOCAB_SIZE,
                    VOCAB_SIZE + 1,
                    0x80000000,
                    0xFFFFFFFF,
                    0xFFFFFFFF,
                ]
                for idx, val in enumerate(specials):
                    if idx < n_ids:
                        ids_in[idx] = val
                arr = (ctypes.c_uint32 * (n_ids + 2))(SENTINEL_U32, *ids_in, SENTINEL_U32)
                ptr = ctypes.cast(ctypes.addressof(arr) + 4, ctypes.POINTER(ctypes.c_uint32))
                self.lib.q38_t20_remap_ids_cpu(ptr, n_ids, self.host_lut, VOCAB_SIZE)

                self.assertEqual(arr[0], SENTINEL_U32, "leading canary corrupted")
                self.assertEqual(arr[n_ids + 1], SENTINEL_U32, "trailing canary corrupted")
                exp = [expected_lut[v] if v < VOCAB_SIZE else v for v in ids_in]
                got = [arr[1 + i] for i in range(n_ids)]
                self.assertEqual(got, exp, f"mismatch for pre_sharded={pre_sharded}, B={b}")

    @unittest.skipUnless(
        (REPO_ROOT / "build" / "kernels_all_q38.o").is_file(),
        "requires built build/kernels_all_q38.o",
    )
    def test_bit_exact_vs_sm70_gpu_remap_kernel(self) -> None:
        """Prove q38_t20_remap_ids_cpu matches GPU k_frspec_remap_top16_sm70 100% bit-for-bit."""
        import emu_sm70

        kernels = emu_sm70.load_elf_rodata_kernels(REPO_ROOT / "build" / "kernels_all_q38.o")
        k_remap = kernels["k_frspec_remap_top16_sm70"].code

        vocab_small = 256
        lut_vals = [((i * 193) ^ 0x5A) & 0xFF for i in range(vocab_small)]
        c_lut = (ctypes.c_uint32 * vocab_small)(*lut_vals)
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()

        ids_in = [
            0, 17, 17, 255, 256, 257, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 42,
            42, 127, 128, 129, 0, 255, 256, 0xFFFFFFFF, 99, 1,
        ] * 8  # B = 8 -> 160 entries (spans 2 CTAs of 128 threads on GPU!)

        for use_lut in (True, False):
            # CPU result
            cpu_buf = (ctypes.c_uint32 * len(ids_in))(*ids_in)
            self.lib.q38_t20_remap_ids_cpu(
                cpu_buf, len(ids_in), c_lut if use_lut else null_u32, vocab_small
            )

            # GPU SM70 emulator result
            mem = emu_sm70.GlobalMemory()
            ids_va = 0x100000
            lut_va = 0x200000
            mem.map_region(ids_va, struct.pack(f"<{len(ids_in)}I", *ids_in))
            mem.map_region(lut_va, struct.pack(f"<{vocab_small}I", *lut_vals), readonly=True)
            cb0 = struct.pack(
                "<QQQIIII",
                ids_va,
                ids_va,
                lut_va if use_lut else 0,
                len(ids_in),
                4,
                0,
                vocab_small,
            )
            cbuf = emu_sm70.ConstantMemory()
            for off in range(0, len(cb0), 4):
                cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
            sim = emu_sm70.Sm70Emulator(k_remap, cbuf=cbuf, gmem=mem, smem_size=0x400)
            sim.run_grid((2, 1, 1), (128, 1, 1))
            gpu_out = list(struct.unpack(f"<{len(ids_in)}I", mem.read_raw(ids_va, len(ids_in) * 4)))
            self.assertEqual(list(cpu_buf), gpu_out, f"CPU/GPU drift for use_lut={use_lut}")


@unittest.skipUnless(_HAS_LINUX_X86, "Native Linux ELF64 execution requires Linux + nasm + ld")
class TestSpecPatchDeltaCache(unittest.TestCase):
    """Native x86-64 execution tests for df2_patch_spec_qmds & df2_reset_spec_patch_cache."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="df2_host_trim_spec_")
        tmp = Path(cls._tmpdir.name)
        df2_src = DFLASH2_INC.read_text(encoding="utf-8")

        p_start = df2_src.index("df2_reset_spec_patch_cache:")
        p_end = df2_src.index("\nq38_df2_step:", p_start)
        patch_asm = df2_src[p_start:p_end]

        asm = tmp / "spec_patch_unit.asm"
        asm.write_text(
            f"""bits 64
default rel
%define FFN_LOCAL           {FFN_LOCAL}
%define G_STRIDE            {G_STRIDE}
%define G_SPEC_FIRST_QMD    {G_SPEC_FIRST_QMD_OFF}
%define G_SPEC_NPATCH       {G_SPEC_NPATCH_OFF}
%define QSLOT_CBUF_OFF      {QSLOT_CBUF_OFF}
%define PT_GRID_X_B         {PT_GRID_X_B}
%define PT_GRID_Y_B         {PT_GRID_Y_B}
%define PT_GRID_Y_CEIL4     {PT_GRID_Y_CEIL4}
%define PT_GRID_X_SWIGLU    {PT_GRID_X_SWIGLU}
%define QMD_DW5_INV_CONST   {QMD_DW5_INV_CONST:#x}
%define QMD_DW33_CBUF0_INV  {QMD_DW33_CBUF0_INV:#x}

global df2_reset_spec_patch_cache
global df2_patch_spec_qmds
global g_dev
global g_n_ranks
global g_spec_patch_arr
global g_last_spec_patched_B
global g_last_spec_patched_pos
global g_last_spec_patched_swiglu
global g_last_spec_patched_ceil4
global g_spec_patch_hits
global g_spec_patch_misses

section .bss
alignb 64
g_dev:                      resb (2 * G_STRIDE)
g_n_ranks:                  resd 1
alignb 64
g_spec_patch_arr:           resb (2 * 2048 * 16)
g_last_spec_patched_B:      resd 1
g_last_spec_patched_pos:    resd 1
g_last_spec_patched_swiglu: resd 1
g_last_spec_patched_ceil4:  resd 1
alignb 8
g_spec_patch_hits:          resq 1
g_spec_patch_misses:        resq 1

section .text
{patch_asm}
""",
            encoding="utf-8",
            newline="\n",
        )
        obj = tmp / "spec_patch_unit.o"
        so = tmp / "libspec_patch_unit.so"
        assert _NASM_BIN is not None
        subprocess.run([_NASM_BIN, "-Werror", "-f", "elf64", "-o", str(obj), str(asm)], check=True)
        subprocess.run(["ld", "-shared", "-z", "noexecstack", "-o", str(so), str(obj)], check=True)
        lib = ctypes.CDLL(str(so))
        lib.df2_reset_spec_patch_cache.argtypes = []
        lib.df2_reset_spec_patch_cache.restype = None
        lib.df2_patch_spec_qmds.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.df2_patch_spec_qmds.restype = None
        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _setup_mock_ranks(self, n_ranks: int = 2):
        # Allocate 5 QMD slots per rank: [0]=first_qmd, [1]=X_B, [2]=Y_B, [3]=SWIGLU, [4]=CEIL4
        qmds = [((ctypes.c_uint32 * (QSLOT_STRIDE // 4)) * 5)() for _ in range(n_ranks)]
        g_dev = (ctypes.c_uint8 * (2 * G_STRIDE)).in_dll(self.lib, "g_dev")
        g_arr = (ctypes.c_uint8 * (2 * 2048 * 16)).in_dll(self.lib, "g_spec_patch_arr")
        g_nr = ctypes.c_uint32.in_dll(self.lib, "g_n_ranks")
        ctypes.memset(g_dev, 0, ctypes.sizeof(g_dev))
        ctypes.memset(g_arr, 0, ctypes.sizeof(g_arr))
        g_nr.value = n_ranks

        kinds = (PT_GRID_X_B, PT_GRID_Y_B, PT_GRID_X_SWIGLU, PT_GRID_Y_CEIL4)
        for rk in range(n_ranks):
            base_dev = ctypes.addressof(g_dev) + rk * G_STRIDE
            first_va = ctypes.addressof(qmds[rk][0])
            ctypes.c_uint64.from_address(base_dev + G_SPEC_FIRST_QMD_OFF).value = first_va
            ctypes.c_uint32.from_address(base_dev + G_SPEC_NPATCH_OFF).value = len(kinds)
            for i, kind in enumerate(kinds):
                ent = ctypes.addressof(g_arr) + (rk * 2048 + i) * 16
                ctypes.c_uint64.from_address(ent + 0).value = ctypes.addressof(qmds[rk][1 + i])
                ctypes.c_uint32.from_address(ent + 8).value = kind
        return qmds

    def test_delta_cache_steady_state_transitions_and_reset_boundary(self) -> None:
        qmds = self._setup_mock_ranks()
        last_b = ctypes.c_uint32.in_dll(self.lib, "g_last_spec_patched_B")
        last_pos = ctypes.c_uint32.in_dll(self.lib, "g_last_spec_patched_pos")
        hits = ctypes.c_uint64.in_dll(self.lib, "g_spec_patch_hits")
        misses = ctypes.c_uint64.in_dll(self.lib, "g_spec_patch_misses")
        hits.value = 0
        misses.value = 0

        cb = QSLOT_CBUF_OFF // 4

        # 0. Reset cache cleanly
        self.lib.df2_reset_spec_patch_cache()
        self.assertEqual(last_b.value, 0)
        self.assertEqual(last_pos.value, 0xFFFFFFFF)

        # 1. Step 1 (B=8, pos=100, seq=1): initial miss writes ALL fields + DW5/DW33 on both ranks
        for rk in range(2):
            qmds[rk][0][cb + 0x18C // 4] = SENTINEL_U32
        self.lib.df2_patch_spec_qmds(8, 100, 1)
        self.assertEqual((misses.value, hits.value), (1, 0))
        self.assertEqual((last_b.value, last_pos.value), (8, 100))
        for rk in range(2):
            self.assertEqual(qmds[rk][0][cb + 0x180 // 4], 8)
            self.assertEqual(qmds[rk][0][cb + 0x184 // 4], 100)
            self.assertEqual(qmds[rk][0][cb + 0x188 // 4], 1)
            self.assertEqual(qmds[rk][0][cb + 0x18C // 4], 0)
            self.assertEqual(qmds[rk][0][5] & QMD_DW5_INV_CONST, QMD_DW5_INV_CONST)
            self.assertEqual(qmds[rk][0][33] & QMD_DW33_CBUF0_INV, QMD_DW33_CBUF0_INV)
            self.assertEqual(qmds[rk][1][12], 8)
            self.assertEqual(qmds[rk][2][13], 8)
            self.assertEqual(qmds[rk][3][12], (8 * FFN_LOCAL + 511) // 512)
            self.assertEqual(qmds[rk][4][13], 2)

        # 2. Step 2 (steady-state B=8, advancing pos=104, seq=2): poison unchanged fields with SENTINEL_U32
        for rk in range(2):
            qmds[rk][0][cb + 0x180 // 4] = SENTINEL_U32
            qmds[rk][0][cb + 0x18C // 4] = SENTINEL_U32
            qmds[rk][0][5] = 0
            qmds[rk][0][33] = 0
            qmds[rk][1][12] = SENTINEL_U32
            qmds[rk][2][13] = SENTINEL_U32
            qmds[rk][3][12] = SENTINEL_U32
            qmds[rk][4][13] = SENTINEL_U32
        self.lib.df2_patch_spec_qmds(8, 104, 2)
        self.assertEqual((misses.value, hits.value), (1, 1))
        for rk in range(2):
            # Only pos (0x184) and call_seq (0x188) written; ALL other BAR1 fields untouched!
            self.assertEqual(qmds[rk][0][cb + 0x180 // 4], SENTINEL_U32)
            self.assertEqual(qmds[rk][0][cb + 0x184 // 4], 104)
            self.assertEqual(qmds[rk][0][cb + 0x188 // 4], 2)
            self.assertEqual(qmds[rk][0][cb + 0x18C // 4], SENTINEL_U32)
            self.assertEqual(qmds[rk][0][5], 0)
            self.assertEqual(qmds[rk][0][33], 0)
            self.assertEqual(qmds[rk][1][12], SENTINEL_U32)
            self.assertEqual(qmds[rk][2][13], SENTINEL_U32)
            self.assertEqual(qmds[rk][3][12], SENTINEL_U32)
            self.assertEqual(qmds[rk][4][13], SENTINEL_U32)

        # 3. Step 3 (steady-state B=8, SAME pos=104, seq=3): even pos write is skipped!
        for rk in range(2):
            qmds[rk][0][cb + 0x184 // 4] = SENTINEL_U32
        self.lib.df2_patch_spec_qmds(8, 104, 3)
        self.assertEqual((misses.value, hits.value), (1, 2))
        for rk in range(2):
            self.assertEqual(qmds[rk][0][cb + 0x184 // 4], SENTINEL_U32)
            self.assertEqual(qmds[rk][0][cb + 0x188 // 4], 3)

        # 4. Step 4 (B transition 8 -> 5, same ceil(B/4)==2): updates B/X_B/Y_B/SWIGLU, skips CEIL4 & DW5/33 RMW!
        for rk in range(2):
            qmds[rk][4][13] = SENTINEL_U32
            qmds[rk][0][5] = 0
            qmds[rk][0][33] = 0
        self.lib.df2_patch_spec_qmds(5, 110, 4)
        self.assertEqual((misses.value, hits.value), (2, 2))
        for rk in range(2):
            self.assertEqual(qmds[rk][0][cb + 0x180 // 4], 5)
            self.assertEqual(qmds[rk][0][cb + 0x184 // 4], 110)
            self.assertEqual(qmds[rk][0][cb + 0x188 // 4], 4)
            self.assertEqual(qmds[rk][0][5], 0, "must not RMW DW5 on non-initial B transition")
            self.assertEqual(qmds[rk][0][33], 0, "must not RMW DW33 on non-initial B transition")
            self.assertEqual(qmds[rk][1][12], 5)
            self.assertEqual(qmds[rk][2][13], 5)
            self.assertEqual(qmds[rk][3][12], (5 * FFN_LOCAL + 511) // 512)
            self.assertEqual(qmds[rk][4][13], SENTINEL_U32, "ceil(5/4)==ceil(8/4)==2 must skip write")

        # 5. Step 5 (B transition 5 -> 3, ceil(B/4): 2 -> 1): CEIL4 MUST update to 1!
        self.lib.df2_patch_spec_qmds(3, 115, 5)
        self.assertEqual((misses.value, hits.value), (3, 2))
        for rk in range(2):
            self.assertEqual(qmds[rk][0][cb + 0x180 // 4], 3)
            self.assertEqual(qmds[rk][1][12], 3)
            self.assertEqual(qmds[rk][2][13], 3)
            self.assertEqual(qmds[rk][3][12], (3 * FFN_LOCAL + 511) // 512)
            self.assertEqual(qmds[rk][4][13], 1)

        # 6. Request boundary reset: even repeating EXACT same (B=3, pos=115) forces clean full sync!
        self.lib.df2_reset_spec_patch_cache()
        for rk in range(2):
            qmds[rk][0][cb + 0x180 // 4] = SENTINEL_U32
            qmds[rk][0][cb + 0x184 // 4] = SENTINEL_U32
            qmds[rk][0][cb + 0x18C // 4] = SENTINEL_U32
            qmds[rk][0][5] = 0
            qmds[rk][0][33] = 0
            qmds[rk][1][12] = SENTINEL_U32
            qmds[rk][2][13] = SENTINEL_U32
            qmds[rk][3][12] = SENTINEL_U32
            qmds[rk][4][13] = SENTINEL_U32
        self.lib.df2_patch_spec_qmds(3, 115, 6)
        self.assertEqual((misses.value, hits.value), (4, 2))
        for rk in range(2):
            self.assertEqual(qmds[rk][0][cb + 0x180 // 4], 3)
            self.assertEqual(qmds[rk][0][cb + 0x184 // 4], 115)
            self.assertEqual(qmds[rk][0][cb + 0x188 // 4], 6)
            self.assertEqual(qmds[rk][0][cb + 0x18C // 4], 0)
            self.assertEqual(qmds[rk][0][5] & QMD_DW5_INV_CONST, QMD_DW5_INV_CONST)
            self.assertEqual(qmds[rk][0][33] & QMD_DW33_CBUF0_INV, QMD_DW33_CBUF0_INV)
            self.assertEqual(qmds[rk][1][12], 3)
            self.assertEqual(qmds[rk][2][13], 3)
            self.assertEqual(qmds[rk][3][12], (3 * FFN_LOCAL + 511) // 512)
            self.assertEqual(qmds[rk][4][13], 1)

    def test_tp1_single_rank_never_touches_rank1(self) -> None:
        """TP=1 (g_n_ranks=1) leaves g_dev[1] zeroed (NULL QMD ptrs) and MUST NOT segfault."""
        qmds = self._setup_mock_ranks(n_ranks=1)
        hits = ctypes.c_uint64.in_dll(self.lib, "g_spec_patch_hits")
        misses = ctypes.c_uint64.in_dll(self.lib, "g_spec_patch_misses")
        hits.value = 0
        misses.value = 0
        cb = QSLOT_CBUF_OFF // 4

        self.lib.df2_reset_spec_patch_cache()
        self.lib.df2_patch_spec_qmds(8, 256, 10)
        self.assertEqual((misses.value, hits.value), (1, 0))
        self.assertEqual(qmds[0][0][cb + 0x180 // 4], 8)
        self.assertEqual(qmds[0][0][cb + 0x184 // 4], 256)
        self.assertEqual(qmds[0][0][cb + 0x188 // 4], 10)
        self.assertEqual(qmds[0][1][12], 8)
        self.assertEqual(qmds[0][4][13], 2)

        # Steady-state hit + B transition to odd B=3 on rank 0 only
        self.lib.df2_patch_spec_qmds(8, 260, 11)
        self.assertEqual((misses.value, hits.value), (1, 1))
        self.assertEqual(qmds[0][0][cb + 0x184 // 4], 260)
        self.assertEqual(qmds[0][0][cb + 0x188 // 4], 11)

        self.lib.df2_patch_spec_qmds(3, 265, 12)
        self.assertEqual((misses.value, hits.value), (2, 1))
        self.assertEqual(qmds[0][0][cb + 0x180 // 4], 3)
        self.assertEqual(qmds[0][1][12], 3)
        self.assertEqual(qmds[0][4][13], 1)


if __name__ == "__main__":
    unittest.main()
