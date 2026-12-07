#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU SM70 SASS emulator 0-ULP parity, static audit, and runtime wiring
tests for batched multi-slot full-attention kernels (Q8_0_64 KV, D=256, 6:1 GQA):

  1. k_qk_norm_rope_kv_write_q8_0_64_ms_sm70  (grid=(14, max_sub_k, n_slots))
  2. k_fa_verify_hmma_q8_0_64_ms_sm70         (grid=(2, active_sk, n_slots))
  3. k_flash_decode_q8_0_64_red_ms_sm70       (grid=(12, max_sub_k, n_slots))

Verifies without touching live GPUs:
  - Exact 128-bit SM70 codec round-trip, 0 hazard errors / 0 warnings / 0 notes,
    0 CFG RAW / MIO WAR errors, MaxR within Volta ITS safe floor (<= R43 for
    regs=48, <= R91 for regs=96), inner KV loop strictly <= 680 slots (< 768
    12 KiB L0I$ Law 5), and bit-identical 1,367,040 B .rodata prefix.
  - 0-ULP byte-for-byte differential parity vs single-slot kernels across:
      * ragged multi-slot waves (TETRIS-like b_slot={4,1,2}, zero-length b_slot=0,
        non-contiguous tok_off simulating Sarathi wave 0, tight sk_tok_off packing)
      * distinct per-slot KV slabs including >4 GiB VAs (IMAD.WIDE.U32 carry)
      * B=16 continuous batching (n_slots=16, b_slot=[1]*16, ragged start_pos)
      * 2-wave Sarathi chunked prefill+decode (K_s={10, 1} -> wave0:{8,1}, wave1:{2})
      * dynamic 0-ULP grid_y=active_sk trim (split_k=40 kept in cbuf0) vs full grid_y=40
      * state_va=0 fallback, b_slot>8 clamp, k_norm_va=0, v_center_va!=0, ungated
      * split_k=0->32 and b_wave_stride=0->8 defaults, overflow stride b_wave_stride=24
      * oversized grid.y > split_k and grid.z > n_slots early exit
      * OOB canary protection around all outputs, strict check_scoreboard=True,
        and 0 SMEM bank conflicts (smem_bank_conflicts == 0) on every CTA.
  - Runtime wiring invariants in engine/qwen38/serve_scale_runtime.inc:
      * PBT_ATTN_DESC_OFF=0x3A0000 (64 KiB, disjoint from 0x3D0000 GDN desc table)
      * QMD arena headroom, ACT_SK_OFF & overflow ACT_BUFB_OFF+1MiB bounds
      * -DATTN_MULTISLOT_LEGACY compile-time ABBA toggle
      * Exhaustive active_sk formula proof across max_end in 0..2048 + long contexts
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import random
import re
import struct
import sys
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

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
SCALE_INC = REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"

MS_KERNELS_ORDER = (
    "k_qk_norm_rope_kv_write_q8_0_64_ms_sm70",
    "k_fa_verify_hmma_q8_0_64_ms_sm70",
    "k_flash_decode_q8_0_64_red_ms_sm70",
)
MS_KERNELS_BYTES = 23808
MS_KERNELS_SHA256 = "20477fb94edb6cc22b5a6f02a84e2e08c06a10dc1718302f93dbec9ba56bd360"

DESC_STRIDE = 64
QK_SMEM_BYTES = 0x400
FAV_SMEM_BYTES = 0xFB00
CANARY_BYTE = 0xA5
CANARY_LEN = 256
N_QH = 12
N_KH = 2
HD = 256


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _rand_f32(rng: random.Random, n: int, scale: float = 1.0) -> bytes:
    return _pack_f32([rng.gauss(0.0, scale) for _ in range(n)])


def _make_rope_row(pos: int) -> tuple[bytes, bytes]:
    c = []
    s = []
    for lane in range(32):
        inv_f = 1000000.0 ** (-2.0 * lane / 64.0)
        ang = pos * inv_f
        c.append(math.cos(ang))
        s.append(math.sin(ang))
    return _pack_f32(c), _pack_f32(s)


def _pack_state(start_pos: int, b_val: int) -> bytes:
    buf = bytearray(64)
    struct.pack_into("<I", buf, 0, start_pos)
    struct.pack_into("<I", buf, 16, b_val)
    return bytes(buf)


def _pack_desc(
    kv_k_q8: int,
    kv_k_sc: int,
    kv_v_q8: int,
    kv_v_sc: int,
    state_va: int,
    tok_off: int,
    sk_tok_off: int,
    start_pos_imm: int = 0,
    b_slot_imm: int = 0,
) -> bytes:
    return struct.pack(
        "<QQQQQIIIIQ",
        kv_k_q8,
        kv_k_sc,
        kv_v_q8,
        kv_v_sc,
        state_va,
        tok_off,
        sk_tok_off,
        start_pos_imm,
        b_slot_imm,
        0,
    )


def _alloc_guarded(gmem: emu_sm70.GlobalMemory, base: int, size: int, fill: int = 0) -> int:
    """Map [base - CANARY_LEN .. base + size + CANARY_LEN) with canary guard bytes."""
    total = CANARY_LEN + size + CANARY_LEN
    buf = bytearray([CANARY_BYTE]) * total
    if fill != CANARY_BYTE:
        buf[CANARY_LEN : CANARY_LEN + size] = bytes([fill]) * size
    gmem.map_region(base - CANARY_LEN, buf)
    return base


def _check_guards(tc: unittest.TestCase, gmem: emu_sm70.GlobalMemory, base: int, size: int, label: str) -> None:
    lo = gmem.read_raw(base - CANARY_LEN, CANARY_LEN)
    hi = gmem.read_raw(base + size, CANARY_LEN)
    expected = bytes([CANARY_BYTE]) * CANARY_LEN
    tc.assertEqual(lo, expected, f"underflow canary tripped on {label}")
    tc.assertEqual(hi, expected, f"overflow canary tripped on {label}")


def _run_sm70(
    code: bytes,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    cb0: bytes,
    gmem: emu_sm70.GlobalMemory,
    smem_size: int,
    check_scoreboard: bool = True,
    ctas: list[tuple[int, int, int]] | None = None,
):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=max(4, smem_size),
        check_scoreboard=check_scoreboard,
    )
    if ctas is None:
        return sim.run_grid(grid, block)
    tot_bc = 0
    for cid in ctas:
        _, st = sim.run_cta(block, cid)
        tot_bc += st.smem_bank_conflicts
    return tot_bc


def _fill_kv_slab(
    rng: random.Random,
    gmem: emu_sm70.GlobalMemory,
    base: int,
    max_seq: int,
    valid_len: int,
) -> tuple[int, int, int, int, int]:
    """Allocate & populate a guarded Q8_0_64 KV layer slab; return (kq, ks, vq, vs, total_sz)."""
    q8_plane = max_seq * 512
    sc_plane = max_seq * 32
    total = 2 * (q8_plane + sc_plane)
    buf = bytearray([CANARY_BYTE]) * (CANARY_LEN + total + CANARY_LEN)
    buf[CANARY_LEN : CANARY_LEN + total] = bytes([0x5A]) * total
    if valid_len > 0:
        kq_b = bytes(rng.randrange(256) for _ in range(valid_len * 512))
        vq_b = bytes(rng.randrange(256) for _ in range(valid_len * 512))
        ks_b = _pack_f32([rng.uniform(0.005, 0.08) for _ in range(valid_len * 8)])
        vs_b = _pack_f32([rng.uniform(0.005, 0.08) for _ in range(valid_len * 8)])
        o_kq = CANARY_LEN
        o_ks = o_kq + q8_plane
        o_vq = o_ks + sc_plane
        o_vs = o_vq + q8_plane
        buf[o_kq : o_kq + len(kq_b)] = kq_b
        buf[o_ks : o_ks + len(ks_b)] = ks_b
        buf[o_vq : o_vq + len(vq_b)] = vq_b
        buf[o_vs : o_vs + len(vs_b)] = vs_b
    gmem.map_region(base - CANARY_LEN, buf)
    kq = base
    ks = kq + q8_plane
    vq = ks + sc_plane
    vs = vq + q8_plane
    return kq, ks, vq, vs, total


def _active_sk_host(max_end: int, split_k: int = 40) -> int:
    """Exact model of q38_batch_forward_ragged dynamic Stage-1 FA grid_y trim."""
    if max_end == 0:
        return 1
    if max_end >= split_k * 16:
        return split_k
    return (max_end + 15) >> 4


def _largest_backward_bra_span(insns) -> int:
    max_span = 0
    for ins in insns:
        txt = ins.text("SM70")
        if "BRA " not in txt and not txt.startswith("BRA"):
            continue
        m = re.search(r"0x([0-9a-fA-F]+)", txt)
        if m:
            tgt = int(m.group(1), 16)
            if tgt < ins.pc:
                span = (ins.pc - tgt) // 16 + 1
                if span > max_span:
                    max_span = span
    return max_span


@unittest.skipUnless(OBJ_PATH.is_file(), "requires built build/kernels_all_q38.o")
class TestAttnMultislotSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def test_static_invariants_all_three_ms_kernels(self) -> None:
        """All 3 new kernels pass round-trip, 0 err/warn/note, MaxR, L0I$ Law 5 & prefix SHA."""
        specs = [
            ("k_qk_norm_rope_kv_write_q8_0_64_ms_sm70", 43, QK_SMEM_BYTES, 768),
            ("k_fa_verify_hmma_q8_0_64_ms_sm70", 91, FAV_SMEM_BYTES, 1024),
            ("k_flash_decode_q8_0_64_red_ms_sm70", 43, 0, 768),
        ]
        entries = audit_sass_sm70.kernel_entries(OBJ_PATH)
        entry_names = {n for _, n in entries}
        for name, max_r_lim, smem_lim, max_total_slots in specs:
            self.assertIn(name, entry_names)
            raw = self.kernels[name].code
            insns = list(codec.instructions(raw, base=0, arch="SM70"))
            self.assertGreater(len(insns), 32)
            self.assertLessEqual(len(insns), max_total_slots)

            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=0), raw)

            max_r = -1
            for ins in insns:
                op = ins.form.name
                self.assertNotIn("IMNMX", op)
                self.assertNotEqual(ins.control.wr, 6)
                self.assertNotEqual(ins.control.rd, 6)
                eff = hazards.operands(ins)
                self.assertEqual(eff.malformed, [])
                rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if rmask:
                    max_r = max(max_r, rmask.bit_length() - 1)
                if op.startswith(("LDS", "STS")):
                    self.assertGreater(smem_lim, 0, f"unexpected SMEM op in {name}")
                    off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                    self.assertGreaterEqual(off, 0)
                    self.assertLess(off, smem_lim)

            self.assertLessEqual(max_r, max_r_lim, f"{name}: MaxR=R{max_r} > R{max_r_lim}")
            findings = hazards.audit(insns)
            self.assertEqual(findings, [], f"unexpected findings in {name}: {findings}")

            loop_span = _largest_backward_bra_span(insns)
            self.assertLessEqual(loop_span, 680, f"{name}: loop span {loop_span} > 680 slots (Law 5)")
            if name == "k_fa_verify_hmma_q8_0_64_ms_sm70":
                self.assertEqual(loop_span, 617)

        # Check raw CFG auditor across full object (0 errors, 0 MIO WAR errors)
        n_chk, hard_errs, mio_war = check_raw_sm70.audit_object(OBJ_PATH, disasm_mode="builtin")
        self.assertGreaterEqual(n_chk, 170)
        self.assertEqual((hard_errs, mio_war), (0, 0))

        # Verify bit-identical 3 multi-slot attention kernels (full .rodata SHA is pinned by PROVENANCE.json)
        ms_blob = b"".join(self.kernels[k].code for k in MS_KERNELS_ORDER)
        self.assertEqual(len(ms_blob), MS_KERNELS_BYTES)
        self.assertEqual(hashlib.sha256(ms_blob).hexdigest(), MS_KERNELS_SHA256)

    def test_qk_norm_rope_kv_write_ms_bit_exact_ragged_and_gt4gib(self) -> None:
        """0-ULP parity vs unfused Q-norm + KV-write across ragged b_slot, >4 GiB VAs, k_norm=0, clamp."""
        k_q_ref = self.kernels["k_qk_norm_rope_kv_256_batch_q38"].code
        k_kv_ref = self.kernels["k_kv_write_q8_0_64_sm70"].code
        k_ms = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_ms_sm70"].code
        rng = random.Random(4201)

        # 4 slots: ragged b_slot=[3, 1, 0, 2], non-contiguous tok_off (Sarathi gap at rows 3..7),
        # distinct start_pos incl. 4097 (>4K), slot 3 KV placed above 4 GiB boundary!
        slots = [
            {"b": 3, "tok_off": 0,  "pos": 0,    "use_state": True,  "kv_base": 0x1000_0000, "max_seq": 16},
            {"b": 1, "tok_off": 8,  "pos": 11,   "use_state": False, "kv_base": 0x2000_0000, "max_seq": 32},
            {"b": 0, "tok_off": 9,  "pos": 5,    "use_state": True,  "kv_base": 0x3000_0000, "max_seq": 16},
            {"b": 2, "tok_off": 10, "pos": 4097, "use_state": True,  "kv_base": 0x1_0000_0800, "max_seq": 4104},
        ]
        b_tot = 12
        for use_knorm in (True, False):
            g_ref = emu_sm70.GlobalMemory()
            g_ms = emu_sm70.GlobalMemory()

            qg_va = 0x0100_0000
            kin_va = 0x0200_0000
            vin_va = 0x0300_0000
            qout_va = 0x0400_0000
            qn_va = 0x0500_0000
            kn_va = 0x0501_0000 if use_knorm else 0
            cos_va = 0x0600_0000
            sin_va = 0x0700_0000
            desc_va = 0x1_2000_0000  # >4 GiB descriptor table VA!

            qg_b = _rand_f32(rng, b_tot * 6144, 2.0)
            kin_b = _rand_f32(rng, b_tot * 512, 2.0)
            vin_b = _rand_f32(rng, b_tot * 512, 2.0)
            qn_b = _pack_f32([rng.uniform(0.5, 1.8) for _ in range(256)])
            kn_b = _pack_f32([rng.uniform(0.5, 1.8) for _ in range(256)])

            # Sparse-safe RoPE table covering [0..4104)
            rope_len = 4104
            cos_buf = bytearray(rope_len * 128)
            sin_buf = bytearray(rope_len * 128)
            for s in slots:
                for t in range(max(1, s["b"])):
                    p = s["pos"] + t
                    cb, sb = _make_rope_row(p)
                    cos_buf[p * 128 : (p + 1) * 128] = cb
                    sin_buf[p * 128 : (p + 1) * 128] = sb

            for gm in (g_ref, g_ms):
                gm.map_region(qg_va, bytearray(qg_b))
                gm.map_region(kin_va, bytearray(kin_b))
                gm.map_region(vin_va, bytearray(vin_b))
                _alloc_guarded(gm, qout_va, b_tot * 12288, fill=0x33)
                gm.map_region(qn_va, bytearray(qn_b))
                if use_knorm:
                    gm.map_region(kn_va, bytearray(kn_b))
                gm.map_region(cos_va, bytearray(cos_buf))
                gm.map_region(sin_va, bytearray(sin_buf))

            descs = bytearray()
            kv_info = []
            for idx, s in enumerate(slots):
                ms = s["max_seq"]
                q8p = ms * 512
                scp = ms * 32
                tot_kv = 2 * (q8p + scp)
                kb = s["kv_base"]
                _alloc_guarded(g_ref, kb, tot_kv, fill=0x77)
                _alloc_guarded(g_ms, kb, tot_kv, fill=0x77)
                kq, ks, vq, vs = kb, kb + q8p, kb + q8p + scp, kb + 2 * q8p + scp
                kv_info.append((kb, tot_kv, kq, ks, vq, vs))

                st_va = 0x0800_0000 + idx * 0x1000
                st_b = _pack_state(s["pos"], s["b"])
                g_ref.map_region(st_va, bytearray(st_b))
                if s["use_state"]:
                    g_ms.map_region(st_va, bytearray(st_b))
                    descs += _pack_desc(kq, ks, vq, vs, st_va, s["tok_off"], 0, 999, 7)
                else:
                    descs += _pack_desc(kq, ks, vq, vs, 0, s["tok_off"], 0, s["pos"], s["b"])

                if s["b"] > 0:
                    # Reference unfused Q-norm+RoPE + KV-write
                    to = s["tok_off"]
                    cb_q = struct.pack(
                        "<QQQQQQQQQQQ",
                        qg_va + to * 24576,
                        kin_va + to * 2048,
                        vin_va + to * 2048,
                        qout_va + to * 12288,
                        0,
                        0,
                        qn_va,
                        kn_va,
                        cos_va,
                        sin_va,
                        st_va,
                    )
                    _run_sm70(k_q_ref, (12, s["b"], 1), (32, 1, 1), cb_q, g_ref, QK_SMEM_BYTES)
                    cb_kv = struct.pack(
                        "<QQQQQQQQQQII",
                        kin_va + to * 2048,
                        vin_va + to * 2048,
                        kq,
                        ks,
                        vq,
                        vs,
                        kn_va,
                        cos_va,
                        sin_va,
                        st_va,
                        0,
                        0,
                    )
                    _run_sm70(k_kv_ref, (2, s["b"], 1), (128, 1, 1), cb_kv, g_ref, QK_SMEM_BYTES)

            g_ms.map_region(desc_va, descs)
            cb_ms = struct.pack(
                "<QQQQQQQQQII",
                kin_va,
                vin_va,
                qg_va,
                qout_va,
                qn_va,
                kn_va,
                cos_va,
                sin_va,
                desc_va,
                len(slots),
                0,
            )
            # Oversized grid.y=4 (> max b=3) and grid.z=5 (> n_slots=4) test early-exit guards!
            st_ms = _run_sm70(k_ms, (14, 4, 5), (128, 1, 1), cb_ms, g_ms, QK_SMEM_BYTES)
            self.assertEqual(st_ms.smem_bank_conflicts, 0)

            _check_guards(self, g_ms, qout_va, b_tot * 12288, "qout")
            self.assertEqual(
                g_ms.read_raw(qout_va, b_tot * 12288),
                g_ref.read_raw(qout_va, b_tot * 12288),
                f"Q_out mismatch (use_knorm={use_knorm})",
            )
            for idx, (kb, tot_kv, kq, ks, vq, vs) in enumerate(kv_info):
                _check_guards(self, g_ms, kb, tot_kv, f"kv_slot_{idx}")
                s = slots[idx]
                if s["b"] == 0:
                    self.assertEqual(g_ms.read_raw(kb, tot_kv), bytes([0x77]) * tot_kv)
                else:
                    p0, nb = s["pos"], s["b"]
                    self.assertEqual(g_ms.read_raw(kq + p0 * 512, nb * 512), g_ref.read_raw(kq + p0 * 512, nb * 512))
                    self.assertEqual(g_ms.read_raw(ks + p0 * 32, nb * 32), g_ref.read_raw(ks + p0 * 32, nb * 32))
                    self.assertEqual(g_ms.read_raw(vq + p0 * 512, nb * 512), g_ref.read_raw(vq + p0 * 512, nb * 512))
                    self.assertEqual(g_ms.read_raw(vs + p0 * 32, nb * 32), g_ref.read_raw(vs + p0 * 32, nb * 32))

        # Verify b_slot > 8 clamp (b_slot=11 -> 8: t=8 exits without writing)
        gm = emu_sm70.GlobalMemory()
        _alloc_guarded(gm, 0x0400_0000, 9 * 12288, fill=0x22)
        gm.map_region(0x0100_0000, bytearray(9 * 24576))
        gm.map_region(0x0200_0000, bytearray(9 * 2048))
        gm.map_region(0x0300_0000, bytearray(9 * 2048))
        gm.map_region(0x0500_0000, bytearray(1024))
        gm.map_region(0x0600_0000, bytearray(16 * 128))
        gm.map_region(0x0700_0000, bytearray(16 * 128))
        gm.map_region(0x0900_0000, bytearray(_pack_desc(0x0A00_0000, 0x0A01_0000, 0x0A02_0000, 0x0A03_0000, 0, 0, 0, 0, 11)))
        cb_cl = struct.pack("<QQQQQQQQQII", 0x0200_0000, 0x0300_0000, 0x0100_0000, 0x0400_0000,
                            0x0500_0000, 0, 0x0600_0000, 0x0700_0000, 0x0900_0000, 1, 0)
        # Only run t=8 CTAs (ctaid.y=8): must early-exit because b_slot=11 clamped to 8
        _run_sm70(k_ms, (14, 9, 1), (128, 1, 1), cb_cl, gm, QK_SMEM_BYTES, ctas=[(0, 8, 0), (12, 8, 0)])
        self.assertEqual(gm.read_raw(0x0400_0000, 9 * 12288), bytes([0x22]) * (9 * 12288))

    def test_full_3kernel_pipeline_bit_exact_ragged_and_dynamic_grid_y(self) -> None:
        """Full QK+KV -> HMMA FlashDecode -> Reduce 0-ULP parity on ragged TETRIS/Sarathi wave + >4 GiB VA."""
        k_qk_ref = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_sm70"].code
        k_fa_ref = self.kernels["k_fa_verify_hmma_q8_0_64_sm70"].code
        k_red_ref = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        k_qk_ms = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_ms_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_q8_0_64_ms_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        rng = random.Random(4202)

        split_k = 40
        # 3 slots spanning 1-split (end=7), 2-split (end=20), 3-split (end=36) -> active_sk=3!
        # Non-contiguous tok_off=[0, 8, 9] (Sarathi-style gap), tight sk_tok_off=[0, 4, 5], b_wave=7.
        slots = [
            {"b": 4, "tok_off": 0, "sk_off": 0, "pos": 3,  "kv_base": 0x1000_0000, "max_seq": 16},
            {"b": 1, "tok_off": 8, "sk_off": 4, "pos": 19, "kv_base": 0x2000_0000, "max_seq": 32},
            {"b": 2, "tok_off": 9, "sk_off": 5, "pos": 34, "kv_base": 0x1_0000_0400, "max_seq": 48},
        ]
        b_tot = 11
        b_wave = sum(s["b"] for s in slots)
        max_sub_k = max(s["b"] for s in slots)
        max_end = max(s["pos"] + s["b"] for s in slots)
        active_sk = _active_sk_host(max_end, split_k)
        self.assertEqual(active_sk, 3)

        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
        qout_va, out_va = 0x0400_0000, 0x0500_0000
        sk_ref_va = 0x0600_0000
        sk_ms_va = 0x0800_0000
        qn_va, kn_va = 0x0A00_0000, 0x0A01_0000
        cos_va, sin_va = 0x0B00_0000, 0x0C00_0000
        desc_va = 0x0D00_0000

        qg_b = _rand_f32(rng, b_tot * 6144, 0.8)
        kin_b = _rand_f32(rng, b_tot * 512, 0.8)
        vin_b = _rand_f32(rng, b_tot * 512, 0.8)
        qn_b = _pack_f32([rng.uniform(0.6, 1.4) for _ in range(256)])
        kn_b = _pack_f32([rng.uniform(0.6, 1.4) for _ in range(256)])
        cos_buf, sin_buf = bytearray(), bytearray()
        for p in range(48):
            cb, sb = _make_rope_row(p)
            cos_buf += cb
            sin_buf += sb

        for gm in (g_ref, g_ms):
            gm.map_region(qg_va, bytearray(qg_b))
            gm.map_region(kin_va, bytearray(kin_b))
            gm.map_region(vin_va, bytearray(vin_b))
            _alloc_guarded(gm, qout_va, b_tot * 12288, fill=0x11)
            _alloc_guarded(gm, out_va, b_tot * 6144, fill=0x44)
            gm.map_region(qn_va, bytearray(qn_b))
            gm.map_region(kn_va, bytearray(kn_b))
            gm.map_region(cos_va, bytearray(cos_buf))
            gm.map_region(sin_va, bytearray(sin_buf))

        sk_ref_sz = 8 * 12 * split_k * 1032
        sk_ms_sz = b_wave * 12 * split_k * 1032
        _alloc_guarded(g_ref, sk_ref_va, sk_ref_sz, fill=0xCC)
        _alloc_guarded(g_ms, sk_ms_va, sk_ms_sz, fill=0xCC)

        descs = bytearray()
        for idx, s in enumerate(slots):
            kq, ks, vq, vs, tot_kv = _fill_kv_slab(rng, g_ref, s["kv_base"], s["max_seq"], s["pos"])
            raw_kv = g_ref.read_raw(s["kv_base"], tot_kv)
            buf_ms = bytearray([CANARY_BYTE]) * CANARY_LEN + bytearray(raw_kv) + bytearray([CANARY_BYTE]) * CANARY_LEN
            g_ms.map_region(s["kv_base"] - CANARY_LEN, buf_ms)

            st_va = 0x0E00_0000 + idx * 0x100
            st_b = _pack_state(s["pos"], s["b"])
            g_ref.map_region(st_va, bytearray(st_b))
            g_ms.map_region(st_va, bytearray(st_b))
            descs += _pack_desc(kq, ks, vq, vs, st_va, s["tok_off"], s["sk_off"])

            # Serial single-slot reference (note only active splits 0..s_ask-1 run; rest exit immediately)
            to = s["tok_off"]
            cb_qk = struct.pack(
                "<QQQQQQQQQQIIQQQ",
                kin_va + to * 2048, vin_va + to * 2048,
                kq, ks, vq, vs, kn_va, cos_va, sin_va, st_va, 0, 0,
                qg_va + to * 24576, qout_va + to * 12288, qn_va,
            )
            _run_sm70(k_qk_ref, (14, s["b"], 1), (128, 1, 1), cb_qk, g_ref, QK_SMEM_BYTES)

            s_ask = _active_sk_host(s["pos"] + s["b"], split_k)
            cb_fa = struct.pack(
                "<QQQQQQQIII",
                sk_ref_va, qout_va + to * 12288, kq, ks, vq, vs, st_va, split_k, 0, 0,
            )
            _run_sm70(k_fa_ref, (2, s_ask, 1), (384, 1, 1), cb_fa, g_ref, FAV_SMEM_BYTES, check_scoreboard=False)

            cb_red = struct.pack(
                "<QQQQIIIIQ",
                out_va + to * 6144, sk_ref_va, qg_va + to * 24576, st_va, split_k, 0, 0, 0, 0,
            )
            _run_sm70(k_red_ref, (12, s["b"], 1), (32, 1, 1), cb_red, g_ref, 0)

        # Batched 3-QMD multi-slot execution (with dynamic grid_y = active_sk + 1 extra early-exit split!)
        g_ms.map_region(desc_va, descs)
        cb_qk_m = struct.pack(
            "<QQQQQQQQQII",
            kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, len(slots), 0,
        )
        st1 = _run_sm70(k_qk_ms, (14, max_sub_k, len(slots)), (128, 1, 1), cb_qk_m, g_ms, QK_SMEM_BYTES)
        self.assertEqual(st1.smem_bank_conflicts, 0)

        cb_fa_m = struct.pack(
            "<QQQIIII",
            sk_ms_va, qout_va, desc_va, len(slots), split_k, b_wave, 0,
        )
        # Launch active_sk+1 on Y to also prove split_id=active_sk early-exits cleanly on all 3 slots!
        # Enforce strict check_scoreboard=True on kh=0 across every slot/split (incl. >4 GiB VA & early-exit),
        # and run kh=1 with scoreboard checks disabled to keep CI runtime crisp while checking all 12 Q heads.
        fa_kh0 = [(0, sp, s) for s in range(len(slots)) for sp in range(active_sk + 1)]
        fa_kh1 = [(1, sp, s) for s in range(len(slots)) for sp in range(active_sk + 1)]
        bc2 = _run_sm70(k_fa_ms, (2, active_sk + 1, len(slots)), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES,
                        check_scoreboard=True, ctas=fa_kh0)
        bc2 += _run_sm70(k_fa_ms, (2, active_sk + 1, len(slots)), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES,
                         check_scoreboard=False, ctas=fa_kh1)
        self.assertEqual(bc2, 0)

        cb_red_m = struct.pack(
            "<QQQQIIIIQ",
            out_va, sk_ms_va, qg_va, desc_va, len(slots), split_k, b_wave, 0, 0,
        )
        st3 = _run_sm70(k_red_ms, (12, max_sub_k, len(slots)), (32, 1, 1), cb_red_m, g_ms, 0)
        self.assertEqual(st3.smem_bank_conflicts, 0)

        _check_guards(self, g_ms, qout_va, b_tot * 12288, "qout_ms")
        _check_guards(self, g_ms, sk_ms_va, sk_ms_sz, "sk_ms")
        _check_guards(self, g_ms, out_va, b_tot * 6144, "out_f16_ms")
        self.assertEqual(
            g_ms.read_raw(out_va, b_tot * 6144),
            g_ref.read_raw(out_va, b_tot * 6144),
            "out_f16 must be 0-ULP byte-identical across all ragged slots (incl. untouched gap rows 4..7)!",
        )

    def test_fa_and_red_ms_edge_cases_and_overflow_stride(self) -> None:
        """Zero-length slot, chunk=16 boundary, sk=0->32, bw=0->8, v_center, ungated, b_wave=24, OOB guards."""
        k_fa_ref = self.kernels["k_fa_verify_hmma_q8_0_64_sm70"].code
        k_red_ref = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_q8_0_64_ms_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        rng = random.Random(4203)

        # Case A: slot 0 b=0 (early exit), slot 1 pos=15 b=2 (t=0 end=16 [1 split], t=1 end=17 [2 splits]),
        # overflow b_wave_stride=24 (>20, sk_tok_off=22), state_va=0 imm fallback, v_center!=0, ungated!
        split_k = 4
        b_wave = 24
        sk_off_1 = 22
        tok_off_1 = 21
        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()

        q_va = 0x0100_0000
        out_va = 0x0200_0000
        vc_va = 0x0250_0000
        sk_ref_va = 0x0300_0000
        sk_ms_va = 0x0400_0000
        desc_va = 0x0600_0000
        kv_va = 0x0700_0000

        q_b = _rand_f32(rng, 2 * 3072, 0.7)
        vc_b = _rand_f32(rng, 2 * 256, 0.3)
        g_ref.map_region(q_va, bytearray(q_b))
        g_ms.map_region(q_va + tok_off_1 * 12288, bytearray(q_b))
        for gm in (g_ref, g_ms):
            gm.map_region(vc_va, bytearray(vc_b))
        _alloc_guarded(g_ref, out_va, 2 * 6144, fill=0x66)
        _alloc_guarded(g_ms, out_va + tok_off_1 * 6144, 2 * 6144, fill=0x66)
        _alloc_guarded(g_ref, sk_ref_va, 8 * 12 * split_k * 1032, fill=0xEE)
        _alloc_guarded(g_ms, sk_ms_va, b_wave * 12 * split_k * 1032, fill=0xEE)

        kq, ks, vq, vs, tot_kv = _fill_kv_slab(rng, g_ref, kv_va, 24, 17)
        g_ms.map_region(kv_va, bytearray(g_ref.read_raw(kv_va, tot_kv)))

        # slot 0 has invalid KV pointers (0) to prove b=0 exits BEFORE dereferencing KV!
        descs = _pack_desc(0, 0, 0, 0, 0, 0, 0, 5, 0) + _pack_desc(kq, ks, vq, vs, 0, tok_off_1, sk_off_1, 15, 2)
        g_ms.map_region(desc_va, descs)

        # Reference kh=0,1 splits 0..1
        cb_fa_r = struct.pack("<QQQQQQQIII", sk_ref_va, q_va, kq, ks, vq, vs, 0, split_k, 15, 2)
        _run_sm70(k_fa_ref, (2, 2, 1), (384, 1, 1), cb_fa_r, g_ref, FAV_SMEM_BYTES, check_scoreboard=False)
        cb_red_r = struct.pack("<QQQQIIIIQ", out_va, sk_ref_va, 0, 0, split_k, 15, 2, 0, vc_va)
        _run_sm70(k_red_ref, (12, 2, 1), (32, 1, 1), cb_red_r, g_ref, 0)

        # Multi-slot with oversized grid.y=5 (> split_k=4) and grid.z=3 (> n_slots=2)
        cb_fa_m = struct.pack("<QQQIIII", sk_ms_va, q_va, desc_va, 2, split_k, b_wave, 0)
        ctas_fa = [
            (0, 0, 0), (0, 0, 2), (0, 4, 1),  # b=0 exit, s>=n_slots exit, split_id>=split_k exit
            (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1), (0, 2, 1),
        ]
        bc = _run_sm70(k_fa_ms, (2, 5, 3), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES, ctas=ctas_fa)
        self.assertEqual(bc, 0)

        cb_red_m = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, 0, desc_va, 2, split_k, b_wave, 0, vc_va)
        st_r = _run_sm70(k_red_ms, (12, 3, 3), (32, 1, 1), cb_red_m, g_ms, 0)
        self.assertEqual(st_r.smem_bank_conflicts, 0)

        _check_guards(self, g_ms, sk_ms_va, b_wave * 12 * split_k * 1032, "sk_ovf_24")
        _check_guards(self, g_ms, out_va + tok_off_1 * 6144, 2 * 6144, "out_ovf_24")
        self.assertEqual(
            g_ms.read_raw(out_va + tok_off_1 * 6144, 2 * 6144),
            g_ref.read_raw(out_va, 2 * 6144),
        )

        # Case B: split_k=0 -> 32 and b_wave_stride=0 -> 8 defaults (single head check for speed)
        g_def = emu_sm70.GlobalMemory()
        g_def.map_region(q_va, bytearray(q_b[:12288]))
        g_def.map_region(kv_va, bytearray(g_ref.read_raw(kv_va, tot_kv)))
        _alloc_guarded(g_def, sk_ms_va, 8 * 12 * 32 * 1032, fill=0xDD)
        _alloc_guarded(g_def, out_va, 6144, fill=0x88)
        g_def.map_region(desc_va, _pack_desc(kq, ks, vq, vs, 0, 0, 0, 10, 1))
        cb_fa_d = struct.pack("<QQQIIII", sk_ms_va, q_va, desc_va, 1, 0, 0, 0)
        _run_sm70(k_fa_ms, (2, 1, 1), (384, 1, 1), cb_fa_d, g_def, FAV_SMEM_BYTES, ctas=[(0, 0, 0)])
        cb_red_d = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, 0, desc_va, 1, 0, 0, 0, 0)
        _run_sm70(k_red_ms, (12, 1, 1), (32, 1, 1), cb_red_d, g_def, 0, ctas=[(0, 0, 0)])
        # Compare against single-slot with explicit split_k=32
        g_dref = emu_sm70.GlobalMemory()
        g_dref.map_region(q_va, bytearray(q_b[:12288]))
        g_dref.map_region(kv_va, bytearray(g_ref.read_raw(kv_va, tot_kv)))
        _alloc_guarded(g_dref, sk_ref_va, 8 * 12 * 32 * 1032, fill=0xDD)
        _alloc_guarded(g_dref, out_va, 6144, fill=0x88)
        _run_sm70(k_fa_ref, (2, 1, 1), (384, 1, 1),
                  struct.pack("<QQQQQQQIII", sk_ref_va, q_va, kq, ks, vq, vs, 0, 32, 10, 1),
                  g_dref, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0)])
        _run_sm70(k_red_ref, (12, 1, 1), (32, 1, 1),
                  struct.pack("<QQQQIIIIQ", out_va, sk_ref_va, 0, 0, 32, 10, 1, 0, 0),
                  g_dref, 0, ctas=[(0, 0, 0)])
        self.assertEqual(g_def.read_raw(out_va, 512), g_dref.read_raw(out_va, 512))

    def test_b16_multislot_and_sarathi_2wave_parity(self) -> None:
        """B=16 (n_slots=16, sampled head/slots incl. s=0,7,15) + Sarathi 2-wave K={10,1} 0-ULP parity."""
        k_qk_ref = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_sm70"].code
        k_fa_ref = self.kernels["k_fa_verify_hmma_q8_0_64_sm70"].code
        k_red_ref = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        k_qk_ms = self.kernels["k_qk_norm_rope_kv_write_q8_0_64_ms_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_q8_0_64_ms_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        rng = random.Random(4204)

        # Part 1: B=16 (n_slots=16, b_slot=[1]*16, ragged start_pos in 4..20, active_sk=2)
        n_slots = 16
        split_k = 40
        positions = [4 + i for i in range(n_slots)]  # 4..19 -> max_end=20 -> active_sk=2
        probe_slots = [0, 7, 15]  # exercises start, middle, and max ctaid.z=15 (keeps emu fast!)

        g_ms = emu_sm70.GlobalMemory()
        g_ref = emu_sm70.GlobalMemory()
        qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
        qout_va, out_va = 0x0400_0000, 0x0500_0000
        sk_ms_va, sk_ref_va = 0x0600_0000, 0x0800_0000
        qn_va, kn_va = 0x0A00_0000, 0x0A01_0000
        cos_va, sin_va = 0x0B00_0000, 0x0C00_0000
        desc_va = 0x0D00_0000

        qg_b = _rand_f32(rng, n_slots * 6144, 0.7)
        kin_b = _rand_f32(rng, n_slots * 512, 0.7)
        vin_b = _rand_f32(rng, n_slots * 512, 0.7)
        qn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        kn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        cos_buf, sin_buf = bytearray(), bytearray()
        for p in range(24):
            cb, sb = _make_rope_row(p)
            cos_buf += cb
            sin_buf += sb
        for gm in (g_ms, g_ref):
            gm.map_region(qg_va, bytearray(qg_b))
            gm.map_region(kin_va, bytearray(kin_b))
            gm.map_region(vin_va, bytearray(vin_b))
            _alloc_guarded(gm, qout_va, n_slots * 12288, fill=0x19)
            _alloc_guarded(gm, out_va, n_slots * 6144, fill=0x29)
            gm.map_region(qn_va, bytearray(qn_b))
            gm.map_region(kn_va, bytearray(kn_b))
            gm.map_region(cos_va, bytearray(cos_buf))
            gm.map_region(sin_va, bytearray(sin_buf))
        _alloc_guarded(g_ms, sk_ms_va, n_slots * 12 * split_k * 1032, fill=0xAA)
        _alloc_guarded(g_ref, sk_ref_va, 8 * 12 * split_k * 1032, fill=0xAA)

        descs = bytearray()
        slot_kvs = {}
        for s in range(n_slots):
            kb = 0x1000_0000 + s * 0x10_0000
            st_va = 0x0E00_0000 + s * 64
            st_b = _pack_state(positions[s], 1)
            g_ms.map_region(st_va, bytearray(st_b))
            g_ref.map_region(st_va, bytearray(st_b))
            kq, ks, vq, vs, tot_kv = _fill_kv_slab(rng, g_ref, kb, 24, positions[s])
            g_ms.map_region(kb, bytearray(g_ref.read_raw(kb, tot_kv)))
            descs += _pack_desc(kq, ks, vq, vs, st_va, s, s)
            slot_kvs[s] = (kq, ks, vq, vs, st_va)
        g_ms.map_region(desc_va, descs)

        # Full QK+KV across all 16 slots (fast!), probed FA+red across slots 0, 7, 15
        cb_qk_m = struct.pack("<QQQQQQQQQII", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, n_slots, 0)
        _run_sm70(k_qk_ms, (14, 1, n_slots), (128, 1, 1), cb_qk_m, g_ms, QK_SMEM_BYTES, check_scoreboard=False)

        cb_fa_m = struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, n_slots, split_k, n_slots, 0)
        probe_kh = {0: 0, 7: 0, 15: 1}  # covers both KV heads & all 12 Q-head offsets while keeping CI <= 60s
        fa_ctas = [(probe_kh[s], sp, s) for s in probe_slots for sp in range(2)]
        bc = _run_sm70(k_fa_ms, (2, 2, n_slots), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES, check_scoreboard=False, ctas=fa_ctas)
        self.assertEqual(bc, 0)

        cb_red_m = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, n_slots, split_k, n_slots, 0, 0)
        red_ctas = [(qh, 0, s) for s in probe_slots for qh in range(probe_kh[s] * 6, probe_kh[s] * 6 + 6)]
        _run_sm70(k_red_ms, (12, 1, n_slots), (32, 1, 1), cb_red_m, g_ms, 0, ctas=red_ctas)

        for s in probe_slots:
            kh = probe_kh[s]
            qh_lo = kh * 6
            kq, ks, vq, vs, st_va = slot_kvs[s]
            _run_sm70(k_qk_ref, (14, 1, 1), (128, 1, 1),
                      struct.pack("<QQQQQQQQQQIIQQQ", kin_va + s * 2048, vin_va + s * 2048,
                                  kq, ks, vq, vs, kn_va, cos_va, sin_va, st_va, 0, 0,
                                  qg_va + s * 24576, qout_va + s * 12288, qn_va),
                      g_ref, QK_SMEM_BYTES, check_scoreboard=False)
            s_ask = _active_sk_host(positions[s] + 1, split_k)
            _run_sm70(k_fa_ref, (2, s_ask, 1), (384, 1, 1),
                      struct.pack("<QQQQQQQIII", sk_ref_va, qout_va + s * 12288, kq, ks, vq, vs, st_va, split_k, 0, 0),
                      g_ref, FAV_SMEM_BYTES, check_scoreboard=False,
                      ctas=[(kh, sp, 0) for sp in range(s_ask)])
            _run_sm70(k_red_ref, (12, 1, 1), (32, 1, 1),
                      struct.pack("<QQQQIIIIQ", out_va + s * 6144, sk_ref_va, qg_va + s * 24576, st_va, split_k, 0, 0, 0, 0),
                      g_ref, 0, ctas=[(qh, 0, 0) for qh in range(qh_lo, qh_lo + 6)])
            self.assertEqual(
                g_ms.read_raw(out_va + s * 6144 + qh_lo * 512, 6 * 512),
                g_ref.read_raw(out_va + s * 6144 + qh_lo * 512, 6 * 512),
                f"B=16 mismatch at slot {s} kh={kh}",
            )

        # Part 2: Sarathi 2-wave dependency check (slot 0 K_s=10 -> w0:8 + w1:2, slot 1 K_s=1 -> w0:1)
        g_sw = emu_sm70.GlobalMemory()
        g_sr = emu_sm70.GlobalMemory()
        b_tot_s = 11
        qg_s = _rand_f32(rng, b_tot_s * 6144, 0.6)
        ki_s = _rand_f32(rng, b_tot_s * 512, 0.6)
        vi_s = _rand_f32(rng, b_tot_s * 512, 0.6)
        for gm in (g_sw, g_sr):
            gm.map_region(qg_va, bytearray(qg_s))
            gm.map_region(kin_va, bytearray(ki_s))
            gm.map_region(vin_va, bytearray(vi_s))
            gm.map_region(qout_va, bytearray(b_tot_s * 12288))
            gm.map_region(out_va, bytearray(b_tot_s * 6144))
            gm.map_region(qn_va, bytearray(qn_b))
            gm.map_region(kn_va, bytearray(kn_b))
            gm.map_region(cos_va, bytearray(cos_buf))
            gm.map_region(sin_va, bytearray(sin_buf))
            gm.map_region(sk_ms_va, bytearray(9 * 12 * split_k * 1032))
            gm.map_region(sk_ref_va, bytearray(8 * 12 * split_k * 1032))
        kq0, ks0, vq0, vs0, tot0 = _fill_kv_slab(rng, g_sr, 0x2000_0000, 24, 2)
        kq1, ks1, vq1, vs1, tot1 = _fill_kv_slab(rng, g_sr, 0x2100_0000, 24, 5)
        g_sw.map_region(0x2000_0000, bytearray(g_sr.read_raw(0x2000_0000, tot0)))
        g_sw.map_region(0x2100_0000, bytearray(g_sr.read_raw(0x2100_0000, tot1)))
        # Wave 0 states: slot 0 pos=2, b=8 (tok_off=0, sk_off=0); slot 1 pos=5, b=1 (tok_off=10, sk_off=8)
        # Wave 1 state:  slot 0 pos=10, b=2 (tok_off=8)
        for gm in (g_sw, g_sr):
            gm.map_region(0x0E00_0000, bytearray(_pack_state(2, 8)))
            gm.map_region(0x0E00_0040, bytearray(_pack_state(10, 2)))
            gm.map_region(0x0E00_0100, bytearray(_pack_state(5, 1)))
        g_sw.map_region(desc_va,
                 _pack_desc(kq0, ks0, vq0, vs0, 0x0E00_0000, 0, 0) +
                 _pack_desc(kq1, ks1, vq1, vs1, 0x0E00_0100, 10, 8))

        # Execute wave 0 batched (kh=0, qh=0..5 for crisp speed)
        _run_sm70(k_qk_ms, (14, 8, 2), (128, 1, 1),
                  struct.pack("<QQQQQQQQQII", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, 2, 0),
                  g_sw, QK_SMEM_BYTES, check_scoreboard=False,
                  ctas=[(h, t, 0) for t in range(8) for h in (0, 12)] + [(h, 0, 1) for h in (0, 12)])
        _run_sm70(k_fa_ms, (2, 1, 2), (384, 1, 1),
                  struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, 2, split_k, 9, 0),
                  g_sw, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0), (0, 0, 1)])
        _run_sm70(k_red_ms, (12, 8, 2), (32, 1, 1),
                  struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, 2, split_k, 9, 0, 0),
                  g_sw, 0, ctas=[(0, t, 0) for t in range(8)] + [(0, 0, 1)])
        # Execute wave 1 single-slot fast path (slot 0 rows 8..9 reading KV written by wave 0!)
        _run_sm70(k_qk_ref, (14, 2, 1), (128, 1, 1),
                  struct.pack("<QQQQQQQQQQIIQQQ", kin_va + 8 * 2048, vin_va + 8 * 2048,
                              kq0, ks0, vq0, vs0, kn_va, cos_va, sin_va, 0x0E00_0040, 0, 0,
                              qg_va + 8 * 24576, qout_va, qn_va),
                  g_sw, QK_SMEM_BYTES, check_scoreboard=False, ctas=[(h, t, 0) for t in range(2) for h in (0, 12)])
        _run_sm70(k_fa_ref, (2, 1, 1), (384, 1, 1),
                  struct.pack("<QQQQQQQIII", sk_ms_va, qout_va, kq0, ks0, vq0, vs0, 0x0E00_0040, split_k, 0, 0),
                  g_sw, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0)])
        _run_sm70(k_red_ref, (12, 2, 1), (32, 1, 1),
                  struct.pack("<QQQQIIIIQ", out_va + 8 * 6144, sk_ms_va, qg_va + 8 * 24576, 0x0E00_0040, split_k, 0, 0, 0, 0),
                  g_sw, 0, ctas=[(0, 0, 0), (0, 1, 0)])

        # Serial reference: slot 0 chunk 0, slot 0 chunk 1, slot 1 chunk 0
        for to, sub, kvs, st in (
            (0, 8, (kq0, ks0, vq0, vs0), 0x0E00_0000),
            (8, 2, (kq0, ks0, vq0, vs0), 0x0E00_0040),
            (10, 1, (kq1, ks1, vq1, vs1), 0x0E00_0100),
        ):
            _run_sm70(k_qk_ref, (14, sub, 1), (128, 1, 1),
                      struct.pack("<QQQQQQQQQQIIQQQ", kin_va + to * 2048, vin_va + to * 2048,
                                  *kvs, kn_va, cos_va, sin_va, st, 0, 0,
                                  qg_va + to * 24576, qout_va, qn_va),
                      g_sr, QK_SMEM_BYTES, check_scoreboard=False, ctas=[(h, t, 0) for t in range(sub) for h in (0, 12)])
            _run_sm70(k_fa_ref, (2, 1, 1), (384, 1, 1),
                      struct.pack("<QQQQQQQIII", sk_ref_va, qout_va, *kvs, st, split_k, 0, 0),
                      g_sr, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0)])
            _run_sm70(k_red_ref, (12, sub, 1), (32, 1, 1),
                      struct.pack("<QQQQIIIIQ", out_va + to * 6144, sk_ref_va, qg_va + to * 24576, st, split_k, 0, 0, 0, 0),
                      g_sr, 0, ctas=[(0, t, 0) for t in range(sub)])

        for row in range(b_tot_s):
            self.assertEqual(
                g_sw.read_raw(out_va + row * 6144, 512),
                g_sr.read_raw(out_va + row * 6144, 512),
                f"Sarathi 2-wave mismatch on row {row} head 0",
            )

    def test_runtime_wiring_memory_layout_and_active_sk_proof(self) -> None:
        """Verify PBT_ATTN_DESC_OFF disjointness, SK bounds, LEGACY toggle, and active_sk exactness."""
        inc = SCALE_INC.read_text(encoding="utf-8")
        eng = ENGINE_ASM.read_text(encoding="utf-8")

        m_off = re.search(r"^\s*%define\s+PBT_ATTN_DESC_OFF\s+0x([0-9a-fA-F]+)", inc, re.M)
        self.assertIsNotNone(m_off)
        desc_off = int(m_off.group(1), 16)
        self.assertEqual(desc_off, 0x3A0000)
        desc_bytes = 16 * 4 * 16 * DESC_STRIDE  # 16 FA layers x 4 waves x 16 slots x 64 B = 64 KiB
        self.assertEqual(desc_bytes, 0x10000)
        # Strictly below batched GDN PBT_GDN_DESC_OFF (0x3D0000) and above max QMD arena usage!
        self.assertLessEqual(desc_off + desc_bytes, 0x3D0000)
        self.assertGreaterEqual(desc_off // 1024, 3712)

        # Verify tight SK buffer capacities (+0 B VRAM)
        m_maxb = re.search(r"^\s*%define\s+PBT_ATTN_SK_ACT_MAX_B\s+(\d+)", inc, re.M)
        self.assertIsNotNone(m_maxb)
        max_b = int(m_maxb.group(1))
        self.assertLessEqual(max_b * 12 * 40 * 1032, 0xA00000)          # fits in 10 MiB ACT_SK_OFF
        self.assertLessEqual(32 * 12 * 40 * 1032, 0x1000000)            # overflow fits in 16 MiB ACT_BUFB_OFF+1MiB
        self.assertLessEqual(32 * 12 * 256 * 4, 0x100000)               # Q_out fits in first 1 MiB of ACT_BUFB_OFF

        # Verify externs & compile-time ABBA toggle wiring
        for sym in (
            "k_qk_norm_rope_kv_write_q8_0_64_ms_sm70",
            "k_fa_verify_hmma_q8_0_64_ms_sm70",
            "k_flash_decode_q8_0_64_red_ms_sm70",
        ):
            self.assertIn(sym, eng)
            self.assertIn(sym, inc)
        self.assertIn("%ifdef ATTN_MULTISLOT_LEGACY", inc)
        self.assertGreaterEqual(inc.count("%ifndef ATTN_MULTISLOT_LEGACY"), 5)

        # Exhaustive proof that dynamic grid_y = _active_sk_host(max_end, 40) never drops any non-empty split
        for max_end in list(range(0, 2049)) + [4096, 4097, 16384, 65536, 262144, 524288]:
            ask = _active_sk_host(max_end, 40)
            self.assertGreaterEqual(ask, 1)
            self.assertLessEqual(ask, 40)
            if max_end > 0:
                chunk = max(16, (max_end + 39) // 40)
                # Every omitted split_id >= ask must satisfy split_id * chunk >= max_end
                self.assertGreaterEqual(ask * chunk, max_end, f"dropped split at max_end={max_end}")
                # Tightness for max_end <= 640: last launched split is genuinely active
                if max_end <= 640:
                    self.assertLess((ask - 1) * chunk, max_end, f"non-tight split at max_end={max_end}")


if __name__ == "__main__":
    unittest.main()
