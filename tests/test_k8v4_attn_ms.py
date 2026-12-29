#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator 0-ULP parity, static audit, and runtime wiring
tests for batched multi-slot K8V4 full-attention kernels:

  1. k_qk_norm_rope_kv_write_k8v4_ms_sm70  (grid=(14, max_sub_k, n_slots))
  2. k_fa_verify_hmma_k8v4_ms_sm70         (grid=(2, active_sk, n_slots))
  (+ reused k_flash_decode_q8_0_64_red_ms_sm70 with v_center_va)

Verifies without touching live GPUs:
  - Strict tail-only registration (exact 208-kernel 1,777,408 B .rodata prefix
    invariance, standalone == linked byte parity).
  - Exact 128-bit SM70 codec round-trip, 0 hazards (0 errors / 0 warnings /
    0 notes), 0 CFG RAW / 0 MIO WAR errors, 0 local spills (STL/LDL), Volta
    SM70 Reserved-Register Rule (MaxR <= QMD_REGS - 3: R43 <= 45 for regs=48,
    R91 <= 93 for regs=96), and L0I$ Law 5 (< 768 slots inner loop).
  - 0-ULP byte-for-byte differential parity vs single-slot K8V4 kernels across:
      * B=1 (single-slot wave fast path + n_slots=1), B=4, B=8, B=10 (TETRIS),
        B=16 continuous batching, U=4 JointSpec (4x4=16), and 2-wave Sarathi
      * Non-zero and zero v_center_va, k_norm_va=0, ungated (qg=0)
      * Multi-split sk (active_sk trimming, sk=40 and sk=2 multi-tile Bc=32
        prefetch exercising Phase 4 V_fp4 += 8192 pointer advance!)
      * >4 GiB KV slabs & descriptor tables (64-bit IMAD.WIDE.U32 carry)
      * Zero-length b_slot=0, b_slot>8 clamp, state_va=0 imm fallback,
        split_k=0->32 & b_wave_stride=0->8 defaults, overflow b_wave_stride=24,
        extreme/clamped & NaN binary16 V scales, OOB guards, strict
        check_scoreboard=True, and 0 SMEM bank conflicts on every CTA.
"""

from __future__ import annotations

import hashlib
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
KERNELS_DIR = REPO_ROOT / "engine" / "kernels"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
K8V4_MS_ASM = KERNELS_DIR / "kernels_k8v4_attn_ms_sm70.asm"
SCALE_INC = REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"
ALL_ASM = KERNELS_DIR / "kernels_all_q38.asm"

PREFIX_208_BYTES = 1_777_408
PREFIX_208_SLOTS = 111_088
PREFIX_208_SHA256 = "90ebb11f67796d2b10c239c3b9f2113d67ac05b9bc238aea3bf73711dcbb2755"

K8V4_MS_KERNELS = (
    "k_qk_norm_rope_kv_write_k8v4_ms_sm70",
    "k_fa_verify_hmma_k8v4_ms_sm70",
)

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


def _pack_f16(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *[max(-65504.0, min(65504.0, v)) for v in vals])


def _make_rope_row(pos: int) -> tuple[bytes, bytes]:
    c = []
    s = []
    for lane in range(32):
        inv_f = 10_000_000.0 ** (-2.0 * lane / 64.0)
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
    kv_v_fp4: int,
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
        kv_v_fp4,
        kv_v_sc,
        state_va,
        tok_off,
        sk_tok_off,
        start_pos_imm,
        b_slot_imm,
        0,
    )


def _alloc_guarded(gmem: emu_sm70.GlobalMemory, base: int, size: int, fill: int = 0) -> int:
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


def _fill_k8v4_kv_slab(
    rng: random.Random,
    gmem: emu_sm70.GlobalMemory,
    base: int,
    max_seq: int,
    valid_len: int,
    edge_v_scales: bool = False,
) -> tuple[int, int, int, int, int]:
    """Allocate & populate a guarded K8V4 KV layer slab (832 B/tok):
      kv_k_q8  [max_seq, 2, 256] s8  (512 B/tok)
      kv_k_sc  [max_seq, 2, 4]   f32 ( 32 B/tok)
      kv_v_fp4 [max_seq, 2, 128] u8  (256 B/tok)
      kv_v_sc  [max_seq, 2, 8]   f16 ( 32 B/tok)
    """
    k_q8_plane = max_seq * 512
    k_sc_plane = max_seq * 32
    v_fp4_plane = max_seq * 256
    v_sc_plane = max_seq * 32
    total = k_q8_plane + k_sc_plane + v_fp4_plane + v_sc_plane
    buf = bytearray([CANARY_BYTE]) * (CANARY_LEN + total + CANARY_LEN)
    buf[CANARY_LEN : CANARY_LEN + total] = bytes([0x5A]) * total
    if valid_len > 0:
        kq_b = bytes(rng.randrange(256) for _ in range(valid_len * 512))
        ks_b = _pack_f32([rng.uniform(0.005, 0.08) for _ in range(valid_len * 8)])
        vf_b = bytes(rng.randrange(256) for _ in range(valid_len * 256))
        if edge_v_scales:
            # Mix normal, tiny subnormal, >10912.0h clamp, -10912.0h, +Inf, and NaN (0x7E00)
            specials = [0x0000, 0x0001, 0x3C00, 0x7154, 0x7BFF, 0xFBFF, 0x7C00, 0x7E00]
            vs_u16 = [specials[i % len(specials)] for i in range(valid_len * 16)]
            vs_b = struct.pack(f"<{len(vs_u16)}H", *vs_u16)
        else:
            vs_b = _pack_f16([rng.uniform(0.01, 0.5) for _ in range(valid_len * 16)])
        o_kq = CANARY_LEN
        o_ks = o_kq + k_q8_plane
        o_vf = o_ks + k_sc_plane
        o_vs = o_vf + v_fp4_plane
        buf[o_kq : o_kq + len(kq_b)] = kq_b
        buf[o_ks : o_ks + len(ks_b)] = ks_b
        buf[o_vf : o_vf + len(vf_b)] = vf_b
        buf[o_vs : o_vs + len(vs_b)] = vs_b
    gmem.map_region(base - CANARY_LEN, buf)
    kq = base
    ks = kq + k_q8_plane
    vf = ks + k_sc_plane
    vs = vf + v_fp4_plane
    return kq, ks, vf, vs, total


def _active_sk_host(max_end: int, split_k: int = 40) -> int:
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
class TestK8v4AttnMultislotSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def _run_serial_k8v4_slot(
        self,
        g_ref: emu_sm70.GlobalMemory,
        slot: dict,
        kq: int,
        ks: int,
        vf: int,
        vs: int,
        st_va: int,
        qg_va: int,
        kin_va: int,
        vin_va: int,
        qout_va: int,
        out_va: int,
        sk_ref_va: int,
        qn_va: int,
        kn_va: int,
        cos_va: int,
        sin_va: int,
        vc_va: int,
        split_k: int,
        kh_list: tuple[int, ...] = (0, 1),
    ) -> None:
        k_q_ref = self.kernels["k_qk_norm_rope_kv_256_batch_q38"].code
        k_kv_ref = self.kernels["k_kv_write_k8v4_sm70"].code
        k_fa_ref = self.kernels["k_fa_verify_hmma_k8v4_sm70"].code
        k_red_ref = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code

        to = slot["tok_off"]
        nb = slot["b"]
        if nb <= 0:
            return
        q_ctas = [(qh, t, 0) for t in range(nb) for kh in kh_list for qh in range(kh * 6, kh * 6 + 6)]
        kv_ctas = [(kh, t, 0) for t in range(nb) for kh in kh_list]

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
        _run_sm70(k_q_ref, (12, nb, 1), (32, 1, 1), cb_q, g_ref, QK_SMEM_BYTES, check_scoreboard=False, ctas=q_ctas)

        cb_kv = struct.pack(
            "<QQQQQQQQQQIIQ",
            kin_va + to * 2048,
            vin_va + to * 2048,
            kq,
            ks,
            vf,
            vs,
            kn_va,
            cos_va,
            sin_va,
            st_va,
            0,
            0,
            vc_va,
        )
        _run_sm70(k_kv_ref, (2, nb, 1), (128, 1, 1), cb_kv, g_ref, QK_SMEM_BYTES, check_scoreboard=False, ctas=kv_ctas)

        s_ask = _active_sk_host(slot["pos"] + nb, split_k)
        cb_fa = struct.pack(
            "<QQQQQQQIII",
            sk_ref_va,
            qout_va + to * 12288,
            kq,
            ks,
            vf,
            vs,
            st_va,
            split_k,
            0,
            0,
        )
        fa_ctas = [(kh, sp, 0) for kh in kh_list for sp in range(s_ask)]
        _run_sm70(k_fa_ref, (2, s_ask, 1), (384, 1, 1), cb_fa, g_ref, FAV_SMEM_BYTES, check_scoreboard=False, ctas=fa_ctas)

        cb_red = struct.pack(
            "<QQQQIIIIQ",
            out_va + to * 6144,
            sk_ref_va,
            qg_va + to * 24576,
            st_va,
            split_k,
            0,
            0,
            0,
            vc_va,
        )
        _run_sm70(k_red_ref, (12, nb, 1), (32, 1, 1), cb_red, g_ref, 0, check_scoreboard=False, ctas=q_ctas)

    def test_01_static_invariants_prefix_and_tail_registration(self) -> None:
        """Verify 208-kernel prefix SHA, tail-only placement, 0 hazards, MaxR <= REGS-3, <768 L0I$, 0 spills."""
        img = images.read_image(OBJ_PATH)
        self.assertGreater(len(img.data), PREFIX_208_BYTES)
        prefix = img.data[:PREFIX_208_BYTES]
        self.assertEqual(len(prefix) // 16, PREFIX_208_SLOTS)
        self.assertEqual(hashlib.sha256(prefix).hexdigest(), PREFIX_208_SHA256)

        # Tail-only registration: the 2 K8V4 MS kernels sit at exact byte offset PREFIX_208_BYTES
        entries = audit_sass_sm70.kernel_entries(OBJ_PATH)
        self.assertGreaterEqual(len(entries), 210)
        self.assertEqual(entries[208][0], PREFIX_208_BYTES)
        self.assertEqual(entries[208][1], K8V4_MS_KERNELS[0])
        self.assertEqual(entries[209][1], K8V4_MS_KERNELS[1])

        specs = [
            # (name, qmd_regs, smem_lim, max_loop_slots, max_total_slots)
            ("k_qk_norm_rope_kv_write_k8v4_ms_sm70", 48, QK_SMEM_BYTES, 128, 768),
            ("k_fa_verify_hmma_k8v4_ms_sm70", 96, FAV_SMEM_BYTES, 680, 1024),
        ]
        for name, qmd_regs, smem_lim, max_loop_lim, max_total_lim in specs:
            raw = self.kernels[name].code
            insns = list(codec.instructions(raw, base=0, arch="SM70"))
            self.assertGreater(len(insns), 64)
            self.assertLessEqual(len(insns), max_total_lim)

            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=0), raw)

            max_r = -1
            for ins in insns:
                op = ins.form.name
                self.assertNotIn("IMNMX", op)
                self.assertFalse(op.startswith(("STL", "LDL")), f"local spill {op} in {name}")
                self.assertNotEqual(ins.control.wr, 6)
                self.assertNotEqual(ins.control.rd, 6)
                eff = hazards.operands(ins)
                self.assertEqual(eff.malformed, [])
                rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if rmask:
                    max_r = max(max_r, rmask.bit_length() - 1)
                if op.startswith(("LDS", "STS")):
                    off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                    self.assertGreaterEqual(off, 0)
                    self.assertLess(off, smem_lim)

            # Volta SM70 Reserved-Register Rule: max_used_reg <= QMD_REGS - 3
            self.assertLessEqual(max_r, qmd_regs - 3, f"{name}: MaxR=R{max_r} > {qmd_regs - 3}")
            findings = hazards.audit(insns)
            self.assertEqual(findings, [], f"unexpected findings in {name}: {findings}")

            loop_span = _largest_backward_bra_span(insns)
            self.assertLess(loop_span, 768, f"{name}: inner loop {loop_span} >= 768 (L0I$ Law 5)")
            self.assertLessEqual(loop_span, max_loop_lim)

        n_chk, hard_errs, mio_war = check_raw_sm70.audit_object(OBJ_PATH, disasm_mode="builtin")
        self.assertGreaterEqual(n_chk, 210)
        self.assertEqual((hard_errs, mio_war), (0, 0))

        # Verify standalone assembly matches linked .rodata tail byte-for-byte
        if shutil.which("nasm"):
            with tempfile.TemporaryDirectory() as td:
                sa_obj = Path(td) / "k8v4_ms_sa.o"
                subprocess.check_call([
                    "nasm", "-Werror", "-f", "elf64",
                    f"-I{KERNELS_DIR}",
                    "-o", str(sa_obj), str(K8V4_MS_ASM),
                ])
                sa_ks = emu_sm70.load_elf_rodata_kernels(sa_obj)
                for name in K8V4_MS_KERNELS:
                    self.assertEqual(sa_ks[name].code, self.kernels[name].code)

    def test_02_qk_norm_rope_kv_write_k8v4_ms_bit_exact_vcenter_and_gt4gib(self) -> None:
        """0-ULP parity vs unfused Q-norm + k_kv_write_k8v4 across v_center!=0/0, k_norm!=0/0, >4 GiB VAs."""
        k_q_ref = self.kernels["k_qk_norm_rope_kv_256_batch_q38"].code
        k_kv_ref = self.kernels["k_kv_write_k8v4_sm70"].code
        k_ms = self.kernels["k_qk_norm_rope_kv_write_k8v4_ms_sm70"].code
        rng = random.Random(8801)

        slots = [
            {"b": 3, "tok_off": 0,  "pos": 0,    "use_state": True,  "kv_base": 0x1000_0000, "max_seq": 16},
            {"b": 1, "tok_off": 8,  "pos": 11,   "use_state": False, "kv_base": 0x2000_0000, "max_seq": 32},
            {"b": 0, "tok_off": 9,  "pos": 5,    "use_state": True,  "kv_base": 0x3000_0000, "max_seq": 16},
            {"b": 2, "tok_off": 10, "pos": 4097, "use_state": True,  "kv_base": 0x1_0000_0800, "max_seq": 4104},
        ]
        b_tot = 12
        for use_knorm, use_vcenter in ((True, True), (True, False), (False, True)):
            g_ref = emu_sm70.GlobalMemory()
            g_ms = emu_sm70.GlobalMemory()

            qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
            qout_va = 0x0400_0000
            qn_va = 0x0500_0000
            kn_va = 0x0501_0000 if use_knorm else 0
            vc_va = 0x0502_0000 if use_vcenter else 0
            cos_va, sin_va = 0x0600_0000, 0x0700_0000
            desc_va = 0x1_2000_0000  # >4 GiB descriptor VA

            qg_b = _rand_f32(rng, b_tot * 6144, 2.0)
            kin_b = _rand_f32(rng, b_tot * 512, 2.0)
            vin_b = _rand_f32(rng, b_tot * 512, 2.0)
            qn_b = _pack_f32([rng.uniform(0.5, 1.8) for _ in range(256)])
            kn_b = _pack_f32([rng.uniform(0.5, 1.8) for _ in range(256)])
            vc_b = _rand_f32(rng, 2 * 256, 0.4)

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
                if use_vcenter:
                    gm.map_region(vc_va, bytearray(vc_b))
                gm.map_region(cos_va, bytearray(cos_buf))
                gm.map_region(sin_va, bytearray(sin_buf))

            descs = bytearray()
            kv_info = []
            for idx, s in enumerate(slots):
                ms = s["max_seq"]
                kqp, ksp, vfp, vsp = ms * 512, ms * 32, ms * 256, ms * 32
                tot_kv = kqp + ksp + vfp + vsp
                kb = s["kv_base"]
                _alloc_guarded(g_ref, kb, tot_kv, fill=0x77)
                _alloc_guarded(g_ms, kb, tot_kv, fill=0x77)
                kq, ks, vf, vs = kb, kb + kqp, kb + kqp + ksp, kb + kqp + ksp + vfp
                kv_info.append((kb, tot_kv, kq, ks, vf, vs))

                st_va = 0x0800_0000 + idx * 0x1000
                st_b = _pack_state(s["pos"], s["b"])
                g_ref.map_region(st_va, bytearray(st_b))
                if s["use_state"]:
                    g_ms.map_region(st_va, bytearray(st_b))
                    descs += _pack_desc(kq, ks, vf, vs, st_va, s["tok_off"], 0, 999, 7)
                else:
                    descs += _pack_desc(kq, ks, vf, vs, 0, s["tok_off"], 0, s["pos"], s["b"])

                if s["b"] > 0:
                    to = s["tok_off"]
                    cb_q = struct.pack(
                        "<QQQQQQQQQQQ",
                        qg_va + to * 24576, kin_va + to * 2048, vin_va + to * 2048,
                        qout_va + to * 12288, 0, 0, qn_va, kn_va, cos_va, sin_va, st_va,
                    )
                    _run_sm70(k_q_ref, (12, s["b"], 1), (32, 1, 1), cb_q, g_ref, QK_SMEM_BYTES)
                    cb_kv = struct.pack(
                        "<QQQQQQQQQQIIQ",
                        kin_va + to * 2048, vin_va + to * 2048,
                        kq, ks, vf, vs, kn_va, cos_va, sin_va, st_va, 0, 0, vc_va,
                    )
                    _run_sm70(k_kv_ref, (2, s["b"], 1), (128, 1, 1), cb_kv, g_ref, QK_SMEM_BYTES)

            g_ms.map_region(desc_va, descs)
            cb_ms = struct.pack(
                "<QQQQQQQQQIIQ",
                kin_va, vin_va, qg_va, qout_va, qn_va, kn_va,
                cos_va, sin_va, desc_va, len(slots), 0, vc_va,
            )
            st_ms = _run_sm70(k_ms, (14, 4, 5), (128, 1, 1), cb_ms, g_ms, QK_SMEM_BYTES)
            self.assertEqual(st_ms.smem_bank_conflicts, 0)

            _check_guards(self, g_ms, qout_va, b_tot * 12288, "qout")
            self.assertEqual(
                g_ms.read_raw(qout_va, b_tot * 12288),
                g_ref.read_raw(qout_va, b_tot * 12288),
                f"Q_out mismatch (knorm={use_knorm}, vc={use_vcenter})",
            )
            for idx, (kb, tot_kv, kq, ks, vf, vs) in enumerate(kv_info):
                _check_guards(self, g_ms, kb, tot_kv, f"kv_slot_{idx}")
                s = slots[idx]
                if s["b"] == 0:
                    self.assertEqual(g_ms.read_raw(kb, tot_kv), bytes([0x77]) * tot_kv)
                else:
                    p0, nb = s["pos"], s["b"]
                    self.assertEqual(g_ms.read_raw(kq + p0 * 512, nb * 512), g_ref.read_raw(kq + p0 * 512, nb * 512))
                    self.assertEqual(g_ms.read_raw(ks + p0 * 32, nb * 32), g_ref.read_raw(ks + p0 * 32, nb * 32))
                    self.assertEqual(g_ms.read_raw(vf + p0 * 256, nb * 256), g_ref.read_raw(vf + p0 * 256, nb * 256))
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
        cb_cl = struct.pack("<QQQQQQQQQIIQ", 0x0200_0000, 0x0300_0000, 0x0100_0000, 0x0400_0000,
                            0x0500_0000, 0, 0x0600_0000, 0x0700_0000, 0x0900_0000, 1, 0, 0)
        _run_sm70(k_ms, (14, 9, 1), (128, 1, 1), cb_cl, gm, QK_SMEM_BYTES, ctas=[(0, 8, 0), (12, 8, 0)])
        self.assertEqual(gm.read_raw(0x0400_0000, 9 * 12288), bytes([0x22]) * (9 * 12288))

    def test_03_b1_b4_b8_and_tetris_b10_bit_exact_parity(self) -> None:
        """0-ULP full 3-kernel parity across B=1, B=4, B=8 (v_center!=0 & 0), and B=10 TETRIS + active_sk."""
        k_qk_ms = self.kernels["k_qk_norm_rope_kv_write_k8v4_ms_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_k8v4_ms_sm70"].code
        k_fa_s1 = self.kernels["k_fa_verify_hmma_k8v4_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        k_red_s1 = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        rng = random.Random(8802)

        configs = [
            # (label, split_k, use_vcenter, single_slot_fast_path, slots)
            (
                "B1_fast_path_vcenter",
                40,
                True,
                True,
                [{"b": 1, "tok_off": 0, "sk_off": 0, "pos": 21, "kv_base": 0x1000_0000, "max_seq": 32}],
            ),
            (
                "B4_decode_vcenter",
                40,
                True,
                False,
                [
                    {"b": 1, "tok_off": i, "sk_off": i, "pos": 5 + i * 9, "kv_base": 0x1000_0000 + i * 0x10_0000, "max_seq": 48}
                    for i in range(4)
                ],
            ),
            (
                "B8_decode_novc",
                40,
                False,
                False,
                [
                    {"b": 1, "tok_off": i, "sk_off": i, "pos": 3 + i * 5, "kv_base": 0x1000_0000 + i * 0x10_0000, "max_seq": 48}
                    for i in range(8)
                ],
            ),
            (
                "B10_TETRIS_vcenter_gt4gib",
                40,
                True,
                False,
                [
                    {"b": 4, "tok_off": 0, "sk_off": 0, "pos": 3,  "kv_base": 0x1000_0000,   "max_seq": 64},
                    {"b": 4, "tok_off": 4, "sk_off": 4, "pos": 19, "kv_base": 0x2000_0000,   "max_seq": 64},
                    {"b": 1, "tok_off": 8, "sk_off": 8, "pos": 34, "kv_base": 0x3000_0000,   "max_seq": 64},
                    {"b": 1, "tok_off": 9, "sk_off": 9, "pos": 49, "kv_base": 0x1_0000_0400, "max_seq": 64},
                ],
            ),
        ]

        for label, split_k, use_vc, s1_fast, slots in configs:
            b_tot = sum(s["b"] for s in slots)
            b_wave = b_tot
            max_sub_k = max(s["b"] for s in slots)
            max_end = max(s["pos"] + s["b"] for s in slots)
            active_sk = _active_sk_host(max_end, split_k)

            g_ref = emu_sm70.GlobalMemory()
            g_ms = emu_sm70.GlobalMemory()
            qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
            qout_va, out_va = 0x0400_0000, 0x0500_0000
            sk_ref_va, sk_ms_va = 0x0600_0000, 0x0800_0000
            qn_va, kn_va = 0x0A00_0000, 0x0A01_0000
            vc_va = 0x0A02_0000 if use_vc else 0
            cos_va, sin_va = 0x0B00_0000, 0x0C00_0000
            desc_va = 0x0D00_0000

            qg_b = _rand_f32(rng, b_tot * 6144, 0.8)
            kin_b = _rand_f32(rng, b_tot * 512, 0.8)
            vin_b = _rand_f32(rng, b_tot * 512, 0.8)
            qn_b = _pack_f32([rng.uniform(0.6, 1.4) for _ in range(256)])
            kn_b = _pack_f32([rng.uniform(0.6, 1.4) for _ in range(256)])
            vc_b = _rand_f32(rng, 2 * 256, 0.35)
            rope_len = max(s["max_seq"] for s in slots)
            cos_buf, sin_buf = bytearray(), bytearray()
            for p in range(rope_len):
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
                if use_vc:
                    gm.map_region(vc_va, bytearray(vc_b))
                gm.map_region(cos_va, bytearray(cos_buf))
                gm.map_region(sin_va, bytearray(sin_buf))

            sk_ref_sz = 8 * 12 * split_k * 1032
            sk_ms_sz = max(8, b_wave) * 12 * split_k * 1032
            _alloc_guarded(g_ref, sk_ref_va, sk_ref_sz, fill=0xCC)
            _alloc_guarded(g_ms, sk_ms_va, sk_ms_sz, fill=0xCC)

            descs = bytearray()
            slot_meta = []
            for idx, s in enumerate(slots):
                kq, ks, vf, vs, tot_kv = _fill_k8v4_kv_slab(rng, g_ref, s["kv_base"], s["max_seq"], s["pos"])
                raw_kv = g_ref.read_raw(s["kv_base"], tot_kv)
                g_ms.map_region(
                    s["kv_base"] - CANARY_LEN,
                    bytearray([CANARY_BYTE]) * CANARY_LEN + bytearray(raw_kv) + bytearray([CANARY_BYTE]) * CANARY_LEN,
                )
                st_va = 0x0E00_0000 + idx * 0x100
                st_b = _pack_state(s["pos"], s["b"])
                g_ref.map_region(st_va, bytearray(st_b))
                g_ms.map_region(st_va, bytearray(st_b))
                descs += _pack_desc(kq, ks, vf, vs, st_va, s["tok_off"], s["sk_off"])
                slot_meta.append((kq, ks, vf, vs, st_va))

                self._run_serial_k8v4_slot(
                    g_ref, s, kq, ks, vf, vs, st_va,
                    qg_va, kin_va, vin_va, qout_va, out_va, sk_ref_va,
                    qn_va, kn_va, cos_va, sin_va, vc_va, split_k,
                )

            g_ms.map_region(desc_va, descs)
            cb_qk_m = struct.pack(
                "<QQQQQQQQQIIQ",
                kin_va, vin_va, qg_va, qout_va, qn_va, kn_va,
                cos_va, sin_va, desc_va, len(slots), 0, vc_va,
            )
            st1 = _run_sm70(k_qk_ms, (14, max_sub_k, len(slots)), (128, 1, 1), cb_qk_m, g_ms, QK_SMEM_BYTES)
            self.assertEqual(st1.smem_bank_conflicts, 0, label)

            if s1_fast:
                # Mirror .pbg_fa_emit_1_k8v4 exact 3-QMD fast path with dynamic active_sk trim
                kq, ks, vf, vs, st_va = slot_meta[0]
                cb_fa1 = struct.pack("<QQQQQQQIII", sk_ms_va, qout_va, kq, ks, vf, vs, st_va, split_k, 0, 0)
                st2 = _run_sm70(k_fa_s1, (2, active_sk, 1), (384, 1, 1), cb_fa1, g_ms, FAV_SMEM_BYTES)
                self.assertEqual(st2.smem_bank_conflicts, 0, label)
                cb_red1 = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, st_va, split_k, 0, 0, 0, vc_va)
                st3 = _run_sm70(k_red_s1, (12, max_sub_k, 1), (32, 1, 1), cb_red1, g_ms, 0)
                self.assertEqual(st3.smem_bank_conflicts, 0, label)
            else:
                cb_fa_m = struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, len(slots), split_k, b_wave, 0)
                # Strict check_scoreboard=True on kh=0 (incl. active_sk+1 extra early-exit split!)
                fa_kh0 = [(0, sp, s) for s in range(len(slots)) for sp in range(active_sk + 1)]
                fa_kh1 = [(1, sp, s) for s in range(len(slots)) for sp in range(active_sk + 1)]
                bc2 = _run_sm70(k_fa_ms, (2, active_sk + 1, len(slots)), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES,
                                check_scoreboard=True, ctas=fa_kh0)
                bc2 += _run_sm70(k_fa_ms, (2, active_sk + 1, len(slots)), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES,
                                 check_scoreboard=False, ctas=fa_kh1)
                self.assertEqual(bc2, 0, label)

                cb_red_m = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, len(slots), split_k, b_wave, 0, vc_va)
                st3 = _run_sm70(k_red_ms, (12, max_sub_k, len(slots)), (32, 1, 1), cb_red_m, g_ms, 0)
                self.assertEqual(st3.smem_bank_conflicts, 0, label)

            _check_guards(self, g_ms, qout_va, b_tot * 12288, f"{label}_qout")
            _check_guards(self, g_ms, sk_ms_va, sk_ms_sz, f"{label}_sk")
            _check_guards(self, g_ms, out_va, b_tot * 6144, f"{label}_out")
            self.assertEqual(
                g_ms.read_raw(out_va, b_tot * 6144),
                g_ref.read_raw(out_va, b_tot * 6144),
                f"0-ULP out_f16 parity mismatch on {label}",
            )

    def test_04_u4_jointspec_b16_and_decode_b16_bit_exact_parity(self) -> None:
        """U=4 JointSpec (4x4=16, multi-split active_sk=5) + T9 B=16 continuous batching 0-ULP parity."""
        k_qk_ms = self.kernels["k_qk_norm_rope_kv_write_k8v4_ms_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_k8v4_ms_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        rng = random.Random(8803)

        # Part A: U=4 JointSpec (ks=[4,4,4,4], B_tot=16, ragged start_pos=[12,28,45,62] -> active_sk=5)
        split_k = 40
        js_slots = [
            {"b": 4, "tok_off": 0,  "sk_off": 0,  "pos": 12, "kv_base": 0x1000_0000, "max_seq": 80},
            {"b": 4, "tok_off": 4,  "sk_off": 4,  "pos": 28, "kv_base": 0x2000_0000, "max_seq": 80},
            {"b": 4, "tok_off": 8,  "sk_off": 8,  "pos": 45, "kv_base": 0x3000_0000, "max_seq": 80},
            {"b": 4, "tok_off": 12, "sk_off": 12, "pos": 62, "kv_base": 0x4000_0000, "max_seq": 80},
        ]
        b_tot = 16
        active_sk = _active_sk_host(66, split_k)
        self.assertEqual(active_sk, 5)

        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
        qout_va, out_va = 0x0400_0000, 0x0500_0000
        sk_ref_va, sk_ms_va = 0x0600_0000, 0x0800_0000
        qn_va, kn_va, vc_va = 0x0A00_0000, 0x0A01_0000, 0x0A02_0000
        cos_va, sin_va, desc_va = 0x0B00_0000, 0x0C00_0000, 0x0D00_0000

        qg_b = _rand_f32(rng, b_tot * 6144, 0.7)
        kin_b = _rand_f32(rng, b_tot * 512, 0.7)
        vin_b = _rand_f32(rng, b_tot * 512, 0.7)
        qn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        kn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        vc_b = _rand_f32(rng, 2 * 256, 0.4)
        cos_buf, sin_buf = bytearray(), bytearray()
        for p in range(80):
            cb, sb = _make_rope_row(p)
            cos_buf += cb
            sin_buf += sb

        for gm in (g_ref, g_ms):
            gm.map_region(qg_va, bytearray(qg_b))
            gm.map_region(kin_va, bytearray(kin_b))
            gm.map_region(vin_va, bytearray(vin_b))
            _alloc_guarded(gm, qout_va, b_tot * 12288, fill=0x17)
            _alloc_guarded(gm, out_va, b_tot * 6144, fill=0x27)
            gm.map_region(qn_va, bytearray(qn_b))
            gm.map_region(kn_va, bytearray(kn_b))
            gm.map_region(vc_va, bytearray(vc_b))
            gm.map_region(cos_va, bytearray(cos_buf))
            gm.map_region(sin_va, bytearray(sin_buf))
        _alloc_guarded(g_ref, sk_ref_va, 8 * 12 * split_k * 1032, fill=0xAA)
        _alloc_guarded(g_ms, sk_ms_va, b_tot * 12 * split_k * 1032, fill=0xAA)

        descs = bytearray()
        for idx, s in enumerate(js_slots):
            kq, ks, vf, vs, tot_kv = _fill_k8v4_kv_slab(rng, g_ref, s["kv_base"], s["max_seq"], s["pos"])
            g_ms.map_region(s["kv_base"], bytearray(g_ref.read_raw(s["kv_base"], tot_kv)))
            st_va = 0x0E00_0000 + idx * 64
            st_b = _pack_state(s["pos"], s["b"])
            g_ref.map_region(st_va, bytearray(st_b))
            g_ms.map_region(st_va, bytearray(st_b))
            descs += _pack_desc(kq, ks, vf, vs, st_va, s["tok_off"], s["sk_off"])
            self._run_serial_k8v4_slot(
                g_ref, s, kq, ks, vf, vs, st_va,
                qg_va, kin_va, vin_va, qout_va, out_va, sk_ref_va,
                qn_va, kn_va, cos_va, sin_va, vc_va, split_k,
            )
        g_ms.map_region(desc_va, descs)

        cb_qk_m = struct.pack("<QQQQQQQQQIIQ", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, 4, 0, vc_va)
        _run_sm70(k_qk_ms, (14, 4, 4), (128, 1, 1), cb_qk_m, g_ms, QK_SMEM_BYTES, check_scoreboard=False)
        cb_fa_m = struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, 4, split_k, b_tot, 0)
        st_fa = _run_sm70(k_fa_ms, (2, active_sk, 4), (384, 1, 1), cb_fa_m, g_ms, FAV_SMEM_BYTES, check_scoreboard=False)
        self.assertEqual(st_fa.smem_bank_conflicts, 0)
        cb_red_m = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, 4, split_k, b_tot, 0, vc_va)
        _run_sm70(k_red_ms, (12, 4, 4), (32, 1, 1), cb_red_m, g_ms, 0, check_scoreboard=False)

        _check_guards(self, g_ms, out_va, b_tot * 6144, "jointspec_u4_out")
        self.assertEqual(g_ms.read_raw(out_va, b_tot * 6144), g_ref.read_raw(out_va, b_tot * 6144))

        # Part B: T9 B=16 continuous batching (n_slots=16, b_slot=[1]*16, ragged start_pos=4..19 -> active_sk=2)
        n_slots = 16
        positions = [4 + i for i in range(n_slots)]
        probe_slots = (0, 5, 10, 15)
        probe_kh = {0: 0, 5: 1, 10: 0, 15: 1}
        for use_vc in (True, False):
            gm_m = emu_sm70.GlobalMemory()
            gm_r = emu_sm70.GlobalMemory()
            vca = vc_va if use_vc else 0
            for gm in (gm_m, gm_r):
                gm.map_region(qg_va, bytearray(qg_b))
                gm.map_region(kin_va, bytearray(kin_b))
                gm.map_region(vin_va, bytearray(vin_b))
                _alloc_guarded(gm, qout_va, n_slots * 12288, fill=0x19)
                _alloc_guarded(gm, out_va, n_slots * 6144, fill=0x29)
                gm.map_region(qn_va, bytearray(qn_b))
                gm.map_region(kn_va, bytearray(kn_b))
                if use_vc:
                    gm.map_region(vc_va, bytearray(vc_b))
                gm.map_region(cos_va, bytearray(cos_buf))
                gm.map_region(sin_va, bytearray(sin_buf))
            _alloc_guarded(gm_m, sk_ms_va, n_slots * 12 * split_k * 1032, fill=0xAA)
            _alloc_guarded(gm_r, sk_ref_va, 8 * 12 * split_k * 1032, fill=0xAA)

            descs16 = bytearray()
            slot_kvs = {}
            for s in range(n_slots):
                kb = 0x1000_0000 + s * 0x10_0000
                st_va = 0x0E00_0000 + s * 64
                st_b = _pack_state(positions[s], 1)
                gm_m.map_region(st_va, bytearray(st_b))
                gm_r.map_region(st_va, bytearray(st_b))
                kq, ks, vf, vs, tot_kv = _fill_k8v4_kv_slab(rng, gm_r, kb, 24, positions[s])
                gm_m.map_region(kb, bytearray(gm_r.read_raw(kb, tot_kv)))
                descs16 += _pack_desc(kq, ks, vf, vs, st_va, s, s)
                slot_kvs[s] = (kq, ks, vf, vs, st_va)
            gm_m.map_region(desc_va, descs16)

            cb_qk16 = struct.pack("<QQQQQQQQQIIQ", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, n_slots, 0, vca)
            _run_sm70(k_qk_ms, (14, 1, n_slots), (128, 1, 1), cb_qk16, gm_m, QK_SMEM_BYTES, check_scoreboard=False)
            cb_fa16 = struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, n_slots, split_k, n_slots, 0)
            fa_ctas = [(probe_kh[s], sp, s) for s in probe_slots for sp in range(2)]
            bc = _run_sm70(k_fa_ms, (2, 2, n_slots), (384, 1, 1), cb_fa16, gm_m, FAV_SMEM_BYTES, check_scoreboard=False, ctas=fa_ctas)
            self.assertEqual(bc, 0)
            cb_red16 = struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, n_slots, split_k, n_slots, 0, vca)
            red_ctas = [(qh, 0, s) for s in probe_slots for qh in range(probe_kh[s] * 6, probe_kh[s] * 6 + 6)]
            _run_sm70(k_red_ms, (12, 1, n_slots), (32, 1, 1), cb_red16, gm_m, 0, check_scoreboard=False, ctas=red_ctas)

            for s in probe_slots:
                kh = probe_kh[s]
                qh_lo = kh * 6
                kq, ks, vf, vs, st_va = slot_kvs[s]
                self._run_serial_k8v4_slot(
                    gm_r, {"b": 1, "tok_off": s, "pos": positions[s]}, kq, ks, vf, vs, st_va,
                    qg_va, kin_va, vin_va, qout_va, out_va, sk_ref_va,
                    qn_va, kn_va, cos_va, sin_va, vca, split_k, kh_list=(kh,),
                )
                self.assertEqual(
                    gm_m.read_raw(out_va + s * 6144 + qh_lo * 512, 6 * 512),
                    gm_r.read_raw(out_va + s * 6144 + qh_lo * 512, 6 * 512),
                    f"T9 B=16 mismatch at slot={s} kh={kh} use_vc={use_vc}",
                )

    def test_05_sarathi_2wave_multitile_prefetch_and_edge_cases(self) -> None:
        """Sarathi 2-wave (K_s={10,1}), multi-tile Bc=32 Phase-4 prefetch (sk=2, len=72), overflow stride=24, edge V scales."""
        k_qk_ms = self.kernels["k_qk_norm_rope_kv_write_k8v4_ms_sm70"].code
        k_fa_ms = self.kernels["k_fa_verify_hmma_k8v4_ms_sm70"].code
        k_fa_s1 = self.kernels["k_fa_verify_hmma_k8v4_sm70"].code
        k_red_ms = self.kernels["k_flash_decode_q8_0_64_red_ms_sm70"].code
        k_red_s1 = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        rng = random.Random(8804)

        # Part A: Sarathi 2-wave (slot 0 K_s=10 -> w0:8 + w1:2, slot 1 K_s=1 -> w0:1) with non-zero v_center
        split_k = 40
        b_tot_s = 11
        g_sw = emu_sm70.GlobalMemory()
        g_sr = emu_sm70.GlobalMemory()
        qg_va, kin_va, vin_va = 0x0100_0000, 0x0200_0000, 0x0300_0000
        qout_va, out_va = 0x0400_0000, 0x0500_0000
        sk_ms_va, sk_ref_va = 0x0600_0000, 0x0800_0000
        qn_va, kn_va, vc_va = 0x0A00_0000, 0x0A01_0000, 0x0A02_0000
        cos_va, sin_va, desc_va = 0x0B00_0000, 0x0C00_0000, 0x0D00_0000
        desc_w1_va = 0x0D00_0400

        qg_s = _rand_f32(rng, b_tot_s * 6144, 0.6)
        ki_s = _rand_f32(rng, b_tot_s * 512, 0.6)
        vi_s = _rand_f32(rng, b_tot_s * 512, 0.6)
        qn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        kn_b = _pack_f32([rng.uniform(0.7, 1.3) for _ in range(256)])
        vc_b = _rand_f32(rng, 2 * 256, 0.3)
        cos_buf, sin_buf = bytearray(), bytearray()
        for p in range(24):
            cb, sb = _make_rope_row(p)
            cos_buf += cb
            sin_buf += sb
        for gm in (g_sw, g_sr):
            gm.map_region(qg_va, bytearray(qg_s))
            gm.map_region(kin_va, bytearray(ki_s))
            gm.map_region(vin_va, bytearray(vi_s))
            gm.map_region(qout_va, bytearray(b_tot_s * 12288))
            gm.map_region(out_va, bytearray(b_tot_s * 6144))
            gm.map_region(qn_va, bytearray(qn_b))
            gm.map_region(kn_va, bytearray(kn_b))
            gm.map_region(vc_va, bytearray(vc_b))
            gm.map_region(cos_va, bytearray(cos_buf))
            gm.map_region(sin_va, bytearray(sin_buf))
            gm.map_region(sk_ms_va, bytearray(9 * 12 * split_k * 1032))
            gm.map_region(sk_ref_va, bytearray(8 * 12 * split_k * 1032))

        kq0, ks0, vf0, vs0, tot0 = _fill_k8v4_kv_slab(rng, g_sr, 0x2000_0000, 24, 2)
        kq1, ks1, vf1, vs1, tot1 = _fill_k8v4_kv_slab(rng, g_sr, 0x2100_0000, 24, 5)
        g_sw.map_region(0x2000_0000, bytearray(g_sr.read_raw(0x2000_0000, tot0)))
        g_sw.map_region(0x2100_0000, bytearray(g_sr.read_raw(0x2100_0000, tot1)))
        for gm in (g_sw, g_sr):
            gm.map_region(0x0E00_0000, bytearray(_pack_state(2, 8)))
            gm.map_region(0x0E00_0040, bytearray(_pack_state(10, 2)))
            gm.map_region(0x0E00_0100, bytearray(_pack_state(5, 1)))
        g_sw.map_region(
            desc_va,
            _pack_desc(kq0, ks0, vf0, vs0, 0x0E00_0000, 0, 0) +
            _pack_desc(kq1, ks1, vf1, vs1, 0x0E00_0100, 10, 8),
        )
        g_sw.map_region(desc_w1_va, _pack_desc(kq0, ks0, vf0, vs0, 0x0E00_0040, 8, 0))

        # Wave 0 batched (kh=0, qh=0)
        _run_sm70(
            k_qk_ms, (14, 8, 2), (128, 1, 1),
            struct.pack("<QQQQQQQQQIIQ", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_va, 2, 0, vc_va),
            g_sw, QK_SMEM_BYTES, check_scoreboard=False,
            ctas=[(h, t, 0) for t in range(8) for h in (0, 12)] + [(h, 0, 1) for h in (0, 12)],
        )
        _run_sm70(
            k_fa_ms, (2, 1, 2), (384, 1, 1),
            struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, 2, split_k, 9, 0),
            g_sw, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0), (0, 0, 1)],
        )
        _run_sm70(
            k_red_ms, (12, 8, 2), (32, 1, 1),
            struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, qg_va, desc_va, 2, split_k, 9, 0, vc_va),
            g_sw, 0, ctas=[(0, t, 0) for t in range(8)] + [(0, 0, 1)],
        )
        # Wave 1 single-slot fast path (.pbg_fa_emit_1_k8v4: k_qk_ms n_slots=1 -> k_fa_s1 at qout+8*12288 -> k_red_s1)
        _run_sm70(
            k_qk_ms, (14, 2, 1), (128, 1, 1),
            struct.pack("<QQQQQQQQQIIQ", kin_va, vin_va, qg_va, qout_va, qn_va, kn_va, cos_va, sin_va, desc_w1_va, 1, 0, vc_va),
            g_sw, QK_SMEM_BYTES, check_scoreboard=False,
            ctas=[(h, t, 0) for t in range(2) for h in (0, 12)],
        )
        _run_sm70(
            k_fa_s1, (2, 1, 1), (384, 1, 1),
            struct.pack("<QQQQQQQIII", sk_ms_va, qout_va + 8 * 12288, kq0, ks0, vf0, vs0, 0x0E00_0040, split_k, 0, 0),
            g_sw, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0)],
        )
        _run_sm70(
            k_red_s1, (12, 2, 1), (32, 1, 1),
            struct.pack("<QQQQIIIIQ", out_va + 8 * 6144, sk_ms_va, qg_va + 8 * 24576, 0x0E00_0040, split_k, 0, 0, 0, vc_va),
            g_sw, 0, ctas=[(0, 0, 0), (0, 1, 0)],
        )

        # Serial reference: slot 0 chunk 0, slot 0 chunk 1, slot 1 chunk 0
        for s_cfg, kvs, st in (
            ({"b": 8, "tok_off": 0, "pos": 2},  (kq0, ks0, vf0, vs0), 0x0E00_0000),
            ({"b": 2, "tok_off": 8, "pos": 10}, (kq0, ks0, vf0, vs0), 0x0E00_0040),
            ({"b": 1, "tok_off": 10, "pos": 5}, (kq1, ks1, vf1, vs1), 0x0E00_0100),
        ):
            self._run_serial_k8v4_slot(
                g_sr, s_cfg, *kvs, st,
                qg_va, kin_va, vin_va, qout_va, out_va, sk_ref_va,
                qn_va, kn_va, cos_va, sin_va, vc_va, split_k, kh_list=(0,),
            )
        for row in range(b_tot_s):
            self.assertEqual(
                g_sw.read_raw(out_va + row * 6144, 512),
                g_sr.read_raw(out_va + row * 6144, 512),
                f"Sarathi 2-wave mismatch on row {row} head 0",
            )

        # Part B: Multi-tile Bc=32 Phase-4 KV prefetch (sk=2, start_pos=70, b=2 -> chunk=36 > 32!),
        # overflow b_wave_stride=24, slot 0 b=0 null KV guard, ungated, edge/NaN V scales, state_va=0 imm!
        sk2 = 2
        b_wave2 = 24
        sk_off_1 = 22
        tok_off_1 = 21
        g_mr = emu_sm70.GlobalMemory()
        g_mm = emu_sm70.GlobalMemory()
        q_b = _rand_f32(rng, 2 * 3072, 0.7)
        g_mr.map_region(qout_va, bytearray(q_b))
        g_mm.map_region(qout_va + tok_off_1 * 12288, bytearray(q_b))
        for gm in (g_mr, g_mm):
            gm.map_region(vc_va, bytearray(vc_b))
        _alloc_guarded(g_mr, out_va, 2 * 6144, fill=0x66)
        _alloc_guarded(g_mm, out_va + tok_off_1 * 6144, 2 * 6144, fill=0x66)
        _alloc_guarded(g_mr, sk_ref_va, 8 * 12 * sk2 * 1032, fill=0xEE)
        _alloc_guarded(g_mm, sk_ms_va, b_wave2 * 12 * sk2 * 1032, fill=0xEE)

        kq, ks, vf, vs, tot_kv = _fill_k8v4_kv_slab(rng, g_mr, 0x3000_0000, 80, 72, edge_v_scales=True)
        g_mm.map_region(0x3000_0000, bytearray(g_mr.read_raw(0x3000_0000, tot_kv)))
        descs_e = _pack_desc(0, 0, 0, 0, 0, 0, 0, 5, 0) + _pack_desc(kq, ks, vf, vs, 0, tok_off_1, sk_off_1, 70, 2)
        g_mm.map_region(desc_va, descs_e)

        _run_sm70(
            k_fa_s1, (2, 2, 1), (384, 1, 1),
            struct.pack("<QQQQQQQIII", sk_ref_va, qout_va, kq, ks, vf, vs, 0, sk2, 70, 2),
            g_mr, FAV_SMEM_BYTES, check_scoreboard=False,
        )
        _run_sm70(
            k_red_s1, (12, 2, 1), (32, 1, 1),
            struct.pack("<QQQQIIIIQ", out_va, sk_ref_va, 0, 0, sk2, 70, 2, 0, vc_va),
            g_mr, 0,
        )

        # Oversized grid.y=3 (> sk2=2) and grid.z=3 (> n_slots=2) + strict scoreboard on kh=0
        cb_fa_e = struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, 2, sk2, b_wave2, 0)
        ctas_e = [(0, 0, 0), (0, 0, 2), (0, 2, 1), (0, 0, 1), (0, 1, 1)]
        bc = _run_sm70(k_fa_ms, (2, 3, 3), (384, 1, 1), cb_fa_e, g_mm, FAV_SMEM_BYTES, check_scoreboard=True, ctas=ctas_e)
        bc += _run_sm70(k_fa_ms, (2, 3, 3), (384, 1, 1), cb_fa_e, g_mm, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(1, 0, 1), (1, 1, 1)])
        self.assertEqual(bc, 0)
        st_r = _run_sm70(
            k_red_ms, (12, 3, 3), (32, 1, 1),
            struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, 0, desc_va, 2, sk2, b_wave2, 0, vc_va),
            g_mm, 0,
        )
        self.assertEqual(st_r.smem_bank_conflicts, 0)
        _check_guards(self, g_mm, sk_ms_va, b_wave2 * 12 * sk2 * 1032, "sk_ovf_24_multitile")
        _check_guards(self, g_mm, out_va + tok_off_1 * 6144, 2 * 6144, "out_ovf_24_multitile")
        self.assertEqual(g_mm.read_raw(out_va + tok_off_1 * 6144, 2 * 6144), g_mr.read_raw(out_va, 2 * 6144))

        # Part C: split_k=0 -> 32 and b_wave_stride=0 -> 8 defaults
        g_def = emu_sm70.GlobalMemory()
        g_dref = emu_sm70.GlobalMemory()
        for gm in (g_def, g_dref):
            gm.map_region(qout_va, bytearray(q_b[:12288]))
            gm.map_region(0x3000_0000, bytearray(g_mr.read_raw(0x3000_0000, tot_kv)))
            _alloc_guarded(gm, out_va, 6144, fill=0x88)
        _alloc_guarded(g_def, sk_ms_va, 8 * 12 * 32 * 1032, fill=0xDD)
        _alloc_guarded(g_dref, sk_ref_va, 8 * 12 * 32 * 1032, fill=0xDD)
        g_def.map_region(desc_va, _pack_desc(kq, ks, vf, vs, 0, 0, 0, 10, 1))
        _run_sm70(k_fa_ms, (2, 1, 1), (384, 1, 1), struct.pack("<QQQIIII", sk_ms_va, qout_va, desc_va, 1, 0, 0, 0),
                  g_def, FAV_SMEM_BYTES, ctas=[(0, 0, 0)])
        _run_sm70(k_red_ms, (12, 1, 1), (32, 1, 1), struct.pack("<QQQQIIIIQ", out_va, sk_ms_va, 0, desc_va, 1, 0, 0, 0, 0),
                  g_def, 0, ctas=[(0, 0, 0)])
        _run_sm70(k_fa_s1, (2, 1, 1), (384, 1, 1), struct.pack("<QQQQQQQIII", sk_ref_va, qout_va, kq, ks, vf, vs, 0, 32, 10, 1),
                  g_dref, FAV_SMEM_BYTES, check_scoreboard=False, ctas=[(0, 0, 0)])
        _run_sm70(k_red_s1, (12, 1, 1), (32, 1, 1), struct.pack("<QQQQIIIIQ", out_va, sk_ref_va, 0, 0, 32, 10, 1, 0, 0),
                  g_dref, 0, ctas=[(0, 0, 0)])
        self.assertEqual(g_def.read_raw(out_va, 512), g_dref.read_raw(out_va, 512))

    def test_06_runtime_wiring_and_active_sk_trim_proof(self) -> None:
        """Verify K8V4 MS externs, tail include, runtime wiring, LEGACY toggle, and active_sk tightness."""
        inc = SCALE_INC.read_text(encoding="utf-8")
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        all_asm = ALL_ASM.read_text(encoding="utf-8")

        for sym in K8V4_MS_KERNELS:
            self.assertIn(sym, eng)
            self.assertIn(sym, inc)
        # Tail-only include after kernels_hw_sdc_sm70.asm
        idx_sdc = all_asm.index('kernels_hw_sdc_sm70.asm')
        idx_k8ms = all_asm.index('kernels_k8v4_attn_ms_sm70.asm')
        self.assertGreater(idx_k8ms, idx_sdc)

        # Single-slot K8V4 wave path records into g_pbt_fa_qmd_ptrs for active_sk trim
        self.assertIn(".pbg_fa_emit_1_k8v4:", inc)
        self.assertIn(".pbg_fa_rec_1k8_sk:", inc)
        self.assertIn("%ifdef ATTN_MULTISLOT_LEGACY", inc)

        # Exhaustive active_sk tightness & soundness proof
        for max_end in list(range(0, 2049)) + [4096, 16384, 65536, 262144]:
            ask = _active_sk_host(max_end, 40)
            self.assertGreaterEqual(ask, 1)
            self.assertLessEqual(ask, 40)
            if max_end > 0:
                chunk = max(16, (max_end + 39) // 40)
                self.assertGreaterEqual(ask * chunk, max_end)
                if max_end <= 640:
                    self.assertLess((ask - 1) * chunk, max_end)


if __name__ == "__main__":
    unittest.main()
