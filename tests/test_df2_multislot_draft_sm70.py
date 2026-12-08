# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU SM70 SASS emulator & runtime contract suite for batched multi-slot
DFlash2 speculative draft (U = 2..4, B_blk = 8*U <= 32, +0 B VRAM):

  1. k_df2_ms_gather_f16_sm70             (Phase 2A F32->F16 + Phase 2C F16->F16)
  2. k_df2_qk_norm_rope_ring_ms_sm70      (Phase 2A batched 5L K-norm+RoPE+ring write)
  3. k_df2_swa_attn_b8_hmma_ms_sm70       (Phase 2B multi-slot HMMA.884 SWA Stage 1)
  4. k_df2_swa_attn_b8_splitk_red_ms_sm70 (Phase 2B multi-slot Split-K=16 LSE reduce)
  5. k_df2_selector_walk_ms_sm70          (Phase 2C GPU-0 parallel Markov walk)
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import platform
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

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"
JSPEC_INC = REPO_ROOT / "engine" / "qwen38" / "joint_spec_runtime.inc"
SCALE_INC = REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"

PREFIX_BYTES = 1458176
PREFIX_SHA256 = "d34f5c8f52fdfe2be9c6adecf5e0e8e9a161691a3b5d5a5ed8f52c65e9c851ff"
NEW_KERNELS_ORDER = (
    "k_df2_ms_gather_f16_sm70",
    "k_df2_qk_norm_rope_ring_ms_sm70",
    "k_df2_swa_attn_b8_hmma_ms_sm70",
    "k_df2_swa_attn_b8_splitk_red_ms_sm70",
    "k_df2_selector_walk_ms_sm70",
)
NEW_KERNELS_BYTES = 25600
NEW_KERNELS_SHA256 = "6838c712530b58f503318f107e88d5290b1a71ec5627637164dd496dedd5b15f"

CANARY_BYTE = 0xA5
CANARY_LEN = 256
RING_CAP = 2048
RING_LAYER_BYTES = RING_CAP * 4 * 128 * 2  # 0x200000 = 2 MiB
RING_V_OFF = 5 * RING_LAYER_BYTES          # 0xA00000 = 10 MiB
SWA_SK_STRIDE = 0x110000
SWA_SMEM_BYTES = 0x4900
SWA_REF_SMEM_BYTES = 0x4800
IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _rand_f32(rng: random.Random, n: int, scale: float = 1.0) -> bytes:
    return _pack_f32([rng.gauss(0.0, scale) for _ in range(n)])


def _rand_f16_bytes(rng: random.Random, n: int, scale: float = 0.5) -> bytes:
    return struct.pack(f"<{n}e", *(max(-4.0, min(4.0, rng.gauss(0.0, scale))) for _ in range(n)))


def _make_df2_rope_row(pos: int) -> tuple[bytes, bytes]:
    c = []
    s = []
    for i in range(64):
        inv_f = 1000000.0 ** (-2.0 * i / 128.0)
        ang = pos * inv_f
        c.append(math.cos(ang))
        s.append(math.sin(ang))
    return _pack_f32(c), _pack_f32(s)


def _pack_ctx_desc(ring_k: int, ring_v: int, pos: int, src_tap_row: int) -> bytes:
    return struct.pack("<QQIIQ", ring_k, ring_v, pos, src_tap_row, 0)


def _pack_slot_desc(
    ring_k: int,
    ring_v: int,
    ctx_len: int,
    b_blk: int = 8,
    anchor: int = 0,
    n_steps: int = 0,
    mask_off: int = 0,
    out_off: int = 0,
) -> bytes:
    return struct.pack(
        "<QQIIIIIIQQQ",
        ring_k,
        ring_v,
        ctx_len,
        b_blk,
        anchor,
        n_steps,
        mask_off,
        out_off,
        0,
        0,
        0,
    )


def _alloc_guarded(gmem: emu_sm70.GlobalMemory, base: int, size: int, fill: int = 0) -> int:
    buf = bytearray([CANARY_BYTE]) * (CANARY_LEN + size + CANARY_LEN)
    if fill != CANARY_BYTE:
        buf[CANARY_LEN : CANARY_LEN + size] = bytes([fill]) * size
    gmem.map_region(base - CANARY_LEN, buf)
    return base


def _check_guards(tc: unittest.TestCase, gmem: emu_sm70.GlobalMemory, base: int, size: int, label: str) -> None:
    expected = bytes([CANARY_BYTE]) * CANARY_LEN
    tc.assertEqual(gmem.read_raw(base - CANARY_LEN, CANARY_LEN), expected, f"underflow on {label}")
    tc.assertEqual(gmem.read_raw(base + size, CANARY_LEN), expected, f"overflow on {label}")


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


def _read_elf_rodata(obj_path: Path) -> bytes:
    raw = obj_path.read_bytes()
    (e_shoff,) = struct.unpack_from("<Q", raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off = shdrs[e_shstrndx][4]
    for sh in shdrs:
        end = raw.index(b"\x00", shstr_off + sh[0])
        if raw[shstr_off + sh[0] : end] == b".rodata":
            return raw[sh[4] : sh[4] + sh[5]]
    raise AssertionError(".rodata not found")


def _active_sk_model(s: int) -> int:
    lo = s - 2047 if s > 2047 else 0
    n_ctx = s - lo
    chunk = max(16, (n_ctx + 15) >> 4)
    active = 1
    for sk in range(1, 16):
        if lo + sk * chunk < s:
            active = sk + 1
    return active


def _pack_planar_q8_0(rng: random.Random, vocab: int, dim: int = 256) -> bytes:
    q = bytes(rng.randrange(256) for _ in range(vocab * dim))
    n_blk = dim // 32
    d = struct.pack(f"<{vocab * n_blk}e", *(rng.uniform(0.005, 0.08) for _ in range(vocab * n_blk)))
    return q + d


@unittest.skipUnless(OBJ_PATH.is_file(), "requires built build/kernels_all_q38.o")
class TestDf2MultislotDraftSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(OBJ_PATH)

    def test_static_invariants_all_five_ms_kernels(self) -> None:
        """All 5 new kernels pass 128-bit round-trip, 0 err/warn/note, rd/wr stall>=2, MaxR & prefix SHA."""
        specs = [
            ("k_df2_ms_gather_f16_sm70", 29, 0, 128),
            ("k_df2_qk_norm_rope_ring_ms_sm70", 43, 0, 160),
            ("k_df2_swa_attn_b8_hmma_ms_sm70", 93, SWA_SMEM_BYTES, 1024),
            ("k_df2_swa_attn_b8_splitk_red_ms_sm70", 43, 0, 192),
            ("k_df2_selector_walk_ms_sm70", 45, 0x1000, 320),
        ]
        entries = audit_sass_sm70.kernel_entries(OBJ_PATH)
        entry_names = {n for _, n in entries}
        self.assertGreaterEqual(len(entries), 179)

        suffix_blob = bytearray()
        for name, max_r_lim, smem_lim, max_slots in specs:
            self.assertIn(name, entry_names)
            raw = self.kernels[name].code
            suffix_blob.extend(raw)
            insns = list(codec.instructions(raw, base=0, arch="SM70"))
            self.assertGreater(len(insns), 16)
            self.assertLessEqual(len(insns), max_slots)
            self.assertLessEqual(smem_lim, 0x10000)

            text = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(text, arch="SM70", base=0), raw, f"round-trip failed: {name}")

            pc_to_idx = {i.pc: idx for idx, i in enumerate(insns)}
            max_r = -1
            max_loop = 0
            for idx, ins in enumerate(insns):
                op = ins.form.name
                self.assertNotIn("IMNMX", op, f"IMNMX forbidden on SM70: {name}@{ins.pc:#x}")
                self.assertNotEqual(ins.control.wr, 6, f"bar 6 write forbidden: {name}@{ins.pc:#x}")
                self.assertNotEqual(ins.control.rd, 6, f"bar 6 read forbidden: {name}@{ins.pc:#x}")
                eff = hazards.operands(ins)
                self.assertEqual(eff.malformed, [], f"malformed operands: {name}@{ins.pc:#x}")
                rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if rmask:
                    max_r = max(max_r, rmask.bit_length() - 1)

                t = ins.text("SM70").lstrip()
                uncond = not t.startswith("@")
                succs: list[int] = []
                if not (op.startswith("EXIT") and uncond) and not (op.startswith("BRA") and uncond):
                    if idx + 1 < len(insns):
                        succs.append(idx + 1)
                if "BRA" in op:
                    m = re.search(r"0x([0-9a-fA-F]+)", t)
                    if m:
                        tgt = int(m.group(1), 16)
                        if tgt < ins.pc:
                            max_loop = max(max_loop, (ins.pc - tgt) // 16 + 1)
                        if tgt in pc_to_idx:
                            succs.append(pc_to_idx[tgt])
                # GV100 silicon arm-window law: rd_bar/wr_bar stall >= 2 before DEPBAR on same bar
                c = ins.control
                for si in succs:
                    swt = insns[si].control.wait
                    if c.rd < 6 and (swt & (1 << c.rd)):
                        self.assertGreaterEqual(
                            c.stall, 2, f"{name}@{ins.pc:#x}->{insns[si].pc:#x}: rd_bar={c.rd} stall={c.stall}<2"
                        )
                    if c.wr < 6 and (swt & (1 << c.wr)):
                        self.assertGreaterEqual(
                            c.stall, 2, f"{name}@{ins.pc:#x}->{insns[si].pc:#x}: wr_bar={c.wr} stall={c.stall}<2"
                        )

            self.assertLessEqual(max_r, max_r_lim, f"{name}: MaxR=R{max_r} > R{max_r_lim}")
            self.assertLessEqual(max_loop, 680, f"{name}: backward loop span {max_loop} > 680 slots (L0I$)")
            self.assertEqual(hazards.audit(insns), [], f"{name}: non-empty hazards.audit findings")

        ro = _read_elf_rodata(OBJ_PATH)
        self.assertGreaterEqual(len(ro), PREFIX_BYTES + NEW_KERNELS_BYTES)
        self.assertEqual(hashlib.sha256(ro[:PREFIX_BYTES]).hexdigest(), PREFIX_SHA256)
        self.assertEqual(len(suffix_blob), NEW_KERNELS_BYTES)
        self.assertEqual(hashlib.sha256(bytes(suffix_blob)).hexdigest(), NEW_KERNELS_SHA256)
        n_chk, hard_errs, mio_war = check_raw_sm70.audit_object(OBJ_PATH, disasm_mode="builtin")
        self.assertGreaterEqual(n_chk, 179)
        self.assertEqual((hard_errs, mio_war), (0, 0))

    def test_gather_f16_ms_mode0_and_mode1_bit_exact(self) -> None:
        """0-ULP parity for mode=0 (F32->clamped F16 vs PR #7) and mode=1 (raw F16 copy), >4 GiB VAs."""
        k_ms = self.kernels["k_df2_ms_gather_f16_sm70"].code
        k_ref = self.kernels["k_pr7_tap_f32_to_f16_clamped_sm70"].code
        rng = random.Random(3401)

        # Mode 0: cols=5120, non-contiguous src_tap_rows, special FP32 values (NaN/Inf/clamp/-0.0)
        cols = 5120
        n_src_rows = 12
        src_rows = [11, 2, 0, 7]
        b_ctx = len(src_rows)
        src_u32 = list(struct.unpack(f"<{n_src_rows * cols}I", _rand_f32(rng, n_src_rows * cols, 12000.0)))
        specials = [
            0x7FC00001,  # qNaN -> 0.0
            0xFFC01234,  # -qNaN -> 0.0
            0x7F800000,  # +Inf -> +65504
            0xFF800000,  # -Inf -> -65504
            0x49742400,  # +1e6 -> +65504
            0xC9742400,  # -1e6 -> -65504
            0x80000000,  # -0.0
            0x00000001,  # tiny subnormal
            0x477FE000,  # +65504 exact
            0xC77FE000,  # -65504 exact
        ]
        for r in src_rows:
            for j, bits in enumerate(specials):
                src_u32[r * cols + j] = bits
                src_u32[r * cols + 508 + j] = bits
        src_bytes = struct.pack(f"<{len(src_u32)}I", *src_u32)

        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        src_va = 0x1_0100_0000
        dst_va = 0x1_0200_0000
        map_va = 0x1_0300_0000
        st_va = 0x1_0400_0000

        g_ref.map_region(src_va, bytearray(src_bytes))
        _alloc_guarded(g_ref, dst_va, b_ctx * cols * 2, fill=0x44)
        for t, sr in enumerate(src_rows):
            cb_r = struct.pack("<QQI", dst_va + t * cols * 2, src_va + sr * cols * 4, 0)
            _run_sm70(k_ref, (1, 1, 1), (256, 1, 1), cb_r, g_ref, 0)

        g_ms.map_region(src_va, bytearray(src_bytes))
        _alloc_guarded(g_ms, dst_va, b_ctx * cols * 2, fill=0x44)
        descs = b"".join(_pack_ctx_desc(0, 0, 100 + t, sr) for t, sr in enumerate(src_rows))
        g_ms.map_region(map_va, descs)
        st_buf = bytearray(64)
        struct.pack_into("<I", st_buf, 48, b_ctx)
        g_ms.map_region(st_va, st_buf)
        # Launch oversized grid.y = b_ctx + 2 to test t >= B_ctx early exit
        cb_m0 = struct.pack("<QQQQIII", dst_va, src_va, map_va, st_va, cols, 0, 99)
        _run_sm70(k_ms, (cols // 512, b_ctx + 2, 1), (128, 1, 1), cb_m0, g_ms, 0)
        _check_guards(self, g_ms, dst_va, b_ctx * cols * 2, "gather_m0_dst")
        self.assertEqual(
            g_ms.read_raw(dst_va, b_ctx * cols * 2),
            g_ref.read_raw(dst_va, b_ctx * cols * 2),
            "mode=0 gather mismatch vs k_pr7_tap_f32_to_f16_clamped_sm70",
        )

        # B_ctx = 0 early exit must leave dst untouched
        gm0 = emu_sm70.GlobalMemory()
        gm0.map_region(src_va, bytearray(src_bytes))
        _alloc_guarded(gm0, dst_va, cols * 2, fill=0x7B)
        gm0.map_region(map_va, descs)
        st0 = bytearray(64)
        gm0.map_region(st_va, st0)
        _run_sm70(k_ms, (2, 2, 1), (128, 1, 1), cb_m0, gm0, 0)
        _check_guards(self, gm0, dst_va, cols * 2, "gather_m0_zero_dst")
        self.assertEqual(gm0.read_raw(dst_va, cols * 2), bytes([0x7B]) * (cols * 2))

        # Also check cols=12800 tail CTA (cblk=24) with B_imm (state_va=0)
        c12 = 12800
        s12 = _rand_f32(rng, 2 * c12, 1000.0)
        g_ms2 = emu_sm70.GlobalMemory()
        g_ms2.map_region(src_va, bytearray(s12))
        _alloc_guarded(g_ms2, dst_va, c12 * 2, fill=0x22)
        g_ms2.map_region(map_va, _pack_ctx_desc(0, 0, 0, 1))
        cb_12 = struct.pack("<QQQQIII", dst_va, src_va, map_va, 0, c12, 0, 1)
        _run_sm70(k_ms, (25, 1, 1), (128, 1, 1), cb_12, g_ms2, 0, ctas=[(24, 0, 0)])
        _check_guards(self, g_ms2, dst_va, c12 * 2, "gather_m0_12800")
        ref_tail = struct.pack("<512e", *struct.unpack_from("<512f", s12, (c12 + 24 * 512) * 4))
        self.assertEqual(g_ms2.read_raw(dst_va + 24 * 512 * 2, 1024), ref_tail)

        # Mode 1: raw FP16->FP16 copy (preserving arbitrary bit patterns incl. NaN)
        n_blk_rows = 32
        mask_map = [1, 2, 3, 9, 10, 17, 25, 26, 27, 28]
        n_mask = len(mask_map)
        src16_u16 = [rng.randrange(65536) for _ in range(n_blk_rows * 512)]
        src16_b = struct.pack(f"<{len(src16_u16)}H", *src16_u16)
        gm1 = emu_sm70.GlobalMemory()
        gm1.map_region(src_va, bytearray(src16_b))
        _alloc_guarded(gm1, dst_va, n_mask * 512 * 2, fill=0x5E)
        gm1.map_region(map_va, struct.pack(f"<{n_mask}I", *mask_map))
        st1 = bytearray(64)
        struct.pack_into("<I", st1, 16, n_mask)
        gm1.map_region(st_va, st1)
        cb_m1 = struct.pack("<QQQQIII", dst_va, src_va, map_va, st_va, 512, 1, 0)
        _run_sm70(k_ms, (1, n_mask + 2, 1), (128, 1, 1), cb_m1, gm1, 0)
        _check_guards(self, gm1, dst_va, n_mask * 512 * 2, "gather_m1_dst")
        exp_m1 = b"".join(src16_b[r * 1024 : (r + 1) * 1024] for r in mask_map)
        self.assertEqual(gm1.read_raw(dst_va, n_mask * 1024), exp_m1)

    def test_qk_norm_rope_ring_ms_bit_exact_and_wrap(self) -> None:
        """0-ULP parity vs Mode-2 single-slot ring write across 4 slots, W=2048 wrap, >4 GiB VAs."""
        k_ms = self.kernels["k_df2_qk_norm_rope_ring_ms_sm70"].code
        k_ref = self.kernels["k_df2_qk_norm_rope_ring_sm70"].code
        rng = random.Random(3402)

        # 6 interleaved tokens spanning 4 distinct slot rings, wrapping 2046->2049
        ring_bases = [0x1000_0000, 0x2000_0000, 0x3000_0000, 0x1_1000_0000]
        tok_plan = [
            (0, 2046),
            (0, 2047),
            (1, 2048),
            (1, 2049),
            (2, 0),
            (3, 17),
        ]
        b_ctx = len(tok_plan)
        fused_va = 0x0100_0000
        knorm_va = 0x0200_0000
        rcos_va = 0x0300_0000
        rsin_va = 0x0301_0000
        desc_va = 0x1_2000_0000
        st_va = 0x0400_0000

        fused_b = _rand_f32(rng, b_ctx * 5120, 1.5)
        knorm_b = _pack_f32([rng.uniform(0.5, 1.8) for _ in range(5 * 128)])
        rcos_all = bytearray()
        rsin_all = bytearray()
        for _, pos in tok_plan:
            cb, sb = _make_df2_rope_row(pos)
            rcos_all.extend(cb)
            rsin_all.extend(sb)

        # Map only the exact touched layers {0, 4} (or full 20 MiB? Map touched slot pages with guards!)
        layers_test = [0, 4]
        ctas_test = [(l * 4 + kh, t, 0) for l in layers_test for kh in (0, 3) for t in range(b_ctx)]

        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        for gm in (g_ref, g_ms):
            gm.map_region(fused_va, bytearray(fused_b))
            gm.map_region(knorm_va, bytearray(knorm_b))
            gm.map_region(rcos_va, bytearray(rcos_all))
            gm.map_region(rsin_va, bytearray(rsin_all))
            for rb in ring_bases:
                # L0-K [0..2M), contiguous L4-K+L0-V [8M..12M), L4-V [18M..20M) (keeps exact 0xA00000 RING_V_OFF)
                _alloc_guarded(gm, rb, RING_LAYER_BYTES, fill=0x5A)
                _alloc_guarded(gm, rb + 4 * RING_LAYER_BYTES, 2 * RING_LAYER_BYTES, fill=0x5A)
                _alloc_guarded(gm, rb + RING_V_OFF + 4 * RING_LAYER_BYTES, RING_LAYER_BYTES, fill=0x5A)

        # Reference: call single-slot Mode 2 per token (state_va=0, n_tok=1, pos0=pos)
        for t, (slot, pos) in enumerate(tok_plan):
            rb = ring_bases[slot]
            cb_r = struct.pack(
                "<QQQQQQQQQIII",
                fused_va + t * 5120 * 4,
                0,
                rb,
                rb + RING_V_OFF,
                0,
                knorm_va,
                rcos_va + t * 256,
                rsin_va + t * 256,
                0,
                2,
                1,
                pos,
            )
            _run_sm70(
                k_ref,
                (20, 1, 1),
                (32, 1, 1),
                cb_r,
                g_ref,
                0,
                ctas=[(l * 4 + kh, 0, 0) for l in layers_test for kh in (0, 3)],
            )

        # Batched multi-slot kernel with state_va[+48] = b_ctx + OOB CTA exit tests
        descs = b"".join(_pack_ctx_desc(ring_bases[s], ring_bases[s] + RING_V_OFF, p, t) for t, (s, p) in enumerate(tok_plan))
        g_ms.map_region(desc_va, descs)
        st_b = bytearray(64)
        struct.pack_into("<I", st_b, 48, b_ctx)
        g_ms.map_region(st_va, st_b)
        cb_ms = struct.pack("<QQQQQQI", fused_va, knorm_va, rcos_va, rsin_va, desc_va, st_va, 99)
        _run_sm70(
            k_ms,
            (22, b_ctx + 2, 1),
            (32, 1, 1),
            cb_ms,
            g_ms,
            0,
            ctas=ctas_test + [(20, 0, 0), (0, b_ctx, 0)],
        )

        for rb in ring_bases:
            _check_guards(self, g_ms, rb, RING_LAYER_BYTES, f"ring_k_{rb:#x}_l0")
            _check_guards(self, g_ms, rb + 4 * RING_LAYER_BYTES, 2 * RING_LAYER_BYTES, f"ring_l4k_l0v_{rb:#x}")
            _check_guards(self, g_ms, rb + RING_V_OFF + 4 * RING_LAYER_BYTES, RING_LAYER_BYTES, f"ring_v_{rb:#x}_l4")
            for l in layers_test:
                ko = rb + l * RING_LAYER_BYTES
                vo = rb + RING_V_OFF + l * RING_LAYER_BYTES
                self.assertEqual(g_ms.read_raw(ko, RING_LAYER_BYTES), g_ref.read_raw(ko, RING_LAYER_BYTES))
                self.assertEqual(g_ms.read_raw(vo, RING_LAYER_BYTES), g_ref.read_raw(vo, RING_LAYER_BYTES))

    def _verify_swa_pair(
        self,
        rng: random.Random,
        ctx_lens: list[int],
        layer_idx: int,
        kh_list: list[int],
        grid_y: int,
        check_f32: bool = False,
        extra_oob_ctas: bool = False,
    ) -> None:
        k_s1_ms = self.kernels["k_df2_swa_attn_b8_hmma_ms_sm70"].code
        k_s2_ms = self.kernels["k_df2_swa_attn_b8_splitk_red_ms_sm70"].code
        k_s1_ref = self.kernels["k_df2_swa_attn_b8_hmma_sm70"].code
        k_s2_ref = self.kernels["k_df2_swa_attn_b8_splitk_red_sm70"].code

        n_slots = len(ctx_lens)
        q_va = 0x0100_0000
        k_va = 0x0200_0000
        v_va = 0x0300_0000
        sk_va = 0x0400_0000
        out16_va = 0x0600_0000
        out32_va = 0x0700_0000 if check_f32 else 0
        desc_va = 0x1_3000_0000

        q_b = _rand_f32(rng, n_slots * 8 * 2048, 0.8)
        k_b = _rand_f16_bytes(rng, n_slots * 8 * 512, 0.6)
        v_b = _rand_f16_bytes(rng, n_slots * 8 * 512, 0.6)
        # Put slot (n_slots-1) ring above 4 GiB to exercise 64-bit pointer arithmetic
        ring_bases = [0x1000_0000 + u * 0x0400_0000 for u in range(n_slots)]
        ring_bases[-1] = 0x1_4000_0000

        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        for gm in (g_ref, g_ms):
            gm.map_region(q_va, bytearray(q_b))
            gm.map_region(k_va, bytearray(k_b))
            gm.map_region(v_va, bytearray(v_b))
            _alloc_guarded(gm, sk_va, n_slots * SWA_SK_STRIDE, fill=0x5A)
            _alloc_guarded(gm, out16_va, n_slots * 8 * 2048 * 2, fill=0x33)
            if check_f32:
                _alloc_guarded(gm, out32_va, n_slots * 8 * 2048 * 4, fill=0x33)

        l_off = layer_idx * RING_LAYER_BYTES
        descs = bytearray()
        for u, s_u in enumerate(ctx_lens):
            rb = ring_bases[u]
            descs.extend(_pack_slot_desc(rb, rb + RING_V_OFF, s_u, b_blk=8))
            rk_buf = bytearray(RING_LAYER_BYTES)
            rv_buf = bytearray(RING_LAYER_BYTES)
            lo = max(0, s_u - 2047)
            for p in range(lo, s_u):
                sl = p & 2047
                rk_buf[sl * 1024 : (sl + 1) * 1024] = _rand_f16_bytes(rng, 512, 0.5)
                rv_buf[sl * 1024 : (sl + 1) * 1024] = _rand_f16_bytes(rng, 512, 0.5)
            for gm in (g_ref, g_ms):
                gm.map_region(rb + l_off, bytearray(rk_buf))
                gm.map_region(rb + RING_V_OFF + l_off, bytearray(rv_buf))

            # Reference single-slot Stage 1 + Stage 2
            u_ask = _active_sk_model(s_u)
            cb1_r = struct.pack(
                "<QQQQQQQIIQQQIII",
                sk_va + u * SWA_SK_STRIDE,
                q_va + u * 0x10000,
                rb + l_off,
                rb + RING_V_OFF + l_off,
                k_va + u * 0x2000,
                v_va + u * 0x2000,
                0,
                s_u,
                8,
                0,
                0,
                0,
                0,
                16,
                0,
            )
            _run_sm70(
                k_s1_ref,
                (4, 16, 1),
                (128, 1, 1),
                cb1_r,
                g_ref,
                SWA_REF_SMEM_BYTES,
                ctas=[(kh, sk, 0) for kh in kh_list for sk in range(u_ask)],
            )
            cb2_r = struct.pack(
                "<QQQQQIIQQQ",
                (out32_va + u * 8 * 2048 * 4) if check_f32 else 0,
                0,
                0,
                sk_va + u * SWA_SK_STRIDE,
                0,
                s_u,
                0,
                0,
                0,
                out16_va + u * 8 * 2048 * 2,
            )
            _run_sm70(
                k_s2_ref,
                (16, 8, 1),
                (32, 1, 1),
                cb2_r,
                g_ref,
                0,
                ctas=[(kh * 4 + g, i, 0) for kh in kh_list for g in range(4) for i in range(8)],
            )

        g_ms.map_region(desc_va, descs)
        cb1_ms = struct.pack(
            "<QQQQQIIIIII",
            sk_va,
            q_va,
            k_va,
            v_va,
            desc_va,
            n_slots,
            layer_idx,
            0,
            16,
            SWA_SK_STRIDE,
            0,
        )
        s1_ctas = [(kh, sk, u) for u in range(n_slots) for kh in kh_list for sk in range(grid_y)]
        if extra_oob_ctas:
            s1_ctas.extend([(0, 16, 0), (0, 0, n_slots)])
        bc = _run_sm70(
            k_s1_ms,
            (4, max(grid_y, 17 if extra_oob_ctas else grid_y), n_slots + (1 if extra_oob_ctas else 0)),
            (128, 1, 1),
            cb1_ms,
            g_ms,
            SWA_SMEM_BYTES,
            ctas=s1_ctas,
        )
        self.assertEqual(bc, 0, f"SMEM bank conflicts detected in SWA Stage 1: {bc}")

        cb2_ms = struct.pack(
            "<QQQQII",
            out32_va,
            out16_va,
            sk_va,
            desc_va,
            n_slots,
            SWA_SK_STRIDE,
        )
        s2_ctas = [(kh * 4 + g, i, u) for u in range(n_slots) for kh in kh_list for g in range(4) for i in range(8)]
        if extra_oob_ctas:
            s2_ctas.append((0, 0, n_slots))
        _run_sm70(
            k_s2_ms,
            (16, 8, n_slots + (1 if extra_oob_ctas else 0)),
            (32, 1, 1),
            cb2_ms,
            g_ms,
            0,
            ctas=s2_ctas,
        )

        _check_guards(self, g_ms, sk_va, n_slots * SWA_SK_STRIDE, "swa_sk")
        _check_guards(self, g_ms, out16_va, n_slots * 8 * 2048 * 2, "swa_out16")
        self.assertEqual(
            g_ms.read_raw(out16_va, n_slots * 8 * 2048 * 2),
            g_ref.read_raw(out16_va, n_slots * 8 * 2048 * 2),
            f"SWA FP16 mismatch for ctx_lens={ctx_lens} layer={layer_idx}",
        )
        if check_f32:
            _check_guards(self, g_ms, out32_va, n_slots * 8 * 2048 * 4, "swa_out32")
            self.assertEqual(
                g_ms.read_raw(out32_va, n_slots * 8 * 2048 * 4),
                g_ref.read_raw(out32_va, n_slots * 8 * 2048 * 4),
                f"SWA FP32 mismatch for ctx_lens={ctx_lens} layer={layer_idx}",
            )

    def test_swa_hmma_and_splitk_red_ms_bit_exact_heterogeneous_u4(self) -> None:
        """0-ULP SWA Stage 1 + Stage 2 parity across U=4 heterogeneous lengths incl. s=0 and W=2048 wrap."""
        rng = random.Random(3403)
        # Full Stage-1 + Stage-2 end-to-end parity across U=4 heterogeneous lengths:
        # s=0 (empty), s=12 (1 split), s=35 (3 splits), s=65 (5 splits), FP16 + FP32 + OOB CTA guards
        self._verify_swa_pair(
            rng,
            ctx_lens=[0, 12, 35, 65],
            layer_idx=4,
            kh_list=[1],
            grid_y=_active_sk_model(65),
            check_f32=True,
            extra_oob_ctas=True,
        )

        # Wrapped W=2048 ring check (s=2060 -> lo=13, chunk=128): verify Stage 1 bit-exact on
        # split 0 [13..140) + draft block AND split 15 [1933..2060) crossing 2047->0 wrap boundary,
        # plus Stage-2 16-split LSE reducer bit-exact parity across all 16 splits!
        k_s1_ms = self.kernels["k_df2_swa_attn_b8_hmma_ms_sm70"].code
        k_s1_ref = self.kernels["k_df2_swa_attn_b8_hmma_sm70"].code
        k_s2_ms = self.kernels["k_df2_swa_attn_b8_splitk_red_ms_sm70"].code
        k_s2_ref = self.kernels["k_df2_swa_attn_b8_splitk_red_sm70"].code
        s_wrap = 2060
        layer_idx = 4
        l_off = layer_idx * RING_LAYER_BYTES
        q_va, k_va, v_va, sk_va = 0x0100_0000, 0x0200_0000, 0x0300_0000, 0x0400_0000
        out16_va, desc_va, rb = 0x0600_0000, 0x1_3000_0000, 0x1_4000_0000
        q_b = _rand_f32(rng, 2 * 8 * 2048, 0.8)
        k_b = _rand_f16_bytes(rng, 2 * 8 * 512, 0.6)
        v_b = _rand_f16_bytes(rng, 2 * 8 * 512, 0.6)
        rk_buf = bytearray(RING_LAYER_BYTES)
        rv_buf = bytearray(RING_LAYER_BYTES)
        # Populate only the token ranges read by sk=0 [13..140) and sk=15 [1933..2060) (wraps 2047->0..11!)
        for p in list(range(13, 141)) + list(range(1933, 2060)):
            sl = p & 2047
            rk_buf[sl * 1024 : (sl + 1) * 1024] = _rand_f16_bytes(rng, 512, 0.5)
            rv_buf[sl * 1024 : (sl + 1) * 1024] = _rand_f16_bytes(rng, 512, 0.5)
        # Seed deterministic valid (O, m, l) for middle splits 1..14 so Stage 2 exercises full 16-split loop
        u = 1
        sk_base = sk_va + u * SWA_SK_STRIDE
        sk_init = bytearray([CANARY_BYTE]) * (CANARY_LEN + 2 * SWA_SK_STRIDE + CANARY_LEN)
        sk_init[CANARY_LEN : CANARY_LEN + 2 * SWA_SK_STRIDE] = bytes(2 * SWA_SK_STRIDE)
        u_off = CANARY_LEN + u * SWA_SK_STRIDE
        for qh in range(4, 8):
            for i in range(8):
                for sk in range(1, 15):
                    slot_idx = (qh * 8 + i) * 16 + sk
                    sk_init[u_off + slot_idx * 512 : u_off + (slot_idx + 1) * 512] = _rand_f32(rng, 128, 0.4)
                    sk_init[u_off + 0x100000 + slot_idx * 8 : u_off + 0x100000 + (slot_idx + 1) * 8] = struct.pack(
                        "<ff", rng.uniform(-2.0, 2.0), rng.uniform(0.2, 4.0)
                    )
        g_ref = emu_sm70.GlobalMemory()
        g_ms = emu_sm70.GlobalMemory()
        for gm in (g_ref, g_ms):
            gm.map_region(q_va, bytearray(q_b))
            gm.map_region(k_va, bytearray(k_b))
            gm.map_region(v_va, bytearray(v_b))
            gm.map_region(rb + l_off, bytearray(rk_buf))
            gm.map_region(rb + RING_V_OFF + l_off, bytearray(rv_buf))
            gm.map_region(sk_va - CANARY_LEN, bytearray(sk_init))
            _alloc_guarded(gm, out16_va, 2 * 8 * 2048 * 2, fill=0x33)
        cb1_r = struct.pack(
            "<QQQQQQQIIQQQIII",
            sk_base, q_va + 0x10000, rb + l_off, rb + RING_V_OFF + l_off,
            k_va + 0x2000, v_va + 0x2000, 0, s_wrap, 8, 0, 0, 0, 0, 16, 0,
        )
        _run_sm70(k_s1_ref, (4, 16, 1), (128, 1, 1), cb1_r, g_ref, SWA_REF_SMEM_BYTES, ctas=[(1, 0, 0), (1, 15, 0)])
        descs = _pack_slot_desc(rb, rb + RING_V_OFF, 0, 8) + _pack_slot_desc(rb, rb + RING_V_OFF, s_wrap, 8)
        g_ms.map_region(desc_va, descs)
        cb1_ms = struct.pack("<QQQQQIIIIII", sk_va, q_va, k_va, v_va, desc_va, 2, layer_idx, 0, 16, SWA_SK_STRIDE, 0)
        bc = _run_sm70(k_s1_ms, (4, 16, 2), (128, 1, 1), cb1_ms, g_ms, SWA_SMEM_BYTES, ctas=[(1, 0, 1), (1, 15, 1)])
        self.assertEqual(bc, 0)
        self.assertEqual(g_ms.read_raw(sk_base, SWA_SK_STRIDE), g_ref.read_raw(sk_base, SWA_SK_STRIDE))
        # Stage 2 full 16-split LSE reduction on wrapped s=2060 (all 4 query heads of kh=1, all 8 rows)
        cb2_r = struct.pack("<QQQQQIIQQQ", 0, 0, 0, sk_base, 0, s_wrap, 0, 0, 0, out16_va + 8 * 2048 * 2)
        _run_sm70(k_s2_ref, (16, 8, 1), (32, 1, 1), cb2_r, g_ref, 0, ctas=[(4 + g, i, 0) for g in range(4) for i in range(8)])
        cb2_ms = struct.pack("<QQQQII", 0, out16_va, sk_va, desc_va, 2, SWA_SK_STRIDE)
        _run_sm70(k_s2_ms, (16, 8, 2), (32, 1, 1), cb2_ms, g_ms, 0, ctas=[(4 + g, i, 1) for g in range(4) for i in range(8)])
        _check_guards(self, g_ms, out16_va, 2 * 8 * 2048 * 2, "swa_wrap_out16")
        self.assertEqual(
            g_ms.read_raw(out16_va + 8 * 2048 * 2, 8 * 2048 * 2),
            g_ref.read_raw(out16_va + 8 * 2048 * 2, 8 * 2048 * 2),
        )

    def test_swa_hmma_ms_dynamic_active_sk_u2_u3(self) -> None:
        """Trimmed grid_y = active_sk(max_s) produces 0-ULP identical outputs for U=2 and U=3."""
        rng = random.Random(3404)
        self._verify_swa_pair(rng, ctx_lens=[16, 17], layer_idx=0, kh_list=[0, 3], grid_y=_active_sk_model(17))
        self._verify_swa_pair(rng, ctx_lens=[0, 5, 48], layer_idx=2, kh_list=[2], grid_y=_active_sk_model(48))

    def test_selector_walk_ms_bit_exact_all_sk_modes(self) -> None:
        """0-ULP Markov selector walk parity across U=4 heterogeneous n_steps & sk in {10, 1, 3}."""
        k_ms = self.kernels["k_df2_selector_walk_ms_sm70"].code
        k_ref = self.kernels["k_df2_selector_walk_fast_sm70"].code
        rng = random.Random(3405)
        vocab = 128

        for n_steps_list, h_sk in (
            ([3, 4, 7, 1], 10),   # heterogeneous N_mask=15 + fast sk=10 tree-sum
            ([3, 3, 3, 3], 10),   # U=4, R=4 -> N_mask=12 + fast sk=10 tree-sum
            ([2, 0, 5, 1], 1),    # single-split + n_steps=0 anchor-only slot
            ([4, 3], 3),          # generic loop sk=3
        ):
            n_slots = len(n_steps_list)
            n_mask = sum(n_steps_list)
            anchors = [rng.randrange(vocab) for _ in range(n_slots)]

            unary_va = 0x0100_0000
            cand_va = 0x0110_0000
            hproj_va = 0x0120_0000
            pred_va = 0x0200_0000
            succ_va = 0x0300_0000
            desc_va = 0x1_5000_0000
            out_ms_va = 0x0400_0000
            out_ref_va = 0x0410_0000

            unary_b = _rand_f32(rng, n_mask * 16, 3.0)
            cand_ids = [rng.randrange(vocab) for _ in range(n_mask * 16)]
            cand_b = struct.pack(f"<{len(cand_ids)}I", *cand_ids)
            hproj_b = _rand_f32(rng, h_sk * n_mask * 256, 0.5)
            pred_b = _pack_planar_q8_0(rng, vocab, 256)
            succ_b = _rand_f32(rng, n_mask * 16 * 256, 0.5)

            gm = emu_sm70.GlobalMemory()
            gm.map_region(unary_va, bytearray(unary_b))
            gm.map_region(cand_va, bytearray(cand_b))
            gm.map_region(hproj_va, bytearray(hproj_b))
            gm.map_region(pred_va, bytearray(pred_b))
            gm.map_region(succ_va, bytearray(succ_b))
            _alloc_guarded(gm, out_ms_va, n_slots * 8 * 4, fill=0xCC)

            descs = bytearray()
            expected: dict[int, list[int]] = {}
            moff = 0
            for u, ns in enumerate(n_steps_list):
                descs.extend(_pack_slot_desc(0, 0, 0, 8, anchors[u], ns, moff, u * 8))
                if ns == 0:
                    expected[u] = [anchors[u]]
                    continue
                # Pack slot u into a single-slot [7, ...] reference view for k_df2_selector_walk_fast_sm70
                u_ref_va = 0x0500_0000 + u * 0x10_0000
                c_ref_va = u_ref_va + 0x1000
                h_ref_va = u_ref_va + 0x2000
                s_ref_va = u_ref_va + 0x40000
                pad_u = bytearray(7 * 16 * 4)
                pad_c = bytearray(7 * 16 * 4)
                pad_s = bytearray(7 * 16 * 256 * 4)
                pad_h = bytearray(h_sk * 7 * 256 * 4)
                pad_u[: ns * 64] = unary_b[moff * 64 : (moff + ns) * 64]
                pad_c[: ns * 64] = cand_b[moff * 64 : (moff + ns) * 64]
                pad_s[: ns * 16384] = succ_b[moff * 16384 : (moff + ns) * 16384]
                for sk in range(h_sk):
                    src_o = (sk * n_mask + moff) * 1024
                    dst_o = (sk * 7) * 1024
                    pad_h[dst_o : dst_o + ns * 1024] = hproj_b[src_o : src_o + ns * 1024]
                gm.map_region(u_ref_va, pad_u)
                gm.map_region(c_ref_va, pad_c)
                gm.map_region(h_ref_va, pad_h)
                gm.map_region(s_ref_va, pad_s)
                slot_out_ref_va = out_ref_va + u * 64
                gm.map_region(slot_out_ref_va, bytearray(32))
                cb_r = struct.pack(
                    "<QQQQQQQIII",
                    slot_out_ref_va,
                    u_ref_va,
                    c_ref_va,
                    h_ref_va,
                    pred_va,
                    s_ref_va,
                    0,
                    vocab,
                    anchors[u],
                    h_sk,
                )
                _run_sm70(k_ref, (1, 1, 1), (256, 1, 1), cb_r, gm, 0x1000)
                expected[u] = list(struct.unpack(f"<{ns + 1}I", gm.read_raw(slot_out_ref_va, (ns + 1) * 4)))
                moff += ns

            gm.map_region(desc_va, descs)
            cb_ms = struct.pack(
                "<QQQQQQQIIII",
                out_ms_va,
                unary_va,
                cand_va,
                hproj_va,
                pred_va,
                succ_va,
                desc_va,
                vocab,
                n_slots,
                h_sk,
                n_mask,
            )
            # Launch n_slots + 1 to test ctaid.x >= n_slots early exit
            _run_sm70(k_ms, (n_slots + 1, 1, 1), (256, 1, 1), cb_ms, gm, 0x1000)
            _check_guards(self, gm, out_ms_va, n_slots * 8 * 4, f"sel_out_sk{h_sk}")
            for u, ns in enumerate(n_steps_list):
                got = list(struct.unpack(f"<{ns + 1}I", gm.read_raw(out_ms_va + u * 32, (ns + 1) * 4)))
                self.assertEqual(got, expected[u], f"selector mismatch slot={u} ns={ns} sk={h_sk}")
                # Trailing unused entries inside slot u's 8-dword stride stay untouched (0xCC)
                tail_b = (7 - ns) * 4
                if tail_b:
                    self.assertEqual(
                        gm.read_raw(out_ms_va + u * 32 + (ns + 1) * 4, tail_b),
                        bytes([0xCC]) * tail_b,
                    )

    def test_existing_conv_and_rope_mode3_multislot_isolation(self) -> None:
        """Unmodified k_df2_conv_prepare_q8_sm70 (sk=4) & Mode-3 RoPE isolate 8-token slots bit-for-bit."""
        k_cp = self.kernels["k_df2_conv_prepare_q8_sm70"].code
        k_qr = self.kernels["k_df2_qk_norm_rope_ring_sm70"].code
        rng = random.Random(3406)

        u_cnt = 3
        b_blk = u_cnt * 8
        sk = 4
        x_b = _rand_f32(rng, b_blk * 5120, 1.0)
        cbase_b = _rand_f32(rng, 2 * 2 * 5120, 0.5)
        dyn_sk_b = _rand_f32(rng, sk * b_blk * 1280, 0.25)

        x_va = 0x0100_0000
        cb_va = 0x0200_0000
        dyn_va = 0x0300_0000
        dfin_va = 0x0400_0000
        f16_va = 0x0500_0000

        g_bat = emu_sm70.GlobalMemory()
        g_bat.map_region(x_va, bytearray(x_b))
        g_bat.map_region(cb_va, bytearray(cbase_b))
        g_bat.map_region(dyn_va, bytearray(dyn_sk_b))
        _alloc_guarded(g_bat, dfin_va, b_blk * 640 * 4, fill=0x11)
        _alloc_guarded(g_bat, f16_va, b_blk * 5120 * 2, fill=0x11)
        cb_bat = struct.pack("<QQQQQQQQIIQ", 0, 0, 0, x_va, cb_va, dyn_va, dfin_va, 0, b_blk, sk, f16_va)
        # Test slot-boundary tokens t=8 (slot 1 tok 0), t=9 (slot 1 tok 1), t=16 (slot 2 tok 0)
        _run_sm70(k_cp, (b_blk, 1, 1), (640, 1, 1), cb_bat, g_bat, 0x400, ctas=[(8, 0, 0), (9, 0, 0), (16, 0, 0)])

        # Reference single-slot B=8 launch for slot 1 (rows 8..15) with slot 0 row 7 poisoned to +1e9
        for u, local_ts in ((1, [0, 1]), (2, [0])):
            g_solo = emu_sm70.GlobalMemory()
            g_solo.map_region(x_va, bytearray(x_b[u * 8 * 5120 * 4 : (u + 1) * 8 * 5120 * 4]))
            g_solo.map_region(cb_va, bytearray(cbase_b))
            solo_dyn = bytearray()
            for s in range(sk):
                o = (s * b_blk + u * 8) * 1280 * 4
                solo_dyn.extend(dyn_sk_b[o : o + 8 * 1280 * 4])
            g_solo.map_region(dyn_va, solo_dyn)
            _alloc_guarded(g_solo, dfin_va, 8 * 640 * 4, fill=0x11)
            _alloc_guarded(g_solo, f16_va, 8 * 5120 * 2, fill=0x11)
            cb_s = struct.pack("<QQQQQQQQIIQ", 0, 0, 0, x_va, cb_va, dyn_va, dfin_va, 0, 8, sk, f16_va)
            _run_sm70(k_cp, (8, 1, 1), (640, 1, 1), cb_s, g_solo, 0x400, ctas=[(lt, 0, 0) for lt in local_ts])
            for lt in local_ts:
                gt = u * 8 + lt
                self.assertEqual(
                    g_bat.read_raw(f16_va + gt * 10240, 10240),
                    g_solo.read_raw(f16_va + lt * 10240, 10240),
                )
                self.assertEqual(
                    g_bat.read_raw(dfin_va + gt * 2560, 2560),
                    g_solo.read_raw(dfin_va + lt * 2560, 2560),
                )

        # Unmodified k_df2_qk_norm_rope_ring_sm70 Mode 3 with state_va=0, n_tok_imm=24
        qkv_b = _rand_f32(rng, b_blk * 3072, 1.0)
        qn_b = _pack_f32([rng.uniform(0.5, 1.5) for _ in range(128)])
        kn_b = _pack_f32([rng.uniform(0.5, 1.5) for _ in range(128)])
        rc_b = bytearray()
        rs_b = bytearray()
        slot_pos0 = [10, 500, 2045]
        for u in range(u_cnt):
            for lt in range(8):
                c, s = _make_df2_rope_row(slot_pos0[u] + lt)
                rc_b.extend(c)
                rs_b.extend(s)
        g_q = emu_sm70.GlobalMemory()
        g_qs = emu_sm70.GlobalMemory()
        for gm in (g_q, g_qs):
            gm.map_region(0x0100_0000, bytearray(qkv_b))
            _alloc_guarded(gm, 0x0200_0000, b_blk * 2048 * 4, fill=0x22)
            _alloc_guarded(gm, 0x0300_0000, b_blk * 512 * 2, fill=0x22)
            _alloc_guarded(gm, 0x0400_0000, b_blk * 512 * 2, fill=0x22)
            gm.map_region(0x0500_0000, bytearray(qn_b))
            gm.map_region(0x0501_0000, bytearray(kn_b))
            gm.map_region(0x0600_0000, bytearray(rc_b))
            gm.map_region(0x0700_0000, bytearray(rs_b))
        cb_qb = struct.pack(
            "<QQQQQQQQQIII",
            0x0100_0000, 0x0200_0000, 0x0300_0000, 0x0400_0000,
            0x0500_0000, 0x0501_0000, 0x0600_0000, 0x0700_0000,
            0, 3, b_blk, 0,
        )
        _run_sm70(k_qr, (20, b_blk, 1), (32, 1, 1), cb_qb, g_q, 0, ctas=[(0, 19, 0), (17, 19, 0)])
        # Compare row 19 (= slot 2 local tok 3) against single-slot B=8 Mode 3
        u = 2
        cb_qs = struct.pack(
            "<QQQQQQQQQIII",
            0x0100_0000 + u * 8 * 3072 * 4,
            0x0200_0000 + u * 8 * 2048 * 4,
            0x0300_0000 + u * 8 * 512 * 2,
            0x0400_0000 + u * 8 * 512 * 2,
            0x0500_0000,
            0x0501_0000,
            0x0600_0000 + u * 8 * 256,
            0x0700_0000 + u * 8 * 256,
            0, 3, 8, 0,
        )
        _run_sm70(k_qr, (20, 8, 1), (32, 1, 1), cb_qs, g_qs, 0, ctas=[(0, 3, 0), (17, 3, 0)])
        self.assertEqual(g_q.read_raw(0x0200_0000 + 19 * 8192, 8192), g_qs.read_raw(0x0200_0000 + 19 * 8192, 8192))
        self.assertEqual(g_q.read_raw(0x0300_0000 + 19 * 1024, 1024), g_qs.read_raw(0x0300_0000 + 19 * 1024, 1024))
        self.assertEqual(g_q.read_raw(0x0400_0000 + 19 * 1024, 1024), g_qs.read_raw(0x0400_0000 + 19 * 1024, 1024))

    def test_runtime_wiring_memory_map_and_active_sk_helper(self) -> None:
        """Verify disjoint +0 B VRAM arena offsets, watchdog trailer, legacy toggle & native active_sk."""
        js = JSPEC_INC.read_text(encoding="utf-8")
        sc = SCALE_INC.read_text(encoding="utf-8")
        eng = ENGINE_ASM.read_text(encoding="utf-8")

        def _def_hex(src: str, name: str) -> int:
            m = re.search(rf"^\s*%define\s+{name}\s+(0x[0-9A-Fa-f]+|\d+)\b", src, re.M)
            self.assertIsNotNone(m, f"missing %define {name}")
            return int(m.group(1), 0)

        attn_off = _def_hex(sc, "PBT_ATTN_DESC_OFF")
        gdn_off = _def_hex(sc, "PBT_GDN_DESC_OFF")
        qmd_off = _def_hex(js, "PBT_DF2_MS_QMD_OFF")
        qmd_max = _def_hex(js, "PBT_DF2_MS_MAX_QMDS")
        meta_off = _def_hex(js, "PBT_DF2_MS_META_OFF")
        meta_bytes = _def_hex(js, "PBT_DF2_MS_META_BYTES")
        pb_off = _def_hex(eng, "CTRL_PB_DF2_MS_OFF")

        # Strict non-overlap inside 4 MiB BAR1 WC g_pbt_qmd_va
        self.assertEqual(attn_off, 0x3A0000)
        self.assertEqual(qmd_off, 0x3B0000)
        self.assertEqual(qmd_max, 96)
        self.assertEqual(meta_off, 0x3C8000)
        self.assertEqual(gdn_off, 0x3D0000)
        self.assertLessEqual(attn_off + 0x10000, qmd_off)
        self.assertLessEqual(qmd_off + qmd_max * 0x400, meta_off)
        self.assertLessEqual(meta_off + meta_bytes, gdn_off)
        self.assertEqual(pb_off, 0x0600)

        # Legacy opt-out toggle, NVLink watchdog trailer, diamond-vfp6-v2 i8g64 flag, cache reset & +0 B VRAM
        self.assertIn("%ifndef DF2_MULTISLOT_LEGACY", js)
        self.assertIn("NVL_WD_ABORT_C0", js)
        self.assertIn("NVL_WD_TIMEOUT_C0", js)
        self.assertIn("DIA_I8G64_V2_C0", js)
        self.assertIn("g_vfp6_i8g64_v2", js)
        self.assertIn("jspec_try_batched_draft", js)
        self.assertEqual(len(re.findall(r"\bcall\s+gpu_alloc\b", js)), 1, "batched draft must add +0 B VRAM")
        for kname in NEW_KERNELS_ORDER:
            self.assertIn(kname, eng)
            self.assertIn(kname, js)

        # Native x86-64 exhaustive verification of jspec_df2_active_sk across s in 0..4096 + large s
        nasm = os.environ.get("NASM") or shutil.which("nasm")
        ld = shutil.which("ld")
        if IS_LINUX_X64 and nasm and ld:
            extra = [16384, 65536, 1048576]
            n_tot = 4097 + len(extra)
            harness = f"""bits 64
default rel
%define JSPEC_PURE_ONLY
%include "joint_spec_runtime.inc"
section .rodata
extra_s: dd 16384, 65536, 1048576
section .bss
out_buf: resd {n_tot}
section .text
global _start
_start:
    xor ebx, ebx
.lp:
    cmp ebx, 4097
    jae .ext
    mov edi, ebx
    call jspec_df2_active_sk
    lea rcx, [rel out_buf]
    mov [rcx + rbx*4], eax
    inc ebx
    jmp .lp
.ext:
    xor ebp, ebp
.elp:
    cmp ebp, {len(extra)}
    jae .wr
    lea rdx, [rel extra_s]
    mov edi, [rdx + rbp*4]
    call jspec_df2_active_sk
    lea rcx, [rel out_buf]
    mov [rcx + (4097 + rbp)*4], eax
    inc ebp
    jmp .elp
.wr:
    mov eax, 1
    mov edi, 1
    lea rsi, [rel out_buf]
    mov edx, {n_tot * 4}
    syscall
    mov eax, 231
    xor edi, edi
    syscall
"""
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                ap, op, ep = tdp / "h.asm", tdp / "h.o", tdp / "h"
                ap.write_text(harness, encoding="utf-8", newline="\n")
                subprocess.check_call([
                    nasm, "-Werror", "-f", "elf64",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    f"-I{REPO_ROOT / 'engine/runtime'}",
                    f"-I{REPO_ROOT / 'engine/driver'}",
                    "-o", str(op), str(ap),
                ])
                subprocess.check_call([ld, "-static", "-nostdlib", "-z", "noexecstack", "-o", str(ep), str(op)])
                out = subprocess.check_output([str(ep)])
            got = struct.unpack(f"<{n_tot}I", out)
            prev = 1
            for s in range(4097):
                exp = _active_sk_model(s)
                self.assertEqual(got[s], exp, f"active_sk mismatch at s={s}")
                self.assertGreaterEqual(got[s], prev, f"active_sk non-monotonic at s={s}")
                prev = got[s]
            for idx, s in enumerate(extra):
                self.assertEqual(got[4097 + idx], 16, f"active_sk mismatch at s={s}")


if __name__ == "__main__":
    unittest.main()
