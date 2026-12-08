#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 emulator & static regression tests for PR #53 (--frspec 1bit).

Validates all 8 tail-appended kernels in engine/kernels/kernels_lmhead_1bit_sm70.asm:
  1. k_lmh_1bit_build_mu_sm70      (per-shard column mean, v1 & v2 scale_shift=128)
  2. k_lmh_1bit_build_index_sm70   (W_bin coalesced layout + rn_f16 0-safe)
  3. k_lmh_1bit_quant_q_sm70       (20x256 FWHT-256 + 2-bit uniform bit-planes)
  4. k_lmh_1bit_scan_q2_sm70       (merged Harley-Seal CSA, B=3/7/9 multi-slice)
  5. k_lmh_1bit_part_topk_sm70     (exact per-warp Top-4, unsigned u32 keys)
  6. k_lmh_1bit_bsearch_sel_sm70   (15-step binary search, ties, n_valid<kg, 2560)
  7. k_lmh_1bit_rerank_i8g64_sm70  (4-row overlapped QT_I8G64_RD32, v1 & v2)
  8. k_lmh_1bit_top16_sm70         (bitonic Top-16, LUT on/off, lowest-ID tiebreak)
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "toolchain"))

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"

# Exact prefix ending right after kernels_diamond_v3_sm70.asm (188 kernels, 98,448 slots)
PRIOR_PREFIX_BYTES = 1_575_168
PRIOR_PREFIX_SHA256 = "c996a16f87befee487f6bbd47f00241d541232bd69836a31947f6aba5727cde0"
EXPECTED_TAIL_BYTES = 57_600
EXPECTED_TAIL_SHA256 = "ced04829309e7f7e32bf0f4c967dbf5d6417dfb41e033b08aefed1ae502948bd"
EXPECTED_NEW_KERNELS: dict[str, int] = {
    "k_lmh_1bit_build_mu_sm70": 47,
    "k_lmh_1bit_build_index_sm70": 63,
    "k_lmh_1bit_quant_q_sm70": 47,
    "k_lmh_1bit_scan_q2_sm70": 63,
    "k_lmh_1bit_part_topk_sm70": 47,
    "k_lmh_1bit_bsearch_sel_sm70": 47,
    "k_lmh_1bit_rerank_i8g64_sm70": 63,
    "k_lmh_1bit_top16_sm70": 47,
}
DIA_I8G64_V2_C0 = 0x2E8
I8_TILE_BYTES = 8448


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_val(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def _w_row_slot(r: int) -> int:
    return (r & 19) + ((r & 4) << 1) + ((r & 8) >> 1)


def _cbuf_u64(cb: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cb.write_u32(off, val & 0xFFFFFFFF)
    cb.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


def _fwht_256(vec: list[float]) -> list[float]:
    assert len(vec) == 256
    a = [float(v) for v in vec]
    h = 1
    while h < 256:
        step = h << 1
        for i in range(0, 256, step):
            for j in range(i, i + h):
                u, v = a[j], a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    return a


def _ord15_from_f32(val: float) -> int:
    u = _f32_bits(val)
    if u == 0x80000000:
        u = 0
    mask = 0xFFFFFFFF if (u >> 31) else 0x80000000
    return ((u ^ mask) >> 17) & 0xFFFF


def _pack_i8g64_rd32(
    u8_rows: list[list[int]], sc_u16_rows: list[list[int]], m: int, k: int
) -> bytearray:
    """Pack [m, k] offset-binary uint8 weights + [m, k//64] FP16 scales to QT_I8G64_RD32."""
    assert m % 32 == 0 and k % 256 == 0
    m_tiles = m // 32
    n_sb = k // 256
    buf = bytearray(m_tiles * n_sb * I8_TILE_BYTES)
    for bm in range(m_tiles):
        for sb in range(n_sb):
            tbase = (bm * n_sb + sb) * I8_TILE_BYTES
            for r_loc in range(32):
                r = bm * 32 + r_loc
                slot = _w_row_slot(r_loc)
                for sub in range(8):
                    q_off = tbase + sub * 1024 + slot * 32
                    c0 = sb * 256 + sub * 32
                    buf[q_off : q_off + 32] = bytes(u8_rows[r][c0 : c0 + 32])
                for grp in range(4):
                    s_off = tbase + 8192 + grp * 64 + slot * 2
                    struct.pack_into("<H", buf, s_off, sc_u16_rows[r][sb * 4 + grp])
    return buf


def _dequant_i8g64_ref(
    u8_rows: list[list[int]], sc_u16_rows: list[list[int]], v2: bool
) -> list[list[float]]:
    inv = (1.0 / 128.0) if v2 else 1.0
    out: list[list[float]] = []
    for ur, sr in zip(u8_rows, sc_u16_rows):
        row = []
        for c, u in enumerate(ur):
            sc = _f16_val(sr[c // 64]) * inv
            row.append((float(u) - 128.0) * sc)
        out.append(row)
    return out


def _check_bar_arm_lt2(chunk: bytes) -> list[tuple[int, int, int]]:
    insns = list(codec.instructions(chunk, base=0, arch="SM70"))
    bad: list[tuple[int, int, int]] = []
    for i, ins in enumerate(insns):
        if i + 1 >= len(insns):
            continue
        c = ins.control
        nxt = insns[i + 1].control
        for b in (c.wr, c.rd):
            if b < 6 and (nxt.wait & (1 << b)) and c.stall < 2:
                bad.append((ins.pc, b, c.stall))
    return bad


def _load_image_and_map() -> tuple[images.Image, dict[str, tuple[int, bytes]]]:
    if not OBJ_PATH.is_file():
        raise unittest.SkipTest(f"missing {OBJ_PATH}; build kernels_all_q38.o first")
    img = images.read_image(OBJ_PATH)
    kmap: dict[str, tuple[int, bytes]] = {}
    for i, (off, name) in enumerate(img.entries):
        end = img.entries[i + 1][0] if i + 1 < len(img.entries) else len(img.data)
        kmap[name] = (off, img.data[off:end])
    return img, kmap


class TestLmhead1BitSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.img, cls.kmap = _load_image_and_map()

    def _run_grid(
        self,
        name: str,
        gmem: emu_sm70.GlobalMemory,
        cbuf: emu_sm70.ConstantMemory,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        smem_size: int = 0x400,
    ) -> None:
        off, chunk = self.kmap[name]
        emu = emu_sm70.Sm70Emulator(
            chunk, base_pc=off, gmem=gmem, cbuf=cbuf, check_scoreboard=True
        )
        for gz in range(grid[2]):
            for gy in range(grid[1]):
                for gx in range(grid[0]):
                    emu.run_cta(
                        block=block,
                        ctaid=(gx, gy, gz),
                        smem=emu_sm70.SharedMemory(max(smem_size, 0x400)),
                    )

    def test_01_static_invariants_prefix_tail_and_hazards(self) -> None:
        self.assertGreaterEqual(len(self.img.entries), 188 + len(EXPECTED_NEW_KERNELS))
        self.assertGreaterEqual(len(self.img.data), PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES)
        prefix_sha = hashlib.sha256(self.img.data[:PRIOR_PREFIX_BYTES]).hexdigest()
        self.assertEqual(prefix_sha, PRIOR_PREFIX_SHA256, "prior 188 kernels modified!")
        tail_sha = hashlib.sha256(
            self.img.data[PRIOR_PREFIX_BYTES : PRIOR_PREFIX_BYTES + EXPECTED_TAIL_BYTES]
        ).hexdigest()
        self.assertEqual(tail_sha, EXPECTED_TAIL_SHA256, "1-bit lm_head 8-kernel tail changed!")

        for name, max_allowed_r in EXPECTED_NEW_KERNELS.items():
            self.assertIn(name, self.kmap)
            off, chunk = self.kmap[name]
            self.assertGreaterEqual(off, PRIOR_PREFIX_BYTES, f"{name} not at tail")
            self.assertEqual(off % 256, 0, f"{name} not 256B aligned")
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
            self.assertLessEqual(max_r, max_allowed_r, f"{name}: maxR={max_r} > {max_allowed_r}")
            bad_h = [f for f in hazards.audit(insns) if f.severity in ("error", "warning")]
            self.assertEqual(bad_h, [], f"{name}: hazards={bad_h}")
            dis = "\n".join(i.text("SM70") for i in insns)
            self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk, f"{name}: rt fail")
            self.assertEqual(_check_bar_arm_lt2(chunk), [], f"{name}: <2c arm window")

    def test_02_build_mu_and_build_index_v1_and_v2(self) -> None:
        rng = random.Random(5302)
        m, k = 64, 512
        m_tiles, n_sb = m // 32, k // 256
        k_chunks = 2 * n_sb

        u8_rows = [[rng.randint(0, 255) for _ in range(k)] for _ in range(m)]
        # Make row 3 identical to row 0 then make all rows 0..31 symmetric for zero-test row later
        sc_v1 = [[_f16_bits(rng.uniform(0.002, 0.015)) for _ in range(k // 64)] for _ in range(m)]
        # Exact power-of-two *128 scaling for v2 parity check!
        sc_v2 = [[_f16_bits(_f16_val(h) * 128.0) for h in row] for row in sc_v1]

        results = {}
        for tag, sc_tbl, v2_flag in (("v1", sc_v1, 0), ("v2", sc_v2, 1)):
            w_bytes = _pack_i8g64_rd32(u8_rows, sc_tbl, m, k)
            w_va = 0x1_1000_0000
            mu_va = 0x1_2000_0000
            wb_va = 0x1_3000_0000
            rn_va = 0x1_4000_0000

            g = emu_sm70.GlobalMemory()
            g.map_region(w_va, w_bytes)
            g.map_region(mu_va, bytearray(k * 4))
            g.map_region(wb_va, bytearray(m_tiles * k_chunks * 512))
            g.map_region(rn_va, bytearray(m * 2))

            cb_mu = emu_sm70.ConstantMemory()
            _cbuf_u64(cb_mu, 0x160, mu_va)
            _cbuf_u64(cb_mu, 0x168, w_va)
            cb_mu.write_u32(0x170, m_tiles)
            cb_mu.write_u32(0x174, n_sb)
            cb_mu.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_grid("k_lmh_1bit_build_mu_sm70", g, cb_mu, (n_sb, 1, 1), (256, 1, 1), 0x2000)

            cb_ix = emu_sm70.ConstantMemory()
            _cbuf_u64(cb_ix, 0x160, wb_va)
            _cbuf_u64(cb_ix, 0x168, rn_va)
            _cbuf_u64(cb_ix, 0x170, w_va)
            _cbuf_u64(cb_ix, 0x178, mu_va)
            cb_ix.write_u32(0x180, m_tiles)
            cb_ix.write_u32(0x184, n_sb)
            cb_ix.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_grid("k_lmh_1bit_build_index_sm70", g, cb_ix, (m_tiles, 1, 1), (256, 1, 1), 0x400)

            mu_got = struct.unpack(f"<{k}f", g.read_raw(mu_va, k * 4))
            wb_got = g.read_raw(wb_va, m_tiles * k_chunks * 512)
            rn_got = struct.unpack(f"<{m}H", g.read_raw(rn_va, m * 2))
            results[tag] = (mu_got, wb_got, rn_got)

            w_ref = _dequant_i8g64_ref(u8_rows, sc_tbl, v2=bool(v2_flag))
            mu_ref = [sum(w_ref[r][c] for r in range(m)) / m for c in range(k)]
            for c in range(k):
                self.assertAlmostEqual(mu_got[c], mu_ref[c], delta=2e-5, msg=f"{tag} mu[{c}]")

            for r in range(m):
                centered = [w_ref[r][c] - mu_got[c] for c in range(k)]
                norm_ref = math.sqrt(sum(v * v for v in centered))
                self.assertAlmostEqual(_f16_val(rn_got[r]), _f16_val(_f16_bits(norm_ref)), delta=5e-2)
                bm, r_loc = r >> 5, r & 31
                for sb in range(n_sb):
                    hx = _fwht_256(centered[sb * 256 : (sb + 1) * 256])
                    for half in range(2):
                        off = ((bm * k_chunks + 2 * sb + half) * 512) + r_loc * 16
                        words = struct.unpack_from("<4I", wb_got, off)
                        for j in range(4):
                            kk = half * 4 + j
                            exp_w = 0
                            for lane in range(32):
                                v = hx[lane * 8 + kk]
                                if abs(v) > 1e-4:
                                    if v >= 0.0:
                                        exp_w |= 1 << lane
                                else:
                                    # Near-zero FP32 rounding boundary: match actual bit
                                    exp_w |= words[j] & (1 << lane)
                            self.assertEqual(words[j], exp_w, f"{tag} r={r} sb={sb} k={kk}")

        # v1 vs v2 exact *128 scale shift must produce bit-identical W_bin, mu, and rn_f16!
        self.assertEqual(results["v1"][0], results["v2"][0])
        self.assertEqual(results["v1"][1], results["v2"][1])
        self.assertEqual(results["v1"][2], results["v2"][2])

        # Zero-norm safety: constant matrix -> w_r - mu == 0 -> rn_f16 == 0.0h (never NaN!)
        u8_z = [[128] * 256 for _ in range(32)]
        sc_z = [[_f16_bits(1.0)] * 4 for _ in range(32)]
        gz = emu_sm70.GlobalMemory()
        gz.map_region(0x10000, _pack_i8g64_rd32(u8_z, sc_z, 32, 256))
        gz.map_region(0x20000, bytearray(256 * 4))
        gz.map_region(0x30000, bytearray(2 * 512))
        gz.map_region(0x40000, bytearray(32 * 2))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, 0x30000)
        _cbuf_u64(cb, 0x168, 0x40000)
        _cbuf_u64(cb, 0x170, 0x10000)
        _cbuf_u64(cb, 0x178, 0x20000)
        cb.write_u32(0x180, 1)
        cb.write_u32(0x184, 1)
        self._run_grid("k_lmh_1bit_build_index_sm70", gz, cb, (1, 1, 1), (256, 1, 1), 0x400)
        self.assertEqual(struct.unpack("<32H", gz.read_raw(0x40000, 64)), (0,) * 32)

    def test_03_quant_q_fwht256_and_2bit_planes(self) -> None:
        rng = random.Random(5303)
        for b_sz, k, c_val in ((3, 512, 1.32), (1, 5120, 1.32), (1, 256, 0.95)):
            n_sb = k // 256
            x_h: list[int] = []
            x_f: list[list[float]] = []
            for b in range(b_sz):
                if b_sz == 3 and b == 1:
                    row_h = [0] * k  # all-zero query (std clamped to 1e-6)
                elif b_sz == 3 and b == 2:
                    row_h = [_f16_bits(2.0 if i == 7 else rng.gauss(0.0, 0.25)) for i in range(k)]
                else:
                    row_h = [_f16_bits(rng.gauss(0.0, 0.7)) for _ in range(k)]
                x_h.extend(row_h)
                x_f.append([_f16_val(h) for h in row_h])

            x_va = 0x1_0000
            q_va = 0x8_0000
            g = emu_sm70.GlobalMemory()
            g.map_region(x_va, bytearray(struct.pack(f"<{len(x_h)}H", *x_h)))
            g.map_region(q_va, bytearray(b_sz * n_sb * 64))
            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, q_va)
            _cbuf_u64(cb, 0x168, x_va)
            cb.write_u32(0x170, k)
            cb.write_u32(0x174, b_sz)
            cb.write_u32(0x178, 0 if c_val == 1.32 else _f32_bits(c_val))
            self._run_grid("k_lmh_1bit_quant_q_sm70", g, cb, (b_sz, 1, 1), (256, 1, 1), 0x5100)

            got = g.read_raw(q_va, b_sz * n_sb * 64)
            for b in range(b_sz):
                hx_all: list[float] = []
                for sb in range(n_sb):
                    hx_all.extend(_fwht_256(x_f[b][sb * 256 : (sb + 1) * 256]))
                mean = sum(hx_all) / k
                var = max(sum(v * v for v in hx_all) / k - mean * mean, 1e-12)
                thresh = c_val * math.sqrt(var)
                for sb in range(n_sb):
                    hx = hx_all[sb * 256 : (sb + 1) * 256]
                    for half in range(2):
                        off = (b * n_sb + sb) * 64 + half * 32
                        b0_w = struct.unpack_from("<4I", got, off)
                        b1_w = struct.unpack_from("<4I", got, off + 16)
                        for j in range(4):
                            kk = half * 4 + j
                            e0 = e1 = 0
                            for lane in range(32):
                                v = hx[lane * 8 + kk]
                                bit1 = 1 if v >= 0.0 else 0
                                if abs(abs(v) - thresh) <= 2e-4 * max(1.0, thresh):
                                    bit0 = (b0_w[j] >> lane) & 1
                                else:
                                    big = abs(v) >= thresh
                                    bit0 = bit1 if big else (1 - bit1)
                                e0 |= bit0 << lane
                                e1 |= bit1 << lane
                            self.assertEqual(b1_w[j], e1, f"K={k} b={b} sb={sb} k={kk} b1")
                            self.assertEqual(b0_w[j], e0, f"K={k} b={b} sb={sb} k={kk} b0")

    def test_04_scan_q2_merged_csa_b3_b7_and_b9_multislice(self) -> None:
        rng = random.Random(5304)
        m_tiles = 2  # non-multiple of 8 -> verifies OOB warp exit after BAR.SYNC!
        m_local = m_tiles * 32
        k_chunks = 6  # 768 dims = 24 u32 words -> multi-iter carry stress on (r1, r2, acc4)
        k_dims = k_chunks * 128

        w_words = [
            [[[rng.getrandbits(32) for _ in range(4)] for _ in range(32)] for _ in range(k_chunks)]
            for _ in range(m_tiles)
        ]
        wb_buf = bytearray(m_tiles * k_chunks * 512)
        for t in range(m_tiles):
            for c in range(k_chunks):
                for l in range(32):
                    struct.pack_into("<4I", wb_buf, (t * k_chunks + c) * 512 + l * 16, *w_words[t][c][l])

        rn_u16 = [0 if r == 5 else _f16_bits(rng.uniform(0.1, 4.5)) for r in range(m_local)]

        for b_sz in (3, 7, 9):
            q_words = [
                [([rng.getrandbits(32) for _ in range(4)], [rng.getrandbits(32) for _ in range(4)])
                 for _ in range(k_chunks)]
                for _ in range(b_sz)
            ]
            qb_buf = bytearray(b_sz * k_chunks * 32)
            for b in range(b_sz):
                for c in range(k_chunks):
                    off = (b * k_chunks + c) * 32
                    struct.pack_into("<4I", qb_buf, off, *q_words[b][c][0])
                    struct.pack_into("<4I", qb_buf, off + 16, *q_words[b][c][1])

            g = emu_sm70.GlobalMemory()
            ord_va, wb_va, rn_va, qb_va = 0x10000, 0x20000, 0x40000, 0x50000
            g.map_region(ord_va, bytearray(b_sz * m_local * 2))
            g.map_region(wb_va, wb_buf)
            g.map_region(rn_va, bytearray(struct.pack(f"<{m_local}H", *rn_u16)))
            g.map_region(qb_va, qb_buf)

            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, ord_va)
            _cbuf_u64(cb, 0x168, wb_va)
            _cbuf_u64(cb, 0x170, rn_va)
            _cbuf_u64(cb, 0x178, qb_va)
            cb.write_u32(0x180, m_tiles)
            cb.write_u32(0x184, k_chunks)
            cb.write_u32(0x188, b_sz)

            gx = (m_tiles + 7) // 8
            gy = (b_sz + 6) // 7
            self._run_grid("k_lmh_1bit_scan_q2_sm70", g, cb, (gx, gy, 1), (256, 1, 1), 0x2400)

            got = struct.unpack(f"<{b_sz * m_local}H", g.read_raw(ord_va, b_sz * m_local * 2))
            for b in range(b_sz):
                for r in range(m_local):
                    t, l = r >> 5, r & 31
                    hw = 0
                    for c in range(k_chunks):
                        b0, b1 = q_words[b][c]
                        ww = w_words[t][c][l]
                        for j in range(4):
                            hw += (ww[j] ^ b0[j]).bit_count() + 2 * (ww[j] ^ b1[j]).bit_count()
                    dot = 3 * k_dims - 2 * hw
                    score = _f32(float(dot) * _f16_val(rn_u16[r]))
                    exp_o15 = _ord15_from_f32(score)
                    self.assertEqual(got[b * m_local + r], exp_o15, f"B={b_sz} b={b} r={r}")

    def test_05_part_topk_and_bsearch_sel_ties_and_extremes(self) -> None:
        rng = random.Random(5305)
        # (A) part_topk exact per-warp Top-4 (M_local = 600, grid_x = 1 -> 8 warps, stride 256)
        m_local, grid_x, b_sz = 600, 1, 2
        ord_vals = [[rng.randint(0, 32767) for _ in range(m_local)] for _ in range(b_sz)]
        ord_vals[0][0] = 0  # must clamp to 1 so row 0 != empty 0!
        ord_vals[0][5] = 32767
        ord_vals[0][261] = 32767  # same lane (5) tie -> higher row 261 wins!

        g = emu_sm70.GlobalMemory()
        pc_va, o_va = 0x10000, 0x20000
        g.map_region(pc_va, bytearray(b_sz * grid_x * 32 * 4))
        flat = [v for row in ord_vals for v in row]
        g.map_region(o_va, bytearray(struct.pack(f"<{len(flat)}H", *flat)))
        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, pc_va)
        _cbuf_u64(cb, 0x168, o_va)
        cb.write_u32(0x170, m_local)
        cb.write_u32(0x174, grid_x)
        cb.write_u32(0x178, b_sz)
        self._run_grid("k_lmh_1bit_part_topk_sm70", g, cb, (grid_x, b_sz, 1), (256, 1, 1), 0x400)
        got_pc = struct.unpack(f"<{b_sz * 32}I", g.read_raw(pc_va, b_sz * 32 * 4))
        for b in range(b_sz):
            for wid in range(8):
                warp_items = []
                for lane in range(32):
                    r = wid * 32 + lane
                    while r < m_local:
                        k15 = max(ord_vals[b][r], 1)
                        warp_items.append((k15 << 17) | r)
                        r += grid_x * 256
                exp = sorted(warp_items, reverse=True)[:4]
                exp += [0] * (4 - len(exp))
                self.assertEqual(list(got_pc[b * 32 + wid * 4 : b * 32 + wid * 4 + 4]), exp)

        # (B) bsearch_sel: random, 100% duplicate keys (1, 16384, 32767), n_valid < kg, & 2560->512!
        cases = [
            ("rand_256_32", [((rng.randint(63, 32704) << 17) | (i * 7)) for i in range(256)], 32),
            ("all_eq_mid", [((16384 << 17) | i) for i in range(300)], 64),
            ("all_eq_min1", [((1 << 17) | i) for i in range(100)], 25),
            ("all_eq_max", [((32767 << 17) | i) for i in range(120)], 40),
            ("sparse_sent", [((500 + i) << 17) | i for i in range(8)] + [0] * 24, 16),
            ("full_2560_512", [((rng.randint(63, 32704) << 17) | (i * 48)) for i in range(2560)], 512),
        ]
        for label, cands, kg in cases:
            gg = emu_sm70.GlobalMemory()
            out_va, in_va = 0x10000, 0x20000
            gg.map_region(out_va, bytearray(kg * 4))
            gg.map_region(in_va, bytearray(struct.pack(f"<{len(cands)}I", *cands)))
            cbb = emu_sm70.ConstantMemory()
            _cbuf_u64(cbb, 0x160, out_va)
            _cbuf_u64(cbb, 0x168, in_va)
            cbb.write_u32(0x170, len(cands))
            cbb.write_u32(0x174, kg)
            cbb.write_u32(0x178, 1)
            self._run_grid("k_lmh_1bit_bsearch_sel_sm70", gg, cbb, (1, 1, 1), (256, 1, 1), 0x100)
            sel = list(struct.unpack(f"<{kg}I", gg.read_raw(out_va, kg * 4)))
            valid = [c for c in cands if c != 0]
            if len(valid) < kg:
                self.assertEqual(set(sel[: len(valid)]), {c & 0x1FFFF for c in valid}, label)
                self.assertEqual(sel[len(valid) :], [0xFFFFFFFF] * (kg - len(valid)), label)
            else:
                self.assertEqual(len(set(sel)), kg, f"{label}: duplicate rows!")
                key_of = {c & 0x1FFFF: c >> 17 for c in valid}
                sorted_keys = sorted((c >> 17 for c in valid), reverse=True)
                thresh_k = sorted_keys[kg - 1]
                for r in sel:
                    self.assertIn(r, key_of, label)
                    self.assertGreaterEqual(key_of[r], thresh_k, label)
                must_have = {c & 0x1FFFF for c in valid if (c >> 17) > thresh_k}
                self.assertTrue(must_have.issubset(set(sel)), label)

    def test_06_rerank_i8g64_v1_v2_and_top16_tiebreak_lut(self) -> None:
        rng = random.Random(5306)
        m, k, b_sz, kg = 64, 512, 2, 10  # kg=10 non-multiple of 4
        u8_rows = [[rng.randint(0, 255) for _ in range(k)] for _ in range(m)]
        sc_v1 = [[_f16_bits(rng.uniform(0.004, 0.02)) for _ in range(k // 64)] for _ in range(m)]
        sc_v2 = [[_f16_bits(_f16_val(h) * 128.0) for h in row] for row in sc_v1]
        x_h = [[_f16_bits(rng.gauss(0.0, 0.5)) for _ in range(k)] for _ in range(b_sz)]
        idxs = [
            [0, 31, 32, 63, 7, 19, 44, 0xFFFFFFFF, 12, 55],
            [63, 62, 1, 2, 3, 4, 64, 5, 6, 7],  # 64 == M_local -> -inf!
        ]

        for tag, sc_tbl, v2_flag in (("v1", sc_v1, 0), ("v2", sc_v2, 1)):
            g = emu_sm70.GlobalMemory()
            out_va, w_va, x_va, idx_va = 0x10000, 0x20000, 0x80000, 0x90000
            g.map_region(out_va, bytearray(b_sz * kg * 4))
            g.map_region(w_va, _pack_i8g64_rd32(u8_rows, sc_tbl, m, k))
            g.map_region(x_va, bytearray(struct.pack(f"<{b_sz * k}H", *[v for r in x_h for v in r])))
            g.map_region(idx_va, bytearray(struct.pack(f"<{b_sz * kg}I", *[v for r in idxs for v in r])))
            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, out_va)
            _cbuf_u64(cb, 0x168, w_va)
            _cbuf_u64(cb, 0x170, x_va)
            _cbuf_u64(cb, 0x178, idx_va)
            cb.write_u32(0x180, k)
            cb.write_u32(0x184, kg)
            cb.write_u32(0x188, b_sz)
            cb.write_u32(0x18C, m)
            cb.write_u32(DIA_I8G64_V2_C0, v2_flag)
            self._run_grid("k_lmh_1bit_rerank_i8g64_sm70", g, cb, ((kg + 3) // 4, b_sz, 1), (32, 1, 1), 0x400)
            got = struct.unpack(f"<{b_sz * kg}f", g.read_raw(out_va, b_sz * kg * 4))
            w_ref = _dequant_i8g64_ref(u8_rows, sc_tbl, v2=bool(v2_flag))
            for b in range(b_sz):
                xf = [_f16_val(h) for h in x_h[b]]
                for j, r in enumerate(idxs[b]):
                    gv = got[b * kg + j]
                    if r >= m:
                        self.assertTrue(math.isinf(gv) and gv < 0, f"{tag} b={b} j={j} got={gv}")
                    else:
                        ref = sum(w_ref[r][c] * xf[c] for c in range(k))
                        self.assertAlmostEqual(gv, ref, delta=5e-4, msg=f"{tag} b={b} j={j}")

        # Top-16 kernel: multi-chunk kg=300 (>256), LUT on & off, exact ties, -0.0, NaN, empty <16
        for use_lut, kg_t in ((True, 300), (False, 300), (False, 5)):
            m_loc = 400
            vocab_off = 100
            perm_lut = [10000 - i for i in range(vocab_off + m_loc)]  # reversed -> catches tiebreak!
            rows = list(range(kg_t))
            logits = [rng.uniform(-5.0, 5.0) for _ in range(kg_t)]
            if kg_t >= 300:
                logits[10] = 9.5
                logits[275] = 9.5  # exact tie across chunk 0 and chunk 1!
                logits[20] = -0.0
                logits[21] = 0.0
                logits[22] = float("nan")
            g = emu_sm70.GlobalMemory()
            ov, oi, lv, rv, pv = 0x10000, 0x11000, 0x20000, 0x30000, 0x40000
            g.map_region(ov, bytearray(16 * 4))
            g.map_region(oi, bytearray(16 * 4))
            g.map_region(lv, bytearray(struct.pack(f"<{kg_t}f", *logits)))
            g.map_region(rv, bytearray(struct.pack(f"<{kg_t}I", *rows)))
            if use_lut:
                g.map_region(pv, bytearray(struct.pack(f"<{len(perm_lut)}I", *perm_lut)))
            cb = emu_sm70.ConstantMemory()
            _cbuf_u64(cb, 0x160, ov)
            _cbuf_u64(cb, 0x168, oi)
            _cbuf_u64(cb, 0x170, lv)
            _cbuf_u64(cb, 0x178, rv)
            _cbuf_u64(cb, 0x180, pv if use_lut else 0)
            cb.write_u32(0x188, kg_t)
            cb.write_u32(0x18C, 1)
            cb.write_u32(0x190, vocab_off)
            cb.write_u32(0x194, m_loc)
            self._run_grid("k_lmh_1bit_top16_sm70", g, cb, (1, 1, 1), (256, 1, 1), 0x400)
            gv = struct.unpack("<16I", g.read_raw(ov, 64))
            gi = struct.unpack("<16I", g.read_raw(oi, 64))
            cands_ref = []
            for r, lv_f in zip(rows, logits):
                if math.isnan(lv_f):
                    continue
                v_f = 0.0 if lv_f == 0.0 else _f32(lv_f)
                cid = perm_lut[r + vocab_off] if use_lut else (r + vocab_off)
                cands_ref.append((v_f, -cid, _f32_bits(v_f), cid))
            cands_ref.sort(reverse=True)
            for s in range(16):
                if s < len(cands_ref):
                    self.assertEqual(gv[s], cands_ref[s][2], f"lut={use_lut} kg={kg_t} s={s}")
                    self.assertEqual(gi[s], cands_ref[s][3], f"lut={use_lut} kg={kg_t} s={s}")
                else:
                    self.assertEqual(gv[s], 0xFF800000)
                    self.assertEqual(gi[s], 0xFFFFFFFF)

    def test_07_end_to_end_8kernel_pipeline_v2_parity(self) -> None:
        rng = random.Random(5307)
        m, k, b_sz, kg = 128, 512, 2, 32
        m_tiles, n_sb, k_chunks = m // 32, k // 256, k // 128
        dc = [rng.randint(-40, 40) for _ in range(k)]  # strong column DC shift -> tests centering!
        u8_rows = [[max(0, min(255, 128 + dc[c] + rng.randint(-18, 18))) for c in range(k)] for _ in range(m)]
        # Plant distinct strong signal rows for token 0 (rows 11, 77) and token 1 (rows 3, 105)
        sig0 = [1 if rng.random() > 0.5 else -1 for _ in range(k)]
        sig1 = [1 if rng.random() > 0.5 else -1 for _ in range(k)]
        for c in range(k):
            u8_rows[11][c] = max(0, min(255, 128 + dc[c] + 75 * sig0[c]))
            u8_rows[77][c] = max(0, min(255, 128 + dc[c] + 55 * sig0[c]))
            u8_rows[3][c] = max(0, min(255, 128 + dc[c] + 75 * sig1[c]))
            u8_rows[105][c] = max(0, min(255, 128 + dc[c] + 55 * sig1[c]))
        sc_v2 = [[_f16_bits(1.25) for _ in range(k // 64)] for _ in range(m)]
        x_h = [
            [_f16_bits(float(sig0[c]) * 0.6) for c in range(k)],
            [_f16_bits(float(sig1[c]) * 0.6) for c in range(k)],
        ]
        perm_lut = [5000 + (i * 17) % 997 for i in range(m)]
        # Guarantee unique canonical IDs
        perm_lut = [5000 + i * 3 for i in range(m)]

        g = emu_sm70.GlobalMemory()
        va_w, va_mu, va_wb, va_rn = 0x100000, 0x200000, 0x300000, 0x400000
        va_x, va_qb, va_o15, va_pc = 0x500000, 0x600000, 0x700000, 0x800000
        va_idx, va_log, va_ov, va_oi, va_lut = 0x900000, 0xA00000, 0xB00000, 0xC00000, 0xD00000
        g.map_region(va_w, _pack_i8g64_rd32(u8_rows, sc_v2, m, k))
        g.map_region(va_mu, bytearray(k * 4))
        g.map_region(va_wb, bytearray(m_tiles * k_chunks * 512))
        g.map_region(va_rn, bytearray(m * 2))
        g.map_region(va_x, bytearray(struct.pack(f"<{b_sz * k}H", *[v for r in x_h for v in r])))
        g.map_region(va_qb, bytearray(b_sz * k_chunks * 32))
        g.map_region(va_o15, bytearray(b_sz * m * 2))
        g.map_region(va_pc, bytearray(b_sz * 32 * 4))
        g.map_region(va_idx, bytearray(b_sz * kg * 4))
        g.map_region(va_log, bytearray(b_sz * kg * 4))
        g.map_region(va_ov, bytearray(b_sz * 16 * 4))
        g.map_region(va_oi, bytearray(b_sz * 16 * 4))
        g.map_region(va_lut, bytearray(struct.pack(f"<{m}I", *perm_lut)))

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_mu); _cbuf_u64(cb, 0x168, va_w)
        cb.write_u32(0x170, m_tiles); cb.write_u32(0x174, n_sb); cb.write_u32(DIA_I8G64_V2_C0, 1)
        self._run_grid("k_lmh_1bit_build_mu_sm70", g, cb, (n_sb, 1, 1), (256, 1, 1), 0x2000)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_wb); _cbuf_u64(cb, 0x168, va_rn)
        _cbuf_u64(cb, 0x170, va_w); _cbuf_u64(cb, 0x178, va_mu)
        cb.write_u32(0x180, m_tiles); cb.write_u32(0x184, n_sb); cb.write_u32(DIA_I8G64_V2_C0, 1)
        self._run_grid("k_lmh_1bit_build_index_sm70", g, cb, (m_tiles, 1, 1), (256, 1, 1), 0x400)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_qb); _cbuf_u64(cb, 0x168, va_x)
        cb.write_u32(0x170, k); cb.write_u32(0x174, b_sz); cb.write_u32(0x178, 0)
        self._run_grid("k_lmh_1bit_quant_q_sm70", g, cb, (b_sz, 1, 1), (256, 1, 1), 0x5100)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_o15); _cbuf_u64(cb, 0x168, va_wb)
        _cbuf_u64(cb, 0x170, va_rn); _cbuf_u64(cb, 0x178, va_qb)
        cb.write_u32(0x180, m_tiles); cb.write_u32(0x184, k_chunks); cb.write_u32(0x188, b_sz)
        self._run_grid("k_lmh_1bit_scan_q2_sm70", g, cb, (1, 1, 1), (256, 1, 1), 0x2400)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_pc); _cbuf_u64(cb, 0x168, va_o15)
        cb.write_u32(0x170, m); cb.write_u32(0x174, 1); cb.write_u32(0x178, b_sz)
        self._run_grid("k_lmh_1bit_part_topk_sm70", g, cb, (1, b_sz, 1), (256, 1, 1), 0x400)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_idx); _cbuf_u64(cb, 0x168, va_pc)
        cb.write_u32(0x170, 32); cb.write_u32(0x174, kg); cb.write_u32(0x178, b_sz)
        self._run_grid("k_lmh_1bit_bsearch_sel_sm70", g, cb, (b_sz, 1, 1), (256, 1, 1), 0x100)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_log); _cbuf_u64(cb, 0x168, va_w)
        _cbuf_u64(cb, 0x170, va_x); _cbuf_u64(cb, 0x178, va_idx)
        cb.write_u32(0x180, k); cb.write_u32(0x184, kg); cb.write_u32(0x188, b_sz)
        cb.write_u32(0x18C, m); cb.write_u32(DIA_I8G64_V2_C0, 1)
        self._run_grid("k_lmh_1bit_rerank_i8g64_sm70", g, cb, (kg // 4, b_sz, 1), (32, 1, 1), 0x400)

        cb = emu_sm70.ConstantMemory()
        _cbuf_u64(cb, 0x160, va_ov); _cbuf_u64(cb, 0x168, va_oi)
        _cbuf_u64(cb, 0x170, va_log); _cbuf_u64(cb, 0x178, va_idx)
        _cbuf_u64(cb, 0x180, va_lut); cb.write_u32(0x188, kg)
        cb.write_u32(0x18C, b_sz); cb.write_u32(0x190, 0); cb.write_u32(0x194, m)
        self._run_grid("k_lmh_1bit_top16_sm70", g, cb, (b_sz, 1, 1), (256, 1, 1), 0x400)

        w_ref = _dequant_i8g64_ref(u8_rows, sc_v2, v2=True)
        for b, exp_top2 in ((0, (11, 77)), (1, (3, 105))):
            ov = struct.unpack("<16f", g.read_raw(va_ov + b * 64, 64))
            oi = struct.unpack("<16I", g.read_raw(va_oi + b * 64, 64))
            self.assertEqual((oi[0], oi[1]), (perm_lut[exp_top2[0]], perm_lut[exp_top2[1]]))
            xf = [_f16_val(h) for h in x_h[b]]
            for s, r_true in enumerate(exp_top2):
                ref_dot = sum(w_ref[r_true][c] * xf[c] for c in range(k))
                self.assertAlmostEqual(ov[s], ref_dot, delta=5e-3)

    def test_08_host_runtime_cli_and_vram_wiring(self) -> None:
        mn = (REPO_ROOT / "engine/qwen38/main.asm").read_text(encoding="utf-8")
        eng = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        df2 = (REPO_ROOT / "engine/qwen38/dflash2_runtime.inc").read_text(encoding="utf-8")
        js = (REPO_ROOT / "engine/qwen38/joint_spec_runtime.inc").read_text(encoding="utf-8")
        sc = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        ka = (REPO_ROOT / "engine/kernels/kernels_all_q38.asm").read_text(encoding="utf-8")

        self.assertIn("[--frspec 32k|64k|1bit|1bit-512|1bit-1k|off]", mn)
        # Default --frspec 1bit maps to kg=512/GPU (1,024 total); 1bit-512 explicitly selects kg=256/GPU.
        self.assertIn(".fr_1bit_set512:", mn)
        self.assertIn(".fr_1bit_512:", mn)
        self.assertIn("g_lmh_1bit_kg", mn)
        self.assertIn("q38_df2_lmh_1bit_init", eng)
        for sym in EXPECTED_NEW_KERNELS:
            self.assertIn(sym, eng)
            self.assertIn(sym, df2)
        for sym in list(EXPECTED_NEW_KERNELS)[2:]:
            self.assertIn(sym, js)
        self.assertIn("LMH1B_ALLOC_BYTES", js)
        self.assertIn("LMH1B_ALLOC_BYTES", sc)
        # Keep exactly 1 gpu_alloc inside joint_spec_runtime.inc (+0 B batched draft invariant)
        self.assertEqual(len(re.findall(r"\bcall\s+gpu_alloc\b", js)), 1)
        # Tail-append order strictly right after kernels_diamond_v3_sm70.asm
        inc_lines = [ln.strip() for ln in ka.splitlines() if ln.strip().startswith("%include ")]
        v3_idx = inc_lines.index('%include "kernels_diamond_v3_sm70.asm"')
        self.assertEqual(inc_lines[v3_idx + 1], '%include "kernels_lmhead_1bit_sm70.asm"')


if __name__ == "__main__":
    unittest.main()
