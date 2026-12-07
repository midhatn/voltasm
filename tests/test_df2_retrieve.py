# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & reference-math unit tests for DFlash2
Pre-RoPE int8 Far-KV passage retrieval (`--df2-retrieve [32k|16k|off]`):

1. `k_df2_far_store_int8_sm70` + `k_df2_far_update_ksum_sm70`:
   - Pre-RoPE RMSNorm_128(K) + raw V symmetric int8 round-trip (`s = clamp(amax/127, 1e-8, 65504)`).
   - Zero-vector (`amax=0`) and overflow-clamp (`amax/127 > 65504`) NaN/inf immunity.
   - Partial chunk masking (`far_pos < 0`), cross-chunk boundary (`grid_y=2`),
     and cyclic ring wrap-around stale-row masking + `-1` cleanup.
2. `k_df2_far_score_chunks_sm70` + `k_df2_far_topk_chunks_sm70`:
   - Instant `p0 <= 2048` no-op (`n_far = 0`) and empty/Warm-URC (`far_cpos = -1`) fallback.
   - Anchor row-0 pre-RoPE 4-head GQA mean query scoring + `far_cut = p0 - 1536` gating.
   - Deterministic top-32 selection tie-breaking (smaller chunk slot wins on equal score),
     chronological ascending `far_cpos` bitonic sort (including wrapped cyclic indices),
     and trailing local-ring overlap trimming.
3. `k_df2_far_gather_rope_sm70`:
   - `R(p0 - 2048) * R(idx)` angle-addition identity vs FP64 `RoPE(p_virt)` (`max_err < 1e-6`
     even at `p0 = 262,144`!).
   - Full SM70 SASS NeoX split-half `(j, j+64)` dequant + RoPE parity, unrotated V parity,
     and invalid/stale slot zero-fill.
4. `k_df2_swa_attn_b8_splitk_sm70`:
   - Exact byte-for-byte bit-identity when `ws_far_k16_va == 0` vs `n_far == 0` vs `s <= 2048`.
   - Active Far-KV prefix splice verifying far-to-ring tile transition (`n_far = 1`, `s = 2100`)
     matches exact FP32 softmax across all 8 bidirectional block queries `i = 0..7`.
"""
import math
from pathlib import Path
import random
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLCHAIN_DIR = REPO_ROOT / "toolchain"
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import emu_sm70

F32_NEG_MAX_U32 = 0xFF7FFFFF
F32_NEG_MAX = struct.unpack("<f", struct.pack("<I", F32_NEG_MAX_U32))[0]
ROPE_THETA = 10_000_000.0
DF2_INV_FREQ = [math.exp(j * (-2.0 / 128.0) * math.log(ROPE_THETA)) for j in range(64)]


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _rmsnorm_128(x, w):
    ss = sum(v * v for v in x)
    inv = 1.0 / math.sqrt(ss / 128.0 + 1e-6)
    return [x[d] * inv * w[d] for d in range(128)]


def _quant_sym_s8(x):
    amax = max(abs(v) for v in x)
    s = min(max(amax / 127.0, 1e-8), 65504.0)
    s16_b = _f16_bits(s)
    inv_s = 1.0 / s
    qs = []
    for v in x:
        c = max(-127.0, min(127.0, v * inv_s))
        q = int(round(c))
        qs.append(max(-127, min(127, q)))
    return qs, s16_b, _f16_to_f32(s16_b)


def _run_sm70(kernels, name, grid, block, cb0_bytes, gmem, smem_size=0x400):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        kernels[name].code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=smem_size,
    )
    return sim.run_grid(grid, block)


def _gmem_write(mem: emu_sm70.GlobalMemory, addr: int, payload: bytes) -> None:
    end = addr + len(payload)
    for r in mem._regions:
        if r.base <= addr and end <= r.end:
            off = addr - r.base
            r.data[off : off + len(payload)] = payload
            return
    raise AssertionError(f"unmapped write at {addr:#x} (+{len(payload)})")


def _gmem_write_u32(mem: emu_sm70.GlobalMemory, addr: int, val: int) -> None:
    _gmem_write(mem, addr, struct.pack("<I", val & 0xFFFFFFFF))


def _gmem_read_u32(mem: emu_sm70.GlobalMemory, addr: int) -> int:
    return struct.unpack("<I", mem.read_raw(addr, 4))[0]


def _run_single_cta(kernels, name, cta_xyz, block, cb0_bytes, gmem, smem_size=0x2000):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        kernels[name].code,
        cbuf=cbuf,
        gmem=gmem,
        smem_size=smem_size,
    )
    return sim.run_cta(block=block, ctaid=cta_xyz)


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _ref_far_topk(score_bits, cpos, p0: int, k_ret: int = 32, nc_arg=None):
    """Exact bit-level reference for `k_df2_far_topk_chunks_sm70` (NaN-safe)."""
    if p0 <= 2048:
        return 0, None
    nc = min(len(score_bits) if nc_arg is None else nc_arg, 2048)
    k = min(k_ret, 32)
    elig = []
    for c in range(nc):
        val = _bits_to_f32(score_bits[c])
        if math.isnan(val):
            continue
        if val > F32_NEG_MAX:
            elig.append((val, c))
    elig.sort(key=lambda item: (-item[0], item[1]))
    sel = [c for _, c in elig[:k]]
    sel.sort(key=lambda c: (cpos[c], c))
    p_lo = (p0 - 2048) & 0xFFFFFFFF
    found = len(sel)
    while found > 0:
        last_cp = cpos[sel[found - 1]]
        local_start_u = (p_lo + (found << 4)) & 0xFFFFFFFF
        local_start_s = local_start_u - 0x100000000 if (local_start_u & 0x80000000) else local_start_u
        if last_cp < local_start_s:
            break
        found -= 1
    return found, sel[:found] + [-1] * (32 - found)


def _df2r_order_score(bits: int, c: int):
    """Mirror of SM70 `DF2R_ORDER_SCORE` macro (unsigned 64-bit descending key)."""
    bits &= 0xFFFFFFFF
    canon = 0 if bits == 0x80000000 else bits
    mask = 0xFFFFFFFF if (canon & 0x80000000) else 0x80000000
    ordered = canon ^ mask
    if ((ordered + 0xFF7FFFFF) & 0xFFFFFFFF) < 0xFF000000:
        return ordered, (c ^ 0xFFFFFFFF) & 0xFFFFFFFF
    return 0, 0


class TestDf2RetrieveMath(unittest.TestCase):
    def test_order_score_and_cpos_key_bijections(self) -> None:
        """Verify IEEE-754 boundary filtering, -0.0==+0.0 canon, and i32 cpos key order."""
        # Ineligible patterns must all map to (0, 0)
        for bad in (
            0x7F800001,  # +sNaN
            0x7FC00000,  # +qNaN
            0x7FFFFFFF,  # +NaN max
            0xFF800001,  # -sNaN
            0xFFC00000,  # -qNaN
            0xFFFFFFFF,  # -NaN max
            0xFF800000,  # -inf
            0xFF7FFFFF,  # -FLT_MAX sentinel
        ):
            self.assertEqual(_df2r_order_score(bad, 7), (0, 0), f"bad bits {bad:#010x}")

        # Strictly ascending eligible IEEE-754 floats must produce strictly ascending key_hi > 0
        asc_bits = [
            0xFF7FFFFE,  # nextafter(-FLT_MAX, 0)
            _f32_bits(-100.0),
            _f32_bits(-1.0),
            0x80000001,  # -min_subnorm
            0x00000000,  # +0.0
            0x00000001,  # +min_subnorm
            _f32_bits(1.0),
            0x7F7FFFFF,  # +FLT_MAX
            0x7F800000,  # +inf
        ]
        keys = [_df2r_order_score(b, 0)[0] for b in asc_bits]
        self.assertGreater(keys[0], 0)
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))

        # -0.0 and +0.0 must canonicalize identically; smaller chunk slot must yield larger key_lo
        k_neg0_c5 = _df2r_order_score(0x80000000, 5)
        k_pos0_c10 = _df2r_order_score(0x00000000, 10)
        self.assertEqual(k_neg0_c5[0], k_pos0_c10[0])
        self.assertGreater(k_neg0_c5, k_pos0_c10)

        # Signed i32 far_cpos key (cpos ^ 0x7fffffff, ~cslot) sorts ascending & keeps INT32_MAX > (0, 0)
        cpos_vals = [-2147483648, -1000, -1, 0, 1, 8463, 2147483647]
        cp_keys = [(((cp & 0xFFFFFFFF) ^ 0x7FFFFFFF), (2047 ^ 0xFFFFFFFF)) for cp in cpos_vals]
        self.assertEqual(cp_keys, sorted(cp_keys, reverse=True))
        self.assertGreater(cp_keys[-1], (0, 0))

    def test_rope_angle_addition_identity_up_to_256k(self) -> None:
        """Verify R(p0 - 2048) * R(idx) matches FP64 RoPE(p_virt) to < 1e-6 rad at 256K!"""
        dcos = [[_f32(math.cos(idx * DF2_INV_FREQ[j])) for j in range(64)] for idx in range(512)]
        dsin = [[_f32(math.sin(idx * DF2_INV_FREQ[j])) for j in range(64)] for idx in range(512)]

        for p0 in (2049, 8465, 32768, 131072, 262144):
            base = p0 - 2048
            bcos = [_f32(math.cos(base * DF2_INV_FREQ[j])) for j in range(64)]
            bsin = [_f32(math.sin(base * DF2_INV_FREQ[j])) for j in range(64)]
            max_err = 0.0
            for idx in (0, 1, 15, 16, 127, 255, 384, 511):
                pv = base + idx
                for j in range(64):
                    c_add = _f32(_f32(bcos[j] * dcos[idx][j]) - _f32(bsin[j] * dsin[idx][j]))
                    s_add = _f32(_f32(bsin[j] * dcos[idx][j]) + _f32(bcos[j] * dsin[idx][j]))
                    c_ref = math.cos(pv * DF2_INV_FREQ[j])
                    s_ref = math.sin(pv * DF2_INV_FREQ[j])
                    max_err = max(max_err, abs(c_add - c_ref), abs(s_add - s_ref))
            self.assertLess(max_err, 1e-6, f"p0={p0}: max angle-add error {max_err:.3e} >= 1e-6")


@unittest.skipUnless(
    (REPO_ROOT / "build" / "kernels_all_q38.o").is_file(),
    "requires built build/kernels_all_q38.o",
)
class TestDf2RetrieveSm70Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(REPO_ROOT / "build" / "kernels_all_q38.o")

    def test_store_int8_and_update_ksum_partial_cross_and_wrap(self) -> None:
        """Exercise pre-RoPE store, zero/overflow clamp, partial chunk mean,
        cross-chunk boundary (pos0=13, n_ctx=6), and ring wrap-around stale clear."""
        rng = random.Random(1901)
        cap = 32  # 2 chunks of 16 tokens for fast exact cyclic wrap testing
        nc = cap // 16
        n_layers = 5
        n_kh = 4
        hd = 128

        mem = emu_sm70.GlobalMemory()
        kv_va = 0x100000
        kn_va = 0x180000
        kq_va = 0x200000
        vq_va = 0x240000
        ks_va = 0x280000
        vs_va = 0x2A0000
        ksum_va = 0x2C0000
        pos_va = 0x300000
        cpos_va = 0x310000
        st_va = 0x320000

        knorm = [[_f32(rng.uniform(0.5, 1.8)) for _ in range(hd)] for _ in range(n_layers)]
        mem.map_region(kv_va, 8 * 5120 * 4)
        mem.map_region(kn_va, struct.pack(f"<{n_layers * hd}f", *[x for row in knorm for x in row]), readonly=True)
        mem.map_region(kq_va, n_layers * cap * n_kh * hd)
        mem.map_region(vq_va, n_layers * cap * n_kh * hd)
        mem.map_region(ks_va, n_layers * cap * n_kh * 2)
        mem.map_region(vs_va, n_layers * cap * n_kh * 2)
        mem.map_region(ksum_va, n_layers * nc * n_kh * hd * 2)
        mem.map_region(pos_va, struct.pack(f"<{cap}i", *([-1] * cap)))
        mem.map_region(cpos_va, struct.pack(f"<{nc}i", *([-1] * nc)))
        mem.map_region(st_va, 256)

        ref_k_deq = {}  # (pos, l, kh) -> [128] f32

        def ingest_batch(pos0: int, rows_kv):
            n_ctx = len(rows_kv)
            buf = bytearray(8 * 5120 * 4)
            for t, row in enumerate(rows_kv):
                struct.pack_into("<5120f", buf, t * 5120 * 4, *row)
            _gmem_write(mem, kv_va, bytes(buf))
            _gmem_write_u32(mem, st_va + 48, n_ctx)
            _gmem_write_u32(mem, st_va + 52, pos0)

            cb_st = struct.pack(
                "<QQQQQQQQIII",
                kv_va, kn_va, kq_va, vq_va, ks_va, vs_va, pos_va, st_va,
                cap, 0, 0,
            )
            _run_sm70(self.kernels, "k_df2_far_store_int8_sm70", (20, 8, 1), (32, 1, 1), cb_st, mem)

            cb_ks = struct.pack(
                "<QQQQQQIII",
                kq_va, ks_va, ksum_va, pos_va, cpos_va, st_va,
                cap, 0, 0,
            )
            _run_sm70(self.kernels, "k_df2_far_update_ksum_sm70", (20, 2, 1), (32, 1, 1), cb_ks, mem)

            for t, row in enumerate(rows_kv):
                p = pos0 + t
                slot = p & (cap - 1)
                for l in range(n_layers):
                    for kh in range(n_kh):
                        base = l * 1024 + kh * 128
                        k_raw = row[base : base + 128]
                        v_raw = row[base + 512 : base + 640]
                        k_n = _rmsnorm_128(k_raw, knorm[l])
                        exp_kq, exp_ks_b, exp_ks = _quant_sym_s8(k_n)
                        exp_vq, exp_vs_b, _ = _quant_sym_s8(v_raw)

                        hidx = (l * cap + slot) * 4 + kh
                        got_kq = list(struct.unpack("<128b", mem.read_raw(kq_va + hidx * 128, 128)))
                        got_vq = list(struct.unpack("<128b", mem.read_raw(vq_va + hidx * 128, 128)))
                        got_ks_b = struct.unpack("<H", mem.read_raw(ks_va + hidx * 2, 2))[0]
                        got_vs_b = struct.unpack("<H", mem.read_raw(vs_va + hidx * 2, 2))[0]
                        got_ks = _f16_to_f32(got_ks_b)

                        self.assertFalse(math.isnan(got_ks) or math.isinf(got_ks))
                        self.assertFalse(math.isnan(_f16_to_f32(got_vs_b)) or math.isinf(_f16_to_f32(got_vs_b)))
                        self.assertLessEqual(abs(got_ks_b - exp_ks_b), 1)
                        self.assertLessEqual(abs(got_vs_b - exp_vs_b), 1)
                        for d in range(hd):
                            self.assertLessEqual(abs(got_kq[d] - exp_kq[d]), 1)
                            self.assertLessEqual(abs(got_vq[d] - exp_vq[d]), 1)
                        ref_k_deq[(p, l, kh)] = [got_kq[d] * got_ks for d in range(hd)]

        def make_row(special=None):
            if special == "zero":
                return [0.0] * 5120
            if special == "huge_v":
                r = [_f32(rng.uniform(-2.0, 2.0)) for _ in range(5120)]
                r[512] = _f32(1.0e8)  # V amax/127 > 65504 -> must clamp scale to 65504!
                return r
            return [_f32(rng.uniform(-3.0, 3.0)) for _ in range(5120)]

        # 1. Partial chunk: pos 0..4 (includes exact zero row & huge V clamp row!)
        ingest_batch(0, [make_row("zero"), make_row("huge_v"), make_row(), make_row(), make_row()])
        got_pos = list(struct.unpack(f"<{cap}i", mem.read_raw(pos_va, cap * 4)))
        got_cpos = list(struct.unpack(f"<{nc}i", mem.read_raw(cpos_va, nc * 4)))
        self.assertEqual(got_pos[:5], [0, 1, 2, 3, 4])
        self.assertEqual(got_pos[5:], [-1] * (cap - 5))
        self.assertEqual(got_cpos, [4, -1])

        # Verify zero row has scale=0 (f16(1e-8)==0) and q=0, and huge V clamped to 65504
        self.assertEqual(struct.unpack("<H", mem.read_raw(vs_va + (1 * 4 + 0) * 2, 2))[0], _f16_bits(65504.0))

        # Verify partial-chunk mean over ONLY valid 0..4
        for l in (0, 4):
            for kh in (0, 3):
                off = ((l * nc + 0) * 4 + kh) * 256
                got_sum = [_f16_to_f32(b) for b in struct.unpack("<128H", mem.read_raw(ksum_va + off, 256))]
                for d in range(hd):
                    exp = sum(ref_k_deq[(p, l, kh)][d] for p in range(5)) / 5.0
                    self.assertAlmostEqual(got_sum[d], exp, delta=max(2e-3, abs(exp) * 2e-3))

        # 2. Fill rest of chunk 0 + cross boundary into chunk 1 (pos 5..12, then 13..18)
        ingest_batch(5, [make_row() for _ in range(8)])
        ingest_batch(13, [make_row() for _ in range(6)])
        got_cpos = list(struct.unpack(f"<{nc}i", mem.read_raw(cpos_va, nc * 4)))
        self.assertEqual(got_cpos, [15, 18])

        # 3. Wrap-around into cslot=0 with ONLY 4 new tokens (pos 32..35)!
        # Stale slots 4..15 previously held pos 4..15 and MUST be ignored and cleared to -1!
        ingest_batch(32, [make_row() for _ in range(4)])
        got_pos = list(struct.unpack(f"<{cap}i", mem.read_raw(pos_va, cap * 4)))
        got_cpos = list(struct.unpack(f"<{nc}i", mem.read_raw(cpos_va, nc * 4)))
        self.assertEqual(got_pos[:4], [32, 33, 34, 35])
        self.assertEqual(got_pos[4:16], [-1] * 12)
        self.assertEqual(got_pos[16:19], [16, 17, 18])
        self.assertEqual(got_cpos, [35, 18])

        for l in (0, 2, 4):
            for kh in range(n_kh):
                off = ((l * nc + 0) * 4 + kh) * 256
                got_sum = [_f16_to_f32(b) for b in struct.unpack("<128H", mem.read_raw(ksum_va + off, 256))]
                for d in range(hd):
                    exp = sum(ref_k_deq[(p, l, kh)][d] for p in range(32, 36)) / 4.0
                    self.assertAlmostEqual(got_sum[d], exp, delta=max(2e-3, abs(exp) * 2e-3))

        # 4. n_ctx == 0 early exit must leave state untouched
        ingest_batch(36, [])
        self.assertEqual(list(struct.unpack(f"<{nc}i", mem.read_raw(cpos_va, nc * 4))), [35, 18])

    def test_score_and_topk_p0_gate_tiebreak_chrono_and_trim(self) -> None:
        """Verify p0<=2048 no-op, Warm-URC all -1 fallback, exact pre-RoPE scoring,
        smaller-slot tie-breaking, ascending far_cpos sort (with cyclic wrap), and trim."""
        rng = random.Random(1902)
        nc = 64  # covers > 32 chunks, fast to emulate end-to-end
        hd = 128
        mem = emu_sm70.GlobalMemory()
        scores_va = 0x100000
        qkv_va = 0x120000
        qn_va = 0x140000
        ksum_va = 0x160000
        cpos_va = 0x1A0000
        top_va = 0x1B0000
        nfar_va = 0x1C0000
        st_va = 0x1D0000

        mem.map_region(scores_va, 4 * nc * 4)
        qkv_row0 = [_f32(rng.uniform(-1.5, 1.5)) for _ in range(3072)]
        qn = [_f32(rng.uniform(0.7, 1.4)) for _ in range(hd)]
        mem.map_region(qkv_va, struct.pack("<3072f", *qkv_row0), readonly=True)
        mem.map_region(qn_va, struct.pack("<128f", *qn), readonly=True)

        ksum_vals = [[[_f16_bits(rng.uniform(-1.0, 1.0)) for _ in range(hd)] for _ in range(4)] for _ in range(nc)]
        mem.map_region(ksum_va, struct.pack(f"<{nc * 4 * hd}H", *[b for c in ksum_vals for h in c for b in h]), readonly=True)
        mem.map_region(cpos_va, nc * 4)
        mem.map_region(top_va, 4 * 32 * 4)
        mem.map_region(nfar_va, struct.pack("<4I", 99, 99, 99, 99))
        mem.map_region(st_va, 256)

        # Case A: p0 == 2048 -> instant early exit, n_far = [0,0,0,0]
        _gmem_write_u32(mem, st_va + 44, 2048)
        cb_sc = struct.pack("<QQQQQQIII", scores_va, qkv_va, qn_va, ksum_va, cpos_va, st_va, nc, 0, 1)
        cb_tk = struct.pack("<QQQQQIII", top_va, nfar_va, scores_va, cpos_va, st_va, nc, 32, 0)
        _run_sm70(self.kernels, "k_df2_far_score_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_sc, mem, smem_size=0x800)
        _run_sm70(self.kernels, "k_df2_far_topk_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_tk, mem, smem_size=0x400)
        self.assertEqual(list(struct.unpack("<4I", mem.read_raw(nfar_va, 16))), [0, 0, 0, 0])

        # Case B: Warm-URC fallback (p0 = 8000, all far_cpos = -1) -> n_far = [0,0,0,0]
        _gmem_write_u32(mem, st_va + 44, 8000)
        _gmem_write(mem, cpos_va, struct.pack(f"<{nc}i", *([-1] * nc)))
        _run_sm70(self.kernels, "k_df2_far_score_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_sc, mem, smem_size=0x800)
        _run_sm70(self.kernels, "k_df2_far_topk_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_tk, mem, smem_size=0x400)
        self.assertEqual(list(struct.unpack("<4I", mem.read_raw(nfar_va, 16))), [0, 0, 0, 0])
        self.assertEqual(list(struct.unpack("<32i", mem.read_raw(top_va, 128))), [-1] * 32)

        # Case C: Wrapped cyclic ring (lower cslots hold NEWER positions!), mixed ineligible >= far_cut & -1
        p0 = 10000
        far_cut = p0 - 1536  # 8464
        cpos = []
        for c in range(nc):
            if c in (3, 19, 44):
                cpos.append(-1)
            elif c < 20:
                cpos.append(7500 + c * 64)  # c=16..19 are >= 8464 (ineligible!)
            else:
                cpos.append(1000 + c * 40)  # older epoch at higher cslot indices!
        _gmem_write_u32(mem, st_va + 44, p0)
        _gmem_write(mem, cpos_va, struct.pack(f"<{nc}i", *cpos))
        _run_sm70(self.kernels, "k_df2_far_score_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_sc, mem, smem_size=0x800)
        _run_sm70(self.kernels, "k_df2_far_topk_chunks_sm70", (4, 1, 1), (256, 1, 1), cb_tk, mem, smem_size=0x400)

        got_nfar = list(struct.unpack("<4I", mem.read_raw(nfar_va, 16)))
        self.assertEqual(got_nfar, [32, 32, 32, 32])
        for kh in range(4):
            q_heads = [_rmsnorm_128(qkv_row0[(kh * 4 + g) * 128 : (kh * 4 + g + 1) * 128], qn) for g in range(4)]
            q_bar = [0.25 * sum(q_heads[g][d] for g in range(4)) for d in range(hd)]
            got_sc = list(struct.unpack(f"<{nc}f", mem.read_raw(scores_va + kh * nc * 4, nc * 4)))
            for c in range(nc):
                if cpos[c] < 0 or cpos[c] >= far_cut:
                    self.assertEqual(got_sc[c], F32_NEG_MAX)
                else:
                    k_f = [_f16_to_f32(b) for b in ksum_vals[c][kh]]
                    exp_dot = sum(q_bar[d] * k_f[d] for d in range(hd))
                    self.assertAlmostEqual(got_sc[c], exp_dot, delta=5e-3)
            # Check top-32 selection from GPU scores sorted chronologically by ascending far_cpos
            elig = [c for c in range(nc) if got_sc[c] > F32_NEG_MAX]
            elig.sort(key=lambda c: (-got_sc[c], c))
            exp_top = sorted(elig[:32], key=lambda c: (cpos[c], c))
            got_top = list(struct.unpack("<32i", mem.read_raw(top_va + kh * 128, 128)))
            self.assertEqual(got_top, exp_top)

        # Case D: Exact deterministic tie-breaking across all 2048 slots (smaller cslot wins!)
        nc_big = 1024
        sc_big_va = 0x200000
        cp_big_va = 0x220000
        sc_arr = [F32_NEG_MAX] * nc_big
        cp_arr = [-1] * nc_big
        # 50 eligible chunks ALL with exact tied score 4.25f at scrambled cpos!
        tied_slots = [900, 12, 513, 256, 0, 777, 33, 512, 257, 1] + list(range(100, 140))
        for k, s in enumerate(tied_slots):
            sc_arr[s] = 4.25
            cp_arr[s] = 5000 - k * 32  # strictly descending cpos < p0 - 2048
        mem.map_region(sc_big_va, struct.pack(f"<{nc_big}f", *sc_arr) * 4, readonly=True)
        mem.map_region(cp_big_va, struct.pack(f"<{nc_big}i", *cp_arr), readonly=True)
        cb_tk_big = struct.pack("<QQQQQIII", top_va, nfar_va, sc_big_va, cp_big_va, 0, nc_big, 32, 9000)
        _run_single_cta(self.kernels, "k_df2_far_topk_chunks_sm70", (0, 0, 0), (256, 1, 1), cb_tk_big, mem, smem_size=0x400)
        self.assertEqual(_gmem_read_u32(mem, nfar_va), 32)
        exp_tie = sorted(sorted(tied_slots)[:32], key=lambda c: (cp_arr[c], c))
        got_tie = list(struct.unpack("<32i", mem.read_raw(top_va, 128)))
        self.assertEqual(got_tie, exp_tie)

        # Case E: Warm-URC partial suffix trailing overlap trim (restored_len=5000, p0=6600)
        # 4 suffix chunks at cpos=[5007,5023,5039,5055] are < 6600-1536=5064,
        # yet ALL 4 are already inside the restored local ring [6600-2048+64=4616, 6600) -> trim to 0!
        sc_trim = [F32_NEG_MAX] * nc
        cp_trim = [-1] * nc
        for i in range(4):
            sc_trim[i] = 10.0 - i
            cp_trim[i] = 5007 + i * 16
        _gmem_write(mem, scores_va, struct.pack(f"<{nc}f", *sc_trim))
        _gmem_write(mem, cpos_va, struct.pack(f"<{nc}i", *cp_trim))
        cb_tk_tr = struct.pack("<QQQQQIII", top_va, nfar_va, scores_va, cpos_va, 0, nc, 32, 6600)
        _run_single_cta(self.kernels, "k_df2_far_topk_chunks_sm70", (0, 0, 0), (256, 1, 1), cb_tk_tr, mem, smem_size=0x400)
        self.assertEqual(_gmem_read_u32(mem, nfar_va), 0)

    def test_topk_bitonic_clustering_ties_ieee_and_wrap_stress(self) -> None:
        """Exhaustive bit-exact stress test for parallel bitonic `k_df2_far_topk_chunks_sm70`:
        - Worst-case clustering: all 32 winners inside 4 threads (8 rounds each, tid 0..3),
          single-thread top-8 spans, warp 0 (0..31), and warp 7 (1792..2047 contiguous & strided).
        - Deterministic equal-score tie-breaking (lowest chunk index wins, incl. all-2048 ties).
        - Negative scores, -0.0 vs +0.0 tie-break, -inf, -FLT_MAX, nextafter(-FLT_MAX, 0),
          subnormals, +inf, and +/-qNaN/+/-sNaN exclusion (incl. NaN at slot 0).
        - n_valid in {0, 1, 17, 31, 32, 33, 1024, 2048}, nc=0, nc>2048 clamp, k_ret in {0, 1, 17, 32, 64}.
        - Ring wraparound chronological far_cpos sort (high cslot < low cslot), duplicate far_cpos
          tie-break, signed INT32_MIN/INT32_MAX extremes, and non-monotonic trim boundary.
        - Guards bar_syncs == 3 and smem_bank_conflicts == 0 inside fixed 0x400 SMEM.
        """
        top_va = 0x100000
        nfar_va = 0x110000
        sc_va = 0x120000
        cp_va = 0x160000

        def run_case(label: str, sc_bits, cpos, p0: int = 10000, k_ret: int = 32, nc_arg=None):
            nc = len(sc_bits) if nc_arg is None else nc_arg
            mem = emu_sm70.GlobalMemory()
            mem.map_region(top_va, struct.pack("<128i", *([-777] * 128)))
            mem.map_region(nfar_va, struct.pack("<4I", 99, 99, 99, 99))
            mem.map_region(
                sc_va,
                struct.pack(f"<{max(1, len(sc_bits))}I", *(sc_bits or [0])),
                readonly=True,
            )
            mem.map_region(
                cp_va,
                struct.pack(f"<{max(1, len(cpos))}i", *(cpos or [-1])),
                readonly=True,
            )
            cb = struct.pack("<QQQQQIII", top_va, nfar_va, sc_va, cp_va, 0, nc, k_ret, p0)
            _, st = _run_single_cta(
                self.kernels, "k_df2_far_topk_chunks_sm70", (0, 0, 0), (256, 1, 1), cb, mem, smem_size=0x400
            )
            exp_n, exp_top = _ref_far_topk(sc_bits, cpos, p0, k_ret=k_ret, nc_arg=nc)
            got_n = _gmem_read_u32(mem, nfar_va)
            got_top = list(struct.unpack("<32i", mem.read_raw(top_va, 128)))
            self.assertEqual(got_n, exp_n, f"{label}: nfar {got_n} != {exp_n}")
            if exp_top is None:
                self.assertEqual(got_top, [-777] * 32, f"{label}: topidx touched on p0<=2048")
            else:
                self.assertEqual(got_top, exp_top, f"{label}: topidx mismatch")
                self.assertEqual(st.bar_syncs, 3, f"{label}: expected 3 BAR.SYNC, got {st.bar_syncs}")
            self.assertEqual(st.smem_bank_conflicts, 0, f"{label}: non-zero SMEM bank conflicts")

        # 1. All 32 winners concentrated across 4 threads (8 elements/thread: tid + r*256)
        cp_wrap = [7000 - c * 2 for c in range(2048)]  # higher cslot = OLDER (smaller) far_cpos!
        sc_4t = [_f32_bits(-5.0)] * 2048
        val = 10.0
        for r in range(8):
            for t in range(4):
                sc_4t[r * 256 + t] = _f32_bits(val)
                val += 1.0
        run_case("cluster_4_threads_8_rounds", sc_4t, cp_wrap)

        # Single thread tid=0 holds all top-8 (0, 256, 512, ..., 1792); tid=64,128,255 hold 9..32
        sc_1t = [_f32_bits(-2.0)] * 2048
        for r in range(8):
            sc_1t[r * 256 + 0] = _f32_bits(1000.0 + r)
            sc_1t[r * 256 + 64] = _f32_bits(900.0 + r)
            sc_1t[r * 256 + 128] = _f32_bits(800.0 + r)
            sc_1t[r * 256 + 255] = _f32_bits(700.0 + r)
        run_case("cluster_single_thread_top8_strided", sc_1t, cp_wrap)

        # All 32 winners contiguous in warp 0 (0..31)
        sc_w0 = [_f32_bits(-10.0)] * 2048
        for c in range(32):
            sc_w0[c] = _f32_bits(50.0 + c)
        run_case("cluster_warp0_contiguous", sc_w0, cp_wrap)

        # 2. All 32 winners inside warp 7 (1792..2047): contiguous tail & strided 4-thread
        sc_w7_contig = [_f32_bits(-10.0)] * 2048
        for c in range(2016, 2048):
            sc_w7_contig[c] = _f32_bits(80.0 + (2047 - c))
        run_case("cluster_warp7_2016_2047", sc_w7_contig, cp_wrap)

        sc_w7_strided = [_f32_bits(-10.0)] * 2048
        for r in range(8):
            for lane in range(28, 32):
                sc_w7_strided[r * 256 + 7 * 32 + lane] = _f32_bits(200.0 + r * 4 + lane)
        run_case("cluster_warp7_4threads", sc_w7_strided, cp_wrap)

        # 3. Equal-score tie-breaking across all 2048 slots (negative tied score -> slots 0..31)
        run_case("all_2048_tied_negative", [_f32_bits(-12.5)] * 2048, cp_wrap)

        # 4. Negative scores, -0.0 vs +0.0 tie-break, -inf, -FLT_MAX, subnormals, +inf, NaNs
        sc_ieee = [F32_NEG_MAX_U32] * 512
        cp_ieee = [6000 - c * 4 for c in range(512)]
        for idx, bits in (
            (0, 0x7FC00000),   # +qNaN at slot 0 -> excluded safely
            (1, 0xFFC00000),   # -qNaN -> excluded
            (2, 0x7F800001),   # +sNaN -> excluded
            (3, 0xFF800001),   # -sNaN -> excluded
            (4, 0xFF800000),   # -inf -> excluded
            (5, 0xFF7FFFFF),   # -FLT_MAX -> excluded
            (6, 0xFF7FFFFE),   # nextafter(-FLT_MAX, 0) -> eligible
            (7, 0x80000001),   # -min_subnorm -> eligible
            (8, 0x80000000),   # -0.0 -> ties +0.0
            (9, 0x00000000),   # +0.0 -> ties -0.0
            (10, 0x00000001),  # +min_subnorm -> eligible
            (11, 0x7F7FFFFF),  # +FLT_MAX -> eligible
            (12, 0x7F800000),  # +inf -> eligible
            (300, 0x7F800000), # +inf tie (slot 12 beats 300)
        ):
            sc_ieee[idx] = bits
        run_case("ieee754_specials_and_nan", sc_ieee, cp_ieee)

        sc_z = [F32_NEG_MAX_U32] * 1024
        cp_z = [6500 - c for c in range(1024)]
        for i in range(40):
            sc_z[i * 25] = 0x80000000 if (i % 2 == 0) else 0x00000000
        run_case("neg_zero_vs_pos_zero_tiebreak", sc_z, cp_z)

        # 5. n_valid sweep {0, 1, 17, 31, 32, 33, 1024, 2048} inside nc=2048 + nc/k_ret clamps
        for nv in (0, 1, 17, 31, 32, 33, 1024, 2048):
            rng = random.Random(2200 + nv)
            sc_nv = [F32_NEG_MAX_U32] * 2048
            for c in rng.sample(range(2048), nv):
                sc_nv[c] = _f32_bits(rng.uniform(-50.0, 50.0))
            run_case(f"n_valid_{nv}", sc_nv, cp_wrap)

        run_case("nc_zero", [], [])
        sc_clamp = [_f32_bits(-1.0)] * 2500
        sc_clamp[2048] = _f32_bits(9999.0)  # outside clamped nc=2048 -> ignored
        cp_clamp = [5000 - c for c in range(2500)]
        run_case("nc_clamp_2500", sc_clamp, cp_clamp, nc_arg=2500)
        for kr in (0, 1, 17, 32, 64):
            run_case(f"k_ret_{kr}", sc_w0[:128], cp_wrap[:128], k_ret=kr)

        # 6. Ring wraparound far_cpos (high cslot < low cslot), duplicate far_cpos, i32 extremes & trim
        sc_cp = [F32_NEG_MAX_U32] * 512
        cp_ext = [-1] * 512
        for i in range(32):
            c = (500 - i * 13) % 512
            sc_cp[c] = _f32_bits(5.0 + i)
            if i == 0:
                cp_ext[c] = -2147483648
            elif i == 1:
                cp_ext[c] = -1
            elif i in (2, 3, 4):
                cp_ext[c] = 3000  # duplicate far_cpos -> smaller cslot first
            elif i == 31:
                cp_ext[c] = 2147483647  # trimmed when p0=10000
            elif c >= 256:
                cp_ext[c] = 100 + c  # high cslot has SMALLER far_cpos (wrapped ring!)
            else:
                cp_ext[c] = 4000 + c
        run_case("wraparound_cpos_dups_extremes", sc_cp, cp_ext, p0=10000)

        # Non-monotonic overlap trim: p0=4048 -> p_lo=2000, local_start=[2016, 2032, 2048, 2064]
        # lane 3 (2064 >= 2064) pops; lane 2 (2040 < 2048) stops trim even though lane 1 (2035 >= 2032)!
        sc_nm = [F32_NEG_MAX_U32] * 64
        cp_nm = [-1] * 64
        for i, cv in enumerate((2010, 2035, 2040, 2064)):
            sc_nm[10 + i] = _f32_bits(10.0)
            cp_nm[10 + i] = cv
        run_case("trim_non_monotonic_boundary", sc_nm, cp_nm, p0=4048)

    def test_gather_rope_sass_at_256k_and_invalid_slot_zero_fill(self) -> None:
        """Verify SM70 k_df2_far_gather_rope_sm70 matches FP64 RoPE(p_virt) at p0=262,144,
        zeroes invalid/stale slots, and leaves fi >= n_far untouched."""
        rng = random.Random(1903)
        cap = 64
        nc = cap // 16
        p0 = 262144
        base_pos = p0 - 2048
        kh = 2
        fi = 1  # idx = 16..31
        cslot = 3  # slots 48..63

        mem = emu_sm70.GlobalMemory()
        wsk_va = 0x100000
        wsv_va = 0x180000
        kq_va = 0x200000
        vq_va = 0x220000
        ks_va = 0x240000
        vs_va = 0x250000
        pos_va = 0x260000
        cpos_va = 0x270000
        top_va = 0x280000
        nfar_va = 0x290000
        bcs_va = 0x2A0000
        dcos_va = 0x2B0000
        dsin_va = 0x2E0000

        canary = b"\x5a" * (4 * 512 * 128 * 2)
        mem.map_region(wsk_va, canary)
        mem.map_region(wsv_va, canary)
        kq_data = bytearray(cap * 4 * 128)
        vq_data = bytearray(cap * 4 * 128)
        ks_data = bytearray(cap * 4 * 2)
        vs_data = bytearray(cap * 4 * 2)
        pos_arr = [-1] * cap
        cpos_arr = [-1] * nc
        cpos_arr[cslot] = 16 * 100 + 15  # chunk base = 1600

        slot_ref = {}
        for lt in range(16):
            slot = cslot * 16 + lt
            if lt == 0:
                pos_arr[slot] = -1  # empty slot -> must zero-fill!
            elif lt == 15:
                pos_arr[slot] = 15  # stale prior epoch -> must zero-fill!
            else:
                pos_arr[slot] = 1600 + lt
            kq = [rng.randint(-127, 127) for _ in range(128)]
            vq = [rng.randint(-127, 127) for _ in range(128)]
            ks_b = _f16_bits(rng.uniform(0.02, 0.15))
            vs_b = _f16_bits(rng.uniform(0.02, 0.15))
            hidx = slot * 4 + kh
            struct.pack_into("<128b", kq_data, hidx * 128, *kq)
            struct.pack_into("<128b", vq_data, hidx * 128, *vq)
            struct.pack_into("<H", ks_data, hidx * 2, ks_b)
            struct.pack_into("<H", vs_data, hidx * 2, vs_b)
            slot_ref[lt] = (kq, vq, _f16_to_f32(ks_b), _f16_to_f32(vs_b))

        mem.map_region(kq_va, bytes(kq_data), readonly=True)
        mem.map_region(vq_va, bytes(vq_data), readonly=True)
        mem.map_region(ks_va, bytes(ks_data), readonly=True)
        mem.map_region(vs_va, bytes(vs_data), readonly=True)
        mem.map_region(pos_va, struct.pack(f"<{cap}i", *pos_arr), readonly=True)
        mem.map_region(cpos_va, struct.pack(f"<{nc}i", *cpos_arr), readonly=True)
        top_arr = [-1] * (4 * 32)
        top_arr[kh * 32 + fi] = cslot
        mem.map_region(top_va, struct.pack("<128i", *top_arr), readonly=True)
        mem.map_region(nfar_va, struct.pack("<4I", 0, 0, 2, 0), readonly=True)

        bcos = [_f32(math.cos(base_pos * DF2_INV_FREQ[j])) for j in range(64)]
        bsin = [_f32(math.sin(base_pos * DF2_INV_FREQ[j])) for j in range(64)]
        mem.map_region(bcs_va, struct.pack("<64f64f", *(bcos + bsin)), readonly=True)
        dcos = [_f32(math.cos(idx * DF2_INV_FREQ[j])) for idx in range(512) for j in range(64)]
        dsin = [_f32(math.sin(idx * DF2_INV_FREQ[j])) for idx in range(512) for j in range(64)]
        mem.map_region(dcos_va, struct.pack(f"<{512 * 64}f", *dcos), readonly=True)
        mem.map_region(dsin_va, struct.pack(f"<{512 * 64}f", *dsin), readonly=True)

        cb = struct.pack(
            "<QQQQQQQQQQQQQ",
            wsk_va, wsv_va, kq_va, vq_va, ks_va, vs_va, pos_va, cpos_va,
            top_va, nfar_va, bcs_va, dcos_va, dsin_va,
        )
        # Active CTA (kh=2, fi=1) and inactive CTA (kh=2, fi=2 == n_far)
        _run_single_cta(self.kernels, "k_df2_far_gather_rope_sm70", (kh, fi, 0), (256, 1, 1), cb, mem)
        _run_single_cta(self.kernels, "k_df2_far_gather_rope_sm70", (kh, 2, 0), (256, 1, 1), cb, mem)

        # Inactive chunk fi=2 must remain untouched canary
        inact_off = (kh * 512 + 32) * 256
        self.assertEqual(mem.read_raw(wsk_va + inact_off, 256), b"\x5a" * 256)

        for lt in range(16):
            idx = fi * 16 + lt
            row_off = (kh * 512 + idx) * 256
            got_k = [_f16_to_f32(b) for b in struct.unpack("<128H", mem.read_raw(wsk_va + row_off, 256))]
            got_v = [_f16_to_f32(b) for b in struct.unpack("<128H", mem.read_raw(wsv_va + row_off, 256))]
            if lt in (0, 15):
                self.assertEqual(mem.read_raw(wsk_va + row_off, 256), bytes(256))
                self.assertEqual(mem.read_raw(wsv_va + row_off, 256), bytes(256))
                continue
            kq, vq, ks, vs = slot_ref[lt]
            pv = base_pos + idx
            for j in range(64):
                c = math.cos(pv * DF2_INV_FREQ[j])
                s = math.sin(pv * DF2_INV_FREQ[j])
                k0, k2 = kq[j] * ks, kq[j + 64] * ks
                exp_k0 = _f16_to_f32(_f16_bits(k0 * c - k2 * s))
                exp_k2 = _f16_to_f32(_f16_bits(k2 * c + k0 * s))
                exp_v0 = _f16_to_f32(_f16_bits(vq[j] * vs))
                exp_v2 = _f16_to_f32(_f16_bits(vq[j + 64] * vs))
                self.assertAlmostEqual(got_k[j], exp_k0, delta=max(2e-3, abs(exp_k0) * 2e-3))
                self.assertAlmostEqual(got_k[j + 64], exp_k2, delta=max(2e-3, abs(exp_k2) * 2e-3))
                self.assertEqual(got_v[j], exp_v0)
                self.assertEqual(got_v[j + 64], exp_v2)

    def test_swa_splitk_bit_identity_off_and_active_far_splice(self) -> None:
        """Verify:
        (a) Exact byte-for-byte bit-identity when far pointers == 0 vs n_far == 0 vs s <= 2048.
        (b) Active Far-KV prefix splice on split 0 at s=2100 with n_far=1 (16 far tokens from
            ws_far + 112 recent ring tokens + 8 block tokens) matches FP32 softmax reference!
        """
        rng = random.Random(1904)
        qh = 5
        kh = qh // 4  # 1
        hd = 128

        mem = emu_sm70.GlobalMemory()
        sk_a_va = 0x100000
        sk_b_va = 0x300000
        q_va = 0x500000
        rk_va = 0x600000
        rv_va = 0x800000
        bk_va = 0xA00000
        bv_va = 0xA10000
        fk_va = 0xB00000
        fv_va = 0xB80000
        nfar_va = 0xC00000

        sk_bytes = 0x104000
        mem.map_region(sk_a_va, sk_bytes)
        mem.map_region(sk_b_va, sk_bytes)

        q_blk = [[[_f32(rng.uniform(-0.8, 0.8)) for _ in range(hd)] for _ in range(16)] for _ in range(8)]
        mem.map_region(q_va, struct.pack(f"<{8 * 16 * hd}f", *[x for t in q_blk for h in t for x in h]), readonly=True)

        # Populate cyclic 2048 ring [2048, 4, 128] f16 (fill relevant slots for s=35 and s=2100)
        rk_raw = bytearray(2048 * 4 * hd * 2)
        rv_raw = bytearray(2048 * 4 * hd * 2)
        ring_k = {}
        ring_v = {}
        for slot in list(range(0, 200)) + list(range(2030, 2048)):
            kv = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            vv = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            off = (slot * 4 + kh) * 256
            struct.pack_into("<128H", rk_raw, off, *kv)
            struct.pack_into("<128H", rv_raw, off, *vv)
            ring_k[slot] = [_f16_to_f32(b) for b in kv]
            ring_v[slot] = [_f16_to_f32(b) for b in vv]
        mem.map_region(rk_va, bytes(rk_raw), readonly=True)
        mem.map_region(rv_va, bytes(rv_raw), readonly=True)

        bk_raw = bytearray(8 * 4 * hd * 2)
        bv_raw = bytearray(8 * 4 * hd * 2)
        blk_k, blk_v = [], []
        for j in range(8):
            kv = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            vv = [_f16_bits(rng.uniform(-0.6, 0.6)) for _ in range(hd)]
            off = (j * 4 + kh) * 256
            struct.pack_into("<128H", bk_raw, off, *kv)
            struct.pack_into("<128H", bv_raw, off, *vv)
            blk_k.append([_f16_to_f32(b) for b in kv])
            blk_v.append([_f16_to_f32(b) for b in vv])
        mem.map_region(bk_va, bytes(bk_raw), readonly=True)
        mem.map_region(bv_va, bytes(bv_raw), readonly=True)

        # Distinct large-amplitude Far-KV chunk (16 tokens) so any miss/swap causes huge error
        fk_raw = bytearray(4 * 512 * hd * 2)
        fv_raw = bytearray(4 * 512 * hd * 2)
        far_k, far_v = [], []
        for idx in range(16):
            kv = [_f16_bits(rng.uniform(-1.5, 1.5)) for _ in range(hd)]
            vv = [_f16_bits(3.0 if d == 0 else rng.uniform(-1.0, 1.0)) for d in range(hd)]
            off = (kh * 512 + idx) * 256
            struct.pack_into("<128H", fk_raw, off, *kv)
            struct.pack_into("<128H", fv_raw, off, *vv)
            far_k.append([_f16_to_f32(b) for b in kv])
            far_v.append([_f16_to_f32(b) for b in vv])
        mem.map_region(fk_va, bytes(fk_raw), readonly=True)
        mem.map_region(fv_va, bytes(fv_raw), readonly=True)
        mem.map_region(nfar_va, 16)

        def read_split_out(sk_base, sk):
            out = []
            for i in range(8):
                slot = (qh * 8 + i) * 16 + sk
                o_raw = mem.read_raw(sk_base + slot * 512, 512)
                ml_raw = mem.read_raw(sk_base + 0x100000 + slot * 8, 8)
                out.append((o_raw, ml_raw))
            return out

        # (a1) s = 35 (<= 2048): far pointers == 0 vs non-zero (even if n_far=1!) must be BIT-EXACT
        _gmem_write(mem, nfar_va, struct.pack("<4I", 1, 1, 1, 1))
        cb_off = struct.pack("<QQQQQQQIIQQQ", sk_a_va, q_va, rk_va, rv_va, bk_va, bv_va, 0, 35, 0, 0, 0, 0)
        cb_on = struct.pack("<QQQQQQQIIQQQ", sk_b_va, q_va, rk_va, rv_va, bk_va, bv_va, 0, 35, 0, fk_va, fv_va, nfar_va)
        _run_single_cta(self.kernels, "k_df2_swa_attn_b8_splitk_sm70", (qh, 0, 0), (256, 1, 1), cb_off, mem)
        _run_single_cta(self.kernels, "k_df2_swa_attn_b8_splitk_sm70", (qh, 0, 0), (256, 1, 1), cb_on, mem)
        self.assertEqual(read_split_out(sk_a_va, 0), read_split_out(sk_b_va, 0))

        # (a2) s = 2100 (> 2048) with n_far == 0: far pointers == 0 vs non-zero must be BIT-EXACT
        _gmem_write(mem, nfar_va, struct.pack("<4I", 0, 0, 0, 0))
        cb_off2 = struct.pack("<QQQQQQQIIQQQ", sk_a_va, q_va, rk_va, rv_va, bk_va, bv_va, 0, 2100, 0, 0, 0, 0)
        cb_on2 = struct.pack("<QQQQQQQIIQQQ", sk_b_va, q_va, rk_va, rv_va, bk_va, bv_va, 0, 2100, 0, fk_va, fv_va, nfar_va)
        _run_single_cta(self.kernels, "k_df2_swa_attn_b8_splitk_sm70", (qh, 0, 0), (256, 1, 1), cb_off2, mem)
        _run_single_cta(self.kernels, "k_df2_swa_attn_b8_splitk_sm70", (qh, 0, 0), (256, 1, 1), cb_on2, mem)
        self.assertEqual(read_split_out(sk_a_va, 0), read_split_out(sk_b_va, 0))

        # (b) s = 2100 with n_far = 1 (16 far + 112 ring in split 0 + 8 block): exact softmax match!
        s = 2100
        far_lo = s - 2048  # 52
        _gmem_write(mem, nfar_va, struct.pack("<4I", 0, 1, 0, 0))
        _run_single_cta(self.kernels, "k_df2_swa_attn_b8_splitk_sm70", (qh, 0, 0), (256, 1, 1), cb_on2, mem)
        got_sp = read_split_out(sk_b_va, 0)
        off_sp = read_split_out(sk_a_va, 0)
        self.assertNotEqual(got_sp, off_sp)

        scale = 1.0 / math.sqrt(128.0)
        keys = [far_k[idx] for idx in range(16)] + [ring_k[(far_lo + idx) & 2047] for idx in range(16, 128)] + blk_k
        vals = [far_v[idx] for idx in range(16)] + [ring_v[(far_lo + idx) & 2047] for idx in range(16, 128)] + blk_v
        for i in range(8):
            q = q_blk[i][qh]
            sc = [sum(q[d] * k[d] for d in range(hd)) * scale for k in keys]
            m_ref = max(sc)
            ws = [math.exp(x - m_ref) for x in sc]
            l_ref = sum(ws)
            o_ref = [sum(ws[t] * vals[t][d] for t in range(len(keys))) for d in range(hd)]

            o_raw, ml_raw = got_sp[i]
            o_got = struct.unpack("<128f", o_raw)
            m_got, l_got = struct.unpack("<2f", ml_raw)
            self.assertAlmostEqual(m_got, m_ref, delta=2e-4)
            self.assertAlmostEqual(l_got, l_ref, delta=max(2e-3, l_ref * 2e-4))
            for d in range(hd):
                self.assertAlmostEqual(o_got[d] / l_got, o_ref[d] / l_ref, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
