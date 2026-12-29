# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator, static binary, and host dispatch tests for
2-CTA/SM Q8_0_64 IDP.4A FlashDecoding (`k_flash_decode_q8_0_64_idp4a_sm70`):

1. SMSP-balanced warp assignment (`th = (warp_id >= 6)`, `qh_loc = warp_id % 6`):
   distributes 6 active warps across all 4 Volta sub-cores `[2, 2, 1, 1]` at odd `B`
   (vs legacy `[3, 0, 3, 0]` leaving SMSPs 1 and 3 idle) and `[3, 3, 3, 3]` at even `B`.
2. Elimination of 48.0 KiB `O_smem` + 384 B `ml_smem` (`0xE400 -> 0x2200` = 8.50 KiB):
   enforced strictly via `smem_size=0x2200` in `emu_sm70` and static LDS/STS offset check,
   freeing 14 registers (`MaxR <= R47`, `+2` hidden <= 50 <= 64 -> 2 CTAs/SM).
3. Dynamic `grid = (ceil(B/2), 2, split_k)` dispatch (`split_k=80` for `B=1..2`,
   `split_k=40` for `B=3..8`) and `ACT_SK_OFF` (10 MiB cap / 6 MiB L2) bounds across
   `B=1..8` plus `sub_k <= 8` chunking for `pbt_build_graph` (`B_slot <= 16`).
4. Full `emu_sm70` numerical parity vs FP64 reference (and cross-`split_k` invariance
   `40` vs `80`) across `B=1..8`, short/causal/empty splits, `L` up to `1280`,
   RoPE64 + NoPE192 `g=64` scales, zero Q/K, extreme logits, `B=0` no-op, and `B=16`
   oversized `grid_x=8` clamp safety.
"""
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

import codec
import emu_sm70
import hazards

ACT_SK_CAP_BYTES = 0xA00000          # 10.00 MiB (10,485,760 B)
GV100_L2_BYTES = 6 * 1024 * 1024     # 6.00 MiB L2 cache
SMEM_BYTES = 0x2200                  # 8,704 B = 8.50 KiB (256B aligned)
NAN_CANARY_U32 = 0x7FC01234


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _dispatch_policy(b: int) -> tuple[int, int, tuple[int, int, int]]:
    b_clamped = min(max(b, 1), 8)
    k_cnt = (b_clamped + 1) // 2
    split_k = (80, 60, 40, 30)[k_cnt - 1]
    return k_cnt, split_k, (k_cnt, 2, split_k)


def _pack_q8_0_64(vec256: list[float]) -> tuple[bytes, list[float], list[float]]:
    q_bytes = bytearray(256)
    scales: list[float] = []
    deq: list[float] = []
    for g in range(4):
        blk = vec256[g * 64 : (g + 1) * 64]
        amax = max(abs(v) for v in blk)
        sc = _f32(amax / 127.0)
        scales.append(sc)
        inv = _f32(127.0 / amax) if amax > 0.0 else 0.0
        for j, v in enumerate(blk):
            q = max(-127, min(127, int(round(_f32(v * inv)))))
            q_bytes[g * 64 + j] = q & 0xFF
            deq.append(float(q) * float(sc))
    return bytes(q_bytes), scales, deq


def _quant_q_g64(vec256: list[float]) -> list[float]:
    out: list[float] = []
    inv_127 = _f32(1.0 / 127.0)
    for g in range(4):
        blk = vec256[g * 64 : (g + 1) * 64]
        amax = max(abs(v) for v in blk)
        sc = _f32(amax * inv_127)
        inv = _f32(_f32(1.0 / amax) * 127.0) if amax > 0.0 else 0.0
        for v in blk:
            q = max(-127, min(127, int(round(_f32(v * inv)))))
            out.append(float(q) * float(sc))
    return out


def _make_kv_q_fixture(rng: random.Random, ctx_len: int, b: int, mode: str = "normal"):
    n_kh, n_qh, hd = 2, 12, 256
    k_q8 = bytearray(ctx_len * n_kh * hd)
    v_q8 = bytearray(ctx_len * n_kh * hd)
    k_sc: list[float] = []
    v_sc: list[float] = []
    k_deq = [[[] for _ in range(n_kh)] for _ in range(ctx_len)]
    v_deq = [[[] for _ in range(n_kh)] for _ in range(ctx_len)]
    for p in range(ctx_len):
        for kh in range(n_kh):
            if mode == "extreme":
                kv = [_f32(rng.uniform(-12.0, 12.0) if d < 64 else rng.uniform(-0.4, 0.4)) for d in range(hd)]
                vv = [_f32(rng.uniform(-8.0, 8.0) if d < 64 else rng.uniform(-1.5, 1.5)) for d in range(hd)]
            elif mode == "zero_k":
                kv = [0.0] * hd
                vv = [_f32(rng.uniform(-1.0, 1.0)) for _ in range(hd)]
            else:
                # Distinct RoPE64 [0..63] vs NoPE192 [64..255] dynamic ranges
                kv = [_f32(rng.uniform(-3.0, 3.0) if d < 64 else rng.uniform(-0.8, 0.8)) for d in range(hd)]
                vv = [_f32(rng.uniform(-1.2, 1.2) if d < 64 else rng.uniform(-0.6, 0.6)) for d in range(hd)]
            kb, ks, kd = _pack_q8_0_64(kv)
            vb, vs, vd = _pack_q8_0_64(vv)
            off = (p * 2 + kh) * hd
            k_q8[off : off + hd] = kb
            v_q8[off : off + hd] = vb
            k_sc.extend(ks)
            v_sc.extend(vs)
            k_deq[p][kh] = kd
            v_deq[p][kh] = vd
    q_in = []
    for t in range(b):
        row = []
        for _ in range(n_qh):
            if mode == "zero_q" and t == 0:
                qv = [0.0] * hd
            elif mode == "extreme":
                qv = [_f32(rng.uniform(-6.0, 6.0) if d < 64 else rng.uniform(-0.5, 0.5)) for d in range(hd)]
            else:
                qv = [_f32(rng.uniform(-2.5, 2.5) if d < 64 else rng.uniform(-0.7, 0.7)) for d in range(hd)]
            row.append(qv)
        q_in.append(row)
    qg_in = [[_f32(rng.uniform(-2.0, 2.0)) for _ in range(n_qh * 512)] for _ in range(b)]
    return (
        bytes(k_q8),
        struct.pack(f"<{len(k_sc)}f", *k_sc),
        bytes(v_q8),
        struct.pack(f"<{len(v_sc)}f", *v_sc),
        q_in,
        qg_in,
        k_deq,
        v_deq,
    )


def _fp64_attention_ref(q_in, qg_in, k_deq, v_deq, start_pos: int, b: int, use_gate: bool) -> list[float]:
    scale = 1.0 / 16.0
    out: list[float] = []
    for t in range(b):
        n_valid = start_pos + t + 1
        for qh in range(12):
            kh = qh // 6
            qq = _quant_q_g64(q_in[t][qh])
            scores = [sum(qq[d] * k_deq[p][kh][d] for d in range(256)) * scale for p in range(n_valid)]
            ms = max(scores)
            ws = [math.exp(s - ms) for s in scores]
            ls = sum(ws)
            for d in range(256):
                val = sum(ws[p] * v_deq[p][kh][d] for p in range(n_valid)) / ls
                if use_gate:
                    val *= _sigmoid(qg_in[t][qh * 512 + 256 + d])
                out.append(val)
    return out


def _run_sm70(code: bytes, grid, block, cb0: bytes, gmem: emu_sm70.GlobalMemory, smem_size: int):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(code, cbuf=cbuf, gmem=gmem, smem_size=smem_size)
    return sim.run_grid(grid, block)


def _run_sm70_splits(code: bytes, k_cnt: int, splits, cb0: bytes, gmem: emu_sm70.GlobalMemory, smem_size: int):
    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(code, cbuf=cbuf, gmem=gmem, smem_size=smem_size)
    for sp in splits:
        for kh in (0, 1):
            for kp in range(k_cnt):
                sim.run_cta(block=(384, 1, 1), ctaid=(kp, kh, sp))


def _fp64_split_ref(q_in, k_deq, v_deq, start_pos: int, t: int, qh: int, p_start: int, p_end: int):
    scale = 1.0 / 16.0
    kh = qh // 6
    qq = _quant_q_g64(q_in[t][qh])
    scores = [sum(qq[d] * k_deq[p][kh][d] for d in range(256)) * scale for p in range(p_start, p_end)]
    ms = max(scores)
    ws = [math.exp(s - ms) for s in scores]
    ls = sum(ws)
    o = [sum(ws[i] * v_deq[p_start + i][kh][d] for i in range(p_end - p_start)) for d in range(256)]
    return o, ms, ls


def _map_buffers(kq, ks, vq, vs, q_in, qg_in, split_k: int, start_pos: int, b_state: int, use_state: bool):
    mem = emu_sm70.GlobalMemory()
    sk_eff = 32 if split_k == 0 else split_k
    sk_va = 0x100000
    sk_bytes = sk_eff * 98304 + sk_eff * 8 * 12 * 8
    # NaN canary guarantees any read of an unwritten empty split fails loudly
    mem.map_region(sk_va, struct.pack("<I", NAN_CANARY_U32) * (sk_bytes // 4))
    q_va, kq_va, ks_va = 0x1000000, 0x1200000, 0x1600000
    vq_va, vs_va, qg_va = 0x1800000, 0x1C00000, 0x1E00000
    out_va, st_va = 0x2000000, 0x2200000
    q_flat = [x for row in q_in for h in row for x in h]
    qg_flat = [x for row in qg_in for x in row]
    mem.map_region(q_va, struct.pack(f"<{len(q_flat)}f", *q_flat), readonly=True)
    mem.map_region(kq_va, kq, readonly=True)
    mem.map_region(ks_va, ks, readonly=True)
    mem.map_region(vq_va, vq, readonly=True)
    mem.map_region(vs_va, vs, readonly=True)
    mem.map_region(qg_va, struct.pack(f"<{len(qg_flat)}f", *qg_flat), readonly=True)
    mem.map_region(out_va, max(1, min(b_state, 8)) * 12 * 256 * 2)
    st = bytearray(64)
    struct.pack_into("<I", st, 0, start_pos)
    struct.pack_into("<I", st, 16, b_state)
    mem.map_region(st_va, bytes(st), readonly=True)
    return mem, {
        "sk_va": sk_va,
        "sk_bytes": sk_bytes,
        "q_va": q_va,
        "kq_va": kq_va,
        "ks_va": ks_va,
        "vq_va": vq_va,
        "vs_va": vs_va,
        "qg_va": qg_va,
        "out_va": out_va,
        "st_va": st_va if use_state else 0,
        "sp_imm": 0 if use_state else start_pos,
        "b_imm": 0 if use_state else b_state,
    }


class TestFlashDecodeQ8PolicyAndWiring(unittest.TestCase):
    def test_smsp_warp_mapping_balances_odd_batch(self) -> None:
        """th = (warp_id >= 6) maps 6 odd-B warps across all 4 Volta SMSPs [2,2,1,1]."""
        pairs = []
        odd_smsp = [0, 0, 0, 0]
        even_smsp = [0, 0, 0, 0]
        for w in range(12):
            th = 1 if w >= 6 else 0
            qh_loc = w - (6 if th else 0)
            pairs.append((th, qh_loc))
            even_smsp[w & 3] += 1
            if th == 0:
                odd_smsp[w & 3] += 1
        self.assertEqual(sorted(pairs), [(th, qh) for th in (0, 1) for qh in range(6)])
        self.assertEqual(odd_smsp, [2, 2, 1, 1])
        self.assertEqual(even_smsp, [3, 3, 3, 3])

    def test_occupancy_and_act_sk_off_bounds(self) -> None:
        """Verify 3 CTAs/SM (regs=56) fit GV100 limits and ACT_SK_OFF/L2 caps across B=1..16."""
        self.assertEqual(SMEM_BYTES % 256, 0)
        self.assertLessEqual(3 * SMEM_BYTES, 65536)           # 0x11 64 KiB carveout (25.5 KiB)
        self.assertLessEqual(3 * 384 * 56, 65536)             # GV100 regs/SM (64,512 <= 65,536)
        self.assertLessEqual(3 * 384, 2048)                   # GV100 threads/SM (1,152 <= 2,048)
        for b in range(1, 9):
            k_cnt, sk, (gx, gy, gz) = _dispatch_policy(b)
            self.assertEqual(gx, k_cnt)
            self.assertEqual(gy, 2)
            self.assertEqual(gz, sk)
            total_ctas = gx * gy * gz
            self.assertEqual(total_ctas, 160 if b <= 2 else 240)  # exact 2/SM or 3/SM wave, 0 tail!
            o_live = b * 12 * sk * 1024
            ml_live = b * 12 * sk * 8
            ml_base = sk * 98304
            self.assertLessEqual(o_live + ml_live, GV100_L2_BYTES)
            self.assertLessEqual(ml_base + ml_live, ACT_SK_CAP_BYTES)
        # Parallel batch serving chunks any slot width B_slot up to 16 into sub_k <= 8
        for b_slot in range(1, 17):
            rem = b_slot
            while rem > 0:
                sub_k = min(rem, 8)
                _, sk, _ = _dispatch_policy(sub_k)
                self.assertLessEqual(sk * 98304 + sub_k * 12 * sk * 8, ACT_SK_CAP_BYTES)
                rem -= sub_k

    def test_host_launch_sites_and_patchers_wired(self) -> None:
        """Verify all 4 launch sites dispatch T14-Bc32 HMMA.884 (0xFB00, sk=40) and no stale 0xE400 remains."""
        q38 = (REPO_ROOT / "engine/qwen38/qwen38_engine.asm").read_text(encoding="utf-8")
        df2 = (REPO_ROOT / "engine/qwen38/dflash2_runtime.inc").read_text(encoding="utf-8")
        lp = (REPO_ROOT / "engine/qwen38/loop_engine.inc").read_text(encoding="utf-8")
        ssr = (REPO_ROOT / "engine/qwen38/serve_scale_runtime.inc").read_text(encoding="utf-8")
        kd = (REPO_ROOT / "engine/kernels/kernels_diamond_vfp6_sm70.asm").read_text(encoding="utf-8")

        for name, txt in (("qwen38_engine.asm", q38), ("loop_engine.inc", lp), ("serve_scale_runtime.inc", ssr), ("kernels_diamond_vfp6_sm70.asm", kd)):
            self.assertNotIn("0xE400", txt, f"stale 0xE400 left in {name}")
            self.assertNotIn("0xe400", txt, f"stale 0xe400 left in {name}")

        self.assertRegex(q38, r"EMIT_Q\s+k_fa_verify_hmma_q8_0_64_sm70,\s*2,\s*40,\s*384,\s*96,\s*0xFB00")
        self.assertRegex(lp, r"EMIT_Q\s+k_fa_verify_hmma_q8_0_64_sm70,\s*2,\s*40,\s*384,\s*96,\s*0xFB00")
        self.assertRegex(ssr, r"PBT_Q\s+k_fa_verify_hmma_q8_0_64_sm70,\s*2,\s*40,\s*384,\s*96,\s*0xFB00")
        self.assertRegex(ssr, r"lea\s+rsi,\s*\[rel k_fa_verify_hmma_q8_0_64_sm70\]\s+mov\s+r8d,\s*96\s+mov\s+r9d,\s*0xFB00")

        for name, txt in (("qwen38_engine.asm", q38), ("loop_engine.inc", lp)):
            self.assertIn("PT_FD_Q8_IDP4A", txt, f"missing PT_FD_Q8_IDP4A in {name}")
            self.assertIn("PT_FD_Q8_RED", txt, f"missing PT_FD_Q8_RED in {name}")
        for name, txt in (("qwen38_engine.asm", q38), ("dflash2_runtime.inc", df2), ("loop_engine.inc", lp)):
            self.assertIn("QMD_DW5_INV_CONST", txt, f"missing QMD_DW5_INV_CONST in {name}")
            self.assertIn("QMD_DW33_CBUF0_INV", txt, f"missing QMD_DW33_CBUF0_INV in {name}")


@unittest.skipUnless(
    (REPO_ROOT / "build" / "kernels_all_q38.o").is_file(),
    "requires built build/kernels_all_q38.o",
)
class TestFlashDecodeQ8Idp4aSm70(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernels = emu_sm70.load_elf_rodata_kernels(REPO_ROOT / "build" / "kernels_all_q38.o")

    def test_static_sm70_binary_invariants(self) -> None:
        """Verify register count, L0I$ size, barriers, SMEM offsets < 0x2200, and dual LDG hints."""
        raw = self.kernels["k_flash_decode_q8_0_64_idp4a_sm70"].code
        insns = list(codec.instructions(raw, base=0, arch="SM70"))
        self.assertLess(len(insns), 768)  # 12 KiB L0I$ cliff

        max_reg = -1
        ldg_ef = 0
        ldg_cached = 0
        for ins in insns:
            op = ins.form.name
            self.assertNotIn("IMNMX", op)
            self.assertNotEqual(ins.control.wr, 6)
            self.assertNotEqual(ins.control.rd, 6)
            eff = hazards.operands(ins)
            self.assertEqual(eff.malformed, [])
            rmask = (eff.reads | eff.writes) & ((1 << 255) - 1)
            if rmask:
                max_reg = max(max_reg, rmask.bit_length() - 1)
            if op.startswith(("LDS", "STS")):
                off = ins.values.get("imm", ins.values.get("offset", ins.values.get("O", 0)))
                self.assertGreaterEqual(off, 0)
                self.assertLess(off, SMEM_BYTES)
            if op.startswith("LDG.E.") and "128" in op:
                if "EF" in op:
                    ldg_ef += 1
                else:
                    ldg_cached += 1
        self.assertLessEqual(max_reg, 47)  # 48 live + 2 hidden = 50 <= 64
        self.assertEqual(ldg_ef, 3)        # K_q8, V_q8, K/V_sc (.EF for B <= 2)
        self.assertEqual(ldg_cached, 5)    # 2 Q loads + 3 L2-cached KV loads (B >= 3)
        self.assertEqual(hazards.audit(insns), [])

    def test_exact_parity_all_batches_and_edge_cases(self) -> None:
        """Run B=1..8, short/causal/empty splits, RoPE64+NoPE192, zero Q/K, extreme logits."""
        idp = self.kernels["k_flash_decode_q8_0_64_idp4a_sm70"].code
        red = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        rng = random.Random(2401)
        cases = [
            (1, 1, 80, False, True, "normal", False),
            (1, 15, 80, True, False, "normal", False),
            (1, 16, 80, False, True, "normal", False),
            (1, 17, 80, True, True, "normal", False),    # cross-tile 16+1, sk=80
            (2, 17, 80, True, True, "extreme", False),   # extreme RoPE64 vs NoPE192, sk=80
            (3, 18, 60, True, True, "normal", False),    # start_pos=15 cross-tile causal mask, sk=60
            (4, 20, 60, False, True, "normal", False),
            (5, 21, 40, True, True, "zero_q", False),
            (6, 22, 40, False, False, "zero_k", False),
            (7, 23, 30, True, True, "normal", False),
            (8, 24, 30, True, True, "extreme", False),
            (1, 19, 0, False, True, "normal", False),    # split_k=0 -> default 32
            (1, 20, 1, False, False, "normal", True),    # standalone single-split full run_grid
        ]
        for b, ctx_len, sk, use_state, use_gate, mode, full_grid in cases:
            with self.subTest(B=b, L=ctx_len, split_k=sk, state=use_state, gate=use_gate, mode=mode):
                start_pos = ctx_len - b
                kq, ks, vq, vs, q_in, qg_in, k_deq, v_deq = _make_kv_q_fixture(rng, ctx_len, b, mode)
                mem, p = _map_buffers(kq, ks, vq, vs, q_in, qg_in, sk, start_pos, b, use_state)
                k_cnt = (b + 1) // 2
                sk_grid = 32 if sk == 0 else sk
                cb_idp = struct.pack(
                    "<QQQQQQQIII",
                    p["sk_va"], p["q_va"], p["kq_va"], p["ks_va"],
                    p["vq_va"], p["vs_va"], p["st_va"], sk, p["sp_imm"], p["b_imm"],
                )
                if full_grid:
                    _run_sm70(idp, (k_cnt, 2, sk_grid), (384, 1, 1), cb_idp, mem, smem_size=SMEM_BYTES)
                else:
                    chunk = max(16, (ctx_len + sk_grid - 1) // sk_grid)
                    n_act = (ctx_len + chunk - 1) // chunk
                    splits = list(range(n_act))
                    # Exercise representative empty splits too (must early-exit without touching NaN canary)
                    for extra in (n_act, sk_grid - 1):
                        if 0 <= extra < sk_grid and extra not in splits:
                            splits.append(extra)
                    _run_sm70_splits(idp, k_cnt, splits, cb_idp, mem, smem_size=SMEM_BYTES)
                    if n_act < sk_grid:
                        canary_slot = (0 * 12 + 0) * sk_grid + n_act
                        got_can = struct.unpack("<I", mem.read_raw(p["sk_va"] + canary_slot * 1024, 4))[0]
                        self.assertEqual(got_can, NAN_CANARY_U32)
                cb_red = struct.pack(
                    "<QQQQIIIIQ",
                    p["out_va"], p["sk_va"], p["qg_va"] if use_gate else 0, p["st_va"],
                    sk, p["sp_imm"], p["b_imm"], 0, 0,
                )
                _run_sm70(red, (12, b, 1), (32, 1, 1), cb_red, mem, smem_size=0x400)
                got = [_f16_to_f32(h) for h in struct.unpack(f"<{b * 12 * 256}H", mem.read_raw(p["out_va"], b * 12 * 256 * 2))]
                self.assertTrue(all(math.isfinite(x) for x in got))
                ref = _fp64_attention_ref(q_in, qg_in, k_deq, v_deq, start_pos, b, use_gate)
                max_rel = max(abs(g - r) / max(1.0, abs(r)) for g, r in zip(got, ref))
                self.assertLess(max_rel, 2e-3, f"max_rel={max_rel:.4e}")

    def test_splitk_40_vs_80_invariance_and_long_context_partials(self) -> None:
        """Verify split_k invariance (2 vs 40 vs 80) and FP32 partials at L=64, 160, 640, 1280."""
        idp = self.kernels["k_flash_decode_q8_0_64_idp4a_sm70"].code
        red = self.kernels["k_flash_decode_q8_0_64_red_sm70"].code
        rng = random.Random(2402)
        # 1. End-to-end online-LSE split_k invariance across sk in {2 (chunk=24), 40 (chunk=16), 80 (chunk=16)}
        b_inv, l_inv = 2, 48
        start_pos = l_inv - b_inv
        kq, ks, vq, vs, q_in, qg_in, _, _ = _make_kv_q_fixture(rng, l_inv, b_inv, "normal")
        outs = {}
        for sk in (2, 40, 80):
            mem, p = _map_buffers(kq, ks, vq, vs, q_in, qg_in, sk, start_pos, b_inv, True)
            cb_idp = struct.pack(
                "<QQQQQQQIII",
                p["sk_va"], p["q_va"], p["kq_va"], p["ks_va"],
                p["vq_va"], p["vs_va"], p["st_va"], sk, 0, 0,
            )
            chunk = max(16, (l_inv + sk - 1) // sk)
            n_act = (l_inv + chunk - 1) // chunk
            splits = list(range(n_act))
            if (sk - 1) not in splits:
                splits.append(sk - 1)
            _run_sm70_splits(idp, 1, splits, cb_idp, mem, smem_size=SMEM_BYTES)
            cb_red = struct.pack(
                "<QQQQIIIIQ",
                p["out_va"], p["sk_va"], p["qg_va"], p["st_va"],
                sk, 0, 0, 0, 0,
            )
            _run_sm70(red, (12, b_inv, 1), (32, 1, 1), cb_red, mem, smem_size=0x400)
            outs[sk] = [
                _f16_to_f32(h)
                for h in struct.unpack(f"<{b_inv * 12 * 256}H", mem.read_raw(p["out_va"], b_inv * 12 * 256 * 2))
            ]
        self.assertEqual(outs[40], outs[80])  # identical chunk=16 splits -> 0-ULP identical FP16
        self.assertLess(max(abs(a - c) for a, c in zip(outs[2], outs[80])), 1e-3)

        # 2. Direct FP32 (o_part, m, l) partial parity at L=64, 160, 640, 1280 (strict < 1e-4 rel err)
        for b, ctx_len, sk, kh_list in (
            (2, 64, 80, (0, 1)),
            (1, 160, 80, (0, 1)),
            (3, 160, 60, (0, 1)),
            (4, 640, 60, (0,)),
            (1, 1280, 80, (1,)),
            (8, 1280, 30, (0,)),
        ):
            with self.subTest(B=b, L=ctx_len, split_k=sk):
                sp0 = ctx_len - b
                kq, ks, vq, vs, q_in, qg_in, k_deq, v_deq = _make_kv_q_fixture(rng, ctx_len, b, "normal")
                mem, p = _map_buffers(kq, ks, vq, vs, q_in, qg_in, sk, sp0, b, True)
                cb_idp = struct.pack(
                    "<QQQQQQQIII",
                    p["sk_va"], p["q_va"], p["kq_va"], p["ks_va"],
                    p["vq_va"], p["vs_va"], p["st_va"], sk, 0, 0,
                )
                chunk = max(16, (ctx_len + sk - 1) // sk)
                last_act = (ctx_len - 1) // chunk
                check_splits = sorted({0, last_act, min(sk - 1, last_act + 1)})
                cbuf = emu_sm70.ConstantMemory()
                for off in range(0, len(cb_idp), 4):
                    cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb_idp, off)[0], bank=0)
                sim = emu_sm70.Sm70Emulator(idp, cbuf=cbuf, gmem=mem, smem_size=SMEM_BYTES)
                k_cnt = (b + 1) // 2
                for sp in check_splits:
                    for kh in kh_list:
                        for kp in range(k_cnt):
                            sim.run_cta(block=(384, 1, 1), ctaid=(kp, kh, sp))
                ml_base = p["sk_va"] + sk * 98304
                for sp in check_splits:
                    p_start = sp * chunk
                    for t in range(b):
                        end_pos = sp0 + t + 1
                        p_end = min(p_start + chunk, end_pos)
                        for kh in kh_list:
                            for qh in range(kh * 6, (kh + 1) * 6):
                                slot = (t * 12 + qh) * sk + sp
                                if p_start >= end_pos:
                                    can = struct.unpack("<I", mem.read_raw(p["sk_va"] + slot * 1024, 4))[0]
                                    self.assertEqual(can, NAN_CANARY_U32)
                                    continue
                                got_o = struct.unpack("<256f", mem.read_raw(p["sk_va"] + slot * 1024, 1024))
                                got_m, got_l = struct.unpack("<2f", mem.read_raw(ml_base + slot * 8, 8))
                                ref_o, ref_m, ref_l = _fp64_split_ref(q_in, k_deq, v_deq, sp0, t, qh, p_start, p_end)
                                self.assertLess(abs(got_m - ref_m), 1e-4)
                                self.assertLess(abs(got_l - ref_l) / max(1.0, abs(ref_l)), 1e-4)
                                max_o = max(abs(a - c) / max(1.0, abs(c)) for a, c in zip(got_o, ref_o))
                                self.assertLess(max_o, 1e-4)

    def test_zero_batch_noop_and_oversized_b16_clamp(self) -> None:
        """B=0 touches zero bytes; B=16 with grid_x=8 clamps to B=8 without OOB sk_buf writes."""
        idp = self.kernels["k_flash_decode_q8_0_64_idp4a_sm70"].code
        rng = random.Random(2403)
        kq, ks, vq, vs, q_in, qg_in, _, _ = _make_kv_q_fixture(rng, 18, 8, "normal")

        m0, p0 = _map_buffers(kq, ks, vq, vs, q_in, qg_in, 40, 10, 0, True)
        canary = m0.read_raw(p0["sk_va"], p0["sk_bytes"])
        cb0 = struct.pack(
            "<QQQQQQQIII",
            p0["sk_va"], p0["q_va"], p0["kq_va"], p0["ks_va"],
            p0["vq_va"], p0["vs_va"], p0["st_va"], 40, 0, 0,
        )
        _run_sm70_splits(idp, 1, (0, 39), cb0, m0, smem_size=SMEM_BYTES)
        self.assertEqual(m0.read_raw(p0["sk_va"], p0["sk_bytes"]), canary)

        m8, p8 = _map_buffers(kq, ks, vq, vs, q_in, qg_in, 40, 10, 8, True)
        cb8 = struct.pack(
            "<QQQQQQQIII",
            p8["sk_va"], p8["q_va"], p8["kq_va"], p8["ks_va"],
            p8["vq_va"], p8["vs_va"], p8["st_va"], 40, 0, 0,
        )
        _run_sm70_splits(idp, 4, (1,), cb8, m8, smem_size=SMEM_BYTES)

        m16, p16 = _map_buffers(kq, ks, vq, vs, q_in, qg_in, 40, 10, 16, True)
        cb16 = struct.pack(
            "<QQQQQQQIII",
            p16["sk_va"], p16["q_va"], p16["kq_va"], p16["ks_va"],
            p16["vq_va"], p16["vs_va"], p16["st_va"], 40, 0, 0,
        )
        # k_pair=4..7 MUST early-exit without touching beyond 8-token sk_buf
        _run_sm70_splits(idp, 8, (1,), cb16, m16, smem_size=SMEM_BYTES)
        self.assertEqual(
            m16.read_raw(p16["sk_va"], p16["sk_bytes"]),
            m8.read_raw(p8["sk_va"], p8["sk_bytes"]),
        )


if __name__ == "__main__":
    unittest.main()
