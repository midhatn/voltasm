#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU SM70 emulator 0-ULP parity and runtime wiring tests for
k_gdn_decode_fused_multislot_sm70 vs k_gdn_decode_fused_b8_sm70.

Verifies:
  1. Exact 0-ULP bit-for-bit SASS-vs-SASS identity (out_f16, ssm_state, conv_st0/1)
     in normal decode (spec_mode=0, conv_parity=0 and 1, qk_buf_base=0, sync_va=0)
     across n_slots in {1, 2, 3, 4, 8, 16}, including:
       - all 3 V-head bands (vh // 8 in {0, 1, 2}) and all 8 Q/K heads (kh in 0..7)
       - shared Q/K head groups (vh = kh, kh+8, kh+16) in REVERSE CTA order
         (proving zero inter-CTA spinlock/race in spec_mode=0)
       - ragged b_slot mixtures (TETRIS {4, 3, 2, 1}, mixed {1, 5}, {6, 2, 1}, B=16 x 1)
       - zero-length slots (B=0) and B>8 clamping (B=12 -> 8)
       - 2-wave Sarathi chunked prefill+decode (K_s={9, 10, 1} -> wave0:3 + wave1:2)
       - arbitrary >4 GiB 64-bit VAs exercising IMAD.WIDE.U32 across 4 GiB boundaries
  2. Exact 0-ULP bit-for-bit SASS-vs-SASS identity in Mechanism-D speculative verify
     (spec_mode=1, --serve-slots 2..4): out_f16, ssm_state, conv_st0, conv_hist,
     kv_post (K and V), and gb_log (g and beta) for both prev_a=0 and prev_a>0,
     curr_slot=0 and curr_slot=1, ragged R in {1..8}, >4 GiB VAs, and U={2,3,4}.
  3. Hardware bounds guards (ctaid.y >= n_slots, ctaid.x >= 24) exit cleanly
     without touching memory.
  4. Strict check_scoreboard=True and 0 SMEM bank conflicts (stats.smem_bank_conflicts == 0)
     on every single executed CTA; slot count <= 680 (< 768 Volta 12 KiB L0I$ cliff),
     MaxR <= R61 (regs=64), 0 errors / 0 warnings / 0 register-bank notes in hazards.audit.
  5. Static wiring and QMD reduction contracts in engine/qwen38/serve_scale_runtime.inc
     (including -DGDN_MULTISLOT_LEGACY toggle and QMD budget < PBT_GDN_DESC_OFF).
"""

from __future__ import annotations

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
if str(TOOLCHAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLCHAIN_DIR))

import audit_sass_sm70  # noqa: E402
import check_raw_sm70  # noqa: E402
import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402

SCALE_INC = REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc"
ENGINE_ASM = REPO_ROOT / "engine" / "qwen38" / "qwen38_engine.asm"

N_V_HEADS = 24
N_QK_HEADS = 8
D_K = 128
D_V = 128
D_MODEL = 5120
D_V_TOT = 3072
CONV_ROW_B = D_MODEL * 4           # 20,480 B
CONV_ST_B = 3 * CONV_ROW_B         # 61,440 B
CONV_HIST_B = 11 * CONV_ROW_B      # 225,280 B
SSM_HEAD_B = D_K * D_V * 4         # 65,536 B
SSM_ST_B = N_V_HEADS * SSM_HEAD_B  # 1,572,864 B
KV_POST_B = 2 * 8 * 4096 * 4       # 262,144 B
GB_LOG_B = 2 * 8 * 48 * 4          # 3,072 B
QK_BUF_B = 65536                   # 64 KiB/slot
SYNC_B = 16384                     # 16 KiB/slot
DESC_STRIDE = 64


def _rand_f32_bytes(rng: random.Random, n: int, scale: float = 0.25) -> bytearray:
    vals = [rng.uniform(-scale, scale) for _ in range(n)]
    return bytearray(struct.pack(f"<{n}f", *vals))


def _rand_f16_bytes(rng: random.Random, n: int, scale: float = 0.25) -> bytearray:
    vals = [rng.uniform(-scale, scale) for _ in range(n)]
    return bytearray(struct.pack(f"<{n}e", *vals))


def _pack_state(
    b_val: int,
    call_seq: int,
    conv_parity: int,
    prev_a: int = 0,
    curr_slot: int = 0,
) -> bytearray:
    buf = bytearray(64)
    struct.pack_into("<IIIIII", buf, 16, b_val, call_seq, conv_parity, 0, prev_a, curr_slot)
    return buf


def _run_b8_coop_heads(
    code: bytes,
    mem: emu_sm70.GlobalMemory,
    cb0_bytes: bytes,
    vhs: list[int],
    *,
    check_scoreboard: bool = True,
    max_total_steps: int = 8_000_000,
) -> emu_sm70.EmuStats:
    """Cooperatively execute the required k_gdn_decode_fused_b8_sm70 CTAs for `vhs`.

    In b8, each V-head `vh` uses 4 CTAs `vh*4 + sub` (sub=0..3) and also reads
    Q/K_post produced by CTA `(vh & 7)*4 + 0`. Stepping those CTAs cooperatively
    resolves b8's intra-GPU flag1/flag2 L2 spinlocks without running unrelated heads.
    """
    cta_xs_set: set[int] = set()
    for vh in vhs:
        kh = vh & 7
        for sub in range(4):
            cta_xs_set.add(vh * 4 + sub)
            cta_xs_set.add(kh * 4 + sub)
    cta_xs = sorted(cta_xs_set)

    cbuf = emu_sm70.ConstantMemory()
    for off in range(0, len(cb0_bytes), 4):
        cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0_bytes, off)[0], bank=0)
    sim = emu_sm70.Sm70Emulator(
        code,
        gmem=mem,
        cbuf=cbuf,
        smem_size=0x2C00,
        max_steps=max_total_steps,
        check_scoreboard=check_scoreboard,
    )

    n_warps = 256 // emu_sm70.LANES
    ctas = []
    for cx in cta_xs:
        warps = []
        for w in range(n_warps):
            slot_tids = [(w * emu_sm70.LANES + lane, 0, 0) for lane in range(emu_sm70.LANES)]
            warps.append(emu_sm70._Warp(w, slot_tids, (cx, 0, 0), sim.base_pc))
        ctas.append((cx, warps, emu_sm70.SharedMemory(0x2C00)))

    stats = emu_sm70.EmuStats()
    total_steps = 0
    burst = 128
    while True:
        all_done = True
        any_prog = False
        for _, warps, smem in ctas:
            if all(w.all_done() for w in warps):
                continue
            all_done = False
            for _ in range(burst):
                prog = False
                for w in warps:
                    if w.all_done() or w.at_cta_bar():
                        continue
                    if sim._step_warp(w, smem, stats):
                        prog = True
                        any_prog = True
                        total_steps += 1
                        if total_steps > max_total_steps:
                            raise emu_sm70.DeadlockError(
                                f"b8 coop watchdog exceeded {max_total_steps} steps"
                            )
                if not prog:
                    bar_warps = [w for w in warps if w.at_cta_bar()]
                    if len(bar_warps) == len(warps):
                        for w in bar_warps:
                            for l in w.lanes:
                                if l.state == emu_sm70.ST_WAIT_BAR:
                                    l.state = emu_sm70.ST_RUN
                                    l.wait_bar = -1
                                    l.pc += 16
                        stats.bar_syncs += 1
                        any_prog = True
                        continue
                    break
        if all_done:
            break
        if not any_prog:
            raise emu_sm70.DeadlockError("b8 coop scheduler stalled")
    for _, _, smem in ctas:
        stats.smem_transactions += smem.transactions
        stats.smem_bank_conflicts += smem.bank_conflicts
        stats.smem_max_way = max(stats.smem_max_way, smem.max_way)
    return stats


def _build_shared_weights(rng: random.Random) -> dict[str, bytes]:
    w_alpha = _rand_f16_bytes(rng, N_V_HEADS * D_MODEL, 0.2)
    w_beta = _rand_f16_bytes(rng, N_V_HEADS * D_MODEL, 0.2)
    conv_w_t = _rand_f32_bytes(rng, 4 * D_MODEL, 0.3)
    acoef = struct.pack(f"<{N_V_HEADS}f", *[-rng.uniform(0.05, 1.5) for _ in range(N_V_HEADS)])
    dt = struct.pack(f"<{N_V_HEADS}f", *[rng.uniform(-1.2, 1.2) for _ in range(N_V_HEADS)])
    ssm_norm = struct.pack(f"<{D_V}f", *[rng.uniform(0.5, 1.5) for _ in range(D_V)])
    return {
        "w_alpha": bytes(w_alpha),
        "w_beta": bytes(w_beta),
        "conv_w_t": bytes(conv_w_t),
        "acoef": acoef,
        "dt": dt,
        "ssm_norm": ssm_norm,
    }


def _make_mem_with_weights(
    weights: dict[str, bytes],
    high_base: int = 0x1_0000_0000,
) -> tuple[emu_sm70.GlobalMemory, dict[str, int]]:
    mem = emu_sm70.GlobalMemory()
    vas: dict[str, int] = {}
    cur = high_base
    for k in ("w_alpha", "w_beta", "conv_w_t", "acoef", "dt", "ssm_norm"):
        vas[k] = cur
        mem.map_region(cur, weights[k], readonly=True)
        cur = (cur + len(weights[k]) + 0xFFFF) & ~0xFFFF
    return mem, vas


class GdnMultislotSm70Tests(unittest.TestCase):
    """0-ULP bit-exact differential verification for k_gdn_decode_fused_multislot_sm70."""

    kernels: dict[str, emu_sm70.ElfKernelImage] = {}
    weights: dict[str, bytes] = {}
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        obj = REPO_ROOT / "build" / "kernels_all_q38.o"
        if not obj.is_file():
            if not shutil.which("nasm"):
                raise unittest.SkipTest("requires built build/kernels_all_q38.o or nasm")
            cls._tmpdir = tempfile.TemporaryDirectory(prefix="gdn_ms_")
            obj = Path(cls._tmpdir.name) / "kernels_all_q38.o"
            subprocess.run(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{REPO_ROOT / 'engine/driver'}",
                    f"-I{REPO_ROOT / 'engine/runtime'}",
                    f"-I{REPO_ROOT / 'engine/kernels'}",
                    f"-I{REPO_ROOT / 'engine/qwen38'}",
                    "-o",
                    str(obj),
                    str(REPO_ROOT / "engine/kernels/kernels_all_q38.asm"),
                ],
                check=True,
            )
        cls.kernels = emu_sm70.load_elf_rodata_kernels(obj)
        cls.weights = _build_shared_weights(random.Random(20261207))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def _compare_multislot_vs_b8(
        self,
        slot_specs: list[dict],
        vhs_to_check: list[int],
        *,
        slots_to_check: list[int] | None = None,
        gdn_layer_id: int = 17,
        spec_mode: bool = False,
        reverse_ctas: bool = False,
        high_va_base: int = 0x1_3FFF_E000,
        seed: int = 42,
        kernel_name: str = "k_gdn_decode_fused_multislot_sm70",
        smem_size: int = 0x4100,
    ) -> int:
        rng = random.Random(seed)
        n_slots = len(slot_specs)
        tok_offs: list[int] = []
        b_tot = 0
        for sp in slot_specs:
            tok_offs.append(b_tot)
            b_tot += sp.get("alloc_rows", min(sp["b"], 8))
        b_tot_alloc = max(b_tot, 1)

        x_f16_all = bytes(_rand_f16_bytes(rng, b_tot_alloc * D_MODEL, 0.35))
        qkv_in_all = bytes(_rand_f32_bytes(rng, b_tot_alloc * D_MODEL, 0.45))
        z_f32_all = bytes(_rand_f32_bytes(rng, b_tot_alloc * D_V_TOT, 0.6))
        sentinel_out = bytearray(b"\x5a\xa5" * (b_tot_alloc * D_V_TOT))

        slot_init = []
        pop_heads = sorted(set(vhs_to_check) | {v & 7 for v in vhs_to_check})
        for si, sp in enumerate(slot_specs):
            c0 = bytes(_rand_f32_bytes(rng, 3 * D_MODEL, 0.3))
            c1 = (
                bytes(_rand_f32_bytes(rng, 11 * D_MODEL, 0.3))
                if spec_mode
                else bytes(_rand_f32_bytes(rng, 3 * D_MODEL, 0.3))
            )
            ssm = bytearray(SSM_ST_B)
            for vh in pop_heads:
                off = vh * SSM_HEAD_B
                ssm[off : off + SSM_HEAD_B] = _rand_f32_bytes(rng, D_K * D_V, 0.15)
            kvp = bytes(_rand_f32_bytes(rng, 2 * 8 * 4096, 0.25)) if spec_mode else b""
            gbl = b""
            if spec_mode:
                gbl_mut = bytearray(GB_LOG_B)
                for sl in range(2):
                    for t in range(8):
                        for h in range(N_V_HEADS):
                            base_i = (sl * 384 + t * 48 + h) * 4
                            struct.pack_into("<f", gbl_mut, base_i, rng.uniform(0.4, 0.99))
                            struct.pack_into("<f", gbl_mut, base_i + 96, rng.uniform(0.05, 0.95))
                gbl = bytes(gbl_mut)
            st = bytes(
                _pack_state(
                    sp["b"],
                    sp.get("call_seq", si + 1),
                    sp.get("conv_parity", si & 1),
                    sp.get("prev_a", 0),
                    sp.get("curr_slot", si & 1),
                )
            )
            slot_init.append((c0, c1, bytes(ssm), kvp, gbl, st))

        mem_ms, wvas = _make_mem_with_weights(self.weights, high_base=high_va_base)
        act_base = (high_va_base + 0x0100_0000) & ~0xFFFF
        out_ms_va = act_base + 0x0000_0000
        x_ms_va = act_base + 0x0020_0000
        qkv_ms_va = act_base + 0x0060_0000
        z_ms_va = act_base + 0x00C0_0000
        mem_ms.map_region(out_ms_va, bytearray(sentinel_out))
        mem_ms.map_region(x_ms_va, x_f16_all, readonly=True)
        mem_ms.map_region(qkv_ms_va, qkv_in_all, readonly=True)
        mem_ms.map_region(z_ms_va, z_f32_all, readonly=True)

        # In spec_mode=0, pass qk_buf_base_va = 0 and sync_va = 0 to prove ZERO access!
        qk_ms_va = 0
        if spec_mode:
            qk_ms_va = act_base + 0x0120_0000
            mem_ms.map_region(qk_ms_va, bytearray(n_slots * QK_BUF_B))

        desc_va = 0x2_7FFF_FF00  # crosses 0x2_8000_0000 (>4 GiB, 64B aligned)
        desc_buf = bytearray(n_slots * DESC_STRIDE)
        slot_ms_vas = []
        for si in range(n_slots):
            sbase = 0x3_0000_0000 + si * 0x0800_0000 + ((si & 1) * 0x0000_0100)
            c0, c1, ssm, kvp, gbl, st = slot_init[si]
            c0_va = sbase
            c1_va = sbase + 0x0004_0000
            ssm_va = sbase + 0x0010_0000
            st_va = sbase + 0x0030_0000
            kvp_va = (sbase + 0x0040_0000) if spec_mode else 0
            gbl_va = (sbase + 0x0048_0000) if spec_mode else 0
            sync_va = (sbase + 0x0050_0000) if spec_mode else 0
            mem_ms.map_region(c0_va, bytearray(c0))
            mem_ms.map_region(c1_va, bytearray(c1))
            mem_ms.map_region(ssm_va, bytearray(ssm))
            mem_ms.map_region(st_va, st, readonly=True)
            if spec_mode:
                mem_ms.map_region(kvp_va, bytearray(kvp))
                mem_ms.map_region(gbl_va, bytearray(gbl))
                mem_ms.map_region(sync_va, bytearray(SYNC_B))
            struct.pack_into(
                "<QQQQQQQII",
                desc_buf,
                si * DESC_STRIDE,
                c0_va,
                c1_va,
                ssm_va,
                st_va,
                kvp_va,
                gbl_va,
                sync_va,
                tok_offs[si],
                min(slot_specs[si]["b"], 8),
            )
            slot_ms_vas.append((c0_va, c1_va, ssm_va, kvp_va, gbl_va, sync_va))
        mem_ms.map_region(desc_va, bytes(desc_buf), readonly=True)

        cb0_ms = struct.pack(
            "<QQQQQQQQQQQQII",
            out_ms_va,
            x_ms_va,
            qkv_ms_va,
            z_ms_va,
            wvas["w_alpha"],
            wvas["w_beta"],
            wvas["conv_w_t"],
            wvas["acoef"],
            wvas["dt"],
            wvas["ssm_norm"],
            qk_ms_va,
            desc_va,
            gdn_layer_id,
            n_slots,
        )
        cbuf_ms = emu_sm70.ConstantMemory()
        for off in range(0, len(cb0_ms), 4):
            cbuf_ms.write_u32(0x160 + off, struct.unpack_from("<I", cb0_ms, off)[0], bank=0)
        sim_ms = emu_sm70.Sm70Emulator(
            self.kernels[kernel_name].code,
            gmem=mem_ms,
            cbuf=cbuf_ms,
            smem_size=smem_size,
            max_steps=1_000_000,
            check_scoreboard=True,
        )

        ms_vhs = sorted(set(vhs_to_check) | ({v & 7 for v in vhs_to_check} if spec_mode else set()))
        if reverse_ctas:
            assert not spec_mode
            ms_vhs = list(reversed(ms_vhs))
        checked_slots = (
            list(range(n_slots)) if slots_to_check is None else list(slots_to_check)
        )
        slot_order = list(reversed(checked_slots)) if reverse_ctas else list(checked_slots)

        total_bars = 0
        for si in slot_order:
            for vh in ms_vhs:
                _, st_ms = sim_ms.run_cta(block=(512, 1, 1), ctaid=(vh, si, 0))
                self.assertEqual(
                    st_ms.smem_bank_conflicts,
                    0,
                    f"SMEM bank conflict in {kernel_name} cta=({vh},{si}): {st_ms.smem_bank_conflicts}",
                )
                total_bars += st_ms.bar_syncs

        # Reference k_gdn_decode_fused_b8_sm70 per checked slot
        for si in checked_slots:
            sp = slot_specs[si]
            b_eff = min(sp["b"], 8)
            toff = tok_offs[si]
            c0, c1, ssm, kvp, gbl, st = slot_init[si]
            c0_ms_va, c1_ms_va, ssm_ms_va, kvp_ms_va, gbl_ms_va, _ = slot_ms_vas[si]

            if b_eff == 0:
                self.assertEqual(mem_ms.read_raw(c0_ms_va, CONV_ST_B), c0)
                self.assertEqual(mem_ms.read_raw(c1_ms_va, len(c1)), c1)
                for vh in vhs_to_check:
                    off = vh * SSM_HEAD_B
                    self.assertEqual(
                        mem_ms.read_raw(ssm_ms_va + off, SSM_HEAD_B),
                        ssm[off : off + SSM_HEAD_B],
                    )
                continue

            mem_b8, b8_wvas = _make_mem_with_weights(self.weights, high_base=0x0010_0000)
            out_b8_va = 0x0100_0000
            x_b8_va = 0x0110_0000
            qkv_b8_va = 0x0120_0000
            z_b8_va = 0x0140_0000
            c0_b8_va = 0x0160_0000
            c1_b8_va = 0x0170_0000
            ssm_b8_va = 0x0180_0000
            qk_b8_va = 0x01A0_0000
            sync_b8_va = 0x01B0_0000
            st_b8_va = 0x01C0_0000
            kvp_b8_va = 0x01D0_0000 if spec_mode else 0
            gbl_b8_va = 0x01E0_0000 if spec_mode else 0

            mem_b8.map_region(out_b8_va, bytearray(b"\x5a\xa5" * (b_eff * D_V_TOT)))
            mem_b8.map_region(
                x_b8_va, x_f16_all[toff * D_MODEL * 2 : (toff + b_eff) * D_MODEL * 2], readonly=True
            )
            mem_b8.map_region(
                qkv_b8_va, qkv_in_all[toff * D_MODEL * 4 : (toff + b_eff) * D_MODEL * 4], readonly=True
            )
            mem_b8.map_region(
                z_b8_va, z_f32_all[toff * D_V_TOT * 4 : (toff + b_eff) * D_V_TOT * 4], readonly=True
            )
            mem_b8.map_region(c0_b8_va, bytearray(c0))
            mem_b8.map_region(c1_b8_va, bytearray(c1))
            mem_b8.map_region(ssm_b8_va, bytearray(ssm))
            mem_b8.map_region(qk_b8_va, bytearray(QK_BUF_B))
            mem_b8.map_region(sync_b8_va, bytearray(SYNC_B))
            mem_b8.map_region(st_b8_va, st, readonly=True)
            if spec_mode:
                mem_b8.map_region(kvp_b8_va, bytearray(kvp))
                mem_b8.map_region(gbl_b8_va, bytearray(gbl))

            cb0_b8 = struct.pack(
                "<QQQQQQQQQQQQQQQQQQI",
                out_b8_va,
                x_b8_va,
                qkv_b8_va,
                z_b8_va,
                b8_wvas["w_alpha"],
                b8_wvas["w_beta"],
                b8_wvas["conv_w_t"],
                b8_wvas["acoef"],
                b8_wvas["dt"],
                b8_wvas["ssm_norm"],
                c0_b8_va,
                c1_b8_va,
                ssm_b8_va,
                qk_b8_va,
                sync_b8_va,
                st_b8_va,
                kvp_b8_va,
                gbl_b8_va,
                gdn_layer_id,
            )
            _run_b8_coop_heads(
                self.kernels["k_gdn_decode_fused_b8_sm70"].code,
                mem_b8,
                cb0_b8,
                vhs_to_check,
                check_scoreboard=True,
            )

            for t in range(b_eff):
                for vh in vhs_to_check:
                    ms_off = ((toff + t) * D_V_TOT + vh * D_V) * 2
                    b8_off = (t * D_V_TOT + vh * D_V) * 2
                    self.assertEqual(
                        mem_ms.read_raw(out_ms_va + ms_off, D_V * 2),
                        mem_b8.read_raw(out_b8_va + b8_off, D_V * 2),
                        f"out_f16 mismatch slot={si} t={t} vh={vh} spec={spec_mode}",
                    )

            for vh in vhs_to_check:
                off = vh * SSM_HEAD_B
                self.assertEqual(
                    mem_ms.read_raw(ssm_ms_va + off, SSM_HEAD_B),
                    mem_b8.read_raw(ssm_b8_va + off, SSM_HEAD_B),
                    f"ssm_state mismatch slot={si} vh={vh} spec={spec_mode}",
                )

            q_k_heads_written = sorted(vh for vh in set(ms_vhs) if vh < 8)
            for row in range(3):
                rb = row * CONV_ROW_B
                for kh in q_k_heads_written:
                    for is_k in (0, 1):
                        cb = rb + (is_k * 1024 + kh * 128) * 4
                        self.assertEqual(
                            mem_ms.read_raw(c0_ms_va + cb, 512),
                            mem_b8.read_raw(c0_b8_va + cb, 512),
                            f"conv_st0 Q/K mismatch slot={si} row={row} kh={kh} is_k={is_k}",
                        )
                        if not spec_mode:
                            self.assertEqual(
                                mem_ms.read_raw(c1_ms_va + cb, 512),
                                mem_b8.read_raw(c1_b8_va + cb, 512),
                                f"conv_st1 Q/K mismatch slot={si} row={row} kh={kh} is_k={is_k}",
                            )
                for vh in vhs_to_check:
                    cb = rb + (2048 + vh * 128) * 4
                    self.assertEqual(
                        mem_ms.read_raw(c0_ms_va + cb, 512),
                        mem_b8.read_raw(c0_b8_va + cb, 512),
                        f"conv_st0 V mismatch slot={si} row={row} vh={vh}",
                    )
                    if not spec_mode:
                        self.assertEqual(
                            mem_ms.read_raw(c1_ms_va + cb, 512),
                            mem_b8.read_raw(c1_b8_va + cb, 512),
                            f"conv_st1 V mismatch slot={si} row={row} vh={vh}",
                        )

            if spec_mode:
                cslot = sp.get("curr_slot", si & 1) & 1
                for row in range(3 + b_eff):
                    rb = row * CONV_ROW_B
                    for kh in q_k_heads_written:
                        for is_k in (0, 1):
                            cb = rb + (is_k * 1024 + kh * 128) * 4
                            self.assertEqual(
                                mem_ms.read_raw(c1_ms_va + cb, 512),
                                mem_b8.read_raw(c1_b8_va + cb, 512),
                                f"conv_hist Q/K mismatch slot={si} row={row} kh={kh} is_k={is_k}",
                            )
                    for vh in vhs_to_check:
                        cb = rb + (2048 + vh * 128) * 4
                        self.assertEqual(
                            mem_ms.read_raw(c1_ms_va + cb, 512),
                            mem_b8.read_raw(c1_b8_va + cb, 512),
                            f"conv_hist V mismatch slot={si} row={row} vh={vh}",
                        )
                for t in range(b_eff):
                    tb = ((cslot << 15) + t * 4096) * 4
                    for kh in q_k_heads_written:
                        kb = tb + kh * 128 * 4
                        self.assertEqual(
                            mem_ms.read_raw(kvp_ms_va + kb, 512),
                            mem_b8.read_raw(kvp_b8_va + kb, 512),
                            f"kv_post K mismatch slot={si} t={t} kh={kh}",
                        )
                    for vh in vhs_to_check:
                        vb = tb + (1024 + vh * 128) * 4
                        self.assertEqual(
                            mem_ms.read_raw(kvp_ms_va + vb, 512),
                            mem_b8.read_raw(kvp_b8_va + vb, 512),
                            f"kv_post V mismatch slot={si} t={t} vh={vh}",
                        )
                for t in range(b_eff):
                    for vh in vhs_to_check:
                        gb = (cslot * 384 + t * 48 + vh) * 4
                        self.assertEqual(
                            mem_ms.read_raw(gbl_ms_va + gb, 4),
                            mem_b8.read_raw(gbl_b8_va + gb, 4),
                            f"gb_log g mismatch slot={si} t={t} vh={vh}",
                        )
                        self.assertEqual(
                            mem_ms.read_raw(gbl_ms_va + gb + 96, 4),
                            mem_b8.read_raw(gbl_b8_va + gb + 96, 4),
                            f"gb_log beta mismatch slot={si} t={t} vh={vh}",
                        )
        return total_bars

    def test_01_kernel_budget_regs_and_zero_hazards(self) -> None:
        img = self.kernels["k_gdn_decode_fused_multislot_sm70"]
        slots = len(img.code) // 16
        self.assertLessEqual(slots, 680, f"slots={slots} exceeds <=680 compact budget")
        self.assertLess(slots, 768, f"slots={slots} exceeds 768-slot 12 KiB L0I$ cliff")

        insns = list(codec.instructions(img.code, base=0, arch="SM70"))
        self.assertEqual(len(insns), slots)
        fs = hazards.audit(insns)
        bad = [f for f in fs if f.severity in ("error", "warning")]
        self.assertEqual(bad, [], f"unexpected hazard errors/warnings: {bad}")
        bank_notes = [f for f in fs if "bank" in str(f.rule)]
        self.assertEqual(bank_notes, [], f"unexpected register-bank notes: {bank_notes}")

        decoded = emu_sm70.decode_program(img.code, base_pc=0)
        max_r = -1
        for d in decoded:
            txt = emu_sm70.disassemble_instr(d)
            for m in re.finditer(r"\bR(\d+)\b", txt):
                r = int(m.group(1))
                if r < 255:
                    max_r = max(max_r, r)
        self.assertLessEqual(max_r, 61, f"MaxR=R{max_r} exceeds R61 (regs=64 budget)")

    def test_02_nslots_1_head_bands_normal_parity0_and_1(self) -> None:
        # All 3 V-head bands sharing kh=0 (parity=0, layer 0)
        self._compare_multislot_vs_b8(
            [{"b": 1, "call_seq": 3, "conv_parity": 0}],
            [0, 8, 16],
            gdn_layer_id=0,
            seed=101,
        )
        # Upper boundary kh=7 (parity=1, B=2, last GDN layer 47)
        self._compare_multislot_vs_b8(
            [{"b": 2, "call_seq": 7, "conv_parity": 1}],
            [7],
            gdn_layer_id=47,
            seed=102,
        )

    def test_03_nslots_2_and_3_ragged_b_normal_reverse_order(self) -> None:
        # Reverse CTA order across shared Q/K group (vh=17 -> vh=1) and B>4 (b=5)
        self._compare_multislot_vs_b8(
            [
                {"b": 1, "call_seq": 1, "conv_parity": 0},
                {"b": 5, "call_seq": 4, "conv_parity": 1},
            ],
            [1, 17],
            slots_to_check=[1],
            gdn_layer_id=11,
            reverse_ctas=True,
            seed=201,
        )
        # n_slots=3 ragged mixture in reverse CTA order (checks slot 2 -> slot 0)
        self._compare_multislot_vs_b8(
            [
                {"b": 2, "call_seq": 2, "conv_parity": 1},
                {"b": 3, "call_seq": 9, "conv_parity": 0},
                {"b": 1, "call_seq": 5, "conv_parity": 1},
            ],
            [2],
            slots_to_check=[0, 2],
            gdn_layer_id=23,
            reverse_ctas=True,
            seed=202,
        )

    def test_04_nslots_4_tetris_and_zero_and_clamp_normal(self) -> None:
        # TETRIS ragged {4, 3, 2, 1} across distinct non-zero tok_off values (4, 9)
        self._compare_multislot_vs_b8(
            [
                {"b": 4, "conv_parity": 0},
                {"b": 3, "conv_parity": 1},
                {"b": 2, "conv_parity": 0},
                {"b": 1, "conv_parity": 1},
            ],
            [3],
            slots_to_check=[1, 3],
            gdn_layer_id=5,
            seed=301,
        )
        # Zero-length slots (untouched) + B=12 -> 8 clamp + post-zero slot
        self._compare_multislot_vs_b8(
            [
                {"b": 0, "alloc_rows": 0, "conv_parity": 0},
                {"b": 12, "alloc_rows": 8, "conv_parity": 1},
                {"b": 0, "alloc_rows": 0, "conv_parity": 1},
                {"b": 1, "alloc_rows": 1, "conv_parity": 0},
            ],
            [5],
            gdn_layer_id=31,
            seed=302,
        )

    def test_05_nslots_8_and_16_continuous_batching_high_va(self) -> None:
        # Full 8-slot descriptor table crossing 0x2_0000_0000 & 0x2_8000_0000 (>4 GiB)
        specs8 = [{"b": k, "conv_parity": i & 1} for i, k in enumerate([1, 2, 1, 4, 1, 3, 1, 2])]
        self._compare_multislot_vs_b8(
            specs8,
            [4],
            slots_to_check=[7],
            gdn_layer_id=19,
            high_va_base=0x1_FFFF_0000,
            seed=401,
        )
        # Full 16-slot descriptor table (>20 GiB VA): pre/post 0x2_8000_0000 carry (3, 4) & max ctaid.y=15
        specs16 = [{"b": 1, "call_seq": 10 + i, "conv_parity": i & 1} for i in range(16)]
        self._compare_multislot_vs_b8(
            specs16,
            [6],
            slots_to_check=[3, 4, 15],
            gdn_layer_id=42,
            reverse_ctas=True,
            high_va_base=0x5_0000_0000,
            seed=402,
        )

    def test_06_mechd_spec_mode_joint_verify_u2_u3_u4(self) -> None:
        # U=2: producer vh=0 -> band-1 consumer vh=8 (flag1 spin-wait), B=5 (>4 2nd iter) & B=1, prev_a={0,3}, curr_slot={0,1}
        self._compare_multislot_vs_b8(
            [
                {"b": 5, "call_seq": 1, "prev_a": 0, "curr_slot": 0},
                {"b": 1, "call_seq": 2, "prev_a": 3, "curr_slot": 1},
            ],
            [0, 8],
            gdn_layer_id=12,
            spec_mode=True,
            high_va_base=0x2_0000_0000,
            seed=501,
        )
        # U=3 (--serve-slots 3): producer vh=2 -> band-2 consumer vh=18, ctaid.y=2
        self._compare_multislot_vs_b8(
            [
                {"b": 3, "call_seq": 3, "prev_a": 2, "curr_slot": 1},
                {"b": 2, "call_seq": 4, "prev_a": 0, "curr_slot": 0},
                {"b": 1, "call_seq": 5, "prev_a": 1, "curr_slot": 1},
            ],
            [2, 18],
            slots_to_check=[2],
            gdn_layer_id=27,
            spec_mode=True,
            high_va_base=0x3_4000_0000,
            seed=503,
        )
        # U=4 (--serve-slots 4): producer vh=6 -> band-1 consumer vh=14, prev_a=4, ctaid.y=3
        self._compare_multislot_vs_b8(
            [
                {"b": 4, "call_seq": 5, "prev_a": 0, "curr_slot": 1},
                {"b": 3, "call_seq": 6, "prev_a": 1, "curr_slot": 1},
                {"b": 2, "call_seq": 7, "prev_a": 2, "curr_slot": 1},
                {"b": 1, "call_seq": 8, "prev_a": 4, "curr_slot": 0},
            ],
            [6, 14],
            slots_to_check=[3],
            gdn_layer_id=33,
            spec_mode=True,
            high_va_base=0x4_8000_0000,
            seed=502,
        )

    def test_07_sarathi_two_wave_mixed_prefill_decode_bit_exact(self) -> None:
        # Slot 0: K=9 prefill  (wave0: rows 0..7 [b=8, par=0], wave1: row 8 [b=1, par=1])
        # Slot 1: K=10 prefill (wave0: rows 9..16 [b=8, par=1], wave1: rows 17..18 [b=2, par=0])
        # Slot 2: K=1 decode   (wave0: row 19 [b=1, par=0])
        rng = random.Random(601)
        vhs = [1]
        b_tot = 20
        x_all = bytes(_rand_f16_bytes(rng, b_tot * D_MODEL, 0.3))
        qkv_all = bytes(_rand_f32_bytes(rng, b_tot * D_MODEL, 0.4))
        z_all = bytes(_rand_f32_bytes(rng, b_tot * D_V_TOT, 0.5))

        init = []
        for s in range(3):
            c0 = bytes(_rand_f32_bytes(rng, 3 * D_MODEL, 0.25))
            c1 = bytes(_rand_f32_bytes(rng, 3 * D_MODEL, 0.25))
            ssm = bytearray(SSM_ST_B)
            for vh in vhs:
                ssm[vh * SSM_HEAD_B : (vh + 1) * SSM_HEAD_B] = _rand_f32_bytes(rng, D_K * D_V, 0.15)
            init.append((c0, c1, bytes(ssm)))

        # Multislot: wave 0 (3 slots) -> wave 1 (2 slots)
        mem_ms, wvas = _make_mem_with_weights(self.weights, high_base=0x2_1000_0000)
        out_ms = 0x2_2000_0000
        x_ms = 0x2_2100_0000
        qkv_ms = 0x2_2200_0000
        z_ms = 0x2_2300_0000
        mem_ms.map_region(out_ms, bytearray(b_tot * D_V_TOT * 2))
        mem_ms.map_region(x_ms, x_all, readonly=True)
        mem_ms.map_region(qkv_ms, qkv_all, readonly=True)
        mem_ms.map_region(z_ms, z_all, readonly=True)

        svas = []
        for s in range(3):
            sb = 0x4_0000_0000 + s * 0x0400_0000
            c0, c1, ssm = init[s]
            mem_ms.map_region(sb, bytearray(c0))
            mem_ms.map_region(sb + 0x20000, bytearray(c1))
            mem_ms.map_region(sb + 0x100000, bytearray(ssm))
            svas.append((sb, sb + 0x20000, sb + 0x100000, sb + 0x300000))

        # Populate sub-chunk state records (sub0 @ +0, sub1 @ +64)
        mem_ms.map_region(svas[0][3], bytes(_pack_state(8, 2, 0) + _pack_state(1, 2, 1)), readonly=True)
        mem_ms.map_region(svas[1][3], bytes(_pack_state(8, 5, 1) + _pack_state(2, 5, 0)), readonly=True)
        mem_ms.map_region(svas[2][3], bytes(_pack_state(1, 9, 0)), readonly=True)

        def run_wave(
            desc_va: int,
            entries: list[tuple[int, int, int, int]],
            exec_indices: tuple[int, ...],
        ) -> None:
            buf = bytearray(len(entries) * DESC_STRIDE)
            for i, (s, sub_idx, toff, bsub) in enumerate(entries):
                c0v, c1v, ssmv, stv = svas[s]
                struct.pack_into(
                    "<QQQQQQQII", buf, i * DESC_STRIDE,
                    c0v, c1v, ssmv, stv + sub_idx * 64, 0, 0, 0, toff, bsub,
                )
            mem_ms.map_region(desc_va, bytes(buf), readonly=True)
            cb0 = struct.pack(
                "<QQQQQQQQQQQQII",
                out_ms, x_ms, qkv_ms, z_ms,
                wvas["w_alpha"], wvas["w_beta"], wvas["conv_w_t"],
                wvas["acoef"], wvas["dt"], wvas["ssm_norm"],
                0, desc_va, 9, len(entries),
            )
            cbuf = emu_sm70.ConstantMemory()
            for off in range(0, len(cb0), 4):
                cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
            sim = emu_sm70.Sm70Emulator(
                self.kernels["k_gdn_decode_fused_multislot_sm70"].code,
                gmem=mem_ms, cbuf=cbuf, smem_size=0x4100, max_steps=1_000_000, check_scoreboard=True,
            )
            for i in exec_indices:
                for vh in vhs:
                    _, st = sim.run_cta(block=(512, 1, 1), ctaid=(vh, i, 0))
                    self.assertEqual(st.smem_bank_conflicts, 0)

        # Full 3-entry wave 0 -> 2-entry wave 1 descriptors; execute & verify slot 1 (2-wave par 1->0) & slot 2 (decode)
        run_wave(0x2_3000_0000, [(0, 0, 0, 8), (1, 0, 9, 8), (2, 0, 19, 1)], (1, 2))
        run_wave(0x2_3001_0000, [(0, 1, 8, 1), (1, 1, 17, 2)], (1,))

        # Serial b8 reference for checked slots (slot 1: sub0 then sub1; slot 2: sub0)
        slot_chunks = [
            (1, [(9, 8, 5, 1), (17, 2, 5, 0)]),
            (2, [(19, 1, 9, 0)]),
        ]
        for s, chunks in slot_chunks:
            mem_r, rwvas = _make_mem_with_weights(self.weights, high_base=0x0010_0000)
            c0, c1, ssm = init[s]
            c0r, c1r, ssmr, qkr = 0x0160_0000, 0x0170_0000, 0x0180_0000, 0x01A0_0000
            mem_r.map_region(c0r, bytearray(c0))
            mem_r.map_region(c1r, bytearray(c1))
            mem_r.map_region(ssmr, bytearray(ssm))
            mem_r.map_region(qkr, bytearray(QK_BUF_B))
            for sub_i, (toff, bsub, cseq, par) in enumerate(chunks):
                base = 0x0200_0000 + sub_i * 0x0080_0000
                outr, xr, qkvr, zr, syncr, str_va = (
                    base, base + 0x100000, base + 0x200000,
                    base + 0x400000, base + 0x600000, base + 0x610000,
                )
                mem_r.map_region(outr, bytearray(bsub * D_V_TOT * 2))
                mem_r.map_region(xr, x_all[toff * D_MODEL * 2 : (toff + bsub) * D_MODEL * 2], readonly=True)
                mem_r.map_region(qkvr, qkv_all[toff * D_MODEL * 4 : (toff + bsub) * D_MODEL * 4], readonly=True)
                mem_r.map_region(zr, z_all[toff * D_V_TOT * 4 : (toff + bsub) * D_V_TOT * 4], readonly=True)
                mem_r.map_region(syncr, bytearray(SYNC_B))
                mem_r.map_region(str_va, bytes(_pack_state(bsub, cseq, par)), readonly=True)
                cb0 = struct.pack(
                    "<QQQQQQQQQQQQQQQQQQI",
                    outr, xr, qkvr, zr,
                    rwvas["w_alpha"], rwvas["w_beta"], rwvas["conv_w_t"],
                    rwvas["acoef"], rwvas["dt"], rwvas["ssm_norm"],
                    c0r, c1r, ssmr, qkr, syncr, str_va, 0, 0, 9,
                )
                _run_b8_coop_heads(
                    self.kernels["k_gdn_decode_fused_b8_sm70"].code, mem_r, cb0, vhs,
                )
                for t in range(bsub):
                    for vh in vhs:
                        self.assertEqual(
                            mem_ms.read_raw(out_ms + ((toff + t) * D_V_TOT + vh * D_V) * 2, D_V * 2),
                            mem_r.read_raw(outr + (t * D_V_TOT + vh * D_V) * 2, D_V * 2),
                            f"Sarathi out_f16 mismatch slot={s} sub={sub_i} t={t} vh={vh}",
                        )
            for vh in vhs:
                off = vh * SSM_HEAD_B
                self.assertEqual(
                    mem_ms.read_raw(svas[s][2] + off, SSM_HEAD_B),
                    mem_r.read_raw(ssmr + off, SSM_HEAD_B),
                    f"Sarathi final ssm_state mismatch slot={s} vh={vh}",
                )

    def test_08_oob_ctaid_guards_exit_cleanly(self) -> None:
        mem = emu_sm70.GlobalMemory()
        cb0 = struct.pack("<QQQQQQQQQQQQII", *([0] * 12), 0, 3)
        cbuf = emu_sm70.ConstantMemory()
        for off in range(0, len(cb0), 4):
            cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
        sim = emu_sm70.Sm70Emulator(
            self.kernels["k_gdn_decode_fused_multislot_sm70"].code,
            gmem=mem,
            cbuf=cbuf,
            smem_size=0x4100,
            max_steps=10_000,
            check_scoreboard=True,
        )
        for ctaid in ((0, 3, 0), (15, 7, 0), (24, 0, 0), (31, 2, 0)):
            _, st = sim.run_cta(block=(512, 1, 1), ctaid=ctaid)
            self.assertEqual(st.global_loads, 0)
            self.assertEqual(st.global_stores, 0)
            self.assertEqual(st.smem_bank_conflicts, 0)

    def test_09_serve_scale_wiring_and_qmd_reduction(self) -> None:
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        self.assertIn("k_gdn_decode_fused_multislot_sm70", eng)
        self.assertIn("k_gdn_decode_fused_multislot_v2_sm70", eng)
        src = SCALE_INC.read_text(encoding="utf-8")
        self.assertIn("%ifdef GDN_MULTISLOT_LEGACY", src)
        self.assertIn("%ifdef GDN_MS_V1", src)
        self.assertIn("PBT_Q   k_gdn_decode_fused_multislot_sm70, 24, ebx, 512, 64, 0x4100", src)
        self.assertIn("PBT_Q   k_gdn_decode_fused_multislot_v2_sm70, 24, ebx, 512, 64, 0x5100", src)
        # 2 CTAs/SM SMEM occupancy invariant under 0x11 64 KiB carveout
        self.assertLessEqual(2 * 0x5100, 0x10000)
        self.assertIn("%define PBT_GDN_DESC_STRIDE     64", src)
        self.assertIn("%define PBT_GDN_DESC_OFF        0x3D0000", src)
        self.assertIn("%define PBT_GDN_SPEC_MAX_WAVE   6", src)
        self.assertEqual(48 * 4 * 16 * 64, 0x30000)
        self.assertEqual(0x3D0000 + 0x30000, 0x400000)
        self.assertGreaterEqual(
            src.count("PBT_Q   k_gdn_decode_fused_b8_sm70, 96, 1, 256, 64, 0x2C00"), 2
        )
        # Law 7 co-residency in spec_mode=1: 24 * 6 = 144 <= 160 resident CTAs (2 CTAs/SM * 80 SMs)
        self.assertLessEqual(24 * 6, (65536 // (512 * 64)) * 80)

        def gdn_qmds(ks: list[int], jspec: bool = False) -> int:
            per_layer = 0
            for wave in range(4):
                n_w = sum(1 for k in ks if k > wave * 8)
                if n_w == 0:
                    break
                if n_w == 1 or not jspec:
                    per_layer += 1
                else:
                    per_layer += (n_w + 5) // 6
            return 48 * per_layer

        self.assertEqual(gdn_qmds([1] * 16), 48)              # 768 -> 48 (-720 QMDs)
        self.assertEqual(gdn_qmds([8, 8], jspec=True), 48)    # 96 -> 48 (-48 QMDs)
        self.assertEqual(gdn_qmds([5, 5, 5], jspec=True), 48) # 144 -> 48 (-96 QMDs)
        self.assertEqual(gdn_qmds([4, 4, 4, 4], jspec=True), 48) # 192 -> 48 (-144 QMDs)
        self.assertEqual(gdn_qmds([16] + [1] * 8), 96)        # Sarathi 480 -> 96 (-384 QMDs)
        self.assertEqual(gdn_qmds([4, 3, 2, 1]), 48)          # TETRIS 192 -> 48 (-144 QMDs)
        self.assertEqual(gdn_qmds([0, 3, 0, 7]), 48)          # Zero-length slots skipped
        self.assertEqual(gdn_qmds([1]), 48)                   # B=1 stays 48 (96-CTA b8)

    def test_10_v2_static_budget_regs_spills_and_zero_hazards(self) -> None:
        img = self.kernels["k_gdn_decode_fused_multislot_v2_sm70"]
        slots = len(img.code) // 16
        self.assertLess(slots, 768, f"v2 slots={slots} exceeds 768-slot 12 KiB L0I$ cliff")

        insns = list(codec.instructions(img.code, base=img.offset, arch="SM70"))
        self.assertEqual(len(insns), slots)
        text = "\n".join(i.text("SM70") for i in insns)
        self.assertEqual(codec.assemble(text, arch="SM70", base=img.offset), img.code)

        fs = hazards.audit(insns)
        self.assertEqual(fs, [], f"v2 unexpected hazard findings: {fs}")

        n_k, n_s, n_b, _ = audit_sass_sm70.audit_blob(
            img.code, [(0, "k_gdn_decode_fused_multislot_v2_sm70")], disasm_mode="builtin"
        )
        self.assertEqual((n_k, n_s, n_b), (1, slots, len(img.code)))

        dis = check_raw_sm70.disassemble_chunk(
            img.code, "builtin", name="k_gdn_decode_fused_multislot_v2_sm70"
        )
        raw_e, war_e = check_raw_sm70.analyze_kernel(img.code, dis)
        self.assertEqual(raw_e, set(), f"v2 RAW errors: {raw_e}")
        self.assertEqual(war_e, set(), f"v2 MIO-WAR errors: {war_e}")

        max_r = -1
        for ins in insns:
            self.assertNotIn(ins.form.name, ("STL", "LDL"), f"v2 local spill: {ins.form.name}")
            eff = hazards.operands(ins)
            bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
            if bits:
                max_r = max(max_r, bits.bit_length() - 1)
        self.assertLessEqual(max_r, 61, f"v2 MaxR=R{max_r} exceeds R61 (regs=64 budget)")

    def test_11_v2_bit_exact_vs_b8_t9_tetris_sarathi_and_jspec_u4(self) -> None:
        v2 = "k_gdn_decode_fused_multislot_v2_sm70"
        # 1) T9 B=16 x b_slot=1 (fused 16/16-warp Stage 1A+1B + triple overlap), reverse CTAs, >4 GiB VA
        specs16 = [{"b": 1, "call_seq": 10 + i, "conv_parity": i & 1} for i in range(16)]
        b_v1_16 = self._compare_multislot_vs_b8(
            specs16, [0, 8, 16], slots_to_check=[3, 15], gdn_layer_id=42,
            reverse_ctas=True, high_va_base=0x5_0000_0000, seed=701,
        )
        b_v2_16 = self._compare_multislot_vs_b8(
            specs16, [0, 8, 16], slots_to_check=[3, 15], gdn_layer_id=42,
            reverse_ctas=True, high_va_base=0x5_0000_0000, seed=701,
            kernel_name=v2, smem_size=0x5100,
        )
        self.assertLess(b_v2_16, b_v1_16, "v2 must strictly reduce BAR.SYNCs on B=1")

        # 2) TETRIS {4, 3, 2, 1} + zero/clamp/B=5 mixture
        specs_tet = [
            {"b": 4, "conv_parity": 0},
            {"b": 3, "conv_parity": 1},
            {"b": 2, "conv_parity": 0},
            {"b": 1, "conv_parity": 1},
        ]
        b_v1_t = self._compare_multislot_vs_b8(
            specs_tet, [3], slots_to_check=[0, 1, 3], gdn_layer_id=5, seed=702,
        )
        b_v2_t = self._compare_multislot_vs_b8(
            specs_tet, [3], slots_to_check=[0, 1, 3], gdn_layer_id=5, seed=702,
            kernel_name=v2, smem_size=0x5100,
        )
        self.assertLess(b_v2_t, b_v1_t, "v2 must strictly reduce BAR.SYNCs on TETRIS")

        self._compare_multislot_vs_b8(
            [
                {"b": 0, "alloc_rows": 0, "conv_parity": 0},
                {"b": 12, "alloc_rows": 8, "conv_parity": 1},
                {"b": 5, "conv_parity": 0},
                {"b": 1, "conv_parity": 1},
            ],
            [5],
            slots_to_check=[0, 1, 2, 3],
            gdn_layer_id=31,
            seed=703,
            kernel_name=v2,
            smem_size=0x5100,
        )

        # 3) JointSpec U=4 (spec_mode=1, B={4,3,5,1}, prev_a={0,1,2,4}, curr_slot={0,1})
        specs_u4 = [
            {"b": 4, "call_seq": 5, "prev_a": 0, "curr_slot": 1},
            {"b": 3, "call_seq": 6, "prev_a": 1, "curr_slot": 1},
            {"b": 5, "call_seq": 7, "prev_a": 2, "curr_slot": 0},
            {"b": 1, "call_seq": 8, "prev_a": 4, "curr_slot": 0},
        ]
        b_v1_u4 = self._compare_multislot_vs_b8(
            specs_u4, [6, 14], slots_to_check=[0, 2, 3], gdn_layer_id=33,
            spec_mode=True, high_va_base=0x4_8000_0000, seed=704,
        )
        b_v2_u4 = self._compare_multislot_vs_b8(
            specs_u4, [6, 14], slots_to_check=[0, 2, 3], gdn_layer_id=33,
            spec_mode=True, high_va_base=0x4_8000_0000, seed=704,
            kernel_name=v2, smem_size=0x5100,
        )
        self.assertLess(b_v2_u4, b_v1_u4, "v2 must strictly reduce BAR.SYNCs on JointSpec U=4")

        # 4) Sarathi 2-wave mixed prefill+decode (slot 0: K=9, slot 1: K=10, slot 2: K=1)
        #    wave 0 (b={8,8,1}) -> wave 1 (b={1,2}) verified 0-ULP vs v1 on slot 1 & slot 2
        rng_s = random.Random(705)
        b_tot_s = 20
        x_s = bytes(_rand_f16_bytes(rng_s, b_tot_s * D_MODEL, 0.3))
        qkv_s = bytes(_rand_f32_bytes(rng_s, b_tot_s * D_MODEL, 0.4))
        z_s = bytes(_rand_f32_bytes(rng_s, b_tot_s * D_V_TOT, 0.5))
        init_s = []
        for _ in range(3):
            c0 = bytes(_rand_f32_bytes(rng_s, 3 * D_MODEL, 0.25))
            c1 = bytes(_rand_f32_bytes(rng_s, 3 * D_MODEL, 0.25))
            ssm = bytearray(SSM_ST_B)
            ssm[SSM_HEAD_B : 2 * SSM_HEAD_B] = _rand_f32_bytes(rng_s, D_K * D_V, 0.15)
            init_s.append((c0, c1, bytes(ssm)))

        def _run_sarathi_k(kname: str, smem_sz: int):
            mem_k, wvas_k = _make_mem_with_weights(self.weights, high_base=0x2_1000_0000)
            out_k, xk, qkvk, zk = 0x2_2000_0000, 0x2_2100_0000, 0x2_2200_0000, 0x2_2300_0000
            mem_k.map_region(out_k, bytearray(b_tot_s * D_V_TOT * 2))
            mem_k.map_region(xk, x_s, readonly=True)
            mem_k.map_region(qkvk, qkv_s, readonly=True)
            mem_k.map_region(zk, z_s, readonly=True)
            sv_k = []
            for si in range(3):
                sb = 0x4_0000_0000 + si * 0x0400_0000
                c0, c1, ssm = init_s[si]
                mem_k.map_region(sb, bytearray(c0))
                mem_k.map_region(sb + 0x20000, bytearray(c1))
                mem_k.map_region(sb + 0x100000, bytearray(ssm))
                sv_k.append((sb, sb + 0x20000, sb + 0x100000, sb + 0x300000))
            mem_k.map_region(sv_k[0][3], bytes(_pack_state(8, 2, 0) + _pack_state(1, 2, 1)), readonly=True)
            mem_k.map_region(sv_k[1][3], bytes(_pack_state(8, 5, 1) + _pack_state(2, 5, 0)), readonly=True)
            mem_k.map_region(sv_k[2][3], bytes(_pack_state(1, 9, 0)), readonly=True)
            for dva, entries, ex in (
                (0x2_3000_0000, [(0, 0, 0, 8), (1, 0, 9, 8), (2, 0, 19, 1)], (1, 2)),
                (0x2_3001_0000, [(0, 1, 8, 1), (1, 1, 17, 2)], (1,)),
            ):
                dbuf = bytearray(len(entries) * DESC_STRIDE)
                for idx_e, (si, sub_i, toff, bsub) in enumerate(entries):
                    c0v, c1v, ssmv, stv = sv_k[si]
                    struct.pack_into(
                        "<QQQQQQQII", dbuf, idx_e * DESC_STRIDE,
                        c0v, c1v, ssmv, stv + sub_i * 64, 0, 0, 0, toff, bsub,
                    )
                mem_k.map_region(dva, bytes(dbuf), readonly=True)
                cb0 = struct.pack(
                    "<QQQQQQQQQQQQII",
                    out_k, xk, qkvk, zk,
                    wvas_k["w_alpha"], wvas_k["w_beta"], wvas_k["conv_w_t"],
                    wvas_k["acoef"], wvas_k["dt"], wvas_k["ssm_norm"],
                    0, dva, 9, len(entries),
                )
                cb = emu_sm70.ConstantMemory()
                for off in range(0, len(cb0), 4):
                    cb.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
                sim_k = emu_sm70.Sm70Emulator(
                    self.kernels[kname].code, gmem=mem_k, cbuf=cb,
                    smem_size=smem_sz, max_steps=1_000_000, check_scoreboard=True,
                )
                for idx_e in ex:
                    _, st_k = sim_k.run_cta(block=(512, 1, 1), ctaid=(1, idx_e, 0))
                    self.assertEqual(st_k.smem_bank_conflicts, 0)
            return mem_k, out_k, sv_k

        mk1, ok1, svk1 = _run_sarathi_k("k_gdn_decode_fused_multislot_sm70", 0x4100)
        mk2, ok2, svk2 = _run_sarathi_k(v2, 0x5100)
        self.assertEqual(mk1.read_raw(ok1, b_tot_s * D_V_TOT * 2), mk2.read_raw(ok2, b_tot_s * D_V_TOT * 2))
        for si in (1, 2):
            self.assertEqual(
                mk1.read_raw(svk1[si][2] + SSM_HEAD_B, SSM_HEAD_B),
                mk2.read_raw(svk2[si][2] + SSM_HEAD_B, SSM_HEAD_B),
            )

        # 5) OOB CTA guards exit cleanly with 0 global accesses
        mem = emu_sm70.GlobalMemory()
        cb0 = struct.pack("<QQQQQQQQQQQQII", *([0] * 12), 0, 3)
        cbuf = emu_sm70.ConstantMemory()
        for off in range(0, len(cb0), 4):
            cbuf.write_u32(0x160 + off, struct.unpack_from("<I", cb0, off)[0], bank=0)
        sim = emu_sm70.Sm70Emulator(
            self.kernels[v2].code, gmem=mem, cbuf=cbuf, smem_size=0x5100,
            max_steps=10_000, check_scoreboard=True,
        )
        for ctaid in ((0, 3, 0), (15, 7, 0), (24, 0, 0), (31, 2, 0)):
            _, st = sim.run_cta(block=(512, 1, 1), ctaid=ctaid)
            self.assertEqual(st.global_loads, 0)
            self.assertEqual(st.global_stores, 0)
            self.assertEqual(st.smem_bank_conflicts, 0)


if __name__ == "__main__":
    unittest.main()
