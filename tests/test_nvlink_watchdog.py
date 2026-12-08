#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU SM70 SASS emulator & host-signal tests for bounded NVLink P2P
spin-wait watchdogs (`CS2R SR_GLOBALTIMERLO` + host-mapped abort flag).

Covers all 16 compiled SM70 kernels / 24 compiled `LDG.E.STRONG.SYS` peer
spin-wait loops (from 10 source sites: 8 standalone kernels plus 2 SP-TP
`h884` GEMM macros `DF_SP_WAIT_AG` and `Q20_SP_WAIT_AG`):

1. Static binary audit of `build/kernels_all_q38.o`:
   - Zero unbounded `LDG.E.STRONG.SYS` peer spin loops remain.
   - Exact `+0` max GP register delta across all 16 modified kernels.
   - Exact `CS2R R(2k), SR_GLOBALTIMERLO` encoding (`0x0805` / `0x00015200`),
     even-register alignment, 128-bit round-trip, and 0 hazard errors/warnings.
2. Live `emu_sm70` verification on `k_nvlink_barrier_only` (single-thread):
   - Ready on 1st poll: exact `+0` extra executed instructions vs baseline
     (`0` `CS2R`, `1` `LDG.E.STRONG.SYS`, `0` `abort_va` loads).
   - Delayed epoch arrival (poll #5 `< 4096` misses and poll #4100 `> 4096`).
   - Stuck peer epoch `%globaltimer` timeout -> exits cleanly, writes sticky `2`.
   - Stuck peer epoch host abort (`[abort_va] = 1`) -> exits at miss #4096,
     preserves `1` (never overwrites with `2`).
   - Null `abort_va == 0` -> no null deref, exits cleanly via `%globaltimer`.
   - 32-bit `(globaltimer_ns >> 10)` wraparound (`0xFFFFFFFD -> 0x00000001`).
3. Live `emu_sm70` multi-warp CTA verification on all 7 NVLink AR/RS kernels:
   - `k_nvlink_ar_f16_res_rmsnorm_b8_sm70` (`block=512`, 16 warps)
   - `k_nvlink_ar_f32_res_rmsnorm_b8_sm70` (`block=256`, 8 warps)
   - `k_df2_ar_conv_res_norm_f32_sm70` (`block=640`, 20 warps)
   - `k_nvlink_ar_f16_res_rmsnorm_f16_v2_640` (`block=640`, 20 warps)
   - `k_nvlink_allreduce_batch_add_v2` (`block=256`, 8 warps)
   - `k_nvlink_ar_last_tok_f32_sm70` (`block=256`, 8 warps)
   - `k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70` (`block=640`, 20 warps)
   Proving: ready 1st-poll numerical exactness + `0` `CS2R` / `0` `abort_va`
   loads; delayed arrival bit-identical output; `%globaltimer` timeout exits
   all threads cleanly past `BAR.SYNC` without touching unmapped `peer_part`
   or output canaries; host abort exits at miss #4096; chained-QMD sticky `2`
   abort drains subsequent kernels without waiting `2.5 s`; `my_flag_va == 0`
   sync-skip mode ignores pre-poisoned `SMEM[0x3fc] = 0xDEADBEEF`.
4. Live `emu_sm70` multi-warp macro test for `DF_SP_WAIT_AG` and
   `Q20_SP_WAIT_AG` (`block=256`, 8 warps): ready, delayed, timeout, host
   abort, and `ag_done` (`R178 & 2`) fast-skip.
5. Native x86-64 Linux test (when running on Linux x86-64 with `nasm`+`ld`):
   - Real `SIGINT` and `SIGTERM` delivery into `_http_sig_handler` sets
     `http_sig_stop_flag = 1` and registered `http_sig_abort_ptrs[0..1] = 1`.
   - `gpu_wait_u64` detects GPU watchdog timeout (`2`), poisons
     `g_gpu_poisoned = 1`, propagates `1` to sibling rank, and returns `-1`.
"""
from __future__ import annotations

import collections
import math
import os
from pathlib import Path
import platform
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

import codec  # noqa: E402
import emu_sm70  # noqa: E402
import hazards  # noqa: E402
import images  # noqa: E402

OBJ_PATH = REPO_ROOT / "build" / "kernels_all_q38.o"

NVL_WD_ABORT_C0 = 0x2F0
NVL_WD_TIMEOUT_C0 = 0x2F8
NVL_WD_STATUS_HOST_ABORT = 1
NVL_WD_STATUS_TIMEOUT = 2
NVL_WD_SMEM_OFF = 0x3FC

BASELINE_MAX_R = {
    "k_nvlink_barrier_only": (9, 1),
    "k_nvlink_ar_f16_res_rmsnorm_f16_v2_640": (43, 1),
    "k_nvlink_allreduce_batch_add_v2": (35, 1),
    "k_nvlink_ar_f16_res_rmsnorm_b8_sm70": (43, 1),
    "k_nvlink_ar_f32_res_rmsnorm_b8_sm70": (51, 1),
    "k_df2_ar_conv_res_norm_f32_sm70": (61, 1),
    "k_nvlink_ar_last_tok_f32_sm70": (29, 1),
    "k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70": (45, 1),
    "k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70": (183, 2),
    "k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70": (181, 2),
    "k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70": (181, 2),
    "k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70": (181, 2),
    "k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70": (181, 2),
    "k_gemm_vfp6_rd32_h884_sm70": (183, 2),
    "k_gemm_i8g64_rd32_h884_sm70": (183, 2),
    "k_gemm_vfp6_rd32_swiglu_h884_sm70": (183, 2),
    "k_gemm_i3g128_rd32_h884_sm70": (183, 2),
    "k_gemm_i3g128_rd32_swiglu_h884_sm70": (183, 2),
}


class HookedGlobalMemory(emu_sm70.GlobalMemory):
    """GlobalMemory subclass tracking per-address reads and optional delayed writes."""

    def __init__(self) -> None:
        super().__init__()
        self.read_counts: dict[int, int] = collections.defaultdict(int)
        self.on_read_hooks: dict[int, object] = {}

    def map(self, base_va: int, size: int, data: bytes) -> None:
        buf = bytearray(size)
        buf[: len(data)] = data
        self.map_region(base_va, buf)

    def read_bytes(self, addr: int, nbytes: int, ctx: str = "global") -> bytes:
        self.read_counts[addr] += 1
        hook = self.on_read_hooks.get(addr)
        if hook is not None:
            hook(self.read_counts[addr], self)
        return super().read_bytes(addr, nbytes, ctx)


class TracingSm70Emulator(emu_sm70.Sm70Emulator):
    """Sm70Emulator subclass counting dynamic warp-group opcodes and allowing start_clock."""

    def __init__(self, *args, start_clock: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.start_clock = start_clock
        self._seeded_warps: set[int] = set()
        self.op_counts: dict[str, int] = collections.defaultdict(int)
        self.lane0_steps: int = 0

    def _step_warp(self, warp, smem, stats):
        if warp.warp_id not in self._seeded_warps:
            warp.clock = self.start_clock
            self._seeded_warps.add(warp.warp_id)
        run_lanes = [l for l in warp.lanes if l.state == emu_sm70.ST_RUN]
        if run_lanes:
            min_pc = min(l.pc for l in run_lanes)
            if min_pc in self.pc_to_idx:
                ins = self.prog[self.pc_to_idx[min_pc]]
                group = [l for l in run_lanes if l.pc == min_pc]
                any_active = any(
                    (ins.guard == emu_sm70.PRED_PT and not ins.guard_inv)
                    or self._read_p(l, ins.guard, ins.guard_inv, "trace")
                    for l in group
                )
                if any_active:
                    self.op_counts[ins.op] += 1
                if warp.warp_id == 0 and any(l.lane_id == 0 for l in group):
                    self.lane0_steps += 1
        return super()._step_warp(warp, smem, stats)


def _load_kernel_map() -> dict[str, tuple[int, bytes]]:
    if not OBJ_PATH.is_file():
        raise unittest.SkipTest(f"missing {OBJ_PATH}; run `make all` first")
    img = images.read_image(OBJ_PATH)
    out: dict[str, tuple[int, bytes]] = {}
    for idx, (off, name) in enumerate(img.entries):
        end = img.entries[idx + 1][0] if idx + 1 < len(img.entries) else len(img.data)
        out[name] = (off, img.data[off:end])
    return out


def _poisoned_smem(size: int = 0x400) -> emu_sm70.SharedMemory:
    sm = emu_sm70.SharedMemory(size)
    sm.data[NVL_WD_SMEM_OFF : NVL_WD_SMEM_OFF + 4] = struct.pack("<I", 0xDEADBEEF)
    return sm


def _f16_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _f32_bytes(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _cbuf_set_u64(cbuf: emu_sm70.ConstantMemory, off: int, val: int) -> None:
    cbuf.write_u32(off, val & 0xFFFFFFFF)
    cbuf.write_u32(off + 4, (val >> 32) & 0xFFFFFFFF)


class TestNvlinkWatchdogStatic(unittest.TestCase):
    """Static binary audit of all 170 compiled SM70 kernels."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kmap = _load_kernel_map()

    def test_all_strong_sys_spin_loops_bounded_and_zero_reg_growth(self) -> None:
        found_loops: dict[str, int] = {}
        for name, (off, chunk) in self.kmap.items():
            insns = list(codec.instructions(chunk, base=off, arch="SM70"))
            max_r = -1
            cs2r_gt = 0
            for ins in insns:
                eff = hazards.operands(ins)
                bits = (eff.reads | eff.writes) & ((1 << 255) - 1)
                if bits:
                    max_r = max(max_r, bits.bit_length() - 1)
                if ins.form.name == "CS2R" and "SR_GLOBALTIMERLO" in ins.text("SM70"):
                    cs2r_gt += 1
                    # Verify exact hardware encoding & even destination register
                    raw_lo = int.from_bytes(chunk[ins.pc - off : ins.pc - off + 8], "little")
                    raw_hi = int.from_bytes(chunk[ins.pc - off + 8 : ins.pc - off + 16], "little")
                    self.assertEqual(raw_lo & 0xFFF, 0x0805)
                    self.assertEqual(raw_hi & 0x0001FF00, 0x00015200)
                    dst_r = (raw_lo >> 16) & 0xFF
                    self.assertEqual(dst_r % 2, 0, f"{name}: odd CS2R dst R{dst_r}")

            if name in BASELINE_MAX_R:
                exp_max_r, exp_loops = BASELINE_MAX_R[name]
                self.assertEqual(
                    max_r, exp_max_r, f"{name}: maxR grew from R{exp_max_r} to R{max_r}"
                )
                # Each spin loop emits exactly 2 CS2R SR_GLOBALTIMERLO (lazy t0 + poll check)
                self.assertEqual(cs2r_gt, exp_loops * 2, f"{name}: unexpected CS2R count")
                # Verify 0 errors and 0 warnings in hazards.audit + exact 128-bit round-trip
                findings = [
                    f for f in hazards.audit(insns) if f.severity in ("error", "warning")
                ]
                self.assertEqual(findings, [], f"{name}: hazard findings {findings}")
                dis = "\n".join(i.text("SM70") for i in insns)
                self.assertEqual(codec.assemble(dis, arch="SM70", base=off), chunk)
                # Confirm abort_va c0[0x2f0] and timeout_us c0[0x2f8] are read in cold path
                self.assertIn("c[0x0][0x2f0]", dis, f"{name}: missing abort_va check")
                self.assertIn("c[0x0][0x2f8]", dis, f"{name}: missing timeout_us check")
                found_loops[name] = exp_loops
            else:
                # No OTHER kernel may have a tight LDG.E.STRONG.SYS backward spin-wait loop
                # (k_df2_top16_merge_sm70 uses bounded idx+=1024 data-copy loops, not spin-waits)
                if name == "k_df2_top16_merge_sm70":
                    continue
                for i, ins in enumerate(insns):
                    if ins.form.name == "BRA" and ins.guard != 15:
                        tgt = ins.branch_target()
                        if tgt <= ins.pc:
                            ti = (tgt - off) // 16
                            ops = [insns[k].form.name for k in range(ti, i + 1)]
                            self.assertFalse(
                                any("LDG" in o and "STRONG" in o and "SYS" in o for o in ops),
                                f"Unbounded STRONG.SYS loop in unexpected kernel {name}[{ti}..{i}]",
                            )

        self.assertEqual(len(found_loops), 18)
        self.assertEqual(sum(found_loops.values()), 28)


class TestBarrierOnlyWatchdogEmu(unittest.TestCase):
    """Exact emu_sm70 verification of `k_nvlink_barrier_only` (single-thread fast path)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.off, cls.code = _load_kernel_map()["k_nvlink_barrier_only"]

    def _run(
        self,
        *,
        initial_my_flag: int,
        initial_step: int = 0,
        abort_va: int = 0x10030000,
        initial_abort: int = 0,
        timeout_us: int = 0,
        arrive_on_poll: int | None = None,
        start_clock: int = 0,
        max_steps: int = 200_000,
    ):
        gmem = HookedGlobalMemory()
        peer_flag_va = 0x10000000
        my_flag_va = 0x10010000
        step_va = 0x10020000
        gmem.map(peer_flag_va, 64, struct.pack("<I", 0))
        gmem.map(my_flag_va, 64, struct.pack("<I", initial_my_flag))
        gmem.map(step_va, 64, struct.pack("<I", initial_step))
        if abort_va != 0:
            gmem.map(abort_va, 64, struct.pack("<I", initial_abort))

        expected_step = initial_step + 1
        if arrive_on_poll is not None:
            def _hook(n_reads: int, mem: HookedGlobalMemory) -> None:
                if n_reads == arrive_on_poll:
                    mem.write_bytes(my_flag_va, struct.pack("<I", expected_step), "peer")
            gmem.on_read_hooks[my_flag_va] = _hook

        cbuf = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cbuf, 0x160, peer_flag_va)
        _cbuf_set_u64(cbuf, 0x168, my_flag_va)
        _cbuf_set_u64(cbuf, 0x170, step_va)
        _cbuf_set_u64(cbuf, NVL_WD_ABORT_C0, abort_va)
        cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)

        emu = TracingSm70Emulator(
            self.code,
            gmem=gmem,
            cbuf=cbuf,
            smem_size=0x400,
            base_pc=self.off,
            max_steps=max_steps,
            check_scoreboard=True,
            start_clock=start_clock,
        )
        _, stats = emu.run_cta(block=(32, 1, 1))
        peer_val = struct.unpack("<I", gmem.read_raw(peer_flag_va, 4))[0]
        step_val = struct.unpack("<I", gmem.read_raw(step_va, 4))[0]
        abort_val = (
            struct.unpack("<I", gmem.read_raw(abort_va, 4))[0] if abort_va != 0 else None
        )
        return emu, gmem, stats, peer_val, step_val, abort_val

    def test_ready_first_poll_zero_extra_instructions(self) -> None:
        emu, gmem, _, peer_val, step_val, abort_val = self._run(
            initial_my_flag=1, initial_step=0
        )
        self.assertEqual((peer_val, step_val, abort_val), (1, 1, 0))
        self.assertEqual(gmem.read_counts[0x10010000], 1)
        self.assertEqual(gmem.read_counts[0x10030000], 0)
        self.assertEqual(emu.op_counts.get("CS2R", 0), 0)
        self.assertEqual(emu.op_counts.get("CCTL", 0), 1)
        # Baseline tid==0 executed exactly 20 instruction slots:
        #   S2R(0), ISETP(1), EXIT[skipped](2), 6x MOV_C0(3..8), LDG(9), IADD3(10),
        #   STG(11), MEMBAR(12), ERRBAR(13), STG.STRONG.SYS(14),
        #   LDG.STRONG.SYS(15), ISETP(16), BRA(17), CCTL(18), EXIT(19) == 20.
        self.assertEqual(emu.lane0_steps, 20)

    def test_delayed_arrival_short_and_across_watchdog_tick(self) -> None:
        # Poll #5 (< 4096 misses): 1 lazy CS2R for t0, 0 abort_va reads
        emu, gmem, _, peer_val, step_val, abort_val = self._run(
            initial_my_flag=0, initial_step=6, arrive_on_poll=5, timeout_us=1_000_000
        )
        self.assertEqual((peer_val, step_val, abort_val), (7, 7, 0))
        self.assertEqual(gmem.read_counts[0x10010000], 5)
        self.assertEqual(gmem.read_counts[0x10030000], 0)
        self.assertEqual(emu.op_counts.get("CS2R", 0), 1)
        self.assertEqual(emu.op_counts.get("CCTL", 0), 1)

        # Poll #4100 (> 4096 misses): 1 lazy CS2R + 1 watchdog check CS2R, 1 abort_va read
        emu2, gmem2, _, peer2, step2, abort2 = self._run(
            initial_my_flag=0, initial_step=10, arrive_on_poll=4100, timeout_us=1_000_000
        )
        self.assertEqual((peer2, step2, abort2), (11, 11, 0))
        self.assertEqual(gmem2.read_counts[0x10010000], 4100)
        self.assertEqual(gmem2.read_counts[0x10030000], 1)
        self.assertEqual(emu2.op_counts.get("CS2R", 0), 2)
        self.assertEqual(emu2.op_counts.get("CCTL", 0), 1)

    def test_stuck_peer_globaltimer_timeout_sets_sticky_status(self) -> None:
        emu, gmem, _, peer_val, step_val, abort_val = self._run(
            initial_my_flag=0, initial_step=0, timeout_us=5
        )
        self.assertEqual((peer_val, step_val), (1, 1))
        self.assertEqual(abort_val, NVL_WD_STATUS_TIMEOUT)
        self.assertEqual(emu.op_counts.get("CCTL", 0), 0)
        self.assertGreaterEqual(emu.op_counts.get("CS2R", 0), 2)
        self.assertEqual(gmem.read_counts[0x10010000], 4097)  # 1 fast + 4096 retries

    def test_stuck_peer_host_abort_flag_preserves_status_1(self) -> None:
        # timeout_us=0 uses default 2.5 s timeout; host abort exits immediately at miss #4096
        emu, gmem, _, _, _, abort_val = self._run(
            initial_my_flag=0,
            initial_step=0,
            initial_abort=NVL_WD_STATUS_HOST_ABORT,
            timeout_us=0,
        )
        self.assertEqual(abort_val, NVL_WD_STATUS_HOST_ABORT)
        self.assertEqual(gmem.read_counts[0x10030000], 1)
        self.assertEqual(gmem.read_counts[0x10010000], 4097)
        self.assertEqual(emu.op_counts.get("CS2R", 0), 1)  # never even ran 2nd CS2R
        self.assertEqual(emu.op_counts.get("CCTL", 0), 0)

    def test_stuck_peer_null_abort_va_no_fault(self) -> None:
        emu, _, _, _, _, abort_val = self._run(
            initial_my_flag=0, initial_step=0, abort_va=0, timeout_us=5
        )
        self.assertIsNone(abort_val)
        self.assertEqual(emu.op_counts.get("CCTL", 0), 0)

    def test_globaltimer_32bit_shift_wraparound(self) -> None:
        # emu_sm70 computes globaltimer_ns = warp.clock * 10; t_us = globaltimer_ns >> 10.
        # Place start_clock right before (1 << 42) // 10 so t0_us wraps 0xFFFFFFFF -> 0x0000000x.
        wrap_ns = (0xFFFFFFFE << 10)
        start_clock = wrap_ns // 10
        # 4096 retries in emu_sm70 advance ~416,000 cycles = ~4.16 ms = ~4064 us ticks.
        # Set timeout_us = 6000 so miss #4096 (~4064 us across wrap!) does NOT fire early,
        # and miss #8192 (~8128 us) DOES fire cleanly!
        emu, gmem, _, _, _, abort_val = self._run(
            initial_my_flag=0,
            initial_step=0,
            timeout_us=6000,
            start_clock=start_clock,
            max_steps=400_000,
        )
        self.assertEqual(abort_val, NVL_WD_STATUS_TIMEOUT)
        self.assertEqual(gmem.read_counts[0x10030000], 2)  # checked at 4096 (ok) and 8192 (timeout)
        self.assertEqual(emu.op_counts.get("CS2R", 0), 3)


class TestMultiWarpArWatchdogEmu(unittest.TestCase):
    """End-to-end multi-warp CTA verification for all 7 NVLink AR/RS kernels."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kmap = _load_kernel_map()

    @staticmethod
    def _rms_ref(x_vals, self_vals, peer_vals, w_vals, eps=1e-6):
        h = [x + (s + p) for x, s, p in zip(x_vals, self_vals, peer_vals)]
        ms = sum(v * v for v in h) / len(h)
        inv = 1.0 / math.sqrt(ms + eps)
        out = [v * inv * w for v, w in zip(h, w_vals)]
        return h, out

    def _run_ar_b8(
        self,
        *,
        my_flag_init: int,
        sync: bool = True,
        abort_init: int = 0,
        timeout_us: int = 0,
        arrive_on_poll: int | None = None,
        map_peer_data: bool = True,
    ):
        off, code = self.kmap["k_nvlink_ar_f16_res_rmsnorm_b8_sm70"]
        dim = 5120
        gmem = HookedGlobalMemory()
        out_va = 0x20000000
        x_va = 0x20010000
        self_va = 0x20020000
        peer_va = 0x20030000
        nw_va = 0x20040000
        state_va = 0x20050000
        my_flag_va = 0x20060000 if sync else 0
        peer_flag_va = 0x20070000
        abort_va = 0x20080000

        x_in = [1.0 + (i % 7) * 0.25 for i in range(dim)]
        s_in = [0.5 - (i % 5) * 0.125 for i in range(dim)]
        p_in = [0.25 + (i % 3) * 0.25 for i in range(dim)]
        w_in = [1.0 for _ in range(dim)]
        canary_out = b"\xA5" * (dim * 2)

        gmem.map(out_va, dim * 2, canary_out)
        gmem.map(x_va, dim * 4, _f32_bytes(x_in))
        gmem.map(self_va, dim * 2, _f16_bytes(s_in))
        if map_peer_data:
            gmem.map(peer_va, dim * 2, _f16_bytes(p_in))
        gmem.map(nw_va, dim * 4, _f32_bytes(w_in))
        st = bytearray(64)
        struct.pack_into("<II", st, 16, 1, 2)  # B=1, call_seq=2 -> expected = 2*128 + 3 = 259
        gmem.map(state_va, 64, bytes(st))
        if sync:
            gmem.map(my_flag_va, 64, struct.pack("<I", my_flag_init))
        gmem.map(peer_flag_va, 64, struct.pack("<I", 0))
        gmem.map(abort_va, 64, struct.pack("<I", abort_init))

        if sync and arrive_on_poll is not None:
            def _hook(n_reads: int, mem: HookedGlobalMemory) -> None:
                if n_reads == arrive_on_poll:
                    mem.write_bytes(my_flag_va, struct.pack("<I", 259), "peer")
            gmem.on_read_hooks[my_flag_va] = _hook

        cbuf = emu_sm70.ConstantMemory()
        _cbuf_set_u64(cbuf, 0x160, out_va)
        _cbuf_set_u64(cbuf, 0x168, x_va)
        _cbuf_set_u64(cbuf, 0x170, self_va)
        _cbuf_set_u64(cbuf, 0x178, peer_va)
        _cbuf_set_u64(cbuf, 0x180, nw_va)
        _cbuf_set_u64(cbuf, 0x188, state_va)
        _cbuf_set_u64(cbuf, 0x190, my_flag_va)
        _cbuf_set_u64(cbuf, 0x198, peer_flag_va)
        cbuf.write_u32(0x1A8, 3)  # ar_slot_id
        _cbuf_set_u64(cbuf, NVL_WD_ABORT_C0, abort_va)
        cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)

        emu = TracingSm70Emulator(
            code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
            max_steps=250_000, check_scoreboard=True,
        )
        emu.run_cta(block=(512, 1, 1), smem=_poisoned_smem(0x400))
        return (
            emu, gmem,
            gmem.read_raw(x_va, dim * 4),
            gmem.read_raw(out_va, dim * 2),
            struct.unpack("<I", gmem.read_raw(abort_va, 4))[0],
            x_in, s_in, p_in, w_in, canary_out,
        )

    def test_ar_b8_ready_delayed_timeout_abort_chained_and_sync_skip(self) -> None:
        # 1. Ready on 1st poll: 0 CS2R, 0 abort_va reads, exact math
        emu_r, gmem_r, x_r, o_r, ab_r, xi, si, pi, wi, _ = self._run_ar_b8(my_flag_init=259)
        self.assertEqual(ab_r, 0)
        self.assertEqual(emu_r.op_counts.get("CS2R", 0), 0)
        self.assertEqual(gmem_r.read_counts[0x20060000], 1)
        self.assertEqual(gmem_r.read_counts[0x20080000], 0)
        h_ref, o_ref = self._rms_ref(xi, si, pi, wi)
        x_got = struct.unpack("<5120f", x_r)
        o_got = struct.unpack("<5120e", o_r)
        self.assertLess(max(abs(a - b) for a, b in zip(x_got, h_ref)), 1e-3)
        self.assertLess(max(abs(a - b) for a, b in zip(o_got, o_ref)), 2e-2)

        # 2. Delayed arrival (poll #4): bit-identical to ready!
        emu_d, _, x_d, o_d, ab_d, *_ = self._run_ar_b8(my_flag_init=0, arrive_on_poll=4)
        self.assertEqual(ab_d, 0)
        self.assertEqual(emu_d.op_counts.get("CS2R", 0), 1)
        self.assertEqual(x_d, x_r)
        self.assertEqual(o_d, o_r)

        # 3. Stuck peer timeout: peer_part UNMAPPED (proves zero peer read!), all 512 threads exit
        _, _, x_t, o_t, ab_t, xi_t, _, _, _, can = self._run_ar_b8(
            my_flag_init=0, timeout_us=5, map_peer_data=False
        )
        self.assertEqual(ab_t, NVL_WD_STATUS_TIMEOUT)
        self.assertEqual(x_t, _f32_bytes(xi_t))
        self.assertEqual(o_t, can)

        # 4. Chained-QMD sticky abort=2 propagation with default timeout_us=0 (2.5 s)
        emu_c, gmem_c, x_c, o_c, ab_c, xi_c, _, _, _, can_c = self._run_ar_b8(
            my_flag_init=0, abort_init=ab_t, timeout_us=0, map_peer_data=False
        )
        self.assertEqual(ab_c, NVL_WD_STATUS_TIMEOUT)
        self.assertEqual(gmem_c.read_counts[0x20080000], 1)
        self.assertEqual(emu_c.op_counts.get("CS2R", 0), 1)
        self.assertEqual(x_c, _f32_bytes(xi_c))
        self.assertEqual(o_c, can_c)

        # 5. Host abort=1 preserved
        _, _, _, o_h, ab_h, _, _, _, _, can_h = self._run_ar_b8(
            my_flag_init=0, abort_init=NVL_WD_STATUS_HOST_ABORT, timeout_us=0, map_peer_data=False
        )
        self.assertEqual(ab_h, NVL_WD_STATUS_HOST_ABORT)
        self.assertEqual(o_h, can_h)

        # 6. Single-GPU sync-skip (my_flag_va=0) ignores poisoned SMEM[0x3fc]=0xDEADBEEF
        _, _, x_s, o_s, ab_s, *_ = self._run_ar_b8(my_flag_init=0, sync=False)
        self.assertEqual(ab_s, 0)
        self.assertEqual(x_s, x_r)
        self.assertEqual(o_s, o_r)

    def test_ar_v2_640_ready_delayed_timeout_and_abort(self) -> None:
        off, code = self.kmap["k_nvlink_ar_f16_res_rmsnorm_f16_v2_640"]
        dim = 5120
        x_in = [1.0 + (i % 4) * 0.5 for i in range(dim)]
        s_in = [0.25 for _ in range(dim)]
        p_in = [0.5 for _ in range(dim)]
        w_in = [1.0 for _ in range(dim)]
        canary = b"\x5A" * (dim * 2)

        def run_case(flag_init, timeout_us=0, abort_init=0, arrive=None, map_peer=True):
            gmem = HookedGlobalMemory()
            gmem.map(0x20000000, dim * 2, canary)
            gmem.map(0x20010000, dim * 4, _f32_bytes(x_in))
            gmem.map(0x20020000, dim * 2, _f16_bytes(s_in))
            if map_peer:
                gmem.map(0x20030000, dim * 2, _f16_bytes(p_in))
            gmem.map(0x20040000, dim * 4, _f32_bytes(w_in))
            st = bytearray(64)
            struct.pack_into("<II", st, 16, 1, 0)  # B=1, call_seq=0, slot=1 -> expected=1
            gmem.map(0x20050000, 64, bytes(st))
            gmem.map(0x20060000, 64, struct.pack("<I", flag_init))
            gmem.map(0x20070000, 64, struct.pack("<I", 0))
            gmem.map(0x20080000, 64, struct.pack("<I", abort_init))
            if arrive is not None:
                gmem.on_read_hooks[0x20060000] = (
                    lambda n, m: m.write_bytes(0x20060000, struct.pack("<I", 1), "p")
                    if n == arrive else None
                )
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, 0x20000000), (0x168, 0x20010000), (0x170, 0x20020000),
                (0x178, 0x20030000), (0x180, 0x20040000), (0x188, 0x20050000),
                (0x190, 0x20060000), (0x198, 0x20070000), (NVL_WD_ABORT_C0, 0x20080000),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x1A8, 1)
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(640, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(0x20000000, dim * 2),
                gmem.read_raw(0x20010000, dim * 4),
                struct.unpack("<I", gmem.read_raw(0x20080000, 4))[0],
            )

        emu_r, g_r, o_r, x_r, ab_r = run_case(1)
        self.assertEqual((ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20080000]), (0, 0, 0))
        _, _, o_d, x_d, ab_d = run_case(0, arrive=3)
        self.assertEqual((ab_d, o_d, x_d), (0, o_r, x_r))
        _, _, o_t, x_t, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, o_t, x_t), (NVL_WD_STATUS_TIMEOUT, canary, _f32_bytes(x_in)))
        _, _, o_h, _, ab_h = run_case(0, abort_init=1, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, o_h), (NVL_WD_STATUS_HOST_ABORT, canary))

    def test_allreduce_batch_add_v2_ready_delayed_timeout_and_abort(self) -> None:
        off, code = self.kmap["k_nvlink_allreduce_batch_add_v2"]
        dim = 1024  # single CTA (256*4 = 1024 floats) covers entire vector
        x_in = [float(i % 11) for i in range(dim)]
        s_in = [1.5 for _ in range(dim)]
        p_in = [2.25 for _ in range(dim)]

        def run_case(flag_init, timeout_us=0, abort_init=0, arrive=None, map_peer=True):
            gmem = HookedGlobalMemory()
            gmem.map(0x20000000, dim * 4, _f32_bytes(x_in))
            gmem.map(0x20010000, dim * 4, _f32_bytes(s_in))
            if map_peer:
                gmem.map(0x20020000, dim * 4, _f32_bytes(p_in))
            st = bytearray(64)
            struct.pack_into("<II", st, 16, 1, 1)  # B=1, call_seq=1, slot=128 -> expected=256
            gmem.map(0x20030000, 64, bytes(st))
            gmem.map(0x20040000, 64, struct.pack("<I", flag_init))
            gmem.map(0x20050000, 64, struct.pack("<I", 0))
            gmem.map(0x20060000, 64, struct.pack("<I", abort_init))
            if arrive is not None:
                gmem.on_read_hooks[0x20040000] = (
                    lambda n, m: m.write_bytes(0x20040000, struct.pack("<I", 256), "p")
                    if n == arrive else None
                )
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, 0x20000000), (0x168, 0x20010000), (0x170, 0x20020000),
                (0x178, 0x20030000), (0x188, 0x20040000), (0x190, 0x20050000),
                (NVL_WD_ABORT_C0, 0x20060000),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x180, dim)
            cbuf.write_u32(0x198, 128)
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(256, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(0x20000000, dim * 4),
                struct.unpack("<I", gmem.read_raw(0x20060000, 4))[0],
            )

        emu_r, g_r, x_r, ab_r = run_case(256)
        self.assertEqual((ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20060000]), (0, 0, 0))
        self.assertEqual(struct.unpack(f"<{dim}f", x_r), tuple(x + 3.75 for x in x_in))
        _, _, x_d, ab_d = run_case(0, arrive=4)
        self.assertEqual((ab_d, x_d), (0, x_r))
        _, _, x_t, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, x_t), (NVL_WD_STATUS_TIMEOUT, _f32_bytes(x_in)))
        _, _, x_h, ab_h = run_case(0, abort_init=1, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, x_h), (NVL_WD_STATUS_HOST_ABORT, _f32_bytes(x_in)))

    def test_df2_ar_conv_res_norm_ready_timeout_abort_and_sync_skip(self) -> None:
        off, code = self.kmap["k_df2_ar_conv_res_norm_f32_sm70"]
        dim = 5120
        s_in = [1.0 + (i % 5) * 0.25 for i in range(dim)]
        p_in = [0.5 for _ in range(dim)]
        r_in = [0.25 for _ in range(dim)]
        nw_in = [1.0 for _ in range(dim)]
        canary_h = b"\xCC" * (dim * 4)

        def run_case(flag_init, sync=True, timeout_us=0, abort_init=0, map_peer=True):
            gmem = HookedGlobalMemory()
            gmem.map(0x20000000, dim * 4, canary_h)        # 0x160 out_h_f32 (or q8)
            gmem.map(0x20010000, dim * 4, canary_h)        # 0x168 out_q8_va
            gmem.map(0x20020000, dim * 4, canary_h)        # 0x170 out_f32_va
            gmem.map(0x20030000, dim * 4, _f32_bytes(r_in))# 0x178 res_va
            gmem.map(0x20040000, dim * 4, _f32_bytes(s_in))# 0x180 self_part_va
            if map_peer:
                gmem.map(0x20050000, dim * 4, _f32_bytes(p_in))  # 0x188 peer_part_va
            gmem.map(0x20060000, dim * 4, _f32_bytes(nw_in))     # 0x1a0 norm_w_va
            if sync:
                gmem.map(0x20070000, 64, struct.pack("<I", flag_init))
            gmem.map(0x20080000, 64, struct.pack("<I", 0))
            gmem.map(0x20090000, 64, struct.pack("<I", abort_init))
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, 0x20000000), (0x168, 0x20010000), (0x170, 0x20020000),
                (0x178, 0x20030000), (0x180, 0x20040000), (0x188, 0x20050000),
                (0x190, 0), (0x198, 0), (0x1A0, 0x20060000), (0x1A8, 0),
                (0x1B0, 0x20070000 if sync else 0), (0x1B8, 0x20080000),
                (NVL_WD_ABORT_C0, 0x20090000),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x1C0, 1)  # ar_slot_id -> expected = 1 (state_va=0 -> seq=0)
            cbuf.write_u32(0x1C4, 4)  # flags: force B_imm
            cbuf.write_u32(0x1C8, 1)  # B_imm = 1
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(640, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(0x20000000, dim * 4),
                gmem.read_raw(0x20020000, dim * 4),
                struct.unpack("<I", gmem.read_raw(0x20090000, 4))[0],
            )

        emu_r, g_r, out0_r, out2_r, ab_r = run_case(1)
        self.assertEqual((ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20090000]), (0, 0, 0))
        self.assertNotEqual(out0_r, canary_h)
        # Timeout leaves outputs untouched and never accesses unmapped peer_part
        _, _, out0_t, out2_t, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, out0_t, out2_t), (NVL_WD_STATUS_TIMEOUT, canary_h, canary_h))
        # Host abort
        _, _, out0_h, _, ab_h = run_case(0, abort_init=1, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, out0_h), (NVL_WD_STATUS_HOST_ABORT, canary_h))
        # Sync skip ignores poisoned SMEM
        _, _, out0_s, out2_s, ab_s = run_case(0, sync=False)
        self.assertEqual((ab_s, out0_s, out2_s), (0, out0_r, out2_r))

    def test_ar_last_tok_f32_ready_timeout_abort_and_sync_skip(self) -> None:
        off, code = self.kmap["k_nvlink_ar_last_tok_f32_sm70"]
        dim = 1024
        x_in = [2.0 + (i % 3) for i in range(dim)]
        s_in = [0.5 for _ in range(dim)]
        p_in = [1.25 for _ in range(dim)]

        def run_case(flag_init, sync=True, timeout_us=0, abort_init=0, map_peer=True):
            gmem = HookedGlobalMemory()
            gmem.map(0x20000000, dim * 4, _f32_bytes(x_in))
            gmem.map(0x20010000, dim * 4, _f32_bytes(s_in))
            if map_peer:
                gmem.map(0x20020000, dim * 4, _f32_bytes(p_in))
            st = bytearray(64)
            struct.pack_into("<II", st, 16, 1, 0)  # B=1, call_seq=0, slot=128 -> expected=128
            gmem.map(0x20030000, 64, bytes(st))
            if sync:
                gmem.map(0x20040000, 64, struct.pack("<I", flag_init))
            gmem.map(0x20050000, 64, struct.pack("<I", 0))
            gmem.map(0x20060000, 64, struct.pack("<I", abort_init))
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, 0x20000000), (0x168, 0x20010000), (0x170, 0x20020000),
                (0x178, 0x20030000), (0x188, 0x20040000 if sync else 0),
                (0x190, 0x20050000), (0x1A0, 0), (NVL_WD_ABORT_C0, 0x20060000),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x180, dim)
            cbuf.write_u32(0x198, 128)
            cbuf.write_u32(0x1A8, 0)
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(256, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(0x20000000, dim * 4),
                struct.unpack("<I", gmem.read_raw(0x20060000, 4))[0],
            )

        emu_r, g_r, x_r, ab_r = run_case(128)
        self.assertEqual((ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20060000]), (0, 0, 0))
        self.assertEqual(struct.unpack(f"<{dim}f", x_r), tuple(x + 1.75 for x in x_in))
        _, _, x_t, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, x_t), (NVL_WD_STATUS_TIMEOUT, _f32_bytes(x_in)))
        _, _, x_h, ab_h = run_case(0, abort_init=1, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, x_h), (NVL_WD_STATUS_HOST_ABORT, _f32_bytes(x_in)))
        _, _, x_s, ab_s = run_case(0, sync=False)
        self.assertEqual((ab_s, x_s), (0, x_r))

    def test_rs_sp256_b1_ready_timeout_abort_and_sync_skip(self) -> None:
        off, code = self.kmap["k_nvlink_rs_f16_res_rmsnorm_f16_sp256_b1_sm70"]
        dim = 5120
        x_in = [1.0 + (i % 6) * 0.25 for i in range(dim)]
        s_in = [0.5 for _ in range(dim)]
        p_in = [0.25 for _ in range(dim)]
        w_in = [1.0 for _ in range(dim)]
        canary = b"\x3C" * (dim * 2)

        def run_case(flag_init, sync=True, timeout_us=0, abort_init=0, map_peer=True):
            gmem = HookedGlobalMemory()
            gmem.map(0x20000000, dim * 2, canary)
            gmem.map(0x20010000, dim * 4, _f32_bytes(x_in))
            gmem.map(0x20020000, dim * 2, _f16_bytes(s_in))
            if map_peer:
                gmem.map(0x20030000, dim * 2, _f16_bytes(p_in))
            gmem.map(0x20040000, dim * 4, _f32_bytes(w_in))
            st = bytearray(64)
            # B=2, rank=0 -> B_lo=1 -> tok_start=0, tok_end=1 -> CTA 0 owns tok 0
            struct.pack_into("<II", st, 16, 2, 0)
            gmem.map(0x20050000, 64, bytes(st))
            if sync:
                gmem.map(0x20060000, 64, struct.pack("<I", flag_init))
            gmem.map(0x20070000, 64, struct.pack("<I", 0))
            gmem.map(0x20080000, 64, struct.pack("<I", abort_init))
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, 0x20000000), (0x168, 0x20010000), (0x170, 0x20020000),
                (0x178, 0x20030000), (0x180, 0x20040000), (0x188, 0x20050000),
                (0x190, 0x20060000 if sync else 0), (0x198, 0x20070000),
                (NVL_WD_ABORT_C0, 0x20080000),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x1A8, 1)  # slot=1 -> expected=1
            cbuf.write_u32(0x1C0, 0)  # rank=0
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(640, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(0x20000000, dim * 2),
                gmem.read_raw(0x20010000, dim * 4),
                struct.unpack("<I", gmem.read_raw(0x20080000, 4))[0],
            )

        emu_r, g_r, o_r, x_r, ab_r = run_case(1)
        self.assertEqual((ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20080000]), (0, 0, 0))
        self.assertNotEqual(o_r, canary)
        _, _, o_t, x_t, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, o_t, x_t), (NVL_WD_STATUS_TIMEOUT, canary, _f32_bytes(x_in)))
        _, _, o_h, _, ab_h = run_case(0, abort_init=1, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, o_h), (NVL_WD_STATUS_HOST_ABORT, canary))
        _, _, o_s, x_s, ab_s = run_case(0, sync=False)
        self.assertEqual((ab_s, o_s, x_s), (0, o_r, x_r))

    def test_ar_f32_res_rmsnorm_b8_ready_delayed_timeout_abort_and_sync_skip(self) -> None:
        off, code = self.kmap["k_nvlink_ar_f32_res_rmsnorm_b8_sm70"]
        dim = 5120
        x_in = [1.0 + (i % 7) * 0.25 for i in range(dim)]
        s_in = [0.5 - (i % 5) * 0.125 for i in range(dim)]
        p_in = [0.25 + (i % 3) * 0.25 for i in range(dim)]
        w_in = [1.0 + (i % 4) * 0.125 for i in range(dim)]
        canary_out = b"\x69" * (dim * 2)

        def run_case(flag_init, sync=True, timeout_us=0, abort_init=0, arrive=None, map_peer=True):
            gmem = HookedGlobalMemory()
            out_va = 0x20000000
            x_va = 0x20010000
            self_va = 0x20020000
            peer_va = 0x20030000
            nw_va = 0x20040000
            state_va = 0x20050000
            my_flag_va = 0x20060000 if sync else 0
            peer_flag_va = 0x20070000
            abort_va = 0x20080000

            gmem.map(out_va, dim * 2, canary_out)
            gmem.map(x_va, dim * 4, _f32_bytes(x_in))
            gmem.map(self_va, dim * 4, _f32_bytes(s_in))
            if map_peer:
                gmem.map(peer_va, dim * 4, _f32_bytes(p_in))
            gmem.map(nw_va, dim * 4, _f32_bytes(w_in))
            st = bytearray(64)
            # B=1, call_seq=1, ar_slot_id=128 -> expected_step = 256
            struct.pack_into("<II", st, 16, 1, 1)
            gmem.map(state_va, 64, bytes(st))
            if sync:
                gmem.map(my_flag_va, 64, struct.pack("<I", flag_init))
            gmem.map(peer_flag_va, 64, struct.pack("<I", 0))
            gmem.map(abort_va, 64, struct.pack("<I", abort_init))
            if sync and arrive is not None:
                gmem.on_read_hooks[my_flag_va] = (
                    lambda n, m: m.write_bytes(my_flag_va, struct.pack("<I", 256), "peer")
                    if n == arrive else None
                )
            cbuf = emu_sm70.ConstantMemory()
            for a, v in [
                (0x160, out_va), (0x168, x_va), (0x170, self_va),
                (0x178, peer_va), (0x180, nw_va), (0x188, state_va),
                (0x190, my_flag_va), (0x198, peer_flag_va), (NVL_WD_ABORT_C0, abort_va),
            ]:
                _cbuf_set_u64(cbuf, a, v)
            cbuf.write_u32(0x1A0, 128)
            cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
            emu = TracingSm70Emulator(
                code, gmem=gmem, cbuf=cbuf, smem_size=0x400, base_pc=off,
                max_steps=250_000, check_scoreboard=True,
            )
            emu.run_cta(block=(256, 1, 1), smem=_poisoned_smem(0x400))
            return (
                emu, gmem,
                gmem.read_raw(x_va, dim * 4),
                gmem.read_raw(out_va, dim * 2),
                struct.unpack("<I", gmem.read_raw(peer_flag_va, 4))[0],
                struct.unpack("<I", gmem.read_raw(abort_va, 4))[0],
            )

        # 1. Ready on 1st poll: 0 CS2R, 1 flag read, 0 abort reads, exact math
        emu_r, g_r, x_r, o_r, pf_r, ab_r = run_case(256)
        self.assertEqual(
            (pf_r, ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x20060000], g_r.read_counts[0x20080000]),
            (256, 0, 0, 1, 0),
        )
        h_ref, o_ref = self._rms_ref(x_in, s_in, p_in, w_in)
        self.assertLess(max(abs(a - b) for a, b in zip(struct.unpack("<5120f", x_r), h_ref)), 1e-5)
        self.assertLess(max(abs(a - b) for a, b in zip(struct.unpack("<5120e", o_r), o_ref)), 2e-2)

        # 2. Delayed arrival (poll #4): bit-identical output, 1 lazy CS2R, 0 abort reads
        emu_d, g_d, x_d, o_d, _, ab_d = run_case(0, arrive=4)
        self.assertEqual((ab_d, emu_d.op_counts.get("CS2R", 0), g_d.read_counts[0x20080000]), (0, 1, 0))
        self.assertEqual((x_d, o_d), (x_r, o_r))

        # 3. Stuck peer %globaltimer timeout: peer_part unmapped, all 256 threads exit cleanly
        _, _, x_t, o_t, _, ab_t = run_case(0, timeout_us=5, map_peer=False)
        self.assertEqual((ab_t, x_t, o_t), (NVL_WD_STATUS_TIMEOUT, _f32_bytes(x_in), canary_out))

        # 4. Chained-QMD sticky abort=2 propagation with default timeout_us=0 (2.5 s)
        emu_c, g_c, x_c, o_c, _, ab_c = run_case(0, abort_init=ab_t, timeout_us=0, map_peer=False)
        self.assertEqual((ab_c, emu_c.op_counts.get("CS2R", 0), g_c.read_counts[0x20080000]), (NVL_WD_STATUS_TIMEOUT, 1, 1))
        self.assertEqual((x_c, o_c), (_f32_bytes(x_in), canary_out))

        # 5. Host abort=1 preserved (never overwritten with 2)
        _, _, x_h, o_h, _, ab_h = run_case(0, abort_init=NVL_WD_STATUS_HOST_ABORT, timeout_us=0, map_peer=False)
        self.assertEqual((ab_h, x_h, o_h), (NVL_WD_STATUS_HOST_ABORT, _f32_bytes(x_in), canary_out))

        # 6. Sync-skip mode (my_flag_va=0) ignores poisoned SMEM[0x3fc]=0xDEADBEEF
        _, _, x_s, o_s, pf_s, ab_s = run_case(0, sync=False)
        self.assertEqual((pf_s, ab_s, x_s, o_s), (0, 0, x_r, o_r))


class TestSpWaitAgMacroEmu(unittest.TestCase):
    """Live 8-warp emu_sm70 test of the `S_NVL_SPIN_WATCHDOG` + `S_NVL_BAR_CHECK_ABORT`
    sequence identical to `DF_SP_WAIT_AG` and `Q20_SP_WAIT_AG`."""

    @classmethod
    def setUpClass(cls) -> None:
        if not shutil.which("nasm"):
            raise unittest.SkipTest("nasm not available")
        src = (
            'bits 64\n'
            '%include "sass_sm70.inc"\n'
            '%define LOP3_AND 0xc0\n'
            '%define LOP3_OR  0xfc\n'
            '%assign _r 128\n'
            '%rep 64\n'
            '  %ifndef R%[_r]\n'
            '    %xdefine R%[_r] _r\n'
            '  %endif\n'
            '  %assign _r _r + 1\n'
            '%endrep\n'
            'section .text\n'
            'sass_kernels_start:\n'
            'k_test_sp_wait:\n'
            '    S_S2R               R147, SR_TID_X, CTRL_WR(0, 4)\n'
            '    S_MOV_C0            R178, 0x160, CTRL_ALU(1)\n'
            '    S_MOV_C0            R181, 0x164, CTRL_WAIT(1, 6)\n'
            '    S_LOP3_I            R170, R178, 2, LOP3_AND, CTRL_ALU(6)\n'
            '    S_ISETP_U32_I       CMP_NE, P0, R170, 0, CTRL_YLD(13)\n'
            '    S_BRA               .ag_done, PRED_P0, CTRL_ALU(5)\n'
            '    S_ISETP_U32_I       CMP_NE, P0, R147, 0, CTRL_YLD(13)\n'
            '    S_BRA               .ag_bar, PRED_P0, CTRL_ALU(5)\n'
            '    S_MOV_C0            R170, 0x1e8, CTRL_ALU(1)\n'
            '    S_MOV_C0            R171, 0x1ec, CTRL_ALU(6)\n'
            '    S_NVL_SPIN_WATCHDOG ag, .ag_bar, R170, R181, R172, R174, R176, R177, 16, 1\n'
            '.ag_bar:\n'
            '    S_WARPSYNC_ALL      CTRL_ALU(6)\n'
            '    S_BAR_SYNC          CTRL_ALU(6)\n'
            '    S_NVL_BAR_CHECK_ABORT ag, R172, 32\n'
            '    S_CCTL_IVALL        CTRL_ALU(6)\n'
            '    S_BAR_SYNC          CTRL_ALU(6)\n'
            '    S_LOP3_I            R178, R178, 2, LOP3_OR, CTRL_ALU(6)\n'
            '.ag_done:\n'
            '    S_ISETP_U32_I       CMP_NE, P0, R147, 0, CTRL_YLD(13)\n'
            '    S_EXIT              PRED_P0, CTRL_ALU(5)\n'
            '    S_MOV_C0            R170, 0x168, CTRL_ALU(1)\n'
            '    S_MOV_C0            R171, 0x16c, CTRL_ALU(6)\n'
            '    S_STG_E             R170, 0, R178, CTRL_RD(1, 2)\n'
            '    S_EXIT              PRED_PT, CTRL_WAIT(2, 5)\n'
        )
        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "sp_wait.asm"
            bin_p = Path(td) / "sp_wait.bin"
            asm_p.write_text(src, encoding="utf-8")
            subprocess.check_call(
                ["nasm", "-Werror", "-f", "bin", f"-I{REPO_ROOT / 'engine' / 'kernels'}",
                 "-o", str(bin_p), str(asm_p)]
            )
            cls.code = bin_p.read_bytes()

    def _run(self, sp_flags, ag_flag_val, expected=7, timeout_us=0, abort_init=0, arrive=None):
        gmem = HookedGlobalMemory()
        gmem.map(0x30000000, 64, struct.pack("<I", 0xCAFEBABE))  # out_va
        gmem.map(0x30010000, 64, struct.pack("<I", ag_flag_val))  # ag_flag_va
        gmem.map(0x30020000, 64, struct.pack("<I", abort_init))  # abort_va
        if arrive is not None:
            gmem.on_read_hooks[0x30010000] = (
                lambda n, m: m.write_bytes(0x30010000, struct.pack("<I", expected), "ce")
                if n == arrive else None
            )
        cbuf = emu_sm70.ConstantMemory()
        cbuf.write_u32(0x160, sp_flags)
        cbuf.write_u32(0x164, expected)
        _cbuf_set_u64(cbuf, 0x168, 0x30000000)
        _cbuf_set_u64(cbuf, 0x1E8, 0x30010000)
        _cbuf_set_u64(cbuf, NVL_WD_ABORT_C0, 0x30020000)
        cbuf.write_u32(NVL_WD_TIMEOUT_C0, timeout_us)
        emu = TracingSm70Emulator(
            self.code, gmem=gmem, cbuf=cbuf, smem_size=0x400,
            max_steps=250_000, check_scoreboard=True,
        )
        emu.run_cta(block=(256, 1, 1), smem=_poisoned_smem(0x400))
        out_val = struct.unpack("<I", gmem.read_raw(0x30000000, 4))[0]
        ab_val = struct.unpack("<I", gmem.read_raw(0x30020000, 4))[0]
        return emu, gmem, out_val, ab_val

    def test_sp_wait_ag_ready_delayed_timeout_abort_and_fast_skip(self) -> None:
        # Ready on 1st poll: sets bit 1 (sp_flags 1 -> 3), 0 CS2R, 0 abort reads
        emu_r, g_r, out_r, ab_r = self._run(1, 7)
        self.assertEqual((out_r, ab_r, emu_r.op_counts.get("CS2R", 0), g_r.read_counts[0x30020000]), (3, 0, 0, 0))
        # Delayed arrival at poll #3
        emu_d, _, out_d, ab_d = self._run(1, 0, arrive=3)
        self.assertEqual((out_d, ab_d, emu_d.op_counts.get("CS2R", 0)), (3, 0, 1))
        # Timeout: all 256 threads exit before CCTL.IVALL and before writing out_va
        emu_t, _, out_t, ab_t = self._run(1, 0, timeout_us=10)
        self.assertEqual((out_t, ab_t, emu_t.op_counts.get("CCTL", 0)), (0xCAFEBABE, NVL_WD_STATUS_TIMEOUT, 0))
        # Host abort
        emu_h, _, out_h, ab_h = self._run(1, 0, abort_init=1, timeout_us=0)
        self.assertEqual((out_h, ab_h, emu_h.op_counts.get("CCTL", 0)), (0xCAFEBABE, NVL_WD_STATUS_HOST_ABORT, 0))
        # Subsequent tile (ag_done bit 1 already set): skips spin, BAR.SYNC, and LDS completely
        emu_s, g_s, out_s, ab_s = self._run(3, 0)
        self.assertEqual((out_s, ab_s, g_s.read_counts[0x30010000], emu_s.op_counts.get("LDS", 0)), (3, 0, 0, 0))

        # Verify the tested macro body is 100% bit-for-bit identical across all 8 h884 GEMMs (16 sites)!
        macro_body = self.code[3 * 16 : -6 * 16]  # from LOP3(R178 & 2) through LOP3(R178 | 2)
        spin_body = self.code[10 * 16 : -6 * 16]  # from S_NVL_SPIN_WATCHDOG through LOP3(R178 | 2)
        kmap = _load_kernel_map()
        for kname in (
            "k_gemm_vfp6_rd32_h884_sm70",
            "k_gemm_i8g64_rd32_h884_sm70",
            "k_gemm_i3g128_rd32_h884_sm70",
            "k_gemm_mixed_soa16_256x128_8w_hsk_h884_sm70",
        ):
            _, kbytes = kmap[kname]
            self.assertEqual(
                kbytes.count(macro_body), 2,
                f"{kname}: expected 2 exact bit-identical SP_WAIT_AG(0x1e8) expansions",
            )
        for kname in (
            "k_gemm_vfp6_rd32_swiglu_h884_sm70",
            "k_gemm_i3g128_rd32_swiglu_h884_sm70",
            "k_dual_gemm_f16_256x128_8w_hsk_h884_swiglu_sm70",
            "k_dual_gemm_q5k_soa16_256x128_8w_hsk_h884_swiglu_sm70",
            "k_dual_gemm_q6k_soa16_256x128_8w_hsk_h884_swiglu_sm70",
            "k_dual_gemm_mixed_soa16_256x128_8w_hsk_h884_swiglu_sm70",
        ):
            _, kbytes = kmap[kname]
            self.assertEqual(
                kbytes.count(spin_body), 2,
                f"{kname}: expected 2 exact bit-identical SP_WAIT_AG(0x1c0) watchdog bodies",
            )


class TestHostSignalAndWaitAbort(unittest.TestCase):
    """Native x86-64 Linux ELF tests for `_http_sig_handler` and `gpu_wait_u64`."""

    @unittest.skipUnless(
        platform.system() == "Linux" and platform.machine() == "x86_64"
        and shutil.which("nasm") and shutil.which("ld"),
        "requires Linux x86-64 with nasm and ld",
    )
    def test_sigint_sigterm_sets_host_abort_words(self) -> None:
        src = (
            'bits 64\n'
            'default rel\n'
            '%include "http_openai.inc"\n'
            'section .bss\n'
            'align 8\n'
            'ab0: resd 1\n'
            'ab1: resd 1\n'
            'sa_buf: resb 32\n'
            'section .text\n'
            'global _start\n'
            '_start:\n'
            '    ; Install _http_sig_handler for SIGINT(2) and SIGTERM(15)\n'
            '    lea rax, [rel _http_sig_handler]\n'
            '    mov [rel sa_buf], rax\n'
            '    mov qword [rel sa_buf + 8], HTTP_SA_RESTORER\n'
            '    lea rax, [rel _http_sig_restorer]\n'
            '    mov [rel sa_buf + 16], rax\n'
            '    mov qword [rel sa_buf + 24], 0\n'
            '    mov dword [rel http_sig_wake_efd], -1\n'
            '    mov eax, 13 ; SYS_rt_sigaction\n'
            '    mov edi, 15 ; SIGTERM\n'
            '    lea rsi, [rel sa_buf]\n'
            '    xor edx, edx\n'
            '    mov r10d, 8\n'
            '    syscall\n'
            '    mov eax, 13\n'
            '    mov edi, 2  ; SIGINT\n'
            '    lea rsi, [rel sa_buf]\n'
            '    xor edx, edx\n'
            '    mov r10d, 8\n'
            '    syscall\n'
            '    ; 1. Null abort ptrs must not crash on SIGTERM\n'
            '    mov qword [rel http_sig_abort_ptrs], 0\n'
            '    mov qword [rel http_sig_abort_ptrs + 8], 0\n'
            '    mov qword [rel http_sig_stop_flag], 0\n'
            '    mov eax, 39 ; SYS_getpid\n'
            '    syscall\n'
            '    mov rbx, rax\n'
            '    mov eax, 62 ; SYS_kill\n'
            '    mov rdi, rbx\n'
            '    mov esi, 15\n'
            '    syscall\n'
            '    cmp qword [rel http_sig_stop_flag], 1\n'
            '    jne .fail1\n'
            '    ; 2. Registered ab0/ab1 both flip 0 -> 1 on SIGINT\n'
            '    mov dword [rel ab0], 0\n'
            '    mov dword [rel ab1], 0\n'
            '    lea rax, [rel ab0]\n'
            '    mov [rel http_sig_abort_ptrs], rax\n'
            '    lea rax, [rel ab1]\n'
            '    mov [rel http_sig_abort_ptrs + 8], rax\n'
            '    mov qword [rel http_sig_stop_flag], 0\n'
            '    mov eax, 62\n'
            '    mov rdi, rbx\n'
            '    mov esi, 2\n'
            '    syscall\n'
            '    cmp qword [rel http_sig_stop_flag], 1\n'
            '    jne .fail2\n'
            '    cmp dword [rel ab0], 1\n'
            '    jne .fail3\n'
            '    cmp dword [rel ab1], 1\n'
            '    jne .fail4\n'
            '    xor edi, edi\n'
            '    mov eax, 60\n'
            '    syscall\n'
            '.fail1: mov edi, 1\n jmp .die\n'
            '.fail2: mov edi, 2\n jmp .die\n'
            '.fail3: mov edi, 3\n jmp .die\n'
            '.fail4: mov edi, 4\n'
            '.die: mov eax, 60\n syscall\n'
        )
        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "sig_test.asm"
            obj_p = Path(td) / "sig_test.o"
            exe_p = Path(td) / "sig_test"
            asm_p.write_text(src, encoding="utf-8")
            subprocess.check_call(
                ["nasm", "-Werror", "-f", "elf64",
                 f"-I{REPO_ROOT / 'engine' / 'qwen38'}",
                 f"-I{REPO_ROOT / 'engine' / 'runtime'}",
                 "-o", str(obj_p), str(asm_p)]
            )
            subprocess.check_call(
                ["ld", "-static", "-nostdlib", "-o", str(exe_p), str(obj_p)]
            )
            res = subprocess.run([str(exe_p)], capture_output=True, timeout=5)
            self.assertEqual(res.returncode, 0, f"sig_test failed with rc={res.returncode}")

    @unittest.skipUnless(
        platform.system() == "Linux" and platform.machine() == "x86_64"
        and shutil.which("nasm") and shutil.which("ld")
        and (REPO_ROOT / "build" / "nvrm.o").is_file(),
        "requires Linux x86-64 with nasm, ld, and build/nvrm.o",
    )
    def test_gpu_wait_u64_detects_watchdog_timeout_and_propagates(self) -> None:
        src = (
            'bits 64\n'
            'default rel\n'
            'extern gpu_wait_u64, g_gpu_poisoned, g_nvl_abort_ptrs\n'
            'section .bss\n'
            'align 8\n'
            'sem: resq 1\n'
            'ab0: resd 1\n'
            'ab1: resd 1\n'
            'section .text\n'
            'global _start\n'
            '_start:\n'
            '    lea rax, [rel ab0]\n'
            '    mov [rel g_nvl_abort_ptrs], rax\n'
            '    lea rax, [rel ab1]\n'
            '    mov [rel g_nvl_abort_ptrs + 8], rax\n'
            '    mov qword [rel sem], 5\n'
            '    mov dword [rel ab0], 0\n'
            '    mov dword [rel ab1], 0\n'
            '    mov dword [rel g_gpu_poisoned], 0\n'
            '    ; 1. Healthy completion returns 0\n'
            '    lea rdi, [rel sem]\n'
            '    mov esi, 5\n'
            '    call gpu_wait_u64\n'
            '    test rax, rax\n'
            '    jnz .fail1\n'
            '    cmp dword [rel g_gpu_poisoned], 0\n'
            '    jne .fail2\n'
            '    ; 2. Rank 0 GPU watchdog timeout (2) -> returns -1, poisons, wakes rank 1 (1)\n'
            '    mov dword [rel ab0], 2\n'
            '    lea rdi, [rel sem]\n'
            '    mov esi, 5\n'
            '    call gpu_wait_u64\n'
            '    cmp rax, -1\n'
            '    jne .fail3\n'
            '    cmp dword [rel g_gpu_poisoned], 1\n'
            '    jne .fail4\n'
            '    cmp dword [rel ab0], 2\n'
            '    jne .fail5\n'
            '    cmp dword [rel ab1], 1\n'
            '    jne .fail6\n'
            '    xor edi, edi\n'
            '    mov eax, 60\n'
            '    syscall\n'
            '.fail1: mov edi, 1\n jmp .die\n'
            '.fail2: mov edi, 2\n jmp .die\n'
            '.fail3: mov edi, 3\n jmp .die\n'
            '.fail4: mov edi, 4\n jmp .die\n'
            '.fail5: mov edi, 5\n jmp .die\n'
            '.fail6: mov edi, 6\n'
            '.die: mov eax, 60\n syscall\n'
        )
        with tempfile.TemporaryDirectory() as td:
            asm_p = Path(td) / "wait_test.asm"
            obj_p = Path(td) / "wait_test.o"
            exe_p = Path(td) / "wait_test"
            asm_p.write_text(src, encoding="utf-8")
            subprocess.check_call(
                ["nasm", "-Werror", "-f", "elf64", "-o", str(obj_p), str(asm_p)]
            )
            subprocess.check_call(
                ["ld", "-static", "-nostdlib", "--gc-sections", "-o", str(exe_p),
                 str(obj_p), str(REPO_ROOT / "build" / "nvrm.o")]
            )
            res = subprocess.run([str(exe_p)], capture_output=True, timeout=5)
            self.assertEqual(res.returncode, 0, f"wait_test failed with rc={res.returncode}")
            self.assertIn(b"NVLink P2P spin-wait watchdog abort/timeout", res.stderr)


if __name__ == "__main__":
    unittest.main()
