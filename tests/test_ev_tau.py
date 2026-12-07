#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit, ABI, and statistical losslessness tests for engine/qwen38/ev_tau_runtime.inc.

Zero third-party dependencies (pure Python stdlib + Linux nasm & GNU ld).
Covers both cross-platform structural/reference contracts (run everywhere)
and native Linux x86-64 ELF64 execution via ctypes (`nasm -Werror -f elf64`
+ `ld -shared -z noexecstack`):
  - Exact `ev_tau_step_cost_ms` fit and k_cnt = ceil(B/2) staircase (< 1e-12)
  - Exact `ev_tau_slot_prob_f64` (`LL_euq_s1.00`: sum q_m * u_m with untempered
    T=1.0 Top-16 softmax, plus u_top1 collapse when draft_probs is NULL)
  - Edge safety: extreme logits, subnormals, -0.0, +/-inf, partial/all NaN,
    NULL pointers, zero/negative/NaN draft_probs
  - Losslessness draw-independence: varying random draws x_j across 50 seeds
    yields bit-identical B*, plus 40,000-trial Pearson chi-squared check with
    `pr7_df2_reject_sample` confirming exact unbiased target recovery
  - Even-B in {2, 4, 6, 8} selection, monotonicity in p and pos, tie-breaking,
    tail clamping (rem < 8), and switch-cost hysteresis
  - Complete `ev_tau_gate_check` bypass matrix (--no-ev-tau, --kv-fp16q,
    --kv-fp4-nope, --kv-fp16, loop_active, M8-SAM mode==1, plain mode==0,
    T=0 pos < 2048 vs >= 2048, T>0 all pos)
  - Telemetry reset/histogram tracking & deterministic multi-step replay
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
EV_TAU_INC = ENGINE_DIR / "ev_tau_runtime.inc"
SAMPLER_INC = ENGINE_DIR / "sampler_x86.inc"
DFLASH2_INC = ENGINE_DIR / "dflash2_runtime.inc"
ENGINE_ASM = ENGINE_DIR / "qwen38_engine.asm"
MAIN_ASM = ENGINE_DIR / "main.asm"
MAKEFILE = REPO_ROOT / "Makefile"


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


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _ref_step_cost_ms(b: int, pos: int, sampling_active: int, prev_b: int) -> float:
    b_c = max(1, min(8, int(b)))
    pos_u = int(pos) & 0xFFFFFFFF
    lk = pos_u * 0.001
    kcnt_m1 = (b_c - 1) >> 1
    t_ver = (
        12.97
        + 0.046 * lk
        + 0.162 * (b_c - 1)
        + (0.113 if b_c >= 2 else 0.0)
        + (0.0 + 0.0 * lk) * kcnt_m1
    )
    t_drf = (1.69 if pos_u < 1024 else 1.93) + (0.35 if (sampling_active & 2) else 0.0)
    t_post = 0.28 if (sampling_active & 1) else 0.0
    t_sw = 0.020 if (1 <= prev_b <= 8 and b_c != prev_b) else 0.0
    return t_ver + t_drf + t_post + t_sw


def _ref_slot_prob(logits16: list[float], draft_probs16: list[float] | None) -> float:
    ls = [_f32(x) for x in logits16]
    pos_infs = [i for i, v in enumerate(ls) if math.isinf(v) and v > 0.0]
    if pos_infs:
        w = [1.0 if (math.isinf(v) and v > 0.0) else 0.0 for v in ls]
        z_sum = float(len(pos_infs))
    else:
        finites = [v for v in ls if math.isfinite(v)]
        if not finites:
            return 1.0
        z_max = max(finites)
        w = [math.exp(max(-708.0, v - z_max)) if math.isfinite(v) else 0.0 for v in ls]
        w = [0.0 if (math.isfinite(v) and (v - z_max) <= -708.0) else wi for v, wi in zip(ls, w)]
        z_sum = sum(w)
        if not (z_sum > 0.0) or math.isnan(z_sum):
            return 1.0

    if draft_probs16 is None:
        val = 1.0 / z_sum
    else:
        qs = [_f32(x) for x in draft_probs16]
        dot = 0.0
        q_sum = 0.0
        for q, wi in zip(qs, w):
            # Raw sign-bit check skips negative values and -0.0; skip +/-inf and NaN
            bits = struct.unpack("<I", struct.pack("<f", q))[0]
            if (bits & 0x80000000) or bits >= 0x7F800000:
                continue
            q_sum += q
            dot += q * wi
        val = (dot / z_sum) if q_sum > 0.0 else (1.0 / z_sum)

    if math.isnan(val):
        return 1.0
    return max(0.0, min(1.0, val))


def _ref_select_b(
    probs: list[float], max_b: int, pos: int, sampling_active: int, prev_b: int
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
    cands = [b for b in (2, 4, 6, 8) if b <= mb]
    if mb & 1:
        cands.append(mb)
    best_b = mb
    best_rate = -1.0
    for b in cands:
        rate = etok[b - 1] / _ref_step_cost_ms(b, pos, sampling_active, prev_b)
        if not math.isnan(rate) and rate >= best_rate:
            best_rate = rate
            best_b = b
    return best_b


def _softmax_f32(logits16: list[float], temp: float, top_p: float = 1.0) -> list[float]:
    ls = [_f32(x) for x in logits16]
    m = max(ls)
    ws = [math.exp((v - m) / temp) for v in ls]
    z = sum(ws)
    ps = [w / z for w in ws]
    if 0.0 < top_p < 1.0:
        order = sorted(range(len(ps)), key=lambda i: (-ps[i], i))
        cum = 0.0
        kept = [0.0] * len(ps)
        for i in order:
            kept[i] = ps[i]
            cum += ps[i]
            if cum >= top_p:
                break
        kz = sum(kept)
        ps = [v / kz for v in kept]
    return [_f32(v) for v in ps]


class TestEvTauContracts(unittest.TestCase):
    """Cross-platform structural, integration, and calibration-fit tests."""

    def test_files_lf_and_spdx(self) -> None:
        raw = EV_TAU_INC.read_bytes()
        self.assertNotIn(b"\r\n", raw, "ev_tau_runtime.inc must use LF line endings")
        first_line = raw.decode("utf-8").splitlines()[0]
        self.assertEqual(first_line, "; SPDX-License-Identifier: MIT")

    def test_required_exports_and_abi_alignment(self) -> None:
        src = EV_TAU_INC.read_text(encoding="utf-8")
        for sym in (
            "g_ev_tau_enabled",
            "g_ev_tau_steps",
            "g_ev_tau_b_sum",
            "g_ev_tau_hist",
            "ev_tau_reset_stats",
            "ev_tau_record_b",
            "ev_tau_gate_check",
            "ev_tau_step_cost_ms",
            "ev_tau_slot_prob_f64",
            "ev_tau_select_b",
            "ev_tau_decide_from_logits",
        ):
            self.assertRegex(src, rf"(?m)^global\s+{sym}\b")
            self.assertRegex(src, rf"(?m)^{sym}:")

        # Verify System V AMD64 16-byte stack alignment for every non-leaf routine
        expected_frames = {
            "ev_tau_slot_prob_f64": (5, 144),
            "ev_tau_select_b": (6, 104),
            "ev_tau_decide_from_logits": (6, 88),
        }
        for fn, (n_push, sub_bytes) in expected_frames.items():
            self.assertEqual((n_push * 8 + 8 + sub_bytes) % 16, 0, fn)
            m = re.search(rf"(?ms)^{fn}:(.*?)(?=^[a-z_]+:|\Z)", src)
            self.assertIsNotNone(m, fn)
            body = m.group(1)
            self.assertEqual(len(re.findall(r"(?m)^\s+push\s+r", body)), n_push, fn)
            self.assertEqual(len(re.findall(r"(?m)^\s+pop\s+r", body)), n_push, fn)
            self.assertIn(f"sub     rsp, {sub_bytes}", body, fn)
            self.assertIn(f"add     rsp, {sub_bytes}", body, fn)

    def test_runtime_wiring_and_guards(self) -> None:
        eng = ENGINE_ASM.read_text(encoding="utf-8")
        self.assertIn('%include "sampler_x86.inc"\n%include "ev_tau_runtime.inc"\n%include "dflash2_runtime.inc"', eng)

        df2 = DFLASH2_INC.read_text(encoding="utf-8")
        self.assertIn("call    ev_tau_reset_stats", df2)
        self.assertIn("call    df2_maybe_apply_ev_tau", df2)
        for guard_sym in ("g_kv_q8", "g_kv_fp16q", "g_kv_fp4_nope", "g_loop_active", "SCFG_PRESENCE_PENALTY", "g_df2_ret_cap", "EV_TAU_FLAG_FAR_KV"):
            self.assertIn(guard_sym, df2)
        # Ensure SAM/plain path jumps to .draft_done, bypassing .draft_ev_tau
        self.assertIn(".draft_ev_tau:", df2)
        self.assertIn("je      .draft_done", df2)

        main_src = MAIN_ASM.read_text(encoding="utf-8")
        for tok in ("--ev-tau", "--no-ev-tau", "g_ev_tau_enabled", "g_ev_tau_steps", "EV-tau:  steps="):
            self.assertIn(tok, main_src)
        # Preserve exact existing DFlash2 summary line format
        self.assertIn('m_df2_h1:   db "DFlash2: accepted=", 0', main_src)
        self.assertIn('m_df2_h5:   db " ms/step verify=", 0', main_src)

        mk = MAKEFILE.read_text(encoding="utf-8")
        self.assertEqual(mk.count("engine/qwen38/ev_tau_runtime.inc"), 2)
        self.assertIn("tests/test_ev_tau.py", mk)

    def test_latency_fit_matches_measured_v100_curves(self) -> None:
        # Measured steady-state Dual-V100 --kv-q8 (single-pass T14-Bc32 HMMA.884,
        # 0xFB00 SMEM, regs=96, static split_k=40, uniform 0x11 carveout)
        # median step latency (ms) across L=160..65K (flat across B=1..8)
        measured_short_160 = {
            1: 12.957, 2: 13.214, 3: 13.338, 4: 13.447,
            5: 13.611, 6: 13.795, 7: 13.938, 8: 14.101,
        }
        measured_11k_10604 = {
            1: 13.575, 2: 13.851, 3: 14.025, 4: 14.127,
            5: 14.289, 6: 14.489, 7: 14.609, 8: 14.755,
        }
        measured_32k_32768 = {
            2: 14.768, 4: 15.070, 6: 15.464, 8: 15.738,
        }
        measured_65k_65000 = {
            2: 16.119, 4: 16.504, 6: 16.909, 8: 17.178,
        }
        err_s = [abs((_ref_step_cost_ms(b, 160, 0, 0) - 1.69) - measured_short_160[b]) for b in range(1, 9)]
        err_l = [abs((_ref_step_cost_ms(b, 10604, 0, 0) - 1.93) - measured_11k_10604[b]) for b in (2, 4, 6, 8)]
        err_32 = [abs((_ref_step_cost_ms(b, 32768, 0, 0) - 1.93) - measured_32k_32768[b]) for b in (2, 4, 6, 8)]
        err_65 = [abs((_ref_step_cost_ms(b, 65000, 0, 0) - 1.93) - measured_65k_65000[b]) for b in (2, 4, 6, 8)]
        self.assertLess(sum(err_s) / 8.0, 0.12)
        self.assertLess(sum(err_l) / 4.0, 0.15)
        self.assertLess(sum(err_32) / 4.0, 0.10)
        self.assertLess(sum(err_65) / 4.0, 0.10)
        # Single-pass Br=48 eliminates the ceil(B/2) staircase: uniform +0.162 ms/row for B>=2
        for b in range(2, 8):
            step = _ref_step_cost_ms(b + 1, 10604, 0, 0) - _ref_step_cost_ms(b, 10604, 0, 0)
            self.assertAlmostEqual(step, 0.162, places=12)


class Pr7RngState(ctypes.Structure):
    _fields_ = [("s0", ctypes.c_uint64), ("s1", ctypes.c_uint64)]


class Pr7SamplerCfg(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("presence_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


class Pr7Df2RejectArgs(ctypes.Structure):
    _fields_ = [
        ("verify_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("draft_probs", ctypes.POINTER(ctypes.c_float)),
        ("draft_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("target_probs", ctypes.POINTER(ctypes.c_float)),
        ("target_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("rng", ctypes.POINTER(Pr7RngState)),
        ("out_committed", ctypes.POINTER(ctypes.c_uint32)),
        ("B", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("greedy_flag", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64),
    ]


_NASM_BIN = _find_nasm()


@unittest.skipUnless(
    sys.platform.startswith("linux") and _NASM_BIN is not None and shutil.which("ld") is not None,
    "Native Linux ELF64 execution requires Linux + nasm + ld",
)
class TestEvTauX86(unittest.TestCase):
    """Native x86-64 ELF64 execution tests for ev_tau_runtime.inc."""

    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="ev_tau_x86_")
        tmp = Path(cls._tmpdir.name)
        wrapper = tmp / "ev_tau_unit.asm"
        wrapper.write_text(
            'bits 64\ndefault rel\n%include "sampler_x86.inc"\n%include "ev_tau_runtime.inc"\n',
            encoding="utf-8",
            newline="\n",
        )
        obj = tmp / "ev_tau_unit.o"
        so = tmp / "libev_tau_unit.so"
        assert _NASM_BIN is not None
        subprocess.run(
            [_NASM_BIN, "-Werror", "-f", "elf64", f"-I{ENGINE_DIR}", "-o", str(obj), str(wrapper)],
            check=True,
        )
        subprocess.run(
            ["ld", "-shared", "-z", "noexecstack", "-o", str(so), str(obj)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))

        lib.ev_tau_reset_stats.argtypes = []
        lib.ev_tau_reset_stats.restype = None

        lib.ev_tau_record_b.argtypes = [ctypes.c_uint32]
        lib.ev_tau_record_b.restype = None

        lib.ev_tau_gate_check.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.ev_tau_gate_check.restype = ctypes.c_uint32

        lib.ev_tau_step_cost_ms.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.ev_tau_step_cost_ms.restype = ctypes.c_double

        lib.ev_tau_slot_prob_f64.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.ev_tau_slot_prob_f64.restype = ctypes.c_double

        lib.ev_tau_select_b.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.ev_tau_select_b.restype = ctypes.c_uint32

        lib.ev_tau_decide_from_logits.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.ev_tau_decide_from_logits.restype = ctypes.c_uint32

        lib.pr7_rng_seed.argtypes = [ctypes.POINTER(Pr7RngState), ctypes.c_uint64]
        lib.pr7_rng_seed.restype = None

        lib.pr7_sample_top20.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32, ctypes.POINTER(Pr7SamplerCfg),
            ctypes.POINTER(Pr7RngState), ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.pr7_sample_top20.restype = ctypes.c_int32

        lib.pr7_df2_reject_sample.argtypes = [ctypes.POINTER(Pr7Df2RejectArgs)]
        lib.pr7_df2_reject_sample.restype = ctypes.c_int32

        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_step_cost_ms_exact(self) -> None:
        for b in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16):
            for pos in (0, 64, 160, 1023, 1024, 2048, 8192, 10604, 11000, 32768, 262144):
                for samp in (0, 1, 2, 3):
                    for prev_b in (0, 1, 2, 4, 8, 9):
                        got = self.lib.ev_tau_step_cost_ms(b, pos, samp, prev_b)
                        exp = _ref_step_cost_ms(b, pos, samp, prev_b)
                        self.assertAlmostEqual(got, exp, delta=1e-12)
        # Switch hysteresis is exactly +0.020 ms when switching within 1..8
        same = self.lib.ev_tau_step_cost_ms(4, 11000, 1, 4)
        diff = self.lib.ev_tau_step_cost_ms(4, 11000, 1, 8)
        self.assertAlmostEqual(diff - same, 0.020, delta=1e-12)
        # Far-KV (--df2-retrieve) flag bit 1 adds exactly +0.350 ms draft overhead
        no_fk = self.lib.ev_tau_step_cost_ms(8, 11000, 1, 8)
        with_fk = self.lib.ev_tau_step_cost_ms(8, 11000, 3, 8)
        self.assertAlmostEqual(with_fk - no_fk, 0.350, delta=1e-12)

    def test_slot_prob_f64_agreement_and_edges(self) -> None:
        rng = random.Random(2026)
        F16 = ctypes.c_float * 16
        null_f = ctypes.POINTER(ctypes.c_float)()

        # 200 randomized logit vectors under T=0.6, T=1.0, and NULL (u_top1)
        for _ in range(200):
            scale = rng.choice([0.1, 1.0, 4.0, 20.0])
            shift = rng.uniform(-5000.0, 5000.0)
            ls = [_f32(shift + rng.gauss(0.0, scale)) for _ in range(16)]
            c_ls = F16(*ls)
            got_u = self.lib.ev_tau_slot_prob_f64(c_ls, null_f)
            self.assertAlmostEqual(got_u, _ref_slot_prob(ls, None), delta=1e-12)
            for temp, tp in ((0.6, 0.95), (1.0, 0.95), (1.0, 1.0)):
                qs = _softmax_f32(ls, temp, tp)
                got_q = self.lib.ev_tau_slot_prob_f64(c_ls, F16(*qs))
                self.assertAlmostEqual(got_q, _ref_slot_prob(ls, qs), delta=1e-12)
                self.assertGreaterEqual(got_q, 0.0)
                self.assertLessEqual(got_q, 1.0)

        # One-hot q on argmax collapses identically to u_top1 (T=0 equivalence)
        ls = [1.2, 5.7, -0.3, 4.1] + [-2.0] * 12
        oh = [1.0 if i == 1 else 0.0 for i in range(16)]
        self.assertAlmostEqual(
            self.lib.ev_tau_slot_prob_f64(F16(*ls), F16(*oh)),
            self.lib.ev_tau_slot_prob_f64(F16(*ls), null_f),
            delta=1e-14,
        )

        # Deterministic edge cases: uniform, peaked, extreme, subnormals, -inf, +inf, NaN, NULL
        edge_cases: list[tuple[list[float], list[float] | None, float | None]] = [
            ([0.0] * 16, None, 1.0 / 16.0),
            ([0.0] * 16, [1.0 / 16.0] * 16, 1.0 / 16.0),
            ([1000.0] + [-1000.0] * 15, None, 1.0),
            ([1e-40] * 16, None, 1.0 / 16.0),
            ([-0.0] * 16, [-0.0] * 16, 1.0 / 16.0),
            ([3.0, 3.0] + [float("-inf")] * 14, None, 0.5),
            ([float("inf"), 1.0, float("inf")] + [0.0] * 13, None, 0.5),
            ([float("inf"), 1.0, float("inf")] + [0.0] * 13, [0.5, 0.0, 0.5] + [0.0] * 13, 0.5),
            ([float("nan"), 2.0, float("nan"), 2.0] + [float("-inf")] * 12, None, 0.5),
            ([float("nan")] * 16, None, 1.0),
            ([float("-inf")] * 16, None, 1.0),
            ([2.0, 1.0] + [0.0] * 14, [0.0] * 16, None),
            ([2.0, 1.0] + [0.0] * 14, [float("nan"), -0.5, float("inf")] + [0.0] * 13, None),
        ]
        for ls, qs, expected_opt in edge_cases:
            c_qs = null_f if qs is None else F16(*qs)
            got = self.lib.ev_tau_slot_prob_f64(F16(*ls), c_qs)
            exp = _ref_slot_prob(ls, qs) if expected_opt is None else expected_opt
            self.assertAlmostEqual(got, exp, delta=1e-12)
            self.assertFalse(math.isnan(got))
        self.assertEqual(self.lib.ev_tau_slot_prob_f64(null_f, null_f), 1.0)

    def test_losslessness_draw_independence_and_chi2(self) -> None:
        # 1. Changing sampled draws x_0..x_6 across 50 seeds produces bit-identical B*
        F16 = ctypes.c_float * 16
        U16 = ctypes.c_uint32 * 16
        F112 = ctypes.c_float * 112
        F140 = ctypes.c_float * 140
        rng_py = random.Random(99)
        t16_vals = [_f32(rng_py.gauss(0.0, 1.4)) for _ in range(112)]
        ids_per_slot = [U16(*range(100 + j * 20, 116 + j * 20)) for j in range(7)]
        cfg = Pr7SamplerCfg(temperature=1.0, top_p=0.95, top_k=16, presence_penalty=0.0)
        c_t16 = F112(*t16_vals)

        seen_draws: set[tuple[int, ...]] = set()
        chosen_bs: set[int] = set()
        for seed in range(1, 51):
            st = Pr7RngState()
            self.lib.pr7_rng_seed(ctypes.byref(st), seed * 1337)
            dprobs_buf = F140()
            draws = []
            for j in range(7):
                out_p = (ctypes.c_float * 20)()
                slot_v = F16(*t16_vals[j * 16 : (j + 1) * 16])
                tok = self.lib.pr7_sample_top20(
                    slot_v, ids_per_slot[j], 16, ctypes.byref(cfg), ctypes.byref(st), None, out_p
                )
                draws.append(tok)
                for m in range(20):
                    dprobs_buf[j * 20 + m] = out_p[m]
            seen_draws.add(tuple(draws))
            b_star = self.lib.ev_tau_decide_from_logits(c_t16, dprobs_buf, 8, 11000, 1, 8)
            chosen_bs.add(b_star)

        self.assertGreater(len(seen_draws), 40, "Expected diverse sampled draft sequences")
        self.assertEqual(len(chosen_bs), 1, f"B* must be draw-independent, got {chosen_bs}")

        # 2. Statistical unbiasedness with pr7_df2_reject_sample (40,000 trials, K=4 active tokens)
        #    EV-tau chooses fixed B* from (t16, q) only; verify committed token at slot 1 matches p_target!
        p_t0 = [0.55, 0.25, 0.15, 0.05] + [0.0] * 16
        p_t1 = [0.20, 0.45, 0.10, 0.25] + [0.0] * 16
        q_d_logits = [0.8, 0.3, -0.2, -0.6] + [-20.0] * 12
        q_d = _softmax_f32(q_d_logits, 1.0) + [0.0] * 4
        # Build 7 slots of identical logits & q; at 11K ctx EV-tau selects B* in {2, 4}
        t16_all = F112(*(q_d_logits * 7))
        dp_all = F140(*(q_d * 7))
        b_eff = self.lib.ev_tau_decide_from_logits(t16_all, dp_all, 8, 11000, 1, 0)
        self.assertIn(b_eff, (2, 4, 6, 8))

        st = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(st), 424242)
        c_cfg = Pr7SamplerCfg(temperature=1.0, top_p=1.0, top_k=16, presence_penalty=0.0)
        c_ids16 = U16(*([0, 1, 2, 3] + list(range(10, 22))))
        c_slot_l = F16(*q_d_logits)
        c_dids = (ctypes.c_uint32 * (7 * 20))()
        c_tids = (ctypes.c_uint32 * (8 * 20))()
        c_tprobs = (ctypes.c_float * (8 * 20))()
        for j in range(7):
            for m in range(16):
                c_dids[j * 20 + m] = c_ids16[m]
            for m in range(16, 20):
                c_dids[j * 20 + m] = 0xFFFFFFFF
        for j in range(8):
            row = p_t0 if j == 0 else p_t1
            for m in range(4):
                c_tids[j * 20 + m] = m
                c_tprobs[j * 20 + m] = row[m]
            for m in range(4, 20):
                c_tids[j * 20 + m] = 0xFFFFFFFF

        n_trials = 40000
        counts_t0 = [0, 0, 0, 0]
        counts_t1 = [0, 0, 0, 0]
        n_t1 = 0
        vids = (ctypes.c_uint32 * 8)()
        out_comm = (ctypes.c_uint32 * 8)()
        tmp_p = (ctypes.c_float * 20)()
        for _ in range(n_trials):
            vids[0] = 999
            for j in range(b_eff - 1):
                vids[j + 1] = self.lib.pr7_sample_top20(
                    c_slot_l, c_ids16, 16, ctypes.byref(c_cfg), ctypes.byref(st), None, tmp_p
                )
            args = Pr7Df2RejectArgs(
                verify_ids=vids,
                draft_probs=dp_all,
                draft_ids=c_dids,
                target_probs=c_tprobs,
                target_ids=c_tids,
                rng=ctypes.pointer(st),
                out_committed=out_comm,
                B=b_eff,
                K=20,
                greedy_flag=0,
            )
            nc = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
            self.assertGreaterEqual(nc, 1)
            self.assertLessEqual(nc, b_eff)
            counts_t0[out_comm[0]] += 1
            if nc >= 2:
                counts_t1[out_comm[1]] += 1
                n_t1 += 1

        chi2_0 = sum((counts_t0[i] - n_trials * p_t0[i]) ** 2 / (n_trials * p_t0[i]) for i in range(4))
        chi2_1 = sum((counts_t1[i] - n_t1 * p_t1[i]) ** 2 / (n_t1 * p_t1[i]) for i in range(4))
        self.assertLess(chi2_0, 20.0, f"slot-0 chi2={chi2_0:.2f} counts={counts_t0}")
        self.assertLess(chi2_1, 20.0, f"slot-1 chi2={chi2_1:.2f} counts={counts_t1} n={n_t1}")

    def test_select_b_monotonicity_even_and_random(self) -> None:
        D7 = ctypes.c_double * 7
        positions = (64, 1024, 2048, 8192, 11000, 32768)
        ps_grid = [round(0.10 + 0.05 * i, 2) for i in range(18)] + [0.99]

        # Monotonicity in p (non-decreasing) and strictly even B in {2,4,6,8}
        table: dict[tuple[int, float], int] = {}
        for pos in positions:
            prev_sel = 2
            for p in ps_grid:
                vec = [p] * 7
                got = self.lib.ev_tau_select_b(D7(*vec), 8, pos, 1, 0)
                exp = _ref_select_b(vec, 8, pos, 1, 0)
                self.assertEqual(got, exp)
                self.assertIn(got, (2, 4, 6, 8))
                self.assertGreaterEqual(got, prev_sel, f"non-monotone in p at pos={pos}, p={p}")
                prev_sel = got
                table[(pos, p)] = got

        # Monotonicity in pos for pos >= 1024 (constant draft_ms=1.93, flat c_kcnt_lk=0):
        # growing fixed KV cost with constant marginal +0.162 ms/row amortizes wider B* (non-decreasing).
        long_pos = (1024, 2048, 8192, 11000, 32768)
        for p in ps_grid:
            for a, b in zip(long_pos, long_pos[1:]):
                self.assertLessEqual(table[(a, p)], table[(b, p)], f"p={p}, {a}->{b}")

        # 500 random heterogeneous vectors + NaN/out-of-range clamp
        rng = random.Random(12345)
        for _ in range(500):
            vec = [rng.choice([float("nan"), -0.5, 1.5, rng.random(), rng.random()]) for _ in range(7)]
            pos = rng.choice([0, 40, 512, 1024, 4096, 10550, 32768])
            samp = rng.choice([0, 1])
            prev_b = rng.choice([0, 2, 4, 6, 8])
            mb = rng.randint(1, 8)
            got = self.lib.ev_tau_select_b(D7(*vec), mb, pos, samp, prev_b)
            exp = _ref_select_b(vec, mb, pos, samp, prev_b)
            self.assertEqual(got, exp)

        # NULL probs safely returns clamped max_b
        null_d = ctypes.POINTER(ctypes.c_double)()
        self.assertEqual(self.lib.ev_tau_select_b(null_d, 8, 11000, 1, 0), 8)
        self.assertEqual(self.lib.ev_tau_select_b(null_d, 5, 11000, 1, 0), 5)

    def test_tail_clamping(self) -> None:
        D7 = ctypes.c_double * 7
        for vec in ([0.99] * 7, [0.55] * 7, [0.10] * 7):
            c_v = D7(*vec)
            for mb in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12):
                got = self.lib.ev_tau_select_b(c_v, mb, 11000, 1, 0)
                exp = _ref_select_b(vec, mb, 11000, 1, 0)
                self.assertEqual(got, exp)
                self.assertGreaterEqual(got, 1)
                self.assertLessEqual(got, max(1, min(8, mb)))
        # High-confidence odd tail rem=5 should keep full rem=5
        self.assertEqual(self.lib.ev_tau_select_b(D7(*([0.99] * 7)), 5, 11000, 1, 0), 5)
        # Low-confidence odd tail rem=5 should shrink to B=2
        self.assertEqual(self.lib.ev_tau_select_b(D7(*([0.10] * 7)), 5, 11000, 1, 0), 2)

    def test_gate_check_bypass_matrix(self) -> None:
        gc = self.lib.ev_tau_gate_check
        # Active T>0 across all pos when ev_enabled=1, kv_q8_idp4a=1, mode=2, max_b>=3
        for pos in (0, 1, 64, 1024, 2047, 2048, 11000):
            self.assertEqual(gc(1, 1, 2, 1, pos, 8), 1)
        # Phase 2 T=0: strictly gated to pos >= 2048
        for pos in (0, 64, 1024, 2047):
            self.assertEqual(gc(1, 1, 2, 0, pos, 8), 0)
        for pos in (2048, 2049, 11000, 65536):
            self.assertEqual(gc(1, 1, 2, 0, pos, 8), 1)
        # --no-ev-tau bypass
        self.assertEqual(gc(0, 1, 2, 1, 11000, 8), 0)
        self.assertEqual(gc(0, 1, 2, 0, 11000, 8), 0)
        # Non-Q8-IDP4A KV (--kv-fp16q, --kv-fp4-nope, --kv-fp16) or loop_active bypass
        self.assertEqual(gc(1, 0, 2, 1, 11000, 8), 0)
        self.assertEqual(gc(1, 0, 2, 0, 11000, 8), 0)
        # Plain (mode==0) and M8-SAM (mode==1) bypass
        self.assertEqual(gc(1, 1, 0, 1, 11000, 8), 0)
        self.assertEqual(gc(1, 1, 1, 1, 11000, 8), 0)
        # Short tail (max_b <= 2) bypass
        for mb in (0, 1, 2):
            self.assertEqual(gc(1, 1, 2, 1, 11000, mb), 0)
        self.assertEqual(gc(1, 1, 2, 1, 11000, 3), 1)

    def test_stats_default_reset_and_histogram(self) -> None:
        enabled = ctypes.c_uint32.in_dll(self.lib, "g_ev_tau_enabled")
        steps = ctypes.c_uint64.in_dll(self.lib, "g_ev_tau_steps")
        b_sum = ctypes.c_uint64.in_dll(self.lib, "g_ev_tau_b_sum")
        hist = (ctypes.c_uint64 * 4).in_dll(self.lib, "g_ev_tau_hist")

        self.assertEqual(enabled.value, 1)
        self.lib.ev_tau_reset_stats()
        self.assertEqual(steps.value, 0)
        self.assertEqual(b_sum.value, 0)
        self.assertEqual(list(hist), [0, 0, 0, 0])

        for b in (0, 1, 2, 3, 4, 5, 6, 7, 8, 99):
            self.lib.ev_tau_record_b(b)
        # Clamped sequence: 1, 1, 2, 3, 4, 5, 6, 7, 8, 8 -> sum = 45
        self.assertEqual(steps.value, 10)
        self.assertEqual(b_sum.value, 45)
        self.assertEqual(list(hist), [3, 2, 2, 3])

        self.lib.ev_tau_reset_stats()
        self.assertEqual(steps.value, 0)
        self.assertEqual(list(hist), [0, 0, 0, 0])

    def test_deterministic_replay_fixture(self) -> None:
        # Synthetic deterministic fixture spanning low/mid/high confidence steps at 11K ctx
        rng = random.Random(202612)
        F112 = ctypes.c_float * 112
        F140 = ctypes.c_float * 140
        null_f = ctypes.POINTER(ctypes.c_float)()

        base_tok = base_ms = ev_tok = ev_ms = 0.0
        prev_b = 8
        for step_idx in range(120):
            # Alternate prose-like low/mid confidence (T=1.0) with high confidence steps
            mode_gap = 0.7 if (step_idx % 3 != 0) else 5.5
            t16_flat: list[float] = []
            dp_flat: list[float] = []
            ref_ps: list[float] = []
            for j in range(7):
                ls = [mode_gap - 0.15 * j] + [rng.uniform(-0.8, 0.2) for _ in range(15)]
                qs = _softmax_f32(ls, 1.0, 0.95)
                t16_flat.extend(ls)
                dp_flat.extend(qs + [0.0] * 4)
                ref_ps.append(_ref_slot_prob(ls, qs))
            got_b = self.lib.ev_tau_decide_from_logits(
                F112(*t16_flat), F140(*dp_flat), 8, 10600, 1, prev_b
            )
            exp_b = _ref_select_b(ref_ps, 8, 10600, 1, prev_b)
            self.assertEqual(got_b, exp_b)
            # Also verify T=0 NULL-probs path agrees with u_top1 reference
            ref_u = [_ref_slot_prob(t16_flat[j * 16 : (j + 1) * 16], None) for j in range(7)]
            got_b_t0 = self.lib.ev_tau_decide_from_logits(F112(*t16_flat), null_f, 8, 10600, 0, prev_b)
            self.assertEqual(got_b_t0, _ref_select_b(ref_u, 8, 10600, 0, prev_b))

            def _etok(ps: list[float], k: int) -> float:
                t, s = 1.0, 1.0
                for i in range(k):
                    s *= ps[i]
                    t += s
                return t

            base_tok += _etok(ref_ps, 7)
            base_ms += _ref_step_cost_ms(8, 10600, 1, 8)
            ev_tok += _etok(ref_ps, got_b - 1)
            ev_ms += _ref_step_cost_ms(got_b, 10600, 1, prev_b)
            prev_b = got_b

        gain_pct = ((ev_tok / ev_ms) / (base_tok / base_ms) - 1.0) * 100.0
        # Flat T14-Bc32 HMMA removes the ceil(B/2) staircase, so EV-tau gain vs fixed B=8 is ~3.75%
        self.assertGreater(gain_pct, 2.5, f"Expected >2.5% EV-tau gain at 11K, got {gain_pct:.2f}%")


if __name__ == "__main__":
    unittest.main()
