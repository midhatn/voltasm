#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Native x86-64 ABI & statistical unit tests for engine/qwen38/sampler_x86.inc (PR #7 Item #3).

Zero third-party dependencies (pure Python stdlib + Linux nasm & GNU ld).
Assembles `sampler_x86.inc` with `nasm -Werror -f elf64`, links a zero-libc
ELF64 shared library (`ld -shared -z noexecstack`), loads it via
`ctypes`, and verifies:
  - SplitMix64 / xorshift128+ PRNG determinism, zero-seed safety, uniformity
  - Pure x87 `pr7_exp_f64` accuracy (< 1e-14 rel err) & boundary behavior
  - 248,320-token presence bitset boundaries & out-of-bounds memory safety
  - `pr7_sample_top20` greedy parity (T=0, RNG untouched, lowest-ID tie-break,
    NaN guard), presence_penalty, top_k, top_p nucleus renormalization, seed
    reproducibility, and softmax sampling distribution
  - `pr7_df2_reject_sample` greedy parity AND Pearson chi-squared goodness-of-fit
    tests (200,000 trials) proving exact unbiased target distribution recovery
    under Leviathan/Chen probabilistic speculative rejection sampling!
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLER_INC = REPO_ROOT / "engine" / "qwen38" / "sampler_x86.inc"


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


def _exact_softmax(logits: list[float], temperature: float) -> list[float]:
    m = max(logits)
    exps = [math.exp((x - m) / temperature) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def _chi_squared(observed: list[int], expected_probs: list[float], n_trials: int) -> float:
    stat = 0.0
    for obs, p in zip(observed, expected_probs):
        exp_c = p * n_trials
        if exp_c > 0.0:
            diff = obs - exp_c
            stat += (diff * diff) / exp_c
        else:
            if obs != 0:
                return float("inf")
    return stat


@unittest.skipUnless(
    sys.platform.startswith("linux") and shutil.which("nasm") and shutil.which("ld"),
    "Native Linux ELF64 execution requires Linux + nasm + ld",
)
class TestPr7SamplerX86(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    lib: ctypes.CDLL

    @classmethod
    def setUpClass(cls) -> None:
        cls.assertTrue(SAMPLER_INC.is_file(), f"Missing {SAMPLER_INC}")
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="pr7_sampler_")
        tmp = Path(cls._tmpdir.name)
        obj = tmp / "sampler_x86.o"
        so = tmp / "libsampler_x86.so"

        subprocess.run(
            ["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(SAMPLER_INC)],
            check=True,
        )
        subprocess.run(
            ["ld", "-shared", "-z", "noexecstack", "-o", str(so), str(obj)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))

        lib.pr7_rng_seed.argtypes = [ctypes.POINTER(Pr7RngState), ctypes.c_uint64]
        lib.pr7_rng_seed.restype = None

        lib.pr7_rng_next_u64.argtypes = [ctypes.POINTER(Pr7RngState)]
        lib.pr7_rng_next_u64.restype = ctypes.c_uint64

        lib.pr7_rng_next_f64.argtypes = [ctypes.POINTER(Pr7RngState)]
        lib.pr7_rng_next_f64.restype = ctypes.c_double

        lib.pr7_presence_reset.argtypes = [ctypes.c_void_p]
        lib.pr7_presence_reset.restype = None

        lib.pr7_presence_mark.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.pr7_presence_mark.restype = None

        lib.pr7_presence_has.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.pr7_presence_has.restype = ctypes.c_int32

        lib.pr7_exp_f64.argtypes = [ctypes.c_double]
        lib.pr7_exp_f64.restype = ctypes.c_double

        lib.pr7_sample_top20.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(Pr7SamplerCfg),
            ctypes.POINTER(Pr7RngState),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.pr7_sample_top20.restype = ctypes.c_int32

        lib.pr7_df2_reject_sample.argtypes = [ctypes.POINTER(Pr7Df2RejectArgs)]
        lib.pr7_df2_reject_sample.restype = ctypes.c_int32

        cls.lib = lib

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_struct_sizes_match_nasm_abi(self) -> None:
        self.assertEqual(ctypes.sizeof(Pr7RngState), 16)
        self.assertEqual(ctypes.sizeof(Pr7SamplerCfg), 32)
        self.assertEqual(ctypes.sizeof(Pr7Df2RejectArgs), 80)

    def test_rng_seed_determinism_and_uniformity(self) -> None:
        r1 = Pr7RngState()
        r2 = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(r1), 0x123456789ABCDEF0)
        self.lib.pr7_rng_seed(ctypes.byref(r2), 0x123456789ABCDEF0)
        seq1 = [self.lib.pr7_rng_next_u64(ctypes.byref(r1)) for _ in range(64)]
        seq2 = [self.lib.pr7_rng_next_u64(ctypes.byref(r2)) for _ in range(64)]
        self.assertEqual(seq1, seq2)

        # seed == 0 must still produce non-zero, uniform stream
        r0 = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(r0), 0)
        self.assertTrue(r0.s0 != 0 or r0.s1 != 0)
        vals = [self.lib.pr7_rng_next_f64(ctypes.byref(r0)) for _ in range(20000)]
        self.assertTrue(all(0.0 <= v < 1.0 for v in vals))
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        self.assertAlmostEqual(mean, 0.5, delta=0.01)
        self.assertAlmostEqual(var, 1.0 / 12.0, delta=0.005)

    def test_exp_f64_accuracy_and_bounds(self) -> None:
        test_xs = [
            -700.0, -100.0, -20.5, -5.0, -1.0, -0.5, -1e-6,
            0.0, 1e-6, 0.5, 1.0, 5.0, 20.5, 100.0, 500.0,
        ]
        for x in test_xs:
            got = self.lib.pr7_exp_f64(x)
            ref = math.exp(x)
            rel = abs(got - ref) / max(ref, 1e-300)
            self.assertLess(rel, 1e-14, f"x={x}: got={got}, ref={ref}, rel={rel}")
        # Underflow & overflow bounds
        self.assertEqual(self.lib.pr7_exp_f64(-1000.0), 0.0)
        self.assertTrue(math.isinf(self.lib.pr7_exp_f64(1000.0)))

    def test_presence_bitset_boundaries_and_oob_safety(self) -> None:
        # Allocate 3880 u64 words + 2 canary words at the tail
        buf = (ctypes.c_uint64 * 3882)()
        buf[3880] = 0xDEADBEEFCAFEBABE
        buf[3881] = 0x0123456789ABCDEF

        self.lib.pr7_presence_reset(buf)
        self.assertEqual(buf[3880], 0xDEADBEEFCAFEBABE)
        self.assertEqual(buf[3881], 0x0123456789ABCDEF)

        probe_ids = [0, 1, 63, 64, 127, 248046, 248069, 248319]
        for tid in probe_ids:
            self.assertEqual(self.lib.pr7_presence_has(buf, tid), 0)
            self.lib.pr7_presence_mark(buf, tid)
            self.assertEqual(self.lib.pr7_presence_has(buf, tid), 1)

        # Out-of-bounds IDs must be silently ignored without touching canaries
        for oob in (248320, 248321, 500000, 0xFFFFFFFF):
            self.lib.pr7_presence_mark(buf, oob)
            self.assertEqual(self.lib.pr7_presence_has(buf, oob), 0)
        self.assertEqual(buf[3880], 0xDEADBEEFCAFEBABE)
        self.assertEqual(buf[3881], 0x0123456789ABCDEF)

    def test_sample_top20_greedy_parity_ties_nan_and_rng_untouched(self) -> None:
        logits = (ctypes.c_float * 6)(float("nan"), 3.5, 3.5, -1.0, 3.5, float("nan"))
        ids = (ctypes.c_uint32 * 6)(10, 500, 42, 7, 100, 1)
        out_probs = (ctypes.c_float * 6)()

        cfg = Pr7SamplerCfg(temperature=0.0, top_p=0.9, top_k=2, presence_penalty=0.0)
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 777)
        before = (rng.s0, rng.s1)

        tok = self.lib.pr7_sample_top20(logits, ids, 6, ctypes.byref(cfg), ctypes.byref(rng), None, out_probs)
        # Exact lowest-ID tie-break among the 3 tied winners (500, 42, 100) -> 42!
        self.assertEqual(tok, 42)
        # RNG must be strictly untouched on greedy fast-path!
        self.assertEqual((rng.s0, rng.s1), before)
        # out_probs must be exact one-hot at original index 2 (id=42)
        self.assertEqual(list(out_probs), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

        # Negative temperature also triggers safe greedy path
        cfg.temperature = -0.5
        self.assertEqual(
            self.lib.pr7_sample_top20(logits, ids, 6, ctypes.byref(cfg), ctypes.byref(rng), None, None),
            42,
        )
        # Very negative finite logit & -Inf must strictly outrank NaN!
        l_neg = (ctypes.c_float * 2)(-1.0e35, float("nan"))
        id_2 = (ctypes.c_uint32 * 2)(10, 20)
        cfg.temperature = 0.0
        self.assertEqual(self.lib.pr7_sample_top20(l_neg, id_2, 2, ctypes.byref(cfg), None, None, None), 10)
        l_ninf = (ctypes.c_float * 2)(float("-inf"), float("nan"))
        self.assertEqual(self.lib.pr7_sample_top20(l_ninf, id_2, 2, ctypes.byref(cfg), None, None, None), 10)

        # +Inf ties at T > 0 produce uniform distribution over +Inf ties (no (+Inf)-(+Inf)=NaN!)
        l_pinf = (ctypes.c_float * 3)(float("inf"), float("inf"), 1.0)
        id_3 = (ctypes.c_uint32 * 3)(10, 20, 30)
        out_3 = (ctypes.c_float * 3)()
        cfg_t = Pr7SamplerCfg(temperature=1.0, top_p=1.0, top_k=0, presence_penalty=0.0)
        self.lib.pr7_sample_top20(l_pinf, id_3, 3, ctypes.byref(cfg_t), ctypes.byref(rng), None, out_3)
        self.assertAlmostEqual(out_3[0], 0.5, places=6)
        self.assertAlmostEqual(out_3[1], 0.5, places=6)
        self.assertEqual(out_3[2], 0.0)

        # NULL RNG safe no-op returns 0 / 0.0
        self.assertEqual(self.lib.pr7_rng_next_u64(None), 0)
        self.assertEqual(self.lib.pr7_rng_next_f64(None), 0.0)

        # Invalid args return -1
        self.assertEqual(self.lib.pr7_sample_top20(None, ids, 6, ctypes.byref(cfg), None, None, None), -1)
        self.assertEqual(self.lib.pr7_sample_top20(logits, ids, 0, ctypes.byref(cfg), None, None, None), -1)

    def test_sample_top20_presence_penalty_topk_topp_and_seed(self) -> None:
        logits = (ctypes.c_float * 5)(10.0, 9.5, 8.0, 7.0, 2.0)
        ids = (ctypes.c_uint32 * 5)(100, 200, 300, 400, 500)
        pres = (ctypes.c_uint64 * 3880)()
        self.lib.pr7_presence_reset(pres)
        self.lib.pr7_presence_mark(pres, 100)

        # Presence penalty=1.0 turns 10.0 -> 9.0 (< 9.5), flipping greedy argmax from 100 to 200!
        cfg_g = Pr7SamplerCfg(temperature=0.0, top_p=1.0, top_k=0, presence_penalty=1.0)
        self.assertEqual(
            self.lib.pr7_sample_top20(logits, ids, 5, ctypes.byref(cfg_g), None, pres, None),
            200,
        )

        # top_k=2 + top_p=1.0 -> zero probability outside top-2 adjusted tokens (200, 100)
        out_p = (ctypes.c_float * 5)()
        cfg_k = Pr7SamplerCfg(temperature=1.0, top_p=1.0, top_k=2, presence_penalty=1.0)
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 42)
        tok = self.lib.pr7_sample_top20(logits, ids, 5, ctypes.byref(cfg_k), ctypes.byref(rng), pres, out_p)
        self.assertIn(tok, (100, 200))
        self.assertAlmostEqual(out_p[0] + out_p[1], 1.0, places=6)
        self.assertEqual(out_p[2], 0.0)
        self.assertEqual(out_p[3], 0.0)
        self.assertEqual(out_p[4], 0.0)

        # Very small top_p=0.01 must still keep at least top-1 with prob 1.0
        cfg_p = Pr7SamplerCfg(temperature=1.0, top_p=0.01, top_k=0, presence_penalty=0.0)
        tok_p = self.lib.pr7_sample_top20(logits, ids, 5, ctypes.byref(cfg_p), ctypes.byref(rng), None, out_p)
        self.assertEqual(tok_p, 100)
        self.assertAlmostEqual(out_p[0], 1.0, places=6)
        self.assertEqual(sum(out_p[1:]), 0.0)

        # Nucleus top_p=0.80 over [2.0, 1.5, 0.5, -1.0, -5.0] at T=1.0
        l_nuc = (ctypes.c_float * 5)(2.0, 1.5, 0.5, -1.0, -5.0)
        full_p = _exact_softmax([2.0, 1.5, 0.5, -1.0, -5.0], 1.0)
        # Prefix probs: p0~0.547, p0+p1~0.879 >= 0.80 -> keeps first 2 tokens, renormalized!
        cfg_n = Pr7SamplerCfg(temperature=1.0, top_p=0.80, top_k=0, presence_penalty=0.0)
        self.lib.pr7_sample_top20(l_nuc, ids, 5, ctypes.byref(cfg_n), ctypes.byref(rng), None, out_p)
        z2 = full_p[0] + full_p[1]
        self.assertAlmostEqual(out_p[0], full_p[0] / z2, places=6)
        self.assertAlmostEqual(out_p[1], full_p[1] / z2, places=6)
        self.assertEqual(out_p[2], 0.0)

        # Exact seed reproducibility over 32 draws
        def _run_seq(seed: int) -> list[int]:
            st = Pr7RngState()
            self.lib.pr7_rng_seed(ctypes.byref(st), seed)
            cfg_s = Pr7SamplerCfg(temperature=1.2, top_p=0.95, top_k=4, presence_penalty=0.0)
            return [
                self.lib.pr7_sample_top20(l_nuc, ids, 5, ctypes.byref(cfg_s), ctypes.byref(st), None, None)
                for _ in range(32)
            ]

        self.assertEqual(_run_seq(99999), _run_seq(99999))
        self.assertNotEqual(_run_seq(99999), _run_seq(12345))

    def test_sample_top20_chi_squared_softmax_accuracy(self) -> None:
        raw_logits = [2.2, 1.7, 1.1, 0.4, -0.3, -1.2]
        tok_ids = [10, 20, 30, 40, 50, 60]
        temp = 0.85
        exp_probs = _exact_softmax(raw_logits, temp)

        c_logits = (ctypes.c_float * 6)(*raw_logits)
        c_ids = (ctypes.c_uint32 * 6)(*tok_ids)
        cfg = Pr7SamplerCfg(temperature=temp, top_p=1.0, top_k=0, presence_penalty=0.0)
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0xBEEF2026)

        counts = [0] * 6
        id_to_i = {tid: i for i, tid in enumerate(tok_ids)}
        n_trials = 100000
        for _ in range(n_trials):
            tok = self.lib.pr7_sample_top20(c_logits, c_ids, 6, ctypes.byref(cfg), ctypes.byref(rng), None, None)
            counts[id_to_i[tok]] += 1

        chi2 = _chi_squared(counts, exp_probs, n_trials)
        # df = 5 -> critical value at alpha=0.001 is 20.515
        self.assertLess(chi2, 20.515, f"Softmax chi2={chi2:.3f}, counts={counts}")

    def test_df2_reject_sample_greedy_parity(self) -> None:
        # B=4, K=3: verify_ids = [anchor=1, d0=10, d1=20, d2=30]
        # Target top1 per row: row0=10 (match!), row1=20 (match!), row2=99 (mismatch!), row3=77
        verify_ids = (ctypes.c_uint32 * 4)(1, 10, 20, 30)
        draft_probs = (ctypes.c_float * 9)(
            0.8, 0.1, 0.1,
            0.8, 0.1, 0.1,
            0.8, 0.1, 0.1,
        )
        draft_ids = (ctypes.c_uint32 * 9)(
            10, 11, 12,
            20, 21, 22,
            30, 31, 32,
        )
        target_probs = (ctypes.c_float * 12)(
            0.7, 0.2, 0.1,
            0.6, 0.3, 0.1,
            0.9, 0.05, 0.05,
            0.5, 0.3, 0.2,
        )
        target_ids = (ctypes.c_uint32 * 12)(
            10, 11, 12,
            20, 21, 22,
            99, 30, 31,
            77, 78, 79,
        )
        out_c = (ctypes.c_uint32 * 4)()
        args = Pr7Df2RejectArgs(
            verify_ids=verify_ids,
            draft_probs=draft_probs,
            draft_ids=draft_ids,
            target_probs=target_probs,
            target_ids=target_ids,
            rng=None,
            out_committed=out_c,
            B=4,
            K=3,
            greedy_flag=1,
        )
        n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
        self.assertEqual(n_comm, 3)
        self.assertEqual(list(out_c[:3]), [10, 20, 99])

        # If row 2 also matches 30 -> all 3 drafts accepted + bonus token 77!
        target_ids[6] = 30
        n_comm2 = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
        self.assertEqual(n_comm2, 4)
        self.assertEqual(list(out_c[:4]), [10, 20, 30, 77])

    def test_df2_reject_sample_chi_squared_exact_target_recovery(self) -> None:
        """Prove Leviathan/Chen probabilistic rejection recovers EXACT p_target (200K trials)!"""
        # 6-token universe {100, 200, 300, 400, 500, 600} with deliberately skewed q vs p:
        #   100: q=0.50, p=0.10 (draft overestimates 5x -> heavy rejection!)
        #   200: q=0.25, p=0.25 (exact match)
        #   300: q=0.15, p=0.35 (draft underestimates -> residual mass!)
        #   400: q=0.10, p=0.00 (draft-only support -> ALWAYS rejected!)
        #   500: q=0.00, p=0.20 (target-only support -> ONLY reachable via residual!)
        #   600: q=0.00, p=0.10 (target-only support -> ONLY reachable via residual!)
        # Note also scrambled ID order between draft and target rows to test ID lookup!
        q_ids = [100, 200, 300, 400, 999, 998]
        q_probs = [0.50, 0.25, 0.15, 0.10, 0.0, 0.0]
        p_ids = [300, 200, 500, 100, 600, 400]
        p_probs = [0.35, 0.25, 0.20, 0.10, 0.10, 0.00]
        bonus_ids = [700, 701, 702, 703, 704, 705]
        bonus_probs = [0.40, 0.30, 0.20, 0.10, 0.0, 0.0]

        K = 6
        B = 2
        c_draft_p = (ctypes.c_float * K)(*q_probs)
        c_draft_i = (ctypes.c_uint32 * K)(*q_ids)
        c_targ_p = (ctypes.c_float * (B * K))(*(p_probs + bonus_probs))
        c_targ_i = (ctypes.c_uint32 * (B * K))(*(p_ids + bonus_ids))
        c_verify = (ctypes.c_uint32 * B)(1, 0)
        c_out = (ctypes.c_uint32 * B)()

        rng_draft = Pr7RngState()
        rng_ver = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng_draft), 0xCAFE1111)
        self.lib.pr7_rng_seed(ctypes.byref(rng_ver), 0xFACE2222)

        args = Pr7Df2RejectArgs(
            verify_ids=c_verify,
            draft_probs=c_draft_p,
            draft_ids=c_draft_i,
            target_probs=c_targ_p,
            target_ids=c_targ_i,
            rng=ctypes.pointer(rng_ver),
            out_committed=c_out,
            B=B,
            K=K,
            greedy_flag=0,
        )

        # Cumulative distribution for drawing draft x ~ q
        q_cdf = []
        acc = 0.0
        for tid, qp in zip(q_ids, q_probs):
            if qp > 0.0:
                acc += qp
                q_cdf.append((acc, tid))

        universe = [100, 200, 300, 500, 600]
        expected_p = [0.10, 0.25, 0.35, 0.20, 0.10]
        idx_map = {tid: i for i, tid in enumerate(universe)}
        obs = [0] * len(universe)
        bonus_obs = [0] * 4
        bonus_map = {700: 0, 701: 1, 702: 2, 703: 3}
        accepted_cnt = 0

        n_trials = 200000
        for _ in range(n_trials):
            u = self.lib.pr7_rng_next_f64(ctypes.byref(rng_draft))
            x = q_cdf[-1][1]
            for thresh, tid in q_cdf:
                if u < thresh:
                    x = tid
                    break
            c_verify[1] = x
            n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
            self.assertIn(n_comm, (1, 2))
            tok0 = c_out[0]
            self.assertIn(tok0, idx_map, f"Forbidden token {tok0} emitted (p=0!)")
            obs[idx_map[tok0]] += 1
            if n_comm == 2:
                accepted_cnt += 1
                bonus_obs[bonus_map[c_out[1]]] += 1

        # Theoretical acceptance rate = sum_x min(p(x), q(x)) = 0.10 + 0.25 + 0.15 = 0.50!
        emp_acc = accepted_cnt / n_trials
        self.assertAlmostEqual(emp_acc, 0.50, delta=0.006)

        # Exact Pearson chi-squared test on emitted token 0 vs p_target (df = 4, crit@0.001 = 18.467)
        chi2_tok0 = _chi_squared(obs, expected_p, n_trials)
        self.assertLess(chi2_tok0, 18.467, f"Token-0 chi2={chi2_tok0:.3f}, obs={obs}")

        # Bonus token distribution conditional on acceptance must match bonus_probs (df=3, crit@0.001 = 16.266)
        chi2_bonus = _chi_squared(bonus_obs, [0.40, 0.30, 0.20, 0.10], accepted_cnt)
        self.assertLess(chi2_bonus, 16.266, f"Bonus chi2={chi2_bonus:.3f}, obs={bonus_obs}")

    def test_df2_reject_sample_identical_distributions_full_accept_and_multistep(self) -> None:
        """When q == p across B=4, acceptance rate must be 100% and all 4 tokens emitted."""
        K = 4
        B = 4
        ids = [10, 20, 30, 40]
        probs = [0.4, 0.3, 0.2, 0.1]

        c_dp = (ctypes.c_float * ((B - 1) * K))(*(probs * (B - 1)))
        c_di = (ctypes.c_uint32 * ((B - 1) * K))(*(ids * (B - 1)))
        c_tp = (ctypes.c_float * (B * K))(*(probs * B))
        c_ti = (ctypes.c_uint32 * (B * K))(*(ids * B))
        c_ver = (ctypes.c_uint32 * B)(1, 10, 20, 30)
        c_out = (ctypes.c_uint32 * B)()
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 123456)

        args = Pr7Df2RejectArgs(
            verify_ids=c_ver,
            draft_probs=c_dp,
            draft_ids=c_di,
            target_probs=c_tp,
            target_ids=c_ti,
            rng=ctypes.pointer(rng),
            out_committed=c_out,
            B=B,
            K=K,
            greedy_flag=0,
        )
        for _ in range(500):
            n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
            self.assertEqual(n_comm, B)
            self.assertEqual(list(c_out[:3]), [10, 20, 30])
            self.assertIn(c_out[3], ids)

    def test_df2_reject_sample_b1_edge_and_invalid_args(self) -> None:
        K = 3
        c_tp = (ctypes.c_float * K)(0.6, 0.3, 0.1)
        c_ti = (ctypes.c_uint32 * K)(11, 22, 33)
        c_ver = (ctypes.c_uint32 * 1)(1)
        c_out = (ctypes.c_uint32 * 1)()
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 4242)

        # B=1 (zero draft tokens -> samples single bonus token from row 0)
        args = Pr7Df2RejectArgs(
            verify_ids=c_ver,
            draft_probs=None,
            draft_ids=None,
            target_probs=c_tp,
            target_ids=c_ti,
            rng=ctypes.pointer(rng),
            out_committed=c_out,
            B=1,
            K=K,
            greedy_flag=0,
        )
        seen = set()
        for _ in range(200):
            self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), 1)
            seen.add(c_out[0])
        self.assertEqual(seen, {11, 22, 33})

        # Trailing 0.0-prob forbidden token must NEVER be emitted even when sum(probs) < 1.0!
        c_tp_sub = (ctypes.c_float * 3)(0.5, 0.49, 0.0)
        c_ti_sub = (ctypes.c_uint32 * 3)(10, 20, 999)
        args_sub = Pr7Df2RejectArgs(
            verify_ids=c_ver, draft_probs=None, draft_ids=None,
            target_probs=c_tp_sub, target_ids=c_ti_sub,
            rng=ctypes.pointer(rng), out_committed=c_out, B=1, K=3, greedy_flag=0,
        )
        for _ in range(5000):
            self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_sub)), 1)
            self.assertIn(c_out[0], (10, 20))

        # NaN target probability must NEVER be accepted by ucomisd+jb!
        c_dp_n = (ctypes.c_float * 2)(1.0, 0.0)
        c_di_n = (ctypes.c_uint32 * 2)(55, 66)
        c_tp_n = (ctypes.c_float * 4)(float("nan"), 1.0, 1.0, 0.0)
        c_ti_n = (ctypes.c_uint32 * 4)(55, 66, 77, 88)
        c_ver_n = (ctypes.c_uint32 * 2)(1, 55)
        c_out_n = (ctypes.c_uint32 * 2)()
        args_nan = Pr7Df2RejectArgs(
            verify_ids=c_ver_n, draft_probs=c_dp_n, draft_ids=c_di_n,
            target_probs=c_tp_n, target_ids=c_ti_n,
            rng=ctypes.pointer(rng), out_committed=c_out_n, B=2, K=2, greedy_flag=0,
        )
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_nan)), 1)
        self.assertEqual(c_out_n[0], 66)

        # NULL rng / verify_ids / target_probs / target_ids return -1 (zero SIGSEGV!)
        args_nan.rng = None
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_nan)), -1)
        args_nan.rng = ctypes.pointer(rng)
        args_nan.verify_ids = None
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_nan)), -1)
        args_nan.verify_ids = c_ver_n
        args_nan.target_probs = None
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_nan)), -1)
        args_nan.target_probs = c_tp_n
        args_nan.target_ids = None
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args_nan)), -1)

        # Invalid B=0, B=9, K=0, K=21, NULL args -> -1
        self.assertEqual(self.lib.pr7_df2_reject_sample(None), -1)
        args.B = 0
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), -1)
        args.B = 9
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), -1)
        args.B = 1
        args.K = 0
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), -1)
        args.K = 21
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), -1)

    @staticmethod
    def _make_point_mass_draft(draft_toks: list[int], k_width: int = 20):
        """Build exact dflash2_runtime.inc SAM point-mass proposal buffers."""
        n = len(draft_toks)
        c_dp = (ctypes.c_float * (n * k_width))()
        c_di = (ctypes.c_uint32 * (n * k_width))()
        for j, tok in enumerate(draft_toks):
            base = j * k_width
            c_di[base] = tok
            c_dp[base] = 1.0
            for slot in range(1, k_width):
                c_di[base + slot] = 0xFFFFFFFF
                c_dp[base + slot] = 0.0
        return c_dp, c_di

    @staticmethod
    def _max_tvd(observed: list[int], expected_probs: list[float], n_trials: int) -> float:
        return 0.5 * sum(abs((obs / n_trials) - p) for obs, p in zip(observed, expected_probs))

    def test_sam_point_mass_reject_exact_marginals(self) -> None:
        """Prove point-mass q_j = delta_{x_j} recovers EXACT target marginal for p(x) in {0, 0.15, 0.5, 0.9, 1}."""
        K = 20
        B = 2
        n_trials = 50000
        other_ids = [101, 202, 303, 404]
        other_weights = [0.40, 0.30, 0.20, 0.10]
        bonus_ids = [801, 802, 803, 804]
        bonus_probs = [0.45, 0.25, 0.20, 0.10]

        cases = [
            ("p0_absent", 0.0, 9999, False, 19),
            ("p0_present", 0.0, 505, True, 0),
            ("p015_mid", 0.15, 505, True, 3),
            ("p050_tail", 0.50, 505, True, 19),
            ("p090_head", 0.90, 505, True, 0),
            ("p100_exact", 1.00, 505, True, 7),
        ]

        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0x5A172026)

        for label, px, draft_x, in_target, x_slot in cases:
            with self.subTest(case=label, px=px):
                t_ids = [0xFFFFFFFF] * (B * K)
                t_probs = [0.0] * (B * K)
                rem = 1.0 - px

                # Place other_ids avoiding x_slot
                avail_slots = [s for s in range(K) if s != x_slot]
                expected_map: dict[int, float] = {}
                if rem > 0.0:
                    for slot, tid, w in zip(avail_slots, other_ids, other_weights):
                        t_ids[slot] = tid
                        p_val = rem * w
                        t_probs[slot] = p_val
                        expected_map[tid] = p_val
                if in_target:
                    t_ids[x_slot] = draft_x
                    t_probs[x_slot] = px
                    if px > 0.0:
                        expected_map[draft_x] = px
                # Add an explicit 0.0-prob decoy token to verify zero leakage
                decoy_slot = avail_slots[len(other_ids)]
                t_ids[decoy_slot] = 7777
                t_probs[decoy_slot] = 0.0

                for i, (bid, bp) in enumerate(zip(bonus_ids, bonus_probs)):
                    t_ids[K + i] = bid
                    t_probs[K + i] = bp

                c_dp, c_di = self._make_point_mass_draft([draft_x], K)
                c_tp = (ctypes.c_float * (B * K))(*t_probs)
                c_ti = (ctypes.c_uint32 * (B * K))(*t_ids)
                c_ver = (ctypes.c_uint32 * B)(1, draft_x)
                c_out = (ctypes.c_uint32 * B)()

                args = Pr7Df2RejectArgs(
                    verify_ids=c_ver,
                    draft_probs=c_dp,
                    draft_ids=c_di,
                    target_probs=c_tp,
                    target_ids=c_ti,
                    rng=ctypes.pointer(rng),
                    out_committed=c_out,
                    B=B,
                    K=K,
                    greedy_flag=0,
                )

                universe = list(expected_map.keys())
                exp_p = [expected_map[tid] for tid in universe]
                idx_map = {tid: i for i, tid in enumerate(universe)}
                obs = [0] * len(universe)
                bonus_obs = [0] * len(bonus_ids)
                b_map = {tid: i for i, tid in enumerate(bonus_ids)}
                acc_cnt = 0

                for _ in range(n_trials):
                    n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
                    self.assertIn(n_comm, (1, 2))
                    tok0 = c_out[0]
                    self.assertIn(tok0, idx_map, f"{label}: forbidden token {tok0} emitted")
                    obs[idx_map[tok0]] += 1
                    if n_comm == 2:
                        self.assertEqual(tok0, draft_x)
                        acc_cnt += 1
                        bonus_obs[b_map[c_out[1]]] += 1

                if px == 0.0:
                    self.assertEqual(acc_cnt, 0)
                elif px == 1.0:
                    self.assertEqual(acc_cnt, n_trials)
                else:
                    sigma = math.sqrt(px * (1.0 - px) / n_trials)
                    self.assertAlmostEqual(acc_cnt / n_trials, px, delta=4.5 * sigma)

                tvd = self._max_tvd(obs, exp_p, n_trials)
                if len(universe) == 1:
                    self.assertEqual(tvd, 0.0)
                else:
                    chi2 = _chi_squared(obs, exp_p, n_trials)
                    # alpha=0.001 critical values: df=3 -> 16.266, df=4 -> 18.467
                    crit = 16.266 if len(universe) == 4 else 18.467
                    self.assertLess(chi2, crit, f"{label}: chi2={chi2:.3f}, tvd={tvd:.5f}, obs={obs}")
                    self.assertLess(tvd, 0.008, f"{label}: tvd={tvd:.5f}")

                if acc_cnt >= 5000:
                    b_chi2 = _chi_squared(bonus_obs, bonus_probs, acc_cnt)
                    self.assertLess(b_chi2, 16.266, f"{label}: bonus chi2={b_chi2:.3f}, obs={bonus_obs}")

    def test_sam_point_mass_multitoken_chains_b2_to_b8(self) -> None:
        """Verify exact commit-length & marginal laws for point-mass chains across B=2..8 (50K trials each)."""
        K = 20
        n_trials = 50000
        # Chi-squared critical values at alpha=0.0005 for df = 1..7
        crit_by_df = {1: 12.116, 2: 15.202, 3: 17.730, 4: 19.997, 5: 22.105, 6: 24.103, 7: 26.018}
        step_px = [0.85, 0.80, 0.75, 0.90, 0.70, 0.85, 0.65]
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0xC4A14B8)

        for B in range(2, 9):
            with self.subTest(B=B):
                k_draft = B - 1
                draft_toks = [1000 + j * 10 for j in range(k_draft)]
                t_ids = [0xFFFFFFFF] * (B * K)
                t_probs = [0.0] * (B * K)
                alt_a = [1001 + j * 10 for j in range(k_draft)]
                alt_b = [1002 + j * 10 for j in range(k_draft)]

                for j in range(k_draft):
                    px = step_px[j]
                    rem = 1.0 - px
                    base = j * K
                    t_ids[base + 0] = alt_a[j]
                    t_probs[base + 0] = rem * 0.6
                    t_ids[base + 1] = draft_toks[j]
                    t_probs[base + 1] = px
                    t_ids[base + 2] = alt_b[j]
                    t_probs[base + 2] = rem * 0.4
                # Bonus row B-1
                b_base = k_draft * K
                bonus_ids = [9000, 9001, 9002]
                bonus_probs = [0.5, 0.3, 0.2]
                for i, (bid, bp) in enumerate(zip(bonus_ids, bonus_probs)):
                    t_ids[b_base + i] = bid
                    t_probs[b_base + i] = bp

                c_dp, c_di = self._make_point_mass_draft(draft_toks, K)
                c_tp = (ctypes.c_float * (B * K))(*t_probs)
                c_ti = (ctypes.c_uint32 * (B * K))(*t_ids)
                c_ver = (ctypes.c_uint32 * B)(42, *draft_toks)
                c_out = (ctypes.c_uint32 * B)()

                args = Pr7Df2RejectArgs(
                    verify_ids=c_ver,
                    draft_probs=c_dp,
                    draft_ids=c_di,
                    target_probs=c_tp,
                    target_ids=c_ti,
                    rng=ctypes.pointer(rng),
                    out_committed=c_out,
                    B=B,
                    K=K,
                    greedy_flag=0,
                )

                len_obs = [0] * B
                pos_obs = [[0, 0, 0] for _ in range(k_draft)]
                bonus_obs = [0, 0, 0]

                for _ in range(n_trials):
                    n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
                    self.assertTrue(1 <= n_comm <= B, f"B={B}: bad n_comm={n_comm}")
                    len_obs[n_comm - 1] += 1
                    for j in range(min(n_comm, k_draft)):
                        tok = c_out[j]
                        if j < n_comm - 1:
                            self.assertEqual(tok, draft_toks[j])
                            pos_obs[j][0] += 1
                        elif n_comm == B:
                            self.assertEqual(tok, draft_toks[j])
                            pos_obs[j][0] += 1
                        elif tok == alt_a[j]:
                            pos_obs[j][1] += 1
                        elif tok == alt_b[j]:
                            pos_obs[j][2] += 1
                        else:
                            self.fail(f"B={B}, j={j}: unexpected rejection token {tok}")
                    if n_comm == B:
                        bt = c_out[k_draft]
                        bonus_obs[bt - 9000] += 1

                # Exact theoretical commit-length probabilities
                exp_len = []
                surv = 1.0
                for j in range(k_draft):
                    exp_len.append(surv * (1.0 - step_px[j]))
                    surv *= step_px[j]
                exp_len.append(surv)

                chi2_len = _chi_squared(len_obs, exp_len, n_trials)
                tvd_len = self._max_tvd(len_obs, exp_len, n_trials)
                self.assertLess(
                    chi2_len, crit_by_df[B - 1],
                    f"B={B}: len chi2={chi2_len:.3f}, tvd={tvd_len:.5f}, obs={len_obs}",
                )
                # Expected L1/2 sampling TVD scales as sqrt(B / N); at N=50K, B<=8,
                # Cauchy-Schwarz ceiling at alpha=0.0005 is 0.5*sqrt(26.018/50000)=0.0114.
                self.assertLess(tvd_len, 0.012, f"B={B}: tvd={tvd_len:.5f}")

                # Conditional marginal at every position j given prefix accepted (n_comm >= j+1)
                for j in range(k_draft):
                    n_j = sum(pos_obs[j])
                    px = step_px[j]
                    exp_j = [px, (1.0 - px) * 0.6, (1.0 - px) * 0.4]
                    chi2_j = _chi_squared(pos_obs[j], exp_j, n_j)
                    self.assertLess(chi2_j, 15.202, f"B={B}, j={j}: chi2={chi2_j:.3f}, obs={pos_obs[j]}")

                n_bonus = sum(bonus_obs)
                self.assertEqual(n_bonus, len_obs[B - 1])
                chi2_b = _chi_squared(bonus_obs, bonus_probs, n_bonus)
                self.assertLess(chi2_b, 15.202, f"B={B}: bonus chi2={chi2_b:.3f}, obs={bonus_obs}")

    def test_sam_point_mass_b1_plain_fallback_exact(self) -> None:
        """mode==0 (B=1, k_draft=0) must sample exact p_target[0] without reading draft buffers."""
        K = 20
        n_trials = 50000
        ids = [11, 22, 33, 44, 55] + [0xFFFFFFFF] * 15
        probs = [0.35, 0.25, 0.20, 0.12, 0.08] + [0.0] * 15
        c_tp = (ctypes.c_float * K)(*probs)
        c_ti = (ctypes.c_uint32 * K)(*ids)
        c_ver = (ctypes.c_uint32 * 1)(7)
        c_out = (ctypes.c_uint32 * 1)()
        # Poisoned draft buffers (simulating stale g_df2_draft_* when mode==0 skips filling them)
        c_poison_p = (ctypes.c_float * K)(*([float("nan")] * K))
        c_poison_i = (ctypes.c_uint32 * K)(*([11] * K))
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0xB1FA11)

        args = Pr7Df2RejectArgs(
            verify_ids=c_ver,
            draft_probs=c_poison_p,
            draft_ids=c_poison_i,
            target_probs=c_tp,
            target_ids=c_ti,
            rng=ctypes.pointer(rng),
            out_committed=c_out,
            B=1,
            K=K,
            greedy_flag=0,
        )
        idx_map = {11: 0, 22: 1, 33: 2, 44: 3, 55: 4}
        obs = [0] * 5
        for _ in range(n_trials):
            self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), 1)
            obs[idx_map[c_out[0]]] += 1
        chi2 = _chi_squared(obs, probs[:5], n_trials)
        tvd = self._max_tvd(obs, probs[:5], n_trials)
        self.assertLess(chi2, 18.467, f"B=1 fallback chi2={chi2:.3f}, tvd={tvd:.5f}, obs={obs}")
        self.assertLess(tvd, 0.008)

    def test_sam_point_mass_presence_penalty_top_p_top_k(self) -> None:
        """End-to-end pr7_sample_top20 -> point-mass pr7_df2_reject_sample with penalty, top_p, top_k."""
        K = 20
        B = 4  # anchor + duplicate SAM draft chain [200, 200, 300]
        n_trials = 50000
        tok_ids = [100 + i * 100 for i in range(K)]
        row_logits = [
            [4.2, 4.0, 3.6, 3.1, 2.5, 2.0] + [-3.0] * 14,
            [3.8, 4.3, 3.7, 2.9, 2.1, 1.5] + [-3.0] * 14,
            [3.5, 4.1, 3.9, 3.2, 2.4, 1.8] + [-3.0] * 14,
            [4.0, 3.4, 3.3, 2.8, 2.2, 1.0] + [-3.0] * 14,
        ]
        # Verify IDs contain duplicate token 200 (not initially present) and 100 (already present)
        verify_list = [100, 200, 200, 300]
        draft_toks = verify_list[1:]

        pres = (ctypes.c_uint64 * 3880)()
        self.lib.pr7_presence_reset(pres)
        self.lib.pr7_presence_mark(pres, 100)  # anchor already committed

        cfg = Pr7SamplerCfg(temperature=0.7, top_p=0.85, top_k=5, presence_penalty=1.2)
        c_tp = (ctypes.c_float * (B * K))()
        c_ti = (ctypes.c_uint32 * (B * K))(*(tok_ids * B))

        # Mirror df2_verify_reject_block tentative presence marking + reverse restore
        orig_pres = [0] * (B - 1)
        for j in range(B):
            if j > 0:
                tid = verify_list[j]
                orig_pres[j - 1] = self.lib.pr7_presence_has(pres, tid)
                self.lib.pr7_presence_mark(pres, tid)
            c_logits = (ctypes.c_float * K)(*row_logits[j])
            c_ids = (ctypes.c_uint32 * K)(*tok_ids)
            out_row = (ctypes.c_float * K)()
            self.lib.pr7_sample_top20(c_logits, c_ids, K, ctypes.byref(cfg), None, pres, out_row)
            for i in range(K):
                c_tp[j * K + i] = out_row[i]

        # Reverse restore and assert exact initial presence bitset (only 100 marked!)
        for j in range(B - 2, -1, -1):
            if orig_pres[j] == 0:
                tid = verify_list[j + 1]
                pres[tid >> 6] &= ~(1 << (tid & 63))
        self.assertEqual(self.lib.pr7_presence_has(pres, 100), 1)
        self.assertEqual(self.lib.pr7_presence_has(pres, 200), 0)
        self.assertEqual(self.lib.pr7_presence_has(pres, 300), 0)

        # Verify top_k=5 + top_p=0.85 excluded tail slots strictly have 0.0 probability
        for j in range(B):
            row_p = [float(c_tp[j * K + i]) for i in range(K)]
            self.assertAlmostEqual(sum(row_p), 1.0, places=5)
            self.assertEqual(sum(1 for p in row_p[5:] if p > 0.0), 0)

        c_dp, c_di = self._make_point_mass_draft(draft_toks, K)
        c_ver = (ctypes.c_uint32 * B)(*verify_list)
        c_out = (ctypes.c_uint32 * B)()
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0x9E4A17)
        args = Pr7Df2RejectArgs(
            verify_ids=c_ver,
            draft_probs=c_dp,
            draft_ids=c_di,
            target_probs=c_tp,
            target_ids=c_ti,
            rng=ctypes.pointer(rng),
            out_committed=c_out,
            B=B,
            K=K,
            greedy_flag=0,
        )

        # Check exact position-0 and position-1 (conditional on accept-0, with 200 penalized!) marginals
        pos0_counts = {tid: 0 for tid in tok_ids}
        pos1_counts = {tid: 0 for tid in tok_ids}
        n_pos1 = 0
        for _ in range(n_trials):
            n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
            self.assertTrue(1 <= n_comm <= B)
            t0 = c_out[0]
            self.assertGreater(c_tp[tok_ids.index(t0)], 0.0, f"Excluded token {t0} emitted at pos 0")
            pos0_counts[t0] += 1
            if n_comm >= 2:
                self.assertEqual(t0, 200)
                t1 = c_out[1]
                self.assertGreater(c_tp[K + tok_ids.index(t1)], 0.0, f"Excluded token {t1} emitted at pos 1")
                pos1_counts[t1] += 1
                n_pos1 += 1

        for label, row_idx, cnt_map, n_tot in [
            ("pos0", 0, pos0_counts, n_trials),
            ("pos1_penalized_dup", 1, pos1_counts, n_pos1),
        ]:
            active = [(tid, float(c_tp[row_idx * K + i])) for i, tid in enumerate(tok_ids) if c_tp[row_idx * K + i] > 0.0]
            obs = [cnt_map[tid] for tid, _ in active]
            exp_p = [p for _, p in active]
            z = sum(exp_p)
            exp_p = [p / z for p in exp_p]
            chi2 = _chi_squared(obs, exp_p, n_tot)
            tvd = self._max_tvd(obs, exp_p, n_tot)
            self.assertLess(chi2, 20.515, f"{label}: chi2={chi2:.3f}, tvd={tvd:.5f}, obs={obs}")
            self.assertLess(tvd, 0.008)

        # Also check T=0 + presence_penalty (greedy_flag=1): row 0 raw top is 100 (4.2) -> penalized 3.0 < 200 (4.0),
        # row 1 raw top is 200 (4.3) -> penalized 3.1 < 300 (3.7), so greedy commits [200, 300] (n_comm=2)!
        args.greedy_flag = 1
        args.rng = None
        self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), 2)
        self.assertEqual(list(c_out[:2]), [200, 300])

    def test_sam_point_mass_nan_and_fp32_ulp_safety(self) -> None:
        """NaN target slots, 0xFFFFFFFF sentinels, and 1-ULP FP32 sum<1 never corrupt point-mass reject."""
        K = 20
        B = 2
        rng = Pr7RngState()
        self.lib.pr7_rng_seed(ctypes.byref(rng), 0x4A45AFE)
        c_dp, c_di = self._make_point_mass_draft([555], K)
        c_ver = (ctypes.c_uint32 * B)(1, 555)
        c_out = (ctypes.c_uint32 * B)()

        # Case 1: p(draft) = NaN, p(other) = NaN, only valid token is 666
        t_ids = [555, 777, 666] + [0xFFFFFFFF] * 17 + [888] + [0xFFFFFFFF] * 19
        t_probs = [float("nan"), float("nan"), 1.0] + [0.0] * 17 + [1.0] + [0.0] * 19
        args = Pr7Df2RejectArgs(
            verify_ids=c_ver,
            draft_probs=c_dp,
            draft_ids=c_di,
            target_probs=(ctypes.c_float * (B * K))(*t_probs),
            target_ids=(ctypes.c_uint32 * (B * K))(*t_ids),
            rng=ctypes.pointer(rng),
            out_committed=c_out,
            B=B,
            K=K,
            greedy_flag=0,
        )
        for _ in range(1000):
            self.assertEqual(self.lib.pr7_df2_reject_sample(ctypes.byref(args)), 1)
            self.assertEqual(c_out[0], 666)

        # Case 2: p(draft) = 0.5, another slot is NaN, valid residual is 666 (0.5) -> NaN never emitted
        t_probs2 = [0.5, float("nan"), 0.5] + [0.0] * 17 + [1.0] + [0.0] * 19
        args.target_probs = (ctypes.c_float * (B * K))(*t_probs2)
        seen = set()
        for _ in range(2000):
            n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
            self.assertIn(n_comm, (1, 2))
            seen.add(c_out[0])
            if n_comm == 2:
                self.assertEqual(c_out[0], 555)
                self.assertEqual(c_out[1], 888)
        self.assertEqual(seen, {555, 666})

        # Case 3: sub-normalized single-support target (both 1.0f - 1 ULP and 0.5f with
        # zero residual mass) -> .dr_res_fallback cleanly emits 555, never 0xFFFFFFFF sentinel
        almost_one_f32 = 1.0 - (2.0 ** -24)
        self.assertLess(ctypes.c_float(almost_one_f32).value, 1.0)
        for p_sub in (almost_one_f32, 0.5):
            t_probs3 = [p_sub, 0.0, 0.0] + [0.0] * 17 + [1.0] + [0.0] * 19
            args.target_probs = (ctypes.c_float * (B * K))(*t_probs3)
            for _ in range(2000):
                n_comm = self.lib.pr7_df2_reject_sample(ctypes.byref(args))
                self.assertIn(n_comm, (1, 2))
                self.assertEqual(c_out[0], 555)


if __name__ == "__main__":
    unittest.main(verbosity=2)
