#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bit-exact Volta SM70 (Tesla V100) MUFU SFU ROM unit tests for toolchain/emu_sm70.py.

Pins all 7 Volta SM70 FP32 MUFU instructions (RCP, RSQ, SQRT, EX2, LG2, SIN, COS)
against golden hardware bit patterns captured directly from Tesla V100 (SM 7.0),
covering:
  - Piecewise-quadratic SFU ROM evaluation and 15-bit truncated squarer S15(v)
  - Special values (+/-0, +/-subnormal FTZ, +/-Inf, NaN -> 0x7FFFFFFF, negative args)
  - RCP subnormal-output FTZ boundary (|x| >= 2^126)
  - RSQ even-power-of-2 bypass (x = 2^(2k) -> 2^(-k)) and negative-subnormal -> -Inf
  - EX2 one's-complement negative fractional split, -126 underflow, +128 overflow
  - LG2 Q38->Q36 one's-complement negative exponent combination (including 0.5 -> 0xBF7FFFFE)
  - Bare MUFU.SIN/COS turns-domain 25-bit phase, Q1 bitwise-inversion mirror, tiny/huge args
  - End-to-end SM70 SASS execution via Sm70Emulator (including FMUL.RZ prescale & .abs/.neg)
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "toolchain"))

import codec
from emu_sm70 import (
    ConstantMemory,
    DecodeError,
    GlobalMemory,
    Sm70Emulator,
    _mufu_s15,
    mufu_v100_cos,
    mufu_v100_ex2,
    mufu_v100_f32,
    mufu_v100_lg2,
    mufu_v100_rcp,
    mufu_v100_rsq,
    mufu_v100_sin,
    mufu_v100_sqrt,
)

# ---------------------------------------------------------------------------
# Golden Tesla V100 (SM 7.0) Silicon Vectors
# ---------------------------------------------------------------------------
V100_RCP_EDGES = (
    ('+0.0', 0x00000000, 0x7f800000),
    ('-0.0', 0x80000000, 0xff800000),
    ('+min_sub', 0x00000001, 0x7f800000),
    ('-min_sub', 0x80000001, 0xff800000),
    ('+mid_sub', 0x00400000, 0x7f800000),
    ('-mid_sub', 0x80400000, 0xff800000),
    ('+max_sub', 0x007fffff, 0x7f800000),
    ('-max_sub', 0x807fffff, 0xff800000),
    ('+min_norm', 0x00800000, 0x7e800000),
    ('-min_norm', 0x80800000, 0xfe800000),
    ('+0.25', 0x3e800000, 0x40800000),
    ('-0.25', 0xbe800000, 0xc0800000),
    ('+0.5', 0x3f000000, 0x40000000),
    ('-0.5', 0xbf000000, 0xc0000000),
    ('+1.0-ulp', 0x3f7fffff, 0x3f800001),
    ('+1.0', 0x3f800000, 0x3f800000),
    ('+1.0+ulp', 0x3f800001, 0x3f7ffffe),
    ('-1.0', 0xbf800000, 0xbf800000),
    ('+2.0-ulp', 0x3fffffff, 0x3f000001),
    ('+2.0', 0x40000000, 0x3f000000),
    ('-2.0', 0xc0000000, 0xbf000000),
    ('+4.0', 0x40800000, 0x3e800000),
    ('+max_norm', 0x7f7fffff, 0x00000000),
    ('-max_norm', 0xff7fffff, 0x80000000),
    ('+Inf', 0x7f800000, 0x00000000),
    ('-Inf', 0xff800000, 0x80000000),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_RSQ_EDGES = (
    ('+0.0', 0x00000000, 0x7f800000),
    ('-0.0', 0x80000000, 0xff800000),
    ('+min_sub', 0x00000001, 0x7f800000),
    ('-min_sub', 0x80000001, 0xff800000),
    ('+mid_sub', 0x00400000, 0x7f800000),
    ('-mid_sub', 0x80400000, 0xff800000),
    ('+max_sub', 0x007fffff, 0x7f800000),
    ('-max_sub', 0x807fffff, 0xff800000),
    ('+min_norm', 0x00800000, 0x5f000000),
    ('-min_norm', 0x80800000, 0x7fffffff),
    ('+0.25', 0x3e800000, 0x40000000),
    ('-0.25', 0xbe800000, 0x7fffffff),
    ('+0.5', 0x3f000000, 0x3fb504f2),
    ('-0.5', 0xbf000000, 0x7fffffff),
    ('+1.0-ulp', 0x3f7fffff, 0x3f800000),
    ('+1.0', 0x3f800000, 0x3f800000),
    ('+1.0+ulp', 0x3f800001, 0x3f7ffffe),
    ('-1.0', 0xbf800000, 0x7fffffff),
    ('+2.0-ulp', 0x3fffffff, 0x3f3504f4),
    ('+2.0', 0x40000000, 0x3f3504f2),
    ('-2.0', 0xc0000000, 0x7fffffff),
    ('+4.0', 0x40800000, 0x3f000000),
    ('+max_norm', 0x7f7fffff, 0x1f800000),
    ('-max_norm', 0xff7fffff, 0x7fffffff),
    ('+Inf', 0x7f800000, 0x00000000),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_SQRT_EDGES = (
    ('+0.0', 0x00000000, 0x00000000),
    ('-0.0', 0x80000000, 0x80000000),
    ('+min_sub', 0x00000001, 0x00000000),
    ('-min_sub', 0x80000001, 0x80000000),
    ('+mid_sub', 0x00400000, 0x00000000),
    ('-mid_sub', 0x80400000, 0x80000000),
    ('+max_sub', 0x007fffff, 0x00000000),
    ('-max_sub', 0x807fffff, 0x80000000),
    ('+min_norm', 0x00800000, 0x20000000),
    ('-min_norm', 0x80800000, 0x7fffffff),
    ('+0.25', 0x3e800000, 0x3f000000),
    ('-0.25', 0xbe800000, 0x7fffffff),
    ('+0.5', 0x3f000000, 0x3f3504f3),
    ('-0.5', 0xbf000000, 0x7fffffff),
    ('+1.0-ulp', 0x3f7fffff, 0x3f7fffff),
    ('+1.0', 0x3f800000, 0x3f800000),
    ('+1.0+ulp', 0x3f800001, 0x3f800000),
    ('-1.0', 0xbf800000, 0x7fffffff),
    ('+2.0-ulp', 0x3fffffff, 0x3fb504f3),
    ('+2.0', 0x40000000, 0x3fb504f3),
    ('-2.0', 0xc0000000, 0x7fffffff),
    ('+4.0', 0x40800000, 0x40000000),
    ('+max_norm', 0x7f7fffff, 0x5f7fffff),
    ('-max_norm', 0xff7fffff, 0x7fffffff),
    ('+Inf', 0x7f800000, 0x7f800000),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_EX2_EDGES = (
    ('+0.0', 0x00000000, 0x3f800000),
    ('-0.0', 0x80000000, 0x3f800000),
    ('+min_sub', 0x00000001, 0x3f800000),
    ('-min_sub', 0x80000001, 0x3f800000),
    ('+mid_sub', 0x00400000, 0x3f800000),
    ('-mid_sub', 0x80400000, 0x3f800000),
    ('+max_sub', 0x007fffff, 0x3f800000),
    ('-max_sub', 0x807fffff, 0x3f800000),
    ('+min_norm', 0x00800000, 0x3f800000),
    ('-min_norm', 0x80800000, 0x3f800000),
    ('+0.25', 0x3e800000, 0x3f9837f1),
    ('-0.25', 0xbe800000, 0x3f5744fc),
    ('+0.5', 0x3f000000, 0x3fb504f3),
    ('-0.5', 0xbf000000, 0x3f3504f2),
    ('+1.0-ulp', 0x3f7fffff, 0x3fffffff),
    ('+1.0', 0x3f800000, 0x40000000),
    ('+1.0+ulp', 0x3f800001, 0x40000001),
    ('-1.0', 0xbf800000, 0x3f000000),
    ('+2.0-ulp', 0x3fffffff, 0x407fffff),
    ('+2.0', 0x40000000, 0x40800000),
    ('-2.0', 0xc0000000, 0x3e800000),
    ('+4.0', 0x40800000, 0x41800000),
    ('+max_norm', 0x7f7fffff, 0x7f800000),
    ('-max_norm', 0xff7fffff, 0x00000000),
    ('+Inf', 0x7f800000, 0x7f800000),
    ('-Inf', 0xff800000, 0x00000000),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_LG2_EDGES = (
    ('+0.0', 0x00000000, 0xff800000),
    ('-0.0', 0x80000000, 0xff800000),
    ('+min_sub', 0x00000001, 0xff800000),
    ('-min_sub', 0x80000001, 0xff800000),
    ('+mid_sub', 0x00400000, 0xff800000),
    ('-mid_sub', 0x80400000, 0xff800000),
    ('+max_sub', 0x007fffff, 0xff800000),
    ('-max_sub', 0x807fffff, 0xff800000),
    ('+min_norm', 0x00800000, 0xc2fbffff),
    ('-min_norm', 0x80800000, 0x7fffffff),
    ('+0.25', 0x3e800000, 0xbfffffff),
    ('-0.25', 0xbe800000, 0x7fffffff),
    ('+0.5', 0x3f000000, 0xbf7ffffe),
    ('-0.5', 0xbf000000, 0x7fffffff),
    ('+1.0-ulp', 0x3f7fffff, 0xb24b4000),
    ('+1.0', 0x3f800000, 0x00000000),
    ('+1.0+ulp', 0x3f800001, 0x3495f600),
    ('-1.0', 0xbf800000, 0x7fffffff),
    ('+2.0-ulp', 0x3fffffff, 0x3f7fffff),
    ('+2.0', 0x40000000, 0x3f800000),
    ('-2.0', 0xc0000000, 0x7fffffff),
    ('+4.0', 0x40800000, 0x40000000),
    ('+max_norm', 0x7f7fffff, 0x42ffffff),
    ('-max_norm', 0xff7fffff, 0x7fffffff),
    ('+Inf', 0x7f800000, 0x7f800000),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_SIN_RAW_EDGES = (
    ('+0.0', 0x00000000, 0x00000000),
    ('-0.0', 0x80000000, 0x80000000),
    ('+min_sub', 0x00000001, 0x00000000),
    ('-min_sub', 0x80000001, 0x80000000),
    ('+mid_sub', 0x00400000, 0x00000000),
    ('-mid_sub', 0x80400000, 0x80000000),
    ('+max_sub', 0x007fffff, 0x00000000),
    ('-max_sub', 0x807fffff, 0x80000000),
    ('+min_norm', 0x00800000, 0x00000000),
    ('-min_norm', 0x80800000, 0x80000000),
    ('+0.25', 0x3e800000, 0x3f800000),
    ('-0.25', 0xbe800000, 0xbf800000),
    ('+0.5', 0x3f000000, 0x80000000),
    ('-0.5', 0xbf000000, 0x00000000),
    ('+1.0-ulp', 0x3f7fffff, 0xb4491200),
    ('+1.0', 0x3f800000, 0x00000000),
    ('+1.0+ulp', 0x3f800001, 0x35491200),
    ('-1.0', 0xbf800000, 0x80000000),
    ('+2.0-ulp', 0x3fffffff, 0xb516cd80),
    ('+2.0', 0x40000000, 0x00000000),
    ('-2.0', 0xc0000000, 0x80000000),
    ('+4.0', 0x40800000, 0x00000000),
    ('+max_norm', 0x7f7fffff, 0x00000000),
    ('-max_norm', 0xff7fffff, 0x80000000),
    ('+Inf', 0x7f800000, 0x7fffffff),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_COS_RAW_EDGES = (
    ('+0.0', 0x00000000, 0x3f800000),
    ('-0.0', 0x80000000, 0x3f800000),
    ('+min_sub', 0x00000001, 0x3f800000),
    ('-min_sub', 0x80000001, 0x3f800000),
    ('+mid_sub', 0x00400000, 0x3f800000),
    ('-mid_sub', 0x80400000, 0x3f800000),
    ('+max_sub', 0x007fffff, 0x3f800000),
    ('-max_sub', 0x807fffff, 0x3f800000),
    ('+min_norm', 0x00800000, 0x3f800000),
    ('-min_norm', 0x80800000, 0x3f800000),
    ('+0.25', 0x3e800000, 0x80000000),
    ('-0.25', 0xbe800000, 0x80000000),
    ('+0.5', 0x3f000000, 0xbf800000),
    ('-0.5', 0xbf000000, 0xbf800000),
    ('+1.0-ulp', 0x3f7fffff, 0x3f800000),
    ('+1.0', 0x3f800000, 0x3f800000),
    ('+1.0+ulp', 0x3f800001, 0x3f800000),
    ('-1.0', 0xbf800000, 0x3f800000),
    ('+2.0-ulp', 0x3fffffff, 0x3f800000),
    ('+2.0', 0x40000000, 0x3f800000),
    ('-2.0', 0xc0000000, 0x3f800000),
    ('+4.0', 0x40800000, 0x3f800000),
    ('+max_norm', 0x7f7fffff, 0x3f800000),
    ('-max_norm', 0xff7fffff, 0x3f800000),
    ('+Inf', 0x7f800000, 0x7fffffff),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_SIN_PTX_EDGES = (
    ('+0.0', 0x00000000, 0x00000000),
    ('-0.0', 0x80000000, 0x80000000),
    ('+min_sub', 0x00000001, 0x00000000),
    ('-min_sub', 0x80000001, 0x80000000),
    ('+mid_sub', 0x00400000, 0x00000000),
    ('-mid_sub', 0x80400000, 0x80000000),
    ('+max_sub', 0x007fffff, 0x00000000),
    ('-max_sub', 0x807fffff, 0x80000000),
    ('+min_norm', 0x00800000, 0x00000000),
    ('-min_norm', 0x80800000, 0x80000000),
    ('+0.25', 0x3e800000, 0x3e7d5776),
    ('-0.25', 0xbe800000, 0xbe7d5776),
    ('+0.5', 0x3f000000, 0x3ef57740),
    ('-0.5', 0xbf000000, 0xbef57740),
    ('+1.0-ulp', 0x3f7fffff, 0x3f576aa3),
    ('+1.0', 0x3f800000, 0x3f576aa3),
    ('+1.0+ulp', 0x3f800001, 0x3f576aa4),
    ('-1.0', 0xbf800000, 0xbf576aa3),
    ('+2.0-ulp', 0x3fffffff, 0x3f68c7b7),
    ('+2.0', 0x40000000, 0x3f68c7b6),
    ('-2.0', 0xc0000000, 0xbf68c7b6),
    ('+4.0', 0x40800000, 0xbf41bdcd),
    ('+max_norm', 0x7f7fffff, 0x00000000),
    ('-max_norm', 0xff7fffff, 0x80000000),
    ('+Inf', 0x7f800000, 0x7fffffff),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_COS_PTX_EDGES = (
    ('+0.0', 0x00000000, 0x3f800000),
    ('-0.0', 0x80000000, 0x3f800000),
    ('+min_sub', 0x00000001, 0x3f800000),
    ('-min_sub', 0x80000001, 0x3f800000),
    ('+mid_sub', 0x00400000, 0x3f800000),
    ('-mid_sub', 0x80400000, 0x3f800000),
    ('+max_sub', 0x007fffff, 0x3f800000),
    ('-max_sub', 0x807fffff, 0x3f800000),
    ('+min_norm', 0x00800000, 0x3f800000),
    ('-min_norm', 0x80800000, 0x3f800000),
    ('+0.25', 0x3e800000, 0x3f780aa4),
    ('-0.25', 0xbe800000, 0x3f780aa4),
    ('+0.5', 0x3f000000, 0x3f60a940),
    ('-0.5', 0xbf000000, 0x3f60a940),
    ('+1.0-ulp', 0x3f7fffff, 0x3f0a5141),
    ('+1.0', 0x3f800000, 0x3f0a5141),
    ('+1.0+ulp', 0x3f800001, 0x3f0a513e),
    ('-1.0', 0xbf800000, 0x3f0a5141),
    ('+2.0-ulp', 0x3fffffff, 0xbed5112a),
    ('+2.0', 0x40000000, 0xbed51130),
    ('-2.0', 0xc0000000, 0xbed51130),
    ('+4.0', 0x40800000, 0xbf27552f),
    ('+max_norm', 0x7f7fffff, 0x3f800000),
    ('-max_norm', 0xff7fffff, 0x3f800000),
    ('+Inf', 0x7f800000, 0x7fffffff),
    ('-Inf', 0xff800000, 0x7fffffff),
    ('qNaN_pos', 0x7fc00000, 0x7fffffff),
    ('qNaN_neg', 0xffc00000, 0x7fffffff),
    ('sNaN_pos', 0x7f800001, 0x7fffffff),
    ('sNaN_neg', 0xff800001, 0x7fffffff),
    ('canon_NaN', 0x7fffffff, 0x7fffffff),
    ('neg_canon_NaN', 0xffffffff, 0x7fffffff),
    ('payload_NaN_pos', 0x7fc12345, 0x7fffffff),
    ('payload_NaN_neg', 0xffd54321, 0x7fffffff),
)

V100_RCP_SUBNORMAL_OUT = (
    ('+e-126_f0x0', 0x00800000, 0x7e800000),
    ('+e-126_f0x7fffff', 0x00ffffff, 0x7e000001),
    ('+e126_f0x0', 0x7e800000, 0x00800000),
    ('+e126_f0x1', 0x7e800001, 0x00000000),
    ('+e126_f0x2', 0x7e800002, 0x00000000),
    ('+e126_f0x3', 0x7e800003, 0x00000000),
    ('+e126_f0x4', 0x7e800004, 0x00000000),
    ('+e126_f0x8', 0x7e800008, 0x00000000),
    ('+e126_f0x3fffff', 0x7ebfffff, 0x00000000),
    ('+e126_f0x400000', 0x7ec00000, 0x00000000),
    ('+e126_f0x7ffffe', 0x7efffffe, 0x00000000),
    ('+e126_f0x7fffff', 0x7effffff, 0x00000000),
    ('+e127_f0x0', 0x7f000000, 0x00000000),
    ('+e127_f0x1', 0x7f000001, 0x00000000),
    ('+e127_f0x2', 0x7f000002, 0x00000000),
    ('+e127_f0x3', 0x7f000003, 0x00000000),
    ('+e127_f0x4', 0x7f000004, 0x00000000),
    ('+e127_f0x8', 0x7f000008, 0x00000000),
    ('+e127_f0x3fffff', 0x7f3fffff, 0x00000000),
    ('+e127_f0x400000', 0x7f400000, 0x00000000),
    ('+e127_f0x7ffffe', 0x7f7ffffe, 0x00000000),
    ('+e127_f0x7fffff', 0x7f7fffff, 0x00000000),
    ('-e-126_f0x0', 0x80800000, 0xfe800000),
    ('-e-126_f0x7fffff', 0x80ffffff, 0xfe000001),
    ('-e126_f0x0', 0xfe800000, 0x80800000),
    ('-e126_f0x1', 0xfe800001, 0x80000000),
    ('-e126_f0x2', 0xfe800002, 0x80000000),
    ('-e126_f0x3', 0xfe800003, 0x80000000),
    ('-e126_f0x4', 0xfe800004, 0x80000000),
    ('-e126_f0x8', 0xfe800008, 0x80000000),
    ('-e126_f0x3fffff', 0xfebfffff, 0x80000000),
    ('-e126_f0x400000', 0xfec00000, 0x80000000),
    ('-e126_f0x7ffffe', 0xfefffffe, 0x80000000),
    ('-e126_f0x7fffff', 0xfeffffff, 0x80000000),
    ('-e127_f0x0', 0xff000000, 0x80000000),
    ('-e127_f0x1', 0xff000001, 0x80000000),
    ('-e127_f0x2', 0xff000002, 0x80000000),
    ('-e127_f0x3', 0xff000003, 0x80000000),
    ('-e127_f0x4', 0xff000004, 0x80000000),
    ('-e127_f0x8', 0xff000008, 0x80000000),
    ('-e127_f0x3fffff', 0xff3fffff, 0x80000000),
    ('-e127_f0x400000', 0xff400000, 0x80000000),
    ('-e127_f0x7ffffe', 0xff7ffffe, 0x80000000),
    ('-e127_f0x7fffff', 0xff7fffff, 0x80000000),
)

V100_EX2_BOUNDARIES = (
    ('val_-150.0', 0xc3160000, 0x00000000),
    ('val_-128.0', 0xc3000000, 0x00000000),
    ('val_-127.0', 0xc2fe0000, 0x00000000),
    ('val_-126.0', 0xc2fc0000, 0x00800000),
    ('val_-125.5', 0xc2fb0000, 0x00b504f2),
    ('val_127.5', 0x42ff0000, 0x7f3504f3),
    ('val_127.99999', 0x42ffffff, 0x7f7fffa8),
    ('val_128.0', 0x43000000, 0x7f800000),
    ('anchor_-126.0_d-1', 0xc2fbffff, 0x0080002c),
    ('anchor_-126.0_d0', 0xc2fc0000, 0x00800000),
    ('anchor_-126.0_d1', 0xc2fc0001, 0x00000000),
    ('anchor_128.0_d-1', 0x42ffffff, 0x7f7fffa8),
    ('anchor_128.0_d0', 0x43000000, 0x7f800000),
    ('+2m1_f0x0', 0x3f000000, 0x3fb504f3),
    ('+2m1_f0x1', 0x3f000001, 0x3fb504f3),
    ('+2m23_f0x0', 0x34000000, 0x3f800001),
    ('+2m24_f0x0', 0x33800000, 0x3f800000),
    ('-2m1_f0x0', 0xbf000000, 0x3f3504f2),
    ('-2m1_f0x1', 0xbf000001, 0x3f3504f2),
    ('-2m23_f0x0', 0xb4000000, 0x3f7ffffe),
    ('-2m24_f0x0', 0xb3800000, 0x3f800000),
    ('-2m25_f0x0', 0xb3000000, 0x3f800000),
    ('-2m126_f0x0', 0x80800000, 0x3f800000),
    ('n-10_f0.5', 0xc1180000, 0x3ab504f2),
    ('n-1_f0.25', 0xbf400000, 0x3f1837f0),
    ('n-1_f0.5', 0xbf000000, 0x3f3504f2),
    ('n-1_f0.75', 0xbe800000, 0x3f5744fc),
    ('n-1_f0.125', 0xbf600000, 0x3f0b95c1),
    ('n0_f0.25', 0x3e800000, 0x3f9837f1),
    ('n0_f0.5', 0x3f000000, 0x3fb504f3),
    ('n0_f0.75', 0x3f400000, 0x3fd744fd),
    ('n0_f0.125', 0x3e000000, 0x3f8b95c3),
    ('n1_f0.5', 0x3fc00000, 0x403504f3),
    ('n10_f0.5', 0x41280000, 0x44b504f3),
)

V100_LG2_BOUNDARIES = (
    ('e-126_f0x0', 0x00800000, 0xc2fbffff),
    ('e-126_f0x1', 0x00800001, 0xc2fbffff),
    ('e-126_f0x2', 0x00800002, 0xc2fbffff),
    ('e-126_f0x400000', 0x00c00000, 0xc2fad47f),
    ('e-126_f0x7ffffe', 0x00fffffe, 0xc2fa0000),
    ('e-126_f0x7fffff', 0x00ffffff, 0xc2fa0000),
    ('e-1_f0x0', 0x3f000000, 0xbf7ffffe),
    ('e-1_f0x1', 0x3f000001, 0xbf7ffffb),
    ('e-1_f0x2', 0x3f000002, 0xbf7ffff8),
    ('e-1_f0x400000', 0x3f400000, 0xbed47fc9),
    ('e-1_f0x7ffffe', 0x3f7ffffe, 0xb3d38800),
    ('e-1_f0x7fffff', 0x3f7fffff, 0xb24b4000),
    ('e0_f0x0', 0x3f800000, 0x00000000),
    ('e0_f0x1', 0x3f800001, 0x3495f600),
    ('e0_f0x2', 0x3f800002, 0x34f24a00),
    ('e0_f0x400000', 0x3fc00000, 0x3f15c01b),
    ('e0_f0x7ffffe', 0x3ffffffe, 0x3f7ffffe),
    ('e0_f0x7fffff', 0x3fffffff, 0x3f7fffff),
    ('e1_f0x0', 0x40000000, 0x3f800000),
    ('e1_f0x1', 0x40000001, 0x3f800002),
    ('e1_f0x2', 0x40000002, 0x3f800003),
    ('e1_f0x400000', 0x40400000, 0x3fcae00d),
    ('e1_f0x7ffffe', 0x407ffffe, 0x3fffffff),
    ('e1_f0x7fffff', 0x407fffff, 0x3fffffff),
    ('e127_f0x0', 0x7f000000, 0x42fe0000),
    ('e127_f0x1', 0x7f000001, 0x42fe0000),
    ('e127_f0x2', 0x7f000002, 0x42fe0000),
    ('e127_f0x400000', 0x7f400000, 0x42ff2b80),
    ('e127_f0x7ffffe', 0x7f7ffffe, 0x42ffffff),
    ('e127_f0x7fffff', 0x7f7fffff, 0x42ffffff),
    ('cross_em1_0x3f7ffff0', 0x3f7ffff0, 0xb5af5880),
    ('cross_em1_0x3f7ffff1', 0x3f7ffff1, 0xb5a3b680),
    ('cross_em1_0x3f7ffff2', 0x3f7ffff2, 0xb5981500),
    ('cross_em1_0x3f7ffff3', 0x3f7ffff3, 0xb58c7300),
    ('cross_em1_0x3f7ffff4', 0x3f7ffff4, 0xb580ff80),
    ('cross_em1_0x3f7ffff5', 0x3f7ffff5, 0xb56abb00),
    ('cross_em1_0x3f7ffff6', 0x3f7ffff6, 0xb5537800),
    ('cross_em1_0x3f7ffff7', 0x3f7ffff7, 0xb53c3400),
    ('cross_em1_0x3f7ffff8', 0x3f7ffff8, 0xb525aa00),
    ('cross_em1_0x3f7ffff9', 0x3f7ffff9, 0xb50e6600),
    ('cross_em1_0x3f7ffffa', 0x3f7ffffa, 0xb4ee4600),
    ('cross_em1_0x3f7ffffb', 0x3f7ffffb, 0xb4bfbe00),
    ('cross_em1_0x3f7ffffc', 0x3f7ffffc, 0xb491f000),
    ('cross_em1_0x3f7ffffd', 0x3f7ffffd, 0xb446d000),
    ('cross_em1_0x3f7ffffe', 0x3f7ffffe, 0xb3d38800),
    ('cross_em1_0x3f7fffff', 0x3f7fffff, 0xb24b4000),
    ('cross_em1_0x3f76aa9e', 0x3f76aa9e, 0xbd5b78e9),
    ('cross_em1_0x3f7cc2fe', 0x3f7cc2fe, 0xbc967434),
)

V100_SINCOS_QUADRANTS = (
    ('q_0.0_d0', 0x00000000, 0x00000000, 0x3f800000),
    ('q_0.0_d1', 0x00000001, 0x00000000, 0x3f800000),
    ('q_0.0_d2', 0x00000002, 0x00000000, 0x3f800000),
    ('q_0.25_d-2', 0x3e7ffffe, 0x3f800000, 0x00000000),
    ('q_0.25_d-1', 0x3e7fffff, 0x3f800000, 0x00000000),
    ('q_0.25_d0', 0x3e800000, 0x3f800000, 0x80000000),
    ('q_0.25_d1', 0x3e800001, 0x3f800000, 0xb4491200),
    ('q_0.25_d2', 0x3e800002, 0x3f800000, 0xb4c91200),
    ('q_0.5_d-2', 0x3efffffe, 0x34491200, 0xbf800000),
    ('q_0.5_d-1', 0x3effffff, 0x00000000, 0xbf800000),
    ('q_0.5_d0', 0x3f000000, 0x80000000, 0xbf800000),
    ('q_0.5_d1', 0x3f000001, 0xb4c91200, 0xbf800000),
    ('q_0.5_d2', 0x3f000002, 0xb5491200, 0xbf800000),
    ('q_0.75_d-2', 0x3f3ffffe, 0xbf800000, 0xb516cd80),
    ('q_0.75_d-1', 0x3f3fffff, 0xbf800000, 0xb4491200),
    ('q_0.75_d0', 0x3f400000, 0xbf800000, 0x00000000),
    ('q_0.75_d1', 0x3f400001, 0xbf800000, 0x34c91200),
    ('q_0.75_d2', 0x3f400002, 0xbf800000, 0x35491200),
    ('q_1.0_d-2', 0x3f7ffffe, 0xb516cd80, 0x3f800000),
    ('q_1.0_d-1', 0x3f7fffff, 0xb4491200, 0x3f800000),
    ('q_1.0_d0', 0x3f800000, 0x00000000, 0x3f800000),
    ('q_1.0_d1', 0x3f800001, 0x35491200, 0x3f800000),
    ('q_1.0_d2', 0x3f800002, 0x35c91200, 0x3f800000),
    ('q_1.25_d-2', 0x3f9ffffe, 0x3f7fffff, 0x35afefc0),
    ('q_1.25_d-1', 0x3f9fffff, 0x3f800000, 0x3516cd80),
    ('q_1.25_d0', 0x3fa00000, 0x3f800000, 0x80000000),
    ('q_1.25_d1', 0x3fa00001, 0x3f800000, 0xb5491200),
    ('q_1.25_d2', 0x3fa00002, 0x3f800000, 0xb5c91200),
    ('q_-0.25_d-2', 0xbe7ffffe, 0xbf800000, 0x00000000),
    ('q_-0.25_d-1', 0xbe7fffff, 0xbf800000, 0x00000000),
    ('q_-0.25_d0', 0xbe800000, 0xbf800000, 0x80000000),
    ('q_-0.25_d1', 0xbe800001, 0xbf800000, 0xb4491200),
    ('q_-0.25_d2', 0xbe800002, 0xbf800000, 0xb4c91200),
    ('q_-0.5_d-2', 0xbefffffe, 0xb4491200, 0xbf800000),
    ('q_-0.5_d-1', 0xbeffffff, 0x80000000, 0xbf800000),
    ('q_-0.5_d0', 0xbf000000, 0x00000000, 0xbf800000),
    ('q_-0.5_d1', 0xbf000001, 0x34c91200, 0xbf800000),
    ('q_-0.5_d2', 0xbf000002, 0x35491200, 0xbf800000),
    ('q_-0.75_d-2', 0xbf3ffffe, 0x3f800000, 0xb516cd80),
    ('q_-0.75_d-1', 0xbf3fffff, 0x3f800000, 0xb4491200),
    ('q_-0.75_d0', 0xbf400000, 0x3f800000, 0x00000000),
    ('q_-0.75_d1', 0xbf400001, 0x3f800000, 0x34c91200),
    ('q_-0.75_d2', 0xbf400002, 0x3f800000, 0x35491200),
    ('q_-1.0_d-2', 0xbf7ffffe, 0x3516cd80, 0x3f800000),
    ('q_-1.0_d-1', 0xbf7fffff, 0x34491200, 0x3f800000),
    ('q_-1.0_d0', 0xbf800000, 0x80000000, 0x3f800000),
    ('q_-1.0_d1', 0xbf800001, 0xb5491200, 0x3f800000),
    ('q_-1.0_d2', 0xbf800002, 0xb5c91200, 0x3f800000),
)

V100_SINCOS_PHASE_BITS = (
    ('e124_j0', 0x3e000000, 0x3f3504f2, 0x3f3504f3),
    ('e124_j1', 0x3e000001, 0x3f3504f2, 0x3f3504f3),
    ('e124_j2', 0x3e000002, 0x3f3504f4, 0x3f3504f1),
    ('e124_j3', 0x3e000003, 0x3f3504f4, 0x3f3504f1),
    ('e124_j4', 0x3e000004, 0x3f3504f6, 0x3f3504ef),
    ('e124_j5', 0x3e000005, 0x3f3504f6, 0x3f3504ef),
    ('e124_j6', 0x3e000006, 0x3f3504f9, 0x3f3504ec),
    ('e124_j7', 0x3e000007, 0x3f3504f9, 0x3f3504ec),
    ('e124_j8', 0x3e000008, 0x3f3504fb, 0x3f3504ea),
    ('e124_j9', 0x3e000009, 0x3f3504fb, 0x3f3504ea),
    ('e124_j10', 0x3e00000a, 0x3f3504fd, 0x3f3504e8),
    ('e124_j11', 0x3e00000b, 0x3f3504fd, 0x3f3504e8),
    ('e124_j12', 0x3e00000c, 0x3f3504ff, 0x3f3504e6),
    ('e124_j13', 0x3e00000d, 0x3f3504ff, 0x3f3504e6),
    ('e124_j14', 0x3e00000e, 0x3f350502, 0x3f3504e3),
    ('e124_j15', 0x3e00000f, 0x3f350502, 0x3f3504e3),
    ('e123_j0', 0x3d800000, 0x3ec3ef15, 0x3f6c835e),
    ('e123_j1', 0x3d800001, 0x3ec3ef15, 0x3f6c835e),
    ('e123_j2', 0x3d800002, 0x3ec3ef15, 0x3f6c835e),
    ('e123_j3', 0x3d800003, 0x3ec3ef15, 0x3f6c835e),
    ('e123_j4', 0x3d800004, 0x3ec3ef1a, 0x3f6c835c),
    ('e123_j5', 0x3d800005, 0x3ec3ef1a, 0x3f6c835c),
    ('e123_j6', 0x3d800006, 0x3ec3ef1a, 0x3f6c835c),
    ('e123_j7', 0x3d800007, 0x3ec3ef1a, 0x3f6c835c),
    ('e123_j8', 0x3d800008, 0x3ec3ef20, 0x3f6c835b),
    ('e123_j9', 0x3d800009, 0x3ec3ef20, 0x3f6c835b),
    ('e123_j10', 0x3d80000a, 0x3ec3ef20, 0x3f6c835b),
    ('e123_j11', 0x3d80000b, 0x3ec3ef20, 0x3f6c835b),
    ('e125_j0', 0x3e800000, 0x3f800000, 0x80000000),
    ('e125_j1', 0x3e800001, 0x3f800000, 0xb4491200),
    ('e125_j2', 0x3e800002, 0x3f800000, 0xb4c91200),
    ('e125_j3', 0x3e800003, 0x3f800000, 0xb516cd80),
    ('e125_j4', 0x3e800004, 0x3f800000, 0xb5491200),
    ('e125_j5', 0x3e800005, 0x3f800000, 0xb57b5680),
    ('e125_j6', 0x3e800006, 0x3f800000, 0xb596cd80),
    ('e125_j7', 0x3e800007, 0x3f7fffff, 0xb5afefc0),
    ('e125_j8', 0x3e800008, 0x3f800000, 0xb5c91200),
    ('e125_j9', 0x3e800009, 0x3f800000, 0xb5e23440),
    ('e125_j10', 0x3e80000a, 0x3f800000, 0xb5fb5680),
    ('e125_j11', 0x3e80000b, 0x3f7fffff, 0xb60a3c60),
    ('e125_j12', 0x3e80000c, 0x3f800000, 0xb616cd80),
    ('e125_j13', 0x3e80000d, 0x3f7fffff, 0xb6235ea0),
    ('e125_j14', 0x3e80000e, 0x3f7fffff, 0xb62fefc0),
    ('e125_j15', 0x3e80000f, 0x3f7fffff, 0xb63c80e0),
)

V100_SINCOS_TINY_HUGE = (
    ('+2m3', 0x3e000000, 0x3f3504f2, 0x3f3504f3),
    ('-2m3', 0xbe000000, 0xbf3504f2, 0x3f3504f3),
    ('+2m10', 0x3a800000, 0x3bc91040, 0x3f7ffec5),
    ('-2m10', 0xba800000, 0xbbc91040, 0x3f7ffec5),
    ('+2m24', 0x33800000, 0x34c91200, 0x3f800000),
    ('-2m24', 0xb3800000, 0xb4c91200, 0x3f800000),
    ('+2m25', 0x33000000, 0x34491200, 0x3f800000),
    ('-2m25', 0xb3000000, 0xb4491200, 0x3f800000),
    ('+2m26', 0x32800000, 0x00000000, 0x3f800000),
    ('-2m26', 0xb2800000, 0x80000000, 0x3f800000),
    ('+2m126', 0x00800000, 0x00000000, 0x3f800000),
    ('-2m126', 0x80800000, 0x80000000, 0x3f800000),
    ('+2p0_plus1ulp', 0x3f800001, 0x35491200, 0x3f800000),
    ('+2p0_maxf', 0x3fffffff, 0xb516cd80, 0x3f800000),
    ('+2p1_1p25', 0x40200000, 0x80000000, 0xbf800000),
    ('+2p10_plus1ulp', 0x44800001, 0x3a4911c8, 0x3f7ffffb),
    ('+2p10_maxf', 0x44ffffff, 0xba49053d, 0x3f7ffffa),
    ('+2p22_plus1ulp', 0x4a800001, 0x80000000, 0xbf800000),
    ('+2p23_plus1ulp', 0x4b000001, 0x00000000, 0x3f800000),
    ('+2p24_plus1ulp', 0x4b800001, 0x00000000, 0x3f800000),
    ('+2p32_maxf', 0x4fffffff, 0x00000000, 0x3f800000),
    ('+2p127', 0x7f000000, 0x00000000, 0x3f800000),
    ('-2p127', 0xff000000, 0x80000000, 0x3f800000),
    ('+2p127_maxf', 0x7f7fffff, 0x00000000, 0x3f800000),
)

def _asm_words(text: str) -> bytes:
    """Assemble SM70 SASS text via toolchain/codec.py into raw 16-byte words."""
    return codec.assemble(text, arch="SM70")


def _run_mufu_kernel(sass_text: str, in_u32: int) -> int:
    """Execute a 1-warp SM70 SASS snippet loading R2 from c[0x0][0x160] and storing R4."""
    code = _asm_words(sass_text)
    gmem = GlobalMemory()
    out_va = 0x10_0000_0000
    gmem.map_region(out_va, 64, name="out")
    cbuf = ConstantMemory()
    cbuf.write_u32(0x160, in_u32)
    cbuf.write_u64(0x168, out_va)
    emu = Sm70Emulator(code, gmem=gmem, cbuf=cbuf, check_scoreboard=False)
    emu.run_grid(grid=(1, 1, 1), block=(32, 1, 1))
    return struct.unpack("<I", gmem.read_raw(out_va, 4))[0]


class TestVoltaMufuBitExact(unittest.TestCase):
    def test_s15_truncated_squarer_identity(self) -> None:
        for v in range(256):
            self.assertEqual(_mufu_s15(v), 0, f"v={v}")
        self.assertEqual(_mufu_s15(256), 2)
        for v in (255, 256, 257, 511, 1023, 4095, 12345, 16383, 16384, 32767):
            ref = 0
            for m in range(15):
                if (v >> m) & 1:
                    for n in range(15):
                        if m + n >= 14 and ((v >> n) & 1):
                            ref += 1 << (m + n)
            self.assertEqual(_mufu_s15(v), ref >> 15, f"v={v}")
            delta = ((v * v) >> 15) - _mufu_s15(v)
            self.assertTrue(0 <= delta <= 7, f"v={v} delta={delta}")

    def test_rcp_edges_and_subnormal_output_ftz(self) -> None:
        for case, x_u, want in V100_RCP_EDGES + V100_RCP_SUBNORMAL_OUT:
            got = mufu_v100_rcp(x_u)
            self.assertEqual(got, want, f"RCP {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(4, x_u), want)

    def test_rsq_edges_and_power_of_two_bypass(self) -> None:
        for case, x_u, want in V100_RSQ_EDGES:
            got = mufu_v100_rsq(x_u)
            self.assertEqual(got, want, f"RSQ {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(5, x_u), want)
        self.assertEqual(mufu_v100_rsq(0x80000001), 0xFF800000)
        self.assertEqual(mufu_v100_rsq(0x3F800000), 0x3F800000)
        self.assertEqual(mufu_v100_rsq(0x3F800001), 0x3F7FFFFE)

    def test_sqrt_edges_and_subnormal_ftz(self) -> None:
        for case, x_u, want in V100_SQRT_EDGES:
            got = mufu_v100_sqrt(x_u)
            self.assertEqual(got, want, f"SQRT {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(8, x_u), want)
        self.assertEqual(mufu_v100_sqrt(0x807FFFFF), 0x80000000)

    def test_ex2_edges_neg_ones_complement_and_boundaries(self) -> None:
        for case, x_u, want in V100_EX2_EDGES + V100_EX2_BOUNDARIES:
            got = mufu_v100_ex2(x_u)
            self.assertEqual(got, want, f"EX2 {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(2, x_u), want)
        self.assertEqual(mufu_v100_ex2(0xBF000000), 0x3F3504F2)
        self.assertEqual(mufu_v100_ex2(0x3F000000), 0x3FB504F3)
        self.assertEqual(mufu_v100_ex2(0xC2FC0000), 0x00800000)
        self.assertEqual(mufu_v100_ex2(0xC2FC0001), 0x00000000)

    def test_lg2_edges_and_negative_exponent_ones_complement(self) -> None:
        for case, x_u, want in V100_LG2_EDGES + V100_LG2_BOUNDARIES:
            got = mufu_v100_lg2(x_u)
            self.assertEqual(got, want, f"LG2 {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(3, x_u), want)
        self.assertEqual(mufu_v100_lg2(0x3F000000), 0xBF7FFFFE)
        self.assertEqual(mufu_v100_lg2(0x3E800000), 0xBFFFFFFF)
        self.assertEqual(mufu_v100_lg2(0x80000001), 0xFF800000)

    def test_sincos_raw_edges_quadrants_phase_bits_and_tiny_huge(self) -> None:
        for case, x_u, want in V100_SIN_RAW_EDGES:
            got = mufu_v100_sin(x_u)
            self.assertEqual(got, want, f"SIN_RAW {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(1, x_u), want)
        for case, x_u, want in V100_COS_RAW_EDGES:
            got = mufu_v100_cos(x_u)
            self.assertEqual(got, want, f"COS_RAW {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}")
            self.assertEqual(mufu_v100_f32(0, x_u), want)
        for group_name, rows in (
            ("quadrants", V100_SINCOS_QUADRANTS),
            ("phase_bits", V100_SINCOS_PHASE_BITS),
            ("tiny_huge", V100_SINCOS_TINY_HUGE),
        ):
            for case, x_u, want_s, want_c in rows:
                got_s = mufu_v100_sin(x_u)
                got_c = mufu_v100_cos(x_u)
                self.assertEqual(
                    got_s, want_s,
                    f"SIN {group_name}/{case} ({x_u:#010x}): got={got_s:#010x} want={want_s:#010x}",
                )
                self.assertEqual(
                    got_c, want_c,
                    f"COS {group_name}/{case} ({x_u:#010x}): got={got_c:#010x} want={want_c:#010x}",
                )

    def test_emulator_sass_mufu_and_fmul_rz_ptx_trig_path(self) -> None:
        for op_name, fn, x_u in (
            ("RCP", mufu_v100_rcp, 0xC3160000),
            ("RSQ", mufu_v100_rsq, 0x3F800001),
            ("EX2", mufu_v100_ex2, 0xBF000000),
            ("LG2", mufu_v100_lg2, 0x3F7FFFFF),
            ("SIN", mufu_v100_sin, 0x3E800007),
            ("COS", mufu_v100_cos, 0x3E800007),
        ):
            sass = (
                "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]\n"
                "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x168]\n"
                "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x16c]\n"
                f"MUFU.{op_name} R4, R2\n"
                "STG.E.SYS [R6+0x0], R4\n"
                "EXIT\n"
            )
            got = _run_mufu_kernel(sass, x_u)
            self.assertEqual(got, fn(x_u), f"SASS MUFU.{op_name}({x_u:#010x})")

        # Full PTX sin.approx.ftz.f32 / cos.approx.ftz.f32 SASS sequence:
        # FMUL.RZ R2, R2, 0x3e22f983 (hi bits [79:78] = 3 -> 0xC000) + MUFU.SIN/COS
        base_sin = _asm_words(
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]\n"
            "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x168]\n"
            "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x16c]\n"
            "FMUL R2, R2, 0x3e22f983\n"
            "MUFU.SIN R4, R2\n"
            "STG.E.SYS [R6+0x0], R4\n"
            "EXIT\n"
        )
        buf_sin = bytearray(base_sin)
        lo, hi = struct.unpack_from("<QQ", buf_sin, 3 * 16)
        struct.pack_into("<QQ", buf_sin, 3 * 16, lo, hi | 0xC000)

        buf_cos = bytearray(buf_sin)
        lo_m, hi_m = struct.unpack_from("<QQ", buf_cos, 4 * 16)
        struct.pack_into("<QQ", buf_cos, 4 * 16, lo_m, hi_m & ~(0x3F << 10))

        for label, code_bytes, golden in (
            ("SIN_PTX", bytes(buf_sin), V100_SIN_PTX_EDGES),
            ("COS_PTX", bytes(buf_cos), V100_COS_PTX_EDGES),
        ):
            for case, x_u, want in golden:
                gmem = GlobalMemory()
                out_va = 0x10_0000_0000
                gmem.map_region(out_va, 64, name="out")
                cbuf = ConstantMemory()
                cbuf.write_u32(0x160, x_u)
                cbuf.write_u64(0x168, out_va)
                emu = Sm70Emulator(code_bytes, gmem=gmem, cbuf=cbuf, check_scoreboard=False)
                emu.run_grid(grid=(1, 1, 1), block=(32, 1, 1))
                got = struct.unpack("<I", gmem.read_raw(out_va, 4))[0]
                self.assertEqual(
                    got, want,
                    f"SASS {label} {case} ({x_u:#010x}): got={got:#010x} want={want:#010x}",
                )

    def test_mufu_neg_abs_modifiers_and_unsupported_subop(self) -> None:
        base = bytearray(_asm_words(
            "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160]\n"
            "IMAD.MOV.U32 R6, RZ, RZ, c[0x0][0x168]\n"
            "IMAD.MOV.U32 R7, RZ, RZ, c[0x0][0x16c]\n"
            "MUFU.RCP R4, R2\n"
            "STG.E.SYS [R6+0x0], R4\n"
            "EXIT\n"
        ))
        lo, hi = struct.unpack_from("<QQ", base, 3 * 16)
        struct.pack_into("<QQ", base, 3 * 16, lo | (3 << 62), hi)
        gmem = GlobalMemory()
        out_va = 0x10_0000_0000
        gmem.map_region(out_va, 64, name="out")
        cbuf = ConstantMemory()
        cbuf.write_u32(0x160, 0x40000000)
        cbuf.write_u64(0x168, out_va)
        emu = Sm70Emulator(bytes(base), gmem=gmem, cbuf=cbuf, check_scoreboard=False)
        emu.run_grid(grid=(1, 1, 1), block=(32, 1, 1))
        got = struct.unpack("<I", gmem.read_raw(out_va, 4))[0]
        self.assertEqual(got, 0xBF000000)

        bad = bytearray(base)
        lo, hi = struct.unpack_from("<QQ", bad, 3 * 16)
        struct.pack_into("<QQ", bad, 3 * 16, lo & ~(3 << 62), (hi & ~(0x3F << 10)) | (15 << 10))
        with self.assertRaises(DecodeError):
            emu2 = Sm70Emulator(bytes(bad), gmem=gmem, cbuf=cbuf, check_scoreboard=False)
            emu2.run_grid(grid=(1, 1, 1), block=(32, 1, 1))
        with self.assertRaises(ValueError):
            mufu_v100_f32(15, 0x3F800000)


if __name__ == "__main__":
    unittest.main()
