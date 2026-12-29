#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-GPU functional Volta SM70 (GV100) SASS 32-lane SIMT warp emulator.

Clean-room Python oracle inspired by the independent-decoder and per-lane
safety-trap architecture of MisaZhu/ewokos's MIT-licensed nv_emu.c, tailored
to voltasm's Volta SM70 128-bit binary format (including HMMA.884 Tensor Core
steps, SHFL, LDS/STS with 32-bank conflict telemetry, ATOMG, FP64 bundles,
Volta ITS convergence barriers BSSY/BSYNC/WARPSYNC, and multi-warp BAR.SYNC).

The binary decoder extracts bitfields directly from raw 128-bit instruction
words (or NASM-assembled ELF64 .o .rodata sections) without importing or
trusting the assembler encoder (toolchain/isa.py / toolchain/codec.py).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import functools
import math
import os
from pathlib import Path
import struct
from typing import Dict, List, Optional, Sequence, Tuple


LANES = 32
REG_RZ = 255
PRED_PT = 7
UR_URZ = 63

# Lane execution states under Volta Independent Thread Scheduling (ITS)
ST_RUN = 0
ST_WAIT_BSYNC = 1
ST_WAIT_WARPSYNC = 2
ST_WAIT_BAR = 3
ST_EXIT = 4
ST_ABSENT = 5

# Operand kinds
K_NONE = 0
K_REG = 1
K_IMM = 2
K_CB = 3

# Special register numbers (S2R / CS2R)
SR_LANEID = 0x00
SR_CLOCKLO = 0x04
SR_TID_X = 0x21
SR_TID_Y = 0x22
SR_TID_Z = 0x23
SR_CTAID_X = 0x25
SR_CTAID_Y = 0x26
SR_CTAID_Z = 0x27
SR_CLOCKHI = 0x50
SR_GLOBALTIMERLO = 0x52
SR_GLOBALTIMERHI = 0x53
SR_SRZ = 0xFF

# Memory element size codes (bits [75:73] on Volta SM70 LDG/STG/LDS/STS/LDC)
MEM_SIZE_BYTES = {
    0: 1,   # .U8
    1: 1,   # .S8
    2: 2,   # .U16
    3: 2,   # .S16
    4: 4,   # .32 (default)
    5: 8,   # .64
    6: 16,  # .128
}


# ---------------------------------------------------------------------------
# Hardware Safety Trap Exceptions
# ---------------------------------------------------------------------------


class EmuTrapError(RuntimeError):
    """Base class for all Volta SM70 hardware safety traps."""


class DecodeError(EmuTrapError):
    """Illegal or unsupported 128-bit SM70 instruction encoding."""


class UninitRegError(EmuTrapError):
    """Active lane read an uninitialized GPR or predicate register."""


class MisalignedRegError(EmuTrapError):
    """Odd/unaligned register index on a 64-bit or 128-bit bundle operand."""


class OOBMemoryError(EmuTrapError):
    """Out-of-bounds global, shared, or constant memory access."""


class MisalignedAddrError(EmuTrapError):
    """Unaligned global, shared, or constant memory address."""


class InvalidAddrSpaceError(EmuTrapError):
    """Invalid address-space qualifier (e.g. non-zero UR base on .E mem op)."""


class DeadlockError(EmuTrapError):
    """Divergent convergence/CTA barrier misuse or watchdog step overflow."""


class ScoreboardHazardError(EmuTrapError):
    """Missing scoreboard wait barrier (RAW/WAR/WAW) or illegal barrier 6."""


# ---------------------------------------------------------------------------
# IEEE-754 Bit-Level Helpers (FP16 non-FTZ, FP32, FP64)
# ---------------------------------------------------------------------------


def _bits(word: int, lo: int, hi: int) -> int:
    return (word >> lo) & ((1 << (hi - lo)) - 1)


def _sext(val: int, width: int) -> int:
    sign = 1 << (width - 1)
    return (val ^ sign) - sign


def _u32(val: int) -> int:
    return val & 0xFFFFFFFF


def _s32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if (val & 0x80000000) else val


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f32_to_u32(val: float) -> int:
    if math.isnan(val):
        return 0x7FC00000
    try:
        return struct.unpack("<I", struct.pack("<f", val))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, val) < 0.0 else 0x7F800000


def u16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_u16(val: float) -> int:
    if math.isnan(val):
        return 0x7E00
    try:
        return struct.unpack("<H", struct.pack("<e", val))[0]
    except OverflowError:
        return 0xFC00 if math.copysign(1.0, val) < 0.0 else 0x7C00


def u64_to_f64(lo: int, hi: int) -> float:
    return struct.unpack("<d", struct.pack("<II", lo & 0xFFFFFFFF, hi & 0xFFFFFFFF))[0]


def f64_to_u64_pair(val: float) -> Tuple[int, int]:
    if math.isnan(val):
        return (0x00000000, 0x7FF80000)
    raw = struct.pack("<d", val)
    return struct.unpack("<II", raw)


def _apply_f32_mod(val: float, neg: bool, absv: bool) -> float:
    bits = f32_to_u32(val)
    if absv:
        bits &= 0x7FFFFFFF
    if neg:
        bits ^= 0x80000000
    return u32_to_f32(bits)


def _apply_f64_mod(val: float, neg: bool, absv: bool) -> float:
    lo, hi = f64_to_u64_pair(val)
    if absv:
        hi &= 0x7FFFFFFF
    if neg:
        hi ^= 0x80000000
    return u64_to_f64(lo, hi)


def _round_rn_even(x: float) -> int:
    """IEEE-754 round-to-nearest-even to integer."""
    if math.isnan(x):
        return 0
    return int(round(x))


def _f64_to_f32_rnd(s: float, rnd: int) -> int:
    """Round an exact FP64 value to FP32 bits under IEEE-754 mode (0=RN,1=RM,2=RP,3=RZ)."""
    if math.isnan(s):
        return 0x7FC00000
    if math.isinf(s):
        return 0xFF800000 if s < 0 else 0x7F800000
    u = f32_to_u32(s)
    if rnd == 0:
        return u
    r = u32_to_f32(u)
    if r == s:
        return u
    if rnd == 1:  # RM (-inf)
        if r > s:
            if u == 0x00000000:
                return 0x80000001
            return (u + 1) if (u & 0x80000000) else (u - 1)
    elif rnd == 2:  # RP (+inf)
        if r < s:
            if u == 0x80000000:
                return 0x00000001
            return (u - 1) if (u & 0x80000000) else (u + 1)
    elif rnd == 3:  # RZ (toward zero)
        if abs(r) > abs(s):
            return u - 1
    return u


def _f64_to_f16_rnd(s: float, rnd: int) -> int:
    """Round an exact FP64 value to IEEE-754 FP16 bits (0=RN,1=RM,2=RP,3=RZ)."""
    if math.isnan(s):
        return 0x7E00
    if math.isinf(s):
        return 0xFC00 if s < 0 else 0x7C00
    if s == 0.0:
        return 0x8000 if math.copysign(1.0, s) < 0.0 else 0x0000
    u = f32_to_u16(s)
    if rnd == 0:
        return u
    r = u16_to_f32(u)
    if r == s:
        return u
    if rnd == 1:  # RM (-inf)
        if r > s:
            if u == 0x0000:
                return 0x8001
            return (u + 1) if (u & 0x8000) else (u - 1)
    elif rnd == 2:  # RP (+inf)
        if r < s:
            if u == 0x8000:
                return 0x0001
            return (u - 1) if (u & 0x8000) else (u + 1)
    elif rnd == 3:  # RZ (toward zero)
        if abs(r) > abs(s):
            return u - 1
    return u


def _f32_add_rnd(a: float, b: float, rnd: int) -> int:
    """FP32 addition with optional IEEE-754 rounding mode (0=RN,1=RM,2=RP,3=RZ)."""
    s = a + b
    if s == 0.0 and not math.isnan(s):
        sa = math.copysign(1.0, a) < 0.0
        sb = math.copysign(1.0, b) < 0.0
        if sa and sb:
            return 0x80000000
        if (not sa) and (not sb):
            return 0x00000000
        # Exact cancellation (+x) + (-x) or (+0) + (-0): IEEE-754 yields -0.0 iff RM.
        return 0x80000000 if rnd == 1 else 0x00000000
    return _f64_to_f32_rnd(s, rnd)


_MATH_FMA = getattr(math, "fma", None)


def _ieee_fma_bits(
    a_bits: int,
    b_bits: int,
    c_bits: int,
    *,
    exp_bits: int,
    frac_bits: int,
    bias: int,
    canonical_nan: int,
) -> int:
    """Exact single-rounded IEEE-754 RNE fused multiply-add (a*b + c) on raw bits."""
    sign_shift = exp_bits + frac_bits
    exp_max = (1 << exp_bits) - 1
    frac_mask = (1 << frac_bits) - 1
    implicit_bit = 1 << frac_bits
    min_exp = 1 - bias
    max_exp = bias
    p = frac_bits + 1

    sa = (a_bits >> sign_shift) & 1
    ea = (a_bits >> frac_bits) & exp_max
    fa = a_bits & frac_mask
    sb = (b_bits >> sign_shift) & 1
    eb = (b_bits >> frac_bits) & exp_max
    fb = b_bits & frac_mask
    sc = (c_bits >> sign_shift) & 1
    ec = (c_bits >> frac_bits) & exp_max
    fc = c_bits & frac_mask

    if (ea == exp_max and fa != 0) or (eb == exp_max and fb != 0) or (ec == exp_max and fc != 0):
        return canonical_nan

    a_inf = ea == exp_max
    b_inf = eb == exp_max
    c_inf = ec == exp_max
    a_zero = ea == 0 and fa == 0
    b_zero = eb == 0 and fb == 0
    c_zero = ec == 0 and fc == 0
    p_sign = sa ^ sb

    if (a_inf and b_zero) or (b_inf and a_zero):
        return canonical_nan
    if a_inf or b_inf:
        if c_inf and p_sign != sc:
            return canonical_nan
        return (p_sign << sign_shift) | (exp_max << frac_bits)
    if c_inf:
        return (sc << sign_shift) | (exp_max << frac_bits)

    if a_zero or b_zero:
        if c_zero:
            return (p_sign & sc) << sign_shift
        return c_bits & ((1 << (sign_shift + 1)) - 1)

    sub_lsb_exp = min_exp - frac_bits
    if ea == 0:
        ma, xa = fa, sub_lsb_exp
    else:
        ma, xa = implicit_bit | fa, (ea - bias) - frac_bits
    if eb == 0:
        mb, xb = fb, sub_lsb_exp
    else:
        mb, xb = implicit_bit | fb, (eb - bias) - frac_bits

    mp = ma * mb
    xp = xa + xb

    if c_zero:
        out_sign = p_sign
        mag = mp
        e_lsb = xp
    else:
        if ec == 0:
            mc, xc = fc, sub_lsb_exp
        else:
            mc, xc = implicit_bit | fc, (ec - bias) - frac_bits
        if xc >= xp:
            signed_sum = (-mp if p_sign else mp) + ((-mc if sc else mc) << (xc - xp))
            e_lsb = xp
        else:
            signed_sum = ((-mp if p_sign else mp) << (xp - xc)) + (-mc if sc else mc)
            e_lsb = xc
        if signed_sum == 0:
            return 0
        out_sign = 1 if signed_sum < 0 else 0
        mag = -signed_sum if out_sign else signed_sum

    bl = mag.bit_length()
    exp = e_lsb + bl - 1

    if exp > max_exp:
        return (out_sign << sign_shift) | (exp_max << frac_bits)

    if exp < min_exp:
        rshift = sub_lsb_exp - e_lsb
        if rshift <= 0:
            q = mag << (-rshift)
        elif rshift > bl:
            q = 0
        else:
            q = mag >> rshift
            rem = mag & ((1 << rshift) - 1)
            half = 1 << (rshift - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
        return (out_sign << sign_shift) | q

    rshift = bl - p
    if rshift <= 0:
        sig = mag << (-rshift)
    else:
        sig = mag >> rshift
        rem = mag & ((1 << rshift) - 1)
        half = 1 << (rshift - 1)
        if rem > half or (rem == half and (sig & 1)):
            sig += 1
            if sig == (1 << p):
                sig >>= 1
                exp += 1
    if exp > max_exp:
        return (out_sign << sign_shift) | (exp_max << frac_bits)
    return (out_sign << sign_shift) | ((exp + bias) << frac_bits) | (sig & frac_mask)


def _f64_fma_u64(a_u: int, b_u: int, c_u: int) -> int:
    """True single-rounded IEEE-754 binary64 FMA (uses math.fma on Python 3.13+)."""
    a_u &= 0xFFFFFFFFFFFFFFFF
    b_u &= 0xFFFFFFFFFFFFFFFF
    c_u &= 0xFFFFFFFFFFFFFFFF
    if _MATH_FMA is not None:
        a = struct.unpack("<d", struct.pack("<Q", a_u))[0]
        b = struct.unpack("<d", struct.pack("<Q", b_u))[0]
        c = struct.unpack("<d", struct.pack("<Q", c_u))[0]
        if math.isfinite(a) and math.isfinite(b) and math.isfinite(c):
            try:
                res = _MATH_FMA(a, b, c)
                return struct.unpack("<Q", struct.pack("<d", res))[0]
            except (OverflowError, ValueError):
                pass
    return _ieee_fma_bits(
        a_u, b_u, c_u,
        exp_bits=11, frac_bits=52, bias=1023, canonical_nan=0x7FF8000000000000,
    )


def _f32_fma_u32(a_u: int, b_u: int, c_u: int) -> int:
    """True single-rounded IEEE-754 binary32 FMA (no FP64 double-rounding)."""
    return _ieee_fma_bits(
        a_u & 0xFFFFFFFF, b_u & 0xFFFFFFFF, c_u & 0xFFFFFFFF,
        exp_bits=8, frac_bits=23, bias=127, canonical_nan=0x7FC00000,
    )


def _f16_fma_u16(a_u: int, b_u: int, c_u: int) -> int:
    """True single-rounded IEEE-754 binary16 FMA (non-FTZ, exact sticky bits)."""
    return _ieee_fma_bits(
        a_u & 0xFFFF, b_u & 0xFFFF, c_u & 0xFFFF,
        exp_bits=5, frac_bits=10, bias=15, canonical_nan=0x7E00,
    )


# ---------------------------------------------------------------------------
# Bit-Accurate Volta V100 (SM70) HMMA.884 Tensor Core Inner Product
# ---------------------------------------------------------------------------
# Hardware model following Khattak & Mikaitis (ACM TACO, 2026):
#   - Block FMA size N_FMA = 4 with early inclusion of accumulator c (5-term sum)
#   - Denormalized partial products aligned to (2, 23, 0): 2 integer bits,
#     23 fractional bits, n_eab = 0 extra alignment bits, 28-bit accumulator
#   - Alignment shift truncates toward zero with no sticky bits
#   - Subnormal inputs and outputs preserved (non-FTZ)
#   - Final rounding: truncation (RZ) for FP32 output; RNE on all surviving
#     grid bits with alignment exponent floor -19 for FP16 output
#   - Exceptional values: NaN takes precedence over +/-Inf; 0*Inf and +Inf-Inf -> NaN


def _u16_to_f32_bits_exact(h: int) -> int:
    """Losslessly widen raw IEEE-754 binary16 bits to raw binary32 bits."""
    h &= 0xFFFF
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    f = h & 0x3FF
    if e == 31:
        return 0x7FC00000 if f else ((s << 31) | 0x7F800000)
    if e == 0:
        if f == 0:
            return s << 31
        bl = f.bit_length()
        return (s << 31) | ((bl + 102) << 23) | ((f << (24 - bl)) & 0x7FFFFF)
    return (s << 31) | ((e + 112) << 23) | (f << 13)


def _hmma_v100_dot4(
    a_u16: Sequence[int],
    b_u16: Sequence[int],
    c_raw: int,
    *,
    out_f16: bool,
    c_is_f16: bool = False,
    preserve_neg_zero: bool = False,
) -> int:
    """Bit-accurate V100 SM70 HMMA.884 4-term inner product + c.

    When c_is_f16=True (HMMA.884.F32.F16 and HMMA.884.F16.F16), c_raw is raw
    binary16 bits and subnormal FP16 c enters denormalized at exp=-14,
    sig=fc<<13 (verified on live Tesla V100-SXM2-16GB silicon).
    Signed-zero note: live Tesla V100-SXM2-16GB silicon canonicalizes all zero
    HMMA.884 outputs to +0.0 (preserve_neg_zero=False, default).
    """
    has_nan = False
    has_pos_inf = False
    has_neg_inf = False
    all_neg_zero = True
    terms: List[Tuple[int, int, int]] = []

    for i in range(4):
        a_u = a_u16[i] & 0xFFFF
        b_u = b_u16[i] & 0xFFFF
        sa = a_u >> 15
        ea = (a_u >> 10) & 0x1F
        fa = a_u & 0x3FF
        sb = b_u >> 15
        eb = (b_u >> 10) & 0x1F
        fb = b_u & 0x3FF

        if (ea == 31 and fa != 0) or (eb == 31 and fb != 0):
            has_nan = True
            continue
        a_zero = ea == 0 and fa == 0
        b_zero = eb == 0 and fb == 0
        if ea == 31 or eb == 31:
            if a_zero or b_zero:
                has_nan = True
            elif sa ^ sb:
                has_neg_inf = True
            else:
                has_pos_inf = True
            continue
        if a_zero or b_zero:
            all_neg_zero &= bool(sa ^ sb)
            continue

        all_neg_zero = False
        if ea == 0:
            exp_a, sig_a = -14, fa
        else:
            exp_a, sig_a = ea - 15, 0x400 | fa
        if eb == 0:
            exp_b, sig_b = -14, fb
        else:
            exp_b, sig_b = eb - 15, 0x400 | fb
        # Keep product denormalized: 20 fractional bits shifted left 3 -> (2, 23, 0).
        terms.append((sa ^ sb, exp_a + exp_b, (sig_a * sig_b) << 3))

    if c_is_f16:
        c_u16 = c_raw & 0xFFFF
        sc = c_u16 >> 15
        ec = (c_u16 >> 10) & 0x1F
        fc = c_u16 & 0x3FF
        if ec == 31:
            if fc != 0:
                has_nan = True
            elif sc:
                has_neg_inf = True
            else:
                has_pos_inf = True
        elif ec != 0 or fc != 0:
            all_neg_zero = False
            if ec == 0:
                # V100 keeps subnormal FP16 c denormalized at exp=-14 on the 23-frac-bit grid.
                terms.append((sc, -14, fc << 13))
            else:
                terms.append((sc, ec - 15, (0x400 | fc) << 13))
        else:
            all_neg_zero &= bool(sc)
    else:
        c_u32 = c_raw & 0xFFFFFFFF
        sc = c_u32 >> 31
        ec = (c_u32 >> 23) & 0xFF
        fc = c_u32 & 0x7FFFFF
        if ec == 255:
            if fc != 0:
                has_nan = True
            elif sc:
                has_neg_inf = True
            else:
                has_pos_inf = True
        elif ec != 0 or fc != 0:
            all_neg_zero = False
            if ec == 0:
                terms.append((sc, -126, fc))
            else:
                terms.append((sc, ec - 127, 0x800000 | fc))
        else:
            all_neg_zero &= bool(sc)

    if has_nan or (has_pos_inf and has_neg_inf):
        return 0x7E00 if out_f16 else 0x7FC00000
    if has_pos_inf:
        return 0x7C00 if out_f16 else 0x7F800000
    if has_neg_inf:
        return 0xFC00 if out_f16 else 0xFF800000
    if not terms:
        if preserve_neg_zero and all_neg_zero:
            return 0x8000 if out_f16 else 0x80000000
        return 0

    max_exp = max(t[1] for t in terms)
    if out_f16 and max_exp < -19:
        max_exp = -19

    acc = 0
    for sign, exp, sig in terms:
        shift = max_exp - exp
        aligned = (sig >> shift) if shift < 32 else 0
        acc += -aligned if sign else aligned

    if acc == 0:
        return 0

    out_sign = 1 if acc < 0 else 0
    mag = -acc if out_sign else acc
    bl = mag.bit_length()
    dexp = max_exp + bl - 24

    if not out_f16:
        # FP32 output: truncation toward zero (RZ) after normalization.
        if dexp > 127:
            return (out_sign << 31) | 0x7F800000
        if dexp < -126:
            shift = -(max_exp + 126)
            frac = (mag >> shift) if shift >= 0 else (mag << (-shift))
            if frac == 0:
                return (out_sign << 31) if (preserve_neg_zero and out_sign) else 0
            return (out_sign << 31) | frac
        sig24 = (mag >> (bl - 24)) if bl >= 24 else (mag << (24 - bl))
        return (out_sign << 31) | ((dexp + 127) << 23) | (sig24 & 0x7FFFFF)

    # FP16 output: round-to-nearest-even (RNE) over all surviving grid bits.
    if dexp < -14:
        rshift = -1 - max_exp
        if rshift <= 0:
            q = mag << (-rshift)
        else:
            q = mag >> rshift
            rem = mag & ((1 << rshift) - 1)
            half = 1 << (rshift - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
        if q == 0:
            return (out_sign << 15) if (preserve_neg_zero and out_sign) else 0
        if q >= 0x400:
            return (out_sign << 15) | 0x0400
        return (out_sign << 15) | q

    rshift = bl - 11
    if rshift <= 0:
        sig11 = mag << (-rshift)
    else:
        sig11 = mag >> rshift
        rem = mag & ((1 << rshift) - 1)
        half = 1 << (rshift - 1)
        if rem > half or (rem == half and (sig11 & 1)):
            sig11 += 1
            if sig11 == 0x800:
                sig11 >>= 1
                dexp += 1
    if dexp > 15:
        return (out_sign << 15) | 0x7C00
    return (out_sign << 15) | ((dexp + 15) << 10) | (sig11 & 0x3FF)


def hmma_v100_dot4_f32(
    a_u16: Sequence[int], b_u16: Sequence[int], c_u32: int
) -> int:
    """Bit-accurate V100 HMMA.884.F32.F32 4-term FP16 dot product + FP32 c -> FP32 bits."""
    return _hmma_v100_dot4(a_u16, b_u16, c_u32, out_f16=False, c_is_f16=False)


def hmma_v100_dot4_f32_f16(
    a_u16: Sequence[int], b_u16: Sequence[int], c_u16: int
) -> int:
    """Bit-accurate V100 HMMA.884.F32.F16 4-term FP16 dot product + FP16 c -> FP32 bits."""
    return _hmma_v100_dot4(a_u16, b_u16, c_u16, out_f16=False, c_is_f16=True)


def hmma_v100_dot4_f16(
    a_u16: Sequence[int], b_u16: Sequence[int], c_u16: int
) -> int:
    """Bit-accurate V100 HMMA.884.F16.F16 4-term FP16 dot product + FP16 c -> FP16 bits."""
    return _hmma_v100_dot4(a_u16, b_u16, c_u16, out_f16=True, c_is_f16=True)


# ---------------------------------------------------------------------------
# Bit-Exact Volta SM70 (Tesla V100) MUFU SFU Piecewise-Quadratic ROM Models
# ---------------------------------------------------------------------------
# Hardware model following Oberman & Siu (ARITH 2005) and Xie & Su (2026):
#   - Piecewise-quadratic evaluation y = c0[s] + c1[s]*l + c2[s]*S15(l >> v_sh)
#     using the 15-bit truncated partial-product squarer S15(v) keeping
#     bit products m + n >= 14 shifted right by 15.
#   - Clean-room ROM tables extracted directly from Tesla V100 (SM70) silicon.
#   - Canonical FP32 NaN output is 0x7FFFFFFF; subnormal inputs are FTZ.
#   - MUFU.SIN / MUFU.COS accept bare turns (angle / (2*pi)) using 25-bit
#     fractional phase (2-bit quadrant + 23-bit in-quadrant phase with
#     bitwise-inversion mirroring 0x7FFFFF - p in odd quadrants).

_MUFU_V100_CANON_NAN = 0x7FFFFFFF

# RCP: n_seg=128, Q=40, rnd=RNE, v_shift=1, S15(m+n>=14, >>15)
_MUFU_RCP_C0 = (
    1099511599054, 1090988281807, 1082596069327, 1074331963344,
    1066193063888, 1058176602062, 1050279776206, 1042499899343,
    1034834448335, 1027280932815, 1019836878799, 1012499894223,
    1005267767247, 998138220494, 991109074894, 984178233295,
    977343664079, 970603368396, 963955396559, 957397864398,
    950928953295, 944546893775, 938249899983, 932036349903,
    925904523215, 919852879819, 913879797710, 907983785932,
    902163402701, 896417124301, 890743607246, 885141426127,
    879609302991, 874145894351, 868749905871, 863420174286,
    858155405264, 852954484687, 847816200143, 842739470287,
    837723148240, 832766201807, 827867582416, 823026257870,
    818241212366, 813511495628, 808836141007, 804214214607,
    799644831694, 795127041999, 790660026318, 786242965456,
    781874941902, 777555185614, 773282893775, 769057296335,
    764877656015, 760743202767, 756653166543, 752606875599,
    748603658191, 744642809805, 740723642319, 736845483982,
    733007744975, 729209802703, 725450985424, 721730703311,
    718048415695, 714403483599, 710795399118, 707223572431,
    703687446479, 700186513358, 696720232398, 693288112072,
    689889660879, 686524338126, 683191701455, 679891242958,
    676622536654, 673385123791, 670178529231, 667002326991,
    663856074703, 660739379150, 657651814350, 654592970702,
    651562454990, 648559873998, 645584801743, 642636943308,
    639715856334, 636821213135, 633952653262, 631109816272,
    628292358095, 625499951056, 622732267469, 619988930511,
    617269694415, 614574182353, 611902115791, 609253199822,
    606627106768, 604023541710, 601442258895, 598882930639,
    596345294799, 593829072844, 591333986255, 588859789263,
    586406203343, 583972982734, 581559865294, 579166638031,
    576792989647, 574438723537, 572103626703, 569787387856,
    567489875918, 565210812368, 562949967823, 560707129295,
    558482100175, 556274667471, 554084585422, 551911706574,
)
_MUFU_RCP_C1 = (
    -131068, -129044, -127066, -125134, -123244, -121398, -119594, -117828,
    -116102, -114414, -112762, -111144, -109562, -108014, -106498, -105014,
    -103560, -102136, -100742, -99376, -98038, -96726, -95442, -94182,
    -92946, -91736, -90548, -89384, -88242, -87120, -86022, -84942,
    -83884, -82846, -81826, -80824, -79842, -78878, -77930, -77000,
    -76086, -75188, -74306, -73440, -72588, -71752, -70928, -70120,
    -69326, -68544, -67776, -67022, -66280, -65548, -64830, -64124,
    -63428, -62746, -62072, -61410, -60758, -60118, -59486, -58864,
    -58254, -57652, -57058, -56474, -55900, -55334, -54776, -54228,
    -53686, -53154, -52628, -52112, -51602, -51100, -50604, -50116,
    -49636, -49162, -48696, -48234, -47780, -47334, -46892, -46456,
    -46028, -45604, -45186, -44776, -44368, -43968, -43574, -43184,
    -42798, -42418, -42044, -41674, -41310, -40950, -40594, -40244,
    -39898, -39556, -39218, -38886, -38556, -38232, -37912, -37594,
    -37282, -36974, -36668, -36368, -36070, -35776, -35486, -35200,
    -34916, -34636, -34360, -34086, -33816, -33550, -33286, -33026,
)
_MUFU_RCP_C2 = (
    2026, 1978, 1932, 1890, 1846, 1804, 1766, 1726, 1690, 1654, 1618, 1582,
    1548, 1516, 1484, 1454, 1422, 1392, 1364, 1338, 1312, 1284, 1262, 1236,
    1210, 1188, 1164, 1144, 1122, 1098, 1080, 1058, 1038, 1020, 1002, 980,
    964, 948, 930, 914, 898, 882, 866, 852, 836, 824, 806, 794,
    780, 766, 754, 742, 732, 716, 706, 696, 682, 674, 662, 652,
    640, 632, 620, 610, 604, 594, 582, 574, 566, 558, 548, 542,
    532, 526, 516, 512, 502, 496, 486, 480, 474, 466, 462, 452,
    446, 444, 436, 428, 424, 416, 410, 408, 398, 394, 392, 386,
    378, 372, 368, 364, 360, 356, 350, 346, 342, 338, 332, 330,
    322, 320, 318, 310, 308, 306, 300, 298, 294, 290, 286, 286,
    280, 276, 274, 270, 266, 264, 262, 260,
)

# RSQ_R0: n_seg=64, Q=41, rnd=RNE, v_shift=2, S15(m+n>=14, >>15)
_MUFU_RSQ_R0_C0 = (
    2199023157246, 2182041993212, 2165448343551, 2149227528190,
    2133365882878, 2117850267647, 2102668328959, 2087808303103,
    2073258983423, 2059009589246, 2045049962492, 2031370600447,
    2017962033151, 2004815642622, 1991922778109, 1979275542520,
    1966866104319, 1954687320062, 1942731882494, 1930993238012,
    1919464833022, 1908140441600, 1897014132735, 1886080237564,
    1875333251070, 1864767995902, 1854379229182, 1844162199548,
    1834112188415, 1824224706556, 1814495363064, 1804920160255,
    1795494969340, 1786215890942, 1777079091198, 1768081195007,
    1759218597886, 1750487924728, 1741885997054, 1733409538046,
    1725055762428, 1716821491711, 1708704104447, 1700700782591,
    1692808871935, 1685025783807, 1677349158908, 1669776408574,
    1662305370108, 1654933651455, 1647659155456, 1640479784952,
    1633393475583, 1626398162943, 1619491979263, 1612672991224,
    1605939494911, 1599289655295, 1592721735676, 1586234032127,
    1579824971772, 1573492883455, 1567236489212, 1561054052348,
)
_MUFU_RSQ_R0_C1 = (
    -131062, -128048, -125150, -122358, -119670, -117078, -114578, -112166,
    -109838, -107588, -105416, -103314, -101282, -99316, -97412, -95568,
    -93782, -92052, -90372, -88744, -87164, -85630, -84142, -82696,
    -81290, -79924, -78596, -77304, -76046, -74824, -73632, -72474,
    -71344, -70244, -69172, -68126, -67106, -66112, -65142, -64196,
    -63272, -62370, -61490, -60630, -59790, -58970, -58168, -57382,
    -56616, -55866, -55132, -54416, -53714, -53026, -52354, -51696,
    -51050, -50418, -49800, -49194, -48600, -48018, -47448, -46888,
)
_MUFU_RSQ_R0_C2 = (
    6032, 5800, 5584, 5376, 5184, 5000, 4824, 4656, 4496, 4344, 4208, 4064,
    3936, 3808, 3688, 3568, 3464, 3360, 3256, 3160, 3064, 2976, 2896, 2816,
    2736, 2656, 2584, 2512, 2440, 2384, 2320, 2264, 2200, 2144, 2096, 2040,
    1984, 1936, 1888, 1848, 1800, 1760, 1720, 1680, 1640, 1608, 1568, 1528,
    1496, 1464, 1432, 1408, 1376, 1344, 1320, 1296, 1264, 1232, 1208, 1184,
    1160, 1144, 1120, 1096,
)

# RSQ_R1: n_seg=64, Q=41, rnd=RNE, v_shift=2, S15(m+n>=14, >>15)
_MUFU_RSQ_R1_C0 = (
    1554944131073, 1542936657916, 1531203223551, 1519733342203,
    1508517412862, 1497546227711, 1486811070462, 1476303388673,
    1466015481854, 1455939616765, 1446068781054, 1436395929599,
    1426914705407, 1417618718719, 1408502038520, 1399559192575,
    1390784380927, 1382172622847, 1373718970352, 1365418475516,
    1357266583551, 1349259067391, 1341391601663, 1333660188670,
    1326060896252, 1318590021631, 1311244058620, 1304019599359,
    1296913104894, 1289921691646, 1283042017279, 1276271362047,
    1269606612988, 1263045312511, 1256584740859, 1250222211070,
    1243955396606, 1237781872638, 1231699378175, 1225705717759,
    1219798630398, 1213976182783, 1208236277756, 1202577113084,
    1196996624383, 1191493173246, 1186064990207, 1180710174688,
    1175427317759, 1170214780920, 1165071024124, 1159994441727,
    1154983591935, 1150037229564, 1145153716222, 1140332036094,
    1135570681854, 1130868506622, 1126224330752, 1121636843517,
    1117104963583, 1112627511295, 1108203503615, 1103831990270,
)
_MUFU_RSQ_R1_C1 = (
    -92674, -90544, -88494, -86520, -84620, -82786, -81020, -79314,
    -77668, -76076, -74540, -73054, -71618, -70226, -68880, -67578,
    -66314, -65090, -63904, -62752, -61634, -60550, -59498, -58474,
    -57480, -56514, -55576, -54662, -53774, -52908, -52066, -51246,
    -50448, -49670, -48912, -48172, -47452, -46748, -46062, -45394,
    -44740, -44102, -43480, -42872, -42278, -41698, -41130, -40576,
    -40034, -39504, -38984, -38478, -37982, -37496, -37020, -36554,
    -36098, -35652, -35214, -34786, -34366, -33954, -33550, -33156,
)
_MUFU_RSQ_R1_C2 = (
    4264, 4104, 3944, 3800, 3672, 3536, 3416, 3296, 3184, 3072, 2968, 2872,
    2784, 2688, 2608, 2528, 2448, 2376, 2304, 2232, 2168, 2104, 2048, 1984,
    1928, 1880, 1832, 1776, 1736, 1680, 1640, 1592, 1560, 1520, 1480, 1440,
    1408, 1368, 1336, 1304, 1272, 1240, 1216, 1184, 1160, 1136, 1104, 1088,
    1064, 1040, 1008, 992, 976, 952, 936, 912, 896, 880, 856, 840,
    824, 808, 792, 776,
)

# SQRT_R0: n_seg=64, Q=40, rnd=RZ, v_shift=2, S15(m+n>=14, >>15)
_MUFU_SQRT_R0_C0 = (
    1099511660543, 1108068302845, 1116559376382, 1124986355712,
    1133350682622, 1141653733373, 1149896818686, 1158081249278,
    1166208237566, 1174278963199, 1182294605823, 1190256279553,
    1198165065724, 1206021947390, 1213828005887, 1221584158719,
    1229291388927, 1236950614012, 1244562685950, 1252128489469,
    1259648843774, 1267124568063, 1274556448767, 1281945239550,
    1289291694078, 1296596533246, 1303860445167, 1311084085246,
    1318268174333, 1325413302270, 1332520124414, 1339589263358,
    1346621243390, 1353616752639, 1360576249854, 1367500357631,
    1374389567487, 1381244436478, 1388065423355, 1394853052414,
    1401607847934, 1408330235902, 1415020675071, 1421679624191,
    1428307542015, 1434904821758, 1441471922174, 1448009269247,
    1454517190655, 1460996145151, 1467446493181, 1473868595198,
    1480262877183, 1486629601279, 1492969226237, 1499282014207,
    1505568325632, 1511828520958, 1518062895101, 1524271775743,
    1530455457790, 1536614236158, 1542748471295, 1548858392575,
)
_MUFU_SQRT_R0_C1 = (
    65535, 65029, 64534, 64051, 63578, 63116, 62664, 62221,
    61787, 61363, 60947, 60539, 60139, 59748, 59363, 58987,
    58617, 58254, 57898, 57548, 57204, 56867, 56535, 56209,
    55889, 55574, 55264, 54960, 54660, 54366, 54076, 53790,
    53510, 53233, 52961, 52693, 52429, 52168, 51912, 51660,
    51410, 51165, 50923, 50685, 50449, 50218, 49989, 49763,
    49541, 49321, 49104, 48890, 48678, 48471, 48264, 48061,
    47861, 47662, 47467, 47273, 47082, 46894, 46707, 46523,
)
_MUFU_SQRT_R0_C2 = (
    -1012, -988, -964, -944, -922, -904, -886, -868, -848, -834, -816, -798,
    -782, -770, -752, -740, -726, -714, -702, -688, -674, -664, -650, -638,
    -630, -618, -608, -598, -588, -580, -570, -560, -554, -544, -536, -530,
    -522, -510, -504, -498, -488, -484, -476, -472, -462, -458, -452, -444,
    -442, -434, -428, -422, -414, -414, -404, -400, -398, -388, -388, -380,
    -376, -374, -368, -364,
)

# SQRT_R1: n_seg=64, Q=39, rnd=RZ, v_shift=2, S15(m+n>=14, >>15)
_MUFU_SQRT_R1_C0 = (
    777472147455, 783522611199, 789526691839, 795485470719,
    801399947263, 807271088127, 813099827198, 818887081983,
    824633737215, 830340612094, 836008525823, 841638281215,
    847230631934, 852786298875, 858306002943, 863790448638,
    869240291323, 874656153599, 880038707197, 885388541949,
    890706247679, 895992365055, 901247516671, 906472177663,
    911666905087, 916832190463, 921968541695, 927076433919,
    932156342271, 937208725502, 942234009599, 947232636927,
    952205017087, 957151576063, 962072690687, 966968770559,
    971840176126, 976687284223, 981510471679, 986310049791,
    991086395391, 995839852542, 1000570699771, 1005279297535,
    1009965940735, 1014630940670, 1019274575871, 1023897157629,
    1028498964479, 1033080274942, 1037641351167, 1042182488064,
    1046703898623, 1051205877759, 1055688654847, 1060152475646,
    1064597569535, 1069024198655, 1073432559615, 1077822898175,
    1082195427326, 1086550343679, 1090887892991, 1095208255486,
)
_MUFU_SQRT_R1_C1 = (
    46340, 45982, 45633, 45291, 44957, 44630, 44310, 43997,
    43690, 43390, 43096, 42808, 42525, 42248, 41976, 41710,
    41448, 41192, 40940, 40692, 40449, 40211, 39976, 39746,
    39519, 39297, 39078, 38863, 38651, 38442, 38237, 38036,
    37837, 37641, 37449, 37259, 37073, 36889, 36707, 36529,
    36353, 36179, 36008, 35839, 35673, 35509, 35347, 35188,
    35030, 34875, 34722, 34570, 34421, 34274, 34128, 33984,
    33843, 33702, 33564, 33427, 33292, 33159, 33027, 32897,
)
_MUFU_SQRT_R1_C2 = (
    -714, -697, -684, -668, -655, -641, -626, -613, -599, -588, -577, -567,
    -554, -544, -531, -524, -512, -505, -496, -484, -476, -470, -459, -453,
    -443, -439, -431, -425, -417, -408, -401, -399, -391, -383, -379, -372,
    -370, -364, -356, -353, -348, -341, -336, -330, -327, -323, -317, -316,
    -309, -306, -303, -297, -294, -293, -287, -282, -282, -275, -273, -269,
    -266, -264, -261, -259,
)

# EX2: n_seg=64, Q=38, rnd=RZ, v_shift=2, S15(m+n>=14, >>15)
_MUFU_EX2_C0 = (
    274877937634, 277871155170, 280896985058, 283955738594,
    287047833570, 290173564898, 293333342178, 296527542242,
    299756525538, 303020652514, 306320316386, 309655943138,
    313027868642, 316436518882, 319882295265, 323365582818,
    326886799330, 330446362593, 334044674018, 337682192354,
    341359302626, 345076471778, 348834093026, 352632649698,
    356472567778, 360354297826, 364278298594, 368245037026,
    372254955490, 376308545506, 380406290402, 384548632546,
    388736088034, 392969156578, 397248313314, 401574049762,
    405946906594, 410367383522, 414835996642, 419353253858,
    423919712226, 428535896034, 433202354146, 437919610850,
    442688239586, 447508797410, 452381849570, 457307961314,
    462287730658, 467321706466, 472410503138, 477554726882,
    482754959330, 488011814882, 493325907938, 498697877474,
    504128346082, 509617936354, 515167311842, 520777111522,
    526448007139, 532180654050, 537975715810, 543833888737,
)
_MUFU_EX2_C1 = (
    22713, 22960, 23210, 23463, 23718, 23977, 24238, 24502,
    24768, 25038, 25311, 25586, 25865, 26147, 26431, 26719,
    27010, 27304, 27602, 27902, 28206, 28513, 28824, 29138,
    29455, 29776, 30100, 30428, 30759, 31094, 31432, 31775,
    32121, 32471, 32824, 33182, 33543, 33908, 34277, 34651,
    35028, 35409, 35795, 36185, 36579, 36977, 37380, 37787,
    38198, 38614, 39035, 39460, 39889, 40324, 40763, 41207,
    41655, 42109, 42568, 43031, 43500, 43973, 44452, 44936,
)
_MUFU_EX2_C2 = (
    494, 501, 506, 511, 518, 521, 527, 532, 541, 546, 551, 559,
    564, 568, 577, 583, 589, 596, 600, 609, 615, 622, 627, 633,
    641, 647, 655, 661, 670, 677, 686, 691, 699, 705, 715, 721,
    730, 739, 748, 753, 763, 773, 779, 787, 796, 806, 813, 822,
    833, 842, 849, 858, 870, 877, 887, 896, 909, 917, 925, 938,
    946, 959, 969, 980,
)

# LG2: n_seg=64, Q=38, rnd=RZ, v_shift=2, S15(m+n>=14, >>15)
_MUFU_LG2_C0 = (
    29508, 6148432709, 12203000645, 18166489924,
    24041640775, 29831013189, 35537077061, 41162191685,
    46708667205, 52178604869, 57574130501, 62897230661,
    68149822277, 73333732165, 78450783044, 83502646085,
    88490939205, 93417288517, 98283180868, 103090078533,
    107839419205, 112532534085, 117170770757, 121755394887,
    126287618884, 130768622404, 135199564623, 139581543237,
    143915623237, 148202869573, 152444248900, 156640731973,
    160793285445, 164902798149, 168970179396, 172996260677,
    176981869381, 180927816517, 184834904901, 188703847236,
    192535413573, 196330328900, 200089273156, 203812897605,
    207501906756, 211156931397, 214778549061, 218367394629,
    221924049733, 225449096004, 228943086405, 232406541125,
    235840037700, 239244047173, 242619102019, 245965656900,
    249284195141, 252575208261, 255839150917, 259076424516,
    262287512389, 265472783173, 268632675140, 271767585605,
)
_MUFU_LG2_C1 = (
    47272, 46545, 45840, 45156, 44492, 43847, 43221, 42612,
    42020, 41444, 40884, 40339, 39809, 39292, 38788, 38297,
    37818, 37351, 36896, 36451, 36018, 35594, 35180, 34776,
    34380, 33994, 33616, 33247, 32886, 32532, 32186, 31847,
    31516, 31191, 30872, 30561, 30255, 29955, 29662, 29374,
    29091, 28814, 28542, 28276, 28014, 27757, 27505, 27257,
    27013, 26774, 26540, 26309, 26082, 25859, 25640, 25424,
    25213, 25004, 24799, 24598, 24399, 24204, 24012, 23823,
)
_MUFU_LG2_C2 = (
    -1454, -1410, -1370, -1330, -1292, -1254, -1220, -1184, -1152, -1118, -1088, -1060,
    -1036, -1008, -982, -958, -932, -910, -890, -866, -850, -828, -808, -792,
    -770, -754, -736, -722, -708, -692, -678, -662, -652, -638, -622, -614,
    -600, -586, -578, -566, -552, -542, -532, -524, -514, -506, -498, -488,
    -476, -468, -464, -454, -446, -438, -432, -422, -418, -408, -402, -398,
    -390, -384, -378, -372,
)

# SINCOS: n_seg=64, Q=37, rnd=RZ, v_shift=2, S15(m+n>=14, >>15)
_MUFU_SINCOS_C0 = (
    0, 3372904448, 6743801857, 10110623744,
    13471358976, 16823984128, 20166463488, 23496810496,
    26812993536, 30113038337, 33394933760, 36656717824,
    39896412160, 43112091648, 46301777920, 49463582720,
    52595609600, 55695945728, 58762719232, 61794107392,
    64788275200, 67743399936, 70657728513, 73529516039,
    76356976640, 79138471936, 81872281600, 84556783616,
    87190335488, 89771380736, 92298346496, 94769717248,
    97184010240, 99539755008, 101835546624, 104069984256,
    106241736705, 108349513728, 110391992320, 112367996928,
    114276302848, 116115795968, 117885313024, 119583838208,
    121210322944, 122763804673, 124243337217, 125648027648,
    126977036288, 128229548032, 129404821504, 130502160384,
    131520880640, 132460384259, 133320069120, 134099484672,
    134798106624, 135415529472, 135951388672, 136405348352,
    136777142272, 137066565632, 137273401344, 137397559296,
)
_MUFU_SINCOS_C1 = (
    25737, 25730, 25706, 25668, 25613, 25544, 25459, 25358,
    25243, 25112, 24966, 24805, 24629, 24438, 24233, 24013,
    23778, 23529, 23266, 22989, 22698, 22394, 22076, 21744,
    21400, 21042, 20672, 20290, 19895, 19489, 19070, 18640,
    18199, 17747, 17284, 16811, 16328, 15834, 15332, 14820,
    14299, 13769, 13232, 12686, 12133, 11572, 11004, 10430,
    9849, 9263, 8671, 8073, 7471, 6864, 6254, 5639,
    5021, 4400, 3776, 3151, 2523, 1893, 1263, 632,
)
_MUFU_SINCOS_C2 = (
    -14, -48, -76, -110, -137, -171, -201, -229, -262, -292, -322, -352,
    -381, -410, -441, -470, -497, -525, -553, -581, -608, -637, -664, -688,
    -715, -738, -763, -790, -812, -839, -859, -881, -904, -926, -946, -967,
    -988, -1004, -1025, -1043, -1059, -1074, -1093, -1107, -1123, -1136, -1148, -1162,
    -1172, -1185, -1196, -1203, -1213, -1220, -1230, -1236, -1242, -1247, -1250, -1258,
    -1260, -1260, -1263, -1265,
)

def _mufu_s15(v: int) -> int:
    """Volta SM70 15-bit truncated squarer: sum_{m+n>=14} v_m*v_n*2^(m+n) >> 15."""
    om = 0
    t = v & 0x3FFF
    rem = t
    while rem:
        lsb = rem & -rem
        m = lsb.bit_length() - 1
        om += (t & ((1 << (14 - m)) - 1)) << m
        rem ^= lsb
    return (v * v - om) >> 15


def _mufu_fixed_to_f32_mag(val: int, q_bits: int, rne: bool, exp_shift: int = 0) -> int:
    """Normalize positive fixed-point val * 2^(-q_bits) * 2^(exp_shift) to FP32 magnitude."""
    if val <= 0:
        return 0
    msb = val.bit_length() - 1
    exp_b = (msb - q_bits) + 127 + exp_shift
    if msb >= 23:
        rsh = msb - 23
        sig = val >> rsh
        if rne and rsh > 0:
            rem = val & ((1 << rsh) - 1)
            half = 1 << (rsh - 1)
            if rem > half or (rem == half and (sig & 1)):
                sig += 1
                if sig == (1 << 24):
                    sig >>= 1
                    exp_b += 1
    else:
        sig = val << (23 - msb)
    if exp_b <= 0:
        return 0
    if exp_b >= 255:
        return 0x7F800000
    return (exp_b << 23) | (sig & 0x7FFFFF)


def mufu_v100_rcp(x_u: int) -> int:
    """Bit-exact Volta SM70 MUFU.RCP (128 segs, Q40, RNE, FTZ in/out)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF:
        return _MUFU_V100_CANON_NAN if frac else sign
    if exp_u == 0:
        return sign | 0x7F800000
    s = frac >> 16
    l = frac & 0xFFFF
    y_int = _MUFU_RCP_C0[s] + _MUFU_RCP_C1[s] * l + _MUFU_RCP_C2[s] * _mufu_s15(l >> 1)
    return sign | _mufu_fixed_to_f32_mag(y_int, 40, True, 127 - exp_u)


def mufu_v100_rsq(x_u: int) -> int:
    """Bit-exact Volta SM70 MUFU.RSQ (2x64 segs, Q41, RNE, FTZ in)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF and frac:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0:
        return sign | 0x7F800000
    if sign:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0xFF:
        return 0
    e = exp_u - 127
    k = e >> 1
    if (e & 1) == 0:
        if frac == 0:
            return ((-k) + 127) << 23
        c0, c1, c2 = _MUFU_RSQ_R0_C0, _MUFU_RSQ_R0_C1, _MUFU_RSQ_R0_C2
    else:
        c0, c1, c2 = _MUFU_RSQ_R1_C0, _MUFU_RSQ_R1_C1, _MUFU_RSQ_R1_C2
    s = frac >> 17
    l = frac & 0x1FFFF
    y_int = c0[s] + c1[s] * l + c2[s] * _mufu_s15(l >> 2)
    return _mufu_fixed_to_f32_mag(y_int, 41, True, -k)


def mufu_v100_sqrt(x_u: int) -> int:
    """Bit-exact Volta SM70 MUFU.SQRT (2x64 segs, Q40/Q39, RZ, FTZ in)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF and frac:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0:
        return sign
    if sign:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0xFF:
        return 0x7F800000
    e = exp_u - 127
    k = e >> 1
    s = frac >> 17
    l = frac & 0x1FFFF
    if (e & 1) == 0:
        y_int = _MUFU_SQRT_R0_C0[s] + _MUFU_SQRT_R0_C1[s] * l + _MUFU_SQRT_R0_C2[s] * _mufu_s15(l >> 2)
        return _mufu_fixed_to_f32_mag(y_int, 40, False, k)
    y_int = _MUFU_SQRT_R1_C0[s] + _MUFU_SQRT_R1_C1[s] * l + _MUFU_SQRT_R1_C2[s] * _mufu_s15(l >> 2)
    return _mufu_fixed_to_f32_mag(y_int, 39, False, k)


def mufu_v100_ex2(x_u: int) -> int:
    """Bit-exact Volta SM70 MUFU.EX2 (64 segs, Q38, RZ, one's-complement neg frac, FTZ)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF and frac:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0:
        return 0x3F800000
    if exp_u == 0xFF:
        return 0 if sign else 0x7F800000
    e = exp_u - 127
    if e >= 7:
        return 0 if sign else 0x7F800000
    m24 = (1 << 23) | frac
    if e >= 0:
        fx = m24 << e
    else:
        rsh = -e
        fx = 0 if rsh >= 32 else (m24 >> rsh)
    n_abs = fx >> 23
    u_abs = fx & 0x7FFFFF
    if not sign:
        n_i = n_abs
        u = u_abs
    elif u_abs == 0:
        n_i = -n_abs
        u = 0
    else:
        n_i = -n_abs - 1
        u = 0x7FFFFF - u_abs
    if n_i < -126:
        return 0
    if n_i >= 128:
        return 0x7F800000
    s = u >> 17
    l = u & 0x1FFFF
    y_int = _MUFU_EX2_C0[s] + _MUFU_EX2_C1[s] * l + _MUFU_EX2_C2[s] * _mufu_s15(l >> 2)
    return _mufu_fixed_to_f32_mag(y_int, 38, False, n_i)


def mufu_v100_lg2(x_u: int) -> int:
    """Bit-exact Volta SM70 MUFU.LG2 (64 segs, Q38->Q36, RZ, one's-complement e<0, FTZ)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF and frac:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0:
        return 0xFF800000
    if sign:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0xFF:
        return 0x7F800000
    if x_u == 0x3F800000:
        return 0
    e = exp_u - 127
    s = frac >> 17
    l = frac & 0x1FFFF
    y_q36 = (_MUFU_LG2_C0[s] + _MUFU_LG2_C1[s] * l + _MUFU_LG2_C2[s] * _mufu_s15(l >> 2)) >> 2
    if e >= 0:
        return _mufu_fixed_to_f32_mag((e << 36) + y_q36, 36, False, 0)
    return 0x80000000 | _mufu_fixed_to_f32_mag(((-e) << 36) - 1 - y_q36, 36, False, 0)


def _mufu_v100_sincos(x_u: int, is_cos: bool) -> int:
    """Bit-exact Volta SM70 bare MUFU.SIN / MUFU.COS (input in turns, 64 segs, Q37, RZ)."""
    x_u &= 0xFFFFFFFF
    sign = x_u & 0x80000000
    exp_u = (x_u >> 23) & 0xFF
    frac = x_u & 0x7FFFFF
    if exp_u == 0xFF:
        return _MUFU_V100_CANON_NAN
    if exp_u == 0:
        return 0x3F800000 if is_cos else sign
    e = exp_u - 127
    m24 = (1 << 23) | frac
    sh = e + 2
    if sh >= 0:
        f25 = 0 if sh >= 25 else ((m24 << sh) & 0x1FFFFFF)
    else:
        rsh = -sh
        f25 = 0 if rsh >= 32 else (m24 >> rsh)
    q = (f25 >> 23) & 3
    p = f25 & 0x7FFFFF
    if is_cos:
        q = (q + 1) & 3
    u = (0x7FFFFF - p) if (q & 1) else p
    out_s = 0x80000000 if q >= 2 else 0
    if not is_cos:
        out_s ^= sign
    s = u >> 17
    l = u & 0x1FFFF
    y_int = _MUFU_SINCOS_C0[s] + _MUFU_SINCOS_C1[s] * l + _MUFU_SINCOS_C2[s] * _mufu_s15(l >> 2)
    return out_s | _mufu_fixed_to_f32_mag(y_int, 37, False, 0)


def mufu_v100_sin(x_u: int) -> int:
    """Bit-exact Volta SM70 bare MUFU.SIN (input in turns)."""
    return _mufu_v100_sincos(x_u, False)


def mufu_v100_cos(x_u: int) -> int:
    """Bit-exact Volta SM70 bare MUFU.COS (input in turns)."""
    return _mufu_v100_sincos(x_u, True)


def mufu_v100_f32(subop: int, x_u: int) -> int:
    """Dispatch Volta SM70 MUFU subop (0=COS,1=SIN,2=EX2,3=LG2,4=RCP,5=RSQ,8=SQRT)."""
    if subop == 0:
        return _mufu_v100_sincos(x_u, True)
    if subop == 1:
        return _mufu_v100_sincos(x_u, False)
    if subop == 2:
        return mufu_v100_ex2(x_u)
    if subop == 3:
        return mufu_v100_lg2(x_u)
    if subop == 4:
        return mufu_v100_rcp(x_u)
    if subop == 5:
        return mufu_v100_rsq(x_u)
    if subop == 8:
        return mufu_v100_sqrt(x_u)
    raise ValueError(f"unsupported MUFU subop {subop}")


# ---------------------------------------------------------------------------
# Pure-Python ELF64 .o .rodata Kernel Extractor (Zero Subprocesses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ElfKernelImage:
    """SASS code slice extracted from a NASM-assembled ELF64 .o .rodata section."""

    name: str
    offset: int
    code: bytes


def load_elf_rodata_kernels(path: Path | str) -> Dict[str, ElfKernelImage]:
    """Parse an ELF64 little-endian relocatable .o and extract .rodata kernels.

    Extracts every global symbol in .rodata whose name starts with 'k_' (or
    'sass_hello_kernel'), slicing up to the next kernel symbol or end marker.
    """
    raw = Path(path).read_bytes()
    if len(raw) < 64 or raw[:4] != b"\x7fELF":
        raise DecodeError(f"{path}: not an ELF file")
    if raw[4] != 2 or raw[5] != 1:
        raise DecodeError(f"{path}: expected 64-bit little-endian ELF")

    e_shoff, = struct.unpack_from("<Q", raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        raise DecodeError(f"{path}: missing ELF section headers")

    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (
            sh_name, sh_type, _sh_flags, _sh_addr,
            sh_offset, sh_size, sh_link, _sh_info, _sh_addralign, sh_entsize,
        ) = struct.unpack_from("<IIQQQQIIQQ", raw, off)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    shstr_off = sections[e_shstrndx][2]
    shstr_sz = sections[e_shstrndx][3]
    shstr = raw[shstr_off : shstr_off + shstr_sz]

    def _cstr(table: bytes, idx: int) -> str:
        end = table.find(b"\x00", idx)
        return table[idx : (end if end != -1 else len(table))].decode("utf-8", "replace")

    rodata_idx = None
    rodata_bytes = b""
    symtab_sec = None
    for idx, (sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize) in enumerate(sections):
        name = _cstr(shstr, sh_name)
        if name == ".rodata":
            rodata_idx = idx
            rodata_bytes = raw[sh_offset : sh_offset + sh_size]
        elif sh_type == 2:  # SHT_SYMTAB
            symtab_sec = (sh_offset, sh_size, sh_link, sh_entsize)

    if rodata_idx is None or symtab_sec is None:
        raise DecodeError(f"{path}: missing .rodata or .symtab section")

    sym_off, sym_sz, str_idx, sym_entsize = symtab_sec
    if sym_entsize < 24:
        sym_entsize = 24
    str_off = sections[str_idx][2]
    str_sz = sections[str_idx][3]
    strtab = raw[str_off : str_off + str_sz]

    ro_syms: List[Tuple[int, str, int]] = []
    end_markers: List[int] = []
    n_syms = sym_sz // sym_entsize
    for i in range(n_syms):
        st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
            "<IBBHQQ", raw, sym_off + i * sym_entsize
        )
        if st_shndx != rodata_idx:
            continue
        name = _cstr(strtab, st_name)
        if not name:
            continue
        bind = st_info >> 4
        if name in ("sass_kernels_end", "sass_q4k_kernels_end", "sass_end", "sass_hello_end"):
            end_markers.append(st_value)
        if bind == 1 and (name.startswith("k_") or name == "sass_hello_kernel"):
            ro_syms.append((st_value, name, st_size))

    ro_syms.sort(key=lambda t: (t[0], t[1]))
    unique_offsets = sorted({off for off, _, _ in ro_syms})
    max_end = max(end_markers) if end_markers else len(rodata_bytes)
    next_off_map: Dict[int, int] = {}
    for idx, off in enumerate(unique_offsets):
        nxt = unique_offsets[idx + 1] if idx + 1 < len(unique_offsets) else max_end
        next_off_map[off] = min(nxt, len(rodata_bytes))

    result: Dict[str, ElfKernelImage] = {}
    for off, name, st_size in ro_syms:
        stop = off + st_size if (st_size >= 16 and st_size % 16 == 0) else next_off_map[off]
        chunk = rodata_bytes[off:stop]
        if len(chunk) >= 16 and len(chunk) % 16 == 0:
            result[name] = ElfKernelImage(name=name, offset=off, code=chunk)
    return result


# ---------------------------------------------------------------------------
# Independent 128-bit Volta SM70 Binary Decoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Operand:
    kind: int = K_NONE
    reg: int = 0       # GPR index or cbuf bank
    imm: int = 0       # imm32 or cbuf byte offset
    neg: bool = False
    abs: bool = False


@dataclass(frozen=True)
class ScheduleCtrl:
    stall: int
    no_yield: int
    wr: int
    rd: int
    wait: int
    reuse: int


@dataclass(frozen=True)
class DecodedInstr:
    pc: int
    word: int
    op: str
    guard: int
    guard_inv: bool
    dst: int = REG_RZ
    pdst: int = PRED_PT
    pdst2: int = PRED_PT
    psrc: int = PRED_PT
    psrc_inv: bool = False
    psrc2: int = PRED_PT
    psrc2_inv: bool = False
    srcs: Tuple[Operand, ...] = ()
    imm_a: int = 0
    imm_b: int = 0
    imm_c: int = 0
    offset: int = 0
    target: int = 0
    ctrl: ScheduleCtrl = field(default_factory=lambda: ScheduleCtrl(1, 1, 7, 7, 0, 0))


def _reg_opnd(
    word: int, lo: int, abs_bit: Optional[int] = None, neg_bit: Optional[int] = None
) -> Operand:
    return Operand(
        kind=K_REG,
        reg=_bits(word, lo, lo + 8),
        neg=bool(_bits(word, neg_bit, neg_bit + 1)) if neg_bit is not None else False,
        abs=bool(_bits(word, abs_bit, abs_bit + 1)) if abs_bit is not None else False,
    )


def _alu_srcs(word: int, form: int) -> Optional[Tuple[Operand, Operand, Operand]]:
    s0 = _reg_opnd(word, 24, 73, 72)
    imm = Operand(kind=K_IMM, imm=_bits(word, 32, 64))
    cb = Operand(
        kind=K_CB,
        reg=_bits(word, 54, 59),
        imm=_bits(word, 38, 54),
        neg=bool(_bits(word, 63, 64)),
        abs=bool(_bits(word, 62, 63)),
    )
    if form == 1:
        return (s0, _reg_opnd(word, 32, 62, 63), _reg_opnd(word, 64, 74, 75))
    if form == 2:
        return (s0, _reg_opnd(word, 64, 74, 75), imm)
    if form == 3:
        return (s0, _reg_opnd(word, 64, 74, 75), cb)
    if form == 4:
        return (s0, imm, _reg_opnd(word, 64, 74, 75))
    if form == 5:
        return (s0, cb, _reg_opnd(word, 64, 74, 75))
    return None


def _strip_mods(opnd: Operand) -> Operand:
    return Operand(kind=opnd.kind, reg=opnd.reg, imm=opnd.imm, neg=False, abs=False)


def decode_word(word: int, pc: int) -> DecodedInstr:
    """Independently decode a 128-bit Volta SM70 instruction word."""
    op12 = word & 0xFFF
    op9 = word & 0x1FF
    form = (word >> 9) & 7
    guard = _bits(word, 12, 15)
    guard_inv = bool(_bits(word, 15, 16))
    dst = _bits(word, 16, 24)
    psrc = _bits(word, 87, 90)
    psrc_inv = bool(_bits(word, 90, 91))
    ctrl = ScheduleCtrl(
        stall=_bits(word, 105, 109),
        no_yield=_bits(word, 109, 110),
        wr=_bits(word, 110, 113),
        rd=_bits(word, 113, 116),
        wait=_bits(word, 116, 122),
        reuse=_bits(word, 122, 126),
    )

    # --- Control flow, barriers & system ops (exact 12-bit opcodes) ---
    if op12 == 0x918:
        return DecodedInstr(pc, word, "NOP", guard, guard_inv, ctrl=ctrl)
    if op12 == 0x94D:
        return DecodedInstr(pc, word, "EXIT", guard, guard_inv, psrc=psrc, psrc_inv=psrc_inv, ctrl=ctrl)
    if op12 == 0x947:
        rel = _sext(_bits(word, 32, 82), 50)
        if rel % 16 != 0:
            raise DecodeError(f"pc={pc:#x}: unaligned BRA relative offset {rel:#x}")
        return DecodedInstr(
            pc, word, "BRA", guard, guard_inv,
            psrc=psrc, psrc_inv=psrc_inv, target=pc + 16 + rel, ctrl=ctrl,
        )
    if op12 == 0x945:
        rel = _sext(_bits(word, 32, 64), 32)
        if rel % 16 != 0:
            raise DecodeError(f"pc={pc:#x}: unaligned BSSY relative offset {rel:#x}")
        return DecodedInstr(
            pc, word, "BSSY", guard, guard_inv,
            psrc=psrc, psrc_inv=psrc_inv, imm_a=_bits(word, 16, 20),
            target=pc + 16 + rel, ctrl=ctrl,
        )
    if op12 == 0x941:
        return DecodedInstr(
            pc, word, "BSYNC", guard, guard_inv,
            psrc=psrc, psrc_inv=psrc_inv, imm_a=_bits(word, 16, 20), ctrl=ctrl,
        )
    if op12 == 0x355:
        return DecodedInstr(
            pc, word, "BMOV_B2R", guard, guard_inv, dst=dst,
            imm_a=_bits(word, 24, 28), imm_b=_bits(word, 84, 85), ctrl=ctrl,
        )
    if op12 == 0x356:
        return DecodedInstr(
            pc, word, "BMOV_R2B", guard, guard_inv,
            srcs=(_reg_opnd(word, 32),),
            imm_a=_bits(word, 24, 28), imm_b=_bits(word, 84, 85), ctrl=ctrl,
        )
    if op12 == 0x948:
        return DecodedInstr(
            pc, word, "WARPSYNC", guard, guard_inv,
            psrc=psrc, psrc_inv=psrc_inv, imm_a=_bits(word, 32, 64), imm_b=1, ctrl=ctrl,
        )
    if op12 == 0x348:
        return DecodedInstr(
            pc, word, "WARPSYNC", guard, guard_inv,
            psrc=psrc, psrc_inv=psrc_inv, srcs=(_reg_opnd(word, 24),), imm_b=0, ctrl=ctrl,
        )
    if op12 == 0xB1D:
        return DecodedInstr(
            pc, word, "BAR.SYNC", guard, guard_inv,
            imm_a=_bits(word, 32, 36), imm_b=_bits(word, 80, 81), ctrl=ctrl,
        )
    if op12 == 0x992:
        return DecodedInstr(pc, word, "MEMBAR", guard, guard_inv, imm_a=_bits(word, 76, 80), ctrl=ctrl)
    if op12 == 0x9AB:
        return DecodedInstr(pc, word, "ERRBAR", guard, guard_inv, ctrl=ctrl)
    if op12 == 0x98F:
        return DecodedInstr(pc, word, "CCTL", guard, guard_inv, ctrl=ctrl)
    if op12 == 0x919:
        return DecodedInstr(pc, word, "S2R", guard, guard_inv, dst=dst, imm_a=_bits(word, 72, 80), ctrl=ctrl)
    if op12 == 0x805:
        return DecodedInstr(pc, word, "CS2R", guard, guard_inv, dst=dst, imm_a=_bits(word, 72, 80), ctrl=ctrl)
    if op12 == 0x803:
        return DecodedInstr(
            pc, word, "P2R", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24),), imm_a=_bits(word, 32, 64),
            imm_b=_bits(word, 76, 78), ctrl=ctrl,
        )
    if op12 == 0x804:
        return DecodedInstr(
            pc, word, "R2P", guard, guard_inv,
            srcs=(_reg_opnd(word, 24),), imm_a=_bits(word, 32, 64),
            imm_b=_bits(word, 76, 78), ctrl=ctrl,
        )
    if op12 == 0x806:
        return DecodedInstr(
            pc, word, "VOTE", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84), psrc=psrc, psrc_inv=psrc_inv,
            imm_a=_bits(word, 72, 74), ctrl=ctrl,
        )
    if op12 == 0x309:
        return DecodedInstr(
            pc, word, "POPC", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, neg_bit=63),), ctrl=ctrl,
        )

    # --- Conversions, FP64, SFU ---
    if op12 == 0x308:
        return DecodedInstr(
            pc, word, "MUFU", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, 62, 63),), imm_a=_bits(word, 74, 80), ctrl=ctrl,
        )
    if op12 == 0x304:
        src_sz = _bits(word, 84, 86)
        dst_sz = _bits(word, 75, 77)
        if src_sz == 2 and dst_sz == 1:
            f2f_op = "F2F.F16.F32"
        elif src_sz == 1 and dst_sz == 2:
            f2f_op = "F2F.F32.F16"
        elif src_sz == 2 and dst_sz == 2:
            f2f_op = "F2F.F32.F32"
        else:
            raise DecodeError(f"pc={pc:#x}: unsupported F2F sizes src_sz={src_sz} dst_sz={dst_sz}")
        return DecodedInstr(
            pc, word, f2f_op, guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, 62, 63),),
            imm_a=_bits(word, 78, 80), imm_b=_bits(word, 60, 61), imm_c=_bits(word, 77, 78),
            ctrl=ctrl,
        )
    if op12 == 0x310:
        return DecodedInstr(
            pc, word, "F2F.F32.F64", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, 62, 63),), imm_a=_bits(word, 78, 80), ctrl=ctrl,
        )
    if op12 == 0x305:
        return DecodedInstr(
            pc, word, "F2I", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, 62, 63),),
            imm_a=_bits(word, 72, 73), imm_b=_bits(word, 78, 80),
            imm_c=_bits(word, 77, 78), ctrl=ctrl,
        )
    if op12 == 0x306:
        return DecodedInstr(
            pc, word, "I2F.F32", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32),), imm_a=_bits(word, 74, 75),
            imm_b=_bits(word, 78, 80), ctrl=ctrl,
        )
    if op12 == 0x312:
        return DecodedInstr(
            pc, word, "I2F.F64", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32),), imm_a=_bits(word, 74, 75), ctrl=ctrl,
        )
    if op12 == 0x313:
        return DecodedInstr(
            pc, word, "FRND.F64", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 32, 62, 63),), imm_b=_bits(word, 78, 80), ctrl=ctrl,
        )
    if op12 == 0x228:
        return DecodedInstr(
            pc, word, "DMUL", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24, 73, 72), _reg_opnd(word, 32, 62, 63)), ctrl=ctrl,
        )
    if op12 == 0x229:
        return DecodedInstr(
            pc, word, "DADD", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24, 73, 72), _reg_opnd(word, 64, 74, 75)), ctrl=ctrl,
        )
    if op12 == 0x22B:
        return DecodedInstr(
            pc, word, "DFMA", guard, guard_inv, dst=dst,
            srcs=(
                _reg_opnd(word, 24, 73, 72),
                _reg_opnd(word, 32, 62, 63),
                _reg_opnd(word, 64, 74, 75),
            ),
            ctrl=ctrl,
        )

    # --- Warp Shuffles ---
    if op12 == 0xF89:
        return DecodedInstr(
            pc, word, "SHFL", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84), srcs=(_reg_opnd(word, 24),),
            imm_a=_bits(word, 58, 60), imm_b=_bits(word, 53, 58),
            imm_c=_bits(word, 40, 53), offset=1, ctrl=ctrl,
        )
    if op12 == 0x589:
        return DecodedInstr(
            pc, word, "SHFL", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84),
            srcs=(_reg_opnd(word, 24), _reg_opnd(word, 32)),
            imm_a=_bits(word, 58, 60), imm_b=0,
            imm_c=_bits(word, 40, 53), offset=0, ctrl=ctrl,
        )

    # --- Volta SM70 Tensor Core HMMA.884 ---
    if op12 == 0x236:
        hi = word >> 64
        a_col = (hi >> 9) & 1
        b_col = (hi >> 10) & 1
        d_f32 = (hi >> 12) & 1
        c_f32 = (hi >> 14) & 1
        step = (hi >> 15) & 3
        # Verified against CUDA 12.6 ptxas -arch=sm_70 and nvdisasm -b SM70:
        #   hi[12]=d_f32, hi[14]=c_f32 (hi[13]=.SATFINITE).
        #   Valid SM70 forms: F16.F16 (d=0,c=0, STEP0..1), F32.F16 (d=1,c=0, STEP0..3),
        #   and F32.F32 (d=1,c=1, STEP0..3). F16.F32 (d=0,c=1) is illegal on SM70.
        if c_f32 and not d_f32:
            raise DecodeError(
                f"pc={pc:#x}: illegal SM70 HMMA.884.F16.F32 encoding (d_f32=0, c_f32=1)"
            )
        if not d_f32 and step >= 2:
            raise DecodeError(f"pc={pc:#x}: invalid HMMA.884.F16.F16 step {step}")
        return DecodedInstr(
            pc, word, "HMMA.884", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24), _reg_opnd(word, 32), _reg_opnd(word, 64)),
            imm_a=step, imm_b=(a_col | (b_col << 1)), imm_c=(d_f32 | (c_f32 << 1)), ctrl=ctrl,
        )

    # --- Memory Operations: LDG, STG, LDS, STS, LDC, ATOMG ---
    if op12 in (0x381, 0x981):
        size_code = _bits(word, 73, 76)
        if size_code not in MEM_SIZE_BYTES:
            raise DecodeError(f"pc={pc:#x}: invalid LDG size code {size_code}")
        ur_reg = _bits(word, 32, 38) if op12 == 0x981 else UR_URZ
        return DecodedInstr(
            pc, word, "LDG", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24),),
            imm_a=size_code, imm_b=(1 if op12 == 0x981 else 0), imm_c=ur_reg,
            offset=_sext(_bits(word, 40, 64), 24), ctrl=ctrl,
        )
    if op12 in (0x386, 0x986):
        size_code = _bits(word, 73, 76)
        if size_code not in MEM_SIZE_BYTES:
            raise DecodeError(f"pc={pc:#x}: invalid STG size code {size_code}")
        ur_reg = _bits(word, 64, 70) if op12 == 0x986 else UR_URZ
        return DecodedInstr(
            pc, word, "STG", guard, guard_inv,
            srcs=(_reg_opnd(word, 24), _reg_opnd(word, 32)),
            imm_a=size_code, imm_b=(1 if op12 == 0x986 else 0), imm_c=ur_reg,
            offset=_sext(_bits(word, 40, 64), 24), ctrl=ctrl,
        )
    if op12 == 0x984:
        size_code = _bits(word, 73, 76)
        if size_code not in MEM_SIZE_BYTES:
            raise DecodeError(f"pc={pc:#x}: invalid LDS size code {size_code}")
        return DecodedInstr(
            pc, word, "LDS", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24),), imm_a=size_code,
            offset=_sext(_bits(word, 40, 64), 24), ctrl=ctrl,
        )
    if op12 == 0x388:
        size_code = _bits(word, 73, 76)
        if size_code not in MEM_SIZE_BYTES:
            raise DecodeError(f"pc={pc:#x}: invalid STS size code {size_code}")
        return DecodedInstr(
            pc, word, "STS", guard, guard_inv,
            srcs=(_reg_opnd(word, 24), _reg_opnd(word, 32)), imm_a=size_code,
            offset=_sext(_bits(word, 40, 64), 24), ctrl=ctrl,
        )
    if op12 == 0xB82:
        size_code = _bits(word, 73, 76)
        if size_code not in MEM_SIZE_BYTES:
            raise DecodeError(f"pc={pc:#x}: invalid LDC size code {size_code}")
        return DecodedInstr(
            pc, word, "LDC", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24),),
            imm_a=size_code, imm_b=_bits(word, 54, 59),
            offset=_sext(_bits(word, 38, 54), 16), ctrl=ctrl,
        )
    if op12 == 0x3A8:
        return DecodedInstr(
            pc, word, "ATOMG", guard, guard_inv, dst=dst,
            srcs=(_reg_opnd(word, 24), _reg_opnd(word, 32)),
            imm_a=_bits(word, 87, 91), imm_b=_bits(word, 73, 76),
            offset=_sext(_bits(word, 40, 64), 24), ctrl=ctrl,
        )

    # --- General 9-bit ALU / FP32 / FP16x2 Opcode Families ---
    srcs = _alu_srcs(word, form)
    if srcs is None:
        raise DecodeError(f"pc={pc:#x}: unsupported encoding word={word:#034x} op12={op12:#05x}")
    s0, s1, s2 = srcs

    if op9 == 0x002:
        return DecodedInstr(
            pc, word, "MOV", guard, guard_inv, dst=dst,
            srcs=(_strip_mods(s1),), ctrl=ctrl,
        )
    if op9 == 0x024:
        return DecodedInstr(
            pc, word, "IMAD", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84),
            srcs=(
                Operand(s0.kind, s0.reg, s0.imm, s0.neg, False),
                Operand(s1.kind, s1.reg, s1.imm, s1.neg, False),
                Operand(s2.kind, s2.reg, s2.imm, s2.neg, False),
            ),
            imm_a=_bits(word, 73, 74),
            ctrl=ctrl,
        )
    if op9 == 0x025:
        return DecodedInstr(
            pc, word, "IMAD.WIDE", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84),
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 73, 74),
            ctrl=ctrl,
        )
    if op9 == 0x027:
        return DecodedInstr(
            pc, word, "IMAD.HI", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84),
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 73, 74),
            ctrl=ctrl,
        )
    if op9 == 0x010:
        return DecodedInstr(
            pc, word, "IADD3", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84), pdst2=_bits(word, 84, 87),
            psrc=psrc, psrc_inv=psrc_inv,
            psrc2=_bits(word, 77, 80), psrc2_inv=bool(_bits(word, 80, 81)),
            srcs=(
                Operand(s0.kind, s0.reg, s0.imm, s0.neg, False),
                Operand(s1.kind, s1.reg, s1.imm, s1.neg, False),
                Operand(s2.kind, s2.reg, s2.imm, s2.neg, False),
            ),
            imm_a=_bits(word, 74, 75),
            ctrl=ctrl,
        )
    if op9 == 0x011:
        return DecodedInstr(
            pc, word, "LEA", guard, guard_inv, dst=dst,
            pdst=_bits(word, 81, 84), psrc=psrc, psrc_inv=psrc_inv,
            srcs=(
                Operand(s0.kind, s0.reg, s0.imm, s0.neg, False),
                _strip_mods(s1),
                _strip_mods(s2),
            ),
            imm_a=_bits(word, 75, 80),
            imm_b=(_bits(word, 80, 81) | (_bits(word, 74, 75) << 1) | (_bits(word, 73, 74) << 2)),
            ctrl=ctrl,
        )
    if op9 == 0x012:
        return DecodedInstr(
            pc, word, "LOP3", guard, guard_inv, dst=dst,
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 72, 80), ctrl=ctrl,
        )
    if op9 == 0x019:
        return DecodedInstr(
            pc, word, "SHF", guard, guard_inv, dst=dst,
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 73, 75),
            imm_b=(_bits(word, 75, 76) | (_bits(word, 76, 77) << 1) | (_bits(word, 80, 81) << 2)),
            ctrl=ctrl,
        )
    if op9 == 0x016:
        return DecodedInstr(
            pc, word, "PRMT", guard, guard_inv, dst=dst,
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 72, 75), ctrl=ctrl,
        )
    if op9 == 0x026:
        return DecodedInstr(
            pc, word, "IDP4A", guard, guard_inv, dst=dst,
            srcs=(_strip_mods(s0), _strip_mods(s1), _strip_mods(s2)),
            imm_a=_bits(word, 73, 74), imm_b=_bits(word, 74, 75), ctrl=ctrl,
        )
    if op9 == 0x00C:
        return DecodedInstr(
            pc, word, "ISETP", guard, guard_inv,
            pdst=_bits(word, 81, 84), pdst2=_bits(word, 84, 87),
            psrc=psrc, psrc_inv=psrc_inv,
            srcs=(_strip_mods(s0), _strip_mods(s1)),
            imm_a=_bits(word, 76, 79),
            imm_b=_bits(word, 74, 76),
            imm_c=_bits(word, 73, 74),
            ctrl=ctrl,
        )
    if op9 == 0x00B:
        return DecodedInstr(
            pc, word, "FSETP", guard, guard_inv,
            pdst=_bits(word, 81, 84), pdst2=_bits(word, 84, 87),
            psrc=psrc, psrc_inv=psrc_inv,
            srcs=(s0, s1),
            imm_a=_bits(word, 76, 80),
            imm_b=_bits(word, 74, 76),
            ctrl=ctrl,
        )
    if op9 == 0x007:
        return DecodedInstr(
            pc, word, "SEL", guard, guard_inv, dst=dst,
            psrc=psrc, psrc_inv=psrc_inv,
            srcs=(_strip_mods(s0), _strip_mods(s1)), ctrl=ctrl,
        )
    if op9 == 0x008:
        return DecodedInstr(
            pc, word, "FSEL", guard, guard_inv, dst=dst,
            psrc=psrc, psrc_inv=psrc_inv,
            srcs=(s0, s1), ctrl=ctrl,
        )
    if op9 == 0x009:
        return DecodedInstr(
            pc, word, "FMNMX", guard, guard_inv, dst=dst,
            psrc=psrc, psrc_inv=psrc_inv,
            srcs=(s0, s1), ctrl=ctrl,
        )
    if op9 == 0x021:
        b_opnd = s1 if form in (1, 4, 5) else s2
        return DecodedInstr(
            pc, word, "FADD", guard, guard_inv, dst=dst,
            srcs=(s0, b_opnd), imm_a=_bits(word, 77, 78), imm_b=_bits(word, 78, 80),
            ctrl=ctrl,
        )
    if op9 == 0x020:
        return DecodedInstr(
            pc, word, "FMUL", guard, guard_inv, dst=dst,
            srcs=(s0, s1), imm_a=_bits(word, 77, 78), imm_b=_bits(word, 78, 80),
            ctrl=ctrl,
        )
    if op9 == 0x023:
        return DecodedInstr(
            pc, word, "FFMA", guard, guard_inv, dst=dst,
            srcs=(s0, s1, s2), imm_a=_bits(word, 77, 78), ctrl=ctrl,
        )
    if op9 == 0x030:
        f32_unpack = _bits(word, 78, 79)
        op_name = "HADD2.F32" if f32_unpack else "HADD2"
        b_opnd = s1 if form in (1, 4, 5) else s2
        b_swiz = 0 if b_opnd.kind == K_IMM else _bits(word, 60, 62)
        return DecodedInstr(
            pc, word, op_name, guard, guard_inv, dst=dst,
            srcs=(s0, b_opnd), imm_a=_bits(word, 74, 76), imm_b=b_swiz,
            imm_c=_bits(word, 77, 78), ctrl=ctrl,
        )
    if op9 == 0x032:
        b_opnd = s1 if form in (1, 4, 5) else s2
        b_swiz = 0 if b_opnd.kind == K_IMM else _bits(word, 60, 62)
        return DecodedInstr(
            pc, word, "HMUL2", guard, guard_inv, dst=dst,
            srcs=(s0, b_opnd), imm_a=_bits(word, 74, 76), imm_b=b_swiz,
            imm_c=_bits(word, 77, 78), ctrl=ctrl,
        )
    if op9 == 0x031:
        # On SM70 HFMA2, bits [75:74] are s0 half-swizzle, NOT reg[71:64] neg/abs.
        # The register at [71:64] (s2 in forms 1/4/5, s1 in forms 2/3) uses bit 84 (neg)
        # and bit 83 (abs), while imm32 operands own bits [63:32] (no [61:60] swizzle).
        rc_neg = bool(_bits(word, 84, 85))
        rc_abs = bool(_bits(word, 83, 84))
        if form in (1, 4, 5):
            s1_h = s1
            s1_swiz = 0 if s1_h.kind == K_IMM else _bits(word, 60, 62)
            s2_h = Operand(s2.kind, s2.reg, s2.imm, rc_neg, rc_abs)
            s2_swiz = 0
        else:
            s1_h = Operand(s1.kind, s1.reg, s1.imm, rc_neg, rc_abs)
            s1_swiz = 0
            s2_h = s2
            s2_swiz = 0 if s2_h.kind == K_IMM else _bits(word, 60, 62)
        return DecodedInstr(
            pc, word, "HFMA2", guard, guard_inv, dst=dst,
            srcs=(s0, s1_h, s2_h), imm_a=_bits(word, 74, 76), imm_b=s1_swiz,
            imm_c=_bits(word, 77, 78) | (s2_swiz << 1), ctrl=ctrl,
        )

    raise DecodeError(f"pc={pc:#x}: unsupported SM70 opcode op12={op12:#05x} word={word:#034x}")


def decode_program(code: bytes, base_pc: int = 0) -> List[DecodedInstr]:
    """Decode a little-endian 128-bit instruction stream."""
    if not code or len(code) % 16 != 0:
        raise DecodeError(f"code length {len(code)} is empty or not a multiple of 16 bytes")
    prog: List[DecodedInstr] = []
    for off in range(0, len(code), 16):
        word = int.from_bytes(code[off : off + 16], "little")
        prog.append(decode_word(word, base_pc + off))
    return prog


def disassemble_instr(ins: DecodedInstr) -> str:
    """Format a compact independent diagnostic disassembly of a DecodedInstr."""
    g = ""
    if not (ins.guard == PRED_PT and not ins.guard_inv):
        p = "PT" if ins.guard == PRED_PT else f"P{ins.guard}"
        g = f"@{'!' if ins.guard_inv else ''}{p} "
    dst_s = "RZ" if ins.dst == REG_RZ else f"R{ins.dst}"
    return f"/*{ins.pc:04x}*/ {g}{ins.op} dst={dst_s} [stall={ins.ctrl.stall}]"


# ---------------------------------------------------------------------------
# Bounds-Checked Global, Shared (w/ 32-Bank Telemetry), and Constant Arenas
# ---------------------------------------------------------------------------


@dataclass
class _MemRegion:
    base: int
    data: bytearray
    readonly: bool
    name: str

    @property
    def end(self) -> int:
        return self.base + len(self.data)


class GlobalMemory:
    """Sparse, bounds-checked, alignment-checked 64-bit GPU global memory."""

    def __init__(self) -> None:
        self._regions: List[_MemRegion] = []

    def map_region(
        self,
        base_va: int,
        size_or_data: int | bytes | bytearray,
        *,
        readonly: bool = False,
        name: str = "",
    ) -> int:
        if isinstance(size_or_data, int):
            if size_or_data <= 0:
                raise ValueError("region size must be positive")
            buf = bytearray(size_or_data)
        else:
            if len(size_or_data) == 0:
                raise ValueError("region data must be non-empty")
            buf = bytearray(size_or_data)
        end_va = base_va + len(buf)
        for r in self._regions:
            if not (end_va <= r.base or base_va >= r.end):
                raise ValueError(
                    f"global region [{base_va:#x}, {end_va:#x}) overlaps "
                    f"{r.name or 'region'} [{r.base:#x}, {r.end:#x})"
                )
        self._regions.append(_MemRegion(base_va, buf, readonly, name))
        return base_va

    def _locate(self, addr: int, nbytes: int, write: bool, ctx: str) -> Tuple[_MemRegion, int]:
        if addr < 0 or (addr & (nbytes - 1)) != 0:
            raise MisalignedAddrError(
                f"{ctx}: misaligned {nbytes}B global {'store' if write else 'load'} at {addr:#x}"
            )
        end = addr + nbytes
        for r in self._regions:
            if r.base <= addr and end <= r.end:
                if write and r.readonly:
                    raise OOBMemoryError(
                        f"{ctx}: write to read-only global region {r.name!r} at {addr:#x}"
                    )
                return r, addr - r.base
        raise OOBMemoryError(
            f"{ctx}: out-of-bounds {nbytes}B global {'store' if write else 'load'} at {addr:#x}"
        )

    def read_bytes(self, addr: int, nbytes: int, ctx: str = "global") -> bytes:
        r, off = self._locate(addr, nbytes, False, ctx)
        return bytes(r.data[off : off + nbytes])

    def write_bytes(self, addr: int, payload: bytes, ctx: str = "global") -> None:
        r, off = self._locate(addr, len(payload), True, ctx)
        r.data[off : off + len(payload)] = payload

    def read_raw(self, addr: int, nbytes: int) -> bytes:
        """Host-side inspection read (any byte length within a mapped region)."""
        end = addr + nbytes
        for r in self._regions:
            if r.base <= addr and end <= r.end:
                off = addr - r.base
                return bytes(r.data[off : off + nbytes])
        raise OOBMemoryError(f"host read_raw OOB at {addr:#x} (+{nbytes})")

    def atomic_u32(self, addr: int, op: int, val: int, dtype: int = 0, ctx: str = "ATOMG") -> int:
        old = struct.unpack("<I", self.read_bytes(addr, 4, ctx))[0]
        if dtype == 5:  # F32
            if op != 0:
                raise DecodeError(f"{ctx}: unsupported F32 ATOMG op {op}")
            new = f32_to_u32(u32_to_f32(old) + u32_to_f32(val))
        elif dtype in (0, 1):  # U32 / S32
            if op == 0:  # ADD
                new = _u32(old + val)
            elif op == 1:  # MIN
                new = _u32(min(_s32(old), _s32(val))) if dtype == 1 else min(old, val & 0xFFFFFFFF)
            elif op == 2:  # MAX
                new = _u32(max(_s32(old), _s32(val))) if dtype == 1 else max(old, val & 0xFFFFFFFF)
            elif op == 3:  # INC
                new = 0 if old >= (val & 0xFFFFFFFF) else _u32(old + 1)
            elif op == 4:  # DEC
                new = (val & 0xFFFFFFFF) if (old == 0 or old > (val & 0xFFFFFFFF)) else _u32(old - 1)
            elif op == 5:  # AND
                new = old & val & 0xFFFFFFFF
            elif op == 6:  # OR
                new = (old | val) & 0xFFFFFFFF
            elif op == 7:  # XOR
                new = (old ^ val) & 0xFFFFFFFF
            elif op == 8:  # EXCH
                new = val & 0xFFFFFFFF
            else:
                raise DecodeError(f"{ctx}: unsupported ATOMG op {op}")
        else:
            raise DecodeError(f"{ctx}: unsupported ATOMG dtype {dtype}")
        self.write_bytes(addr, struct.pack("<I", new), ctx)
        return old


class SharedMemory:
    """Bounds-checked CTA shared memory with Volta 32-bank conflict counter."""

    NUM_BANKS = 32

    def __init__(self, size_bytes: int = 65536) -> None:
        if size_bytes <= 0 or size_bytes % 4 != 0:
            raise ValueError("SMEM size must be a positive multiple of 4 bytes")
        self.data = bytearray(size_bytes)
        self.transactions = 0
        self.bank_conflicts = 0
        self.max_way = 0

    def _check(self, addr: int, nbytes: int, ctx: str) -> None:
        if addr < 0 or addr + nbytes > len(self.data):
            raise OOBMemoryError(
                f"{ctx}: OOB {nbytes}B SMEM access at {addr:#x} (size={len(self.data):#x})"
            )
        if (addr & (nbytes - 1)) != 0:
            raise MisalignedAddrError(f"{ctx}: misaligned {nbytes}B SMEM access at {addr:#x}")

    def read_bytes(self, addr: int, nbytes: int, ctx: str = "LDS") -> bytes:
        self._check(addr, nbytes, ctx)
        return bytes(self.data[addr : addr + nbytes])

    def write_bytes(self, addr: int, payload: bytes, ctx: str = "STS") -> None:
        self._check(addr, len(payload), ctx)
        self.data[addr : addr + len(payload)] = payload

    def record_warp_access(self, lane_addrs: Sequence[Tuple[int, int]], nbytes: int) -> int:
        """Account Volta 32-bank SMEM conflicts for a warp-wide LDS/STS issue."""
        if not lane_addrs:
            return 0
        if nbytes <= 4:
            phase_width = 32
            words_per_lane = 1
        elif nbytes == 8:
            phase_width = 16
            words_per_lane = 2
        else:
            phase_width = 8
            words_per_lane = 4

        total_conflicts = 0
        for p_start in range(0, LANES, phase_width):
            p_end = p_start + phase_width
            phase_items = [(l, a) for l, a in lane_addrs if p_start <= l < p_end]
            if not phase_items:
                continue
            self.transactions += 1
            bank_words: Dict[int, set] = {}
            for _, addr in phase_items:
                base_word = addr >> 2
                for w in range(words_per_lane):
                    word_idx = base_word + w
                    bank = word_idx & (self.NUM_BANKS - 1)
                    bank_words.setdefault(bank, set()).add(word_idx)
            way = max((len(ws) for ws in bank_words.values()), default=1)
            if way > self.max_way:
                self.max_way = way
            if way > 1:
                conflicts = way - 1
                self.bank_conflicts += conflicts
                total_conflicts += conflicts
        return total_conflicts


class ConstantMemory:
    """Bounds-checked constant memory banks c[bank][offset]."""

    def __init__(self, cbuf0_size: int = 4096) -> None:
        self._banks: Dict[int, bytearray] = {0: bytearray(cbuf0_size)}

    def set_bank(self, bank: int, data: bytes | bytearray) -> None:
        if not 0 <= bank < 32:
            raise ValueError(f"invalid constant bank {bank}")
        self._banks[bank] = bytearray(data)

    def write_u32(self, offset: int, val: int, bank: int = 0) -> None:
        buf = self._banks[bank]
        if offset < 0 or offset + 4 > len(buf):
            raise OOBMemoryError(f"cbuf write OOB c[{bank:#x}][{offset:#x}]")
        struct.pack_into("<I", buf, offset, val & 0xFFFFFFFF)

    def write_u64(self, offset: int, val: int, bank: int = 0) -> None:
        self.write_u32(offset, val & 0xFFFFFFFF, bank)
        self.write_u32(offset + 4, (val >> 32) & 0xFFFFFFFF, bank)

    def write_f32(self, offset: int, val: float, bank: int = 0) -> None:
        self.write_u32(offset, f32_to_u32(val), bank)

    def read_bytes(self, bank: int, offset: int, nbytes: int, ctx: str = "cbuf") -> bytes:
        if bank not in self._banks:
            raise OOBMemoryError(f"{ctx}: unmapped constant bank c[{bank:#x}]")
        buf = self._banks[bank]
        if offset < 0 or offset + nbytes > len(buf):
            raise OOBMemoryError(
                f"{ctx}: OOB {nbytes}B read at c[{bank:#x}][{offset:#x}] (size={len(buf):#x})"
            )
        if (offset & (nbytes - 1)) != 0:
            raise MisalignedAddrError(
                f"{ctx}: misaligned {nbytes}B read at c[{bank:#x}][{offset:#x}]"
            )
        return bytes(buf[offset : offset + nbytes])

    def read_u32(self, bank: int, offset: int, ctx: str = "cbuf") -> int:
        return struct.unpack("<I", self.read_bytes(bank, offset, 4, ctx))[0]


# ---------------------------------------------------------------------------
# Warp & CTA Execution Engine (Volta SM70 ITS Semantics + Safety Traps)
# ---------------------------------------------------------------------------


@dataclass
class EmuStats:
    instructions_executed: int = 0
    warp_steps: int = 0
    smem_transactions: int = 0
    smem_bank_conflicts: int = 0
    smem_max_way: int = 0
    global_loads: int = 0
    global_stores: int = 0
    hmma_steps: int = 0
    bar_syncs: int = 0


class _Lane:
    __slots__ = (
        "lane_id", "tid", "pc", "state", "wait_bar", "wait_mask",
        "r", "r_init", "p", "p_init",
    )

    def __init__(self, lane_id: int, tid: Tuple[int, int, int], active: bool, entry_pc: int) -> None:
        self.lane_id = lane_id
        self.tid = tid
        self.pc = entry_pc
        self.state = ST_RUN if active else ST_ABSENT
        self.wait_bar = -1
        self.wait_mask = 0
        self.r = [0] * 255
        self.r_init = [False] * 255
        self.p = [False] * 7
        self.p_init = [False] * 7


class _Warp:
    def __init__(
        self,
        warp_id: int,
        lane_tids: Sequence[Optional[Tuple[int, int, int]]],
        ctaid: Tuple[int, int, int],
        entry_pc: int,
    ) -> None:
        self.warp_id = warp_id
        self.ctaid = ctaid
        self.lanes = [
            _Lane(
                i,
                lane_tids[i] if lane_tids[i] is not None else (0, 0, 0),
                lane_tids[i] is not None,
                entry_pc,
            )
            for i in range(LANES)
        ]
        self.bar_mask = [0] * 16
        self.bar_target = [-1] * 16
        self.bar_poison = [False] * 16
        self.pending_wr: List[set[int]] = [set() for _ in range(6)]
        self.pending_rd: List[set[int]] = [set() for _ in range(6)]
        self.clock = 0
        self._c_buf: Optional[ctypes.Array] = None
        self._c_sync_in: bool = False

    def all_done(self) -> bool:
        return all(l.state in (ST_EXIT, ST_ABSENT) for l in self.lanes)

    def at_cta_bar(self) -> bool:
        has_bar = False
        for l in self.lanes:
            if l.state == ST_WAIT_BAR:
                has_bar = True
            elif l.state in (ST_RUN, ST_WAIT_BSYNC, ST_WAIT_WARPSYNC):
                return False
        return has_bar


# ---------------------------------------------------------------------------
# Optional Portable C99 Offline Execution Accelerator (toolchain/_emu_sm70_fast.so)
# ---------------------------------------------------------------------------
# Strictly offline accelerator for toolchain/emu_sm70.py (0 C in engine/).
# Set VOLTASM_EMU_PURE_PY=1 to force pure-Python execution at any time.

_OP_TO_ID: Dict[str, int] = {
    "NOP": 0,
    "EXIT": 1,
    "BRA": 2,
    "BSSY": 3,
    "BSYNC": 4,
    "BMOV_B2R": 5,
    "BMOV_R2B": 6,
    "WARPSYNC": 7,
    "BAR.SYNC": 8,
    "MEMBAR": 9,
    "ERRBAR": 10,
    "CCTL": 11,
    "S2R": 12,
    "CS2R": 13,
    "P2R": 14,
    "R2P": 15,
    "VOTE": 16,
    "POPC": 17,
    "MUFU": 18,
    "F2F.F16.F32": 19,
    "F2F.F32.F16": 20,
    "F2F.F32.F32": 21,
    "F2F.F32.F64": 22,
    "F2I": 23,
    "I2F.F32": 24,
    "I2F.F64": 25,
    "FRND.F64": 26,
    "DMUL": 27,
    "DADD": 28,
    "DFMA": 29,
    "SHFL": 30,
    "HMMA.884": 31,
    "LDG": 32,
    "STG": 33,
    "LDS": 34,
    "STS": 35,
    "LDC": 36,
    "ATOMG": 37,
    "MOV": 38,
    "IMAD": 39,
    "IMAD.WIDE": 40,
    "IMAD.HI": 41,
    "IADD3": 42,
    "LEA": 43,
    "LOP3": 44,
    "SHF": 45,
    "PRMT": 46,
    "IDP4A": 47,
    "ISETP": 48,
    "FSETP": 49,
    "SEL": 50,
    "FSEL": 51,
    "FMNMX": 52,
    "FADD": 53,
    "FMUL": 54,
    "FFMA": 55,
    "HADD2.F32": 56,
    "HADD2": 57,
    "HMUL2": 58,
    "HFMA2": 59,
}

_INSTR_C_STRUCT = struct.Struct("<QQiIIIBBBBIBBBBIBBBBI16B")
_EMPTY_OPND = Operand()


class _MemRegionC(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
        ("readonly", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _CbufBankC(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
        ("present", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _EmuStatsC(ctypes.Structure):
    _fields_ = [
        ("instructions_executed", ctypes.c_uint64),
        ("warp_steps", ctypes.c_uint64),
        ("smem_transactions", ctypes.c_uint64),
        ("smem_bank_conflicts", ctypes.c_uint64),
        ("smem_max_way", ctypes.c_uint64),
        ("global_loads", ctypes.c_uint64),
        ("global_stores", ctypes.c_uint64),
        ("hmma_steps", ctypes.c_uint64),
        ("bar_syncs", ctypes.c_uint64),
    ]


class _RunArgsC(ctypes.Structure):
    _fields_ = [
        ("prog", ctypes.c_void_p),
        ("sb_precomp", ctypes.c_void_p),
        ("base_pc", ctypes.c_uint64),
        ("n_instrs", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("check_scoreboard", ctypes.c_uint32),
        ("n_gmem", ctypes.c_uint32),
        ("gmem", ctypes.c_void_p),
        ("cbuf", ctypes.c_void_p),
        ("smem_data", ctypes.c_void_p),
        ("smem_size", ctypes.c_uint64),
        ("bx", ctypes.c_uint32),
        ("by", ctypes.c_uint32),
        ("bz", ctypes.c_uint32),
        ("cx", ctypes.c_uint32),
        ("cy", ctypes.c_uint32),
        ("cz", ctypes.c_uint32),
        ("stats", ctypes.c_void_p),
        ("err_buf", ctypes.c_void_p),
        ("err_buf_len", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


_TRAP_CODE_TO_EXC = {
    1: DecodeError,
    2: UninitRegError,
    3: MisalignedRegError,
    4: OOBMemoryError,
    5: MisalignedAddrError,
    6: InvalidAddrSpaceError,
    7: DeadlockError,
    8: ScoreboardHazardError,
}


def _load_fast_lib() -> Optional[ctypes.CDLL]:
    so_path = Path(__file__).resolve().with_name("_emu_sm70_fast.so")
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.emu_run_cta.argtypes = [ctypes.POINTER(_RunArgsC)]
        lib.emu_run_cta.restype = ctypes.c_int
        lib.emu_run_grid.argtypes = [ctypes.POINTER(_RunArgsC)]
        lib.emu_run_grid.restype = ctypes.c_int
        lib.emu_sb_sizeof.argtypes = []
        lib.emu_sb_sizeof.restype = ctypes.c_uint32
        lib.emu_precompute_sb.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        lib.emu_precompute_sb.restype = None
        lib.emu_warp_sizeof.argtypes = []
        lib.emu_warp_sizeof.restype = ctypes.c_uint32
        lib.emu_warp_init.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.emu_warp_init.restype = None
        lib.emu_warp_sync_lanes_in.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.emu_warp_sync_lanes_in.restype = None
        lib.emu_warp_sync_lanes_out.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.emu_warp_sync_lanes_out.restype = None
        lib.emu_step_warp_one.argtypes = [
            ctypes.POINTER(_RunArgsC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.emu_step_warp_one.restype = ctypes.c_int
        lib.emu_hmma_v100_dot4.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.emu_hmma_v100_dot4.restype = ctypes.c_uint32
        lib.emu_mufu_v100_f32.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.emu_mufu_v100_f32.restype = ctypes.c_int
        lib.emu_f64_fma_u64.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.emu_f64_fma_u64.restype = ctypes.c_uint64
        lib.emu_f32_fma_u32.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.emu_f32_fma_u32.restype = ctypes.c_uint32
        lib.emu_f16_fma_u16.argtypes = [ctypes.c_uint16, ctypes.c_uint16, ctypes.c_uint16]
        lib.emu_f16_fma_u16.restype = ctypes.c_uint16
        return lib
    except (OSError, AttributeError):
        return None


_FAST_LIB: Optional[ctypes.CDLL] = _load_fast_lib()


def _use_pure_py() -> bool:
    return os.environ.get("VOLTASM_EMU_PURE_PY", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def c_accel_available() -> bool:
    """Return True if the compiled C99 offline accelerator shared library is loaded."""
    return _FAST_LIB is not None


def c_accel_active() -> bool:
    """Return True if the C99 accelerator is loaded and not disabled by VOLTASM_EMU_PURE_PY."""
    return _FAST_LIB is not None and not _use_pure_py()


def _pack_program_c(prog: Sequence[DecodedInstr]) -> Optional[ctypes.Array]:
    n = len(prog)
    if n == 0:
        return None
    raw = bytearray(n * _INSTR_C_STRUCT.size)
    pack_into = _INSTR_C_STRUCT.pack_into
    stride = _INSTR_C_STRUCT.size
    op_to_id = _OP_TO_ID
    empty = _EMPTY_OPND
    for i, ins in enumerate(prog):
        op_id = op_to_id.get(ins.op)
        if op_id is None:
            return None
        srcs = ins.srcs
        n_s = len(srcs)
        s0 = srcs[0] if n_s > 0 else empty
        s1 = srcs[1] if n_s > 1 else empty
        s2 = srcs[2] if n_s > 2 else empty
        c = ins.ctrl
        pack_into(
            raw,
            i * stride,
            ins.pc,
            ins.target,
            ins.offset,
            ins.imm_a & 0xFFFFFFFF,
            ins.imm_b & 0xFFFFFFFF,
            ins.imm_c & 0xFFFFFFFF,
            s0.kind, s0.reg, 1 if s0.neg else 0, 1 if s0.abs else 0, s0.imm & 0xFFFFFFFF,
            s1.kind, s1.reg, 1 if s1.neg else 0, 1 if s1.abs else 0, s1.imm & 0xFFFFFFFF,
            s2.kind, s2.reg, 1 if s2.neg else 0, 1 if s2.abs else 0, s2.imm & 0xFFFFFFFF,
            op_id,
            ins.guard,
            1 if ins.guard_inv else 0,
            ins.dst,
            ins.pdst,
            ins.pdst2,
            ins.psrc,
            1 if ins.psrc_inv else 0,
            ins.psrc2,
            1 if ins.psrc2_inv else 0,
            c.stall,
            c.wr,
            c.rd,
            c.wait,
            0,
            0,
        )
    return (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)


@functools.lru_cache(maxsize=256)
def _decode_and_validate_cached(
    code: bytes, base_pc: int
) -> Tuple[Tuple[DecodedInstr, ...], Dict[int, int], Optional[ctypes.Array], Optional[ctypes.Array]]:
    prog = tuple(decode_program(code, base_pc=base_pc))
    pc_to_idx = {ins.pc: i for i, ins in enumerate(prog)}
    end_pc = base_pc + len(code)
    for ins in prog:
        if ins.op in ("BRA", "BSSY"):
            if ins.target not in pc_to_idx:
                raise DecodeError(
                    f"pc={ins.pc:#x}: {ins.op} target {ins.target:#x} outside program "
                    f"[{base_pc:#x}, {end_pc:#x})"
                )
        if ins.op == "BSSY":
            tgt_ins = prog[pc_to_idx[ins.target]]
            if tgt_ins.op != "BSYNC" or tgt_ins.imm_a != ins.imm_a:
                raise DeadlockError(
                    f"pc={ins.pc:#x}: BSSY B{ins.imm_a} target {ins.target:#x} "
                    f"is {tgt_ins.op} (not matching BSYNC B{ins.imm_a})"
                )
    c_buf = _pack_program_c(prog) if _FAST_LIB is not None else None
    sb_buf: Optional[ctypes.Array] = None
    if _FAST_LIB is not None and c_buf is not None and len(prog) > 0:
        sb_sz = int(_FAST_LIB.emu_sb_sizeof())
        sb_buf = (ctypes.c_uint8 * (len(prog) * sb_sz))()
        _FAST_LIB.emu_precompute_sb(ctypes.addressof(c_buf), len(prog), ctypes.addressof(sb_buf))
    return prog, pc_to_idx, c_buf, sb_buf


class Sm70Emulator:
    """Functional 32-lane Volta SM70 SASS warp/CTA/grid emulator."""

    def __init__(
        self,
        code: bytes,
        *,
        gmem: Optional[GlobalMemory] = None,
        cbuf: Optional[ConstantMemory] = None,
        smem_size: int = 65536,
        base_pc: int = 0,
        max_steps: int = 200_000,
        check_scoreboard: bool = False,
    ) -> None:
        code_bytes = bytes(code)
        self.base_pc = base_pc
        prog_t, pc_map, c_buf, sb_buf = _decode_and_validate_cached(code_bytes, base_pc)
        self.prog: List[DecodedInstr] = list(prog_t)
        self.pc_to_idx: Dict[int, int] = dict(pc_map)
        self._c_prog_buf: Optional[ctypes.Array] = c_buf
        self._c_sb_buf: Optional[ctypes.Array] = sb_buf
        self.end_pc = base_pc + len(code_bytes)
        self.gmem = gmem if gmem is not None else GlobalMemory()
        self.cbuf = cbuf if cbuf is not None else ConstantMemory()
        self.smem_size = smem_size
        self.max_steps = max_steps
        self.check_scoreboard = check_scoreboard
        self._step_cbuf_arr = (_CbufBankC * 32)()
        self._step_cbuf_multi = False
        self._step_gmem_arr = (_MemRegionC * 16)()
        self._step_st = _EmuStatsC()
        self._step_err = ctypes.create_string_buffer(256)
        self._step_flags = ctypes.c_uint32(0)
        self._step_args = _RunArgsC()

    def _validate_static_targets(self) -> None:
        for ins in self.prog:
            if ins.op in ("BRA", "BSSY"):
                if ins.target not in self.pc_to_idx:
                    raise DecodeError(
                        f"pc={ins.pc:#x}: {ins.op} target {ins.target:#x} outside program "
                        f"[{self.base_pc:#x}, {self.end_pc:#x})"
                    )
            if ins.op == "BSSY":
                tgt_ins = self.prog[self.pc_to_idx[ins.target]]
                if tgt_ins.op != "BSYNC" or tgt_ins.imm_a != ins.imm_a:
                    raise DeadlockError(
                        f"pc={ins.pc:#x}: BSSY B{ins.imm_a} target {ins.target:#x} "
                        f"is {tgt_ins.op} (not matching BSYNC B{ins.imm_a})"
                    )

    @staticmethod
    def _check_align(reg: int, align: int, ctx: str) -> None:
        if reg == REG_RZ:
            return
        if (reg % align) != 0:
            raise MisalignedRegError(f"{ctx}: register R{reg} must be {align}-aligned")
        if reg + align > REG_RZ:
            raise MisalignedRegError(
                f"{ctx}: {align}-register bundle R{reg}..R{reg + align - 1} exceeds R254"
            )

    @staticmethod
    def _read_r(lane: _Lane, reg: int, ctx: str) -> int:
        if reg == REG_RZ:
            return 0
        if not lane.r_init[reg]:
            raise UninitRegError(f"{ctx}: lane {lane.lane_id} read uninitialized R{reg}")
        return lane.r[reg]

    @staticmethod
    def _write_r(lane: _Lane, reg: int, val: int) -> None:
        if reg == REG_RZ:
            return
        lane.r[reg] = val & 0xFFFFFFFF
        lane.r_init[reg] = True

    @staticmethod
    def _read_r64(lane: _Lane, reg: int, ctx: str) -> int:
        if reg == REG_RZ:
            return 0
        Sm70Emulator._check_align(reg, 2, ctx)
        if reg + 1 >= REG_RZ:
            raise MisalignedRegError(f"{ctx}: 64-bit pair R{reg}:R{reg+1} out of range")
        lo = Sm70Emulator._read_r(lane, reg, ctx)
        hi = Sm70Emulator._read_r(lane, reg + 1, ctx)
        return lo | (hi << 32)

    @staticmethod
    def _write_r64(lane: _Lane, reg: int, lo: int, hi: int, ctx: str) -> None:
        if reg == REG_RZ:
            return
        Sm70Emulator._check_align(reg, 2, ctx)
        if reg + 1 >= REG_RZ:
            raise MisalignedRegError(f"{ctx}: 64-bit pair R{reg}:R{reg+1} out of range")
        Sm70Emulator._write_r(lane, reg, lo)
        Sm70Emulator._write_r(lane, reg + 1, hi)

    @staticmethod
    def _read_p(lane: _Lane, pred: int, inv: bool, ctx: str) -> bool:
        if pred == PRED_PT:
            val = True
        else:
            if not lane.p_init[pred]:
                raise UninitRegError(f"{ctx}: lane {lane.lane_id} read uninitialized P{pred}")
            val = lane.p[pred]
        return (not val) if inv else val

    @staticmethod
    def _write_p(lane: _Lane, pred: int, val: bool) -> None:
        if pred == PRED_PT:
            return
        lane.p[pred] = bool(val)
        lane.p_init[pred] = True

    def _eval_u32(self, lane: _Lane, opnd: Operand, ctx: str) -> int:
        if opnd.kind == K_REG:
            return self._read_r(lane, opnd.reg, ctx)
        if opnd.kind == K_IMM:
            return opnd.imm & 0xFFFFFFFF
        if opnd.kind == K_CB:
            return self.cbuf.read_u32(opnd.reg, opnd.imm, ctx)
        raise DecodeError(f"{ctx}: empty operand")

    def _eval_f32_bits(self, lane: _Lane, opnd: Operand, ctx: str) -> int:
        bits = self._eval_u32(lane, opnd, ctx)
        if opnd.abs:
            bits &= 0x7FFFFFFF
        if opnd.neg:
            bits ^= 0x80000000
        return bits

    def _eval_f32(self, lane: _Lane, opnd: Operand, ctx: str) -> float:
        return u32_to_f32(self._eval_f32_bits(lane, opnd, ctx))

    # --- Quadpair HMMA.884 Tensor Core Semantics ---

    def _exec_hmma_884(
        self, warp: _Warp, group: List[_Lane], ins: DecodedInstr, stats: EmuStats
    ) -> None:
        ctx = f"pc={ins.pc:#x} HMMA.884"
        a_reg = ins.srcs[0].reg
        b_reg = ins.srcs[1].reg
        c_reg = ins.srcs[2].reg
        d_reg = ins.dst
        self._check_align(a_reg, 2, ctx)
        self._check_align(b_reg, 2, ctx)
        self._check_align(c_reg, 2, ctx)
        self._check_align(d_reg, 2, ctx)

        step = ins.imm_a
        a_col = bool(ins.imm_b & 1)
        b_col = bool(ins.imm_b & 2)
        d_f32 = bool(ins.imm_c & 1)
        c_f32 = bool(ins.imm_c & 2)

        active_set = {l.lane_id for l in group}
        lane_a: Dict[int, Tuple[int, int, int, int]] = {}
        lane_b: Dict[int, Tuple[int, int, int, int]] = {}
        lane_c: Dict[int, Tuple[int, int]] = {}
        for l in group:
            if a_reg == REG_RZ:
                ra0, ra1 = 0, 0
            else:
                ra0 = self._read_r(l, a_reg, ctx)
                ra1 = self._read_r(l, a_reg + 1, ctx)
            if b_reg == REG_RZ:
                rb0, rb1 = 0, 0
            else:
                rb0 = self._read_r(l, b_reg, ctx)
                rb1 = self._read_r(l, b_reg + 1, ctx)
            lane_a[l.lane_id] = (
                ra0 & 0xFFFF, ra0 >> 16,
                ra1 & 0xFFFF, ra1 >> 16,
            )
            lane_b[l.lane_id] = (
                rb0 & 0xFFFF, rb0 >> 16,
                rb1 & 0xFFFF, rb1 >> 16,
            )
            if c_reg == REG_RZ:
                lane_c[l.lane_id] = (0, 0)
            else:
                lane_c[l.lane_id] = (
                    self._read_r(l, c_reg, ctx),
                    self._read_r(l, c_reg + 1, ctx),
                )

        for qp in range(4):
            qp_lanes = [qp * 4 + (t & 3) + (t >> 2) * 16 for t in range(8)]
            present = [lid for lid in qp_lanes if lid in active_set]
            if not present:
                continue
            if len(present) != 8:
                raise DeadlockError(
                    f"{ctx}: divergent HMMA.884 execution in quadpair {qp} "
                    f"(only {len(present)}/8 lanes active)"
                )

            if d_reg == REG_RZ:
                continue

            mat_a = [[0] * 4 for _ in range(8)]
            mat_b_t = [[0] * 4 for _ in range(8)]
            for t, lid in enumerate(qp_lanes):
                av = lane_a[lid]
                bv = lane_b[lid]
                if not a_col:
                    for k in range(4):
                        mat_a[t][k] = av[k]
                else:
                    m0 = (t >> 2) * 4
                    k = t & 3
                    for v in range(4):
                        mat_a[m0 + v][k] = av[v]
                if b_col:
                    for k in range(4):
                        mat_b_t[t][k] = bv[k]
                else:
                    n0 = (t >> 2) * 4
                    k = t & 3
                    for v in range(4):
                        mat_b_t[n0 + v][k] = bv[v]

            mat_c: Optional[List[Tuple[int, int, int, int]]] = None
            if d_f32 and not c_f32:
                # HMMA.884.F32.F16: Rc:Rc+1 carries the .f16 C fragment layout (PTX ISA
                # Fig. 53: thread t holds row t, cols 0..3 in STEP0..1 / cols 4..7 in STEP2..3).
                mat_c = []
                for lid in qp_lanes:
                    lc0, lc1 = lane_c[lid]
                    mat_c.append((lc0 & 0xFFFF, lc0 >> 16, lc1 & 0xFFFF, lc1 >> 16))

            for t, lid in enumerate(qp_lanes):
                lane = warp.lanes[lid]
                c0, c1 = lane_c[lid]
                if d_f32:
                    m = (t & 1) + ((step & 1) * 2) + ((t >> 2) * 4)
                    n_sub = t & 2
                    n0 = n_sub + ((step >> 1) * 4)
                    row_a = mat_a[m]
                    if c_f32:
                        out0 = hmma_v100_dot4_f32(row_a, mat_b_t[n0], c0)
                        out1 = hmma_v100_dot4_f32(row_a, mat_b_t[n0 + 1], c1)
                    else:
                        assert mat_c is not None
                        out0 = hmma_v100_dot4_f32_f16(row_a, mat_b_t[n0], mat_c[m][n_sub])
                        out1 = hmma_v100_dot4_f32_f16(row_a, mat_b_t[n0 + 1], mat_c[m][n_sub + 1])
                    self._write_r(lane, d_reg, out0)
                    self._write_r(lane, d_reg + 1, out1)
                else:
                    row_a = mat_a[t]
                    n0 = step * 4
                    d0 = hmma_v100_dot4_f16(row_a, mat_b_t[n0], c0 & 0xFFFF)
                    d1 = hmma_v100_dot4_f16(row_a, mat_b_t[n0 + 1], c0 >> 16)
                    d2 = hmma_v100_dot4_f16(row_a, mat_b_t[n0 + 2], c1 & 0xFFFF)
                    d3 = hmma_v100_dot4_f16(row_a, mat_b_t[n0 + 3], c1 >> 16)
                    self._write_r(lane, d_reg, d0 | (d1 << 16))
                    self._write_r(lane, d_reg + 1, d2 | (d3 << 16))
        stats.hmma_steps += 1

    # --- Convergence & Single Warp Step ---

    def _try_release_bsync(self, warp: _Warp) -> bool:
        released = False
        for b in range(16):
            mask = warp.bar_mask[b]
            if mask == 0:
                continue
            ready = True
            has_waiter = False
            for i in range(LANES):
                if not ((mask >> i) & 1):
                    continue
                st = warp.lanes[i].state
                if st == ST_WAIT_BSYNC and warp.lanes[i].wait_bar == b:
                    has_waiter = True
                elif st in (ST_EXIT, ST_ABSENT):
                    continue
                else:
                    ready = False
                    break
            if ready and has_waiter:
                for i in range(LANES):
                    if ((mask >> i) & 1) and warp.lanes[i].state == ST_WAIT_BSYNC and warp.lanes[i].wait_bar == b:
                        warp.lanes[i].state = ST_RUN
                        warp.lanes[i].wait_bar = -1
                        warp.lanes[i].pc += 16
                warp.bar_mask[b] = 0
                warp.bar_target[b] = -1
                released = True
        return released

    def _try_release_warpsync(self, warp: _Warp) -> bool:
        waiters_by_key: Dict[Tuple[int, int], List[_Lane]] = {}
        for l in warp.lanes:
            if l.state == ST_WAIT_WARPSYNC:
                waiters_by_key.setdefault((l.pc, l.wait_mask), []).append(l)
        released = False
        for (pc, req_mask), wl in waiters_by_key.items():
            arrived_mask = 0
            for l in wl:
                arrived_mask |= 1 << l.lane_id
            all_arrived = True
            for i in range(LANES):
                if not ((req_mask >> i) & 1):
                    continue
                st = warp.lanes[i].state
                if st == ST_ABSENT:
                    continue
                if st == ST_EXIT:
                    raise DeadlockError(
                        f"pc={pc:#x}: WARPSYNC mask={req_mask:#x} deadlock — lane {i} exited before reconvergence"
                    )
                if not ((arrived_mask >> i) & 1):
                    all_arrived = False
                    break
            if all_arrived:
                for l in wl:
                    l.state = ST_RUN
                    l.wait_mask = 0
                    l.pc += 16
                released = True
        return released

    @staticmethod
    def _reg_span(reg: int, count: int) -> set[int]:
        if reg == REG_RZ:
            return set()
        return {reg + k for k in range(count) if reg + k < REG_RZ}

    @classmethod
    def _instr_gpr_rw(cls, ins: DecodedInstr) -> Tuple[set[int], set[int]]:
        """Return (read_gprs, write_gprs) for dynamic scoreboard hazard tracking."""
        reads: set[int] = set()
        writes: set[int] = set()
        op = ins.op
        if op in ("NOP", "EXIT", "BRA", "BSSY", "BSYNC", "BAR.SYNC", "MEMBAR", "ERRBAR", "CCTL"):
            return reads, writes
        if op == "LDG":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            writes |= cls._reg_span(ins.dst, max(1, sz // 4))
            return reads, writes
        if op == "STG":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            reads |= cls._reg_span(ins.srcs[1].reg, max(1, sz // 4))
            return reads, writes
        if op in ("LDS", "LDC"):
            sz = MEM_SIZE_BYTES[ins.imm_a]
            reads |= cls._reg_span(ins.srcs[0].reg, 1)
            writes |= cls._reg_span(ins.dst, max(1, sz // 4))
            return reads, writes
        if op == "STS":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            reads |= cls._reg_span(ins.srcs[0].reg, 1)
            reads |= cls._reg_span(ins.srcs[1].reg, max(1, sz // 4))
            return reads, writes
        if op == "ATOMG":
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            reads |= cls._reg_span(ins.srcs[1].reg, 1)
            writes |= cls._reg_span(ins.dst, 1)
            return reads, writes
        if op == "HMMA.884":
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            reads |= cls._reg_span(ins.srcs[1].reg, 2)
            reads |= cls._reg_span(ins.srcs[2].reg, 2)
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op == "IMAD.WIDE":
            if ins.srcs[0].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[0].reg, 1)
            if ins.srcs[1].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[1].reg, 1)
            if ins.srcs[2].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[2].reg, 2)
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op == "CS2R":
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op in ("DMUL", "DADD", "DFMA"):
            for s in ins.srcs:
                if s.kind == K_REG:
                    reads |= cls._reg_span(s.reg, 2)
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op == "FRND.F64":
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op == "F2F.F32.F64":
            reads |= cls._reg_span(ins.srcs[0].reg, 2)
            writes |= cls._reg_span(ins.dst, 1)
            return reads, writes
        if op == "I2F.F64":
            reads |= cls._reg_span(ins.srcs[0].reg, 1)
            writes |= cls._reg_span(ins.dst, 2)
            return reads, writes
        if op == "LEA":
            if ins.srcs[0].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[0].reg, 1)
            if ins.srcs[1].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[1].reg, 1)
            dst_hi = bool(ins.imm_b & 1)
            sx32 = bool(ins.imm_b & 4)
            if dst_hi and not sx32 and ins.srcs[2].kind == K_REG:
                reads |= cls._reg_span(ins.srcs[2].reg, 1)
            writes |= cls._reg_span(ins.dst, 1)
            return reads, writes
        for s in ins.srcs:
            if s.kind == K_REG:
                reads |= cls._reg_span(s.reg, 1)
        if op not in ("ISETP", "FSETP", "R2P", "BMOV_R2B", "WARPSYNC"):
            writes |= cls._reg_span(ins.dst, 1)
        return reads, writes

    def _update_scoreboard(
        self, warp: _Warp, ins: DecodedInstr, has_active: bool, ctx: str
    ) -> None:
        if not self.check_scoreboard:
            return
        if ins.ctrl.wr == 6 or ins.ctrl.rd == 6:
            raise ScoreboardHazardError(
                f"{ctx}: reserved scoreboard barrier 6 is illegal on Volta SM70"
            )
        for b in range(6):
            if (ins.ctrl.wait >> b) & 1:
                warp.pending_wr[b].clear()
                warp.pending_rd[b].clear()
        if not has_active:
            return
        reads, writes = self._instr_gpr_rw(ins)
        for b in range(6):
            raw = reads & warp.pending_wr[b]
            if raw:
                raise ScoreboardHazardError(
                    f"{ctx}: RAW scoreboard hazard on R{sorted(raw)} (missing wait for wr bar {b})"
                )
            waw = writes & warp.pending_wr[b]
            if waw:
                raise ScoreboardHazardError(
                    f"{ctx}: WAW scoreboard hazard on R{sorted(waw)} (missing wait for wr bar {b})"
                )
            war = writes & warp.pending_rd[b]
            if war:
                raise ScoreboardHazardError(
                    f"{ctx}: WAR scoreboard hazard on R{sorted(war)} (missing wait for rd bar {b})"
                )
        if ins.ctrl.wr < 6:
            warp.pending_wr[ins.ctrl.wr].update(writes)
        if ins.ctrl.rd < 6:
            if ins.op == "HMMA.884" and ins.srcs[2].reg == ins.dst:
                # In-place HMMA accumulator forwarding is in-order on the Tensor Core pipe;
                # read barrier guards the A/B matrix fragment inputs against cross-pipe LDS WAR.
                rd_regs = self._reg_span(ins.srcs[0].reg, 2) | self._reg_span(ins.srcs[1].reg, 2)
            else:
                rd_regs = reads
            warp.pending_rd[ins.ctrl.rd].update(rd_regs)

    def _step_warp(self, warp: _Warp, smem: SharedMemory, stats: EmuStats) -> bool:
        if self._can_use_c(smem):
            return self._step_warp_c(warp, smem, stats)
        run_lanes = [l for l in warp.lanes if l.state == ST_RUN]
        if not run_lanes:
            if self._try_release_bsync(warp):
                return True
            if self._try_release_warpsync(warp):
                return True
            for l in warp.lanes:
                if l.state == ST_WAIT_BSYNC:
                    raise DeadlockError(
                        f"pc={l.pc:#x}: lane {l.lane_id} deadlocked at BSYNC B{l.wait_bar} "
                        f"(armed mask={warp.bar_mask[l.wait_bar]:#x})"
                    )
                if l.state == ST_WAIT_WARPSYNC:
                    raise DeadlockError(
                        f"pc={l.pc:#x}: lane {l.lane_id} deadlocked at WARPSYNC mask={l.wait_mask:#x}"
                    )
            return False

        min_pc = min(l.pc for l in run_lanes)
        if min_pc not in self.pc_to_idx:
            raise DeadlockError(
                f"warp {warp.warp_id} fell off end of program at pc={min_pc:#x} without EXIT"
            )
        ins = self.prog[self.pc_to_idx[min_pc]]
        group = [l for l in run_lanes if l.pc == min_pc]
        ctx = f"pc={ins.pc:#x} {ins.op}"

        active: List[_Lane] = []
        skipped: List[_Lane] = []
        for l in group:
            if ins.guard == PRED_PT and not ins.guard_inv:
                active.append(l)
            else:
                if self._read_p(l, ins.guard, ins.guard_inv, ctx):
                    active.append(l)
                else:
                    skipped.append(l)

        for l in skipped:
            l.pc += 16

        stats.warp_steps += 1
        stats.instructions_executed += 1
        warp.clock += max(1, ins.ctrl.stall)
        self._update_scoreboard(warp, ins, bool(active), ctx)

        if not active:
            return True

        op = ins.op
        if op == "BSSY":
            b = ins.imm_a
            active_mask = 0
            for l in active:
                if self._read_p(l, ins.psrc, ins.psrc_inv, ctx):
                    active_mask |= 1 << l.lane_id
            if active_mask:
                if warp.bar_mask[b] != 0 or warp.bar_poison[b]:
                    raise DeadlockError(
                        f"{ctx}: BSSY on uncleared or poisoned barrier B{b} (mask={warp.bar_mask[b]:#x})"
                    )
                warp.bar_mask[b] = active_mask
                warp.bar_target[b] = ins.target
            for l in active:
                l.pc += 16
            return True

        if op == "BSYNC":
            b = ins.imm_a
            for l in active:
                if not self._read_p(l, ins.psrc, ins.psrc_inv, ctx):
                    l.pc += 16
                    continue
                if not ((warp.bar_mask[b] >> l.lane_id) & 1):
                    raise DeadlockError(
                        f"{ctx}: lane {l.lane_id} reached BSYNC B{b} without being armed by BSSY"
                    )
                if warp.bar_target[b] != -1 and warp.bar_target[b] != ins.pc:
                    raise DeadlockError(
                        f"{ctx}: DIVERGENT_REC_PC on B{b} (armed target={warp.bar_target[b]:#x}, got pc={ins.pc:#x})"
                    )
                l.state = ST_WAIT_BSYNC
                l.wait_bar = b
            self._try_release_bsync(warp)
            return True

        if op == "BMOV_B2R":
            b = ins.imm_a
            clear = bool(ins.imm_b)
            if clear:
                for l_all in warp.lanes:
                    if l_all.state == ST_WAIT_BSYNC and l_all.wait_bar == b:
                        raise DeadlockError(
                            f"{ctx}: BMOV.32.CLEAR B{b} while lane {l_all.lane_id} is parked at BSYNC"
                        )
            val = warp.bar_mask[b]
            for l in active:
                self._write_r(l, ins.dst, val)
                l.pc += 16
            if clear:
                warp.bar_mask[b] = 0
                warp.bar_target[b] = -1
                warp.bar_poison[b] = False
            return True

        if op == "BMOV_R2B":
            b = ins.imm_a
            clear = bool(ins.imm_b)
            val = self._read_r(active[0], ins.srcs[0].reg, ctx)
            warp.bar_mask[b] = val & 0xFFFFFFFF
            if clear:
                warp.bar_poison[b] = False
            for l in active:
                l.pc += 16
            return True

        if op == "WARPSYNC":
            for l in active:
                if not self._read_p(l, ins.psrc, ins.psrc_inv, ctx):
                    l.pc += 16
                    continue
                mask = ins.imm_a if ins.imm_b else self._read_r(l, ins.srcs[0].reg, ctx)
                if not ((mask >> l.lane_id) & 1):
                    raise DeadlockError(
                        f"{ctx}: lane {l.lane_id} executed WARPSYNC with mask={mask:#x} excluding itself"
                    )
                l.state = ST_WAIT_WARPSYNC
                l.wait_mask = mask
            self._try_release_warpsync(warp)
            return True

        if op == "BAR.SYNC":
            bar_id = ins.imm_a
            for l in active:
                l.state = ST_WAIT_BAR
                l.wait_bar = bar_id
            return True

        if op == "HMMA.884":
            self._exec_hmma_884(warp, active, ins, stats)
            for l in active:
                l.pc += 16
            return True

        if op == "SHFL":
            src_reg = ins.srcs[0].reg
            snap: Dict[int, int] = {}
            for l in active:
                snap[l.lane_id] = self._read_r(l, src_reg, ctx)
            mode = ins.imm_a
            c_val = ins.imm_c
            clamp = c_val & 0x1F
            seg_mask = (c_val >> 8) & 0x1F
            for l in active:
                b_val = ins.imm_b if ins.offset else (self._read_r(l, ins.srcs[1].reg, ctx) & 0x1F)
                lid = l.lane_id
                min_lane = lid & seg_mask
                max_lane = min_lane | (clamp & (~seg_mask & 0x1F))
                if mode == 0:  # IDX
                    src_lane = min_lane | (b_val & (~seg_mask & 0x1F))
                    in_bounds = src_lane <= max_lane
                elif mode == 1:  # UP
                    src_lane = lid - b_val
                    in_bounds = src_lane >= max_lane
                elif mode == 2:  # DOWN
                    src_lane = lid + b_val
                    in_bounds = src_lane <= max_lane
                else:  # BFLY
                    src_lane = lid ^ b_val
                    in_bounds = src_lane <= max_lane
                if in_bounds and 0 <= src_lane < LANES:
                    if src_lane not in snap:
                        raise DeadlockError(
                            f"{ctx}: lane {lid} SHFL read from non-participating lane {src_lane} "
                            f"(state={warp.lanes[src_lane].state})"
                        )
                    self._write_r(l, ins.dst, snap[src_lane])
                    self._write_p(l, ins.pdst, True)
                else:
                    self._write_r(l, ins.dst, snap[lid])
                    self._write_p(l, ins.pdst, False)
                l.pc += 16
            return True

        if op == "VOTE":
            mode = ins.imm_a
            ballot = 0
            all_t = True
            any_t = False
            first_v: Optional[bool] = None
            eq_t = True
            for l in active:
                v = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
                if v:
                    ballot |= 1 << l.lane_id
                    any_t = True
                else:
                    all_t = False
                if first_v is None:
                    first_v = v
                elif v != first_v:
                    eq_t = False
            pred_out = all_t if mode == 0 else (any_t if mode == 1 else eq_t)
            for l in active:
                self._write_r(l, ins.dst, ballot)
                self._write_p(l, ins.pdst, pred_out)
                l.pc += 16
            return True

        if op == "LDS":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            if sz == 8:
                self._check_align(ins.dst, 2, ctx)
            elif sz == 16:
                self._check_align(ins.dst, 4, ctx)
            lane_addrs: List[Tuple[int, int]] = []
            for l in active:
                base = self._read_r(l, ins.srcs[0].reg, ctx)
                addr = _u32(base + ins.offset)
                lane_addrs.append((l.lane_id, addr))
                raw = smem.read_bytes(addr, sz, ctx)
                self._store_loaded_bytes(l, ins.dst, ins.imm_a, raw, ctx)
                l.pc += 16
            smem.record_warp_access(lane_addrs, sz)
            return True

        if op == "STS":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            data_reg = ins.srcs[1].reg
            if sz == 8:
                self._check_align(data_reg, 2, ctx)
            elif sz == 16:
                self._check_align(data_reg, 4, ctx)
            lane_addrs = []
            for l in active:
                base = self._read_r(l, ins.srcs[0].reg, ctx)
                addr = _u32(base + ins.offset)
                lane_addrs.append((l.lane_id, addr))
                payload = self._gather_store_bytes(l, data_reg, ins.imm_a, ctx)
                smem.write_bytes(addr, payload, ctx)
                l.pc += 16
            smem.record_warp_access(lane_addrs, sz)
            return True

        for l in active:
            self._exec_lane_instr(warp, l, ins, stats, ctx)
        return True

    def _store_loaded_bytes(
        self, lane: _Lane, dst: int, size_code: int, raw: bytes, ctx: str
    ) -> None:
        if dst == REG_RZ:
            return
        if size_code == 0:
            self._write_r(lane, dst, raw[0])
        elif size_code == 1:
            v = raw[0]
            self._write_r(lane, dst, _u32(v - 256 if v >= 128 else v))
        elif size_code == 2:
            self._write_r(lane, dst, struct.unpack("<H", raw)[0])
        elif size_code == 3:
            self._write_r(lane, dst, _u32(struct.unpack("<h", raw)[0]))
        elif size_code == 4:
            self._write_r(lane, dst, struct.unpack("<I", raw)[0])
        elif size_code == 5:
            self._check_align(dst, 2, ctx)
            w0, w1 = struct.unpack("<II", raw)
            self._write_r(lane, dst, w0)
            self._write_r(lane, dst + 1, w1)
        elif size_code == 6:
            self._check_align(dst, 4, ctx)
            w0, w1, w2, w3 = struct.unpack("<IIII", raw)
            self._write_r(lane, dst, w0)
            self._write_r(lane, dst + 1, w1)
            self._write_r(lane, dst + 2, w2)
            self._write_r(lane, dst + 3, w3)

    def _gather_store_bytes(
        self, lane: _Lane, data_reg: int, size_code: int, ctx: str
    ) -> bytes:
        if size_code in (0, 1):
            return bytes((self._read_r(lane, data_reg, ctx) & 0xFF,))
        if size_code in (2, 3):
            return struct.pack("<H", self._read_r(lane, data_reg, ctx) & 0xFFFF)
        if size_code == 4:
            return struct.pack("<I", self._read_r(lane, data_reg, ctx))
        if size_code == 5:
            self._check_align(data_reg, 2, ctx)
            if data_reg == REG_RZ:
                return b"\x00" * 8
            return struct.pack(
                "<II",
                self._read_r(lane, data_reg, ctx),
                self._read_r(lane, data_reg + 1, ctx),
            )
        if size_code == 6:
            self._check_align(data_reg, 4, ctx)
            if data_reg == REG_RZ:
                return b"\x00" * 16
            return struct.pack(
                "<IIII",
                self._read_r(lane, data_reg, ctx),
                self._read_r(lane, data_reg + 1, ctx),
                self._read_r(lane, data_reg + 2, ctx),
                self._read_r(lane, data_reg + 3, ctx),
            )
        raise DecodeError(f"{ctx}: invalid store size code {size_code}")

    def _exec_lane_instr(
        self, warp: _Warp, l: _Lane, ins: DecodedInstr, stats: EmuStats, ctx: str
    ) -> None:
        op = ins.op

        if op in ("NOP", "MEMBAR", "ERRBAR", "CCTL"):
            l.pc += 16
            return

        if op == "EXIT":
            if self._read_p(l, ins.psrc, ins.psrc_inv, ctx):
                l.state = ST_EXIT
            else:
                l.pc += 16
            return

        if op == "BRA":
            if self._read_p(l, ins.psrc, ins.psrc_inv, ctx):
                l.pc = ins.target
            else:
                l.pc += 16
            return

        if op == "S2R":
            sr = ins.imm_a
            if sr == SR_LANEID:
                val = l.lane_id
            elif sr == SR_TID_X:
                val = l.tid[0]
            elif sr == SR_TID_Y:
                val = l.tid[1]
            elif sr == SR_TID_Z:
                val = l.tid[2]
            elif sr == SR_CTAID_X:
                val = warp.ctaid[0]
            elif sr == SR_CTAID_Y:
                val = warp.ctaid[1]
            elif sr == SR_CTAID_Z:
                val = warp.ctaid[2]
            elif sr == SR_CLOCKLO:
                val = warp.clock & 0xFFFFFFFF
            elif sr == SR_CLOCKHI:
                val = (warp.clock >> 32) & 0xFFFFFFFF
            elif sr == SR_GLOBALTIMERLO:
                val = (warp.clock * 10) & 0xFFFFFFFF
            elif sr == SR_GLOBALTIMERHI:
                val = ((warp.clock * 10) >> 32) & 0xFFFFFFFF
            elif sr == SR_SRZ:
                val = 0
            else:
                raise DecodeError(f"{ctx}: unsupported S2R special register {sr:#x}")
            self._write_r(l, ins.dst, val)
            l.pc += 16
            return

        if op == "CS2R":
            sr = ins.imm_a
            if sr == SR_SRZ:
                lo, hi = 0, 0
            elif sr == SR_GLOBALTIMERLO:
                t = warp.clock * 10
                lo, hi = t & 0xFFFFFFFF, (t >> 32) & 0xFFFFFFFF
            elif sr == SR_CLOCKLO:
                lo, hi = warp.clock & 0xFFFFFFFF, (warp.clock >> 32) & 0xFFFFFFFF
            else:
                raise DecodeError(f"{ctx}: unsupported CS2R special register {sr:#x}")
            self._write_r64(l, ins.dst, lo, hi, ctx)
            l.pc += 16
            return

        if op == "MOV":
            self._write_r(l, ins.dst, self._eval_u32(l, ins.srcs[0], ctx))
            l.pc += 16
            return

        if op == "IMAD":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            if ins.srcs[0].neg:
                a = _u32(-a)
            if ins.srcs[1].neg:
                b = _u32(-b)
            if ins.srcs[2].neg:
                c = _u32(-c)
            if ins.imm_a:
                prod = _s32(a) * _s32(b) + _s32(c)
            else:
                prod = a * b + c
            self._write_r(l, ins.dst, _u32(prod))
            if ins.pdst != PRED_PT:
                self._write_p(l, ins.pdst, bool((prod >> 32) & 1))
            l.pc += 16
            return

        if op == "IMAD.WIDE":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            s2 = ins.srcs[2]
            if s2.kind == K_REG:
                c64 = self._read_r64(l, s2.reg, ctx)
            elif s2.kind == K_CB:
                raw8 = self.cbuf.read_bytes(s2.reg, s2.imm, 8, ctx)
                c64 = struct.unpack("<Q", raw8)[0]
            else:
                raise DecodeError(f"{ctx}: unsupported IMAD.WIDE addend kind {s2.kind}")
            if ins.imm_a:
                c_val = c64 - (1 << 64) if (c64 & (1 << 63)) else c64
                res = _s32(a) * _s32(b) + c_val
            else:
                res = a * b + c64
            self._write_r64(l, ins.dst, res & 0xFFFFFFFF, (res >> 32) & 0xFFFFFFFF, ctx)
            if ins.pdst != PRED_PT:
                self._write_p(l, ins.pdst, bool((res >> 64) & 1))
            l.pc += 16
            return

        if op == "IMAD.HI":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            if ins.imm_a:
                hi32 = (_s32(a) * _s32(b)) >> 32
                res = hi32 + _s32(c)
            else:
                hi32 = (a * b) >> 32
                res = hi32 + c
            self._write_r(l, ins.dst, _u32(res))
            if ins.pdst != PRED_PT:
                self._write_p(l, ins.pdst, bool((res >> 32) & 1))
            l.pc += 16
            return

        if op == "IADD3":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            ext_x = bool(ins.imm_a)
            if ext_x:
                if ins.srcs[0].neg:
                    a = (~a) & 0xFFFFFFFF
                if ins.srcs[1].neg:
                    b = (~b) & 0xFFFFFFFF
                if ins.srcs[2].neg:
                    c = (~c) & 0xFFFFFFFF
                p1 = 1 if self._read_p(l, ins.psrc, ins.psrc_inv, ctx) else 0
                p2 = 1 if self._read_p(l, ins.psrc2, ins.psrc2_inv, ctx) else 0
                total = a + b + c + p1 + p2
            else:
                # Hardware two's-complement negation preserves +1 carry-out even when operand == 0.
                cin = 0
                if ins.srcs[0].neg:
                    a = (~a) & 0xFFFFFFFF
                    cin += 1
                if ins.srcs[1].neg:
                    b = (~b) & 0xFFFFFFFF
                    cin += 1
                if ins.srcs[2].neg:
                    c = (~c) & 0xFFFFFFFF
                    cin += 1
                total = a + b + c + cin
            self._write_r(l, ins.dst, _u32(total))
            if ins.pdst != PRED_PT:
                self._write_p(l, ins.pdst, total >= 0x100000000)
            if ins.pdst2 != PRED_PT:
                self._write_p(l, ins.pdst2, total >= 0x200000000)
            l.pc += 16
            return

        if op == "LEA":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            shift = ins.imm_a
            dst_hi = bool(ins.imm_b & 1)
            ext_x = bool(ins.imm_b & 2)
            sx32 = bool(ins.imm_b & 4)
            carry = 1 if (ext_x and self._read_p(l, ins.psrc, ins.psrc_inv, ctx)) else 0
            if not dst_hi:
                shifted = (a << shift) & 0xFFFFFFFF
                if ins.srcs[0].neg:
                    shifted = (~shifted & 0xFFFFFFFF) + (0 if ext_x else 1)
                total = shifted + b + carry
                self._write_r(l, ins.dst, _u32(total))
                if ins.pdst != PRED_PT:
                    self._write_p(l, ins.pdst, total >= 0x100000000)
            else:
                if sx32:
                    a_hi = 0xFFFFFFFF if (a & 0x80000000) else 0
                else:
                    a_hi = self._eval_u32(l, ins.srcs[2], ctx)
                val64 = ((a_hi << 32) | a) & 0xFFFFFFFFFFFFFFFF
                if ins.srcs[0].neg:
                    val64 = (~val64 if ext_x else (-val64)) & 0xFFFFFFFFFFFFFFFF
                hi_shifted = ((val64 << shift) >> 32) & 0xFFFFFFFF
                total = hi_shifted + b + carry
                self._write_r(l, ins.dst, _u32(total))
                if ins.pdst != PRED_PT:
                    self._write_p(l, ins.pdst, total >= 0x100000000)
            l.pc += 16
            return

        if op == "LOP3":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            lut = ins.imm_a
            res = 0
            for idx_bit in range(8):
                if (lut >> idx_bit) & 1:
                    ta = a if (idx_bit & 4) else (~a & 0xFFFFFFFF)
                    tb = b if (idx_bit & 2) else (~b & 0xFFFFFFFF)
                    tc = c if (idx_bit & 1) else (~c & 0xFFFFFFFF)
                    res |= ta & tb & tc
            self._write_r(l, ins.dst, res & 0xFFFFFFFF)
            l.pc += 16
            return

        if op == "SHF":
            lo_v = self._eval_u32(l, ins.srcs[0], ctx)
            sh_raw = self._eval_u32(l, ins.srcs[1], ctx)
            hi_v = self._eval_u32(l, ins.srcs[2], ctx)
            dtype = ins.imm_a
            wrap = bool(ins.imm_b & 1)
            right = bool(ins.imm_b & 2)
            hi_sel = bool(ins.imm_b & 4)
            is_64 = dtype in (0, 1)
            is_signed = dtype in (0, 2)
            max_sh = 64 if is_64 else 32
            sh = (sh_raw & (max_sh - 1)) if wrap else min(sh_raw, max_sh)
            val64 = (hi_v << 32) | lo_v
            if right:
                tot_sh = sh + (32 if hi_sel else 0)
                if is_signed and (val64 & (1 << 63)):
                    sval64 = val64 - (1 << 64)
                    out = (sval64 >> tot_sh) & 0xFFFFFFFF
                else:
                    out = (val64 >> tot_sh) & 0xFFFFFFFF
            else:
                shifted = val64 << sh
                out = ((shifted >> 32) if hi_sel else shifted) & 0xFFFFFFFF
            self._write_r(l, ins.dst, out)
            l.pc += 16
            return

        if op == "PRMT":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            sel_word = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            if ins.imm_a != 0:
                raise DecodeError(f"{ctx}: unsupported PRMT mode {ins.imm_a}")
            table = [
                (a >> 0) & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF, (a >> 24) & 0xFF,
                (c >> 0) & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF, (c >> 24) & 0xFF,
            ]
            out = 0
            for k in range(4):
                nib = (sel_word >> (4 * k)) & 0xF
                bv = table[nib & 7]
                if nib & 8:
                    bv = 0xFF if (bv & 0x80) else 0x00
                out |= bv << (8 * k)
            self._write_r(l, ins.dst, out)
            l.pc += 16
            return

        if op == "IDP4A":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            c = self._eval_u32(l, ins.srcs[2], ctx)
            a_sig = bool(ins.imm_a)
            b_sig = bool(ins.imm_b)
            acc = _s32(c) if (a_sig or b_sig) else c
            for i in range(4):
                ba = (a >> (8 * i)) & 0xFF
                bb = (b >> (8 * i)) & 0xFF
                if a_sig and ba >= 128:
                    ba -= 256
                if b_sig and bb >= 128:
                    bb -= 256
                acc += ba * bb
            self._write_r(l, ins.dst, _u32(acc))
            l.pc += 16
            return

        if op == "POPC":
            val = self._read_r(l, ins.srcs[0].reg, ctx)
            if ins.srcs[0].neg:
                val = (~val) & 0xFFFFFFFF
            self._write_r(l, ins.dst, val.bit_count())
            l.pc += 16
            return

        if op == "P2R":
            ra = self._read_r(l, ins.srcs[0].reg, ctx)
            mask = ins.imm_a & 0xFF
            byte_shift = 8 * ins.imm_b
            pr_bits = 0
            for pidx in range(7):
                if (mask >> pidx) & 1:
                    if self._read_p(l, pidx, False, ctx):
                        pr_bits |= 1 << pidx
            res = (ra & ~(mask << byte_shift)) | ((pr_bits & mask) << byte_shift)
            self._write_r(l, ins.dst, res & 0xFFFFFFFF)
            l.pc += 16
            return

        if op == "R2P":
            ra = self._read_r(l, ins.srcs[0].reg, ctx)
            mask = ins.imm_a & 0xFF
            byte_shift = 8 * ins.imm_b
            bits_in = (ra >> byte_shift) & 0xFF
            for pidx in range(7):
                if (mask >> pidx) & 1:
                    self._write_p(l, pidx, bool((bits_in >> pidx) & 1))
            l.pc += 16
            return

        if op == "ISETP":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            if ins.imm_c:
                a, b = _s32(a), _s32(b)
            cmp_c = ins.imm_a
            if cmp_c == 1:
                r = a < b
            elif cmp_c == 2:
                r = a == b
            elif cmp_c == 3:
                r = a <= b
            elif cmp_c == 4:
                r = a > b
            elif cmp_c == 5:
                r = a != b
            elif cmp_c == 6:
                r = a >= b
            else:
                raise DecodeError(f"{ctx}: invalid ISETP cmp {cmp_c}")
            pin = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
            bop = ins.imm_b
            if bop == 0:
                o1, o2 = (r and pin), ((not r) and pin)
            elif bop == 1:
                o1, o2 = (r or pin), ((not r) or pin)
            elif bop == 2:
                o1, o2 = (r != pin), ((not r) != pin)
            else:
                raise DecodeError(f"{ctx}: invalid ISETP bop {bop}")
            self._write_p(l, ins.pdst, o1)
            self._write_p(l, ins.pdst2, o2)
            l.pc += 16
            return

        if op == "FSETP":
            a = self._eval_f32(l, ins.srcs[0], ctx)
            b = self._eval_f32(l, ins.srcs[1], ctx)
            nan = math.isnan(a) or math.isnan(b)
            cmp_c = ins.imm_a
            unordered = bool(cmp_c & 8)
            base_c = cmp_c & 7
            if nan:
                r = unordered
            elif base_c == 1:
                r = a < b
            elif base_c == 2:
                r = a == b
            elif base_c == 3:
                r = a <= b
            elif base_c == 4:
                r = a > b
            elif base_c == 5:
                r = a != b
            elif base_c == 6:
                r = a >= b
            elif base_c == 7:
                r = True
            else:
                r = False
            pin = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
            bop = ins.imm_b
            if bop == 0:
                o1, o2 = (r and pin), ((not r) and pin)
            elif bop == 1:
                o1, o2 = (r or pin), ((not r) or pin)
            elif bop == 2:
                o1, o2 = (r != pin), ((not r) != pin)
            else:
                raise DecodeError(f"{ctx}: invalid FSETP bop {bop}")
            self._write_p(l, ins.pdst, o1)
            self._write_p(l, ins.pdst2, o2)
            l.pc += 16
            return

        if op == "SEL":
            a = self._eval_u32(l, ins.srcs[0], ctx)
            b = self._eval_u32(l, ins.srcs[1], ctx)
            p = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
            self._write_r(l, ins.dst, a if p else b)
            l.pc += 16
            return

        if op == "FSEL":
            a = self._eval_f32(l, ins.srcs[0], ctx)
            b = self._eval_f32(l, ins.srcs[1], ctx)
            p = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
            self._write_r(l, ins.dst, f32_to_u32(a if p else b))
            l.pc += 16
            return

        if op == "FMNMX":
            a = self._eval_f32(l, ins.srcs[0], ctx)
            b = self._eval_f32(l, ins.srcs[1], ctx)
            want_min = self._read_p(l, ins.psrc, ins.psrc_inv, ctx)
            if math.isnan(a) and math.isnan(b):
                out = float("nan")
            elif math.isnan(a):
                out = b
            elif math.isnan(b):
                out = a
            elif want_min:
                out = a if (a < b or (a == b and math.copysign(1.0, a) < 0)) else b
            else:
                out = a if (a > b or (a == b and math.copysign(1.0, a) > 0)) else b
            self._write_r(l, ins.dst, f32_to_u32(out))
            l.pc += 16
            return

        if op == "FADD":
            a = self._eval_f32(l, ins.srcs[0], ctx)
            b = self._eval_f32(l, ins.srcs[1], ctx)
            out_u = _f32_add_rnd(a, b, ins.imm_b)
            if ins.imm_a:  # .SAT
                fv = u32_to_f32(out_u)
                out_u = f32_to_u32(0.0 if (math.isnan(fv) or fv < 0.0) else (1.0 if fv > 1.0 else fv))
            self._write_r(l, ins.dst, out_u)
            l.pc += 16
            return

        if op == "FMUL":
            a = self._eval_f32(l, ins.srcs[0], ctx)
            b = self._eval_f32(l, ins.srcs[1], ctx)
            out_u = _f64_to_f32_rnd(a * b, ins.imm_b)
            if ins.imm_a:  # .SAT
                fv = u32_to_f32(out_u)
                out_u = f32_to_u32(0.0 if (math.isnan(fv) or fv < 0.0) else (1.0 if fv > 1.0 else fv))
            self._write_r(l, ins.dst, out_u)
            l.pc += 16
            return

        if op == "FFMA":
            a_u = self._eval_f32_bits(l, ins.srcs[0], ctx)
            b_u = self._eval_f32_bits(l, ins.srcs[1], ctx)
            c_u = self._eval_f32_bits(l, ins.srcs[2], ctx)
            out_u = _f32_fma_u32(a_u, b_u, c_u)
            if ins.imm_a:  # .SAT -> clamp to [+0.0, +1.0], NaN & -0.0 -> +0.0
                if ((out_u & 0x7FFFFFFF) > 0x7F800000) or (out_u & 0x80000000):
                    out_u = 0
                elif out_u > 0x3F800000:
                    out_u = 0x3F800000
            self._write_r(l, ins.dst, out_u)
            l.pc += 16
            return

        if op == "MUFU":
            x_u = self._eval_f32_bits(l, ins.srcs[0], ctx)
            subop = ins.imm_a
            try:
                out_u = mufu_v100_f32(subop, x_u)
            except ValueError:
                raise DecodeError(f"{ctx}: unsupported MUFU subop {subop}")
            self._write_r(l, ins.dst, out_u)
            l.pc += 16
            return

        if op in ("HADD2.F32", "HADD2", "HMUL2", "HFMA2"):
            a_u = self._eval_u32(l, ins.srcs[0], ctx)
            b_u = self._eval_u32(l, ins.srcs[1], ctx)
            sat = bool(ins.imm_c & 1)
            if op == "HFMA2":
                def _unpack_h2_u16(u: int, swiz: int, opnd: Operand) -> Tuple[int, int]:
                    h0, h1 = u & 0xFFFF, (u >> 16) & 0xFFFF
                    if swiz == 2:  # .H0_H0
                        x0, x1 = h0, h0
                    elif swiz == 3:  # .H1_H1
                        x0, x1 = h1, h1
                    else:  # 0 = .F16x2 packed
                        x0, x1 = h0, h1
                    if opnd.abs:
                        x0 &= 0x7FFF
                        x1 &= 0x7FFF
                    if opnd.neg:
                        x0 ^= 0x8000
                        x1 ^= 0x8000
                    return x0, x1

                a0_u, a1_u = _unpack_h2_u16(a_u, ins.imm_a, ins.srcs[0])
                b0_u, b1_u = _unpack_h2_u16(b_u, ins.imm_b, ins.srcs[1])
                c_u = self._eval_u32(l, ins.srcs[2], ctx)
                c0_u, c1_u = _unpack_h2_u16(c_u, (ins.imm_c >> 1) & 3, ins.srcs[2])
                r0 = _f16_fma_u16(a0_u, b0_u, c0_u)
                r1 = _f16_fma_u16(a1_u, b1_u, c1_u)
                if sat:  # .SAT -> clamp to [+0.0, +1.0], NaN & -0.0 -> +0.0
                    if ((r0 & 0x7FFF) > 0x7C00) or (r0 & 0x8000):
                        r0 = 0
                    elif r0 > 0x3C00:
                        r0 = 0x3C00
                    if ((r1 & 0x7FFF) > 0x7C00) or (r1 & 0x8000):
                        r1 = 0
                    elif r1 > 0x3C00:
                        r1 = 0x3C00
                self._write_r(l, ins.dst, r0 | (r1 << 16))
                l.pc += 16
                return

            def _unpack_h2(u: int, swiz: int, opnd: Operand) -> Tuple[float, float]:
                h0, h1 = u16_to_f32(u & 0xFFFF), u16_to_f32(u >> 16)
                if swiz == 2:  # .H0_H0
                    x0, x1 = h0, h0
                elif swiz == 3:  # .H1_H1
                    x0, x1 = h1, h1
                else:  # 0 = .F16x2 packed
                    x0, x1 = h0, h1
                return _apply_f32_mod(x0, opnd.neg, opnd.abs), _apply_f32_mod(x1, opnd.neg, opnd.abs)

            a0, a1 = _unpack_h2(a_u, ins.imm_a, ins.srcs[0])
            b0, b1 = _unpack_h2(b_u, ins.imm_b, ins.srcs[1])
            if op == "HADD2.F32":
                fv = a0 + b0
                if sat:  # .SAT
                    fv = 0.0 if (math.isnan(fv) or fv <= 0.0) else (1.0 if fv > 1.0 else fv)
                self._write_r(l, ins.dst, f32_to_u32(fv))
                l.pc += 16
                return
            if op == "HADD2":
                v0, v1 = a0 + b0, a1 + b1
            else:
                v0, v1 = a0 * b0, a1 * b1
            if sat:  # .SAT
                v0 = 0.0 if (math.isnan(v0) or v0 <= 0.0) else (1.0 if v0 > 1.0 else v0)
                v1 = 0.0 if (math.isnan(v1) or v1 <= 0.0) else (1.0 if v1 > 1.0 else v1)
            self._write_r(l, ins.dst, f32_to_u16(v0) | (f32_to_u16(v1) << 16))
            l.pc += 16
            return

        if op == "F2F.F16.F32":
            val = self._eval_f32(l, ins.srcs[0], ctx)
            if ins.imm_c:
                val = 0.0 if (math.isnan(val) or val < 0.0) else (1.0 if val > 1.0 else val)
            self._write_r(l, ins.dst, _f64_to_f16_rnd(val, ins.imm_a))
            l.pc += 16
            return

        if op == "F2F.F32.F16":
            raw_u = self._read_r(l, ins.srcs[0].reg, ctx)
            h16 = (raw_u >> 16) if ins.imm_b else (raw_u & 0xFFFF)
            val = _apply_f32_mod(u16_to_f32(h16), ins.srcs[0].neg, ins.srcs[0].abs)
            if ins.imm_c:
                val = 0.0 if (math.isnan(val) or val < 0.0) else (1.0 if val > 1.0 else val)
            self._write_r(l, ins.dst, f32_to_u32(val))
            l.pc += 16
            return

        if op == "F2F.F32.F32":
            val = self._eval_f32(l, ins.srcs[0], ctx)
            if ins.imm_c:
                val = 0.0 if (math.isnan(val) or val < 0.0) else (1.0 if val > 1.0 else val)
            self._write_r(l, ins.dst, f32_to_u32(val))
            l.pc += 16
            return

        if op == "F2F.F32.F64":
            v64 = self._read_r64(l, ins.srcs[0].reg, ctx)
            d = _apply_f64_mod(
                u64_to_f64(v64 & 0xFFFFFFFF, v64 >> 32), ins.srcs[0].neg, ins.srcs[0].abs
            )
            self._write_r(l, ins.dst, _f64_to_f32_rnd(d, ins.imm_a))
            l.pc += 16
            return

        if op == "F2I":
            x = self._eval_f32(l, ins.srcs[0], ctx)
            signed = bool(ins.imm_a)
            rnd = ins.imm_b
            if math.isnan(x):
                iv = 0
            elif math.isinf(x):
                if signed:
                    iv = 0x7FFFFFFF if x > 0 else -0x80000000
                else:
                    iv = 0xFFFFFFFF if x > 0 else 0
            else:
                if rnd == 0:
                    iv = _round_rn_even(x)
                elif rnd == 1:
                    iv = math.floor(x)
                elif rnd == 2:
                    iv = math.ceil(x)
                else:
                    iv = math.trunc(x)
                if signed:
                    iv = max(-0x80000000, min(0x7FFFFFFF, iv))
                else:
                    iv = max(0, min(0xFFFFFFFF, iv))
            self._write_r(l, ins.dst, _u32(iv))
            l.pc += 16
            return

        if op == "I2F.F32":
            raw = self._read_r(l, ins.srcs[0].reg, ctx)
            iv = _s32(raw) if ins.imm_a else raw
            self._write_r(l, ins.dst, _f64_to_f32_rnd(float(iv), ins.imm_b))
            l.pc += 16
            return

        if op == "I2F.F64":
            raw = self._read_r(l, ins.srcs[0].reg, ctx)
            iv = _s32(raw) if ins.imm_a else raw
            lo, hi = f64_to_u64_pair(float(iv))
            self._write_r64(l, ins.dst, lo, hi, ctx)
            l.pc += 16
            return

        if op == "FRND.F64":
            v64 = self._read_r64(l, ins.srcs[0].reg, ctx)
            d = _apply_f64_mod(
                u64_to_f64(v64 & 0xFFFFFFFF, v64 >> 32), ins.srcs[0].neg, ins.srcs[0].abs
            )
            if math.isnan(d) or math.isinf(d):
                res = d
            else:
                rnd = ins.imm_b
                if rnd == 0:
                    res = float(_round_rn_even(d))
                elif rnd == 1:
                    res = float(math.floor(d))
                elif rnd == 2:
                    res = float(math.ceil(d))
                else:
                    res = float(math.trunc(d))
                if res == 0.0:
                    res = math.copysign(0.0, d)
            lo, hi = f64_to_u64_pair(res)
            self._write_r64(l, ins.dst, lo, hi, ctx)
            l.pc += 16
            return

        if op in ("DMUL", "DADD", "DFMA"):
            va = self._read_r64(l, ins.srcs[0].reg, ctx)
            vb = self._read_r64(l, ins.srcs[1].reg, ctx)
            if op == "DFMA":
                vc = self._read_r64(l, ins.srcs[2].reg, ctx)
                if ins.srcs[0].abs:
                    va &= 0x7FFFFFFFFFFFFFFF
                if ins.srcs[0].neg:
                    va ^= 0x8000000000000000
                if ins.srcs[1].abs:
                    vb &= 0x7FFFFFFFFFFFFFFF
                if ins.srcs[1].neg:
                    vb ^= 0x8000000000000000
                if ins.srcs[2].abs:
                    vc &= 0x7FFFFFFFFFFFFFFF
                if ins.srcs[2].neg:
                    vc ^= 0x8000000000000000
                out_u64 = _f64_fma_u64(va, vb, vc)
                self._write_r64(l, ins.dst, out_u64 & 0xFFFFFFFF, (out_u64 >> 32) & 0xFFFFFFFF, ctx)
                l.pc += 16
                return
            a = _apply_f64_mod(
                u64_to_f64(va & 0xFFFFFFFF, va >> 32), ins.srcs[0].neg, ins.srcs[0].abs
            )
            b = _apply_f64_mod(
                u64_to_f64(vb & 0xFFFFFFFF, vb >> 32), ins.srcs[1].neg, ins.srcs[1].abs
            )
            out = (a * b) if op == "DMUL" else (a + b)
            lo, hi = f64_to_u64_pair(out)
            self._write_r64(l, ins.dst, lo, hi, ctx)
            l.pc += 16
            return

        if op == "LDG":
            if ins.imm_b and ins.imm_c != UR_URZ:
                raise InvalidAddrSpaceError(
                    f"{ctx}: SM8x .E load with non-URZ uniform register UR{ins.imm_c}"
                )
            sz = MEM_SIZE_BYTES[ins.imm_a]
            if sz == 8:
                self._check_align(ins.dst, 2, ctx)
            elif sz == 16:
                self._check_align(ins.dst, 4, ctx)
            base_va = self._read_r64(l, ins.srcs[0].reg, ctx)
            addr = base_va + ins.offset
            raw = self.gmem.read_bytes(addr, sz, ctx)
            self._store_loaded_bytes(l, ins.dst, ins.imm_a, raw, ctx)
            stats.global_loads += 1
            l.pc += 16
            return

        if op == "STG":
            if ins.imm_b and ins.imm_c != UR_URZ:
                raise InvalidAddrSpaceError(
                    f"{ctx}: SM8x .E store with non-URZ uniform register UR{ins.imm_c}"
                )
            sz = MEM_SIZE_BYTES[ins.imm_a]
            data_reg = ins.srcs[1].reg
            if sz == 8:
                self._check_align(data_reg, 2, ctx)
            elif sz == 16:
                self._check_align(data_reg, 4, ctx)
            base_va = self._read_r64(l, ins.srcs[0].reg, ctx)
            addr = base_va + ins.offset
            payload = self._gather_store_bytes(l, data_reg, ins.imm_a, ctx)
            self.gmem.write_bytes(addr, payload, ctx)
            stats.global_stores += 1
            l.pc += 16
            return

        if op == "LDC":
            sz = MEM_SIZE_BYTES[ins.imm_a]
            if sz == 8:
                self._check_align(ins.dst, 2, ctx)
            elif sz == 16:
                self._check_align(ins.dst, 4, ctx)
            reg_off = self._read_r(l, ins.srcs[0].reg, ctx)
            addr = _s32(reg_off) + ins.offset
            raw = self.cbuf.read_bytes(ins.imm_b, addr, sz, ctx)
            self._store_loaded_bytes(l, ins.dst, ins.imm_a, raw, ctx)
            l.pc += 16
            return

        if op == "ATOMG":
            base_va = self._read_r64(l, ins.srcs[0].reg, ctx)
            val = self._read_r(l, ins.srcs[1].reg, ctx)
            addr = base_va + ins.offset
            old = self.gmem.atomic_u32(addr, ins.imm_a, val, dtype=ins.imm_b, ctx=ctx)
            self._write_r(l, ins.dst, old)
            stats.global_loads += 1
            stats.global_stores += 1
            l.pc += 16
            return

        raise DecodeError(f"{ctx}: unimplemented opcode handler {op}")

    # --- C99 Fast Execution Bridge ---

    def _can_use_c(self, cta_smem: Optional[SharedMemory] = None) -> bool:
        if _FAST_LIB is None or _use_pure_py() or self._c_prog_buf is None:
            return False
        if (
            type(self) is not Sm70Emulator
            or type(self.gmem) is not GlobalMemory
            or type(self.cbuf) is not ConstantMemory
        ):
            return False
        if cta_smem is not None and type(cta_smem) is not SharedMemory:
            return False
        return True

    def _build_mem_views(self) -> Tuple[ctypes.Array, ctypes.Array, int, List[ctypes.c_uint8]]:
        pins: List[ctypes.c_uint8] = []
        regions = self.gmem._regions
        n_gmem = len(regions)
        gmem_arr = (_MemRegionC * max(1, n_gmem))()
        for i, r in enumerate(regions):
            n = len(r.data)
            buf = ctypes.c_uint8.from_buffer(r.data)
            pins.append(buf)
            gmem_arr[i].base = r.base
            gmem_arr[i].size = n
            gmem_arr[i].data = ctypes.addressof(buf)
            gmem_arr[i].readonly = 1 if r.readonly else 0

        cbuf_arr = (_CbufBankC * 32)()
        for bank, bdata in self.cbuf._banks.items():
            if 0 <= bank < 32:
                n = len(bdata)
                cbuf_arr[bank].size = n
                cbuf_arr[bank].present = 1
                if n > 0:
                    buf = ctypes.c_uint8.from_buffer(bdata)
                    pins.append(buf)
                    cbuf_arr[bank].data = ctypes.addressof(buf)
        return gmem_arr, cbuf_arr, n_gmem, pins

    @staticmethod
    def _raise_c_trap(rc: int, err_buf: ctypes.Array) -> None:
        msg = err_buf.value.decode("utf-8", "replace") or f"C emulator trap code {rc}"
        exc_cls = _TRAP_CODE_TO_EXC.get(rc, EmuTrapError)
        raise exc_cls(msg)

    def _step_warp_c(self, warp: _Warp, smem: SharedMemory, stats: EmuStats) -> bool:
        assert _FAST_LIB is not None and self._c_prog_buf is not None
        if warp._c_buf is None:
            wsz = int(_FAST_LIB.emu_warp_sizeof())
            warp._c_buf = (ctypes.c_uint8 * wsz)()
            tx = (ctypes.c_uint32 * LANES)(*(l.tid[0] for l in warp.lanes))
            ty = (ctypes.c_uint32 * LANES)(*(l.tid[1] for l in warp.lanes))
            tz = (ctypes.c_uint32 * LANES)(*(l.tid[2] for l in warp.lanes))
            act = (ctypes.c_uint8 * LANES)(*(0 if l.state == ST_ABSENT else 1 for l in warp.lanes))
            _FAST_LIB.emu_warp_init(
                ctypes.addressof(warp._c_buf),
                warp.warp_id,
                warp.ctaid[0], warp.ctaid[1], warp.ctaid[2],
                self.base_pc,
                ctypes.addressof(tx), ctypes.addressof(ty), ctypes.addressof(tz),
                ctypes.addressof(act),
            )
            warp._c_sync_in = False
        elif warp._c_sync_in:
            st_in = (ctypes.c_uint8 * LANES)(*(l.state for l in warp.lanes))
            wb_in = (ctypes.c_int8 * LANES)(*(l.wait_bar for l in warp.lanes))
            pc_in = (ctypes.c_uint64 * LANES)(*(l.pc for l in warp.lanes))
            _FAST_LIB.emu_warp_sync_lanes_in(
                ctypes.addressof(warp._c_buf),
                ctypes.addressof(st_in), ctypes.addressof(wb_in), ctypes.addressof(pc_in),
            )
            warp._c_sync_in = False

        regions = self.gmem._regions
        n_gmem = len(regions)
        if n_gmem > len(self._step_gmem_arr):
            self._step_gmem_arr = (_MemRegionC * n_gmem)()
        gmem_arr = self._step_gmem_arr
        pins: List[ctypes.Array] = []
        for i, r in enumerate(regions):
            data = r.data
            n = len(data)
            buf = ctypes.c_uint8.from_buffer(data)
            pins.append(buf)
            g = gmem_arr[i]
            g.base = r.base
            g.size = n
            g.data = ctypes.addressof(buf)
            g.readonly = 1 if r.readonly else 0

        cbuf_arr = self._step_cbuf_arr
        banks = self.cbuf._banks
        if len(banks) == 1 and 0 in banks:
            if self._step_cbuf_multi:
                ctypes.memset(ctypes.addressof(cbuf_arr), 0, ctypes.sizeof(cbuf_arr))
                self._step_cbuf_multi = False
            bdata = banks[0]
            n = len(bdata)
            cb0 = cbuf_arr[0]
            cb0.size = n
            cb0.present = 1
            if n > 0:
                buf = ctypes.c_uint8.from_buffer(bdata)
                pins.append(buf)
                cb0.data = ctypes.addressof(buf)
            else:
                cb0.data = 0
        else:
            self._step_cbuf_multi = True
            ctypes.memset(ctypes.addressof(cbuf_arr), 0, ctypes.sizeof(cbuf_arr))
            for bank, bdata in banks.items():
                if 0 <= bank < 32:
                    n = len(bdata)
                    cb = cbuf_arr[bank]
                    cb.size = n
                    cb.present = 1
                    if n > 0:
                        buf = ctypes.c_uint8.from_buffer(bdata)
                        pins.append(buf)
                        cb.data = ctypes.addressof(buf)

        smem_n = len(smem.data)
        smem_view = ctypes.c_uint8.from_buffer(smem.data)
        pins.append(smem_view)

        st_c = self._step_st
        st_c.instructions_executed = 0
        st_c.warp_steps = 0
        st_c.smem_transactions = smem.transactions
        st_c.smem_bank_conflicts = smem.bank_conflicts
        st_c.smem_max_way = smem.max_way
        st_c.global_loads = 0
        st_c.global_stores = 0
        st_c.hmma_steps = 0
        st_c.bar_syncs = 0
        err_buf = self._step_err
        flags = self._step_flags
        flags.value = 0

        args = self._step_args
        args.prog = ctypes.addressof(self._c_prog_buf)
        args.sb_precomp = ctypes.addressof(self._c_sb_buf) if self._c_sb_buf is not None else 0
        args.base_pc = self.base_pc
        args.n_instrs = len(self.prog)
        args.max_steps = self.max_steps
        args.check_scoreboard = 1 if self.check_scoreboard else 0
        args.n_gmem = n_gmem
        args.gmem = ctypes.addressof(gmem_arr)
        args.cbuf = ctypes.addressof(cbuf_arr)
        args.smem_data = ctypes.addressof(smem_view)
        args.smem_size = smem_n
        args.stats = ctypes.addressof(st_c)
        args.err_buf = ctypes.addressof(err_buf)
        args.err_buf_len = len(err_buf)

        rc = _FAST_LIB.emu_step_warp_one(
            ctypes.byref(args), ctypes.addressof(warp._c_buf), ctypes.byref(flags)
        )
        del pins
        if rc != 0:
            self._raise_c_trap(rc, err_buf)

        smem.transactions = st_c.smem_transactions
        smem.bank_conflicts = st_c.smem_bank_conflicts
        smem.max_way = st_c.smem_max_way
        stats.instructions_executed += st_c.instructions_executed
        stats.warp_steps += st_c.warp_steps
        stats.global_loads += st_c.global_loads
        stats.global_stores += st_c.global_stores
        stats.hmma_steps += st_c.hmma_steps
        stats.bar_syncs += st_c.bar_syncs

        fl = flags.value
        if (fl & 8) or (fl & 4) or (fl & 2):
            st_out = (ctypes.c_uint8 * LANES)()
            wb_out = (ctypes.c_int8 * LANES)()
            pc_out = (ctypes.c_uint64 * LANES)()
            clk_out = ctypes.c_uint64(0)
            _FAST_LIB.emu_warp_sync_lanes_out(
                ctypes.addressof(warp._c_buf),
                ctypes.addressof(st_out), ctypes.addressof(wb_out),
                ctypes.addressof(pc_out), ctypes.byref(clk_out),
            )
            for i, l in enumerate(warp.lanes):
                l.state = st_out[i]
                l.wait_bar = wb_out[i]
                l.pc = pc_out[i]
            warp.clock = clk_out.value
            if fl & 4:
                warp._c_sync_in = True
        return bool(fl & 1)

    def _run_cta_c(
        self,
        block: Tuple[int, int, int],
        ctaid: Tuple[int, int, int],
        cta_smem: SharedMemory,
    ) -> Tuple[SharedMemory, EmuStats]:
        assert _FAST_LIB is not None and self._c_prog_buf is not None
        bx, by, bz = block
        cx, cy, cz = ctaid
        gmem_arr, cbuf_arr, n_gmem, pins = self._build_mem_views()
        smem_n = len(cta_smem.data)
        smem_view = ctypes.c_uint8.from_buffer(cta_smem.data)
        pins.append(smem_view)

        st_c = _EmuStatsC()
        st_c.smem_transactions = cta_smem.transactions
        st_c.smem_bank_conflicts = cta_smem.bank_conflicts
        st_c.smem_max_way = cta_smem.max_way
        err_buf = ctypes.create_string_buffer(256)

        args = _RunArgsC(
            prog=ctypes.addressof(self._c_prog_buf),
            sb_precomp=ctypes.addressof(self._c_sb_buf) if self._c_sb_buf is not None else 0,
            base_pc=self.base_pc,
            n_instrs=len(self.prog),
            max_steps=self.max_steps,
            check_scoreboard=1 if self.check_scoreboard else 0,
            n_gmem=n_gmem,
            gmem=ctypes.addressof(gmem_arr),
            cbuf=ctypes.addressof(cbuf_arr),
            smem_data=ctypes.addressof(smem_view),
            smem_size=smem_n,
            bx=bx, by=by, bz=bz,
            cx=cx, cy=cy, cz=cz,
            stats=ctypes.addressof(st_c),
            err_buf=ctypes.addressof(err_buf),
            err_buf_len=len(err_buf),
        )
        rc = _FAST_LIB.emu_run_cta(ctypes.byref(args))
        del pins
        if rc != 0:
            self._raise_c_trap(rc, err_buf)

        cta_smem.transactions = st_c.smem_transactions
        cta_smem.bank_conflicts = st_c.smem_bank_conflicts
        cta_smem.max_way = st_c.smem_max_way
        stats = EmuStats(
            instructions_executed=st_c.instructions_executed,
            warp_steps=st_c.warp_steps,
            smem_transactions=st_c.smem_transactions,
            smem_bank_conflicts=st_c.smem_bank_conflicts,
            smem_max_way=st_c.smem_max_way,
            global_loads=st_c.global_loads,
            global_stores=st_c.global_stores,
            hmma_steps=st_c.hmma_steps,
            bar_syncs=st_c.bar_syncs,
        )
        return cta_smem, stats

    def _run_grid_c(
        self,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
    ) -> EmuStats:
        assert _FAST_LIB is not None and self._c_prog_buf is not None
        gx, gy, gz = grid
        bx, by, bz = block
        if bx <= 0 or by <= 0 or bz <= 0 or bx * by * bz > 1024:
            raise ValueError(f"invalid CTA block dimensions {block}")
        if self.smem_size <= 0 or self.smem_size % 4 != 0:
            raise ValueError("SMEM size must be a positive multiple of 4 bytes")
        gmem_arr, cbuf_arr, n_gmem, pins = self._build_mem_views()

        st_c = _EmuStatsC()
        err_buf = ctypes.create_string_buffer(256)
        args = _RunArgsC(
            prog=ctypes.addressof(self._c_prog_buf),
            sb_precomp=ctypes.addressof(self._c_sb_buf) if self._c_sb_buf is not None else 0,
            base_pc=self.base_pc,
            n_instrs=len(self.prog),
            max_steps=self.max_steps,
            check_scoreboard=1 if self.check_scoreboard else 0,
            n_gmem=n_gmem,
            gmem=ctypes.addressof(gmem_arr),
            cbuf=ctypes.addressof(cbuf_arr),
            smem_data=0,
            smem_size=self.smem_size,
            bx=bx, by=by, bz=bz,
            cx=gx, cy=gy, cz=gz,
            stats=ctypes.addressof(st_c),
            err_buf=ctypes.addressof(err_buf),
            err_buf_len=len(err_buf),
        )
        rc = _FAST_LIB.emu_run_grid(ctypes.byref(args))
        del pins
        if rc != 0:
            self._raise_c_trap(rc, err_buf)

        return EmuStats(
            instructions_executed=st_c.instructions_executed,
            warp_steps=st_c.warp_steps,
            smem_transactions=st_c.smem_transactions,
            smem_bank_conflicts=st_c.smem_bank_conflicts,
            smem_max_way=st_c.smem_max_way,
            global_loads=st_c.global_loads,
            global_stores=st_c.global_stores,
            hmma_steps=st_c.hmma_steps,
            bar_syncs=st_c.bar_syncs,
        )

    # --- Public Execution Entrypoints ---

    def run_cta(
        self,
        block: Tuple[int, int, int] = (32, 1, 1),
        ctaid: Tuple[int, int, int] = (0, 0, 0),
        *,
        smem: Optional[SharedMemory] = None,
    ) -> Tuple[SharedMemory, EmuStats]:
        """Execute a full CTA (1 or more warps) with cooperative BAR.SYNC."""
        bx, by, bz = block
        if bx <= 0 or by <= 0 or bz <= 0 or bx * by * bz > 1024:
            raise ValueError(f"invalid CTA block dimensions {block}")
        cta_smem = smem if smem is not None else SharedMemory(self.smem_size)
        if self._can_use_c(cta_smem):
            return self._run_cta_c(block, ctaid, cta_smem)

        total_threads = bx * by * bz
        tids: List[Tuple[int, int, int]] = []
        for tz in range(bz):
            for ty in range(by):
                for tx in range(bx):
                    tids.append((tx, ty, tz))

        n_warps = (total_threads + LANES - 1) // LANES
        warps: List[_Warp] = []
        for w in range(n_warps):
            slot_tids: List[Optional[Tuple[int, int, int]]] = []
            for lane in range(LANES):
                flat = w * LANES + lane
                slot_tids.append(tids[flat] if flat < total_threads else None)
            warps.append(_Warp(w, slot_tids, ctaid, self.base_pc))

        stats = EmuStats()
        steps = 0

        while True:
            if all(w.all_done() for w in warps):
                break
            progressed = False
            for w in warps:
                if w.all_done() or w.at_cta_bar():
                    continue
                if self._step_warp(w, cta_smem, stats):
                    progressed = True
                    steps += 1
                    if steps > self.max_steps:
                        raise DeadlockError(
                            f"CTA {ctaid}: watchdog exceeded {self.max_steps} warp steps (infinite loop?)"
                        )
            if not progressed:
                bar_warps = [w for w in warps if w.at_cta_bar()]
                done_warps = [w for w in warps if w.all_done()]
                if len(bar_warps) == len(warps):
                    bar_ids = set()
                    for w in bar_warps:
                        exited = [l.lane_id for l in w.lanes if l.state == ST_EXIT]
                        if exited:
                            raise DeadlockError(
                                f"CTA {ctaid} warp {w.warp_id}: divergent BAR.SYNC "
                                f"(lanes {exited} exited before barrier)"
                            )
                        for l in w.lanes:
                            if l.state == ST_WAIT_BAR:
                                bar_ids.add(l.wait_bar)
                    if len(bar_ids) > 1:
                        raise DeadlockError(
                            f"CTA {ctaid}: mismatched BAR.SYNC barrier IDs across CTA ({sorted(bar_ids)})"
                        )
                    for w in bar_warps:
                        for l in w.lanes:
                            if l.state == ST_WAIT_BAR:
                                l.state = ST_RUN
                                l.wait_bar = -1
                                l.pc += 16
                    stats.bar_syncs += 1
                    continue
                if bar_warps and done_warps:
                    raise DeadlockError(
                        f"CTA {ctaid}: divergent CTA BAR.SYNC ({len(bar_warps)} warps waiting, "
                        f"{len(done_warps)} warps exited)"
                    )
                raise DeadlockError(f"CTA {ctaid}: warp scheduler stalled with no runnable lanes")

        stats.smem_transactions = cta_smem.transactions
        stats.smem_bank_conflicts = cta_smem.bank_conflicts
        stats.smem_max_way = cta_smem.max_way
        return cta_smem, stats

    def run_grid(
        self,
        grid: Tuple[int, int, int] = (1, 1, 1),
        block: Tuple[int, int, int] = (32, 1, 1),
    ) -> EmuStats:
        """Execute every CTA in a 3D launch grid sequentially on CPU."""
        gx, gy, gz = grid
        if gx <= 0 or gy <= 0 or gz <= 0:
            raise ValueError(f"invalid grid dimensions {grid}")
        if self._can_use_c():
            return self._run_grid_c(grid, block)
        total = EmuStats()
        for cz in range(gz):
            for cy in range(gy):
                for cx in range(gx):
                    _, st = self.run_cta(block=block, ctaid=(cx, cy, cz))
                    total.instructions_executed += st.instructions_executed
                    total.warp_steps += st.warp_steps
                    total.smem_transactions += st.smem_transactions
                    total.smem_bank_conflicts += st.smem_bank_conflicts
                    total.smem_max_way = max(total.smem_max_way, st.smem_max_way)
                    total.global_loads += st.global_loads
                    total.global_stores += st.global_stores
                    total.hmma_steps += st.hmma_steps
                    total.bar_syncs += st.bar_syncs
        return total


__all__ = [
    "LANES",
    "EmuTrapError",
    "DecodeError",
    "UninitRegError",
    "MisalignedRegError",
    "OOBMemoryError",
    "MisalignedAddrError",
    "InvalidAddrSpaceError",
    "DeadlockError",
    "ScoreboardHazardError",
    "ElfKernelImage",
    "load_elf_rodata_kernels",
    "DecodedInstr",
    "ScheduleCtrl",
    "decode_word",
    "decode_program",
    "disassemble_instr",
    "GlobalMemory",
    "SharedMemory",
    "ConstantMemory",
    "EmuStats",
    "Sm70Emulator",
    "u32_to_f32",
    "f32_to_u32",
    "u16_to_f32",
    "f32_to_u16",
    "hmma_v100_dot4_f32",
    "hmma_v100_dot4_f32_f16",
    "hmma_v100_dot4_f16",
    "c_accel_available",
    "c_accel_active",
]
