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

from dataclasses import dataclass, field
import math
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
            srcs=(s0, s1), imm_a=_bits(word, 77, 78), ctrl=ctrl,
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
        self.base_pc = base_pc
        self.prog = decode_program(code, base_pc=base_pc)
        self.pc_to_idx: Dict[int, int] = {ins.pc: i for i, ins in enumerate(self.prog)}
        self.end_pc = base_pc + len(code)
        self.gmem = gmem if gmem is not None else GlobalMemory()
        self.cbuf = cbuf if cbuf is not None else ConstantMemory()
        self.smem_size = smem_size
        self.max_steps = max_steps
        self.check_scoreboard = check_scoreboard
        self._validate_static_targets()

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
            fv = a * b
            if ins.imm_a:  # .SAT
                fv = 0.0 if (math.isnan(fv) or fv < 0.0) else (1.0 if fv > 1.0 else fv)
            self._write_r(l, ins.dst, f32_to_u32(fv))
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
            x = self._eval_f32(l, ins.srcs[0], ctx)
            subop = ins.imm_a
            if subop == 0:
                out = math.cos(x) if math.isfinite(x) else float("nan")
            elif subop == 1:
                out = math.sin(x) if math.isfinite(x) else float("nan")
            elif subop == 2:
                if math.isnan(x):
                    out = float("nan")
                elif x >= 128.0:
                    out = float("inf")
                elif x <= -150.0:
                    out = 0.0
                else:
                    out = math.ldexp(1.0, int(math.floor(x))) * (2.0 ** (x - math.floor(x)))
            elif subop == 3:
                if x < 0.0 or math.isnan(x):
                    out = float("nan")
                elif x == 0.0:
                    out = float("-inf")
                elif math.isinf(x):
                    out = float("inf")
                else:
                    out = math.log2(x)
            elif subop == 4:
                out = math.copysign(float("inf"), x) if x == 0.0 else (1.0 / x)
            elif subop == 5:
                if x == 0.0:
                    out = math.copysign(float("inf"), x)
                elif x < 0.0 or math.isnan(x):
                    out = float("nan")
                elif math.isinf(x):
                    out = 0.0
                else:
                    out = 1.0 / math.sqrt(x)
            elif subop == 8:
                out = math.sqrt(x) if x >= 0.0 else float("nan")
            else:
                raise DecodeError(f"{ctx}: unsupported MUFU subop {subop}")
            self._write_r(l, ins.dst, f32_to_u32(out))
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

        cta_smem = smem if smem is not None else SharedMemory(self.smem_size)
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
]
