#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""PR #7 Opt-In Codecs: diamond-vfp6-v2 (0x4800 - 9.0h) & Asymmetric RoPE-Q8 / NoPE-FP4 KV.

Zero third-party dependencies (pure Python standard library).
Provides bit-exact reference encoders, decoders, metadata schema helpers,
and VRAM footprint calculators matching:
  - engine/kernels/kernels_pr7_v100_sm70.asm:
      * k_pr7_i8g64_v2_unpack_test_sm70  (DIA_I8G64_V2_UNPACK)
      * k_pr7_kv_pack_fp4_nope_sm70
      * k_pr7_flash_decode_q8rope_fp4nope_sm70

Backward Compatibility Guarantee:
  - Live published checkpoints (`diamond-vfp6-v1`, i8g64_scale_shift=1.0) remain
    100% bit-exact default. `diamond-vfp6-v2` (i8g64_scale_shift=128.0) is
    strictly opt-in via safetensors header `__metadata__.format_version`.
  - Default KV cache (`--kv-q8`, Q8_0_64 = 544 B/tok/KV-head) is unchanged.
    Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 KV (`--kv-fp4-nope`, 320 B/tok/KV-head,
    -41.18% KV footprint) is strictly opt-in.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Format Version Constants (100% backward compatible with live diamond-vfp6-v1)
# ---------------------------------------------------------------------------
VFP6_FORMAT_V1 = "diamond-vfp6-v1"
VFP6_FORMAT_V2 = "diamond-vfp6-v2"

I8G64_V1_SCALE_SHIFT = 1.0
I8G64_V2_SCALE_SHIFT = 128.0  # 2^7: preserves full 10-bit normal FP16 128x deeper

# FP16 half-precision magic unpack constants (matching SM70 DIA_I8G64_V2_UNPACK)
FP16_BIAS_V1_BITS = 0x6400   # +1024.0h (step = 1.0h; range [1024..2047])
FP16_BIAS_V1_SUB  = -1152.0  # -(1024.0 + 128.0) -> yields q_s8 in [-128..+127]

FP16_BIAS_V2_BITS = 0x4800   # +8.0h (step = 1/128 = 2^-7; range [8.0..15.9921875])
FP16_BIAS_V2_SUB  = -9.0     # -(8.0 + 1.0) -> yields q_s8 / 128.0 in [-1.0..+127/128]

# OCP FP4 E2M1 (signed 4-bit float) lookup table: nibble 0..15
# bit 3 = sign, bits 2..1 = biased exponent (bias=1), bit 0 = mantissa
FP4_E2M1_TABLE: Tuple[float, ...] = (
    +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
FP4_E2M1_POS: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoint thresholds between consecutive positive E2M1 levels (round-to-nearest-even):
#   0.0 <-> 0.5 : 0.25  (tie -> 0, even)
#   0.5 <-> 1.0 : 0.75  (tie -> 2, even)
#   1.0 <-> 1.5 : 1.25  (tie -> 2, even)
#   1.5 <-> 2.0 : 1.75  (tie -> 4, even)
#   2.0 <-> 3.0 : 2.50  (tie -> 4, even)
#   3.0 <-> 4.0 : 3.50  (tie -> 6, even)
#   4.0 <-> 6.0 : 5.00  (tie -> 6, even)
FP4_E2M1_THRESHOLDS: Tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

# Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 KV token layout constants (head_dim=256)
KV_HEAD_DIM = 256
KV_ROPE_DIM = 64
KV_NOPE_DIM = 192
KV_FP4_GROUP = 32

# Packed byte sizes per (token, KV-head):
#   K: 64B Q8 (dims 0..63) + 4B FP32 scale + 96B FP4 (dims 64..255) + 12B FP16 scales (6x2B) = 176 B
#   V: 128B FP4 (dims 0..255) + 16B FP16 scales (8x2B) = 144 B
#   Total: 320 B/tok/KV-head vs 544 B/tok/KV-head for Q8_0_64 (-41.18%)
KV_K_TOKEN_BYTES = 176
KV_V_TOKEN_BYTES = 144
KV_TOTAL_TOKEN_BYTES = KV_K_TOKEN_BYTES + KV_V_TOKEN_BYTES
KV_Q8_0_64_TOKEN_BYTES = 544


# ---------------------------------------------------------------------------
# Bit-Exact IEEE-754 FP16 / FP32 Conversion Helpers
# ---------------------------------------------------------------------------
def f32_to_f16_bits(val: float) -> int:
    """Convert Python float to IEEE-754 binary16 uint16 (RN, clamps overflow to +-Inf)."""
    if math.isnan(val):
        return 0x7E00
    if math.isinf(val):
        return 0xFC00 if math.copysign(1.0, val) < 0.0 else 0x7C00
    # Clamp magnitude before struct.pack('e') which raises OverflowError above 65504
    if abs(val) > 65504.0:
        # Round-to-nearest-even boundary to Inf is 65520.0
        if abs(val) >= 65520.0:
            return 0xFC00 if math.copysign(1.0, val) < 0.0 else 0x7C00
        val = math.copysign(65504.0, val)
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f32_to_f16_bits_clamped(val: float) -> int:
    """Convert float to IEEE-754 FP16 clamped to finite [-65504, +65504] with NaN->+0."""
    if math.isnan(val):
        return 0x0000
    if val > 65504.0:
        val = 65504.0
    elif val < -65504.0:
        val = -65504.0
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    """Convert IEEE-754 binary16 uint16 to Python float (exact FP32 value)."""
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_round(val: float) -> float:
    """Round Python float (FP64) to IEEE-754 binary32."""
    if math.isnan(val):
        return float("nan")
    if math.isinf(val):
        return val
    try:
        return struct.unpack("<f", struct.pack("<f", val))[0]
    except OverflowError:
        return math.copysign(float("inf"), val)


def f16_round(val: float) -> float:
    """Round float to IEEE-754 binary16 and return as Python float."""
    return f16_bits_to_f32(f32_to_f16_bits(val))


# ---------------------------------------------------------------------------
# Item #6c: diamond-vfp6-v1 & opt-in diamond-vfp6-v2 (0x4800 - 9.0h) Codec
# ---------------------------------------------------------------------------
def build_vfp6_metadata(
    format_version: str = VFP6_FORMAT_V1,
    extra: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build safetensors `__metadata__` dict with strict v1/v2 version tagging."""
    if format_version == VFP6_FORMAT_V1:
        meta = {
            "format_version": VFP6_FORMAT_V1,
            "i8g64_scale_shift": "1.0",
            "i8g64_v2_offset_binary": "0",
        }
    elif format_version == VFP6_FORMAT_V2:
        meta = {
            "format_version": VFP6_FORMAT_V2,
            "i8g64_scale_shift": "128.0",
            "i8g64_v2_offset_binary": "1",
        }
    else:
        raise ValueError(f"Unsupported diamond-vfp6 format_version: {format_version!r}")
    if extra:
        for k, v in extra.items():
            if k in meta:
                raise ValueError(f"Cannot override reserved metadata key {k!r}")
            meta[str(k)] = str(v)
    return meta


def parse_vfp6_format_version(metadata: Optional[Dict[str, str]]) -> Tuple[str, int, float]:
    """Parse safetensors `__metadata__` into `(format_version, v2_flag, scale_shift)`.

    Missing `format_version` defaults safely to `diamond-vfp6-v1` (flag=0, shift=1.0)
    to maintain 100% backward compatibility with live published checkpoints.
    """
    if not metadata:
        return (VFP6_FORMAT_V1, 0, I8G64_V1_SCALE_SHIFT)
    fmt = metadata.get("format_version", VFP6_FORMAT_V1)
    if fmt == VFP6_FORMAT_V1:
        shift_str = metadata.get("i8g64_scale_shift", "1.0")
        if abs(float(shift_str) - I8G64_V1_SCALE_SHIFT) > 1e-6:
            raise ValueError(f"Inconsistent v1 i8g64_scale_shift={shift_str!r}")
        return (VFP6_FORMAT_V1, 0, I8G64_V1_SCALE_SHIFT)
    if fmt == VFP6_FORMAT_V2:
        shift_str = metadata.get("i8g64_scale_shift", "128.0")
        if abs(float(shift_str) - I8G64_V2_SCALE_SHIFT) > 1e-6:
            raise ValueError(f"Inconsistent v2 i8g64_scale_shift={shift_str!r}")
        return (VFP6_FORMAT_V2, 1, I8G64_V2_SCALE_SHIFT)
    raise ValueError(f"Unknown diamond-vfp6 format_version: {fmt!r}")


def quantize_i8g64_group(
    weights: Sequence[float],
    v2_scale_shift: bool = False,
) -> Tuple[bytes, int]:
    """Quantize a group of 64 weights into `(q_u8_offset_bytes[64], scale_f16_bits)`.

    Storage convention:
      - Signed symmetric INT8 `q_s8 in [-127, +127]` stored as offset-binary
        byte `q_u8 = q_s8 + 128 in [1, 255]` (exact bit match with SM70
        `LOP3` / `PRMT` byte-insertion into FP16 low bits!).
      - v1 (`v2_scale_shift=False`):
          `S_raw = max(|W|) / 127.0`
          `scale_f16 = fp16(S_raw)`
          Unpack: `scale_f16 * (fp16(0x6400 | q_u8) - 1152.0h)`
          (For `max|W| < 7.75e-3`, `S_raw < 6.1035e-5` enters FP16 subnormals!)
      - v2 (`v2_scale_shift=True`, opt-in `diamond-vfp6-v2`):
          `S_eff = (max(|W|) / 127.0) * 128.0`
          `scale_f16 = fp16(S_eff)`
          Unpack: `scale_f16 * (fp16(0x4800 | q_u8) - 9.0h)`
          Because `fp16(0x4800 | q_u8) - 9.0h == q_s8 / 128.0` EXACTLY for all
          `q_s8 in [-128..127]`, `scale_f16` stays a full 10-bit normal FP16
          all the way down to `max|W| = 6.06e-5` (128x deeper than v1)!
    """
    if len(weights) != 64:
        raise ValueError(f"i8g64 group must have exactly 64 weights, got {len(weights)}")

    amax = max((abs(float(w)) for w in weights), default=0.0)
    if amax == 0.0 or not math.isfinite(amax):
        # All zeros: q_s8 = 0 -> q_u8 = 128 (0x80), scale = +0.0h
        return (bytes([0x80] * 64), 0x0000)

    s_raw = amax / 127.0
    if v2_scale_shift:
        s_stored = s_raw * I8G64_V2_SCALE_SHIFT
        scale_bits = f32_to_f16_bits_clamped(s_stored)
        s_eff_decode = f16_bits_to_f32(scale_bits) / I8G64_V2_SCALE_SHIFT
    else:
        scale_bits = f32_to_f16_bits_clamped(s_raw)
        s_eff_decode = f16_bits_to_f32(scale_bits)

    if s_eff_decode == 0.0:
        return (bytes([0x80] * 64), 0x0000)

    inv_s = 1.0 / s_eff_decode
    q_bytes = bytearray(64)
    for i, w in enumerate(weights):
        q_s8 = int(round(float(w) * inv_s))
        if q_s8 < -127:
            q_s8 = -127
        elif q_s8 > 127:
            q_s8 = 127
        q_bytes[i] = (q_s8 + 128) & 0xFF
    return (bytes(q_bytes), scale_bits)


def unpack_i8g64_group_sm70_exact(
    q_u8_bytes: bytes,
    scale_f16_bits: int,
    v2_scale_shift: bool = False,
) -> List[float]:
    """Bit-exact SM70 hardware simulation of `DIA_I8G64_V2_UNPACK` (v1 or v2).

    Mirrors the exact 2-instruction SASS sequence:
      v1: `h_tmp = fp16(0x6400 | q_u8)` -> `HFMA2(h_tmp, 1.0h, -1152.0h)` -> `HMUL2(*, scale_h)`
      v2: `h_tmp = fp16(0x4800 | q_u8)` -> `HFMA2(h_tmp, 1.0h, -9.0h)`    -> `HMUL2(*, scale_h)`
    """
    if len(q_u8_bytes) != 64:
        raise ValueError(f"Expected 64 quantized bytes, got {len(q_u8_bytes)}")
    scale_h = f16_bits_to_f32(scale_f16_bits)
    bias_bits = FP16_BIAS_V2_BITS if v2_scale_shift else FP16_BIAS_V1_BITS
    bias_sub = FP16_BIAS_V2_SUB if v2_scale_shift else FP16_BIAS_V1_SUB
    out: List[float] = []
    for b in q_u8_bytes:
        # Exact bit-OR into FP16 mantissa (no overflow possible since b in 0..255)
        h_biased = f16_bits_to_f32(bias_bits | (b & 0xFF))
        # Exact subtraction in FP16 (h_biased - bias_sub is exact for all b in 0..255)
        h_unbiased = f16_round(h_biased + bias_sub)
        # Final HMUL2 by stored FP16 scale
        out.append(f16_round(h_unbiased * scale_h))
    return out


# ---------------------------------------------------------------------------
# Item #6d: Asymmetric RoPE-Q8 / NoPE-FP4-E2M1 (g=32) KV Cache Codec
# ---------------------------------------------------------------------------
def quantize_fp4_e2m1_scalar(x: float) -> int:
    """Quantize a normalized float x into 4-bit OCP FP4-E2M1 nibble (0..15).

    Matches the exact OCP FP4-E2M1 round-to-nearest-even midpoint ladder and canonical `+0` zero handling
    in `PR7_QUANT_FP4_E2M1` (`kernels_pr7_v100_sm70.asm`).
    """
    if math.isnan(x):
        return 0
    sign_bit = 8 if math.copysign(1.0, x) < 0.0 else 0
    ax = abs(f32_round(x))
    code = 0
    for idx, thresh in enumerate(FP4_E2M1_THRESHOLDS):
        # Even idx (0,2,4,6): even->odd midpoint uses '>' so exact ties round to even
        # Odd  idx (1,3,5):   odd->even midpoint uses '>=' so exact ties round to even
        if (ax > thresh) if (idx % 2 == 0) else (ax >= thresh):
            code += 1
    if code == 0:
        return 0
    return sign_bit | code


def dequantize_fp4_e2m1_nibble(nibble: int) -> float:
    """Decode a 4-bit OCP FP4-E2M1 nibble (0..15) to exact FP32 value."""
    return FP4_E2M1_TABLE[nibble & 0xF]


def pack_fp4_e2m1_group32(vals: Sequence[float]) -> Tuple[bytes, int]:
    """Pack 32 floats into `(16 packed nibble bytes, scale_f16_bits)`.

    Matches `k_pr7_kv_pack_fp4_nope_sm70` bit-for-bit:
      - `scale_f16 = fp16(f32(amax * f32(1.0 / 6.0)))`
      - `inv_s     = f32(f32(1.0 / amax) * 6.0)`
      - Byte `i` holds `(code[2*i] & 0xF) | ((code[2*i+1] & 0xF) << 4)`.
    """
    if len(vals) != KV_FP4_GROUP:
        raise ValueError(f"Expected {KV_FP4_GROUP} floats, got {len(vals)}")
    fvals = [f32_round(float(v)) for v in vals]
    amax = max((abs(v) for v in fvals), default=0.0)
    if amax == 0.0 or not math.isfinite(amax):
        return (bytes(16), 0x0000)
    inv_6_f32 = f32_round(1.0 / 6.0)
    scale_raw = f32_round(amax * inv_6_f32)
    scale_bits = f32_to_f16_bits_clamped(scale_raw)
    inv_s = f32_round(f32_round(1.0 / amax) * 6.0)
    packed = bytearray(16)
    for pair in range(16):
        lo = quantize_fp4_e2m1_scalar(f32_round(fvals[2 * pair] * inv_s))
        hi = quantize_fp4_e2m1_scalar(f32_round(fvals[2 * pair + 1] * inv_s))
        packed[pair] = (lo & 0xF) | ((hi & 0xF) << 4)
    return (bytes(packed), scale_bits)


def unpack_fp4_e2m1_group32(packed_bytes: bytes, scale_f16_bits: int) -> List[float]:
    """Unpack 16 nibble bytes + FP16 scale into 32 FP32 values."""
    if len(packed_bytes) != 16:
        raise ValueError(f"Expected 16 packed bytes, got {len(packed_bytes)}")
    scale_f32 = f16_bits_to_f32(scale_f16_bits)
    out: List[float] = []
    for b in packed_bytes:
        out.append(f32_round(dequantize_fp4_e2m1_nibble(b & 0xF) * scale_f32))
        out.append(f32_round(dequantize_fp4_e2m1_nibble((b >> 4) & 0xF) * scale_f32))
    return out


def pack_kv_token_q8rope_fp4nope(
    k_vec: Sequence[float],
    v_vec: Sequence[float],
) -> Tuple[bytes, bytes]:
    """Pack one KV-head vector pair `(k[256], v[256])` into `(k_176B, v_144B)`.

    Exact byte layout matching `k_pr7_kv_pack_fp4_nope_sm70`:
      K (176 B):
        [0..63]    : int8[64]    RoPE dims 0..63 (`round(k / s_rope)`, clamped [-127, 127])
        [64..67]   : fp32        `s_rope = max(|k[0..63]|) / 127.0`
        [68..163]  : uint8[96]   6 groups x 16B FP4-E2M1 for NoPE dims 64..255
        [164..175] : uint16[6]   6 FP16 scales for NoPE groups 0..5
      V (144 B):
        [0..127]   : uint8[128]  8 groups x 16B FP4-E2M1 for dims 0..255
        [128..143] : uint16[8]   8 FP16 scales for V groups 0..7
    """
    if len(k_vec) != KV_HEAD_DIM or len(v_vec) != KV_HEAD_DIM:
        raise ValueError(
            f"Expected k,v length {KV_HEAD_DIM}, got {len(k_vec)}, {len(v_vec)}"
        )

    # K RoPE dims 0..63 -> Q8_0_64 (FP32 scale)
    k_rope = [f32_round(float(x)) for x in k_vec[:KV_ROPE_DIM]]
    k_amax = max((abs(x) for x in k_rope), default=0.0)
    k_scale = f32_round(k_amax * f32_round(1.0 / 127.0)) if k_amax > 0.0 else 0.0
    k_q8 = bytearray(KV_ROPE_DIM)
    if k_amax > 0.0:
        inv_k = f32_round(f32_round(1.0 / k_amax) * 127.0)
        for i, x in enumerate(k_rope):
            q = int(round(f32_round(x * inv_k)))
            if q < -127:
                q = -127
            elif q > 127:
                q = 127
            k_q8[i] = q & 0xFF

    # K NoPE dims 64..255 -> 6 x FP4-E2M1 g=32
    k_fp4_data = bytearray()
    k_fp4_scales = bytearray()
    for g in range(6):
        lo = KV_ROPE_DIM + g * KV_FP4_GROUP
        pb, sb = pack_fp4_e2m1_group32(k_vec[lo : lo + KV_FP4_GROUP])
        k_fp4_data.extend(pb)
        k_fp4_scales.extend(struct.pack("<H", sb))

    k_out = bytes(k_q8) + struct.pack("<f", k_scale) + bytes(k_fp4_data) + bytes(k_fp4_scales)

    # V dims 0..255 -> 8 x FP4-E2M1 g=32
    v_fp4_data = bytearray()
    v_fp4_scales = bytearray()
    for g in range(8):
        lo = g * KV_FP4_GROUP
        pb, sb = pack_fp4_e2m1_group32(v_vec[lo : lo + KV_FP4_GROUP])
        v_fp4_data.extend(pb)
        v_fp4_scales.extend(struct.pack("<H", sb))

    v_out = bytes(v_fp4_data) + bytes(v_fp4_scales)
    assert len(k_out) == KV_K_TOKEN_BYTES and len(v_out) == KV_V_TOKEN_BYTES
    return (k_out, v_out)


def unpack_kv_token_q8rope_fp4nope(
    k_bytes: bytes,
    v_bytes: bytes,
) -> Tuple[List[float], List[float]]:
    """Unpack `(k_176B, v_144B)` back into `(k_hat[256], v_hat[256])`."""
    if len(k_bytes) != KV_K_TOKEN_BYTES or len(v_bytes) != KV_V_TOKEN_BYTES:
        raise ValueError(
            f"Expected ({KV_K_TOKEN_BYTES}, {KV_V_TOKEN_BYTES}) bytes, "
            f"got ({len(k_bytes)}, {len(v_bytes)})"
        )
    k_scale = struct.unpack_from("<f", k_bytes, 64)[0]
    k_hat: List[float] = []
    for i in range(KV_ROPE_DIM):
        q_s8 = struct.unpack_from("<b", k_bytes, i)[0]
        k_hat.append(f32_round(q_s8 * k_scale))
    for g in range(6):
        pb = k_bytes[68 + g * 16 : 68 + (g + 1) * 16]
        sb = struct.unpack_from("<H", k_bytes, 164 + g * 2)[0]
        k_hat.extend(unpack_fp4_e2m1_group32(pb, sb))

    v_hat: List[float] = []
    for g in range(8):
        pb = v_bytes[g * 16 : (g + 1) * 16]
        sb = struct.unpack_from("<H", v_bytes, 128 + g * 2)[0]
        v_hat.extend(unpack_fp4_e2m1_group32(pb, sb))

    return (k_hat, v_hat)


def kv_footprint_report(
    context_tokens: int,
    n_attn_layers: int = 16,
    n_kv_heads_per_gpu: int = 2,
    base_vram_gib_per_gpu: float = 11.15,
    embed_host_savings_gib: float = 0.55,
    gpu_vram_gib: float = 16.0,
) -> Dict[str, float]:
    """Compute exact per-GPU KV footprint comparing Q8_0_64 vs RoPE-Q8/NoPE-FP4."""
    if context_tokens < 0:
        raise ValueError("context_tokens must be >= 0")
    units = context_tokens * n_attn_layers * n_kv_heads_per_gpu
    gib = float(1024 ** 3)
    q8_gib = (units * KV_Q8_0_64_TOKEN_BYTES) / gib
    asym_gib = (units * KV_TOTAL_TOKEN_BYTES) / gib
    savings_pct = 100.0 * (1.0 - (KV_TOTAL_TOKEN_BYTES / KV_Q8_0_64_TOKEN_BYTES))
    return {
        "context_tokens": float(context_tokens),
        "q8_bytes_per_tok_head": float(KV_Q8_0_64_TOKEN_BYTES),
        "asym_bytes_per_tok_head": float(KV_TOTAL_TOKEN_BYTES),
        "kv_reduction_pct": savings_pct,
        "q8_kv_gib_per_gpu": q8_gib,
        "asym_kv_gib_per_gpu": asym_gib,
        "total_vram_asym_default_gib": base_vram_gib_per_gpu + asym_gib,
        "total_vram_asym_embed_host_gib": (base_vram_gib_per_gpu - embed_host_savings_gib) + asym_gib,
        "headroom_asym_embed_host_gib": gpu_vram_gib - ((base_vram_gib_per_gpu - embed_host_savings_gib) + asym_gib),
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="PR #7 codec diagnostics (diamond-vfp6-v2 & RoPE-Q8/NoPE-FP4 KV)"
    )
    parser.add_argument(
        "--kv-report",
        type=int,
        default=524288,
        help="Print per-GPU KV footprint comparison for given context length (default: 524288)",
    )
    args = parser.parse_args()
    rep = kv_footprint_report(args.kv_report)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
