#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline zero-training Diamond v3 hybrid checkpoint packer for voltasm (SM70).

Splices an Apache-2.0 3-bit GSQ backbone (``compressed-tensors`` ``pack-quantized``,
uniform symmetric INT3 ``g=128`` LSB bitstream ``3 B -> 8 x 3-bit``, offset-binary
``q - 4`` in ``[-4..+3]``) with promoted V100-FP6 (E2M3 ``g=64``) backbone tensors,
lossless I8G64 ``lm_head``, and unquantized norms / GDN side tensors directly from
an existing Diamond v1/v2 safetensors directory, plus optional INT4 ``g=64``
(``q - 8`` in ``[-8..+7]``) ``token_embd`` (675.4 MB vs 1,311.1 MB I8G64).

Zero third-party dependencies for pure-Python metadata, codecs, ``--self-test``,
``--dry-run``, and small synthetic fixtures.  When ``numpy`` is installed, 27B
tile packing automatically uses the vectorized NumPy path (bit-exact with the
pure-stdlib reference).

Emitted pre-packed RD32 tile tensors (GGUF ``blk.<L>.*`` canonical layout,
``TFLAG_HF_VPERM == 0``):
  - ``*.i3g128`` (``QT_I3G128_RD32``, qtype=124): ``U8 [M//32, K//256, 3200]``
      3.125 bpw (exact half of V100-FP6's 6,400 B tile, 128 B aligned).
      8 sub-tiles x (256 B ``lo2`` + 128 B ``hi1``) + 128 B IEEE FP16 scales (g=128).
  - ``*.i4g64``  (``QT_I4G64_RD32``,  qtype=125): ``U8 [M//32, K//256, 4352]``
      4.250 bpw (256 B aligned).
      8 sub-tiles x 512 B ``q4`` + 256 B IEEE FP16 scales (g=64).

Header ``__metadata__`` sets ``format_version = "diamond-vfp6-v3"`` and inherits
``i8g64_scale_shift`` / ``i8g64_v2_offset_binary`` from the donor checkpoint so
``safetensors_vfp6.asm`` drives spliced I8G64 ``lm_head`` / ``embed`` with exact
v1 or v2 scale semantics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import mmap
import os
from pathlib import Path
import re
import shutil
import struct
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Format & Tile Constants
# ---------------------------------------------------------------------------
VFP6_FORMAT_V1 = "diamond-vfp6-v1"
VFP6_FORMAT_V2 = "diamond-vfp6-v2"
VFP6_FORMAT_V3 = "diamond-vfp6-v3"

QT_I3G128_RD32 = 124
QT_I4G64_RD32 = 125

I3G128_GROUP_SIZE = 128
I4G64_GROUP_SIZE = 64
TILE_ROWS = 32
TILE_COLS = 256
I3G128_TILE_BYTES = 3200   # 8 * (256 lo2 + 128 hi1) + 2 * 64 scales = 25 * 128 B
I4G64_TILE_BYTES = 4352    # 8 * 512 q4 + 4 * 64 scales = 17 * 256 B
VFP6_TILE_BYTES = 6400     # 6.250 bpw
I8G64_TILE_BYTES = 8448    # 8.250 bpw

FP16_BIAS_1024_BITS = 0x6400     # +1024.0h
FP16_NEG_1028_BITS = 0xE404      # -1028.0h -> (0x6400 | q) + (-1028.0h) = q - 4
FP16_NEG_1032_BITS = 0xE408      # -1032.0h -> (0x6400 | q) + (-1032.0h) = q - 8
FP16_MIN_NORMAL = 2.0 ** -14     # 6.103515625e-5
FP16_MAX_ROUND_FINITE = 65520.0  # RN-even threshold where |x| rounds to Inf

# Self-inverse RD32 warp row-to-slot bijection matching st_wrow_lut / DIA_CALC_WROW
WROW_LUT: Tuple[int, ...] = tuple(
    (r & 19) | ((r & 4) << 1) | ((r & 8) >> 1) for r in range(32)
)

# GDN 48-head HF -> GGUF canonical V-head order (6 blocks of 8 heads = 6 x 1024 dims).
# Under TP=2, G0 selects blocks {0, 2, 4} and G1 selects {1, 3, 5}, matching
# safetensors_vfp6.asm's st_hfv_lut on both ranks identically.
ST_HFV_LUT: Tuple[int, ...] = (
    0, 3, 6, 9, 12, 15, 18, 21,
    1, 4, 7, 10, 13, 16, 19, 22,
    2, 5, 8, 11, 14, 17, 20, 23,
)
GGUF_VHEAD_ORDER: Tuple[int, ...] = tuple(
    k * 3 + g for g in range(3) for k in range(16)
)
GDN_NUM_VHEADS = 48
GDN_HEAD_DIM = 128

# Qwen3.8-27B text architecture constants
NUM_LAYERS = 64
HIDDEN_SIZE = 5120
INTERMEDIATE_SIZE = 17408
VOCAB_SIZE = 248320
MISC_BF16_BYTES_PER_GPU_EST = 26_238_464  # ~52.48 MB total text norms/GDN side tensors

PROFILES: Tuple[str, ...] = ("s0", "s1a", "s1", "s2a", "s2b")

DEFAULT_BASE_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_SOURCE_QUANT = "ISTA-DASLab/Qwen3.8-27B-3Bit-GSQ"

# Sidecar files copied verbatim from donor checkpoint directory if present
SIDECAR_FILES: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "quantize_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "kv_v_center.safetensors",
    "dlsa_router.safetensors",
)

# Canonical backbone linear tensor spec:
#   slot_tag -> (layer_kind, gguf_stem, hf_stem, rows, cols, vperm_kind)
#   layer_kind in {"gdn", "attn", "all"}
#   vperm_kind in {"none", "qkv_rows", "rows", "cols"}
LINEAR_SLOT_SPECS: Dict[str, Tuple[str, str, str, int, int, str]] = {
    "attn_qkv": ("gdn", "attn_qkv.weight", "linear_attn.in_proj_qkv", 10240, 5120, "qkv_rows"),
    "attn_gate": ("gdn", "attn_gate.weight", "linear_attn.in_proj_z", 6144, 5120, "rows"),
    "ssm_out": ("gdn", "ssm_out.weight", "linear_attn.out_proj", 5120, 6144, "cols"),
    "attn_q": ("attn", "attn_q.weight", "self_attn.q_proj", 12288, 5120, "none"),
    "attn_k": ("attn", "attn_k.weight", "self_attn.k_proj", 1024, 5120, "none"),
    "attn_v": ("attn", "attn_v.weight", "self_attn.v_proj", 1024, 5120, "none"),
    "attn_output": ("attn", "attn_output.weight", "self_attn.o_proj", 5120, 6144, "none"),
    "ffn_gate": ("all", "ffn_gate.weight", "mlp.gate_proj", 17408, 5120, "none"),
    "ffn_up": ("all", "ffn_up.weight", "mlp.up_proj", 17408, 5120, "none"),
    "ffn_down": ("all", "ffn_down.weight", "mlp.down_proj", 5120, 17408, "none"),
}

# Suffixes attached to tensor bases in Diamond v1/v2 or compressed-tensors checkpoints
_COMP_SUFFIXES: Tuple[str, ...] = (
    ".weight_packed",
    ".weight_scale",
    ".weight_shape",
    ".weight_zero_point",
    ".i3g128",
    ".i4g64",
    ".vfp6",
    ".i8g64",
    ".qweight",
    ".scales",
    ".lo4",
    ".hi2",
    ".q8",
)

_LAYER_STEM_TO_SLOT: Dict[str, str] = {
    "attn_qkv.weight": "attn_qkv",
    "linear_attn.in_proj_qkv.weight": "attn_qkv",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "attn_gate.weight": "attn_gate",
    "linear_attn.in_proj_z.weight": "attn_gate",
    "linear_attn.in_proj_z": "attn_gate",
    "ssm_out.weight": "ssm_out",
    "linear_attn.out_proj.weight": "ssm_out",
    "linear_attn.out_proj": "ssm_out",
    "attn_q.weight": "attn_q",
    "self_attn.q_proj.weight": "attn_q",
    "self_attn.q_proj": "attn_q",
    "attn_k.weight": "attn_k",
    "self_attn.k_proj.weight": "attn_k",
    "self_attn.k_proj": "attn_k",
    "attn_v.weight": "attn_v",
    "self_attn.v_proj.weight": "attn_v",
    "self_attn.v_proj": "attn_v",
    "attn_output.weight": "attn_output",
    "self_attn.o_proj.weight": "attn_output",
    "self_attn.o_proj": "attn_output",
    "ffn_gate.weight": "ffn_gate",
    "mlp.gate_proj.weight": "ffn_gate",
    "mlp.gate_proj": "ffn_gate",
    "ffn_up.weight": "ffn_up",
    "mlp.up_proj.weight": "ffn_up",
    "mlp.up_proj": "ffn_up",
    "ffn_down.weight": "ffn_down",
    "mlp.down_proj.weight": "ffn_down",
    "mlp.down_proj": "ffn_down",
    # Fused GDN QKVZ in Diamond v1/v2 donors (replaced by separate INT3 attn_qkv + attn_gate)
    "linear_attn.in_proj_qkvz.weight": "_fused_qkvz",
    "linear_attn.in_proj_qkvz": "_fused_qkvz",
}

_GLOBAL_EMBD_BASES: Set[str] = {
    "token_embd.weight",
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "model.embed_tokens",
    "model.language_model.embed_tokens",
}

_GLOBAL_LMHEAD_BASES: Set[str] = {
    "output.weight",
    "lm_head.weight",
    "lm_head",
}

_LAYER_KEY_RE = re.compile(
    r"^(?:blk|model\.layers|model\.language_model\.layers)\.(\d+)\.(.+)$"
)

_DTYPE_ITEMSIZE: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}


# ---------------------------------------------------------------------------
# Scale Audit & IEEE-754 Bit-Exact Helpers (Pure Python Stdlib)
# ---------------------------------------------------------------------------
@dataclass
class ScaleAuditStats:
    total_scales: int = 0
    nonzero_min: float = math.inf
    nonzero_max: float = 0.0
    below_fp16_min_normal: int = 0
    zero_count: int = 0

    def update_one(self, val: float) -> None:
        self.total_scales += 1
        av = abs(val)
        if av == 0.0:
            self.zero_count += 1
            return
        if av < self.nonzero_min:
            self.nonzero_min = av
        if av > self.nonzero_max:
            self.nonzero_max = av
        if av < FP16_MIN_NORMAL:
            self.below_fp16_min_normal += 1

    def merge(self, other: "ScaleAuditStats") -> None:
        self.total_scales += other.total_scales
        self.zero_count += other.zero_count
        self.below_fp16_min_normal += other.below_fp16_min_normal
        if other.nonzero_min < self.nonzero_min:
            self.nonzero_min = other.nonzero_min
        if other.nonzero_max > self.nonzero_max:
            self.nonzero_max = other.nonzero_max


def bf16_bits_to_f32(bits: int) -> float:
    """Convert IEEE bfloat16 uint16 to exact float32 value."""
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def f32_to_bf16_bits(val: float) -> int:
    """Round-to-nearest-even float32 -> bfloat16 uint16."""
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def f16_bits_to_f32(bits: int) -> float:
    """Convert IEEE-754 binary16 uint16 (including subnormals) to exact Python float."""
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_f16_bits_strict(val: float, ctx: str = "") -> int:
    """Convert finite float to IEEE-754 binary16 uint16 (RN-even); reject NaN/Inf/overflow."""
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"non-finite scale ({val!r}){' in ' + ctx if ctx else ''}")
    if abs(val) >= FP16_MAX_ROUND_FINITE:
        raise ValueError(f"FP16 scale overflow ({val!r}){' in ' + ctx if ctx else ''}")
    if abs(val) > 65504.0:
        val = math.copysign(65504.0, val)
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_add_bits(a_bits: int, b_bits: int) -> int:
    """IEEE-754 binary16 RN-even addition (matches non-FTZ SM70 HADD2)."""
    s = f16_bits_to_f32(a_bits) + f16_bits_to_f32(b_bits)
    if math.isnan(s):
        return 0x7E00
    if math.isinf(s) or abs(s) >= FP16_MAX_ROUND_FINITE:
        return 0xFC00 if math.copysign(1.0, s) < 0.0 else 0x7C00
    if abs(s) > 65504.0:
        s = math.copysign(65504.0, s)
    return struct.unpack("<H", struct.pack("<e", s))[0]


def f16_mul_bits(a_bits: int, b_bits: int) -> int:
    """IEEE-754 binary16 RN-even multiply preserving subnormals (non-FTZ SM70 HMUL2)."""
    p = f16_bits_to_f32(a_bits) * f16_bits_to_f32(b_bits)
    if math.isnan(p):
        return 0x7E00
    if math.isinf(p) or abs(p) >= FP16_MAX_ROUND_FINITE:
        return 0xFC00 if math.copysign(1.0, p) < 0.0 else 0x7C00
    if abs(p) > 65504.0:
        p = math.copysign(65504.0, p)
    return struct.unpack("<H", struct.pack("<e", p))[0]


def ref_unpack_i3_f16_bits(q: int, sc_u16: int) -> int:
    """Exact SM70 DV3_I3G128_UNPACK_TO_R32 scalar reference: ((0x6400 | q) - 1028.0h) * sc."""
    assert 0 <= q <= 7
    biased = FP16_BIAS_1024_BITS | q
    q_f16 = f16_add_bits(biased, FP16_NEG_1028_BITS)
    return f16_mul_bits(q_f16, sc_u16)


def ref_unpack_i4_f16_bits(q: int, sc_u16: int) -> int:
    """Exact SM70 k_embed_i4g64_batch_q38 scalar reference: ((0x6400 | q) - 1032.0h) * sc."""
    assert 0 <= q <= 15
    biased = FP16_BIAS_1024_BITS | q
    q_f16 = f16_add_bits(biased, FP16_NEG_1032_BITS)
    return f16_mul_bits(q_f16, sc_u16)


def w_row_slot(r: int) -> int:
    """Self-inverse RD32 row-to-slot mapping (0..31 -> 0..31)."""
    return WROW_LUT[r & 31]


# ---------------------------------------------------------------------------
# LSB Bitstream Codecs (compressed-tensors pack-quantized)
# ---------------------------------------------------------------------------
def pack_lsb_3bit_row(codes: Sequence[int]) -> bytes:
    """Pack ``K`` (multiple of 8) 3-bit codes [0..7] into ``K*3//8`` bytes (3 B -> 8 vals)."""
    k = len(codes)
    if k % 8 != 0:
        raise ValueError(f"K={k} must be a multiple of 8 for 3-bit LSB packing")
    out = bytearray((k * 3) // 8)
    j = 0
    for i in range(0, k, 8):
        v = (
            ((codes[i + 0] & 7) << 0)
            | ((codes[i + 1] & 7) << 3)
            | ((codes[i + 2] & 7) << 6)
            | ((codes[i + 3] & 7) << 9)
            | ((codes[i + 4] & 7) << 12)
            | ((codes[i + 5] & 7) << 15)
            | ((codes[i + 6] & 7) << 18)
            | ((codes[i + 7] & 7) << 21)
        )
        out[j] = v & 0xFF
        out[j + 1] = (v >> 8) & 0xFF
        out[j + 2] = (v >> 16) & 0xFF
        j += 3
    return bytes(out)


def unpack_lsb_3bit_row(raw: bytes | memoryview, k: int) -> List[int]:
    """Unpack ``K*3//8`` little-endian bytes (3 B -> 8 x 3-bit codes in [0..7])."""
    if k % 8 != 0:
        raise ValueError(f"K={k} must be a multiple of 8")
    expected = (k * 3) // 8
    if len(raw) != expected:
        raise ValueError(f"expected {expected} packed bytes for K={k}, got {len(raw)}")
    out = [0] * k
    oi = 0
    for j in range(0, expected, 3):
        v = raw[j] | (raw[j + 1] << 8) | (raw[j + 2] << 16)
        out[oi + 0] = (v >> 0) & 7
        out[oi + 1] = (v >> 3) & 7
        out[oi + 2] = (v >> 6) & 7
        out[oi + 3] = (v >> 9) & 7
        out[oi + 4] = (v >> 12) & 7
        out[oi + 5] = (v >> 15) & 7
        out[oi + 6] = (v >> 18) & 7
        out[oi + 7] = (v >> 21) & 7
        oi += 8
    return out


def pack_lsb_4bit_row(codes: Sequence[int]) -> bytes:
    """Pack ``K`` (even) 4-bit codes [0..15] into ``K//2`` bytes (low nibble = even col)."""
    k = len(codes)
    if k % 2 != 0:
        raise ValueError(f"K={k} must be even for 4-bit LSB packing")
    out = bytearray(k // 2)
    for j in range(0, k, 2):
        out[j >> 1] = (codes[j] & 0xF) | ((codes[j + 1] & 0xF) << 4)
    return bytes(out)


def unpack_lsb_4bit_row(raw: bytes | memoryview, k: int) -> List[int]:
    """Unpack ``K//2`` little-endian bytes (low nibble = even col, high = odd col)."""
    if k % 2 != 0:
        raise ValueError(f"K={k} must be even")
    expected = k // 2
    if len(raw) != expected:
        raise ValueError(f"expected {expected} packed bytes for K={k}, got {len(raw)}")
    out = [0] * k
    for j, b in enumerate(raw):
        out[j * 2] = b & 0xF
        out[j * 2 + 1] = (b >> 4) & 0xF
    return out


# ---------------------------------------------------------------------------
# Pure-Stdlib RD32 Tile Codecs (QT_I3G128_RD32 & QT_I4G64_RD32)
# ---------------------------------------------------------------------------
def pack_i3g128_rd32_tile(
    q_rows: Sequence[Sequence[int]],
    sc_u16_rows: Sequence[Sequence[int]],
) -> bytes:
    """Pack one [32 x 256] INT3 g=128 tile -> 3,200 B ``QT_I3G128_RD32``."""
    if len(q_rows) != 32 or len(sc_u16_rows) != 32:
        raise ValueError("tile requires exactly 32 rows")
    out = bytearray(I3G128_TILE_BYTES)
    for r in range(32):
        slot = WROW_LUT[r]
        qr = q_rows[r]
        sr = sc_u16_rows[r]
        if len(qr) != 256 or len(sr) != 2:
            raise ValueError("tile row requires 256 codes and 2 scales")
        for sub in range(8):
            k0 = sub * 32
            lo2_lo = 0
            lo2_hi = 0
            hi1 = 0
            for p in range(8):
                qe = qr[k0 + p * 2] & 7
                qo = qr[k0 + p * 2 + 1] & 7
                lo2_lo |= (qe & 3) << (p * 2)
                lo2_lo |= (qo & 3) << (16 + p * 2)
                hi1 |= ((qe >> 2) & 1) << p
                hi1 |= ((qo >> 2) & 1) << (16 + p)
            for p in range(8):
                qe = qr[k0 + 16 + p * 2] & 7
                qo = qr[k0 + 16 + p * 2 + 1] & 7
                lo2_hi |= (qe & 3) << (p * 2)
                lo2_hi |= (qo & 3) << (16 + p * 2)
                hi1 |= ((qe >> 2) & 1) << (8 + p)
                hi1 |= ((qo >> 2) & 1) << (24 + p)
            sbase = sub * 384
            struct.pack_into("<II", out, sbase + slot * 8, lo2_lo, lo2_hi)
            struct.pack_into("<I", out, sbase + 256 + slot * 4, hi1)
        struct.pack_into("<H", out, 3072 + slot * 2, sr[0] & 0xFFFF)
        struct.pack_into("<H", out, 3072 + 64 + slot * 2, sr[1] & 0xFFFF)
    return bytes(out)


def unpack_i3g128_rd32_tile(tile: bytes | memoryview) -> Tuple[List[List[int]], List[List[int]]]:
    """Unpack one 3,200 B ``QT_I3G128_RD32`` tile -> (q_rows[32][256], sc_u16_rows[32][2])."""
    if len(tile) != I3G128_TILE_BYTES:
        raise ValueError(f"expected {I3G128_TILE_BYTES} B tile, got {len(tile)}")
    q_rows = [[0] * 256 for _ in range(32)]
    sc_rows = [[0, 0] for _ in range(32)]
    for r in range(32):
        slot = WROW_LUT[r]
        qr = q_rows[r]
        for sub in range(8):
            sbase = sub * 384
            lo2_lo, lo2_hi = struct.unpack_from("<II", tile, sbase + slot * 8)
            (hi1,) = struct.unpack_from("<I", tile, sbase + 256 + slot * 4)
            k0 = sub * 32
            for p in range(8):
                qr[k0 + p * 2] = ((lo2_lo >> (p * 2)) & 3) | (((hi1 >> p) & 1) << 2)
                qr[k0 + p * 2 + 1] = ((lo2_lo >> (16 + p * 2)) & 3) | (((hi1 >> (16 + p)) & 1) << 2)
            for p in range(8):
                qr[k0 + 16 + p * 2] = ((lo2_hi >> (p * 2)) & 3) | (((hi1 >> (8 + p)) & 1) << 2)
                qr[k0 + 16 + p * 2 + 1] = (
                    ((lo2_hi >> (16 + p * 2)) & 3) | (((hi1 >> (24 + p)) & 1) << 2)
                )
        sc_rows[r][0] = struct.unpack_from("<H", tile, 3072 + slot * 2)[0]
        sc_rows[r][1] = struct.unpack_from("<H", tile, 3072 + 64 + slot * 2)[0]
    return q_rows, sc_rows


def pack_i3g128_rd32_matrix(
    q_rows: Sequence[Sequence[int]],
    sc_u16_rows: Sequence[Sequence[int]],
    m: int,
    k: int,
) -> bytes:
    """Pack [m, k] INT3 codes + [m, k//128] FP16 u16 scales -> ``[m//32, k//256, 3200]`` bytes."""
    if m % 32 != 0 or k % 256 != 0:
        raise ValueError(f"shape [{m}, {k}] must be divisible by [32, 256]")
    n_mt = m // 32
    n_sb = k // 256
    out = bytearray(n_mt * n_sb * I3G128_TILE_BYTES)
    pos = 0
    for mt in range(n_mt):
        r0 = mt * 32
        for sb in range(n_sb):
            k0 = sb * 256
            g0 = sb * 2
            tile = pack_i3g128_rd32_tile(
                [q_rows[r0 + r][k0 : k0 + 256] for r in range(32)],
                [sc_u16_rows[r0 + r][g0 : g0 + 2] for r in range(32)],
            )
            out[pos : pos + I3G128_TILE_BYTES] = tile
            pos += I3G128_TILE_BYTES
    return bytes(out)


def pack_i4g64_rd32_tile(
    q_rows: Sequence[Sequence[int]],
    sc_u16_rows: Sequence[Sequence[int]],
) -> bytes:
    """Pack one [32 x 256] INT4 g=64 tile -> 4,352 B ``QT_I4G64_RD32``."""
    if len(q_rows) != 32 or len(sc_u16_rows) != 32:
        raise ValueError("tile requires exactly 32 rows")
    out = bytearray(I4G64_TILE_BYTES)
    for r in range(32):
        slot = WROW_LUT[r]
        qr = q_rows[r]
        sr = sc_u16_rows[r]
        if len(qr) != 256 or len(sr) != 4:
            raise ValueError("tile row requires 256 codes and 4 scales")
        for sub in range(8):
            sbase = sub * 512 + slot * 16
            for chunk in range(4):
                k0 = sub * 32 + chunk * 8
                w = 0
                for p in range(4):
                    w |= (qr[k0 + p * 2] & 0xF) << (p * 4)
                    w |= (qr[k0 + p * 2 + 1] & 0xF) << (16 + p * 4)
                struct.pack_into("<I", out, sbase + chunk * 4, w)
        for grp in range(4):
            struct.pack_into("<H", out, 4096 + grp * 64 + slot * 2, sr[grp] & 0xFFFF)
    return bytes(out)


def unpack_i4g64_rd32_tile(tile: bytes | memoryview) -> Tuple[List[List[int]], List[List[int]]]:
    """Unpack one 4,352 B ``QT_I4G64_RD32`` tile -> (q_rows[32][256], sc_u16_rows[32][4])."""
    if len(tile) != I4G64_TILE_BYTES:
        raise ValueError(f"expected {I4G64_TILE_BYTES} B tile, got {len(tile)}")
    q_rows = [[0] * 256 for _ in range(32)]
    sc_rows = [[0, 0, 0, 0] for _ in range(32)]
    for r in range(32):
        slot = WROW_LUT[r]
        qr = q_rows[r]
        for sub in range(8):
            sbase = sub * 512 + slot * 16
            for chunk in range(4):
                (w,) = struct.unpack_from("<I", tile, sbase + chunk * 4)
                k0 = sub * 32 + chunk * 8
                for p in range(4):
                    qr[k0 + p * 2] = (w >> (p * 4)) & 0xF
                    qr[k0 + p * 2 + 1] = (w >> (16 + p * 4)) & 0xF
        for grp in range(4):
            sc_rows[r][grp] = struct.unpack_from("<H", tile, 4096 + grp * 64 + slot * 2)[0]
    return q_rows, sc_rows


def pack_i4g64_rd32_matrix(
    q_rows: Sequence[Sequence[int]],
    sc_u16_rows: Sequence[Sequence[int]],
    m: int,
    k: int,
) -> bytes:
    """Pack [m, k] INT4 codes + [m, k//64] FP16 u16 scales -> ``[m//32, k//256, 4352]`` bytes."""
    if m % 32 != 0 or k % 256 != 0:
        raise ValueError(f"shape [{m}, {k}] must be divisible by [32, 256]")
    n_mt = m // 32
    n_sb = k // 256
    out = bytearray(n_mt * n_sb * I4G64_TILE_BYTES)
    pos = 0
    for mt in range(n_mt):
        r0 = mt * 32
        for sb in range(n_sb):
            k0 = sb * 256
            g0 = sb * 4
            tile = pack_i4g64_rd32_tile(
                [q_rows[r0 + r][k0 : k0 + 256] for r in range(32)],
                [sc_u16_rows[r0 + r][g0 : g0 + 4] for r in range(32)],
            )
            out[pos : pos + I4G64_TILE_BYTES] = tile
            pos += I4G64_TILE_BYTES
    return bytes(out)


# ---------------------------------------------------------------------------
# Fast Optional NumPy Vectorized Packers (bit-exact with pure-stdlib codecs)
# ---------------------------------------------------------------------------
def _try_import_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
        return np
    except ImportError:
        return None


def _pack_i3g128_rd32_numpy(np: Any, raw_q_bytes: memoryview, sc_u16: Any, m: int, k: int) -> bytes:
    """Vectorized [m, k*3//8] LSB 3-bit + [m, k//128] u16 -> [m//32, k//256, 3200] bytes."""
    n_mt = m // 32
    n_sb = k // 256
    b = np.frombuffer(raw_q_bytes, dtype=np.uint8).reshape(m, k // 8, 3).astype(np.uint32)
    v24 = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
    shifts = np.arange(0, 24, 3, dtype=np.uint32)
    q = ((v24[:, :, None] >> shifts[None, None, :]) & 7).astype(np.uint8).reshape(m, k)

    # Reorder 32 rows inside each tile into RD32 slot order (WROW_LUT is self-inverse).
    wrow = np.array(WROW_LUT, dtype=np.intp)
    qt = q.reshape(n_mt, 32, n_sb, 8, 32)[:, wrow, :, :, :]  # [n_mt, slot, n_sb, sub, 32]
    qt = qt.transpose(0, 2, 3, 1, 4)                          # [n_mt, n_sb, sub, slot, 32]

    lo2_bits = (qt & 3).astype(np.uint32)
    hi1_bits = ((qt >> 2) & 1).astype(np.uint32)

    s_even_lo = np.arange(0, 16, 2, dtype=np.uint32)
    s_odd_lo = s_even_lo + 16
    lo2_lo = np.bitwise_or.reduce(
        (lo2_bits[..., 0:16:2] << s_even_lo) | (lo2_bits[..., 1:16:2] << s_odd_lo),
        axis=-1,
    )
    lo2_hi = np.bitwise_or.reduce(
        (lo2_bits[..., 16:32:2] << s_even_lo) | (lo2_bits[..., 17:32:2] << s_odd_lo),
        axis=-1,
    )
    s_even_hi = np.arange(0, 16, dtype=np.uint32)
    s_odd_hi = s_even_hi + 16
    hi1 = np.bitwise_or.reduce(
        (hi1_bits[..., 0:32:2] << s_even_hi) | (hi1_bits[..., 1:32:2] << s_odd_hi),
        axis=-1,
    )

    out = np.empty((n_mt, n_sb, I3G128_TILE_BYTES), dtype=np.uint8)
    sub_view = out[:, :, :3072].reshape(n_mt, n_sb, 8, 384)
    lo2_pair = np.ascontiguousarray(np.stack((lo2_lo, lo2_hi), axis=-1), dtype="<u4")
    sub_view[:, :, :, :256] = lo2_pair.view(np.uint8).reshape(n_mt, n_sb, 8, 256)
    hi1_c = np.ascontiguousarray(hi1, dtype="<u4")
    sub_view[:, :, :, 256:384] = hi1_c.view(np.uint8).reshape(n_mt, n_sb, 8, 128)

    st = np.ascontiguousarray(
        sc_u16.reshape(n_mt, 32, n_sb, 2)[:, wrow, :, :].transpose(0, 2, 3, 1),
        dtype="<u2",
    )
    out[:, :, 3072:3200] = st.view(np.uint8).reshape(n_mt, n_sb, 128)
    return out.tobytes()


def _pack_i4g64_rd32_numpy(np: Any, raw_q_bytes: memoryview, sc_u16: Any, m: int, k: int) -> bytes:
    """Vectorized [m, k//2] LSB 4-bit + [m, k//64] u16 -> [m//32, k//256, 4352] bytes."""
    n_mt = m // 32
    n_sb = k // 256
    raw = np.frombuffer(raw_q_bytes, dtype=np.uint8).reshape(m, k // 2)
    wrow = np.array(WROW_LUT, dtype=np.intp)
    # 16 packed bytes = 32 4-bit weights per sub-tile = 4 chunks x 4 bytes (8 weights)
    rt = raw.reshape(n_mt, 32, n_sb, 8, 4, 4)[:, wrow, :, :, :, :]
    rt = rt.transpose(0, 2, 3, 1, 4, 5).astype(np.uint32)  # [n_mt, n_sb, sub, slot, chunk, 4]
    ev = rt & 0xF
    od = (rt >> 4) & 0xF
    sh = np.array([0, 4, 8, 12], dtype=np.uint32)
    q4 = np.bitwise_or.reduce((ev << sh) | (od << (sh + 16)), axis=-1)

    out = np.empty((n_mt, n_sb, I4G64_TILE_BYTES), dtype=np.uint8)
    out[:, :, :4096] = np.ascontiguousarray(q4, dtype="<u4").view(np.uint8).reshape(
        n_mt, n_sb, 4096
    )
    st = np.ascontiguousarray(
        sc_u16.reshape(n_mt, 32, n_sb, 4)[:, wrow, :, :].transpose(0, 2, 3, 1),
        dtype="<u2",
    )
    out[:, :, 4096:4352] = st.view(np.uint8).reshape(n_mt, n_sb, 256)
    return out.tobytes()


def _scales_bytes_to_f16_u16_numpy(
    np: Any, raw: memoryview, dtype: str, rows: int, cols: int, ctx: str
) -> Tuple[Any, ScaleAuditStats]:
    """Decode BF16/F16/F32 scale bytes -> little-endian uint16 FP16 array + strict audit."""
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(rows, cols)
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        f16 = np.frombuffer(raw, dtype="<f2").reshape(rows, cols)
        f32 = f16.astype(np.float32)
    elif dtype == "F32":
        f32 = np.frombuffer(raw, dtype="<f4").reshape(rows, cols)
    else:
        raise ValueError(f"unsupported scale dtype {dtype!r} in {ctx}")

    if not bool(np.all(np.isfinite(f32))):
        raise ValueError(f"non-finite scale detected in {ctx}")
    af = np.abs(f32)
    max_v = float(af.max()) if af.size else 0.0
    if max_v >= FP16_MAX_ROUND_FINITE:
        raise ValueError(f"FP16 scale overflow ({max_v}) in {ctx}")

    nz = af > 0.0
    stats = ScaleAuditStats(
        total_scales=int(af.size),
        nonzero_min=float(af[nz].min()) if bool(np.any(nz)) else math.inf,
        nonzero_max=max_v,
        below_fp16_min_normal=int(np.count_nonzero(nz & (af < FP16_MIN_NORMAL))),
        zero_count=int(af.size - int(np.count_nonzero(nz))),
    )
    if dtype == "F16":
        sc_u16 = np.frombuffer(raw, dtype="<u2").reshape(rows, cols).copy()
    else:
        clamped = np.clip(f32, -65504.0, 65504.0)
        sc_u16 = clamped.astype("<f2").view("<u2")
    return sc_u16, stats


def _scales_bytes_to_f16_u16_py(
    raw: memoryview, dtype: str, rows: int, cols: int, ctx: str
) -> Tuple[List[List[int]], ScaleAuditStats]:
    """Pure-Python fallback for BF16/F16/F32 scale conversion + strict validation."""
    n = rows * cols
    stats = ScaleAuditStats()
    flat = [0] * n
    if dtype == "BF16":
        vals = struct.unpack(f"<{n}H", raw)
        for i, b in enumerate(vals):
            v = bf16_bits_to_f32(b)
            flat[i] = f32_to_f16_bits_strict(v, ctx)
            stats.update_one(v)
    elif dtype == "F16":
        vals = struct.unpack(f"<{n}H", raw)
        for i, b in enumerate(vals):
            v = f16_bits_to_f32(b)
            _ = f32_to_f16_bits_strict(v, ctx)
            flat[i] = b
            stats.update_one(v)
    elif dtype == "F32":
        vals = struct.unpack(f"<{n}f", raw)
        for i, v in enumerate(vals):
            flat[i] = f32_to_f16_bits_strict(v, ctx)
            stats.update_one(v)
    else:
        raise ValueError(f"unsupported scale dtype {dtype!r} in {ctx}")
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)], stats


# ---------------------------------------------------------------------------
# Splice Profiles & VRAM Estimator
# ---------------------------------------------------------------------------
def build_promoted_set(profile: str, num_layers: int = NUM_LAYERS) -> Set[Tuple[int, str]]:
    """Return exact set of ``(layer_idx, slot_tag)`` promoted to V100-FP6 (E2M3 g=64).

    Profiles (all pair with lossless ``I8G64`` ``lm_head`` spliced from donor):
      - ``s0`` :   0 backbone tensors (0.00M params)  — speed tier
      - ``s1a``:  48 backbone tensors (671.09M params) — 16x attn_k, 16x attn_v,
                                                          L48..63 attn_output (4) + ssm_out (12)
      - ``s1`` :  96 backbone tensors (2,181.04M)      — all 16x attn_k/v/output + 48x ssm_out
      - ``s2a``: 112 backbone tensors (3,607.10M)      — s1 + L48..63 16x ffn_down
      - ``s2b``: 128 backbone tensors (4,613.73M)      — s2a + 16x attn_q (quality sweet-spot)
    """
    p = profile.lower()
    if p not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    out: Set[Tuple[int, str]] = set()
    if p == "s0":
        return out
    attn_layers = [l for l in range(num_layers) if l % 4 == 3]
    gdn_layers = [l for l in range(num_layers) if l % 4 != 3]
    late_start = max(0, num_layers - 16)
    for l in attn_layers:
        out.add((l, "attn_k"))
        out.add((l, "attn_v"))
    if p == "s1a":
        for l in range(late_start, num_layers):
            out.add((l, "attn_output" if l % 4 == 3 else "ssm_out"))
        return out
    for l in attn_layers:
        out.add((l, "attn_output"))
    for l in gdn_layers:
        out.add((l, "ssm_out"))
    if p == "s1":
        return out
    for l in range(late_start, num_layers):
        out.add((l, "ffn_down"))
    if p == "s2a":
        return out
    for l in attn_layers:
        out.add((l, "attn_q"))
    return out


def iter_expected_backbone_slots(num_layers: int = NUM_LAYERS) -> List[Tuple[int, str]]:
    """Return all 400 canonical Qwen3.8-27B linear backbone ``(layer, slot_tag)`` tuples."""
    res: List[Tuple[int, str]] = []
    for l in range(num_layers):
        is_attn = (l % 4 == 3)
        if is_attn:
            tags = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
        else:
            tags = ("attn_qkv", "attn_gate", "ssm_out", "ffn_gate", "ffn_up", "ffn_down")
        for t in tags:
            res.append((l, t))
    return res


def compute_vram_estimate(
    profile: str,
    embed_mode: str = "i4g64",
    head_mode: str = "i8g64",
    embed_host: bool = False,
) -> Dict[str, Any]:
    """Compute exact checkpoint & Dual-V100 TP=2 per-GPU weight byte footprints.

    Note: In ``safetensors_vfp6.asm`` (``_st_slot_shard_mode``), ``token_embd`` uses
    ``SH_FULL`` (replicated on both GPUs in VRAM when ``embed_host=False``, or a single
    pinned host allocation with ``0 B`` VRAM/GPU when ``embed_host=True``), while
    ``lm_head`` and all 400 linear backbone projections are sharded 50/50 across TP=2.
    """
    if embed_mode not in ("i4g64", "i8g64"):
        raise ValueError(f"unsupported embed_mode {embed_mode!r}")
    if head_mode != "i8g64":
        raise ValueError(f"unsupported head_mode {head_mode!r}; engine requires 'i8g64'")

    promoted = build_promoted_set(profile)
    bb_i3_bytes = 0
    bb_fp6_bytes = 0
    bb_params = 0
    promo_params = 0
    for l, tag in iter_expected_backbone_slots():
        _, _, _, r, c, _ = LINEAR_SLOT_SPECS[tag]
        tiles = (r // TILE_ROWS) * (c // TILE_COLS)
        params = r * c
        bb_params += params
        if (l, tag) in promoted:
            bb_fp6_bytes += tiles * VFP6_TILE_BYTES
            promo_params += params
        else:
            bb_i3_bytes += tiles * I3G128_TILE_BYTES

    vocab_tiles = (VOCAB_SIZE // TILE_ROWS) * (HIDDEN_SIZE // TILE_COLS)
    embd_tile_b = I4G64_TILE_BYTES if embed_mode == "i4g64" else I8G64_TILE_BYTES
    embd_bytes_ckpt = vocab_tiles * embd_tile_b
    lmhead_bytes_ckpt = vocab_tiles * I8G64_TILE_BYTES
    misc_bytes_ckpt = MISC_BF16_BYTES_PER_GPU_EST * 2
    ckpt_total_bytes = bb_i3_bytes + bb_fp6_bytes + embd_bytes_ckpt + lmhead_bytes_ckpt + misc_bytes_ckpt

    embd_vram_per_gpu = 0 if embed_host else embd_bytes_ckpt
    per_gpu_vram_bytes = (
        (bb_i3_bytes + bb_fp6_bytes) // 2
        + lmhead_bytes_ckpt // 2
        + embd_vram_per_gpu
        + MISC_BF16_BYTES_PER_GPU_EST
    )
    total_params = bb_params + 2 * VOCAB_SIZE * HIDDEN_SIZE
    eff_bpw_ckpt = (ckpt_total_bytes * 8.0) / total_params

    return {
        "profile": profile.lower(),
        "embed_mode": embed_mode,
        "head_mode": head_mode,
        "embed_host": embed_host,
        "promoted_backbone_tensors": len(promoted),
        "int3_backbone_tensors": 400 - len(promoted),
        "promoted_backbone_params": promo_params,
        "promoted_backbone_params_m": round(promo_params / 1e6, 2),
        "backbone_int3_bytes": bb_i3_bytes,
        "backbone_vfp6_bytes": bb_fp6_bytes,
        "embed_bytes_ckpt": embd_bytes_ckpt,
        "lmhead_bytes_ckpt": lmhead_bytes_ckpt,
        "misc_bytes_est": misc_bytes_ckpt,
        "ckpt_total_bytes": ckpt_total_bytes,
        "ckpt_total_gb": round(ckpt_total_bytes / 1e9, 4),
        "per_gpu_vram_bytes": per_gpu_vram_bytes,
        "per_gpu_vram_gb": round(per_gpu_vram_bytes / 1e9, 4),
        "per_gpu_vram_gib": round(per_gpu_vram_bytes / (1024 ** 3), 4),
        "embed_host_ram_bytes": embd_bytes_ckpt if embed_host else 0,
        "eff_bpw_ckpt": round(eff_bpw_ckpt, 3),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Streaming Safetensors Reader & Sharded Writer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorLoc:
    shard_path: Path
    key: str
    dtype: str
    shape: Tuple[int, ...]
    data_start: int  # absolute file offset
    nbytes: int


def is_ignored_key(key: str) -> bool:
    """Skip MTP dangling/draft keys and vision encoder weights."""
    return (
        key.startswith("mtp.")
        or key.startswith("model.mtp.")
        or key.startswith("visual.")
        or key.startswith("model.visual.")
    )


def strip_component_suffix(key: str) -> Tuple[str, str]:
    """Split a tensor key into ``(base, suffix)`` for known quantization suffixes."""
    for suf in _COMP_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(suf)], suf
    return key, ""


def classify_canonical_slot(key: str) -> Tuple[Optional[int], Optional[str], str]:
    """Return ``(layer_or_minus1, slot_tag, comp_suffix)`` for linear/embed/lm_head keys.

    Returns ``(None, None, comp_suffix)`` for non-linear misc tensors (norms, GDN
    alpha/beta/conv1d/A_log/dt_bias, perm_to_vocab, etc.).
    """
    base, suf = strip_component_suffix(key)
    if base in _GLOBAL_EMBD_BASES:
        return -1, "embed", suf
    if base in _GLOBAL_LMHEAD_BASES:
        return -1, "lm_head", suf
    m = _LAYER_KEY_RE.match(base)
    if not m:
        return None, None, suf
    layer = int(m.group(1))
    stem = m.group(2)
    slot = _LAYER_STEM_TO_SLOT.get(stem)
    if slot is None:
        return None, None, suf
    return layer, slot, suf


def scan_safetensors_dir(
    path: Path,
) -> Tuple[Dict[str, TensorLoc], List[Dict[str, str]], Dict[str, int]]:
    """Read actual ``*.safetensors`` shard headers directly (ignores index.json)."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            p for p in path.iterdir()
            if p.is_file()
            and p.suffix == ".safetensors"
            and p.name not in ("kv_v_center.safetensors", "dlsa_router.safetensors")
        )
    else:
        raise FileNotFoundError(f"safetensors path not found: {path}")
    if not files:
        raise FileNotFoundError(f"no .safetensors shards found in {path}")

    index: Dict[str, TensorLoc] = {}
    metas: List[Dict[str, str]] = []
    skipped = {"mtp": 0, "visual": 0}
    for sp in files:
        fsize = sp.stat().st_size
        with sp.open("rb") as f:
            hdr_len_raw = f.read(8)
            if len(hdr_len_raw) != 8:
                raise ValueError(f"truncated safetensors header in {sp}")
            (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
            if hdr_len == 0 or 8 + hdr_len > fsize:
                raise ValueError(f"invalid header length {hdr_len} in {sp}")
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base_off = 8 + hdr_len
        meta = hdr.pop("__metadata__", None)
        metas.append({str(k): str(v) for k, v in meta.items()} if isinstance(meta, dict) else {})
        for k, info in hdr.items():
            if k.startswith("mtp.") or k.startswith("model.mtp."):
                skipped["mtp"] += 1
                continue
            if k.startswith("visual.") or k.startswith("model.visual."):
                skipped["visual"] += 1
                continue
            dtype = str(info["dtype"])
            shape = tuple(int(x) for x in info["shape"])
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            nbytes = off1 - off0
            if off0 < 0 or off1 < off0 or base_off + off1 > fsize:
                raise ValueError(f"out-of-bounds tensor {k!r} in {sp}")
            if dtype in _DTYPE_ITEMSIZE:
                prod = 1
                for d in shape:
                    prod *= d
                exp = prod * _DTYPE_ITEMSIZE[dtype]
                if nbytes != exp:
                    raise ValueError(f"size mismatch for {k!r} in {sp}: {nbytes} != {exp}")
            if k in index:
                raise ValueError(f"duplicate tensor key {k!r} across shards")
            index[k] = TensorLoc(sp, k, dtype, shape, base_off + off0, nbytes)
    return index, metas, skipped


def _read_tensor_bytes(loc: TensorLoc) -> bytes:
    with loc.shard_path.open("rb") as f:
        f.seek(loc.data_start)
        data = f.read(loc.nbytes)
    if len(data) != loc.nbytes:
        raise IOError(f"short read for {loc.key!r} from {loc.shard_path}")
    return data


class _PendingTensor:
    __slots__ = ("name", "dtype", "shape", "nbytes", "produce")

    def __init__(
        self,
        name: str,
        dtype: str,
        shape: Tuple[int, ...],
        nbytes: int,
        produce: Callable[[], bytes],
    ) -> None:
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.nbytes = nbytes
        self.produce = produce


def _write_single_shard(
    out_path: Path,
    items: Sequence[_PendingTensor],
    metadata: Dict[str, str],
) -> Dict[str, str]:
    header: Dict[str, Any] = {"__metadata__": dict(metadata)}
    cur = 0
    for it in items:
        header[it.name] = {
            "dtype": it.dtype,
            "shape": list(it.shape),
            "data_offsets": [cur, cur + it.nbytes],
        }
        cur += it.nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad
    weight_map: Dict[str, str] = {}
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for it in items:
            blob = it.produce()
            if len(blob) != it.nbytes:
                raise ValueError(
                    f"produced {len(blob)} B for {it.name!r}, planned {it.nbytes} B"
                )
            f.write(blob)
            weight_map[it.name] = out_path.name
    os.replace(tmp_path, out_path)
    return weight_map


def _copy_loc_streaming_bytes(loc: TensorLoc) -> bytes:
    with loc.shard_path.open("rb") as f:
        if loc.nbytes == 0:
            return b""
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return bytes(mm[loc.data_start : loc.data_start + loc.nbytes])


# ---------------------------------------------------------------------------
# GDN V-Head Permutations (HF -> GGUF Canonical Order)
# ---------------------------------------------------------------------------
def _permute_rows_bytes(raw: bytes, row_bytes: int, row_indices: Sequence[int]) -> bytes:
    out = bytearray(len(row_indices) * row_bytes)
    mv = memoryview(raw)
    for dst_r, src_r in enumerate(row_indices):
        s0 = src_r * row_bytes
        d0 = dst_r * row_bytes
        out[d0 : d0 + row_bytes] = mv[s0 : s0 + row_bytes]
    return bytes(out)


def _apply_vperm_i3_bytes(
    q_raw: bytes,
    sc_raw: bytes,
    sc_itemsize: int,
    m: int,
    k: int,
    vperm_kind: str,
    np: Any,
) -> Tuple[bytes, bytes]:
    """Permute 48 GDN V-heads (head_dim=128 == g=128) from HF to GGUF canonical order."""
    if vperm_kind == "none":
        return q_raw, sc_raw
    row_qb = (k * 3) // 8
    n_grp = k // I3G128_GROUP_SIZE
    row_sb = n_grp * sc_itemsize

    if vperm_kind == "rows":
        if m != GDN_NUM_VHEADS * GDN_HEAD_DIM:
            raise ValueError(f"vperm_kind='rows' expects M=6144, got {m}")
        if np is not None:
            perm = np.array(GGUF_VHEAD_ORDER, dtype=np.intp)
            qa = np.frombuffer(q_raw, dtype=np.uint8).reshape(48, 128, row_qb)[perm]
            sa = np.frombuffer(sc_raw, dtype=np.uint8).reshape(48, 128, row_sb)[perm]
            return qa.tobytes(), sa.tobytes()
        idx = [h * 128 + d for h in GGUF_VHEAD_ORDER for d in range(128)]
        return _permute_rows_bytes(q_raw, row_qb, idx), _permute_rows_bytes(sc_raw, row_sb, idx)

    if vperm_kind == "qkv_rows":
        if m != 4096 + GDN_NUM_VHEADS * GDN_HEAD_DIM:
            raise ValueError(f"vperm_kind='qkv_rows' expects M=10240, got {m}")
        qk_q_end = 4096 * row_qb
        qk_s_end = 4096 * row_sb
        v_q, v_s = _apply_vperm_i3_bytes(
            q_raw[qk_q_end:], sc_raw[qk_s_end:], sc_itemsize, 6144, k, "rows", np
        )
        return q_raw[:qk_q_end] + v_q, sc_raw[:qk_s_end] + v_s

    if vperm_kind == "cols":
        if k != GDN_NUM_VHEADS * GDN_HEAD_DIM:
            raise ValueError(f"vperm_kind='cols' expects K=6144, got {k}")
        # Each head is 128 cols = 48 packed bytes (exact!) and 1 scale group (g=128 == head_dim!).
        head_qb = (GDN_HEAD_DIM * 3) // 8  # 48 B
        if np is not None:
            perm = np.array(GGUF_VHEAD_ORDER, dtype=np.intp)
            qa = np.frombuffer(q_raw, dtype=np.uint8).reshape(m, 48, head_qb)[:, perm, :]
            sa = np.frombuffer(sc_raw, dtype=np.uint8).reshape(m, 48, sc_itemsize)[:, perm, :]
            return qa.tobytes(), sa.tobytes()
        q_out = bytearray(len(q_raw))
        s_out = bytearray(len(sc_raw))
        qmv = memoryview(q_raw)
        smv = memoryview(sc_raw)
        for r in range(m):
            qr0 = r * row_qb
            sr0 = r * row_sb
            for dh, sh in enumerate(GGUF_VHEAD_ORDER):
                q_out[qr0 + dh * head_qb : qr0 + (dh + 1) * head_qb] = qmv[
                    qr0 + sh * head_qb : qr0 + (sh + 1) * head_qb
                ]
                s_out[sr0 + dh * sc_itemsize : sr0 + (dh + 1) * sc_itemsize] = smv[
                    sr0 + sh * sc_itemsize : sr0 + (sh + 1) * sc_itemsize
                ]
        return bytes(q_out), bytes(s_out)

    raise ValueError(f"unknown vperm_kind {vperm_kind!r}")


# ---------------------------------------------------------------------------
# Tensor-Level Packers (compressed-tensors -> RD32 tile blob)
# ---------------------------------------------------------------------------
def _validate_packed_shape(loc: TensorLoc, m: int, expected_row_bytes: int) -> None:
    if loc.dtype not in ("U8", "I32", "U32"):
        raise ValueError(f"unsupported packed dtype {loc.dtype!r} for {loc.key!r}")
    if len(loc.shape) != 2 or loc.shape[0] != m:
        raise ValueError(f"unexpected packed shape {loc.shape} for {loc.key!r} (M={m})")
    item_b = _DTYPE_ITEMSIZE[loc.dtype]
    if loc.shape[1] * item_b != expected_row_bytes:
        raise ValueError(
            f"packed row bytes mismatch for {loc.key!r}: "
            f"{loc.shape[1]}*{item_b} != {expected_row_bytes}"
        )


def pack_gsq_i3g128_tensor(
    q_loc: TensorLoc,
    sc_loc: TensorLoc,
    m: int,
    k: int,
    vperm_kind: str,
    audit_accum: ScaleAuditStats,
) -> bytes:
    """Read one compressed-tensors INT3 g=128 pair and emit ``QT_I3G128_RD32`` bytes."""
    if m % TILE_ROWS != 0 or k % TILE_COLS != 0:
        raise ValueError(f"shape [{m}, {k}] must be divisible by [32, 256]")
    _validate_packed_shape(q_loc, m, (k * 3) // 8)
    n_grp = k // I3G128_GROUP_SIZE
    if len(sc_loc.shape) != 2 or sc_loc.shape != (m, n_grp):
        raise ValueError(
            f"scale shape mismatch for {sc_loc.key!r}: {sc_loc.shape} != ({m}, {n_grp})"
        )
    if sc_loc.dtype not in ("BF16", "F16", "F32"):
        raise ValueError(f"unsupported scale dtype {sc_loc.dtype!r} for {sc_loc.key!r}")

    np = _try_import_numpy()
    q_raw = _read_tensor_bytes(q_loc)
    sc_raw = _read_tensor_bytes(sc_loc)
    q_raw, sc_raw = _apply_vperm_i3_bytes(
        q_raw, sc_raw, _DTYPE_ITEMSIZE[sc_loc.dtype], m, k, vperm_kind, np
    )

    if np is not None:
        sc_u16, st = _scales_bytes_to_f16_u16_numpy(
            np, memoryview(sc_raw), sc_loc.dtype, m, n_grp, sc_loc.key
        )
        audit_accum.merge(st)
        return _pack_i3g128_rd32_numpy(np, memoryview(q_raw), sc_u16, m, k)

    sc_rows, st = _scales_bytes_to_f16_u16_py(
        memoryview(sc_raw), sc_loc.dtype, m, n_grp, sc_loc.key
    )
    audit_accum.merge(st)
    row_qb = (k * 3) // 8
    mv = memoryview(q_raw)
    q_rows = [unpack_lsb_3bit_row(mv[r * row_qb : (r + 1) * row_qb], k) for r in range(m)]
    return pack_i3g128_rd32_matrix(q_rows, sc_rows, m, k)


def pack_gsq_i4g64_tensor(
    q_loc: TensorLoc,
    sc_loc: TensorLoc,
    m: int,
    k: int,
    audit_accum: ScaleAuditStats,
) -> bytes:
    """Read one compressed-tensors INT4 g=64 pair and emit ``QT_I4G64_RD32`` bytes."""
    if m % TILE_ROWS != 0 or k % TILE_COLS != 0:
        raise ValueError(f"shape [{m}, {k}] must be divisible by [32, 256]")
    _validate_packed_shape(q_loc, m, k // 2)
    n_grp = k // I4G64_GROUP_SIZE
    if len(sc_loc.shape) != 2 or sc_loc.shape != (m, n_grp):
        raise ValueError(
            f"scale shape mismatch for {sc_loc.key!r}: {sc_loc.shape} != ({m}, {n_grp})"
        )
    if sc_loc.dtype not in ("BF16", "F16", "F32"):
        raise ValueError(f"unsupported scale dtype {sc_loc.dtype!r} for {sc_loc.key!r}")

    np = _try_import_numpy()
    q_raw = _read_tensor_bytes(q_loc)
    sc_raw = _read_tensor_bytes(sc_loc)

    if np is not None:
        sc_u16, st = _scales_bytes_to_f16_u16_numpy(
            np, memoryview(sc_raw), sc_loc.dtype, m, n_grp, sc_loc.key
        )
        audit_accum.merge(st)
        return _pack_i4g64_rd32_numpy(np, memoryview(q_raw), sc_u16, m, k)

    sc_rows, st = _scales_bytes_to_f16_u16_py(
        memoryview(sc_raw), sc_loc.dtype, m, n_grp, sc_loc.key
    )
    audit_accum.merge(st)
    row_qb = k // 2
    mv = memoryview(q_raw)
    q_rows = [unpack_lsb_4bit_row(mv[r * row_qb : (r + 1) * row_qb], k) for r in range(m)]
    return pack_i4g64_rd32_matrix(q_rows, sc_rows, m, k)


def resolve_donor_i8_metadata(donor_metas: Sequence[Dict[str, str]]) -> Tuple[str, str]:
    """Extract consistent ``(i8g64_scale_shift, i8g64_v2_offset_binary)`` from donor shards."""
    fmt_seen: Optional[str] = None
    shift_seen: Optional[str] = None
    offbin_seen: Optional[str] = None
    for md in donor_metas:
        if "format_version" in md:
            fv = md["format_version"]
            if fv not in (VFP6_FORMAT_V1, VFP6_FORMAT_V2, VFP6_FORMAT_V3):
                raise ValueError(f"unsupported donor format_version: {fv!r}")
            if fmt_seen is not None and fmt_seen != fv:
                raise ValueError(f"inconsistent donor format_version: {fmt_seen!r} vs {fv!r}")
            fmt_seen = fv
        if "i8g64_scale_shift" in md:
            sv = md["i8g64_scale_shift"]
            norm_s = "128.0" if abs(float(sv) - 128.0) < 1e-9 else (
                "1.0" if abs(float(sv) - 1.0) < 1e-9 else ""
            )
            if not norm_s:
                raise ValueError(f"unsupported donor i8g64_scale_shift: {sv!r}")
            if shift_seen is not None and shift_seen != norm_s:
                raise ValueError(f"inconsistent donor i8g64_scale_shift: {shift_seen} vs {norm_s}")
            shift_seen = norm_s
        if "i8g64_v2_offset_binary" in md:
            ov = md["i8g64_v2_offset_binary"]
            if ov not in ("0", "1"):
                raise ValueError(f"unsupported donor i8g64_v2_offset_binary: {ov!r}")
            if offbin_seen is not None and offbin_seen != ov:
                raise ValueError(
                    f"inconsistent donor i8g64_v2_offset_binary: {offbin_seen} vs {ov}"
                )
            offbin_seen = ov

    if fmt_seen == VFP6_FORMAT_V2:
        if shift_seen == "1.0":
            raise ValueError("donor v2 declares incompatible i8g64_scale_shift=1.0")
        return "128.0", (offbin_seen if offbin_seen is not None else "0")
    if fmt_seen == VFP6_FORMAT_V3:
        if shift_seen == "128.0":
            return "128.0", (offbin_seen if offbin_seen is not None else "0")
        if offbin_seen == "1":
            raise ValueError("donor v3 sets i8g64_v2_offset_binary=1 without scale_shift=128.0")
        return "1.0", "0"
    # v1 explicit or implicit
    if shift_seen == "128.0" or offbin_seen == "1":
        raise ValueError("donor v1 sets v2 i8g64 metadata keys")
    return "1.0", "0"


def build_v3_metadata(
    profile: str,
    embed_mode: str,
    head_mode: str,
    scale_shift: str,
    offset_binary: str,
    base_model: str = DEFAULT_BASE_MODEL,
    source_quant: str = DEFAULT_SOURCE_QUANT,
) -> Dict[str, str]:
    """Build deterministic safetensors ``__metadata__`` for ``diamond-vfp6-v3``."""
    return {
        "format_version": VFP6_FORMAT_V3,
        "diamond_v3_profile": profile.lower(),
        "i3g128_group_size": str(I3G128_GROUP_SIZE),
        "i3g128_offset_binary": "4",
        "i4g64_group_size": str(I4G64_GROUP_SIZE),
        "i4g64_offset_binary": "8",
        "embed_format": embed_mode,
        "lm_head_format": head_mode,
        "i8g64_scale_shift": scale_shift,
        "i8g64_v2_offset_binary": offset_binary,
        "base_model": base_model,
        "source_quant": source_quant,
        "license": "Apache-2.0",
    }


def _attribution_notice_text(profile: str, base_model: str, source_quant: str) -> str:
    return (
        "Diamond v3 Hybrid Checkpoint Attribution Notice\n"
        "==============================================\n\n"
        f"Profile      : {profile.lower()} (zero-training hybrid INT3 g=128 + V100-FP6 / I8G64)\n"
        f"Base model   : {base_model} (Apache License 2.0)\n"
        f"Source quant : {source_quant} (Apache License 2.0)\n"
        "Packer       : voltasm tools/pack_diamond_v3_gsq.py (MIT License)\n\n"
        "The quantized weights in this directory are derived from the Apache-2.0\n"
        "checkpoints listed above and remain governed by the Apache License, Version 2.0.\n"
        "See https://www.apache.org/licenses/LICENSE-2.0 for full license text.\n"
    )


def pack_hybrid_checkpoint(
    gsq_dir: Path,
    donor_dir: Path,
    out_dir: Path,
    profile: str = "s2b",
    embed_mode: str = "i4g64",
    head_mode: str = "i8g64",
    shard_size_gb: float = 4.0,
    dry_run: bool = False,
    allow_partial: bool = False,
    base_model: str = DEFAULT_BASE_MODEL,
    source_quant: str = DEFAULT_SOURCE_QUANT,
) -> Dict[str, Any]:
    """Splice ``gsq_dir`` (3Bit-GSQ) + ``donor_dir`` (Diamond v1/v2) -> ``out_dir``."""
    profile = profile.lower()
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    if embed_mode not in ("i4g64", "i8g64"):
        raise ValueError(f"unsupported --embed {embed_mode!r}; expected i4g64 or i8g64")
    if head_mode != "i8g64":
        raise ValueError(f"unsupported --head {head_mode!r}; engine requires i8g64")
    if shard_size_gb <= 0.0:
        raise ValueError("--shard-size-gb must be positive")

    promoted = build_promoted_set(profile)
    gsq_idx, _, gsq_skipped = scan_safetensors_dir(gsq_dir)
    donor_idx, donor_metas, donor_skipped = scan_safetensors_dir(donor_dir)
    scale_shift, offset_binary = resolve_donor_i8_metadata(donor_metas)

    # Group GSQ compressed-tensors pairs by canonical (layer, slot_tag)
    gsq_slots: Dict[Tuple[int, str], Dict[str, TensorLoc]] = {}
    gsq_shape_keys = 0
    for k, loc in gsq_idx.items():
        if k.endswith(".weight_shape"):
            gsq_shape_keys += 1
            continue
        lay, tag, suf = classify_canonical_slot(k)
        if lay is not None and tag is not None and suf in (".weight_packed", ".weight_scale"):
            gsq_slots.setdefault((lay, tag), {})[suf] = loc

    # Group donor tensors by canonical (layer, slot_tag) vs misc
    donor_slots: Dict[Tuple[int, str], List[TensorLoc]] = {}
    donor_misc: List[TensorLoc] = []
    donor_fused_qkvz_skipped = 0
    for k in sorted(donor_idx.keys()):
        loc = donor_idx[k]
        lay, tag, _ = classify_canonical_slot(k)
        if tag == "_fused_qkvz":
            donor_fused_qkvz_skipped += 1
            continue
        if lay is not None and tag is not None:
            donor_slots.setdefault((lay, tag), []).append(loc)
        else:
            donor_misc.append(loc)

    pending: List[_PendingTensor] = []
    audit_i3 = ScaleAuditStats()
    audit_i4 = ScaleAuditStats()
    counts = {
        "int3_packed": 0,
        "donor_promoted_slots": 0,
        "donor_promoted_tensors": 0,
        "donor_misc_tensors": 0,
        "donor_lmhead_tensors": 0,
        "embed_tensors": 0,
    }

    # 1. Token embedding
    if embed_mode == "i4g64":
        epair = gsq_slots.get((-1, "embed"))
        if epair and ".weight_packed" in epair and ".weight_scale" in epair:
            ql, sl = epair[".weight_packed"], epair[".weight_scale"]
            m_e = ql.shape[0]
            k_e = sl.shape[1] * I4G64_GROUP_SIZE
            if not allow_partial and (m_e != VOCAB_SIZE or k_e != HIDDEN_SIZE):
                raise ValueError(f"embed shape [{m_e}, {k_e}] != [{VOCAB_SIZE}, {HIDDEN_SIZE}]")
            n_mt, n_sb = m_e // TILE_ROWS, k_e // TILE_COLS
            nb = n_mt * n_sb * I4G64_TILE_BYTES
            pending.append(
                _PendingTensor(
                    "token_embd.weight.i4g64",
                    "U8",
                    (n_mt, n_sb, I4G64_TILE_BYTES),
                    nb,
                    lambda q=ql, s=sl, mm=m_e, kk=k_e: pack_gsq_i4g64_tensor(
                        q, s, mm, kk, audit_i4
                    ),
                )
            )
            counts["embed_tensors"] = 1
        elif not allow_partial:
            raise KeyError("missing INT4 embed_tokens.{weight_packed,weight_scale} in --gsq-dir")
    else:
        d_emb = donor_slots.get((-1, "embed"), [])
        if not d_emb and not allow_partial:
            raise KeyError("missing donor embed_tokens tensors in --donor-dir")
        for loc in d_emb:
            pending.append(
                _PendingTensor(
                    loc.key, loc.dtype, loc.shape, loc.nbytes,
                    lambda l=loc: _copy_loc_streaming_bytes(l),
                )
            )
            counts["embed_tensors"] += 1

    # 2. Backbone linear projections
    if allow_partial:
        slot_list = sorted(
            {k for k in gsq_slots.keys() if k[0] >= 0}
            | {k for k in donor_slots.keys() if k[0] >= 0}
        )
    else:
        slot_list = iter_expected_backbone_slots()

    for lay, tag in slot_list:
        _, gguf_stem, _, exp_m, exp_k, vperm_kind = LINEAR_SLOT_SPECS[tag]
        if (lay, tag) in promoted:
            d_locs = donor_slots.get((lay, tag), [])
            if not d_locs:
                raise KeyError(
                    f"profile {profile!r} requires promoted donor slot blk.{lay}.{tag}"
                )
            for loc in d_locs:
                pending.append(
                    _PendingTensor(
                        loc.key, loc.dtype, loc.shape, loc.nbytes,
                        lambda l=loc: _copy_loc_streaming_bytes(l),
                    )
                )
            counts["donor_promoted_slots"] += 1
            counts["donor_promoted_tensors"] += len(d_locs)
        else:
            pair = gsq_slots.get((lay, tag))
            if not pair or ".weight_packed" not in pair or ".weight_scale" not in pair:
                raise KeyError(
                    f"missing INT3 g=128 pair for blk.{lay}.{tag} in --gsq-dir"
                )
            ql, sl = pair[".weight_packed"], pair[".weight_scale"]
            m_t = ql.shape[0]
            k_t = sl.shape[1] * I3G128_GROUP_SIZE
            if not allow_partial and (m_t != exp_m or k_t != exp_k):
                raise ValueError(
                    f"blk.{lay}.{tag} shape [{m_t}, {k_t}] != expected [{exp_m}, {exp_k}]"
                )
            eff_vperm = vperm_kind
            if allow_partial:
                if vperm_kind == "rows" and m_t != 6144:
                    eff_vperm = "none"
                elif vperm_kind == "qkv_rows" and m_t != 10240:
                    eff_vperm = "none"
                elif vperm_kind == "cols" and k_t != 6144:
                    eff_vperm = "none"
            n_mt, n_sb = m_t // TILE_ROWS, k_t // TILE_COLS
            nb = n_mt * n_sb * I3G128_TILE_BYTES
            out_name = f"blk.{lay}.{gguf_stem}.i3g128"
            pending.append(
                _PendingTensor(
                    out_name,
                    "U8",
                    (n_mt, n_sb, I3G128_TILE_BYTES),
                    nb,
                    lambda q=ql, s=sl, mm=m_t, kk=k_t, vp=eff_vperm: pack_gsq_i3g128_tensor(
                        q, s, mm, kk, vp, audit_i3
                    ),
                )
            )
            counts["int3_packed"] += 1

    # 3. Unquantized norms / GDN side tensors / perm_to_vocab verbatim from donor
    for loc in donor_misc:
        pending.append(
            _PendingTensor(
                loc.key, loc.dtype, loc.shape, loc.nbytes,
                lambda l=loc: _copy_loc_streaming_bytes(l),
            )
        )
        counts["donor_misc_tensors"] += 1

    # 4. lm_head verbatim from donor (must be I8G64-compatible)
    d_lmh = donor_slots.get((-1, "lm_head"), [])
    if not d_lmh and not allow_partial:
        raise KeyError("missing I8G64 lm_head tensors in --donor-dir")
    for loc in d_lmh:
        _, suf = strip_component_suffix(loc.key)
        if suf in (".vfp6", ".lo4", ".hi2", ".i3g128", ".i4g64"):
            raise ValueError(
                f"donor lm_head tensor {loc.key!r} is not I8G64 (engine requires I8G64 lm_head)"
            )
        pending.append(
            _PendingTensor(
                loc.key, loc.dtype, loc.shape, loc.nbytes,
                lambda l=loc: _copy_loc_streaming_bytes(l),
            )
        )
        counts["donor_lmhead_tensors"] += 1

    # Partition into output shards <= shard_size_gb
    max_shard_bytes = max(1, int(shard_size_gb * 1e9))
    shards: List[List[_PendingTensor]] = []
    cur_shard: List[_PendingTensor] = []
    cur_bytes = 0
    total_bytes = 0
    for it in pending:
        if cur_shard and cur_bytes + it.nbytes > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = []
            cur_bytes = 0
        cur_shard.append(it)
        cur_bytes += it.nbytes
        total_bytes += it.nbytes
    if cur_shard:
        shards.append(cur_shard)

    metadata = build_v3_metadata(
        profile=profile,
        embed_mode=embed_mode,
        head_mode=head_mode,
        scale_shift=scale_shift,
        offset_binary=offset_binary,
        base_model=base_model,
        source_quant=source_quant,
    )

    copied_sidecars: List[str] = []
    written_shards: List[str] = []
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        weight_map: Dict[str, str] = {}
        n_sh = len(shards)
        for i, sh_items in enumerate(shards, 1):
            sname = (
                "model.safetensors"
                if n_sh == 1
                else f"model-{i:05d}-of-{n_sh:05d}.safetensors"
            )
            wm = _write_single_shard(out_dir / sname, sh_items, metadata)
            weight_map.update(wm)
            written_shards.append(sname)
        if n_sh > 1:
            idx_obj = {
                "metadata": {"total_size": total_bytes, **metadata},
                "weight_map": weight_map,
            }
            (out_dir / "model.safetensors.index.json").write_text(
                json.dumps(idx_obj, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
        if donor_dir.is_dir():
            for sc_name in SIDECAR_FILES:
                src = donor_dir / sc_name
                if src.is_file():
                    shutil.copy2(src, out_dir / sc_name)
                    copied_sidecars.append(sc_name)
        (out_dir / "ATTRIBUTION_NOTICE.txt").write_text(
            _attribution_notice_text(profile, base_model, source_quant),
            encoding="utf-8",
        )

    return {
        "dry_run": dry_run,
        "profile": profile,
        "embed_mode": embed_mode,
        "head_mode": head_mode,
        "metadata": metadata,
        "num_shards": len(shards),
        "written_shards": written_shards,
        "total_tensor_bytes": total_bytes,
        "counts": counts,
        "skipped": {
            "gsq_mtp": gsq_skipped["mtp"],
            "gsq_visual": gsq_skipped["visual"],
            "gsq_weight_shape": gsq_shape_keys,
            "donor_mtp": donor_skipped["mtp"],
            "donor_visual": donor_skipped["visual"],
            "donor_fused_qkvz": donor_fused_qkvz_skipped,
        },
        "scale_audit_i3g128": {
            "total_scales": audit_i3.total_scales,
            "nonzero_min": None if math.isinf(audit_i3.nonzero_min) else audit_i3.nonzero_min,
            "nonzero_max": audit_i3.nonzero_max,
            "below_fp16_min_normal": audit_i3.below_fp16_min_normal,
            "zero_count": audit_i3.zero_count,
        },
        "scale_audit_i4g64": {
            "total_scales": audit_i4.total_scales,
            "nonzero_min": None if math.isinf(audit_i4.nonzero_min) else audit_i4.nonzero_min,
            "nonzero_max": audit_i4.nonzero_max,
            "below_fp16_min_normal": audit_i4.below_fp16_min_normal,
            "zero_count": audit_i4.zero_count,
        },
        "copied_sidecars": copied_sidecars,
        "vram_estimate_vram_embed": compute_vram_estimate(profile, embed_mode, head_mode, False),
        "vram_estimate_host_embed": compute_vram_estimate(profile, embed_mode, head_mode, True),
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    """Verify bitstreams, magic-bias FP16 unpack, RD32 tiles, V-head perm, profiles & NumPy."""
    # 1. LSB 3-bit bitstream (3 B -> 8 x 3-bit) round-trip + exact bit positions
    codes_3 = [(i * 5 + 3) & 7 for i in range(256)]
    codes_3[:8] = [0, 1, 2, 3, 4, 5, 6, 7]
    b3 = pack_lsb_3bit_row(codes_3)
    assert len(b3) == 96
    assert (b3[0] | (b3[1] << 8) | (b3[2] << 16)) == sum(i << (3 * i) for i in range(8))
    assert unpack_lsb_3bit_row(b3, 256) == codes_3

    # 2. LSB 4-bit nibble round-trip
    codes_4 = [(i * 7 + 1) & 15 for i in range(256)]
    codes_4[:16] = list(range(16))
    b4 = pack_lsb_4bit_row(codes_4)
    assert len(b4) == 128
    assert b4[0] == 0x10 and b4[7] == 0xFE
    assert unpack_lsb_4bit_row(b4, 256) == codes_4

    # 3. Magic-bias FP16 unpack exactness (all 8 INT3 codes & all 16 INT4 codes)
    for q in range(8):
        qh = f16_add_bits(FP16_BIAS_1024_BITS | q, FP16_NEG_1028_BITS)
        assert f16_bits_to_f32(qh) == float(q - 4), f"INT3 q={q} -> {qh:#x}"
        if q == 4:
            assert qh == 0x0000, "q=4 must produce +0.0h"
    for q in range(16):
        qh = f16_add_bits(FP16_BIAS_1024_BITS | q, FP16_NEG_1032_BITS)
        assert f16_bits_to_f32(qh) == float(q - 8), f"INT4 q={q} -> {qh:#x}"
        if q == 8:
            assert qh == 0x0000, "q=8 must produce +0.0h"

    # 4. Real GSQ minimum subnormal scale (1.8253922462463379e-06 -> 0x001F exact!)
    sub_val = 1.8253922462463379e-06
    sub_bits = f32_to_f16_bits_strict(sub_val, "subnormal")
    assert sub_bits == 0x001F, f"expected 0x001F, got {sub_bits:#06x}"
    assert ref_unpack_i3_f16_bits(0, sub_bits) == f32_to_f16_bits_strict(-4.0 * f16_bits_to_f32(sub_bits))
    assert ref_unpack_i3_f16_bits(4, sub_bits) == 0x0000
    assert ref_unpack_i3_f16_bits(7, sub_bits) == f32_to_f16_bits_strict(3.0 * f16_bits_to_f32(sub_bits))
    assert ref_unpack_i4_f16_bits(0, sub_bits) == f32_to_f16_bits_strict(-8.0 * f16_bits_to_f32(sub_bits))

    # Strict scale error rejection
    for bad in (float("nan"), float("inf"), float("-inf"), 65520.0, -70000.0):
        try:
            f32_to_f16_bits_strict(bad, "neg")
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for bad scale {bad!r}")

    # 5. WROW_LUT involution & RD32 tile round-trips (INT3 g=128 & INT4 g=64)
    assert sorted(WROW_LUT) == list(range(32))
    for r in range(32):
        assert WROW_LUT[WROW_LUT[r]] == r

    q3_rows = [[(r * 13 + c * 3 + (c // 32)) & 7 for c in range(256)] for r in range(32)]
    s3_rows = [[sub_bits if r == 0 else ((0x3000 + r * 17) & 0x7BFF), (0x3400 + r * 19) & 0x7BFF] for r in range(32)]
    t3 = pack_i3g128_rd32_tile(q3_rows, s3_rows)
    assert len(t3) == I3G128_TILE_BYTES == 3200
    uq3, us3 = unpack_i3g128_rd32_tile(t3)
    assert uq3 == q3_rows and us3 == s3_rows

    q4_rows = [[(r * 11 + c * 5 + (c // 16)) & 15 for c in range(256)] for r in range(32)]
    s4_rows = [[(0x2C00 + r * 23 + g * 31) & 0x7BFF for g in range(4)] for r in range(32)]
    t4 = pack_i4g64_rd32_tile(q4_rows, s4_rows)
    assert len(t4) == I4G64_TILE_BYTES == 4352
    uq4, us4 = unpack_i4g64_rd32_tile(t4)
    assert uq4 == q4_rows and us4 == s4_rows

    # 6. Optional NumPy vectorized parity check
    np = _try_import_numpy()
    if np is not None:
        raw3 = b"".join(pack_lsb_3bit_row(r) for r in q3_rows)
        t3_np = _pack_i3g128_rd32_numpy(np, memoryview(raw3), np.array(s3_rows, dtype="<u2"), 32, 256)
        assert t3_np == t3, "NumPy INT3 g=128 tile differs from pure-stdlib reference!"
        raw4 = b"".join(pack_lsb_4bit_row(r) for r in q4_rows)
        t4_np = _pack_i4g64_rd32_numpy(np, memoryview(raw4), np.array(s4_rows, dtype="<u2"), 32, 256)
        assert t4_np == t4, "NumPy INT4 g=64 tile differs from pure-stdlib reference!"

    # 7. GGUF_VHEAD_ORDER bijection & TP=2 shard parity with safetensors_vfp6.asm st_hfv_lut
    assert len(GGUF_VHEAD_ORDER) == 48 and sorted(GGUF_VHEAD_ORDER) == list(range(48))
    blocks = [GGUF_VHEAD_ORDER[i * 8 : (i + 1) * 8] for i in range(6)]
    g0_heads = blocks[0] + blocks[2] + blocks[4]
    g1_heads = blocks[1] + blocks[3] + blocks[5]
    assert g0_heads == ST_HFV_LUT
    assert g1_heads == tuple(h + 24 for h in ST_HFV_LUT)

    # 8. Exact splice profile tensor & parameter counts (matching Qwen3.8-27B calibration)
    assert len(iter_expected_backbone_slots()) == 400
    expected_profiles = {
        "s0": (0, 0.0),
        "s1a": (48, 671.09),
        "s1": (96, 2181.04),
        "s2a": (112, 3607.1),
        "s2b": (128, 4613.73),
    }
    for pname, (exp_cnt, exp_m) in expected_profiles.items():
        est = compute_vram_estimate(pname, "i4g64", "i8g64", embed_host=False)
        assert est["promoted_backbone_tensors"] == exp_cnt, (pname, est)
        assert est["promoted_backbone_params_m"] == exp_m, (pname, est)
        if pname == "s0":
            assert est["backbone_int3_bytes"] == 9_502_720_000
            assert est["embed_bytes_ckpt"] == 675_430_400
            assert est["lmhead_bytes_ckpt"] == 1_311_129_600
    s1a = build_promoted_set("s1a")
    assert sorted(l for l, t in s1a if t == "attn_output") == [51, 55, 59, 63]
    assert sorted(l for l, t in s1a if t == "ssm_out") == [
        l for l in range(48, 64) if l % 4 != 3
    ]
    assert len([l for l, t in s1a if t == "attn_k"]) == 16
    assert len([l for l, t in s1a if t == "attn_v"]) == 16
    assert build_promoted_set("s0") < s1a < build_promoted_set("s1") < build_promoted_set("s2a") < build_promoted_set("s2b")

    # 9. Donor metadata resolution
    assert resolve_donor_i8_metadata([{"format_version": "diamond-vfp6-v2", "i8g64_scale_shift": "128.0", "i8g64_v2_offset_binary": "1"}]) == ("128.0", "1")
    assert resolve_donor_i8_metadata([{"format_version": "diamond-vfp6-v1"}]) == ("1.0", "0")
    assert resolve_donor_i8_metadata([{}]) == ("1.0", "0")

    print(
        f"pack_diamond_v3_gsq self-test OK "
        f"(numpy={'yes' if np is not None else 'no'}, profiles={','.join(PROFILES)})"
    )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pack zero-training Diamond v3 hybrid (INT3 g=128 + V100-FP6 / I8G64) shards for voltasm."
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in pure-stdlib codec self-test and exit.")
    ap.add_argument("--print-vram", action="store_true", help="Print exact Dual-V100 TP=2 VRAM table for all profiles.")
    ap.add_argument("--gsq-dir", type=Path, help="Input 3Bit-GSQ safetensors directory.")
    ap.add_argument("--donor-dir", type=Path, help="Donor Diamond v1/v2 safetensors directory (promoted VFP6, I8G64 lm_head, norms).")
    ap.add_argument("--out-dir", type=Path, help="Output diamond-vfp6-v3 safetensors directory.")
    ap.add_argument("--profile", choices=PROFILES, default="s2b", help="RCO splice profile (default: s2b).")
    ap.add_argument("--embed", choices=("i4g64", "i8g64"), default="i4g64", help="token_embd format (default: i4g64).")
    ap.add_argument("--head", choices=("i8g64",), default="i8g64", help="lm_head format (engine requires i8g64).")
    ap.add_argument("--shard-size-gb", type=float, default=4.0, help="Target max output shard size in GB (default: 4.0).")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs and print plan without writing shards.")
    ap.add_argument("--allow-partial", action="store_true", help="Allow partial/synthetic checkpoints for testing.")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base model attribution string.")
    ap.add_argument("--source-quant", default=DEFAULT_SOURCE_QUANT, help="Source quantized checkpoint attribution string.")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.print_vram:
        rows = []
        for p in PROFILES:
            rows.append({
                "profile": p,
                "i4g64_vram": compute_vram_estimate(p, "i4g64", "i8g64", False),
                "i4g64_host": compute_vram_estimate(p, "i4g64", "i8g64", True),
                "i8g64_vram": compute_vram_estimate(p, "i8g64", "i8g64", False),
            })
        print(json.dumps(rows, indent=2))
        return 0

    if not args.gsq_dir or not args.donor_dir or (not args.out_dir and not args.dry_run):
        ap.error("--gsq-dir, --donor-dir, and --out-dir (unless --dry-run) are required")

    report = pack_hybrid_checkpoint(
        gsq_dir=args.gsq_dir,
        donor_dir=args.donor_dir,
        out_dir=args.out_dir or Path("."),
        profile=args.profile,
        embed_mode=args.embed,
        head_mode=args.head,
        shard_size_gb=args.shard_size_gb,
        dry_run=args.dry_run,
        allow_partial=args.allow_partial,
        base_model=args.base_model,
        source_quant=args.source_quant,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
