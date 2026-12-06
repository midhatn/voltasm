#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Ampere NVC7C0_QMDV03_00 (SM80/SM86) & Volta NVC3C0_QMDV02_02 (SM70) QMD toolkit.

Pure-stdlib builder, decoder, pretty-printer, hardware SMEM carveout encoder,
zero-CPU-stall release0/release1 PTIMER profiler, warp_esr[15:0] enum decoder,
and minimal NVK Ampere compute pushbuffer emitter.

Scope: Strictly pre-FP8 NVIDIA Volta (SM70) and Ampere (SM80/SM86/SM87) compute
classes (0xC3C0 and 0xC7C0). Field bit positions match NVIDIA open-gpu-doc
clc3c0qmd.h / clc7c0qmd.h / clc7c0.h and MisaZhu/ewokos's kuda/qmd.c and
ga10b_gr.c.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import struct
from typing import Dict, List, Optional, Sequence, Tuple


QMD_SIZE_BYTES = 256
QMD_NUM_DWORDS = 64

# Compute class IDs
VOLTA_COMPUTE_A = 0xC3C0
AMPERE_COMPUTE_A = 0xC6C0
AMPERE_COMPUTE_B = 0xC7C0

# Pushbuffer subchannels
SUBCH_GPFIFO = 0
SUBCH_COMPUTE = 1
SUBCH_COPY = 4

# NVC7C0 pushbuffer methods (open-gpu-doc clc7c0.h)
NVC7C0_SET_OBJECT = 0x0000
NVC7C0_WAIT_FOR_IDLE = 0x0110
NVC7C0_INVALIDATE_SKED_CACHES = 0x0298
NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x02A0
NVC7C0_SEND_PCAS_A = 0x02B4
NVC7C0_SEND_SIGNALING_PCAS2_B = 0x02C0
NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A = 0x02E4
NVC7C0_SET_SHADER_LOCAL_MEMORY_A = 0x0790
NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x07B0

# SEND_SIGNALING_PCAS2_B actions (clc7c0.h)
PCAS2_ACTION_NOP = 0x0
PCAS2_ACTION_INVALIDATE = 0x1
PCAS2_ACTION_SCHEDULE = 0x2
PCAS2_ACTION_INVALIDATE_COPY_SCHEDULE = 0x3
PCAS2_ACTION_INCREMENT_PUT = 0x6
PCAS2_ACTION_DECREMENT_DEPENDENCE = 0x7

# DEPENDENT_QMD0_ACTION codes (clc7c0qmd.h)
DEP_ACTION_INCREMENT_PUT = 0
DEP_ACTION_SCHEDULE = 1
DEP_ACTION_INVALIDATE_COPY_SCHEDULE = 3
DEP_ACTION_DECREMENT_DEPENDENCE = 4

# RELEASE structure sizes
REL_STRUCT_FOUR_WORDS = 0  # 16B: {u32 payload_lo, u32 payload_hi_or_0, u64 ptimer_ns}
REL_STRUCT_ONE_WORD = 1    # 4B:  {u32 payload}
REL_STRUCT_TWO_WORDS = 2   # 8B:  {u64 payload} (QMD v3.0 only)

# RELEASE membar types
MEMBAR_FE_NONE = 0
MEMBAR_FE_SYSMEMBAR = 1

# CWD membar types
CWD_MEMBAR_L1_NONE = 0
CWD_MEMBAR_L1_SYSMEMBAR = 1
CWD_MEMBAR_L1_MEMBAR = 3

# Hardware GPR allocation law (empirically verified on Ampere & Volta silicon)
MAX_USABLE_GPR = 252
MAX_DECLARED_REGS = 255
HW_RESERVED_GPRS = 2  # reg_count >= max_gpr + 1 + 2 = max_gpr + 3

# Discrete hardware L1/SMEM carveout tables (KiB, each a multiple of 4)
ARCH_SMEM_SPECS: Dict[str, Tuple[int, Tuple[int, ...]]] = {
    # arch: (max_warps_per_sm, sorted carveout sizes in KiB)
    "SM70": (64, (0, 8, 16, 32, 64, 96)),
    "SM80": (64, (0, 8, 16, 32, 64, 100, 132, 164)),
    "SM86": (48, (0, 8, 16, 32, 64, 100)),
    "SM87": (48, (0, 8, 16, 32, 64, 100, 132, 164)),
}


class QmdValidationError(ValueError):
    """Raised when a QMD parameter violates a hardware architectural constraint."""


# ---------------------------------------------------------------------------
# Multi-Word MW(hi:lo) Bitfield Pack / Unpack Primitives
# ---------------------------------------------------------------------------


def set_mw(words: List[int], hi: int, lo: int, value: int) -> None:
    """Pack an unsigned integer into MW(hi:lo) across a 64-dword QMD array."""
    if lo < 0 or hi < lo or hi >= QMD_NUM_DWORDS * 32:
        raise ValueError(f"invalid bit range MW({hi}:{lo})")
    width = hi - lo + 1
    max_val = (1 << width) - 1
    if value < 0 or value > max_val:
        raise QmdValidationError(
            f"value {value:#x} out of range for {width}-bit field MW({hi}:{lo}) (max {max_val:#x})"
        )
    word_idx = lo >> 5
    bit_off = lo & 31
    first_n = min(width, 32 - bit_off)
    mask1 = (1 << first_n) - 1
    words[word_idx] = (words[word_idx] & ~(mask1 << bit_off)) | ((value & mask1) << bit_off)
    rem = width - first_n
    if rem > 0:
        v_rem = value >> first_n
        idx = word_idx + 1
        while rem > 0:
            take = min(rem, 32)
            mask2 = (1 << take) - 1
            words[idx] = (words[idx] & ~mask2) | (v_rem & mask2)
            v_rem >>= take
            rem -= take
            idx += 1


def get_mw(words: Sequence[int], hi: int, lo: int) -> int:
    """Extract an unsigned integer from MW(hi:lo) across a 64-dword QMD array."""
    if lo < 0 or hi < lo or hi >= QMD_NUM_DWORDS * 32:
        raise ValueError(f"invalid bit range MW({hi}:{lo})")
    width = hi - lo + 1
    word_idx = lo >> 5
    bit_off = lo & 31
    first_n = min(width, 32 - bit_off)
    mask1 = (1 << first_n) - 1
    out = (words[word_idx] >> bit_off) & mask1
    shift = first_n
    rem = width - first_n
    idx = word_idx + 1
    while rem > 0:
        take = min(rem, 32)
        mask2 = (1 << take) - 1
        out |= (words[idx] & mask2) << shift
        shift += take
        rem -= take
        idx += 1
    return out


# ---------------------------------------------------------------------------
# Hardware Guards & gv100_get_hw_smem_sizes Carveout Encoder
# ---------------------------------------------------------------------------


def required_reg_count(max_gpr: int) -> int:
    """Return minimum legal QMD REGISTER_COUNT_V for a kernel using R0..R{max_gpr}.

    Hardware reserves the top 2 GPRs per thread on Volta/Ampere silicon;
    declaring max_gpr + 1 triggers warp_esr = 0xd (OOR_REG).
    """
    if max_gpr < 0 or max_gpr > MAX_USABLE_GPR:
        raise QmdValidationError(
            f"max_gpr={max_gpr} outside legal range [0, {MAX_USABLE_GPR}] "
            f"(hardware reserves top {HW_RESERVED_GPRS} GPRs)"
        )
    return max_gpr + 1 + HW_RESERVED_GPRS


def validate_reg_count(reg_count: int, max_gpr: Optional[int] = None) -> int:
    """Validate REGISTER_COUNT_V against architectural ceiling and max_gpr + 3 guard."""
    if reg_count < 0 or reg_count > MAX_DECLARED_REGS:
        raise QmdValidationError(
            f"reg_count={reg_count} outside legal range [0, {MAX_DECLARED_REGS}]"
        )
    if max_gpr is not None:
        req = required_reg_count(max_gpr)
        if reg_count < req:
            raise QmdValidationError(
                f"reg_count={reg_count} < max_gpr+3 ({req}) for max_gpr=R{max_gpr}: "
                f"would fault with warp_esr 0xd (OOR_REG)"
            )
    return reg_count


def smem_kb_to_hw(kb: int) -> int:
    """Mesa NAK / Volta-Ampere SMEM carveout hardware encoding: (kb // 4) + 1."""
    if kb < 0 or (kb % 4) != 0:
        raise QmdValidationError(f"SMEM carveout {kb} KiB must be a non-negative multiple of 4")
    return (kb // 4) + 1


def hw_to_smem_kb(hw_code: int) -> int:
    """Inverse of smem_kb_to_hw: (hw_code - 1) * 4 KiB."""
    if hw_code < 1:
        raise QmdValidationError(f"invalid SMEM carveout hw code {hw_code}")
    return (hw_code - 1) * 4


@dataclass(frozen=True)
class SmemCarveoutConfig:
    arch: str
    aligned_smem_bytes: int
    min_kb: int
    target_kb: int
    max_kb: int
    min_hw: int
    target_hw: int
    max_hw: int


def _pick_smem_kb(smem_bytes: int, sizes_kb: Sequence[int], wgs: int) -> int:
    highest = sizes_kb[-1]
    cap = (highest * 1024) // (smem_bytes if smem_bytes > 0 else 1)
    eff_wgs = min(wgs, cap) if cap > 0 else 1
    need = smem_bytes * eff_wgs
    for kb in sizes_kb:
        if kb * 1024 >= need:
            return kb
    return highest


def gv100_get_hw_smem_sizes(
    smem_bytes: int,
    block_threads: int,
    arch: str = "SM86",
    *,
    uniform_carveout_kb: Optional[int] = None,
) -> SmemCarveoutConfig:
    """Compute Volta/Ampere SMEM hardware carveout triplet (min, target, max).

    Follows Mesa NAK's gv100_get_hw_smem_sizes / ewokos kuda/qmd.c formula:
      hw_code = (kb // 4) + 1.
    If uniform_carveout_kb is set (e.g. 64 KiB -> 0x11 on SM70 to eliminate
    inter-QMD repartitioning stalls), min_kb and target_kb are pinned to it.
    """
    arch_u = arch.upper()
    if arch_u not in ARCH_SMEM_SPECS:
        raise QmdValidationError(
            f"unsupported architecture {arch!r}; supported pre-FP8 targets: {sorted(ARCH_SMEM_SPECS)}"
        )
    if smem_bytes < 0:
        raise QmdValidationError(f"negative shared memory size {smem_bytes}")
    if block_threads <= 0 or block_threads > 1024:
        raise QmdValidationError(f"invalid block_threads={block_threads} (must be 1..1024)")

    max_warps_per_sm, sizes_kb = ARCH_SMEM_SPECS[arch_u]
    max_kb = sizes_kb[-1]
    aligned = (smem_bytes + 0xFF) & ~0xFF
    if aligned > max_kb * 1024:
        raise QmdValidationError(
            f"shared memory {aligned} B exceeds {arch_u} max carveout {max_kb * 1024} B ({max_kb} KiB)"
        )

    if uniform_carveout_kb is not None:
        if uniform_carveout_kb not in sizes_kb:
            raise QmdValidationError(
                f"uniform_carveout_kb={uniform_carveout_kb} not in {arch_u} legal table {sizes_kb}"
            )
        if aligned > uniform_carveout_kb * 1024:
            raise QmdValidationError(
                f"shared memory {aligned} B exceeds uniform carveout {uniform_carveout_kb} KiB"
            )
        min_kb = uniform_carveout_kb
        target_kb = uniform_carveout_kb
    else:
        warps = max(1, (block_threads + 31) // 32)
        wgs_per_sm = max(1, max_warps_per_sm // warps)
        min_kb = _pick_smem_kb(aligned, sizes_kb, 1)
        target_kb = _pick_smem_kb(aligned, sizes_kb, wgs_per_sm)

    return SmemCarveoutConfig(
        arch=arch_u,
        aligned_smem_bytes=aligned,
        min_kb=min_kb,
        target_kb=target_kb,
        max_kb=max_kb,
        min_hw=smem_kb_to_hw(min_kb),
        target_hw=smem_kb_to_hw(target_kb),
        max_hw=smem_kb_to_hw(max_kb),
    )


# ---------------------------------------------------------------------------
# Shared Sub-Descriptors (Constant Buffers & Semaphore Releases)
# ---------------------------------------------------------------------------


@dataclass
class ConstantBufferDesc:
    addr: int = 0
    size: int = 0
    valid: bool = False
    invalidate: bool = False


@dataclass
class ReleaseDesc:
    enable: bool = False
    addr: int = 0
    payload: int = 0
    structure_size: int = REL_STRUCT_ONE_WORD
    membar_type: int = MEMBAR_FE_SYSMEMBAR
    reduction_enable: bool = False
    reduction_op: int = 0
    reduction_format: int = 0
    trap_type: int = 0
    payload64b: bool = False


# ---------------------------------------------------------------------------
# Ampere NVC7C0_QMDV03_00 (SM80 / SM86 / SM87) — 256 Bytes (64 Dwords)
# ---------------------------------------------------------------------------


# Exact MW(hi:lo) field positions from NVIDIA open-gpu-doc clc7c0qmd.h
V03_FIELDS: Dict[str, Tuple[int, int]] = {
    "QMD_GROUP_ID": (133, 128),
    "SM_GLOBAL_CACHING_ENABLE": (134, 134),
    "RUN_CTA_IN_ONE_SM_PARTITION": (135, 135),
    "IS_QUEUE": (136, 136),
    "REQUIRE_SCHEDULING_PCAS": (140, 140),
    "DEPENDENCE_COUNTER": (157, 142),
    "INV_TEXTURE_HEADER": (186, 186),
    "INV_TEXTURE_SAMPLER": (187, 187),
    "INV_TEXTURE_DATA": (188, 188),
    "INV_SHADER_DATA": (189, 189),
    "INV_INSTRUCTION": (190, 190),
    "INV_SHADER_CONSTANT": (191, 191),
    "CWD_MEMBAR_TYPE": (369, 368),
    "API_VISIBLE_CALL_LIMIT": (378, 378),
    "SAMPLER_INDEX": (382, 382),
    "CTA_RASTER_WIDTH": (415, 384),
    "CTA_RASTER_HEIGHT": (431, 416),
    "CTA_RASTER_DEPTH": (463, 448),
    "DEPENDENT_QMD0_POINTER": (511, 480),
    "DEPENDENT_QMD0_ENABLE": (512, 512),
    "DEPENDENT_QMD0_ACTION": (515, 513),
    "DEPENDENT_QMD0_PREFETCH": (516, 516),
    "SHARED_MEMORY_SIZE": (561, 544),
    "MIN_SM_CONFIG_SHARED_MEM_SIZE": (567, 562),
    "MAX_SM_CONFIG_SHARED_MEM_SIZE": (574, 569),
    "QMD_VERSION": (579, 576),
    "QMD_MAJOR_VERSION": (583, 580),
    "CTA_THREAD_DIMENSION0": (607, 592),
    "CTA_THREAD_DIMENSION1": (623, 608),
    "CTA_THREAD_DIMENSION2": (639, 624),
    "REGISTER_COUNT_V": (656, 648),
    "TARGET_SM_CONFIG_SHARED_MEM_SIZE": (662, 657),
    "SM_DISABLE_MASK_LOWER": (703, 672),
    "SM_DISABLE_MASK_UPPER": (735, 704),
    "SHADER_LOCAL_MEMORY_LOW_SIZE": (759, 736),
    "BARRIER_COUNT": (767, 763),
    "RELEASE0_ADDRESS_LOWER": (799, 768),
    "RELEASE0_ADDRESS_UPPER": (807, 800),
    "RELEASE0_MEMBAR_TYPE": (819, 819),
    "RELEASE0_REDUCTION_OP": (822, 820),
    "RELEASE0_ENABLE": (823, 823),
    "RELEASE0_REDUCTION_FORMAT": (825, 824),
    "RELEASE0_REDUCTION_ENABLE": (826, 826),
    "RELEASE0_TRAP_TYPE": (828, 827),
    "RELEASE0_PAYLOAD64B": (829, 829),
    "RELEASE0_STRUCTURE_SIZE": (831, 830),
    "RELEASE0_PAYLOAD_LOWER": (863, 832),
    "RELEASE0_PAYLOAD_UPPER": (895, 864),
    "RELEASE1_ADDRESS_LOWER": (927, 896),
    "RELEASE1_ADDRESS_UPPER": (935, 928),
    "RELEASE1_MEMBAR_TYPE": (947, 947),
    "RELEASE1_REDUCTION_OP": (950, 948),
    "RELEASE1_ENABLE": (951, 951),
    "RELEASE1_REDUCTION_FORMAT": (953, 952),
    "RELEASE1_REDUCTION_ENABLE": (954, 954),
    "RELEASE1_TRAP_TYPE": (956, 955),
    "RELEASE1_PAYLOAD64B": (957, 957),
    "RELEASE1_STRUCTURE_SIZE": (959, 958),
    "RELEASE1_PAYLOAD_LOWER": (991, 960),
    "RELEASE1_PAYLOAD_UPPER": (1023, 992),
    "PROGRAM_ADDRESS_LOWER": (1567, 1536),
    "PROGRAM_ADDRESS_UPPER": (1584, 1568),
    "SHADER_LOCAL_MEMORY_HIGH_SIZE": (1623, 1600),
    "SASS_VERSION": (1663, 1656),
    "DEBUG_ID_UPPER": (2015, 1984),
    "DEBUG_ID_LOWER": (2047, 2016),
}


@dataclass
class QmdV03_00:
    """Bit-exact Ampere NVC7C0_QMDV03_00 (256-byte Queue Meta Data v3.0)."""

    qmd_major_version: int = 3
    qmd_version: int = 0
    qmd_group_id: int = 0x3F
    sm_global_caching_enable: bool = True
    run_cta_in_one_sm_partition: bool = False
    is_queue: bool = False
    require_scheduling_pcas: bool = False
    api_visible_call_limit_no_check: bool = True
    sampler_index_via_header: bool = False
    cwd_membar_type: int = CWD_MEMBAR_L1_MEMBAR
    dependence_counter: int = 0

    invalidate_texture_header: bool = False
    invalidate_texture_sampler: bool = False
    invalidate_texture_data: bool = False
    invalidate_shader_data: bool = True
    invalidate_instruction: bool = False
    invalidate_shader_constant: bool = False

    grid: Tuple[int, int, int] = (1, 1, 1)
    block: Tuple[int, int, int] = (32, 1, 1)
    program_address: int = 0
    register_count: int = 32
    max_gpr: Optional[int] = None
    barrier_count: int = 1
    sass_version: int = 0x86  # 0x80=SM80, 0x86=SM86, 0x87=SM87

    shared_memory_size: int = 0
    min_sm_config_smem: int = 1
    target_sm_config_smem: int = 1
    max_sm_config_smem: int = 26  # 100 KiB default for SM86

    sm_disable_mask: int = 0
    local_mem_low_size: int = 0
    local_mem_high_size: int = 0

    dependent_qmd0_enable: bool = False
    dependent_qmd0_addr: int = 0
    dependent_qmd0_action: int = DEP_ACTION_INVALIDATE_COPY_SCHEDULE
    dependent_qmd0_prefetch: bool = False

    cbufs: List[ConstantBufferDesc] = field(
        default_factory=lambda: [ConstantBufferDesc() for _ in range(8)]
    )
    release0: ReleaseDesc = field(default_factory=ReleaseDesc)
    release1: ReleaseDesc = field(default_factory=ReleaseDesc)
    debug_id: int = 0

    def set_cbuf(self, idx: int, addr: int, size: int, *, invalidate: bool = False) -> None:
        if not 0 <= idx < 8:
            raise QmdValidationError(f"constant buffer index {idx} out of range 0..7")
        if size < 0 or (size & 0xF) != 0 or (size >> 4) > 0x1FFF:
            raise QmdValidationError(
                f"cbuf{idx} size {size:#x} must be non-negative, 16B aligned, and <= {0x1FFF << 4:#x}"
            )
        if addr < 0 or addr >= (1 << 49):
            raise QmdValidationError(f"cbuf{idx} addr {addr:#x} exceeds 49-bit VA")
        self.cbufs[idx] = ConstantBufferDesc(addr=addr, size=size, valid=True, invalidate=invalidate)

    def set_smem_auto(
        self, smem_bytes: int, arch: str = "SM86", *, uniform_carveout_kb: Optional[int] = None
    ) -> SmemCarveoutConfig:
        threads = self.block[0] * self.block[1] * self.block[2]
        cfg = gv100_get_hw_smem_sizes(
            smem_bytes, threads, arch=arch, uniform_carveout_kb=uniform_carveout_kb
        )
        self.shared_memory_size = cfg.aligned_smem_bytes
        self.min_sm_config_smem = cfg.min_hw
        self.target_sm_config_smem = cfg.target_hw
        self.max_sm_config_smem = cfg.max_hw
        return cfg

    def set_dependent(
        self,
        child_qmd_va: int,
        *,
        action: int = DEP_ACTION_INVALIDATE_COPY_SCHEDULE,
        prefetch: bool = False,
    ) -> None:
        if child_qmd_va < 0 or (child_qmd_va & 0xFF) != 0:
            raise QmdValidationError(
                f"dependent QMD VA {child_qmd_va:#x} must be non-negative and 256-byte aligned"
            )
        if (child_qmd_va >> 8) > 0xFFFFFFFF:
            raise QmdValidationError(
                f"dependent QMD VA {child_qmd_va:#x} exceeds 40-bit QMD pointer window"
            )
        if action not in (
            DEP_ACTION_INCREMENT_PUT,
            DEP_ACTION_SCHEDULE,
            DEP_ACTION_INVALIDATE_COPY_SCHEDULE,
            DEP_ACTION_DECREMENT_DEPENDENCE,
        ):
            raise QmdValidationError(f"invalid DEPENDENT_QMD0_ACTION {action}")
        self.dependent_qmd0_enable = True
        self.dependent_qmd0_addr = child_qmd_va
        self.dependent_qmd0_action = action
        self.dependent_qmd0_prefetch = prefetch

    def set_local_mem(self, low_bytes: int, high_bytes: int = 0) -> None:
        if low_bytes < 0 or high_bytes < 0:
            raise QmdValidationError("local memory sizes must be non-negative")
        aligned = (low_bytes + 0xF) & ~0xF
        if aligned > 0xFFFFF0 or high_bytes > 0xFFFFFF:
            raise QmdValidationError("local memory size exceeds 24-bit QMD field")
        self.local_mem_low_size = aligned
        self.local_mem_high_size = high_bytes

    def set_invalidate_all(self) -> None:
        self.invalidate_texture_header = True
        self.invalidate_texture_sampler = True
        self.invalidate_texture_data = True
        self.invalidate_shader_data = True
        self.invalidate_instruction = True
        self.invalidate_shader_constant = True

    def validate(self) -> None:
        if (self.qmd_major_version, self.qmd_version) != (3, 0):
            raise QmdValidationError(
                f"expected QMD v3.0, got v{self.qmd_major_version}.{self.qmd_version}"
            )
        if not 0 <= self.qmd_group_id <= 0x3F:
            raise QmdValidationError(f"qmd_group_id={self.qmd_group_id:#x} outside 0..0x3f")
        if not 0 <= self.dependence_counter <= 0xFFFF:
            raise QmdValidationError(f"dependence_counter={self.dependence_counter} outside 0..0xffff")
        if self.cwd_membar_type not in (CWD_MEMBAR_L1_NONE, CWD_MEMBAR_L1_SYSMEMBAR, CWD_MEMBAR_L1_MEMBAR):
            raise QmdValidationError(f"invalid cwd_membar_type={self.cwd_membar_type}")
        if not 0 <= self.sass_version <= 0xFF:
            raise QmdValidationError(f"sass_version={self.sass_version:#x} outside 0..0xff")
        if not 0 <= self.sm_disable_mask < (1 << 64):
            raise QmdValidationError("sm_disable_mask must be 64-bit unsigned")
        if not 0 <= self.debug_id < (1 << 64):
            raise QmdValidationError("debug_id must be 64-bit unsigned")
        gx, gy, gz = self.grid
        if gx <= 0 or gy <= 0 or gz <= 0 or gy > 0xFFFF or gz > 0xFFFF or gx > 0xFFFFFFFF:
            raise QmdValidationError(f"invalid grid dimensions {self.grid}")
        bx, by, bz = self.block
        if bx <= 0 or by <= 0 or bz <= 0 or bx * by * bz > 1024:
            raise QmdValidationError(f"invalid CTA block dimensions {self.block}")
        if self.program_address < 0 or self.program_address >= (1 << 49):
            raise QmdValidationError(f"program_address {self.program_address:#x} exceeds 49-bit VA")
        validate_reg_count(self.register_count, self.max_gpr)
        if not 0 <= self.barrier_count <= 16:
            raise QmdValidationError(f"barrier_count={self.barrier_count} outside 0..16")
        if self.shared_memory_size < 0 or self.shared_memory_size > 0x3FFFF or (self.shared_memory_size & 0xFF) != 0:
            raise QmdValidationError(
                f"shared_memory_size {self.shared_memory_size:#x} must be 256-byte aligned and <= 0x3ffff"
            )
        for label, code in (
            ("min_sm_config_smem", self.min_sm_config_smem),
            ("target_sm_config_smem", self.target_sm_config_smem),
            ("max_sm_config_smem", self.max_sm_config_smem),
        ):
            if not 1 <= code <= 0x3F:
                raise QmdValidationError(f"QMDv03_00 {label}={code} outside legal 6-bit range 1..63")
        if not (self.min_sm_config_smem <= self.target_sm_config_smem <= self.max_sm_config_smem):
            raise QmdValidationError(
                f"SMEM carveout codes must satisfy min <= target <= max, got "
                f"({self.min_sm_config_smem}, {self.target_sm_config_smem}, {self.max_sm_config_smem})"
            )
        if (
            self.local_mem_low_size < 0
            or self.local_mem_low_size > 0xFFFFF0
            or (self.local_mem_low_size & 0xF) != 0
        ):
            raise QmdValidationError(
                f"local_mem_low_size {self.local_mem_low_size:#x} must be 16B aligned and <= 0xfffff0"
            )
        if self.local_mem_high_size < 0 or self.local_mem_high_size > 0xFFFFFF:
            raise QmdValidationError(
                f"local_mem_high_size {self.local_mem_high_size:#x} outside 0..0xffffff"
            )
        if self.dependent_qmd0_enable:
            if self.dependent_qmd0_addr < 0 or (self.dependent_qmd0_addr & 0xFF) != 0:
                raise QmdValidationError("dependent_qmd0_addr must be non-negative and 256-byte aligned")
            if (self.dependent_qmd0_addr >> 8) > 0xFFFFFFFF:
                raise QmdValidationError(
                    f"dependent_qmd0_addr {self.dependent_qmd0_addr:#x} exceeds 40-bit QMD pointer window"
                )
            if self.dependent_qmd0_action not in (
                DEP_ACTION_INCREMENT_PUT,
                DEP_ACTION_SCHEDULE,
                DEP_ACTION_INVALIDATE_COPY_SCHEDULE,
                DEP_ACTION_DECREMENT_DEPENDENCE,
            ):
                raise QmdValidationError(
                    f"invalid DEPENDENT_QMD0_ACTION {self.dependent_qmd0_action}"
                )
        if len(self.cbufs) != 8:
            raise QmdValidationError(f"expected 8 cbuf descriptors, got {len(self.cbufs)}")
        for idx, cb in enumerate(self.cbufs):
            if cb.valid:
                if cb.addr < 0 or cb.addr >= (1 << 49):
                    raise QmdValidationError(f"cbuf{idx} addr {cb.addr:#x} exceeds 49-bit VA")
                if cb.size < 0 or (cb.size & 0xF) != 0 or (cb.size >> 4) > 0x1FFF:
                    raise QmdValidationError(
                        f"cbuf{idx} size {cb.size:#x} must be 16B aligned and <= {0x1FFF << 4:#x}"
                    )
        for idx, rel in enumerate((self.release0, self.release1)):
            if rel.enable:
                if rel.addr < 0 or rel.addr >= (1 << 40):
                    raise QmdValidationError(f"release{idx} addr {rel.addr:#x} exceeds 40-bit VA")
                if rel.structure_size not in (
                    REL_STRUCT_FOUR_WORDS,
                    REL_STRUCT_ONE_WORD,
                    REL_STRUCT_TWO_WORDS,
                ):
                    raise QmdValidationError(
                        f"release{idx} invalid structure_size={rel.structure_size} (must be 0, 1, or 2)"
                    )
                if rel.membar_type not in (MEMBAR_FE_NONE, MEMBAR_FE_SYSMEMBAR):
                    raise QmdValidationError(f"release{idx} invalid membar_type={rel.membar_type}")
                if rel.payload < 0 or rel.payload >= (1 << 64):
                    raise QmdValidationError(f"release{idx} payload out of 64-bit unsigned range")
                if rel.structure_size == REL_STRUCT_FOUR_WORDS and (rel.addr & 0xF) != 0:
                    raise QmdValidationError(
                        f"release{idx} FOUR_WORDS PTIMER record addr {rel.addr:#x} must be 16B aligned"
                    )
                if rel.structure_size == REL_STRUCT_TWO_WORDS and (rel.addr & 0x7) != 0:
                    raise QmdValidationError(
                        f"release{idx} TWO_WORDS record addr {rel.addr:#x} must be 8B aligned"
                    )
                if rel.structure_size == REL_STRUCT_ONE_WORD and (rel.addr & 0x3) != 0:
                    raise QmdValidationError(
                        f"release{idx} ONE_WORD semaphore addr {rel.addr:#x} must be 4B aligned"
                    )

    def pack_dwords(self) -> List[int]:
        self.validate()
        w = [0] * QMD_NUM_DWORDS
        f = V03_FIELDS
        set_mw(w, *f["QMD_GROUP_ID"], self.qmd_group_id)
        set_mw(w, *f["SM_GLOBAL_CACHING_ENABLE"], int(self.sm_global_caching_enable))
        set_mw(w, *f["RUN_CTA_IN_ONE_SM_PARTITION"], int(self.run_cta_in_one_sm_partition))
        set_mw(w, *f["IS_QUEUE"], int(self.is_queue))
        set_mw(w, *f["REQUIRE_SCHEDULING_PCAS"], int(self.require_scheduling_pcas))
        set_mw(w, *f["DEPENDENCE_COUNTER"], self.dependence_counter)
        set_mw(w, *f["INV_TEXTURE_HEADER"], int(self.invalidate_texture_header))
        set_mw(w, *f["INV_TEXTURE_SAMPLER"], int(self.invalidate_texture_sampler))
        set_mw(w, *f["INV_TEXTURE_DATA"], int(self.invalidate_texture_data))
        set_mw(w, *f["INV_SHADER_DATA"], int(self.invalidate_shader_data))
        set_mw(w, *f["INV_INSTRUCTION"], int(self.invalidate_instruction))
        set_mw(w, *f["INV_SHADER_CONSTANT"], int(self.invalidate_shader_constant))
        set_mw(w, *f["CWD_MEMBAR_TYPE"], self.cwd_membar_type)
        set_mw(w, *f["API_VISIBLE_CALL_LIMIT"], int(self.api_visible_call_limit_no_check))
        set_mw(w, *f["SAMPLER_INDEX"], int(self.sampler_index_via_header))
        set_mw(w, *f["CTA_RASTER_WIDTH"], self.grid[0])
        set_mw(w, *f["CTA_RASTER_HEIGHT"], self.grid[1])
        set_mw(w, *f["CTA_RASTER_DEPTH"], self.grid[2])
        if self.dependent_qmd0_enable:
            set_mw(w, *f["DEPENDENT_QMD0_POINTER"], self.dependent_qmd0_addr >> 8)
            set_mw(w, *f["DEPENDENT_QMD0_ENABLE"], 1)
            set_mw(w, *f["DEPENDENT_QMD0_ACTION"], self.dependent_qmd0_action)
            set_mw(w, *f["DEPENDENT_QMD0_PREFETCH"], int(self.dependent_qmd0_prefetch))
        set_mw(w, *f["SHARED_MEMORY_SIZE"], self.shared_memory_size)
        set_mw(w, *f["MIN_SM_CONFIG_SHARED_MEM_SIZE"], self.min_sm_config_smem)
        set_mw(w, *f["MAX_SM_CONFIG_SHARED_MEM_SIZE"], self.max_sm_config_smem)
        set_mw(w, *f["QMD_VERSION"], self.qmd_version)
        set_mw(w, *f["QMD_MAJOR_VERSION"], self.qmd_major_version)
        set_mw(w, *f["CTA_THREAD_DIMENSION0"], self.block[0])
        set_mw(w, *f["CTA_THREAD_DIMENSION1"], self.block[1])
        set_mw(w, *f["CTA_THREAD_DIMENSION2"], self.block[2])
        set_mw(w, *f["REGISTER_COUNT_V"], self.register_count)
        set_mw(w, *f["TARGET_SM_CONFIG_SHARED_MEM_SIZE"], self.target_sm_config_smem)
        set_mw(w, *f["SM_DISABLE_MASK_LOWER"], self.sm_disable_mask & 0xFFFFFFFF)
        set_mw(w, *f["SM_DISABLE_MASK_UPPER"], (self.sm_disable_mask >> 32) & 0xFFFFFFFF)
        set_mw(w, *f["SHADER_LOCAL_MEMORY_LOW_SIZE"], self.local_mem_low_size)
        set_mw(w, *f["SHADER_LOCAL_MEMORY_HIGH_SIZE"], self.local_mem_high_size)
        set_mw(w, *f["BARRIER_COUNT"], self.barrier_count)
        set_mw(w, *f["PROGRAM_ADDRESS_LOWER"], self.program_address & 0xFFFFFFFF)
        set_mw(w, *f["PROGRAM_ADDRESS_UPPER"], (self.program_address >> 32) & 0x1FFFF)
        set_mw(w, *f["SASS_VERSION"], self.sass_version)
        set_mw(w, *f["DEBUG_ID_LOWER"], self.debug_id & 0xFFFFFFFF)
        set_mw(w, *f["DEBUG_ID_UPPER"], (self.debug_id >> 32) & 0xFFFFFFFF)

        for i, cb in enumerate(self.cbufs):
            if cb.valid:
                set_mw(w, 640 + i, 640 + i, 1)
                set_mw(w, 1055 + 64 * i, 1024 + 64 * i, cb.addr & 0xFFFFFFFF)
                set_mw(w, 1072 + 64 * i, 1056 + 64 * i, (cb.addr >> 32) & 0x1FFFF)
                set_mw(w, 1074 + 64 * i, 1074 + 64 * i, int(cb.invalidate))
                set_mw(w, 1087 + 64 * i, 1075 + 64 * i, cb.size >> 4)

        for tag, rel in (("RELEASE0", self.release0), ("RELEASE1", self.release1)):
            if rel.enable:
                set_mw(w, *f[f"{tag}_ADDRESS_LOWER"], rel.addr & 0xFFFFFFFF)
                set_mw(w, *f[f"{tag}_ADDRESS_UPPER"], (rel.addr >> 32) & 0xFF)
                set_mw(w, *f[f"{tag}_MEMBAR_TYPE"], rel.membar_type)
                set_mw(w, *f[f"{tag}_REDUCTION_OP"], rel.reduction_op)
                set_mw(w, *f[f"{tag}_ENABLE"], 1)
                set_mw(w, *f[f"{tag}_REDUCTION_FORMAT"], rel.reduction_format)
                set_mw(w, *f[f"{tag}_REDUCTION_ENABLE"], int(rel.reduction_enable))
                set_mw(w, *f[f"{tag}_TRAP_TYPE"], rel.trap_type)
                set_mw(w, *f[f"{tag}_PAYLOAD64B"], int(rel.payload64b))
                set_mw(w, *f[f"{tag}_STRUCTURE_SIZE"], rel.structure_size)
                set_mw(w, *f[f"{tag}_PAYLOAD_LOWER"], rel.payload & 0xFFFFFFFF)
                set_mw(w, *f[f"{tag}_PAYLOAD_UPPER"], (rel.payload >> 32) & 0xFFFFFFFF)
        return w

    def pack(self) -> bytes:
        return struct.pack(f"<{QMD_NUM_DWORDS}I", *self.pack_dwords())

    @classmethod
    def unpack(cls, raw: bytes) -> "QmdV03_00":
        if len(raw) != QMD_SIZE_BYTES:
            raise QmdValidationError(f"QMD must be exactly {QMD_SIZE_BYTES} bytes, got {len(raw)}")
        w = list(struct.unpack(f"<{QMD_NUM_DWORDS}I", raw))
        f = V03_FIELDS
        major = get_mw(w, *f["QMD_MAJOR_VERSION"])
        minor = get_mw(w, *f["QMD_VERSION"])
        if (major, minor) != (3, 0):
            raise QmdValidationError(f"not a QMD v3.0 image (decoded version {major}.{minor})")
        q = cls(
            qmd_major_version=major,
            qmd_version=minor,
            qmd_group_id=get_mw(w, *f["QMD_GROUP_ID"]),
            sm_global_caching_enable=bool(get_mw(w, *f["SM_GLOBAL_CACHING_ENABLE"])),
            run_cta_in_one_sm_partition=bool(get_mw(w, *f["RUN_CTA_IN_ONE_SM_PARTITION"])),
            is_queue=bool(get_mw(w, *f["IS_QUEUE"])),
            require_scheduling_pcas=bool(get_mw(w, *f["REQUIRE_SCHEDULING_PCAS"])),
            api_visible_call_limit_no_check=bool(get_mw(w, *f["API_VISIBLE_CALL_LIMIT"])),
            sampler_index_via_header=bool(get_mw(w, *f["SAMPLER_INDEX"])),
            cwd_membar_type=get_mw(w, *f["CWD_MEMBAR_TYPE"]),
            dependence_counter=get_mw(w, *f["DEPENDENCE_COUNTER"]),
            invalidate_texture_header=bool(get_mw(w, *f["INV_TEXTURE_HEADER"])),
            invalidate_texture_sampler=bool(get_mw(w, *f["INV_TEXTURE_SAMPLER"])),
            invalidate_texture_data=bool(get_mw(w, *f["INV_TEXTURE_DATA"])),
            invalidate_shader_data=bool(get_mw(w, *f["INV_SHADER_DATA"])),
            invalidate_instruction=bool(get_mw(w, *f["INV_INSTRUCTION"])),
            invalidate_shader_constant=bool(get_mw(w, *f["INV_SHADER_CONSTANT"])),
            grid=(
                get_mw(w, *f["CTA_RASTER_WIDTH"]),
                get_mw(w, *f["CTA_RASTER_HEIGHT"]),
                get_mw(w, *f["CTA_RASTER_DEPTH"]),
            ),
            block=(
                get_mw(w, *f["CTA_THREAD_DIMENSION0"]),
                get_mw(w, *f["CTA_THREAD_DIMENSION1"]),
                get_mw(w, *f["CTA_THREAD_DIMENSION2"]),
            ),
            program_address=(
                get_mw(w, *f["PROGRAM_ADDRESS_LOWER"])
                | (get_mw(w, *f["PROGRAM_ADDRESS_UPPER"]) << 32)
            ),
            register_count=get_mw(w, *f["REGISTER_COUNT_V"]),
            barrier_count=get_mw(w, *f["BARRIER_COUNT"]),
            sass_version=get_mw(w, *f["SASS_VERSION"]),
            shared_memory_size=get_mw(w, *f["SHARED_MEMORY_SIZE"]),
            min_sm_config_smem=get_mw(w, *f["MIN_SM_CONFIG_SHARED_MEM_SIZE"]),
            target_sm_config_smem=get_mw(w, *f["TARGET_SM_CONFIG_SHARED_MEM_SIZE"]),
            max_sm_config_smem=get_mw(w, *f["MAX_SM_CONFIG_SHARED_MEM_SIZE"]),
            sm_disable_mask=(
                get_mw(w, *f["SM_DISABLE_MASK_LOWER"])
                | (get_mw(w, *f["SM_DISABLE_MASK_UPPER"]) << 32)
            ),
            local_mem_low_size=get_mw(w, *f["SHADER_LOCAL_MEMORY_LOW_SIZE"]),
            local_mem_high_size=get_mw(w, *f["SHADER_LOCAL_MEMORY_HIGH_SIZE"]),
            dependent_qmd0_enable=bool(get_mw(w, *f["DEPENDENT_QMD0_ENABLE"])),
            dependent_qmd0_addr=get_mw(w, *f["DEPENDENT_QMD0_POINTER"]) << 8,
            dependent_qmd0_action=get_mw(w, *f["DEPENDENT_QMD0_ACTION"]),
            dependent_qmd0_prefetch=bool(get_mw(w, *f["DEPENDENT_QMD0_PREFETCH"])),
            debug_id=(
                get_mw(w, *f["DEBUG_ID_LOWER"]) | (get_mw(w, *f["DEBUG_ID_UPPER"]) << 32)
            ),
        )
        for i in range(8):
            valid = bool(get_mw(w, 640 + i, 640 + i))
            addr = get_mw(w, 1055 + 64 * i, 1024 + 64 * i) | (
                get_mw(w, 1072 + 64 * i, 1056 + 64 * i) << 32
            )
            inv = bool(get_mw(w, 1074 + 64 * i, 1074 + 64 * i))
            size = get_mw(w, 1087 + 64 * i, 1075 + 64 * i) << 4
            q.cbufs[i] = ConstantBufferDesc(addr=addr, size=size, valid=valid, invalidate=inv)

        for attr, tag in (("release0", "RELEASE0"), ("release1", "RELEASE1")):
            en = bool(get_mw(w, *f[f"{tag}_ENABLE"]))
            setattr(
                q,
                attr,
                ReleaseDesc(
                    enable=en,
                    addr=(
                        get_mw(w, *f[f"{tag}_ADDRESS_LOWER"])
                        | (get_mw(w, *f[f"{tag}_ADDRESS_UPPER"]) << 32)
                    ),
                    payload=(
                        get_mw(w, *f[f"{tag}_PAYLOAD_LOWER"])
                        | (get_mw(w, *f[f"{tag}_PAYLOAD_UPPER"]) << 32)
                    ),
                    structure_size=get_mw(w, *f[f"{tag}_STRUCTURE_SIZE"]),
                    membar_type=get_mw(w, *f[f"{tag}_MEMBAR_TYPE"]),
                    reduction_enable=bool(get_mw(w, *f[f"{tag}_REDUCTION_ENABLE"])),
                    reduction_op=get_mw(w, *f[f"{tag}_REDUCTION_OP"]),
                    reduction_format=get_mw(w, *f[f"{tag}_REDUCTION_FORMAT"]),
                    trap_type=get_mw(w, *f[f"{tag}_TRAP_TYPE"]),
                    payload64b=bool(get_mw(w, *f[f"{tag}_PAYLOAD64B"])),
                ),
            )
        return q

    def pretty_format(self) -> str:
        lines = [
            f"NVC7C0_QMDV03_00 (v{self.qmd_major_version}.{self.qmd_version}, sass=0x{self.sass_version:02x})",
            f"  grid={self.grid} block={self.block} regs={self.register_count} bars={self.barrier_count}",
            f"  program=0x{self.program_address:012x} sm_caching={int(self.sm_global_caching_enable)} dep_cnt={self.dependence_counter}",
            f"  smem={self.shared_memory_size}B carveout(min/tgt/max)=({self.min_sm_config_smem}/{self.target_sm_config_smem}/{self.max_sm_config_smem})",
        ]
        if self.dependent_qmd0_enable:
            lines.append(
                f"  dep_qmd0=0x{self.dependent_qmd0_addr:010x} action={self.dependent_qmd0_action} prefetch={int(self.dependent_qmd0_prefetch)}"
            )
        for i, cb in enumerate(self.cbufs):
            if cb.valid:
                lines.append(f"  cbuf[{i}]=0x{cb.addr:012x} size={cb.size}B inv={int(cb.invalidate)}")
        for tag, rel in (("release0", self.release0), ("release1", self.release1)):
            if rel.enable:
                lines.append(
                    f"  {tag}=0x{rel.addr:010x} struct={rel.structure_size} membar={rel.membar_type} payload=0x{rel.payload:x}"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Volta NVC3C0_QMDV02_02 (SM70) — 256 Bytes (Matching engine/driver/nvrm_consts.inc)
# ---------------------------------------------------------------------------


V02_FIELDS: Dict[str, Tuple[int, int]] = {
    "QMD_GROUP_ID": (133, 128),
    "SM_GLOBAL_CACHING_ENABLE": (134, 134),
    "SEMAPHORE_RELEASE_ENABLE0": (138, 138),
    "SEMAPHORE_RELEASE_ENABLE1": (139, 139),
    "DEPENDENT_QMD_SCHEDULE_ENABLE": (141, 141),
    "DEPENDENT_QMD_TYPE": (142, 142),
    "INV_SHADER_DATA": (189, 189),
    "INV_INSTRUCTION": (190, 190),
    "INV_SHADER_CONSTANT": (191, 191),
    "RELEASE_MEMBAR_TYPE": (366, 366),
    "CWD_MEMBAR_TYPE": (369, 368),
    "API_VISIBLE_CALL_LIMIT": (378, 378),
    "SAMPLER_INDEX": (382, 382),
    "CTA_RASTER_WIDTH": (415, 384),
    "CTA_RASTER_HEIGHT": (431, 416),
    "CTA_RASTER_DEPTH": (463, 448),
    "DEPENDENT_QMD_POINTER": (511, 480),
    "SHARED_MEMORY_SIZE": (561, 544),
    "MIN_SM_CONFIG_SHARED_MEM_SIZE": (568, 562),
    "MAX_SM_CONFIG_SHARED_MEM_SIZE": (575, 569),
    "QMD_VERSION": (579, 576),
    "QMD_MAJOR_VERSION": (583, 580),
    "CTA_THREAD_DIMENSION0": (607, 592),
    "CTA_THREAD_DIMENSION1": (623, 608),
    "CTA_THREAD_DIMENSION2": (639, 624),
    "REGISTER_COUNT_V": (656, 648),
    "TARGET_SM_CONFIG_SHARED_MEM_SIZE": (663, 657),
    "RELEASE0_ADDRESS_LOWER": (767, 736),
    "RELEASE0_ADDRESS_UPPER": (775, 768),
    "RELEASE0_REDUCTION_OP": (790, 788),
    "RELEASE0_REDUCTION_FORMAT": (793, 792),
    "RELEASE0_REDUCTION_ENABLE": (794, 794),
    "RELEASE0_STRUCTURE_SIZE": (799, 799),
    "RELEASE0_PAYLOAD": (831, 800),
    "RELEASE1_ADDRESS_LOWER": (863, 832),
    "RELEASE1_ADDRESS_UPPER": (871, 864),
    "RELEASE1_REDUCTION_OP": (886, 884),
    "RELEASE1_REDUCTION_FORMAT": (889, 888),
    "RELEASE1_REDUCTION_ENABLE": (890, 890),
    "RELEASE1_STRUCTURE_SIZE": (895, 895),
    "RELEASE1_PAYLOAD": (927, 896),
    "SHADER_LOCAL_MEMORY_LOW_SIZE": (951, 928),
    "BARRIER_COUNT": (959, 955),
    "SHADER_LOCAL_MEMORY_HIGH_SIZE": (983, 960),
    "REGISTER_COUNT": (991, 984),
    "SHADER_LOCAL_MEMORY_CRS_SIZE": (1015, 992),
    "SASS_VERSION": (1023, 1016),
    "PROGRAM_ADDRESS_LOWER": (1567, 1536),
    "PROGRAM_ADDRESS_UPPER": (1584, 1568),
}


@dataclass
class QmdV02_02:
    """Bit-exact Volta SM70 NVC3C0_QMDV02_02 (matching voltasm nvrm_consts.inc)."""

    qmd_major_version: int = 2
    qmd_version: int = 2
    qmd_group_id: int = 0x3F
    sm_global_caching_enable: bool = True
    release_membar_type: int = MEMBAR_FE_SYSMEMBAR
    cwd_membar_type: int = CWD_MEMBAR_L1_MEMBAR
    api_visible_call_limit_no_check: bool = True
    sampler_index_via_header: bool = True

    invalidate_shader_data: bool = True
    invalidate_instruction: bool = False
    invalidate_shader_constant: bool = False

    grid: Tuple[int, int, int] = (1, 1, 1)
    block: Tuple[int, int, int] = (32, 1, 1)
    program_address: int = 0
    register_count: int = 32
    max_gpr: Optional[int] = None
    barrier_count: int = 1
    sass_version: int = 0x70

    shared_memory_size: int = 0x400
    min_sm_config_smem: int = 0x11   # 64 KiB uniform carveout
    target_sm_config_smem: int = 0x11
    max_sm_config_smem: int = 0x19   # 96 KiB max on GV100

    local_mem_low_size: int = 0
    local_mem_high_size: int = 0
    local_mem_crs_size: int = 0

    dependent_qmd_enable: bool = False
    dependent_qmd_addr: int = 0
    dependent_qmd_type_grid: bool = True

    cbufs: List[ConstantBufferDesc] = field(
        default_factory=lambda: [ConstantBufferDesc() for _ in range(8)]
    )
    release0: ReleaseDesc = field(default_factory=ReleaseDesc)
    release1: ReleaseDesc = field(default_factory=ReleaseDesc)

    def set_cbuf(self, idx: int, addr: int, size: int, *, invalidate: bool = False) -> None:
        if not 0 <= idx < 8:
            raise QmdValidationError(f"constant buffer index {idx} out of range 0..7")
        if addr < 0 or addr >= (1 << 49):
            raise QmdValidationError(f"cbuf{idx} addr {addr:#x} exceeds 49-bit VA")
        if size < 0 or (size & 0xF) != 0 or (size >> 4) > 0x1FFF:
            raise QmdValidationError(f"cbuf{idx} size {size:#x} invalid")
        self.cbufs[idx] = ConstantBufferDesc(addr=addr, size=size, valid=True, invalidate=invalidate)

    def set_smem_auto(
        self, smem_bytes: int, *, uniform_carveout_kb: Optional[int] = 64
    ) -> SmemCarveoutConfig:
        threads = self.block[0] * self.block[1] * self.block[2]
        cfg = gv100_get_hw_smem_sizes(
            smem_bytes, threads, arch="SM70", uniform_carveout_kb=uniform_carveout_kb
        )
        self.shared_memory_size = max(0x400, cfg.aligned_smem_bytes)
        self.min_sm_config_smem = cfg.min_hw
        self.target_sm_config_smem = cfg.target_hw
        self.max_sm_config_smem = cfg.max_hw
        return cfg

    def validate(self) -> None:
        if (self.qmd_major_version, self.qmd_version) != (2, 2):
            raise QmdValidationError(
                f"expected QMD v2.2, got v{self.qmd_major_version}.{self.qmd_version}"
            )
        if not 0 <= self.qmd_group_id <= 0x3F:
            raise QmdValidationError(f"qmd_group_id={self.qmd_group_id:#x} outside 0..0x3f")
        if self.cwd_membar_type not in (CWD_MEMBAR_L1_NONE, CWD_MEMBAR_L1_SYSMEMBAR, CWD_MEMBAR_L1_MEMBAR):
            raise QmdValidationError(f"QMDv02_02 invalid cwd_membar_type={self.cwd_membar_type}")
        if not 0 <= self.sass_version <= 0xFF:
            raise QmdValidationError(f"sass_version={self.sass_version:#x} outside 0..0xff")
        gx, gy, gz = self.grid
        if gx <= 0 or gy <= 0 or gz <= 0 or gy > 0xFFFF or gz > 0xFFFF or gx > 0xFFFFFFFF:
            raise QmdValidationError(f"invalid grid dimensions {self.grid}")
        bx, by, bz = self.block
        if bx <= 0 or by <= 0 or bz <= 0 or bx * by * bz > 1024:
            raise QmdValidationError(f"invalid CTA block dimensions {self.block}")
        if self.program_address < 0 or self.program_address >= (1 << 49):
            raise QmdValidationError(f"program_address {self.program_address:#x} exceeds 49-bit VA")
        validate_reg_count(self.register_count, self.max_gpr)
        if not 0 <= self.barrier_count <= 16:
            raise QmdValidationError(f"barrier_count={self.barrier_count} outside 0..16")
        if self.shared_memory_size < 0 or self.shared_memory_size > 0x3FFFF or (self.shared_memory_size & 0xFF) != 0:
            raise QmdValidationError(
                f"shared_memory_size {self.shared_memory_size:#x} must be 256-byte aligned and <= 0x3ffff"
            )
        for label, code in (
            ("min_sm_config_smem", self.min_sm_config_smem),
            ("target_sm_config_smem", self.target_sm_config_smem),
            ("max_sm_config_smem", self.max_sm_config_smem),
        ):
            if not 1 <= code <= 0x7F:
                raise QmdValidationError(f"QMDv02_02 {label}={code} outside legal 7-bit range 1..127")
        if not (self.min_sm_config_smem <= self.target_sm_config_smem <= self.max_sm_config_smem):
            raise QmdValidationError(
                f"SMEM carveout codes must satisfy min <= target <= max, got "
                f"({self.min_sm_config_smem}, {self.target_sm_config_smem}, {self.max_sm_config_smem})"
            )
        if (
            self.local_mem_low_size < 0
            or self.local_mem_low_size > 0xFFFFF0
            or (self.local_mem_low_size & 0xF) != 0
        ):
            raise QmdValidationError(
                f"QMDv02_02 local_mem_low_size {self.local_mem_low_size:#x} must be 16B aligned and <= 0xfffff0"
            )
        if self.local_mem_high_size < 0 or self.local_mem_high_size > 0xFFFFFF:
            raise QmdValidationError(f"QMDv02_02 local_mem_high_size out of range")
        if self.local_mem_crs_size < 0 or self.local_mem_crs_size > 0xFFFFFF:
            raise QmdValidationError(f"QMDv02_02 local_mem_crs_size out of range")
        if self.release_membar_type not in (MEMBAR_FE_NONE, MEMBAR_FE_SYSMEMBAR):
            raise QmdValidationError(f"QMDv02_02 invalid release_membar_type={self.release_membar_type}")
        if self.dependent_qmd_enable:
            if self.dependent_qmd_addr < 0 or (self.dependent_qmd_addr & 0xFF) != 0:
                raise QmdValidationError("dependent_qmd_addr must be non-negative and 256-byte aligned")
            if (self.dependent_qmd_addr >> 8) > 0xFFFFFFFF:
                raise QmdValidationError("dependent_qmd_addr exceeds 40-bit QMD pointer window")
        if len(self.cbufs) != 8:
            raise QmdValidationError(f"expected 8 cbuf descriptors, got {len(self.cbufs)}")
        for idx, cb in enumerate(self.cbufs):
            if cb.valid:
                if cb.addr < 0 or cb.addr >= (1 << 49):
                    raise QmdValidationError(f"QMDv02_02 cbuf{idx} addr {cb.addr:#x} exceeds 49-bit VA")
                if cb.size < 0 or (cb.size & 0xF) != 0 or (cb.size >> 4) > 0x1FFF:
                    raise QmdValidationError(f"QMDv02_02 cbuf{idx} size {cb.size:#x} invalid")
        for idx, rel in enumerate((self.release0, self.release1)):
            if rel.enable:
                if rel.addr < 0 or rel.addr >= (1 << 40):
                    raise QmdValidationError(f"QMDv02_02 release{idx} addr {rel.addr:#x} exceeds 40-bit VA")
                if rel.structure_size not in (REL_STRUCT_FOUR_WORDS, REL_STRUCT_ONE_WORD):
                    raise QmdValidationError(
                        f"QMDv02_02 release{idx} only supports FOUR_WORDS(0) or ONE_WORD(1)"
                    )
                if rel.payload < 0 or rel.payload > 0xFFFFFFFF:
                    raise QmdValidationError(f"QMDv02_02 release{idx} payload exceeds 32 bits")
                if rel.structure_size == REL_STRUCT_FOUR_WORDS and (rel.addr & 0xF) != 0:
                    raise QmdValidationError(f"QMDv02_02 release{idx} 4W address must be 16B aligned")
                if rel.structure_size == REL_STRUCT_ONE_WORD and (rel.addr & 0x3) != 0:
                    raise QmdValidationError(f"QMDv02_02 release{idx} 1W address must be 4B aligned")

    def pack_dwords(self) -> List[int]:
        self.validate()
        w = [0] * QMD_NUM_DWORDS
        f = V02_FIELDS
        set_mw(w, *f["QMD_GROUP_ID"], self.qmd_group_id)
        set_mw(w, *f["SM_GLOBAL_CACHING_ENABLE"], int(self.sm_global_caching_enable))
        set_mw(w, *f["SEMAPHORE_RELEASE_ENABLE0"], int(self.release0.enable))
        set_mw(w, *f["SEMAPHORE_RELEASE_ENABLE1"], int(self.release1.enable))
        if self.dependent_qmd_enable:
            set_mw(w, *f["DEPENDENT_QMD_SCHEDULE_ENABLE"], 1)
            set_mw(w, *f["DEPENDENT_QMD_TYPE"], int(self.dependent_qmd_type_grid))
            set_mw(w, *f["DEPENDENT_QMD_POINTER"], self.dependent_qmd_addr >> 8)
        set_mw(w, *f["INV_SHADER_DATA"], int(self.invalidate_shader_data))
        set_mw(w, *f["INV_INSTRUCTION"], int(self.invalidate_instruction))
        set_mw(w, *f["INV_SHADER_CONSTANT"], int(self.invalidate_shader_constant))
        set_mw(w, *f["RELEASE_MEMBAR_TYPE"], self.release_membar_type)
        set_mw(w, *f["CWD_MEMBAR_TYPE"], self.cwd_membar_type)
        set_mw(w, *f["API_VISIBLE_CALL_LIMIT"], int(self.api_visible_call_limit_no_check))
        set_mw(w, *f["SAMPLER_INDEX"], int(self.sampler_index_via_header))
        set_mw(w, *f["CTA_RASTER_WIDTH"], self.grid[0])
        set_mw(w, *f["CTA_RASTER_HEIGHT"], self.grid[1])
        set_mw(w, *f["CTA_RASTER_DEPTH"], self.grid[2])
        set_mw(w, *f["SHARED_MEMORY_SIZE"], self.shared_memory_size)
        set_mw(w, *f["MIN_SM_CONFIG_SHARED_MEM_SIZE"], self.min_sm_config_smem)
        set_mw(w, *f["MAX_SM_CONFIG_SHARED_MEM_SIZE"], self.max_sm_config_smem)
        set_mw(w, *f["QMD_VERSION"], self.qmd_version)
        set_mw(w, *f["QMD_MAJOR_VERSION"], self.qmd_major_version)
        set_mw(w, *f["CTA_THREAD_DIMENSION0"], self.block[0])
        set_mw(w, *f["CTA_THREAD_DIMENSION1"], self.block[1])
        set_mw(w, *f["CTA_THREAD_DIMENSION2"], self.block[2])
        set_mw(w, *f["REGISTER_COUNT_V"], self.register_count)
        set_mw(w, *f["REGISTER_COUNT"], min(self.register_count, 255))
        set_mw(w, *f["TARGET_SM_CONFIG_SHARED_MEM_SIZE"], self.target_sm_config_smem)
        set_mw(w, *f["SHADER_LOCAL_MEMORY_LOW_SIZE"], self.local_mem_low_size)
        set_mw(w, *f["SHADER_LOCAL_MEMORY_HIGH_SIZE"], self.local_mem_high_size)
        set_mw(w, *f["SHADER_LOCAL_MEMORY_CRS_SIZE"], self.local_mem_crs_size)
        set_mw(w, *f["BARRIER_COUNT"], self.barrier_count)
        set_mw(w, *f["SASS_VERSION"], self.sass_version)
        set_mw(w, *f["PROGRAM_ADDRESS_LOWER"], self.program_address & 0xFFFFFFFF)
        set_mw(w, *f["PROGRAM_ADDRESS_UPPER"], (self.program_address >> 32) & 0x1FFFF)

        for i, cb in enumerate(self.cbufs):
            if cb.valid:
                set_mw(w, 640 + i, 640 + i, 1)
                set_mw(w, 1055 + 64 * i, 1024 + 64 * i, cb.addr & 0xFFFFFFFF)
                set_mw(w, 1072 + 64 * i, 1056 + 64 * i, (cb.addr >> 32) & 0x1FFFF)
                set_mw(w, 1074 + 64 * i, 1074 + 64 * i, int(cb.invalidate))
                set_mw(w, 1087 + 64 * i, 1075 + 64 * i, cb.size >> 4)

        for tag, rel in (("RELEASE0", self.release0), ("RELEASE1", self.release1)):
            if rel.enable:
                if rel.structure_size not in (REL_STRUCT_FOUR_WORDS, REL_STRUCT_ONE_WORD):
                    raise QmdValidationError(
                        f"QMDv02_02 {tag} only supports FOUR_WORDS(0) or ONE_WORD(1)"
                    )
                if rel.structure_size == REL_STRUCT_FOUR_WORDS and (rel.addr & 0xF) != 0:
                    raise QmdValidationError(f"QMDv02_02 {tag} 4W address must be 16B aligned")
                set_mw(w, *f[f"{tag}_ADDRESS_LOWER"], rel.addr & 0xFFFFFFFF)
                set_mw(w, *f[f"{tag}_ADDRESS_UPPER"], (rel.addr >> 32) & 0xFF)
                set_mw(w, *f[f"{tag}_REDUCTION_OP"], rel.reduction_op)
                set_mw(w, *f[f"{tag}_REDUCTION_FORMAT"], rel.reduction_format)
                set_mw(w, *f[f"{tag}_REDUCTION_ENABLE"], int(rel.reduction_enable))
                set_mw(w, *f[f"{tag}_STRUCTURE_SIZE"], rel.structure_size)
                set_mw(w, *f[f"{tag}_PAYLOAD"], rel.payload & 0xFFFFFFFF)
        return w

    def pack(self) -> bytes:
        return struct.pack(f"<{QMD_NUM_DWORDS}I", *self.pack_dwords())

    @classmethod
    def unpack(cls, raw: bytes) -> "QmdV02_02":
        if len(raw) != QMD_SIZE_BYTES:
            raise QmdValidationError(f"QMD must be exactly {QMD_SIZE_BYTES} bytes, got {len(raw)}")
        w = list(struct.unpack(f"<{QMD_NUM_DWORDS}I", raw))
        f = V02_FIELDS
        major = get_mw(w, *f["QMD_MAJOR_VERSION"])
        minor = get_mw(w, *f["QMD_VERSION"])
        if (major, minor) != (2, 2):
            raise QmdValidationError(f"not a QMD v2.2 image (decoded version {major}.{minor})")
        q = cls(
            qmd_major_version=major,
            qmd_version=minor,
            qmd_group_id=get_mw(w, *f["QMD_GROUP_ID"]),
            sm_global_caching_enable=bool(get_mw(w, *f["SM_GLOBAL_CACHING_ENABLE"])),
            release_membar_type=get_mw(w, *f["RELEASE_MEMBAR_TYPE"]),
            cwd_membar_type=get_mw(w, *f["CWD_MEMBAR_TYPE"]),
            api_visible_call_limit_no_check=bool(get_mw(w, *f["API_VISIBLE_CALL_LIMIT"])),
            sampler_index_via_header=bool(get_mw(w, *f["SAMPLER_INDEX"])),
            invalidate_shader_data=bool(get_mw(w, *f["INV_SHADER_DATA"])),
            invalidate_instruction=bool(get_mw(w, *f["INV_INSTRUCTION"])),
            invalidate_shader_constant=bool(get_mw(w, *f["INV_SHADER_CONSTANT"])),
            grid=(
                get_mw(w, *f["CTA_RASTER_WIDTH"]),
                get_mw(w, *f["CTA_RASTER_HEIGHT"]),
                get_mw(w, *f["CTA_RASTER_DEPTH"]),
            ),
            block=(
                get_mw(w, *f["CTA_THREAD_DIMENSION0"]),
                get_mw(w, *f["CTA_THREAD_DIMENSION1"]),
                get_mw(w, *f["CTA_THREAD_DIMENSION2"]),
            ),
            program_address=(
                get_mw(w, *f["PROGRAM_ADDRESS_LOWER"])
                | (get_mw(w, *f["PROGRAM_ADDRESS_UPPER"]) << 32)
            ),
            register_count=get_mw(w, *f["REGISTER_COUNT_V"]),
            barrier_count=get_mw(w, *f["BARRIER_COUNT"]),
            sass_version=get_mw(w, *f["SASS_VERSION"]),
            shared_memory_size=get_mw(w, *f["SHARED_MEMORY_SIZE"]),
            min_sm_config_smem=get_mw(w, *f["MIN_SM_CONFIG_SHARED_MEM_SIZE"]),
            target_sm_config_smem=get_mw(w, *f["TARGET_SM_CONFIG_SHARED_MEM_SIZE"]),
            max_sm_config_smem=get_mw(w, *f["MAX_SM_CONFIG_SHARED_MEM_SIZE"]),
            local_mem_low_size=get_mw(w, *f["SHADER_LOCAL_MEMORY_LOW_SIZE"]),
            local_mem_high_size=get_mw(w, *f["SHADER_LOCAL_MEMORY_HIGH_SIZE"]),
            local_mem_crs_size=get_mw(w, *f["SHADER_LOCAL_MEMORY_CRS_SIZE"]),
            dependent_qmd_enable=bool(get_mw(w, *f["DEPENDENT_QMD_SCHEDULE_ENABLE"])),
            dependent_qmd_addr=get_mw(w, *f["DEPENDENT_QMD_POINTER"]) << 8,
            dependent_qmd_type_grid=bool(get_mw(w, *f["DEPENDENT_QMD_TYPE"])),
        )
        for i in range(8):
            valid = bool(get_mw(w, 640 + i, 640 + i))
            addr = get_mw(w, 1055 + 64 * i, 1024 + 64 * i) | (
                get_mw(w, 1072 + 64 * i, 1056 + 64 * i) << 32
            )
            inv = bool(get_mw(w, 1074 + 64 * i, 1074 + 64 * i))
            size = get_mw(w, 1087 + 64 * i, 1075 + 64 * i) << 4
            q.cbufs[i] = ConstantBufferDesc(addr=addr, size=size, valid=valid, invalidate=inv)

        for attr, tag, en_key in (
            ("release0", "RELEASE0", "SEMAPHORE_RELEASE_ENABLE0"),
            ("release1", "RELEASE1", "SEMAPHORE_RELEASE_ENABLE1"),
        ):
            en = bool(get_mw(w, *f[en_key]))
            setattr(
                q,
                attr,
                ReleaseDesc(
                    enable=en,
                    addr=(
                        get_mw(w, *f[f"{tag}_ADDRESS_LOWER"])
                        | (get_mw(w, *f[f"{tag}_ADDRESS_UPPER"]) << 32)
                    ),
                    payload=get_mw(w, *f[f"{tag}_PAYLOAD"]),
                    structure_size=get_mw(w, *f[f"{tag}_STRUCTURE_SIZE"]),
                    membar_type=q.release_membar_type,
                    reduction_enable=bool(get_mw(w, *f[f"{tag}_REDUCTION_ENABLE"])),
                    reduction_op=get_mw(w, *f[f"{tag}_REDUCTION_OP"]),
                    reduction_format=get_mw(w, *f[f"{tag}_REDUCTION_FORMAT"]),
                ),
            )
        return q

    def pretty_format(self) -> str:
        lines = [
            f"NVC3C0_QMDV02_02 (v{self.qmd_major_version}.{self.qmd_version}, sass=0x{self.sass_version:02x})",
            f"  grid={self.grid} block={self.block} regs={self.register_count} bars={self.barrier_count}",
            f"  program=0x{self.program_address:012x} sm_caching={int(self.sm_global_caching_enable)}",
            f"  smem={self.shared_memory_size}B carveout(min/tgt/max)=({self.min_sm_config_smem}/{self.target_sm_config_smem}/{self.max_sm_config_smem})",
        ]
        if self.dependent_qmd_enable:
            lines.append(
                f"  dep_qmd=0x{self.dependent_qmd_addr:010x} type_grid={int(self.dependent_qmd_type_grid)}"
            )
        for i, cb in enumerate(self.cbufs):
            if cb.valid:
                lines.append(f"  cbuf[{i}]=0x{cb.addr:012x} size={cb.size}B inv={int(cb.invalidate)}")
        for tag, rel in (("release0", self.release0), ("release1", self.release1)):
            if rel.enable:
                lines.append(
                    f"  {tag}=0x{rel.addr:010x} struct={rel.structure_size} membar={self.release_membar_type} payload=0x{rel.payload:x}"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Zero-CPU-Stall Per-QMD Hardware PTIMER Profiling (Volta & Ampere)


@dataclass(frozen=True)
class PtimerSample:
    slot: int
    payload: int
    ptimer_ns: int
    delta_ns: Optional[int]


def configure_ptimer_profiling(
    qmd: QmdV03_00 | QmdV02_02,
    ts_record_va: int,
    ts_payload: int,
    *,
    sem_va: Optional[int] = None,
    sem_payload: Optional[int] = None,
) -> None:
    """Attach zero-stall release0 16B PTIMER record + optional release1 semaphore.

    Mirrors ga10b_gr.c's dual-release ring pattern for chained DEPENDENT_QMD
    graphs: release0 writes {payload, 0, PTIMER_lo, PTIMER_hi} (16 bytes) and
    release1 updates the channel completion semaphore without host CPU stalls.
    """
    if ts_record_va < 0 or ts_record_va >= (1 << 40):
        raise QmdValidationError(f"PTIMER record VA {ts_record_va:#x} outside 40-bit VA range")
    if ts_record_va & 0xF:
        raise QmdValidationError(
            f"PTIMER 16-byte record VA {ts_record_va:#x} must be 16-byte aligned"
        )
    if ts_payload <= 0 or ts_payload > 0xFFFFFFFF:
        raise QmdValidationError(f"ts_payload {ts_payload} must be in 1..0xffffffff")

    qmd.release0 = ReleaseDesc(
        enable=True,
        addr=ts_record_va,
        payload=ts_payload,
        structure_size=REL_STRUCT_FOUR_WORDS,
        membar_type=MEMBAR_FE_SYSMEMBAR,
        reduction_enable=False,
        payload64b=False,
    )
    if isinstance(qmd, QmdV02_02):
        qmd.release_membar_type = MEMBAR_FE_SYSMEMBAR

    if sem_va is not None:
        if sem_va < 0 or sem_va >= (1 << 40):
            raise QmdValidationError(f"semaphore VA {sem_va:#x} outside 40-bit VA range")
        if sem_va & 0x3:
            raise QmdValidationError(f"semaphore VA {sem_va:#x} must be 4-byte aligned")
        sp = ts_payload if sem_payload is None else sem_payload
        max_sp = 0xFFFFFFFF if isinstance(qmd, QmdV02_02) else ((1 << 64) - 1)
        if sp < 0 or sp > max_sp:
            raise QmdValidationError(f"sem_payload {sp} out of legal range [0, {max_sp:#x}]")
        qmd.release1 = ReleaseDesc(
            enable=True,
            addr=sem_va,
            payload=sp,
            structure_size=REL_STRUCT_ONE_WORD,
            membar_type=MEMBAR_FE_SYSMEMBAR,
            reduction_enable=False,
            payload64b=False,
        )


def pack_ptimer_record(payload: int, ptimer_ns: int) -> bytes:
    """Encode a hardware 16-byte FOUR_WORDS release record {payload, 0, ts_lo, ts_hi}."""
    if payload < 0 or payload > 0xFFFFFFFF:
        raise QmdValidationError(f"PTIMER payload {payload} outside 32-bit unsigned range")
    if ptimer_ns < 0 or ptimer_ns >= (1 << 64):
        raise QmdValidationError(f"PTIMER timestamp {ptimer_ns} outside 64-bit unsigned range")
    return struct.pack(
        "<IIII",
        payload,
        0,
        ptimer_ns & 0xFFFFFFFF,
        (ptimer_ns >> 32) & 0xFFFFFFFF,
    )


def parse_ptimer_record(
    raw16: bytes, *, expected_payload: Optional[int] = None, slot: int = 0
) -> PtimerSample:
    """Parse a 16-byte hardware FOUR_WORDS release0 PTIMER record."""
    if len(raw16) != 16:
        raise QmdValidationError(f"PTIMER record must be 16 bytes, got {len(raw16)}")
    pay_lo, pay_hi, ts_lo, ts_hi = struct.unpack("<IIII", raw16)
    if pay_hi != 0:
        raise QmdValidationError(f"slot {slot}: unexpected non-zero payload_hi={pay_hi:#x}")
    if expected_payload is not None and pay_lo != expected_payload:
        raise QmdValidationError(
            f"slot {slot}: payload mismatch (got {pay_lo:#x}, expected {expected_payload:#x})"
        )
    ts = ts_lo | (ts_hi << 32)
    if ts == 0:
        raise QmdValidationError(f"slot {slot}: zero PTIMER timestamp (QMD not retired?)")
    return PtimerSample(slot=slot, payload=pay_lo, ptimer_ns=ts, delta_ns=None)


def parse_ptimer_ring(
    buf: bytes, count: int, *, first_payload: Optional[int] = 1
) -> List[PtimerSample]:
    """Decode a contiguous ring of `count` 16-byte PTIMER records with nanosecond deltas."""
    if count < 0 or len(buf) < count * 16:
        raise QmdValidationError(f"ring buffer ({len(buf)}B) too small for {count} slots")
    out: List[PtimerSample] = []
    prev_ts: Optional[int] = None
    for i in range(count):
        exp = None if first_payload is None else (first_payload + i)
        rec = parse_ptimer_record(buf[i * 16 : (i + 1) * 16], expected_payload=exp, slot=i)
        delta = None if prev_ts is None else (rec.ptimer_ns - prev_ts)
        if delta is not None and delta < 0:
            raise QmdValidationError(
                f"slot {i}: non-monotonic PTIMER ({rec.ptimer_ns} < {prev_ts})"
            )
        out.append(PtimerSample(slot=i, payload=rec.payload, ptimer_ns=rec.ptimer_ns, delta_ns=delta))
        prev_ts = rec.ptimer_ns
    return out


# ---------------------------------------------------------------------------
# Hardware warp_esr[15:0] Enum Decoder (Explicitly NOT a Bitmask)
# ---------------------------------------------------------------------------


WARP_ESR_ERRORS: Dict[int, Tuple[str, str, str]] = {
    0x00: ("NONE", "No warp exception recorded", "No action required."),
    0x01: ("STACK_ERROR", "Hardware call/sync stack error", "Check convergence stack depth."),
    0x02: ("API_STACK_ERROR", "API call stack overflow", "Verify API_VISIBLE_CALL_LIMIT_NO_CHECK in QMD."),
    0x03: ("RET_EMPTY_STACK_ERROR", "RET executed on empty call stack", "Verify CALL/RET pairing."),
    0x04: ("PC_WRAP", "Instruction PC wrapped past 32-bit boundary", "Check branch offset sign extension."),
    0x05: ("MISALIGNED_PC", "Branch target not 16-byte aligned", "Ensure BRA/BSSY targets are 16B aligned."),
    0x06: ("PC_OVERFLOW", "PC exceeded mapped shader program range", "Check missing EXIT or corrupt BRA target."),
    0x07: ("MISALIGNED_IMMC_ADDR", "Misaligned constant cache address", "Align c[bank][off] to element size."),
    0x08: ("MISALIGNED_REG", "Odd/unaligned GPR pair on 64b/128b op", "Align .64 to R%2==0 and .128 to R%4==0."),
    0x09: ("ILLEGAL_INSTR_ENCODING", "Invalid SASS opcode or control word", "Check stall 12..15 has yield=1 and valid SM opcode."),
    0x0A: ("ILLEGAL_SPH_INSTR_COMBO", "Illegal shader program header combo", "Verify compute class QMD vs graphics SPH."),
    0x0B: ("ILLEGAL_INSTR_PARAM", "Illegal instruction operand parameter", "Check special register or barrier index (0..5, not 6)."),
    0x0C: ("INVALID_CONST_ADDR", "Constant memory access out of range", "Check cbuf size_shifted4 in QMD."),
    0x0D: ("OOR_REG", "Out-of-range GPR index", "Set QMD REGISTER_COUNT_V >= max_gpr + 3 (top 2 GPRs reserved)."),
    0x0E: ("OOR_ADDR", "Out-of-range local/shared memory address", "Check SMEM size and per-TPC SLM non-throttled window."),
    0x0F: ("MISALIGNED_ADDR", "Unaligned global/shared/local address", "Check address alignment and fixed-latency ALU->LSU stall floor."),
    0x10: ("INVALID_ADDR_SPACE", "Invalid generic/global address space", "On SM80/SM86, load 0 from c[0x0][0x118] into hidden .E UR pair."),
    0x11: ("ILLEGAL_INSTR_PARAM2", "Secondary illegal instruction parameter", "Verify instruction modifiers against SM ISA."),
    0x12: ("INVALID_CONST_ADDR_LDC", "Out-of-bounds LDC constant buffer load", "Check CONSTANT_BUFFER_VALID and SIZE_SHIFTED4."),
    0x13: ("GEOMETRY_SM_ERROR", "Geometry stage SM exception", "Not applicable to pure compute QMD launches."),
    0x14: ("DIVERGENT_REC_PC", "Divergent reconvergence PC", "Check BSSY/BSYNC pairing under Volta/Ampere ITS."),
    0x15: ("WARP_EXIT", "Unexpected warp exit exception", "Check predicated EXIT inside divergent barrier regions."),
    0x16: ("STACK_OVERFLOW", "Hardware call/local stack overflow", "Increase QMD SHADER_LOCAL_MEMORY_LOW_SIZE and per-TPC SLM."),
    0x17: ("MMU_FAULT", "GPU GMMU page fault on global load/store", "Check mapped GPU VA range and UVM peer permissions."),
    0x18: ("TEX_FORMAT", "Invalid texture format descriptor", "Verify TIC header format."),
    0x19: ("TEX_LAYOUT", "Invalid texture memory layout", "Verify TIC pitch/block-linear layout."),
    0x20: ("MMU_NACK", "GPU MMU translation NACK", "Verify GMMU page directory and bus/peer mapping."),
    0x21: ("ARRIVE", "Illegal barrier arrive operation", "Check BARRIER_COUNT in QMD matches active barriers."),
}


@dataclass(frozen=True)
class WarpEsrDecoded:
    raw: int
    error_code: int
    name: str
    upper_bits: int
    description: str
    remediation: str

    def format_diagnostic(self, pc: Optional[int] = None) -> str:
        pc_s = f" pc=0x{pc:08x}" if pc is not None else ""
        return (
            f"warp_esr=0x{self.raw:08x}{pc_s} -> enum[15:0]=0x{self.error_code:04x} "
            f"{self.name} (upper=0x{self.upper_bits:04x}): {self.description} | Fix: {self.remediation}"
        )


def decode_warp_esr(esr_u32: int) -> WarpEsrDecoded:
    """Decode NVIDIA SM HWW_WARP_ESR register.

    CRITICAL HARDWARE LAW: warp_esr[15:0] is an integer ENUM error code
    (not a bitmask!). For example, 0x0005000d has enum 0x000d = OOR_REG.
    """
    raw = esr_u32 & 0xFFFFFFFF
    code = raw & 0xFFFF
    upper = (raw >> 16) & 0xFFFF
    if code in WARP_ESR_ERRORS:
        name, desc, fix = WARP_ESR_ERRORS[code]
    else:
        name = f"UNKNOWN_0x{code:04X}"
        desc = "Undocumented warp_esr[15:0] enum code"
        fix = "Inspect SM HWW_WARP_ESR_PC and cross-check hw_gr header."
    return WarpEsrDecoded(
        raw=raw,
        error_code=code,
        name=name,
        upper_bits=upper,
        description=desc,
        remediation=fix,
    )


# ---------------------------------------------------------------------------
# Minimal NVK Ampere (NVC7C0) Compute Pushbuffer Helper
# ---------------------------------------------------------------------------


def nvm_inc_header(subc: int, method: int, count: int) -> int:
    """Encode a standard NVIDIA GP-FIFO incrementing method header."""
    if not 0 <= subc <= 7:
        raise QmdValidationError(f"invalid subchannel {subc}")
    if (method & 3) != 0 or method < 0 or method >= 0x4000:
        raise QmdValidationError(f"invalid method offset {method:#x}")
    if not 1 <= count <= 0x1FFF:
        raise QmdValidationError(f"invalid method dword count {count}")
    return (2 << 28) | (count << 16) | (subc << 13) | (method >> 2)


def calc_slm_non_throttled_per_tpc(
    local_per_lane: int,
    *,
    warps_per_sm: int = 48,
    sms_per_tpc: int = 2,
) -> int:
    """Compute per-TPC SET_SHADER_LOCAL_MEMORY_NON_THROTTLED size (NVK formula).

    Formula (Mesa NVK / ewokos ga10b_gr.c):
      per_warp = align(local_per_lane * 32, 0x200)
      per_tpc  = align(per_warp * warps_per_sm * sms_per_tpc, 0x8000)
    """
    if local_per_lane < 0:
        raise QmdValidationError(f"negative local_per_lane={local_per_lane}")
    if warps_per_sm <= 0 or sms_per_tpc <= 0:
        raise QmdValidationError(
            f"warps_per_sm={warps_per_sm} and sms_per_tpc={sms_per_tpc} must be positive"
        )
    per_warp = ((local_per_lane * 32) + 0x1FF) & ~0x1FF
    per_tpc = ((per_warp * warps_per_sm * sms_per_tpc) + 0x7FFF) & ~0x7FFF
    return per_tpc


def build_ampere_compute_pushbuffer(
    qmd_gpu_va: int,
    local_mem_va: int,
    *,
    local_per_lane: int = 0,
    tpc_count: int = 1,
    local_mem_pool_bytes: Optional[int] = None,
    warps_per_sm: int = 48,
    sms_per_tpc: int = 2,
    shared_window_hi: int = 0xFE,
    local_window_hi: int = 0xFF,
    subc: int = SUBCH_COMPUTE,
    compute_class: int = AMPERE_COMPUTE_B,
    pcas2_action: int = PCAS2_ACTION_INVALIDATE_COPY_SCHEDULE,
    emit_wfi: bool = False,
) -> List[int]:
    """Emit minimal NVK-compatible Ampere NVC7C0 compute dispatch pushbuffer.

    Enforces subc != 0 (subchannel 0 rejects 0xC7C0 with fe_hww_esr=0x80000002),
    256B-aligned QMD VA, per-TPC NON_THROTTLED sizing, and local pool capacity.
    """
    if subc == SUBCH_GPFIFO:
        raise QmdValidationError(
            "subchannel 0 is reserved for GPFIFO; Ampere 0xC7C0 requires subchannel 1"
        )
    if qmd_gpu_va < 0 or (qmd_gpu_va & 0xFF) != 0:
        raise QmdValidationError(
            f"qmd_gpu_va {qmd_gpu_va:#x} must be non-negative and 256-byte aligned"
        )
    if (qmd_gpu_va >> 8) > 0xFFFFFFFF:
        raise QmdValidationError(f"qmd_gpu_va {qmd_gpu_va:#x} exceeds 40-bit PCAS window")
    if local_mem_va < 0 or local_mem_va >= (1 << 49):
        raise QmdValidationError(f"local_mem_va {local_mem_va:#x} outside 49-bit VA range")
    if not 0 <= pcas2_action <= 0xF:
        raise QmdValidationError(f"pcas2_action {pcas2_action:#x} outside 4-bit range 0..0xf")
    if not 0 <= shared_window_hi <= 0x1FFFF or not 0 <= local_window_hi <= 0x1FFFF:
        raise QmdValidationError("shared/local window hi must be 17-bit unsigned")
    if tpc_count <= 0:
        raise QmdValidationError(f"tpc_count must be positive, got {tpc_count}")

    per_tpc = calc_slm_non_throttled_per_tpc(
        local_per_lane, warps_per_sm=warps_per_sm, sms_per_tpc=sms_per_tpc
    )
    if local_mem_pool_bytes is not None and per_tpc * tpc_count > local_mem_pool_bytes:
        raise QmdValidationError(
            f"shader local pool too small: need {per_tpc * tpc_count}B "
            f"(per_tpc={per_tpc}B * {tpc_count} TPCs) > pool={local_mem_pool_bytes}B"
        )

    pb: List[int] = [
        nvm_inc_header(subc, NVC7C0_SET_OBJECT, 1),
        compute_class & 0xFFFFFFFF,
        nvm_inc_header(subc, NVC7C0_SET_SHADER_LOCAL_MEMORY_A, 2),
        (local_mem_va >> 32) & 0x1FFFF,
        local_mem_va & 0xFFFFFFFF,
        nvm_inc_header(subc, NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2),
        shared_window_hi & 0x1FFFF,
        0,
        nvm_inc_header(subc, NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2),
        local_window_hi & 0x1FFFF,
        0,
        nvm_inc_header(subc, NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3),
        (per_tpc >> 32) & 0xFF,
        per_tpc & 0xFFFFFFFF,
        0xFF,  # C.MAX_SM_COUNT (NVK)
        nvm_inc_header(subc, NVC7C0_SEND_PCAS_A, 1),
        (qmd_gpu_va >> 8) & 0xFFFFFFFF,
        nvm_inc_header(subc, NVC7C0_SEND_SIGNALING_PCAS2_B, 1),
        pcas2_action & 0xF,
    ]
    if emit_wfi:
        pb.extend([nvm_inc_header(subc, NVC7C0_WAIT_FOR_IDLE, 1), 0])
    return pb


def decode_pushbuffer(dwords: Sequence[int]) -> List[Tuple[int, int, List[int]]]:
    """Decode incrementing GP-FIFO method packets into (subc, method_byte_off, args)."""
    out: List[Tuple[int, int, List[int]]] = []
    i = 0
    n = len(dwords)
    while i < n:
        hdr = dwords[i] & 0xFFFFFFFF
        mode = (hdr >> 28) & 0xF
        if mode != 2:
            raise QmdValidationError(f"dword[{i}]: unsupported GP-FIFO header mode {mode}")
        cnt = (hdr >> 16) & 0x1FFF
        subc = (hdr >> 13) & 0x7
        mthd = (hdr & 0xFFF) << 2
        if i + 1 + cnt > n:
            raise QmdValidationError(f"dword[{i}]: truncated packet (need {cnt} args)")
        out.append((subc, mthd, [dwords[j] & 0xFFFFFFFF for j in range(i + 1, i + 1 + cnt)]))
        i += 1 + cnt
    return out


__all__ = [
    "QMD_SIZE_BYTES",
    "QMD_NUM_DWORDS",
    "VOLTA_COMPUTE_A",
    "AMPERE_COMPUTE_A",
    "AMPERE_COMPUTE_B",
    "SUBCH_GPFIFO",
    "SUBCH_COMPUTE",
    "SUBCH_COPY",
    "NVC7C0_SET_OBJECT",
    "NVC7C0_WAIT_FOR_IDLE",
    "NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A",
    "NVC7C0_SEND_PCAS_A",
    "NVC7C0_SEND_SIGNALING_PCAS2_B",
    "NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A",
    "NVC7C0_SET_SHADER_LOCAL_MEMORY_A",
    "NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A",
    "PCAS2_ACTION_INVALIDATE_COPY_SCHEDULE",
    "DEP_ACTION_INVALIDATE_COPY_SCHEDULE",
    "DEP_ACTION_DECREMENT_DEPENDENCE",
    "REL_STRUCT_FOUR_WORDS",
    "REL_STRUCT_ONE_WORD",
    "REL_STRUCT_TWO_WORDS",
    "MEMBAR_FE_NONE",
    "MEMBAR_FE_SYSMEMBAR",
    "CWD_MEMBAR_L1_NONE",
    "CWD_MEMBAR_L1_SYSMEMBAR",
    "CWD_MEMBAR_L1_MEMBAR",
    "MAX_USABLE_GPR",
    "MAX_DECLARED_REGS",
    "HW_RESERVED_GPRS",
    "ARCH_SMEM_SPECS",
    "QmdValidationError",
    "set_mw",
    "get_mw",
    "required_reg_count",
    "validate_reg_count",
    "smem_kb_to_hw",
    "hw_to_smem_kb",
    "SmemCarveoutConfig",
    "gv100_get_hw_smem_sizes",
    "ConstantBufferDesc",
    "ReleaseDesc",
    "V03_FIELDS",
    "V02_FIELDS",
    "QmdV03_00",
    "QmdV02_02",
    "PtimerSample",
    "configure_ptimer_profiling",
    "pack_ptimer_record",
    "parse_ptimer_record",
    "parse_ptimer_ring",
    "WARP_ESR_ERRORS",
    "WarpEsrDecoded",
    "decode_warp_esr",
    "nvm_inc_header",
    "calc_slm_non_throttled_per_tpc",
    "build_ampere_compute_pushbuffer",
    "decode_pushbuffer",
]
