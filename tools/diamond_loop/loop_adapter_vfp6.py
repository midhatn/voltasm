# SPDX-License-Identifier: MIT
"""
Project Diamond-Loop — Loop Adapter Runtime, Virtual State Cache,
EchoLock/Riccati Guards & Volta SM70 Binary Exporter.

Bit-exact PyTorch parity with ``jasontitus/loopedqwen`` (v3.1 AND v4/v4.1
Wide-Open-Channel checkpoints, exact 682-key schema):
  - Single shared ``WorkspaceEntry`` with ``[max_extra, D]`` ``pass``/``rem``
    gate tables, dual-epsilon law (``1e-5`` RMSNorm vs ``1e-6`` ``_rms_match``),
    and ``delta_rms_match=True`` (``v4/v4.1`` ``tanh(gm) * rms_match(delta, a)``).
  - ``16`` shared ``CrossPassMixer`` modules (one per core layer, all receiving
    the SAME previous-pass exit ``s_{p-1}`` from L39) with ``[max_extra, D]``
    ``dkappa``/``gamma`` pass/rem tables and ``delta_rms_match=True``
    (``tanh(dk)`` + ``tanh(g) * rms_match(delta, x)``).
  - Canonical ``6`` LoRA targets/layer (GDN: ``in_proj_qkv, in_proj_a,
    in_proj_b, out_proj, up_proj, down_proj``; FA: ``q_proj, k_proj, v_proj,
    o_proj, up_proj, down_proj``) across ``16`` core layers (gated with
    ``[max_extra, r]`` ``pass_delta``/``rem_delta``) AND ``12`` coda layers
    (ungated ``coda.{0..11}.*``), yielding exact ``682`` keys for Qwen3.8-27B.
  - Unified canonical ``p_idx = clamp(p - 1, 0, max_trained_slot)`` and
    ``rem_idx = clamp(T - 1 - p, 0, max_trained_slot)`` with
    ``max_trained_slot = effective_t_max - 2`` (``2`` for v3.1 ``t_max=4``,
    ``1`` for v4/v4.1 ``t_max=3``).
  - Unlocked ``T >= 2 + LoopCD-Hidden`` (strictly ``<think>``-only), supporting
    ``ref="prev"|"first"``, exact ``1e-6`` RMS-match, and optional outlier guard.
  - Zero-logit-pass ``EchoLock`` adaptive halting + ``Riccati`` contraction
    damper (``rho <= 0.58`` on ``p >= 3``) matching ``loop_guards.py``.
  - ``VirtualLoopStateCache`` with ``visit_index`` isolation, lazy pass seeding,
    and CHASE bridging decaying skipped-pass GDN SSM states + mirroring Pass-0's
    4-tap ``conv1d`` ring buffer + synchronizing FA KV caches.
  - ``.dloop`` v2 (96B header + 128B-aligned payload, backward-compatible with
    v1 68B) and ``.safetensors`` + sibling ``ckpt_*.json`` loader.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as safetensors_save_file

    HAS_SAFETENSORS = True
except Exception:  # pragma: no cover
    safe_open = None
    safetensors_save_file = None
    HAS_SAFETENSORS = False


# =============================================================================
# Constants & .dloop Binary Format (v1 68B + v2 96B, 128B-Aligned SM70 Payload)
# =============================================================================

DLOOP_MAGIC = b"DLOOP70\x00"
DLOOP_BINARY_VERSION_V1 = 1
DLOOP_BINARY_VERSION = 2
DLOOP_BINARY_VERSION_V3 = 3
DLOOP_DATA_ALIGN = 128

DLOOP_HEADER_FMT = "<8sIIIIIIIIIIIIfff"
DLOOP_HEADER_BYTES = struct.calcsize(DLOOP_HEADER_FMT)  # 68 bytes

DLOOP_HEADER_V2_EXT_FMT = "<IIIIfII"
DLOOP_HEADER_V2_BYTES = DLOOP_HEADER_BYTES + struct.calcsize(DLOOP_HEADER_V2_EXT_FMT)  # 96 bytes
DLOOP_HEADER_V3_BYTES = DLOOP_HEADER_V2_BYTES  # 96 bytes (+88 n_ctas_coop, +92 scratch_bytes)

DLOOP_FLAG_LORA_FP16 = 1 << 0
DLOOP_FLAG_LORA_ON_PASS0 = 1 << 1
DLOOP_FLAG_GATE_PER_CHANNEL = 1 << 2
DLOOP_FLAG_DELTA_RMS_MATCH = 1 << 3
DLOOP_FLAG_CONTROL_T1 = 1 << 4
DLOOP_FLAG_LOOPCD_REF_FIRST = 1 << 5
DLOOP_FLAG_MATRICES_FP16 = 1 << 6
DLOOP_FLAG_PREFOLDED_GATES = 1 << 7

DLOOP_COOP_MAX_CTAS = 80
DLOOP_COOP_DEFAULT_CTAS = 80
DLOOP_COOP_SCRATCH_BYTES = 16384
DLOOP_COOP_SCRATCH_MAX_BYTES = 65536

LOOPCD_REF_PREV = 0
LOOPCD_REF_FIRST = 1

CANONICAL_GDN_LORA_TARGETS: Tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "up_proj",
    "down_proj",
)
CANONICAL_FA_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
)
CANONICAL_LORA_TARGETS: Tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
)

_FA_ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_MLP_PROJS = frozenset({"up_proj", "down_proj", "gate_proj"})


def _submod_for_proj(proj_name: str, is_fa: bool) -> str:
    if proj_name in _MLP_PROJS:
        return "mlp"
    if proj_name in _FA_ATTN_PROJS or is_fa:
        return "self_attn"
    return "linear_attn"


# =============================================================================
# 1. Configuration (Exact jasontitus/loopedqwen v3.1 & v4/v4.1 Schema)
# =============================================================================


@dataclass
class LoopAdapterConfig:
    """Architecture & inference configuration for a Looped-Qwen3.8-27B adapter."""

    num_layers: int = 64
    core_start: int = 24
    core_end: int = 40
    hidden_size: int = 5120
    max_passes: int = 8
    t_max: Optional[int] = None
    entry_rank: int = 128
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_layers: int = 12
    coda_lora_rank: int = 16
    rms_eps: float = 1e-5
    rms_match_eps: float = 1e-6
    delta_rms_match: bool = False
    control_t1: bool = False
    gate_per_channel: bool = True
    apply_lora_on_pass0: bool = False
    mixer_source: str = "pass_exit"
    loopcd_omega: float = 0.15
    loopcd_ref: str = "prev"
    loopcd_outlier_thresh: float = 0.0
    target_projections: Tuple[str, ...] = CANONICAL_LORA_TARGETS
    full_attention_period: int = 4
    gdn_conv_kernel_size: int = 4

    def __post_init__(self) -> None:
        if not (0 <= self.core_start < self.core_end <= self.num_layers):
            raise ValueError(
                f"Invalid core window [{self.core_start}, {self.core_end}) for num_layers={self.num_layers}"
            )
        if not (1 <= self.max_passes <= 8):
            raise ValueError(f"max_passes must be in [1, 8], got {self.max_passes}")
        if self.t_max is not None and not (1 <= int(self.t_max) <= 8):
            raise ValueError(f"t_max must be in [1, 8] or None, got {self.t_max}")
        if self.coda_lora_layers < 0:
            raise ValueError(f"coda_lora_layers must be >= 0, got {self.coda_lora_layers}")
        if self.mixer_source not in ("pass_exit", "layer_prev"):
            raise ValueError(f"Unsupported mixer_source={self.mixer_source!r}")
        if self.loopcd_ref not in ("prev", "first"):
            raise ValueError(f"Unsupported loopcd_ref={self.loopcd_ref!r}; expected 'prev' or 'first'")
        if self.rms_eps <= 0.0 or not math.isfinite(self.rms_eps):
            raise ValueError(f"rms_eps must be finite and positive, got {self.rms_eps}")
        if self.rms_match_eps <= 0.0 or not math.isfinite(self.rms_match_eps):
            raise ValueError(f"rms_match_eps must be finite and positive, got {self.rms_match_eps}")
        if self.gdn_conv_kernel_size < 1:
            raise ValueError(f"gdn_conv_kernel_size must be >= 1, got {self.gdn_conv_kernel_size}")
        self.target_projections = tuple(self.target_projections)

    @property
    def num_core_layers(self) -> int:
        return self.core_end - self.core_start

    @property
    def num_recurrent_passes(self) -> int:
        return max(0, self.max_passes - 1)

    @property
    def max_extra_passes(self) -> int:
        return max(0, self.max_passes - 1)

    @property
    def effective_t_max(self) -> int:
        return int(self.t_max) if self.t_max is not None else int(self.max_passes)

    @property
    def max_trained_slot(self) -> int:
        if self.max_extra_passes <= 0:
            return 0
        return max(0, min(self.max_extra_passes - 1, self.effective_t_max - 2))

    @property
    def coda_start(self) -> int:
        return self.core_end

    @property
    def coda_end(self) -> int:
        return min(self.num_layers, self.core_end + self.coda_lora_layers)

    def is_core_layer(self, layer_idx: int) -> bool:
        return self.core_start <= layer_idx < self.core_end

    def is_coda_layer(self, layer_idx: int) -> bool:
        return self.coda_start <= layer_idx < self.coda_end

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return ((layer_idx + 1) % self.full_attention_period) == 0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_projections"] = list(self.target_projections)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LoopAdapterConfig":
        raw = dict(data)
        if "target_projections" in raw:
            raw["target_projections"] = tuple(raw["target_projections"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_checkpoint_metadata(
        cls,
        meta_or_path: Union[Mapping[str, Any], str, Path],
        **overrides: Any,
    ) -> "LoopAdapterConfig":
        """Build config from a sibling ``ckpt_*.json`` metadata file or dict (flat or nested)."""
        if isinstance(meta_or_path, (str, Path)):
            p = Path(meta_or_path)
            if p.suffix == ".safetensors":
                p = p.with_suffix(".json")
            raw_obj = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw_obj = dict(meta_or_path)

        flat: Dict[str, Any] = {}
        for nest_key in ("config", "adapter_config", "loop_config"):
            if isinstance(raw_obj.get(nest_key), Mapping):
                for k, v in raw_obj[nest_key].items():
                    if not isinstance(v, Mapping) and v is not None:
                        flat[k] = v
        for k, v in raw_obj.items():
            if not isinstance(v, Mapping) and v is not None:
                flat[k] = v

        mapped: Dict[str, Any] = {}
        key_aliases = {
            "num_layers": "num_layers",
            "core_start": "core_start",
            "core_end": "core_end",
            "hidden_size": "hidden_size",
            "max_passes": "max_passes",
            "t_max": "t_max",
            "T_max": "t_max",
            "entry_rank": "entry_rank",
            "mixer_rank": "mixer_rank",
            "lora_rank": "lora_rank",
            "lora_alpha": "lora_alpha",
            "coda_lora_layers": "coda_lora_layers",
            "coda_lora_rank": "coda_lora_rank",
            "rms_eps": "rms_eps",
            "rms_match_eps": "rms_match_eps",
            "delta_rms_match": "delta_rms_match",
            "control_t1": "control_t1",
            "gate_per_channel": "gate_per_channel",
            "apply_lora_on_pass0": "apply_lora_on_pass0",
            "mixer_source": "mixer_source",
            "loop_cd_omega": "loopcd_omega",
            "loopcd_omega": "loopcd_omega",
            "loop_cd_ref": "loopcd_ref",
            "loopcd_ref": "loopcd_ref",
            "loop_cd_outlier_thresh": "loopcd_outlier_thresh",
            "loopcd_outlier_thresh": "loopcd_outlier_thresh",
        }
        for src_k, dst_k in key_aliases.items():
            if src_k in flat and flat[src_k] is not None:
                mapped[dst_k] = flat[src_k]

        if "t_max" not in mapped and "clamp_pass_idx" in flat and flat["clamp_pass_idx"] is not None:
            mapped["t_max"] = max(1, min(8, int(flat["clamp_pass_idx"]) + 2))
        if "t_max" not in mapped and "num_passes" in flat and flat["num_passes"] is not None:
            mapped["t_max"] = max(1, min(8, int(flat["num_passes"])))
        if "t_max" in mapped and "max_passes" not in mapped:
            mapped["max_passes"] = max(int(mapped["t_max"]), 8)

        mapped.update(overrides)
        return cls.from_dict(mapped)


# =============================================================================
# 2. Dual-Epsilon FP32 Primitives, Slot Indexing, LoopCD, EchoLock & Riccati
# =============================================================================


def rms_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))


def rms_match_fp32(delta: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact ``_rms_match(delta, ref, eps=1e-6)`` from ``looped_qwen38.py``."""
    df = delta.float()
    rf = ref.float()
    rms_d = torch.sqrt(df.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    rms_r = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return df * (rms_r / rms_d)


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Exact ``nn.RMSNorm`` from ``looped_qwen38.py`` (default ``eps=1e-5``)."""
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return xf * rrms * weight.float()


def resolve_slot_indices(
    pass_idx: int,
    total_passes: int,
    max_extra_passes: int,
    max_slot: Optional[int] = None,
    zero_based: bool = False,
) -> Tuple[int, int]:
    """Unified canonical ``(p_idx, rem_idx)`` slot index resolver with ``t_max`` clamping."""
    if max_extra_passes <= 0:
        return 0, 0
    cap = max_extra_passes - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    if zero_based:
        p_raw = max(0, int(pass_idx))
        r_raw = max(0, int(total_passes) - 2 - p_raw)
    else:
        p_raw = max(0, int(pass_idx) - 1)
        r_raw = max(0, int(total_passes) - 1 - int(pass_idx))
    return min(p_raw, cap), min(r_raw, cap)


def resolve_loopcd_omega(
    num_passes: int,
    in_think_mode: bool,
    omega: float = 0.15,
) -> float:
    """LoopCD-Hidden gate: unlocked for ``T >= 2``, STRICTLY ``<think>``-only!"""
    if num_passes < 2 or not in_think_mode:
        return 0.0
    return float(omega)


def loopcd_hidden(
    m_final: torch.Tensor,
    m_ref: Optional[torch.Tensor],
    omega: float,
    eps: float = 1e-6,
    zero_thresh: float = 1e-12,
    outlier_rms_thresh: float = 0.0,
) -> torch.Tensor:
    """Zero-parameter LoopCD-Hidden contrastive sharpening (``eps=1e-6``) with
    optional ``outlier_guarded_loopcd_hidden`` from ``loop_guards.py``.
    """
    if omega == 0.0 or m_ref is None:
        return m_final

    m_t = m_final.float()
    m_r = m_ref.float()
    h_cd = m_t + float(omega) * (m_t - m_r)
    z2 = float(zero_thresh) ** 2

    if outlier_rms_thresh <= 0.0:
        mean_cd2 = h_cd.pow(2).mean(dim=-1, keepdim=True)
        rms_cd = torch.sqrt(mean_cd2 + float(eps))
        rms_mt = torch.sqrt(m_t.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        scaled = h_cd * (rms_mt / rms_cd)
        degenerate = mean_cd2 <= z2
        out = torch.where(degenerate, m_t, scaled)
        return out.to(dtype=m_final.dtype)

    rms_all = torch.sqrt(m_t.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    keep_mask = m_t.abs() <= (float(outlier_rms_thresh) * rms_all)
    keep_f = keep_mask.float()
    cnt = keep_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    has_kept = keep_mask.any(dim=-1, keepdim=True)

    mean_cd2 = (h_cd.pow(2) * keep_f).sum(dim=-1, keepdim=True) / cnt
    mean_mt2 = (m_t.pow(2) * keep_f).sum(dim=-1, keepdim=True) / cnt
    rms_cd = torch.sqrt(mean_cd2 + float(eps))
    rms_mt = torch.sqrt(mean_mt2 + float(eps))
    scaled = h_cd * (rms_mt / rms_cd)

    use_scaled = keep_mask & has_kept & (mean_cd2 > z2)
    out = torch.where(use_scaled, scaled, m_t)
    return out.to(dtype=m_final.dtype)


# --- Zero-Logit-Pass EchoLock Halting & Riccati Contraction Damper ---


RICCATI_RHO_MAX: float = 0.618034


@dataclass
class EchoLockHaltingConfig:
    t_min: int = 2
    t_max: int = 4
    sr_halt: float = 0.25
    cos_halt: float = 0.85
    burst_sr: float = 0.35
    ema_alpha: float = 0.45
    burst_lock_steps: int = 2
    outlier_rms_thresh: float = 8.0

    def __post_init__(self) -> None:
        if not (1 <= int(self.t_min) <= int(self.t_max)):
            raise ValueError(f"Invalid [t_min, t_max]=[{self.t_min}, {self.t_max}]")
        if not (math.isfinite(float(self.ema_alpha)) and 0.0 <= float(self.ema_alpha) < 1.0):
            raise ValueError(f"ema_alpha must lie in [0, 1), got {self.ema_alpha!r}")


@dataclass
class EchoLockHaltingState:
    ema_sr: float = 0.0
    burst_lock: int = 0
    passes_run: int = 0

    def reset(self) -> None:
        self.ema_sr = 0.0
        self.burst_lock = 0
        self.passes_run = 0


@dataclass
class EchoLockHaltDecision:
    should_halt: bool
    reason: str
    sr_clean: float
    exit_cos: float
    ema_sr: float
    burst_lock: int


@torch.no_grad()
def compute_echolock_metrics(
    cur_exit: torch.Tensor,
    prev_exit: torch.Tensor,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1e-6,
) -> Tuple[float, float]:
    if cur_exit.shape != prev_exit.shape or cur_exit.numel() == 0:
        raise ValueError("cur_exit and prev_exit must share non-empty shape")
    cf = cur_exit.float()
    pf = prev_exit.float()
    if not (bool(torch.isfinite(cf).all().item()) and bool(torch.isfinite(pf).all().item())):
        raise ValueError("Non-finite state in compute_echolock_metrics")

    nc = float(torch.linalg.vector_norm(cf).item())
    np_ = float(torch.linalg.vector_norm(pf).item())
    if nc > 1e-18 and np_ > 1e-18:
        exit_cos = max(-1.0, min(1.0, float((pf * cf).sum().item()) / (nc * np_)))
    elif nc <= 1e-18 and np_ <= 1e-18:
        exit_cos = 1.0
    else:
        exit_cos = 0.0

    df = cf - pf
    if outlier_rms_thresh > 0.0:
        rms_c = torch.sqrt(cf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        km = cf.abs() <= (float(outlier_rms_thresh) * rms_c)
        diff_clean = torch.where(km, df, torch.zeros_like(df))
        prev_clean = torch.where(km, pf, torch.zeros_like(pf))
    else:
        diff_clean = df
        prev_clean = pf

    df_n = float(torch.linalg.vector_norm(diff_clean).item())
    pf_n = float(torch.linalg.vector_norm(prev_clean).item())
    sr_clean = df_n / (pf_n + float(eps))
    return sr_clean, exit_cos


@torch.no_grad()
def norm_gated_echolock_halt(
    cur_exit: torch.Tensor,
    prev_exit: torch.Tensor,
    passes_run: int,
    state: EchoLockHaltingState,
    cfg: Optional[EchoLockHaltingConfig] = None,
) -> EchoLockHaltDecision:
    c = cfg or EchoLockHaltingConfig()
    sr_clean, exit_cos = compute_echolock_metrics(
        cur_exit, prev_exit, outlier_rms_thresh=c.outlier_rms_thresh
    )
    prev_ema = 0.0 if state.ema_sr is None else float(state.ema_sr)
    ema = (1.0 - c.ema_alpha) * sr_clean + c.ema_alpha * prev_ema
    state.ema_sr = ema
    state.passes_run = int(passes_run)

    if sr_clean > c.burst_sr or ema > c.burst_sr:
        state.burst_lock = max(state.burst_lock, c.burst_lock_steps)
    elif state.burst_lock > 0:
        state.burst_lock -= 1

    if passes_run >= c.t_max:
        return EchoLockHaltDecision(True, "t_max_reached", sr_clean, exit_cos, ema, state.burst_lock)
    if passes_run < c.t_min:
        return EchoLockHaltDecision(False, "min_passes", sr_clean, exit_cos, ema, state.burst_lock)
    if state.burst_lock > 0:
        return EchoLockHaltDecision(False, "burst_lock", sr_clean, exit_cos, ema, state.burst_lock)
    if sr_clean < c.sr_halt and exit_cos >= c.cos_halt:
        return EchoLockHaltDecision(True, "echolock_halt", sr_clean, exit_cos, ema, state.burst_lock)
    return EchoLockHaltDecision(False, "continue", sr_clean, exit_cos, ema, state.burst_lock)


@torch.no_grad()
def riccati_damp_step(
    cur_exit: torch.Tensor,
    prev_exit: torch.Tensor,
    prev_delta: Optional[torch.Tensor],
    pass_idx: int,
    rho_guard: float = 0.58,
    min_pass_idx: int = 3,
) -> Tuple[torch.Tensor, float, bool]:
    if cur_exit.shape != prev_exit.shape or cur_exit.numel() == 0:
        raise ValueError("cur_exit and prev_exit must share non-empty shape")
    if not (math.isfinite(float(rho_guard)) and 0.0 < float(rho_guard) < RICCATI_RHO_MAX):
        raise ValueError(f"rho_guard must lie in (0, {RICCATI_RHO_MAX}), got {rho_guard!r}")
    if prev_delta is None:
        return cur_exit, 0.0, False
    if prev_delta.shape != cur_exit.shape:
        raise ValueError("prev_delta shape mismatch")

    cf = cur_exit.to(dtype=torch.float64)
    pf = prev_exit.to(dtype=torch.float64)
    pdf = prev_delta.to(dtype=torch.float64)
    if not (
        bool(torch.isfinite(cf).all().item())
        and bool(torch.isfinite(pf).all().item())
        and bool(torch.isfinite(pdf).all().item())
    ):
        raise ValueError("Non-finite state in riccati_damp_step")

    diff = cf - pf
    n_prev = torch.linalg.vector_norm(pdf, dim=-1, keepdim=True)
    n_step = torch.linalg.vector_norm(diff, dim=-1, keepdim=True)
    if int(pass_idx) < int(min_pass_idx):
        rho_tokens = torch.where(
            n_prev > 1e-12, n_step / n_prev.clamp_min(1e-12), torch.zeros_like(n_step)
        )
        return cur_exit, float(rho_tokens.max().item()), False

    max_step = float(rho_guard) * n_prev
    need_damp = n_step > max_step
    damp_scale = torch.where(
        n_prev > 1e-12,
        max_step / n_step.clamp_min(1e-12),
        torch.zeros_like(n_step),
    )
    scale = torch.where(need_damp, damp_scale, torch.ones_like(n_step))
    final_step = diff * scale
    damped = (pf + final_step).to(dtype=cur_exit.dtype)
    n_final = torch.linalg.vector_norm(final_step, dim=-1, keepdim=True)
    rho_tokens = torch.where(
        n_prev > 1e-12, n_final / n_prev.clamp_min(1e-12), torch.zeros_like(n_final)
    )
    return damped, float(rho_tokens.max().item()), bool(need_damp.any().item())


# =============================================================================
# 3. Canonical Adapter Modules (1:1 with looped_qwen38.py)
# =============================================================================


class WorkspaceEntry(nn.Module):
    """Single shared zero-init anchor-grounded workspace entry for passes ``p >= 1``."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        max_extra_passes: int = 7,
        rms_eps: float = 1e-5,
        rms_match_eps: float = 1e-6,
        gate_per_channel: bool = True,
        delta_rms_match: bool = False,
        max_trained_slot: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = min(int(rank), self.hidden_size)
        self.max_extra_passes = max(0, int(max_extra_passes))
        self.rms_eps = float(rms_eps)
        self.rms_match_eps = float(rms_match_eps)
        self.gate_per_channel = bool(gate_per_channel)
        self.delta_rms_match = bool(delta_rms_match)
        self.max_trained_slot = max_trained_slot

        self.norm_s_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.norm_a_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))

        a_scale = 1.0 / math.sqrt(2 * self.hidden_size)
        b_scale = (1.0 / math.sqrt(max(self.rank, 1))) if self.delta_rms_match else 1e-3
        self.entry_a = nn.Parameter(
            torch.randn(self.rank, 2 * self.hidden_size, dtype=torch.float32) * a_scale
        )
        self.entry_b = nn.Parameter(
            torch.randn(self.hidden_size, self.rank, dtype=torch.float32) * b_scale
        )

        g_dim = self.hidden_size if self.gate_per_channel else 1
        self.g_state_base = nn.Parameter(torch.zeros(g_dim, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(g_dim, dtype=torch.float32))
        self.has_pass_gates = self.max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
        else:
            self.register_parameter("g_state_pass", None)
            self.register_parameter("g_state_rem", None)
            self.register_parameter("g_mix_pass", None)
            self.register_parameter("g_mix_rem", None)

    @property
    def ws(self) -> nn.Parameter:
        return self.norm_s_weight

    @property
    def wa(self) -> nn.Parameter:
        return self.norm_a_weight

    @property
    def A_e(self) -> nn.Parameter:
        return self.entry_a

    @property
    def B_e(self) -> nn.Parameter:
        return self.entry_b

    @property
    def gs(self) -> nn.Parameter:
        return self.g_state_base

    @property
    def gm(self) -> nn.Parameter:
        return self.g_mix_base

    def effective_gates(
        self,
        pass_idx: int = 1,
        total_passes: int = 2,
        max_slot: Optional[int] = None,
        force_carry: bool = False,
        zero_based: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base.float()
        gm = self.g_mix_base.float()
        if self.has_pass_gates and self.g_state_pass is not None:
            cap = self.max_trained_slot if max_slot is None else max_slot
            pi, ri = resolve_slot_indices(
                pass_idx, total_passes, self.max_extra_passes, max_slot=cap, zero_based=zero_based
            )
            gs = gs + self.g_state_pass[pi].float() + self.g_state_rem[ri].float()
            gm = gm + self.g_mix_pass[pi].float() + self.g_mix_rem[ri].float()
        gs_eff = torch.ones_like(gs) if force_carry else torch.tanh(gs)
        gm_eff = torch.tanh(gm) if self.delta_rms_match else gm
        return gs_eff, gm_eff

    def pre_fold_gates(
        self,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.effective_gates(pass_idx=pass_idx, total_passes=total_passes, max_slot=max_slot)

    def compute_features(
        self, a: torch.Tensor, s: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        af = a.float()
        sf = s.float()
        ns = rms_norm_fp32(sf, self.norm_s_weight, self.rms_eps)
        na = rms_norm_fp32(af, self.norm_a_weight, self.rms_eps)
        s_hat = rms_match_fp32(ns, af, self.rms_match_eps)
        cat = torch.cat([ns, na], dim=-1)
        z = F.linear(cat, self.entry_a.float())
        return s_hat, z, af

    def forward(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        pass_idx: int = 1,
        total_passes: int = 2,
        max_slot: Optional[int] = None,
        force_carry: bool = False,
        zero_based: bool = False,
    ) -> torch.Tensor:
        s_hat, z, af = self.compute_features(a, s)
        delta = F.linear(z, self.entry_b.float())
        gs_eff, gm_eff = self.effective_gates(
            pass_idx=pass_idx,
            total_passes=total_passes,
            max_slot=max_slot,
            force_carry=force_carry,
            zero_based=zero_based,
        )
        if self.delta_rms_match:
            delta_use = rms_match_fp32(delta, af, self.rms_match_eps)
        else:
            delta_use = delta
        out = af + gs_eff * (s_hat - af) + gm_eff * delta_use
        return out.to(dtype=a.dtype)


class CrossPassMixer(nn.Module):
    """Per-core-layer shared zero-init cross-pass mixer (16 shared modules)."""

    def __init__(
        self,
        hidden_size: int,
        rank: int,
        max_extra_passes: int = 7,
        rms_eps: float = 1e-5,
        rms_match_eps: float = 1e-6,
        gate_per_channel: bool = True,
        delta_rms_match: bool = False,
        max_trained_slot: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = min(int(rank), self.hidden_size)
        self.max_extra_passes = max(0, int(max_extra_passes))
        self.rms_eps = float(rms_eps)
        self.rms_match_eps = float(rms_match_eps)
        self.gate_per_channel = bool(gate_per_channel)
        self.delta_rms_match = bool(delta_rms_match)
        self.max_trained_slot = max_trained_slot

        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        a_scale = 1.0 / math.sqrt(self.hidden_size)
        b_scale = (1.0 / math.sqrt(max(self.rank, 1))) if self.delta_rms_match else 1e-3
        self.mix_a = nn.Parameter(
            torch.randn(self.rank, self.hidden_size, dtype=torch.float32) * a_scale
        )
        self.mix_b = nn.Parameter(
            torch.randn(self.hidden_size, self.rank, dtype=torch.float32) * b_scale
        )

        g_dim = self.hidden_size if self.gate_per_channel else 1
        self.delta_kappa = nn.Parameter(torch.zeros(g_dim, dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(g_dim, dtype=torch.float32))
        self.has_pass_gates = self.max_extra_passes > 0
        if self.has_pass_gates:
            self.dkappa_pass = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.gamma_pass = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(self.max_extra_passes, g_dim, dtype=torch.float32))
        else:
            self.register_parameter("dkappa_pass", None)
            self.register_parameter("dkappa_rem", None)
            self.register_parameter("gamma_pass", None)
            self.register_parameter("gamma_rem", None)

    @property
    def wm(self) -> nn.Parameter:
        return self.norm_weight

    @property
    def A_m(self) -> nn.Parameter:
        return self.mix_a

    @property
    def B_m(self) -> nn.Parameter:
        return self.mix_b

    @property
    def kappa(self) -> nn.Parameter:
        return self.delta_kappa

    def effective_gates(
        self,
        pass_idx: int = 1,
        total_passes: int = 2,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dk = self.delta_kappa.float()
        g = self.gamma.float()
        if self.has_pass_gates and self.dkappa_pass is not None:
            cap = self.max_trained_slot if max_slot is None else max_slot
            pi, ri = resolve_slot_indices(
                pass_idx, total_passes, self.max_extra_passes, max_slot=cap, zero_based=zero_based
            )
            dk = dk + self.dkappa_pass[pi].float() + self.dkappa_rem[ri].float()
            g = g + self.gamma_pass[pi].float() + self.gamma_rem[ri].float()
        if self.delta_rms_match:
            return torch.tanh(dk), torch.tanh(g)
        return dk, g

    def pre_fold_gates(
        self,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.effective_gates(pass_idx=pass_idx, total_passes=total_passes, max_slot=max_slot)

    def compute_features(self, m: torch.Tensor) -> torch.Tensor:
        u = rms_norm_fp32(m, self.norm_weight, self.rms_eps)
        return F.linear(u, self.mix_a.float())

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        pass_idx: int = 1,
        total_passes: int = 2,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> torch.Tensor:
        z = self.compute_features(m)
        delta = F.linear(z, self.mix_b.float())
        xf = x.float()
        dk_eff, g_eff = self.effective_gates(
            pass_idx=pass_idx,
            total_passes=total_passes,
            max_slot=max_slot,
            zero_based=zero_based,
        )
        if self.delta_rms_match:
            delta_use = rms_match_fp32(delta, xf, self.rms_match_eps)
        else:
            delta_use = delta
        out = xf + dk_eff * xf + g_eff * delta_use
        return out.to(dtype=x.dtype)


class LoraGroup(nn.Module):
    """Low-rank adapter for core layers (pass/rem gated) or coda layers (ungated)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        max_extra_passes: int = 7,
        has_pass_gates: bool = True,
        max_trained_slot: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.max_extra_passes = max(0, int(max_extra_passes))
        self.has_pass_gates = bool(has_pass_gates and self.max_extra_passes > 0)
        self.max_trained_slot = max_trained_slot

        self.lora_a = nn.Parameter(
            torch.randn(self.rank, self.in_features, dtype=torch.float32) * (1.0 / math.sqrt(self.in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32))
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(self.max_extra_passes, self.rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(self.max_extra_passes, self.rank, dtype=torch.float32))
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

    @property
    def A(self) -> nn.Parameter:
        return self.lora_a

    @property
    def B(self) -> nn.Parameter:
        return self.lora_b

    @property
    def pd(self) -> Optional[nn.Parameter]:
        return self.pass_delta

    @property
    def rd(self) -> Optional[nn.Parameter]:
        return self.rem_delta

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)

    def gate_vector(
        self,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> torch.Tensor:
        if not self.has_pass_gates or self.pass_delta is None or self.rem_delta is None:
            return torch.ones(self.rank, dtype=torch.float32, device=self.lora_a.device)
        cap = self.max_trained_slot if max_slot is None else max_slot
        pi, ri = resolve_slot_indices(
            pass_idx, total_passes, self.max_extra_passes, max_slot=cap, zero_based=zero_based
        )
        return 1.0 + self.pass_delta[pi].float() + self.rem_delta[ri].float()

    def compute_gated_features(
        self,
        u: torch.Tensor,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> torch.Tensor:
        h = F.linear(u.float(), self.lora_a.float())
        if self.has_pass_gates:
            gate = self.gate_vector(pass_idx, total_passes, max_slot=max_slot, zero_based=zero_based)
            h = h * gate
        return h

    def delta(
        self,
        u: torch.Tensor,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> torch.Tensor:
        h = self.compute_gated_features(
            u, pass_idx=pass_idx, total_passes=total_passes, max_slot=max_slot, zero_based=zero_based
        )
        return F.linear(h, self.lora_b.float()) * self.scale

    def forward(
        self,
        u: torch.Tensor,
        y_base: torch.Tensor,
        pass_idx: int,
        total_passes: int,
        max_slot: Optional[int] = None,
        zero_based: bool = False,
    ) -> torch.Tensor:
        d = self.delta(
            u, pass_idx=pass_idx, total_passes=total_passes, max_slot=max_slot, zero_based=zero_based
        )
        return (y_base.float() + d).to(dtype=y_base.dtype)


# =============================================================================
# 4. LoopAdapterBundle (Exact 682-Key jasontitus/loopedqwen Schema)
# =============================================================================


class LoopAdapterBundle(nn.Module):
    """Complete adapter bundle matching ``jasontitus/loopedqwen`` v3.1 & v4/v4.1:
      - ``workspace_entry``: 1 shared ``WorkspaceEntry`` (10 tensors)
      - ``mixers``: ``num_core_layers`` (16) shared ``CrossPassMixer`` (144 tensors)
      - ``loras``: ``core_steps.{j}.layer.*`` gated ``LoraGroup`` (384 tensors)
      - ``coda_loras``: ``coda.{c}.*`` ungated ``LoraGroup`` (144 tensors)
    Total for Qwen3.8-27B (64L, core 24..39, coda 40..51, 6 targets/layer) = **682 tensors**.
    """

    def __init__(
        self,
        config: LoopAdapterConfig,
        projection_shapes: Optional[Mapping[str, Tuple[int, int]]] = None,
        coda_projection_shapes: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.projection_shapes: Dict[str, Tuple[int, int]] = dict(projection_shapes or {})
        self.coda_projection_shapes: Dict[str, Tuple[int, int]] = dict(coda_projection_shapes or {})

        max_extra = config.max_extra_passes
        max_slot = config.max_trained_slot

        self.workspace_entry = WorkspaceEntry(
            hidden_size=config.hidden_size,
            rank=config.entry_rank,
            max_extra_passes=max_extra,
            rms_eps=config.rms_eps,
            rms_match_eps=config.rms_match_eps,
            gate_per_channel=config.gate_per_channel,
            delta_rms_match=config.delta_rms_match,
            max_trained_slot=max_slot,
        )

        self.mixers = nn.ModuleList(
            [
                CrossPassMixer(
                    hidden_size=config.hidden_size,
                    rank=config.mixer_rank,
                    max_extra_passes=max_extra,
                    rms_eps=config.rms_eps,
                    rms_match_eps=config.rms_match_eps,
                    gate_per_channel=config.gate_per_channel,
                    delta_rms_match=config.delta_rms_match,
                    max_trained_slot=max_slot,
                )
                for _ in range(config.num_core_layers)
            ]
        )

        self.loras = nn.ModuleDict()
        for key, (in_f, out_f) in sorted(self.projection_shapes.items()):
            self.loras[self._encode_key(key)] = LoraGroup(
                in_features=in_f,
                out_features=out_f,
                rank=config.lora_rank,
                alpha=config.lora_alpha,
                max_extra_passes=max_extra,
                has_pass_gates=True,
                max_trained_slot=max_slot,
            )

        self.coda_loras = nn.ModuleDict()
        if config.coda_lora_layers > 0 and config.coda_lora_rank > 0:
            for key, (in_f, out_f) in sorted(self.coda_projection_shapes.items()):
                self.coda_loras[self._encode_key(key)] = LoraGroup(
                    in_features=in_f,
                    out_features=out_f,
                    rank=config.coda_lora_rank,
                    alpha=config.lora_alpha,
                    max_extra_passes=0,
                    has_pass_gates=False,
                    max_trained_slot=None,
                )

    @staticmethod
    def _encode_key(key: str) -> str:
        return key.replace(".", "__")

    @staticmethod
    def _decode_key(encoded: str) -> str:
        return encoded.replace("__", ".")

    def get_entry(self, pass_idx: int = 1) -> WorkspaceEntry:
        if pass_idx < 1 or pass_idx >= self.config.max_passes:
            raise ValueError(f"pass_idx={pass_idx} out of range [1, {self.config.max_passes - 1}]")
        return self.workspace_entry

    def get_mixer(self, pass_idx_or_layer: int, layer_idx: Optional[int] = None) -> CrossPassMixer:
        if layer_idx is None:
            l_idx = pass_idx_or_layer
        else:
            if pass_idx_or_layer < 1 or pass_idx_or_layer >= self.config.max_passes:
                raise ValueError(
                    f"pass_idx={pass_idx_or_layer} out of range [1, {self.config.max_passes - 1}]"
                )
            l_idx = layer_idx
        if not self.config.is_core_layer(l_idx):
            raise ValueError(
                f"layer_idx={l_idx} not in core window [{self.config.core_start}, {self.config.core_end})"
            )
        return self.mixers[l_idx - self.config.core_start]

    def get_lora(self, layer_idx: int, proj_name: str) -> Optional[LoraGroup]:
        ek = self._encode_key(f"{layer_idx}.{proj_name}")
        if ek in self.loras:
            return self.loras[ek]
        if ek in self.coda_loras:
            return self.coda_loras[ek]
        return None

    def pre_fold_gates(self, total_passes: int) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        max_slot = self.config.max_trained_slot
        for p in range(1, total_passes):
            gs_eff, gm_eff = self.workspace_entry.pre_fold_gates(p, total_passes, max_slot=max_slot)
            out[f"workspace_entry.p{p}.gs_eff"] = gs_eff
            out[f"workspace_entry.p{p}.gm_eff"] = gm_eff
            for j, mx in enumerate(self.mixers):
                dk_eff, g_eff = mx.pre_fold_gates(p, total_passes, max_slot=max_slot)
                out[f"core_steps.{j}.mixer.p{p}.dk_eff"] = dk_eff
                out[f"core_steps.{j}.mixer.p{p}.gamma_eff"] = g_eff
        return out

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def tensor_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        we = self.workspace_entry
        out["workspace_entry.norm_s.weight"] = we.norm_s_weight.detach()
        out["workspace_entry.norm_a.weight"] = we.norm_a_weight.detach()
        out["workspace_entry.entry_a"] = we.entry_a.detach()
        out["workspace_entry.entry_b"] = we.entry_b.detach()
        out["workspace_entry.g_state_base"] = we.g_state_base.detach()
        out["workspace_entry.g_mix_base"] = we.g_mix_base.detach()
        if we.has_pass_gates and we.g_state_pass is not None:
            out["workspace_entry.g_state_pass"] = we.g_state_pass.detach()
            out["workspace_entry.g_state_rem"] = we.g_state_rem.detach()
            out["workspace_entry.g_mix_pass"] = we.g_mix_pass.detach()
            out["workspace_entry.g_mix_rem"] = we.g_mix_rem.detach()

        for j, mx in enumerate(self.mixers):
            pfx = f"core_steps.{j}.mixer"
            out[f"{pfx}.norm.weight"] = mx.norm_weight.detach()
            out[f"{pfx}.mix_a"] = mx.mix_a.detach()
            out[f"{pfx}.mix_b"] = mx.mix_b.detach()
            out[f"{pfx}.delta_kappa"] = mx.delta_kappa.detach()
            out[f"{pfx}.gamma"] = mx.gamma.detach()
            if mx.has_pass_gates and mx.dkappa_pass is not None:
                out[f"{pfx}.dkappa_pass"] = mx.dkappa_pass.detach()
                out[f"{pfx}.dkappa_rem"] = mx.dkappa_rem.detach()
                out[f"{pfx}.gamma_pass"] = mx.gamma_pass.detach()
                out[f"{pfx}.gamma_rem"] = mx.gamma_rem.detach()

        for ek, lg in sorted(self.loras.items()):
            l_str, proj = self._decode_key(ek).split(".", 1)
            l_idx = int(l_str)
            j = l_idx - self.config.core_start
            sub = _submod_for_proj(proj, self.config.is_full_attention_layer(l_idx))
            pfx = f"core_steps.{j}.layer.{sub}.{proj}"
            out[f"{pfx}.lora_a"] = lg.lora_a.detach()
            out[f"{pfx}.lora_b"] = lg.lora_b.detach()
            if lg.has_pass_gates and lg.pass_delta is not None:
                out[f"{pfx}.pass_delta"] = lg.pass_delta.detach()
                out[f"{pfx}.rem_delta"] = lg.rem_delta.detach()

        for ek, lg in sorted(self.coda_loras.items()):
            l_str, proj = self._decode_key(ek).split(".", 1)
            l_idx = int(l_str)
            c_idx = l_idx - self.config.coda_start
            sub = _submod_for_proj(proj, self.config.is_full_attention_layer(l_idx))
            pfx = f"coda.{c_idx}.{sub}.{proj}"
            out[f"{pfx}.lora_a"] = lg.lora_a.detach()
            out[f"{pfx}.lora_b"] = lg.lora_b.detach()

        return out

    @torch.no_grad()
    def load_tensor_dict(self, tensors: Mapping[str, torch.Tensor], strict: bool = True) -> None:
        expected = self.tensor_dict()
        missing = sorted(set(expected.keys()) - set(tensors.keys()))
        unexpected = sorted(set(tensors.keys()) - set(expected.keys()))
        if strict and (missing or unexpected):
            raise KeyError(
                f"Adapter tensor_dict mismatch: missing={missing[:8]} (total {len(missing)}), "
                f"unexpected={unexpected[:8]} (total {len(unexpected)})"
            )

        def _copy(param: Optional[nn.Parameter], key: str) -> None:
            if param is None or key not in tensors:
                return
            src = tensors[key]
            if tuple(src.shape) != tuple(param.shape):
                if (
                    not strict
                    and src.ndim == 2
                    and param.ndim == 2
                    and src.shape[1] == param.shape[1]
                    and src.shape[0] <= param.shape[0]
                ):
                    param.zero_()
                    param[: src.shape[0]].copy_(src.to(device=param.device, dtype=param.dtype))
                    return
                raise ValueError(
                    f"Shape mismatch for {key!r}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
                )
            param.copy_(src.to(device=param.device, dtype=param.dtype))

        we = self.workspace_entry
        _copy(we.norm_s_weight, "workspace_entry.norm_s.weight")
        _copy(we.norm_a_weight, "workspace_entry.norm_a.weight")
        _copy(we.entry_a, "workspace_entry.entry_a")
        _copy(we.entry_b, "workspace_entry.entry_b")
        _copy(we.g_state_base, "workspace_entry.g_state_base")
        _copy(we.g_state_pass, "workspace_entry.g_state_pass")
        _copy(we.g_state_rem, "workspace_entry.g_state_rem")
        _copy(we.g_mix_base, "workspace_entry.g_mix_base")
        _copy(we.g_mix_pass, "workspace_entry.g_mix_pass")
        _copy(we.g_mix_rem, "workspace_entry.g_mix_rem")

        for j, mx in enumerate(self.mixers):
            pfx = f"core_steps.{j}.mixer"
            _copy(mx.norm_weight, f"{pfx}.norm.weight")
            _copy(mx.mix_a, f"{pfx}.mix_a")
            _copy(mx.mix_b, f"{pfx}.mix_b")
            _copy(mx.delta_kappa, f"{pfx}.delta_kappa")
            _copy(mx.dkappa_pass, f"{pfx}.dkappa_pass")
            _copy(mx.dkappa_rem, f"{pfx}.dkappa_rem")
            _copy(mx.gamma, f"{pfx}.gamma")
            _copy(mx.gamma_pass, f"{pfx}.gamma_pass")
            _copy(mx.gamma_rem, f"{pfx}.gamma_rem")

        for ek, lg in self.loras.items():
            l_str, proj = self._decode_key(ek).split(".", 1)
            l_idx = int(l_str)
            j = l_idx - self.config.core_start
            sub = _submod_for_proj(proj, self.config.is_full_attention_layer(l_idx))
            pfx = f"core_steps.{j}.layer.{sub}.{proj}"
            _copy(lg.lora_a, f"{pfx}.lora_a")
            _copy(lg.lora_b, f"{pfx}.lora_b")
            _copy(lg.pass_delta, f"{pfx}.pass_delta")
            _copy(lg.rem_delta, f"{pfx}.rem_delta")

        for ek, lg in self.coda_loras.items():
            l_str, proj = self._decode_key(ek).split(".", 1)
            l_idx = int(l_str)
            c_idx = l_idx - self.config.coda_start
            sub = _submod_for_proj(proj, self.config.is_full_attention_layer(l_idx))
            pfx = f"coda.{c_idx}.{sub}.{proj}"
            _copy(lg.lora_a, f"{pfx}.lora_a")
            _copy(lg.lora_b, f"{pfx}.lora_b")


def remap_hf_loop_adapter_keys(
    raw_tensors: Mapping[str, torch.Tensor],
    config: LoopAdapterConfig,
) -> Dict[str, torch.Tensor]:
    """Remap ``jasontitus/loopedqwen`` (v1/v3.1/v4/v4.1) OR legacy checkpoint keys
    into canonical ``LoopAdapterBundle.tensor_dict()`` keys.
    """
    remapped: Dict[str, torch.Tensor] = {}

    we_direct = {
        "norm_s.weight": "workspace_entry.norm_s.weight",
        "norm_a.weight": "workspace_entry.norm_a.weight",
        "ws": "workspace_entry.norm_s.weight",
        "wa": "workspace_entry.norm_a.weight",
        "entry_a": "workspace_entry.entry_a",
        "A_e": "workspace_entry.entry_a",
        "down.weight": "workspace_entry.entry_a",
        "entry_b": "workspace_entry.entry_b",
        "B_e": "workspace_entry.entry_b",
        "up.weight": "workspace_entry.entry_b",
        "g_state_base": "workspace_entry.g_state_base",
        "gate_s": "workspace_entry.g_state_base",
        "gs": "workspace_entry.g_state_base",
        "g_state_pass": "workspace_entry.g_state_pass",
        "g_state_rem": "workspace_entry.g_state_rem",
        "g_mix_base": "workspace_entry.g_mix_base",
        "gate_m": "workspace_entry.g_mix_base",
        "gm": "workspace_entry.g_mix_base",
        "g_mix_pass": "workspace_entry.g_mix_pass",
        "g_mix_rem": "workspace_entry.g_mix_rem",
    }
    mx_direct = {
        "norm.weight": "norm.weight",
        "wm": "norm.weight",
        "mix_a": "mix_a",
        "A_m": "mix_a",
        "down.weight": "mix_a",
        "mix_b": "mix_b",
        "B_m": "mix_b",
        "up.weight": "mix_b",
        "delta_kappa": "delta_kappa",
        "dkappa_pass": "dkappa_pass",
        "dkappa_rem": "dkappa_rem",
        "gamma": "gamma",
        "gamma_pass": "gamma_pass",
        "gamma_rem": "gamma_rem",
    }
    lora_suffix = {
        "lora_a": "lora_a",
        "lora_A": "lora_a",
        "lora_A.weight": "lora_a",
        "A": "lora_a",
        "lora_b": "lora_b",
        "lora_B": "lora_b",
        "lora_B.weight": "lora_b",
        "B": "lora_b",
        "pass_delta": "pass_delta",
        "pd": "pass_delta",
        "rem_delta": "rem_delta",
        "rd": "rem_delta",
    }

    for orig_k, val in raw_tensors.items():
        k = orig_k
        for pfx in ("model.", "loop_adapter.", "adapter."):
            if k.startswith(pfx):
                k = k[len(pfx) :]

        # 1. WorkspaceEntry (canonical & legacy)
        if k.startswith("workspace_entry."):
            tail = k[len("workspace_entry.") :]
            if tail in we_direct:
                remapped[we_direct[tail]] = val
                continue
        m_leg_we = re.match(r"^(?:entry\.p|entries\.|workspace_entries\.)(\d+)\.(.+)$", k)
        if m_leg_we:
            idx_num, tail = int(m_leg_we.group(1)), m_leg_we.group(2)
            if idx_num in (0, 1) and tail in we_direct:
                remapped[we_direct[tail]] = val
            continue

        # 2. CoreStep Mixer (canonical & v1 kappa -> delta_kappa)
        m_mx = re.match(r"^core_steps\.(\d+)\.mixer\.(.+)$", k)
        if m_mx:
            j = int(m_mx.group(1))
            tail = m_mx.group(2)
            if tail == "kappa":
                remapped[f"core_steps.{j}.mixer.delta_kappa"] = val.float() - 1.0
                continue
            if tail in mx_direct:
                remapped[f"core_steps.{j}.mixer.{mx_direct[tail]}"] = val
                continue

        # Legacy cross_pass_mixers.{p}.{layer_or_offset}.{tail} / mixers.{p}.{j}.{tail}
        m_leg_mx = re.match(r"^(?:cross_pass_mixers\.|mixers\.|mixer\.p)(\d+)\.l?(\d+)\.(.+)$", k)
        if m_leg_mx:
            p_num, l_or_j, tail = int(m_leg_mx.group(1)), int(m_leg_mx.group(2)), m_leg_mx.group(3)
            if p_num in (0, 1):
                j = (l_or_j - config.core_start) if config.is_core_layer(l_or_j) else l_or_j
                if 0 <= j < config.num_core_layers:
                    if tail == "kappa":
                        remapped[f"core_steps.{j}.mixer.delta_kappa"] = val.float() - 1.0
                    elif tail in mx_direct:
                        remapped[f"core_steps.{j}.mixer.{mx_direct[tail]}"] = val
            continue

        # 3. CoreStep Layer LoRA
        m_core_lora = re.match(
            r"^core_steps\.(\d+)\.layer\.(?:(linear_attn|self_attn|mlp)\.)?([A-Za-z0-9_]+)\.(.+)$",
            k,
        )
        if m_core_lora:
            j = int(m_core_lora.group(1))
            sub = m_core_lora.group(2)
            proj = m_core_lora.group(3)
            tail = m_core_lora.group(4)
            if tail in lora_suffix:
                l_idx = config.core_start + j
                if sub is None:
                    sub = _submod_for_proj(proj, config.is_full_attention_layer(l_idx))
                remapped[f"core_steps.{j}.layer.{sub}.{proj}.{lora_suffix[tail]}"] = val
                continue

        # 4. Coda LoRA
        m_coda_lora = re.match(
            r"^coda\.(\d+)\.(?:(linear_attn|self_attn|mlp)\.)?([A-Za-z0-9_]+)\.(.+)$",
            k,
        )
        if m_coda_lora:
            c_idx = int(m_coda_lora.group(1))
            sub = m_coda_lora.group(2)
            proj = m_coda_lora.group(3)
            tail = m_coda_lora.group(4)
            if tail in lora_suffix:
                l_idx = config.coda_start + c_idx
                if sub is None:
                    sub = _submod_for_proj(proj, config.is_full_attention_layer(l_idx))
                remapped[f"coda.{c_idx}.{sub}.{proj}.{lora_suffix[tail]}"] = val
                continue

        # 5. Legacy layers.{l}.{sub}.{proj}.{tail} / loras.l{l}.{proj}.{tail}
        m_leg_l = re.match(
            r"^(?:loras\.l|lora\.l|layers\.)(\d+)\.(?:(?:linear_attn|self_attn|mlp)\.)?([A-Za-z0-9_]+)\.(.+)$",
            k,
        )
        if m_leg_l:
            l_idx = int(m_leg_l.group(1))
            proj = m_leg_l.group(2)
            tail = m_leg_l.group(3)
            if tail in lora_suffix:
                sub = _submod_for_proj(proj, config.is_full_attention_layer(l_idx))
                if config.is_core_layer(l_idx):
                    j = l_idx - config.core_start
                    remapped[f"core_steps.{j}.layer.{sub}.{proj}.{lora_suffix[tail]}"] = val
                elif config.is_coda_layer(l_idx):
                    c_idx = l_idx - config.coda_start
                    remapped[f"coda.{c_idx}.{sub}.{proj}.{lora_suffix[tail]}"] = val
                continue

        remapped[orig_k] = val

    return remapped


# =============================================================================
# 5. Virtual `visit_index` GDN (SSM + 4-tap conv1d) & KV State Cache + CHASE
# =============================================================================


@dataclass
class GDNSlotState:
    """Isolated virtual recurrent GDN slot: SSM state + 4-tap conv1d ring buffer."""

    matrix_state: torch.Tensor
    conv_state: Optional[torch.Tensor] = None
    last_step: int = -1

    @property
    def ssm_state(self) -> torch.Tensor:
        return self.matrix_state

    @property
    def step(self) -> int:
        return self.last_step

    def clone(self) -> "GDNSlotState":
        return GDNSlotState(
            matrix_state=self.matrix_state.clone(),
            conv_state=None if self.conv_state is None else self.conv_state.clone(),
            last_step=self.last_step,
        )


@dataclass
class KVSlotState:
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    last_step: int = -1

    @property
    def keys(self) -> torch.Tensor:
        return self.k_cache

    @property
    def values(self) -> torch.Tensor:
        return self.v_cache

    def clone(self) -> "KVSlotState":
        return KVSlotState(
            k_cache=self.k_cache.clone(),
            v_cache=self.v_cache.clone(),
            last_step=self.last_step,
        )


class VirtualLoopStateCache:
    """Virtual ``visit_index`` state cache isolating ``(layer_idx, visit_index)``
    for both GDN (SSM + 4-tap ``conv1d``) and Full-Attention KV slots, with
    lazy deeper-pass seeding and CHASE bridging (decaying skipped-pass SSM
    states + mirroring Pass-0's 4-tap ``conv1d`` ring buffer + synchronizing
    initialized FA KV caches!).
    """

    def __init__(self, config: LoopAdapterConfig, enable_chase_bridge: bool = True) -> None:
        self.config = config
        self.enable_chase_bridge = bool(enable_chase_bridge)
        self.gdn_slots: Dict[Tuple[int, int], GDNSlotState] = {}
        self.kv_slots: Dict[Tuple[int, int], KVSlotState] = {}
        self.total_chase_bridges: int = 0
        self.chase_conv_mirrors: int = 0
        # Pre-step Pass-0 snapshots used for lazy deeper-pass seeding
        self._pre_step_gdn_p0: Dict[int, GDNSlotState] = {}
        self._pre_step_kv_p0: Dict[int, KVSlotState] = {}

    @property
    def chase_updates(self) -> int:
        return self.total_chase_bridges

    def virtual_slot_id(self, layer_idx: int, visit_index: int) -> int:
        if not (0 <= layer_idx < self.config.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.config.num_layers})")
        if not (0 <= visit_index < self.config.max_passes):
            raise IndexError(f"visit_index={visit_index} out of range [0, {self.config.max_passes})")
        if visit_index == 0:
            return layer_idx
        if not self.config.is_core_layer(layer_idx):
            raise ValueError(
                f"Non-core layer {layer_idx} cannot have visit_index={visit_index} > 0"
            )
        return (
            self.config.num_layers
            + (visit_index - 1) * self.config.num_core_layers
            + (layer_idx - self.config.core_start)
        )

    def begin_step_snapshot(self) -> None:
        """Snapshot Pass-0 core states BEFORE executing Pass 0 of the current step
        so any newly activated deeper pass ``p >= 1`` can lazily inherit exact
        pre-step history ``S_{t-1}^{(l,0)}``, ``conv_{t-1}^{(l,0)}``, and ``KV_{<t}^{(l,0)}``.
        """
        self._pre_step_gdn_p0.clear()
        self._pre_step_kv_p0.clear()
        for l_idx in range(self.config.core_start, self.config.core_end):
            g0 = self.gdn_slots.get((l_idx, 0))
            if g0 is not None:
                self._pre_step_gdn_p0[l_idx] = g0.clone()
            k0 = self.kv_slots.get((l_idx, 0))
            if k0 is not None:
                self._pre_step_kv_p0[l_idx] = k0.clone()

    def get_gdn_state(
        self,
        layer_idx: int,
        visit_index: int,
        batch_size: int,
        hidden_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        conv_dim: Optional[int] = None,
        conv_kernel_size: Optional[int] = None,
    ) -> GDNSlotState:
        _ = self.virtual_slot_id(layer_idx, visit_index)
        key = (layer_idx, visit_index)
        st = self.gdn_slots.get(key)
        if st is None:
            if (
                self.enable_chase_bridge
                and visit_index >= 1
                and layer_idx in self._pre_step_gdn_p0
            ):
                # Lazy seed from pre-step Pass-0 history S_{t-1}^{(l,0)} & conv_{t-1}^{(l,0)}
                st = self._pre_step_gdn_p0[layer_idx].clone()
            else:
                k_sz = conv_kernel_size if conv_kernel_size is not None else self.config.gdn_conv_kernel_size
                c_dim = conv_dim if conv_dim is not None else hidden_size
                conv_buf = (
                    torch.zeros(batch_size, max(0, k_sz - 1), c_dim, device=device, dtype=dtype)
                    if k_sz > 1
                    else None
                )
                st = GDNSlotState(
                    matrix_state=torch.zeros(batch_size, hidden_size, device=device, dtype=dtype),
                    conv_state=conv_buf,
                    last_step=-1,
                )
            self.gdn_slots[key] = st
        return st

    def set_gdn_state(
        self,
        layer_idx: int,
        visit_index: int,
        matrix_state: torch.Tensor,
        last_step: int,
        conv_state: Optional[torch.Tensor] = None,
    ) -> None:
        _ = self.virtual_slot_id(layer_idx, visit_index)
        self.gdn_slots[(layer_idx, visit_index)] = GDNSlotState(
            matrix_state=matrix_state.detach(),
            conv_state=None if conv_state is None else conv_state.detach(),
            last_step=int(last_step),
        )

    def append_kv(
        self,
        layer_idx: int,
        visit_index: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        last_step: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _ = self.virtual_slot_id(layer_idx, visit_index)
        key = (layer_idx, visit_index)
        prev = self.kv_slots.get(key)
        if prev is None and self.enable_chase_bridge and visit_index >= 1 and layer_idx in self._pre_step_kv_p0:
            prev = self._pre_step_kv_p0[layer_idx].clone()
        if prev is None:
            k_cat = k_new
            v_cat = v_new
        else:
            k_cat = torch.cat([prev.k_cache, k_new], dim=1)
            v_cat = torch.cat([prev.v_cache, v_new], dim=1)
        self.kv_slots[key] = KVSlotState(
            k_cache=k_cat.detach(), v_cache=v_cat.detach(), last_step=int(last_step)
        )
        return k_cat, v_cat

    def bridge_skipped_passes(
        self,
        passes_executed: int,
        gdn_decays_pass0: Mapping[int, torch.Tensor],
        gdn_convs_pass0: Optional[Mapping[int, torch.Tensor]] = None,
        fa_kv_pass0: Optional[Mapping[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        last_step: int = 0,
    ) -> int:
        """CHASE virtual bridge for skipped passes ``p in [passes_executed, max_passes)``:
          1. Decays initialized skipped-pass GDN ``matrix_state`` by Pass-0's ``alpha``.
          2. Mirrors Pass-0's 4-tap ``conv1d`` ring buffer into initialized skipped GDN slots.
          3. Appends Pass-0's new ``(k_new, v_new)`` into initialized skipped FA KV slots.
        """
        if not self.enable_chase_bridge:
            return 0
        updated = 0
        for p in range(passes_executed, self.config.max_passes):
            for l_idx, alpha_p0 in gdn_decays_pass0.items():
                if not self.config.is_core_layer(l_idx):
                    continue
                st = self.gdn_slots.get((l_idx, p))
                if st is None:
                    continue
                a = alpha_p0.to(device=st.matrix_state.device, dtype=st.matrix_state.dtype)
                new_ssm = (st.matrix_state * a).detach()
                new_conv = st.conv_state
                if gdn_convs_pass0 is not None and l_idx in gdn_convs_pass0:
                    src_conv = gdn_convs_pass0[l_idx]
                    if src_conv is not None:
                        new_conv = src_conv.to(
                            device=st.matrix_state.device, dtype=st.matrix_state.dtype
                        ).clone().detach()
                        self.chase_conv_mirrors += 1
                self.gdn_slots[(l_idx, p)] = GDNSlotState(
                    matrix_state=new_ssm,
                    conv_state=new_conv,
                    last_step=int(last_step),
                )
                updated += 1
            if fa_kv_pass0:
                for l_idx, (kn, vn) in fa_kv_pass0.items():
                    if not self.config.is_core_layer(l_idx):
                        continue
                    kv_st = self.kv_slots.get((l_idx, p))
                    if kv_st is None:
                        continue
                    self.kv_slots[(l_idx, p)] = KVSlotState(
                        k_cache=torch.cat([kv_st.k_cache, kn.detach()], dim=1),
                        v_cache=torch.cat([kv_st.v_cache, vn.detach()], dim=1),
                        last_step=int(last_step),
                    )
                    updated += 1
        self.total_chase_bridges += updated
        return updated


# =============================================================================
# 6. Reference 3:1 Hybrid GDN (with 4-tap conv1d) + Full-Attention Transformer
# =============================================================================


class LoopedHybridLayerBase(nn.Module):
    def forward_step(
        self,
        x: torch.Tensor,
        layer_idx: int,
        visit_index: int = 0,
        total_passes: int = 1,
        state_cache: Optional[VirtualLoopStateCache] = None,
        adapter: Optional[LoopAdapterBundle] = None,
        step_idx: int = 0,
        apply_lora: bool = False,
        *,
        cache: Optional[VirtualLoopStateCache] = None,
        lora_pass_idx: Optional[int] = None,
        lora_total_passes: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Any]]:
        raise NotImplementedError


def _apply_linear_with_optional_lora(
    linear: nn.Linear,
    u: torch.Tensor,
    *,
    layer_idx: int,
    proj_name: str,
    visit_index: int,
    total_passes: int,
    adapter: Optional[LoopAdapterBundle],
    apply_lora: bool,
) -> torch.Tensor:
    y = linear(u)
    if apply_lora and adapter is not None:
        lg = adapter.get_lora(layer_idx, proj_name)
        if lg is not None:
            y = lg(u, y, pass_idx=visit_index, total_passes=total_passes)
    return y


class ReferenceGDNLayer(LoopedHybridLayerBase):
    """Reference Gated-DeltaNet layer with canonical ``jasontitus/loopedqwen``
    projections (``in_proj_qkv, in_proj_a, in_proj_b, out_proj, up_proj,
    down_proj`` + frozen ``gate_proj``) AND causal 4-tap depthwise ``conv1d``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        eps: float = 1e-6,
        conv_kernel_size: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.conv_kernel_size = int(conv_kernel_size)

        self.in_norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.mlp_norm_weight = nn.Parameter(torch.ones(hidden_size))

        self.in_proj_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.in_proj_a = nn.Linear(hidden_size, hidden_size, bias=False)
        self.in_proj_b = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.conv1d_weight = nn.Parameter(
            torch.zeros(3 * hidden_size, self.conv_kernel_size, dtype=torch.float32)
        )
        with torch.no_grad():
            self.conv1d_weight[:, -1].fill_(1.0)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward_step(
        self,
        x: torch.Tensor,
        layer_idx: int,
        visit_index: int = 0,
        total_passes: int = 1,
        state_cache: Optional[VirtualLoopStateCache] = None,
        adapter: Optional[LoopAdapterBundle] = None,
        step_idx: int = 0,
        apply_lora: bool = False,
        *,
        cache: Optional[VirtualLoopStateCache] = None,
        lora_pass_idx: Optional[int] = None,
        lora_total_passes: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        B, S, D = x.shape
        sc = state_cache if state_cache is not None else cache
        lp_idx = visit_index if lora_pass_idx is None else lora_pass_idx
        lt_tot = total_passes if lora_total_passes is None else lora_total_passes

        h = rms_norm_fp32(x, self.in_norm_weight, self.eps).to(dtype=x.dtype)
        qkv_raw = _apply_linear_with_optional_lora(
            self.in_proj_qkv, h,
            layer_idx=layer_idx, proj_name="in_proj_qkv",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        a_raw = _apply_linear_with_optional_lora(
            self.in_proj_a, h,
            layer_idx=layer_idx, proj_name="in_proj_a",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        b_raw = _apply_linear_with_optional_lora(
            self.in_proj_b, h,
            layer_idx=layer_idx, proj_name="in_proj_b",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )

        K = self.conv_kernel_size
        if sc is not None:
            st = sc.get_gdn_state(
                layer_idx, visit_index, B, D, x.device, torch.float32,
                conv_dim=3 * D, conv_kernel_size=K,
            )
            state = st.matrix_state.float()
            conv_hist = (
                st.conv_state.float()
                if st.conv_state is not None
                else torch.zeros(B, max(0, K - 1), 3 * D, device=x.device, dtype=torch.float32)
            )
        else:
            state = torch.zeros(B, D, device=x.device, dtype=torch.float32)
            conv_hist = torch.zeros(B, max(0, K - 1), 3 * D, device=x.device, dtype=torch.float32)

        qkv_f = qkv_raw.float()
        if K > 1:
            seq_in = torch.cat([conv_hist, qkv_f], dim=1)
            new_conv_hist = seq_in[:, -(K - 1) :, :].contiguous()
            w_conv = self.conv1d_weight.float()
            conv_out = torch.zeros_like(qkv_f)
            for tap in range(K):
                conv_out = conv_out + seq_in[:, tap : tap + S, :] * w_conv[:, tap].view(1, 1, -1)
        else:
            new_conv_hist = None
            conv_out = qkv_f * self.conv1d_weight.float()[:, 0].view(1, 1, -1)

        q_seq, k_seq, v_seq = conv_out.chunk(3, dim=-1)
        q_seq = F.silu(q_seq)
        k_seq = F.silu(k_seq)
        v_seq = F.silu(v_seq)
        alpha_seq = torch.sigmoid(a_raw.float() + 1.5) * 0.45 + 0.50  # in (0.5, 0.95)
        beta_seq = torch.sigmoid(b_raw.float()) * 0.25

        ys = []
        cum_alpha = torch.ones(B, D, device=x.device, dtype=torch.float32)
        for t in range(S):
            a_t = alpha_seq[:, t, :]
            b_t = beta_seq[:, t, :]
            k_t = k_seq[:, t, :]
            v_t = v_seq[:, t, :]
            q_t = q_seq[:, t, :]
            state = a_t * state + b_t * (v_t - k_t * state)
            ys.append(q_t * state)
            cum_alpha = cum_alpha * a_t

        if sc is not None:
            sc.set_gdn_state(
                layer_idx, visit_index, state, last_step=step_idx + S - 1, conv_state=new_conv_hist
            )

        y_seq = torch.stack(ys, dim=1).to(dtype=x.dtype)
        attn_out = _apply_linear_with_optional_lora(
            self.out_proj, y_seq,
            layer_idx=layer_idx, proj_name="out_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        x = x + attn_out

        m = rms_norm_fp32(x, self.mlp_norm_weight, self.eps).to(dtype=x.dtype)
        g_m = self.gate_proj(m)
        u_m = _apply_linear_with_optional_lora(
            self.up_proj, m,
            layer_idx=layer_idx, proj_name="up_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        d_m = _apply_linear_with_optional_lora(
            self.down_proj, F.silu(g_m) * u_m,
            layer_idx=layer_idx, proj_name="down_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        x = x + d_m
        return x, cum_alpha.detach(), (None if new_conv_hist is None else new_conv_hist.detach())


class ReferenceFQALayer(LoopedHybridLayerBase):
    """Reference Full-Attention layer with canonical 6 LoRA targets."""

    def __init__(self, hidden_size: int, intermediate_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)

        self.in_norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.mlp_norm_weight = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward_step(
        self,
        x: torch.Tensor,
        layer_idx: int,
        visit_index: int = 0,
        total_passes: int = 1,
        state_cache: Optional[VirtualLoopStateCache] = None,
        adapter: Optional[LoopAdapterBundle] = None,
        step_idx: int = 0,
        apply_lora: bool = False,
        *,
        cache: Optional[VirtualLoopStateCache] = None,
        lora_pass_idx: Optional[int] = None,
        lora_total_passes: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        _, S, D = x.shape
        sc = state_cache if state_cache is not None else cache
        lp_idx = visit_index if lora_pass_idx is None else lora_pass_idx
        lt_tot = total_passes if lora_total_passes is None else lora_total_passes

        h = rms_norm_fp32(x, self.in_norm_weight, self.eps).to(dtype=x.dtype)
        q = _apply_linear_with_optional_lora(
            self.q_proj, h,
            layer_idx=layer_idx, proj_name="q_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        k = _apply_linear_with_optional_lora(
            self.k_proj, h,
            layer_idx=layer_idx, proj_name="k_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        v = _apply_linear_with_optional_lora(
            self.v_proj, h,
            layer_idx=layer_idx, proj_name="v_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )

        if sc is not None:
            k_full, v_full = sc.append_kv(layer_idx, visit_index, k, v, last_step=step_idx + S - 1)
        else:
            k_full, v_full = k, v

        S_k = k_full.shape[1]
        scores = torch.matmul(q.float(), k_full.float().transpose(-2, -1)) * (1.0 / math.sqrt(D))
        past_len = S_k - S
        q_pos = torch.arange(past_len, past_len + S, device=x.device).unsqueeze(1)
        k_pos = torch.arange(S_k, device=x.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v_full.float()).to(dtype=x.dtype)

        attn_out = _apply_linear_with_optional_lora(
            self.o_proj, ctx,
            layer_idx=layer_idx, proj_name="o_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        x = x + attn_out

        m = rms_norm_fp32(x, self.mlp_norm_weight, self.eps).to(dtype=x.dtype)
        g_m = self.gate_proj(m)
        u_m = _apply_linear_with_optional_lora(
            self.up_proj, m,
            layer_idx=layer_idx, proj_name="up_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        d_m = _apply_linear_with_optional_lora(
            self.down_proj, F.silu(g_m) * u_m,
            layer_idx=layer_idx, proj_name="down_proj",
            visit_index=lp_idx, total_passes=lt_tot, adapter=adapter, apply_lora=apply_lora,
        )
        x = x + d_m
        return x, None, (k.detach(), v.detach())


class LoopedHybridTransformer(nn.Module):
    """Frozen 3:1 hybrid GDN + Full-Attention transformer + LoopAdapterBundle."""

    def __init__(
        self,
        config: LoopAdapterConfig,
        vocab_size: int = 256,
        intermediate_size: Optional[int] = None,
        with_adapter: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = int(vocab_size)
        self.intermediate_size = (
            int(intermediate_size) if intermediate_size is not None else 2 * config.hidden_size
        )

        self.embed = nn.Embedding(self.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                ReferenceFQALayer(config.hidden_size, self.intermediate_size, eps=config.rms_match_eps)
                if config.is_full_attention_layer(i)
                else ReferenceGDNLayer(
                    config.hidden_size,
                    self.intermediate_size,
                    eps=config.rms_match_eps,
                    conv_kernel_size=config.gdn_conv_kernel_size,
                )
                for i in range(config.num_layers)
            ]
        )
        self.final_norm_weight = nn.Parameter(torch.ones(config.hidden_size))
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)

        self.adapter: Optional[LoopAdapterBundle] = None
        if with_adapter:
            core_shapes = self.collect_core_projection_shapes()
            coda_shapes = self.collect_coda_projection_shapes()
            self.adapter = LoopAdapterBundle(
                config,
                projection_shapes=core_shapes,
                coda_projection_shapes=coda_shapes,
            )

    def collect_core_projection_shapes(self) -> Dict[str, Tuple[int, int]]:
        shapes: Dict[str, Tuple[int, int]] = {}
        for l_idx in range(self.config.core_start, self.config.core_end):
            layer = self.layers[l_idx]
            for proj_name in self.config.target_projections:
                mod = getattr(layer, proj_name, None)
                if isinstance(mod, nn.Linear):
                    shapes[f"{l_idx}.{proj_name}"] = (mod.in_features, mod.out_features)
        return shapes

    def collect_coda_projection_shapes(self) -> Dict[str, Tuple[int, int]]:
        shapes: Dict[str, Tuple[int, int]] = {}
        for l_idx in range(self.config.coda_start, self.config.coda_end):
            layer = self.layers[l_idx]
            for proj_name in self.config.target_projections:
                mod = getattr(layer, proj_name, None)
                if isinstance(mod, nn.Linear):
                    shapes[f"{l_idx}.{proj_name}"] = (mod.in_features, mod.out_features)
        return shapes

    def base_parameters(self) -> List[nn.Parameter]:
        adapter_ids = {id(p) for p in self.adapter.parameters()} if self.adapter is not None else set()
        return [p for p in self.parameters() if id(p) not in adapter_ids]

    def base_weights_sha256(self) -> str:
        h = hashlib.sha256()
        for name, p in sorted(self.named_parameters()):
            if name.startswith("adapter."):
                continue
            h.update(name.encode("utf-8"))
            h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        num_passes: int = 1,
        state_cache: Optional[VirtualLoopStateCache] = None,
        cache: Optional[VirtualLoopStateCache] = None,
        step_idx: int = 0,
        in_think_mode: bool = False,
        loopcd_omega: Optional[float] = None,
        loopcd_ref: Optional[str] = None,
        loopcd_outlier_thresh: Optional[float] = None,
        control_t1: Optional[bool] = None,
        anchor_only: bool = False,
        force_carry: bool = False,
        echolock_cfg: Optional[EchoLockHaltingConfig] = None,
        echolock_state: Optional[EchoLockHaltingState] = None,
        riccati_rho_guard: Optional[float] = None,
        riccati_min_pass: int = 3,
        return_trace: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        cfg = self.config
        sc = state_cache if state_cache is not None else cache
        use_ctrl_t1 = cfg.control_t1 if control_t1 is None else bool(control_t1)
        if not (1 <= num_passes <= cfg.max_passes):
            raise ValueError(f"num_passes={num_passes} outside [1, {cfg.max_passes}]")

        _, S = input_ids.shape
        if sc is not None:
            sc.begin_step_snapshot()

        x = self.embed(input_ids)

        # 1. Prelude [0, core_start): strictly frozen, visit_index = 0
        for l_idx in range(0, cfg.core_start):
            x, _, _ = self.layers[l_idx].forward_step(
                x, layer_idx=l_idx, visit_index=0, total_passes=1,
                state_cache=sc, adapter=None, step_idx=step_idx, apply_lora=False,
            )
        anchor = x

        pass_exits: List[torch.Tensor] = []
        gdn_decays_pass0: Dict[int, torch.Tensor] = {}
        gdn_convs_pass0: Dict[int, torch.Tensor] = {}
        fa_kv_pass0: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        echolock_decisions: List[EchoLockHaltDecision] = []
        riccati_events: List[Dict[str, Any]] = []
        passes_executed = 1
        eff_omega = 0.0

        # 2a. control_t1 path: Prelude -> Core[LoRA ON at (0,0), NO Entry/Mixer] -> Coda[LoRA ON]
        if use_ctrl_t1:
            cur = anchor
            for l_idx in range(cfg.core_start, cfg.core_end):
                cur, alpha0, aux0 = self.layers[l_idx].forward_step(
                    cur, layer_idx=l_idx, visit_index=0, total_passes=2,
                    state_cache=sc, adapter=self.adapter, step_idx=step_idx,
                    apply_lora=(self.adapter is not None),
                    lora_pass_idx=1, lora_total_passes=2,
                )
                if alpha0 is not None:
                    gdn_decays_pass0[l_idx] = alpha0
                    if aux0 is not None:
                        gdn_convs_pass0[l_idx] = aux0
                elif aux0 is not None:
                    fa_kv_pass0[l_idx] = aux0
            pass_exits.append(cur)
            h_core_out = cur
            apply_coda_lora = self.adapter is not None

        # 2b. Normal T == 1: 100% bit-exact frozen stock base model
        elif num_passes == 1 or self.adapter is None:
            cur = anchor
            for l_idx in range(cfg.core_start, cfg.core_end):
                cur, alpha0, aux0 = self.layers[l_idx].forward_step(
                    cur, layer_idx=l_idx, visit_index=0, total_passes=1,
                    state_cache=sc, adapter=None, step_idx=step_idx, apply_lora=False,
                )
                if alpha0 is not None:
                    gdn_decays_pass0[l_idx] = alpha0
                    if aux0 is not None:
                        gdn_convs_pass0[l_idx] = aux0
                elif aux0 is not None:
                    fa_kv_pass0[l_idx] = aux0
            pass_exits.append(cur)
            h_core_out = cur
            apply_coda_lora = False

        # 2c. Normal T >= 2: Pass 0 (frozen core) + Recurrent passes p = 1..T-1
        else:
            cur = anchor
            prev_layer_outs: List[torch.Tensor] = []
            use_lora_p0 = bool(cfg.apply_lora_on_pass0)
            for l_idx in range(cfg.core_start, cfg.core_end):
                cur, alpha0, aux0 = self.layers[l_idx].forward_step(
                    cur, layer_idx=l_idx, visit_index=0, total_passes=num_passes,
                    state_cache=sc, adapter=self.adapter, step_idx=step_idx, apply_lora=use_lora_p0,
                )
                if alpha0 is not None:
                    gdn_decays_pass0[l_idx] = alpha0
                    if aux0 is not None:
                        gdn_convs_pass0[l_idx] = aux0
                elif aux0 is not None:
                    fa_kv_pass0[l_idx] = aux0
                prev_layer_outs.append(cur)
            pass_exits.append(cur)

            prev_delta: Optional[torch.Tensor] = None
            for p in range(1, num_passes):
                s_prev = pass_exits[-1]
                if anchor_only:
                    cur = anchor
                else:
                    cur = self.adapter.workspace_entry(
                        anchor, s_prev, pass_idx=p, total_passes=num_passes, force_carry=force_carry
                    )

                next_layer_outs: List[torch.Tensor] = []
                for l_off, l_idx in enumerate(range(cfg.core_start, cfg.core_end)):
                    if not anchor_only:
                        m_in = (
                            prev_layer_outs[l_off]
                            if (cfg.mixer_source == "layer_prev" and prev_layer_outs)
                            else s_prev
                        )
                        cur = self.adapter.mixers[l_off](
                            cur, m_in, pass_idx=p, total_passes=num_passes
                        )
                    cur, _, _ = self.layers[l_idx].forward_step(
                        cur, layer_idx=l_idx, visit_index=p, total_passes=num_passes,
                        state_cache=sc, adapter=self.adapter, step_idx=step_idx, apply_lora=True,
                    )
                    next_layer_outs.append(cur)

                if riccati_rho_guard is not None and riccati_rho_guard > 0.0:
                    cur, rho_hat, damped = riccati_damp_step(
                        cur, s_prev, prev_delta, pass_idx=p,
                        rho_guard=float(riccati_rho_guard), min_pass_idx=int(riccati_min_pass),
                    )
                    riccati_events.append({"pass_idx": p, "rho_hat": rho_hat, "damped": damped})

                prev_delta = cur - s_prev
                pass_exits.append(cur)
                prev_layer_outs = next_layer_outs
                passes_executed = p + 1

                if echolock_cfg is not None:
                    est = echolock_state if echolock_state is not None else EchoLockHaltingState()
                    dec = norm_gated_echolock_halt(cur, s_prev, passes_executed, est, echolock_cfg)
                    echolock_decisions.append(dec)
                    if dec.should_halt:
                        break

            omega_base = cfg.loopcd_omega if loopcd_omega is None else float(loopcd_omega)
            eff_omega = resolve_loopcd_omega(passes_executed, in_think_mode, omega_base)
            ref_mode = cfg.loopcd_ref if loopcd_ref is None else loopcd_ref
            out_thr = (
                cfg.loopcd_outlier_thresh
                if loopcd_outlier_thresh is None
                else float(loopcd_outlier_thresh)
            )
            if eff_omega != 0.0 and len(pass_exits) >= 2:
                m_ref = pass_exits[0] if ref_mode == "first" else pass_exits[-2]
                h_core_out = loopcd_hidden(
                    pass_exits[-1], m_ref, eff_omega,
                    eps=cfg.rms_match_eps, outlier_rms_thresh=out_thr,
                )
            else:
                h_core_out = pass_exits[-1]
            apply_coda_lora = True

        # CHASE bridge for skipped passes p >= passes_executed (SSM decay + 4-tap conv1d mirror + FA KV sync)
        chase_updated = 0
        if sc is not None and passes_executed < cfg.max_passes:
            chase_updated = sc.bridge_skipped_passes(
                passes_executed=passes_executed,
                gdn_decays_pass0=gdn_decays_pass0,
                gdn_convs_pass0=gdn_convs_pass0,
                fa_kv_pass0=fa_kv_pass0,
                last_step=step_idx + S - 1,
            )

        # 3. Coda [core_end, num_layers): coda.{0..11} LoRAs active when T > 1 or control_t1
        x = h_core_out
        for l_idx in range(cfg.core_end, cfg.num_layers):
            use_coda = bool(apply_coda_lora and cfg.is_coda_layer(l_idx))
            x, _, _ = self.layers[l_idx].forward_step(
                x, layer_idx=l_idx, visit_index=0, total_passes=1,
                state_cache=sc, adapter=self.adapter if use_coda else None,
                step_idx=step_idx, apply_lora=use_coda,
            )

        x_norm = rms_norm_fp32(x, self.final_norm_weight, cfg.rms_match_eps).to(dtype=x.dtype)
        logits = self.lm_head(x_norm)

        if not return_trace:
            return logits
        return logits, {
            "anchor": anchor,
            "pass_exits": pass_exits,
            "core_out": h_core_out,
            "final_hidden": x,
            "effective_omega": eff_omega,
            "passes_executed": passes_executed,
            "chase_updated": chase_updated,
            "echolock_decisions": echolock_decisions,
            "riccati_events": riccati_events,
        }


# =============================================================================
# 7. AdaptiveDepthController (`--loop-passes auto`, T=1..8, T=2+LoopCD)
# =============================================================================


def compute_logit_entropy(logits: Union[torch.Tensor, np.ndarray]) -> float:
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().cpu().to(dtype=torch.float64).reshape(-1)
        if arr.numel() == 0:
            raise ValueError("Empty logits tensor")
        if not torch.isfinite(arr).all():
            raise ValueError("Non-finite logits encountered")
        log_p = torch.log_softmax(arr, dim=-1)
        p = torch.exp(log_p)
        return max(0.0, float(-(p * log_p).sum().item()))
    arr_np = np.asarray(logits, dtype=np.float64).reshape(-1)
    if arr_np.size == 0 or not np.all(np.isfinite(arr_np)):
        raise ValueError("Invalid or non-finite logits array")
    m = float(np.max(arr_np))
    ex = np.exp(arr_np - m)
    z = float(np.sum(ex))
    log_z = m + math.log(z)
    p = ex / z
    return max(0.0, float(-np.sum(p * (arr_np - log_z))))


@dataclass
class AdaptiveDepthConfig:
    max_passes: int = 4
    num_layers: int = 64
    core_layers: int = 16
    tau_low: float = 2.0
    tau_high: float = 3.5
    tau_severe: float = 1.2
    entropy_high: float = 1.6
    entropy_low: float = 0.9
    entropy_severe: float = 2.6
    escalate_patience: int = 1
    min_hold_steps: int = 3
    deescalate_patience: int = 2
    allow_non_think_emergency: bool = False
    loopcd_omega: float = 0.15

    def __post_init__(self) -> None:
        if not (1 <= self.max_passes <= 8):
            raise ValueError(f"max_passes must be in [1, 8], got {self.max_passes}")
        if self.num_layers <= 0 or self.core_layers > self.num_layers:
            raise ValueError("Invalid num_layers/core_layers")
        if self.tau_high <= self.tau_low:
            raise ValueError("Require tau_high > tau_low for hysteresis")
        if self.entropy_high <= self.entropy_low:
            raise ValueError("Require entropy_high > entropy_low for hysteresis")


@dataclass
class DepthDecision:
    num_passes: int
    loopcd_omega: float
    in_think_mode: bool
    reason: str
    entropy: Optional[float] = None
    tau: Optional[float] = None

    @property
    def omega(self) -> float:
        return self.loopcd_omega


class AdaptiveDepthController:
    """Think-aware adaptive recurrent-depth controller (``T = 1..8``) with
    ``T=2 + LoopCD`` unlocked inside ``<think>`` and strict ``omega=0`` outside.
    """

    def __init__(self, config: Optional[AdaptiveDepthConfig] = None) -> None:
        self.config = config or AdaptiveDepthConfig()
        self.reset()

    def reset(self) -> None:
        self.in_think_mode: bool = False
        self.current_passes: int = 1
        self._steps_elevated: int = 0
        self._escalate_streak: int = 0
        self._calm_streak: int = 0
        self._tag_tail: str = ""
        self.total_steps: int = 0
        self.escalations: int = 0
        self.deescalations: int = 0
        self.pass_counts: Dict[int, int] = {t: 0 for t in range(1, 9)}

    def reset_sequence(self, *, prefilled_think: bool = False) -> None:
        """Reset per-sequence transient state at packed-batch boundaries without wiping telemetry."""
        self.in_think_mode = bool(prefilled_think)
        self.current_passes = 1
        self._steps_elevated = 0
        self._escalate_streak = 0
        self._calm_streak = 0
        self._tag_tail = ""

    def update_think_state_from_token_id(
        self,
        token_id: int,
        think_open_id: Optional[int],
        think_close_id: Optional[int],
    ) -> bool:
        """Deterministic token-ID <think> state machine (immune to quoted '</think>' in prose/code)."""
        if think_open_id is not None and int(token_id) == int(think_open_id):
            self.in_think_mode = True
            self._tag_tail = ""
        elif think_close_id is not None and int(token_id) == int(think_close_id):
            self.in_think_mode = False
            self._tag_tail = ""
        return self.in_think_mode

    def update_think_state_from_text(self, token_text: str) -> bool:
        if not token_text:
            return self.in_think_mode
        window = self._tag_tail + token_text
        idx = 0
        while idx < len(window):
            o_pos = window.find("<think>", idx)
            c_pos = window.find("</think>", idx)
            if o_pos == -1 and c_pos == -1:
                break
            if o_pos != -1 and (c_pos == -1 or o_pos < c_pos):
                self.in_think_mode = True
                idx = o_pos + len("<think>")
            else:
                self.in_think_mode = False
                idx = c_pos + len("</think>")
        self._tag_tail = window[idx:][-16:]
        return self.in_think_mode

    def decide(
        self,
        *,
        in_think_mode: Optional[bool] = None,
        token_text: Optional[str] = None,
        dflash_tau: Optional[float] = None,
        pass1_logits: Optional[Union[torch.Tensor, np.ndarray]] = None,
        pass1_entropy: Optional[float] = None,
    ) -> DepthDecision:
        cfg = self.config
        if in_think_mode is not None:
            self.in_think_mode = bool(in_think_mode)
        elif token_text is not None:
            self.update_think_state_from_text(token_text)

        ent: Optional[float] = None
        if pass1_entropy is not None:
            ent = float(pass1_entropy)
            if not math.isfinite(ent):
                raise ValueError(f"Non-finite pass1_entropy={ent}")
        elif pass1_logits is not None:
            ent = compute_logit_entropy(pass1_logits)

        tau: Optional[float] = None
        if dflash_tau is not None:
            tau = float(dflash_tau)
            if not math.isfinite(tau):
                raise ValueError(f"Non-finite dflash_tau={tau}")

        tau_trigger = tau is not None and tau <= cfg.tau_low
        ent_trigger = ent is not None and ent > cfg.entropy_high
        severe = (
            (tau is not None and tau <= cfg.tau_severe and ent_trigger)
            or (ent is not None and ent >= cfg.entropy_severe and tau_trigger)
            or (tau is None and ent is not None and ent >= cfg.entropy_severe)
            or (ent is None and tau is not None and tau <= cfg.tau_severe)
        )
        is_calm = (tau is None or tau >= cfg.tau_high) and (ent is None or ent <= cfg.entropy_low)

        reason = "steady"
        if not self.in_think_mode:
            if cfg.allow_non_think_emergency and severe and cfg.max_passes >= 2:
                prev = self.current_passes
                self.current_passes = min(2, cfg.max_passes)
                self._steps_elevated += 1
                if prev == 1 and self.current_passes > 1:
                    self.escalations += 1
                reason = "non_think_emergency"
            else:
                if self.current_passes > 1:
                    self.deescalations += 1
                self.current_passes = 1
                self._steps_elevated = 0
                self._escalate_streak = 0
                self._calm_streak = 0
                reason = "direct_t1"
        else:
            if tau_trigger or ent_trigger:
                self._escalate_streak += 1
                self._calm_streak = 0
                if self._escalate_streak >= cfg.escalate_patience:
                    if severe and cfg.max_passes >= 4:
                        target_t = 4
                        reason = "severe_t4"
                    elif ent_trigger:
                        target_t = min(3, cfg.max_passes)
                        reason = "entropy_t3"
                    else:
                        target_t = min(2, cfg.max_passes)
                        reason = "tau_drop_t2"

                    if target_t > self.current_passes:
                        self.escalations += 1
                        self.current_passes = target_t
                        self._steps_elevated = 1
                    elif target_t < self.current_passes:
                        reason = f"hysteresis_hold_t{self.current_passes}"
                        self._steps_elevated += 1
                    else:
                        self._steps_elevated += 1
                else:
                    reason = "escalate_wait"
            else:
                self._escalate_streak = 0
                if self.current_passes > 1:
                    self._steps_elevated += 1
                    if is_calm and self._steps_elevated > cfg.min_hold_steps:
                        self._calm_streak += 1
                        if self._calm_streak >= cfg.deescalate_patience:
                            self.current_passes = 1
                            self._steps_elevated = 0
                            self._calm_streak = 0
                            self.deescalations += 1
                            reason = "deescalate_t1"
                        else:
                            reason = "calm_wait"
                    else:
                        if not is_calm:
                            self._calm_streak = 0
                        reason = "hysteresis_hold"
                else:
                    reason = "think_easy_t1"

        omega = resolve_loopcd_omega(self.current_passes, self.in_think_mode, cfg.loopcd_omega)
        self.total_steps += 1
        self.pass_counts[self.current_passes] = self.pass_counts.get(self.current_passes, 0) + 1
        return DepthDecision(
            num_passes=self.current_passes,
            loopcd_omega=omega,
            in_think_mode=self.in_think_mode,
            reason=reason,
            entropy=ent,
            tau=tau,
        )

    def telemetry(self) -> Dict[str, Any]:
        pcts = {
            f"pct_T{t}": (100.0 * self.pass_counts.get(t, 0) / float(self.total_steps))
            if self.total_steps > 0
            else 0.0
            for t in range(1, 9)
        }
        if self.total_steps == 0:
            return {
                "total_steps": 0,
                "pass_counts": dict(self.pass_counts),
                **pcts,
                "avg_passes": 0.0,
                "relative_compute_cost": 1.0,
                "compute_savings_vs_fixed_T3": 0.0,
                "compute_savings_vs_fixed_T4": 0.0,
                "estimated_wall_clock_savings_vs_T3": 0.0,
                "estimated_wall_clock_savings_vs_T4": 0.0,
                "escalations": self.escalations,
                "deescalations": self.deescalations,
            }
        avg_t = sum(t * c for t, c in self.pass_counts.items()) / float(self.total_steps)
        core_frac = self.config.core_layers / float(self.config.num_layers)
        avg_cost = 1.0 + (avg_t - 1.0) * core_frac
        cost_t3 = 1.0 + 2.0 * core_frac
        cost_t4 = 1.0 + 3.0 * core_frac
        sav_t3 = max(0.0, 1.0 - avg_cost / cost_t3)
        sav_t4 = max(0.0, 1.0 - avg_cost / cost_t4)
        return {
            "total_steps": self.total_steps,
            "pass_counts": dict(self.pass_counts),
            **pcts,
            "avg_passes": avg_t,
            "relative_compute_cost": avg_cost,
            "compute_savings_vs_fixed_T3": sav_t3,
            "compute_savings_vs_fixed_T4": sav_t4,
            "estimated_wall_clock_savings_vs_T3": sav_t3,
            "estimated_wall_clock_savings_vs_T4": sav_t4,
            "escalations": self.escalations,
            "deescalations": self.deescalations,
        }


# =============================================================================
# 8. Volta SM70 `.dloop` v2 Exporter & Loader + `.safetensors` + Sibling JSON
# =============================================================================


def _align_up(offset: int, align: int = DLOOP_DATA_ALIGN) -> int:
    return (offset + align - 1) // align * align


def _normalize_lora_dtype(lora_dtype: str) -> str:
    aliases = {
        "fp32": "float32",
        "float32": "float32",
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
    }
    if lora_dtype not in aliases:
        raise ValueError(f"Unsupported lora_dtype={lora_dtype!r}")
    return aliases[lora_dtype]


_FP16_MATRIX_SUFFIXES = (
    "workspace_entry.entry_a",
    "workspace_entry.entry_b",
    ".mixer.mix_a",
    ".mixer.mix_b",
    ".lora_a",
    ".lora_b",
)


def _select_export_dtype(
    name: str,
    lora_dtype_norm: str,
    matrices_fp16: bool = False,
) -> torch.dtype:
    if matrices_fp16:
        # Tier-0 80-SM cooperative FP16: ONLY 2D projection matrices in FP16;
        # ALL norms and ALL pass/rem gates remain strictly FP32!
        if name in _FP16_MATRIX_SUFFIXES or name.endswith(_FP16_MATRIX_SUFFIXES):
            return torch.float16
        return torch.float32
    if name.startswith("workspace_entry.") or ".mixer." in name:
        return torch.float32
    if name.endswith((".pass_delta", ".rem_delta")):
        return torch.float32
    if lora_dtype_norm == "float16":
        return torch.float16
    if lora_dtype_norm == "bfloat16":
        return torch.bfloat16
    return torch.float32


def export_loop_adapter_sm70(
    adapter: LoopAdapterBundle,
    out_path: Union[str, Path],
    *,
    lora_dtype: str = "float32",
    also_write_safetensors: Union[bool, str, Path] = False,
    metadata: Optional[Mapping[str, Any]] = None,
    version: Optional[int] = None,
    matrices_fp16: Optional[bool] = None,
    n_ctas_coop: int = DLOOP_COOP_DEFAULT_CTAS,
    scratch_bytes: int = DLOOP_COOP_SCRATCH_BYTES,
    prefolded_gates: bool = False,
) -> Dict[str, Any]:
    lora_dtype_norm = _normalize_lora_dtype(lora_dtype)
    if version is None:
        version = DLOOP_BINARY_VERSION_V3 if matrices_fp16 else DLOOP_BINARY_VERSION
    if version not in (DLOOP_BINARY_VERSION_V1, DLOOP_BINARY_VERSION, DLOOP_BINARY_VERSION_V3):
        raise ValueError(f"Unsupported .dloop version={version}")
    if matrices_fp16 is None:
        matrices_fp16 = version == DLOOP_BINARY_VERSION_V3
    if matrices_fp16 and version < DLOOP_BINARY_VERSION_V3:
        raise ValueError("matrices_fp16=True requires .dloop version=3")
    if not (1 <= int(n_ctas_coop) <= DLOOP_COOP_MAX_CTAS):
        raise ValueError(f"n_ctas_coop must be in [1, {DLOOP_COOP_MAX_CTAS}], got {n_ctas_coop}")
    sc_i = int(scratch_bytes)
    if sc_i != 0 and not (DLOOP_COOP_SCRATCH_BYTES <= sc_i <= DLOOP_COOP_SCRATCH_MAX_BYTES):
        raise ValueError(
            f"scratch_bytes must be 0 or in [{DLOOP_COOP_SCRATCH_BYTES}, {DLOOP_COOP_SCRATCH_MAX_BYTES}], got {scratch_bytes}"
        )

    out_p = Path(out_path)
    if out_p.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {out_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cfg = adapter.config
    tensors = adapter.tensor_dict()

    payload_parts: List[bytes] = []
    manifest_entries: List[Dict[str, Any]] = []
    cur_offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().cpu().contiguous()
        dst_dtype = _select_export_dtype(name, lora_dtype_norm, matrices_fp16=bool(matrices_fp16))
        t_out = t.to(dtype=dst_dtype).contiguous()
        if dst_dtype == torch.bfloat16:
            raw = t_out.view(torch.uint16).numpy().tobytes()
            dtype_tag = "bfloat16"
        elif dst_dtype == torch.float16:
            raw = t_out.numpy().tobytes()
            dtype_tag = "float16"
        else:
            raw = t_out.numpy().tobytes()
            dtype_tag = "float32"

        aligned_off = _align_up(cur_offset, DLOOP_DATA_ALIGN)
        if aligned_off > cur_offset:
            payload_parts.append(b"\x00" * (aligned_off - cur_offset))
        cur_offset = aligned_off
        payload_parts.append(raw)
        manifest_entries.append(
            {
                "name": name,
                "dtype": dtype_tag,
                "shape": list(t_out.shape),
                "offset": cur_offset,
                "nbytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        cur_offset += len(raw)

    payload_bytes = b"".join(payload_parts)
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    manifest_obj: Dict[str, Any] = {
        "format": "dloop_sm70",
        "version": version,
        "data_align": DLOOP_DATA_ALIGN,
        "lora_dtype": "float16" if matrices_fp16 else lora_dtype_norm,
        "matrices_fp16": bool(matrices_fp16),
        "prefolded_gates": bool(prefolded_gates),
        "n_ctas_coop": int(n_ctas_coop),
        "scratch_bytes": int(scratch_bytes),
        "config": cfg.to_dict(),
        "projection_shapes": {k: list(v) for k, v in sorted(adapter.projection_shapes.items())},
        "coda_projection_shapes": {
            k: list(v) for k, v in sorted(adapter.coda_projection_shapes.items())
        },
        "payload_bytes": len(payload_bytes),
        "payload_sha256": payload_sha256,
        "metadata": dict(metadata or {}),
        "tensors": manifest_entries,
    }
    manifest_bytes = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

    flags = 0
    if lora_dtype_norm == "float16" or matrices_fp16:
        flags |= DLOOP_FLAG_LORA_FP16
    if cfg.apply_lora_on_pass0:
        flags |= DLOOP_FLAG_LORA_ON_PASS0
    if cfg.gate_per_channel:
        flags |= DLOOP_FLAG_GATE_PER_CHANNEL
    if cfg.delta_rms_match:
        flags |= DLOOP_FLAG_DELTA_RMS_MATCH
    if cfg.control_t1:
        flags |= DLOOP_FLAG_CONTROL_T1
    if cfg.loopcd_ref == "first":
        flags |= DLOOP_FLAG_LOOPCD_REF_FIRST
    if matrices_fp16:
        flags |= DLOOP_FLAG_MATRICES_FP16
    if prefolded_gates:
        flags |= DLOOP_FLAG_PREFOLDED_GATES

    header = struct.pack(
        DLOOP_HEADER_FMT,
        DLOOP_MAGIC,
        version,
        flags,
        cfg.num_layers,
        cfg.core_start,
        cfg.core_end,
        cfg.hidden_size,
        cfg.max_passes,
        cfg.entry_rank,
        cfg.mixer_rank,
        cfg.lora_rank,
        len(manifest_entries),
        len(manifest_bytes),
        float(cfg.lora_alpha),
        float(cfg.rms_eps),
        float(cfg.loopcd_omega),
    )
    if version in (DLOOP_BINARY_VERSION, DLOOP_BINARY_VERSION_V3):
        header += struct.pack(
            DLOOP_HEADER_V2_EXT_FMT,
            int(cfg.effective_t_max),
            int(cfg.coda_lora_layers),
            int(cfg.coda_lora_rank),
            LOOPCD_REF_FIRST if cfg.loopcd_ref == "first" else LOOPCD_REF_PREV,
            float(cfg.rms_match_eps),
            int(n_ctas_coop) if version == DLOOP_BINARY_VERSION_V3 else 0,
            int(scratch_bytes) if version == DLOOP_BINARY_VERSION_V3 else 0,
        )

    pre_data_len = len(header) + len(manifest_bytes)
    data_start_off = _align_up(pre_data_len, DLOOP_DATA_ALIGN)
    pad_bytes = b"\x00" * (data_start_off - pre_data_len)
    with out_p.open("wb") as fh:
        fh.write(header)
        fh.write(manifest_bytes)
        fh.write(pad_bytes)
        fh.write(payload_bytes)

    st_path: Optional[Path] = None
    json_path: Optional[Path] = None
    if also_write_safetensors:
        if not HAS_SAFETENSORS or safetensors_save_file is None:
            raise RuntimeError("safetensors package is not available.")
        st_path = (
            out_p.with_suffix(".safetensors")
            if isinstance(also_write_safetensors, bool)
            else Path(also_write_safetensors)
        )
        st_tensors = {
            e["name"]: tensors[e["name"]].detach().cpu().to(
                dtype=_select_export_dtype(e["name"], lora_dtype_norm, matrices_fp16=bool(matrices_fp16))
            ).contiguous()
            for e in manifest_entries
        }
        st_meta = {
            "format": "diamond_loop_q30",
            "config_json": json.dumps(cfg.to_dict(), sort_keys=True),
            "projection_shapes_json": json.dumps(
                {k: list(v) for k, v in sorted(adapter.projection_shapes.items())}, sort_keys=True
            ),
            "coda_projection_shapes_json": json.dumps(
                {k: list(v) for k, v in sorted(adapter.coda_projection_shapes.items())}, sort_keys=True
            ),
        }
        safetensors_save_file(st_tensors, str(st_path), metadata=st_meta)
        json_path = st_path.with_suffix(".json")
        sibling_meta = {
            "version": "v4.1" if cfg.delta_rms_match else "v3.1",
            "config": cfg.to_dict(),
            "delta_rms_match": cfg.delta_rms_match,
            "t_max": cfg.effective_t_max,
            "control_t1": cfg.control_t1,
            "lora_alpha": cfg.lora_alpha,
            "loop_cd_omega": cfg.loopcd_omega,
            "loop_cd_ref": cfg.loopcd_ref,
        }
        json_path.write_text(json.dumps(sibling_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "dloop_path": str(out_p),
        "safetensors_path": None if st_path is None else str(st_path),
        "metadata_json_path": None if json_path is None else str(json_path),
        "version": version,
        "header_bytes": len(header),
        "data_start_offset": data_start_off,
        "num_tensors": len(manifest_entries),
        "payload_bytes": len(payload_bytes),
        "total_bytes": data_start_off + len(payload_bytes),
        "payload_sha256": payload_sha256,
    }


def load_loop_adapter_sm70(
    in_path: Union[str, Path],
    *,
    verify_checksum: bool = True,
    verify_checksums: Optional[bool] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[LoopAdapterBundle, Dict[str, Any]]:
    """Load and cryptographically verify a ``.dloop`` v1 (68B) or v2 (96B) binary file."""
    do_verify = verify_checksum if verify_checksums is None else bool(verify_checksums)
    p = Path(in_path)
    blob = p.read_bytes()
    if len(blob) < DLOOP_HEADER_BYTES:
        raise ValueError(f"{p} truncated ({len(blob)} < {DLOOP_HEADER_BYTES} bytes)")

    (
        magic, version, flags, h_num_layers, h_core_start, h_core_end,
        h_hidden, h_max_passes, h_entry_rank, h_mixer_rank, h_lora_rank,
        num_tensors, manifest_len, _h_alpha, _h_eps, _h_omega,
    ) = struct.unpack(DLOOP_HEADER_FMT, blob[:DLOOP_HEADER_BYTES])

    if magic != DLOOP_MAGIC:
        raise ValueError(f"Bad .dloop magic: {magic!r}")
    if version == DLOOP_BINARY_VERSION_V1:
        if flags & DLOOP_FLAG_MATRICES_FP16:
            raise ValueError("DLOOP_FLAG_MATRICES_FP16 is invalid for .dloop version=1")
        hdr_len = DLOOP_HEADER_BYTES
    elif version in (DLOOP_BINARY_VERSION, DLOOP_BINARY_VERSION_V3):
        hdr_len = DLOOP_HEADER_V2_BYTES
        if len(blob) < hdr_len:
            raise ValueError(f"{p} truncated v{version} header ({len(blob)} < {hdr_len})")
    else:
        raise ValueError(f"Unsupported .dloop version {version}")

    manifest_end = hdr_len + manifest_len
    if manifest_end > len(blob):
        raise ValueError(f"Manifest extends past EOF ({manifest_end} > {len(blob)})")

    manifest = json.loads(blob[hdr_len:manifest_end].decode("utf-8"))
    data_align = int(manifest.get("data_align", DLOOP_DATA_ALIGN))
    data_start = _align_up(manifest_end, data_align)
    if data_start > len(blob):
        raise ValueError(f"Data section starts past EOF ({data_start} > {len(blob)})")

    cfg = LoopAdapterConfig.from_dict(manifest["config"])
    # Cross-check binary header fields against JSON manifest (catches binary header tampering!)
    header_checks = [
        ("num_layers", h_num_layers, cfg.num_layers),
        ("core_start", h_core_start, cfg.core_start),
        ("core_end", h_core_end, cfg.core_end),
        ("hidden_size", h_hidden, cfg.hidden_size),
        ("max_passes", h_max_passes, cfg.max_passes),
        ("entry_rank", h_entry_rank, cfg.entry_rank),
        ("mixer_rank", h_mixer_rank, cfg.mixer_rank),
        ("lora_rank", h_lora_rank, cfg.lora_rank),
    ]
    for fname, hv, mv in header_checks:
        if hv != mv:
            raise ValueError(f"Header tamper detected on {fname}: header={hv} != manifest={mv}")

    if version in (DLOOP_BINARY_VERSION, DLOOP_BINARY_VERSION_V3):
        t_max_h, coda_l_h, coda_r_h, lcd_ref_h, rms_m_eps_h, n_ctas_h, scratch_h = struct.unpack(
            DLOOP_HEADER_V2_EXT_FMT, blob[DLOOP_HEADER_BYTES:DLOOP_HEADER_V2_BYTES]
        )
        if t_max_h != cfg.effective_t_max or coda_l_h != cfg.coda_lora_layers or coda_r_h != cfg.coda_lora_rank:
            raise ValueError(f"Header v{version} metadata mismatch vs manifest!")
        if version == DLOOP_BINARY_VERSION_V3:
            if (
                n_ctas_h > DLOOP_COOP_MAX_CTAS
                or (scratch_h != 0 and not (DLOOP_COOP_SCRATCH_BYTES <= scratch_h <= DLOOP_COOP_SCRATCH_MAX_BYTES))
            ):
                raise ValueError(f"Header v3 invalid coop bounds: n_ctas={n_ctas_h}, scratch={scratch_h}")
            if "n_ctas_coop" in manifest and int(manifest["n_ctas_coop"]) != n_ctas_h:
                raise ValueError("Header v3 n_ctas_coop mismatch vs manifest!")
            if "scratch_bytes" in manifest and int(manifest["scratch_bytes"]) != scratch_h:
                raise ValueError("Header v3 scratch_bytes mismatch vs manifest!")
            if "matrices_fp16" in manifest and bool(flags & DLOOP_FLAG_MATRICES_FP16) != bool(manifest["matrices_fp16"]):
                raise ValueError("Header v3 matrices_fp16 flag mismatch vs manifest!")
            if "prefolded_gates" in manifest and bool(flags & DLOOP_FLAG_PREFOLDED_GATES) != bool(manifest["prefolded_gates"]):
                raise ValueError("Header v3 prefolded_gates flag mismatch vs manifest!")
        elif flags & DLOOP_FLAG_MATRICES_FP16:
            raise ValueError(f"DLOOP_FLAG_MATRICES_FP16 is invalid for .dloop version={version}")
        cfg.loopcd_ref = "first" if lcd_ref_h == LOOPCD_REF_FIRST else "prev"
        cfg.rms_match_eps = float(rms_m_eps_h)
        cfg.delta_rms_match = bool(flags & DLOOP_FLAG_DELTA_RMS_MATCH)
        cfg.control_t1 = bool(flags & DLOOP_FLAG_CONTROL_T1)

    payload = blob[data_start:]
    if do_verify:
        got_sha = hashlib.sha256(payload).hexdigest()
        exp_sha = manifest.get("payload_sha256")
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"Payload SHA-256 mismatch: expected {exp_sha}, got {got_sha}")

    proj_shapes = {k: (int(v[0]), int(v[1])) for k, v in manifest.get("projection_shapes", {}).items()}
    coda_shapes = {
        k: (int(v[0]), int(v[1])) for k, v in manifest.get("coda_projection_shapes", {}).items()
    }
    bundle = LoopAdapterBundle(cfg, projection_shapes=proj_shapes, coda_projection_shapes=coda_shapes)

    entries = manifest.get("tensors", [])
    if len(entries) != num_tensors:
        raise ValueError(f"Header tensor count {num_tensors} != manifest {len(entries)}")

    loaded_tensors: Dict[str, torch.Tensor] = {}
    for entry in entries:
        name = entry["name"]
        off = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        shape = tuple(int(s) for s in entry["shape"])
        dtype_tag = entry["dtype"]
        if (data_start + off) % data_align != 0:
            raise ValueError(f"Tensor {name!r} offset {data_start + off} not {data_align}B aligned")
        if off + nbytes > len(payload):
            raise ValueError(f"Tensor {name!r} extends past payload EOF")
        raw = payload[off : off + nbytes]
        if do_verify and "sha256" in entry:
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Per-tensor SHA-256 mismatch for {name!r}")
        if dtype_tag in ("f32", "float32"):
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
            t = torch.from_numpy(arr)
        elif dtype_tag in ("f16", "float16"):
            arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)
            t = torch.from_numpy(arr)
        elif dtype_tag in ("bf16", "bfloat16"):
            arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(shape)
            t = torch.from_numpy(arr).view(torch.bfloat16)
        else:
            raise ValueError(f"Unknown dtype_tag={dtype_tag!r}")
        loaded_tensors[name] = t

    remapped = remap_hf_loop_adapter_keys(loaded_tensors, cfg)
    bundle.load_tensor_dict(remapped, strict=True)
    bundle.to(device=device)
    return bundle, manifest


def load_loop_adapter_safetensors(
    path: Union[str, Path],
    *,
    config_override: Optional[LoopAdapterConfig] = None,
    strict: bool = True,
) -> Tuple[LoopAdapterBundle, Dict[str, Any]]:
    """Load a ``.safetensors`` adapter checkpoint, automatically reading sibling
    ``ckpt_*.json`` metadata (if present) or embedded ``config_json``.
    """
    if not HAS_SAFETENSORS or safe_open is None:
        raise RuntimeError("safetensors package is not available.")
    p = Path(path)
    raw_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            raw_tensors[k] = f.get_tensor(k)

    sibling_json = p.with_suffix(".json")
    if config_override is not None:
        cfg = config_override
    elif sibling_json.exists():
        cfg = LoopAdapterConfig.from_checkpoint_metadata(sibling_json)
    elif "config_json" in meta:
        cfg = LoopAdapterConfig.from_dict(json.loads(meta["config_json"]))
    else:
        cfg = LoopAdapterConfig()

    remapped = remap_hf_loop_adapter_keys(raw_tensors, cfg)

    proj_shapes: Dict[str, Tuple[int, int]] = {}
    coda_shapes: Dict[str, Tuple[int, int]] = {}
    if "projection_shapes_json" in meta:
        proj_shapes = {
            k: (int(v[0]), int(v[1]))
            for k, v in json.loads(meta["projection_shapes_json"]).items()
        }
    if "coda_projection_shapes_json" in meta:
        coda_shapes = {
            k: (int(v[0]), int(v[1]))
            for k, v in json.loads(meta["coda_projection_shapes_json"]).items()
        }
    if not proj_shapes:
        for k, t in remapped.items():
            mc = re.match(
                r"^core_steps\.(\d+)\.layer\.(?:linear_attn|self_attn|mlp)\.([A-Za-z0-9_]+)\.lora_a$",
                k,
            )
            if mc:
                j, proj = int(mc.group(1)), mc.group(2)
                b_key = k[:-6] + "lora_b"
                if b_key in remapped:
                    proj_shapes[f"{cfg.core_start + j}.{proj}"] = (
                        int(t.shape[1]),
                        int(remapped[b_key].shape[0]),
                    )
    if not coda_shapes:
        for k, t in remapped.items():
            mc = re.match(
                r"^coda\.(\d+)\.(?:linear_attn|self_attn|mlp)\.([A-Za-z0-9_]+)\.lora_a$",
                k,
            )
            if mc:
                c_idx, proj = int(mc.group(1)), mc.group(2)
                b_key = k[:-6] + "lora_b"
                if b_key in remapped:
                    coda_shapes[f"{cfg.coda_start + c_idx}.{proj}"] = (
                        int(t.shape[1]),
                        int(remapped[b_key].shape[0]),
                    )

    bundle = LoopAdapterBundle(cfg, projection_shapes=proj_shapes, coda_projection_shapes=coda_shapes)
    bundle.load_tensor_dict(remapped, strict=strict)
    return bundle, meta


# =============================================================================
# 9. Tier-1 TreeWY Plan Builder, DeepConf Monitor & Self-Certainty Helpers
#    (1:1 reference parity with loop_runtime.inc & SM70 TreeWY/BallotCompact)
# =============================================================================


def build_treewy_plan(
    parent: Optional[Sequence[int]],
    n_nodes: int,
    win_node: int = -1,
) -> Dict[str, Any]:
    """Validate topological speculative verification tree (N <= 16) and compute ancestor masks."""
    if not (1 <= int(n_nodes) <= 16):
        raise ValueError(f"n_nodes must be in [1, 16], got {n_nodes}")
    n = int(n_nodes)
    if win_node != -1 and not (0 <= int(win_node) < n):
        raise ValueError(f"win_node must be -1 or in [0, {n - 1}], got {win_node}")
    par_list = [i - 1 for i in range(n)] if parent is None else [int(x) for x in parent]
    if len(par_list) != n:
        raise ValueError(f"parent length {len(par_list)} != n_nodes {n}")

    anc_mask: List[int] = [0] * n
    depths: List[int] = [0] * n
    n_roots = 0
    is_linear = True
    for i, p in enumerate(par_list):
        if p < -1 or p >= i:
            raise ValueError(f"Non-topological or cyclic parent[{i}]={p}")
        if p != i - 1:
            is_linear = False
        if p == -1:
            anc_mask[i] = 1 << i
            depths[i] = 1
            n_roots += 1
        else:
            anc_mask[i] = (1 << i) | anc_mask[p]
            depths[i] = depths[p] + 1

    return {
        "n_nodes": n,
        "win_node": int(win_node),
        "win_anc_mask": 0 if win_node < 0 else anc_mask[int(win_node)],
        "max_depth": max(depths),
        "n_roots": n_roots,
        "is_linear": is_linear,
        "parent": par_list,
        "anc_mask": anc_mask,
    }


def self_certainty_score(logits: Union[torch.Tensor, np.ndarray, Sequence[float]]) -> float:
    """Compute exact FP64 Self-Certainty D_KL(U || p) = ln(Z) - mean(x - m) - ln(n) >= 0."""
    arr = np.asarray(logits.detach().cpu().numpy() if isinstance(logits, torch.Tensor) else logits, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("logits must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contain NaN or Inf")
    m = float(np.max(arr))
    d = arr - m
    z = float(np.sum(np.exp(d)))
    c_raw = math.log(max(z, 1.0)) - float(np.mean(d))
    return max(0.0, c_raw - math.log(float(arr.size)))


class DeepConfMonitor:
    """Rolling-window DeepConf online confidence pruning monitor (1:1 with loop_runtime.inc)."""

    def __init__(self, win_cap: int = 16, prune_thresh: float = 1.5) -> None:
        if not (1 <= int(win_cap) <= 32):
            raise ValueError(f"win_cap must be in [1, 32], got {win_cap}")
        if not math.isfinite(float(prune_thresh)):
            raise ValueError("prune_thresh must be finite")
        self.win_cap = int(win_cap)
        self.prune_thresh = float(prune_thresh) if float(prune_thresh) > 0.0 else 1.5
        self.ring: List[float] = []
        self.count: int = 0
        self.pruned: bool = False
        self.last_conf: float = 0.0
        self.win_mean: float = 0.0
        self.min_win_mean: float = float("inf")

    def update(self, topk_logits: Union[torch.Tensor, np.ndarray, Sequence[float]]) -> Tuple[bool, float]:
        arr = np.asarray(
            topk_logits.detach().cpu().numpy() if isinstance(topk_logits, torch.Tensor) else topk_logits,
            dtype=np.float64,
        ).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("topk_logits must be non-empty and finite")
        m = float(np.max(arr))
        d = arr - m
        z = float(np.sum(np.exp(d)))
        c_t = math.log(max(z, 1.0)) - float(np.mean(d))
        self.last_conf = c_t
        if len(self.ring) < self.win_cap:
            self.ring.append(c_t)
        else:
            self.ring[self.count % self.win_cap] = c_t
        self.count += 1
        self.win_mean = sum(self.ring) / float(len(self.ring))
        if self.win_mean < self.min_win_mean:
            self.min_win_mean = self.win_mean
        should_prune = (self.count >= self.win_cap) and (self.win_mean < self.prune_thresh)
        if should_prune:
            self.pruned = True
        return should_prune, self.win_mean
