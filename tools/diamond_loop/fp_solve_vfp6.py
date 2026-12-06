# SPDX-License-Identifier: MIT
"""
Project Diamond-Loop: Zero-Backprop Quant-to-Loop Cholesky Alignment (`FP-Solve`)
and Adapter-Only `SelfWrite / GSPO` Generational Trainer.

Implements:
  1. `cholesky_nullspace_ridge_solve`: exact FP64 closed-form null-space ridge /
     Cholesky normal-equation solver (zero backprop, zero labels).
  2. `FPSolveAligner`: aligns ONLY FP32 loop-control parameters (`WorkspaceEntry.B_e`,
     `CrossPassMixer.B_m`, and per-pass `LoraGroup.B`) against live quantized
     `V100-FP6` hidden activations to preserve Banach contraction stability
     (pass-to-pass cosine similarity, contraction ratio, zero hidden-norm blowup).
     Strictly rejects & rolls back any update degrading held-out calibration NLL
     or `T=1` bit-identity.
  3. `AdapterGSPORunner`: freezes 100% of base weights (verified via SHA-256),
     trains ONLY the FP32 loop adapter using sequence-level asymmetric-clipped
     GSPO ratios (`0.20 / 0.28`) + deeper-pass solve bonus (`+0.35`), with strict
     hidden-holdout gating across `T in {2, 3, 4}` and automatic checkpoint rollback.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .loop_adapter_vfp6 import (
        LoopAdapterBundle,
        LoopedHybridTransformer,
        rms_fp32,
        rms_norm_fp32,
    )
except ImportError:
    from loop_adapter_vfp6 import (
        LoopAdapterBundle,
        LoopedHybridTransformer,
        rms_fp32,
        rms_norm_fp32,
    )


# =============================================================================
# 1. Banach Contraction & Loop-Dynamics Diagnostics
# =============================================================================

@torch.no_grad()
def compute_loop_dynamics_metrics(
    pass_exits: Sequence[torch.Tensor],
    ref_pass_exits: Optional[Sequence[torch.Tensor]] = None,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """
    Compute recurrent-depth dynamical health metrics across passes `m_1 .. m_T`:
      - `pass_cosine_sim`: cosine similarity `cos(m_p, m_{p-1})` for `p = 2..T`
      - `contraction_ratios`: Banach step ratios `||m_{p+1}-m_p|| / (||m_p-m_{p-1}|| + eps)`
      - `max_contraction_ratio`: max Banach contraction ratio (healthy `< 1.0`)
      - `norm_ratios`: `rms(m_p) / (rms(m_1) + eps)` per pass (norm-blowup monitor)
      - `max_norm_ratio`: worst-case hidden-norm ratio across passes
      - `alignment_mse_per_pass` & `mean_alignment_mse`: MSE vs reference passes
      - `alignment_cosine_per_pass` & `mean_alignment_cosine`: cosine vs reference passes
    """
    if not pass_exits:
        raise ValueError("pass_exits must be non-empty.")

    exits_f = [m.detach().float() for m in pass_exits]
    base_rms = float(torch.sqrt(exits_f[0].pow(2).mean()).item())
    norm_ratios = [
        float(torch.sqrt(m.pow(2).mean()).item()) / max(base_rms, eps) for m in exits_f
    ]

    pass_cosines: List[float] = []
    step_norms: List[float] = []
    for i in range(1, len(exits_f)):
        prev_v = exits_f[i - 1].reshape(-1, exits_f[i - 1].shape[-1])
        curr_v = exits_f[i].reshape(-1, exits_f[i].shape[-1])
        cos = F.cosine_similarity(curr_v, prev_v, dim=-1, eps=eps).mean().item()
        pass_cosines.append(float(cos))
        diff = (curr_v - prev_v).norm(dim=-1).mean().item()
        step_norms.append(float(diff))

    contraction_ratios: List[float] = []
    for i in range(1, len(step_norms)):
        contraction_ratios.append(step_norms[i] / max(step_norms[i - 1], eps))

    metrics: Dict[str, Any] = {
        "num_passes": len(exits_f),
        "norm_ratios": norm_ratios,
        "max_norm_ratio": max(norm_ratios),
        "pass_cosine_sim": pass_cosines,
        "mean_pass_cosine_sim": float(sum(pass_cosines) / len(pass_cosines)) if pass_cosines else 1.0,
        "step_norms": step_norms,
        "contraction_ratios": contraction_ratios,
        "max_contraction_ratio": max(contraction_ratios) if contraction_ratios else 0.0,
        "alignment_mse_per_pass": [],
        "mean_alignment_mse": None,
        "alignment_cosine_per_pass": [],
        "mean_alignment_cosine": None,
    }

    if ref_pass_exits is not None:
        n_cmp = min(len(exits_f), len(ref_pass_exits))
        mses: List[float] = []
        cos_refs: List[float] = []
        for i in range(n_cmp):
            q_i = exits_f[i]
            r_i = ref_pass_exits[i].detach().float().to(device=q_i.device)
            mses.append(float((q_i - r_i).pow(2).mean().item()))
            qv = q_i.reshape(-1, q_i.shape[-1])
            rv = r_i.reshape(-1, r_i.shape[-1])
            cos_refs.append(float(F.cosine_similarity(qv, rv, dim=-1, eps=eps).mean().item()))
        metrics["alignment_mse_per_pass"] = mses
        metrics["mean_alignment_mse"] = float(sum(mses) / len(mses)) if mses else 0.0
        # Also track recurrent passes (p >= 1) specifically
        rec_mses = mses[1:] if len(mses) > 1 else mses
        metrics["recurrent_alignment_mse"] = float(sum(rec_mses) / len(rec_mses)) if rec_mses else 0.0
        metrics["alignment_cosine_per_pass"] = cos_refs
        metrics["mean_alignment_cosine"] = float(sum(cos_refs) / len(cos_refs)) if cos_refs else 1.0

    return metrics


@torch.no_grad()
def compute_causal_nll(
    model: LoopedHybridTransformer,
    input_ids: torch.Tensor,
    num_passes: int,
    in_think_mode: bool = True,
) -> Tuple[float, Dict[str, Any]]:
    """Compute next-token cross-entropy NLL and trace for `input_ids: [B, L]`."""
    if input_ids.ndim != 2 or input_ids.shape[1] < 2:
        raise ValueError(f"Expected input_ids of shape [B, L>=2], got {tuple(input_ids.shape)}")
    logits, trace = model(
        input_ids=input_ids,
        num_passes=num_passes,
        in_think_mode=in_think_mode,
        return_trace=True,
    )
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = input_ids[:, 1:].long().contiguous()
    nll = float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1)).item())
    return nll, trace


# =============================================================================
# 2. Closed-Form Null-Space Ridge / Cholesky Solver (Zero Backprop!)
# =============================================================================

@torch.no_grad()
def cholesky_nullspace_ridge_solve_from_gram(
    gram_zz: torch.Tensor,
    gram_zr: torch.Tensor,
    scale: Union[float, torch.Tensor] = 1.0,
    ridge: float = 1e-2,
    gram_preserve: Optional[torch.Tensor] = None,
    null_weight: float = 0.0,
    P_null: Optional[torch.Tensor] = None,
    max_delta_norm: Optional[float] = None,
    out_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Exact FP64 closed-form null-space ridge / Cholesky solver operating directly
    on pre-accumulated streaming Gram matrices `G_ZZ = Z^T Z [r, r]` and
    `G_ZR = Z^T R [r, D]` (`O(r * D)` memory regardless of calibration token count).

    Supports BOTH scalar `scale` (float or 1-element tensor) AND per-channel `[D]`
    vector `scale` (exact closed-form solution for every output channel `d`).
    """
    Gzz = gram_zz.detach().to(dtype=torch.float64)
    Gzr = gram_zr.detach().to(dtype=torch.float64)
    r = int(Gzz.shape[0])
    D = int(Gzr.shape[1])
    dev = out_device if out_device is not None else Gzz.device

    if r == 0 or D == 0 or not torch.isfinite(Gzz).all() or not torch.isfinite(Gzr).all():
        return torch.zeros((D, r), dtype=torch.float32, device=dev)

    if P_null is not None:
        Pn = P_null.detach().to(device=Gzz.device, dtype=torch.float64)
        Gzz = Pn @ Gzz @ Pn
        Gzr = Pn @ Gzr
    else:
        Pn = None

    Gpres: Optional[torch.Tensor] = None
    if gram_preserve is not None and null_weight > 0.0 and Pn is None:
        Gpres = gram_preserve.detach().to(device=Gzz.device, dtype=torch.float64)

    scale_vec: Optional[torch.Tensor] = None
    if isinstance(scale, torch.Tensor):
        st = scale.detach().to(device=Gzz.device, dtype=torch.float64).reshape(-1)
        if not torch.isfinite(st).all():
            return torch.zeros((D, r), dtype=torch.float32, device=dev)
        if st.numel() == 1:
            c_scalar = float(st.item())
        elif st.numel() == D:
            scale_vec = st
            c_scalar = 0.0
        else:
            raise ValueError(f"scale tensor length {st.numel()} must be 1 or D={D}.")
    else:
        c_scalar = float(scale)
        if not math.isfinite(c_scalar):
            return torch.zeros((D, r), dtype=torch.float32, device=dev)

    eye = torch.eye(r, dtype=torch.float64, device=Gzz.device)

    if scale_vec is None:
        if abs(c_scalar) < 1e-8:
            return torch.zeros((D, r), dtype=torch.float32, device=dev)
        gram = (c_scalar * c_scalar) * Gzz
        if Gpres is not None:
            gram = gram + float(null_weight) * Gpres
        mean_diag = float(torch.trace(gram).item()) / float(max(r, 1))
        lam_eff = max(float(ridge) * max(mean_diag, 1e-8), 1e-10)
        G = 0.5 * (gram + gram.T) + lam_eff * eye
        rhs = c_scalar * Gzr

        L: Optional[torch.Tensor] = None
        jitter = 0.0
        for _ in range(5):
            L_try, info = torch.linalg.cholesky_ex(G + jitter * eye)
            if int(info.item()) == 0:
                L = L_try
                break
            jitter = max(lam_eff, 1e-8) if jitter == 0.0 else jitter * 10.0

        X = torch.linalg.lstsq(G, rhs).solution if L is None else torch.cholesky_solve(rhs, L)
    else:
        active = scale_vec.abs() >= 1e-8
        if not bool(active.any().item()):
            return torch.zeros((D, r), dtype=torch.float32, device=dev)
        mean_c2 = float(scale_vec[active].pow(2).mean().item())
        mean_diag = float(torch.trace(Gzz).item()) / float(max(r, 1))
        lam_eff = max(float(ridge) * max(mean_c2 * mean_diag, 1e-8), 1e-10)

        if Gpres is None:
            G_sym = 0.5 * (Gzz + Gzz.T)
            evals, evecs = torch.linalg.eigh(G_sym)
            evals = evals.clamp(min=0.0)
            proj_rhs = evecs.T @ Gzr
            denom = evals.unsqueeze(1) * scale_vec.pow(2).unsqueeze(0) + lam_eff
            scaled_proj = (scale_vec.unsqueeze(0) * proj_rhs) / denom
            scaled_proj = torch.where(active.unsqueeze(0), scaled_proj, torch.zeros_like(scaled_proj))
            X = evecs @ scaled_proj
        else:
            c2 = scale_vec.pow(2).view(D, 1, 1)
            G_batch = c2 * Gzz.unsqueeze(0) + float(null_weight) * Gpres.unsqueeze(0) + lam_eff * eye.unsqueeze(0)
            G_batch = 0.5 * (G_batch + G_batch.transpose(-1, -2))
            rhs_b = (scale_vec.unsqueeze(0) * Gzr).T.unsqueeze(-1)
            L_b, info_b = torch.linalg.cholesky_ex(G_batch)
            if bool((info_b == 0).all().item()):
                X_b = torch.cholesky_solve(rhs_b, L_b).squeeze(-1)
            else:
                X_b = torch.linalg.solve(G_batch + max(lam_eff, 1e-8) * eye.unsqueeze(0), rhs_b).squeeze(-1)
            X = torch.where(active.unsqueeze(1), X_b, torch.zeros_like(X_b)).T

    if Pn is not None:
        X = Pn @ X

    dB = X.T.to(device=dev, dtype=torch.float32)
    if not torch.isfinite(dB).all():
        return torch.zeros((D, r), dtype=torch.float32, device=dev)

    if max_delta_norm is not None and max_delta_norm > 0.0:
        f_norm = float(torch.linalg.norm(dB).item())
        if f_norm > max_delta_norm:
            dB = dB * (float(max_delta_norm) / f_norm)
    return dB


@torch.no_grad()
def cholesky_nullspace_ridge_solve(
    Z: torch.Tensor,
    R: torch.Tensor,
    scale: Union[float, torch.Tensor] = 1.0,
    ridge: float = 1e-2,
    Z_preserve: Optional[torch.Tensor] = None,
    null_weight: float = 0.0,
    exact_null_rank: int = 0,
    max_delta_norm: Optional[float] = None,
) -> torch.Tensor:
    """
    Exact FP64 closed-form null-space ridge / Cholesky solver supporting both
    scalar `scale` and per-channel `[D]` vector `scale`.
    """
    Zf = Z.detach().reshape(-1, Z.shape[-1]).to(dtype=torch.float64)
    Rf = R.detach().reshape(-1, R.shape[-1]).to(dtype=torch.float64)
    if Zf.shape[0] != Rf.shape[0]:
        raise ValueError(f"Row mismatch between Z {tuple(Zf.shape)} and R {tuple(Rf.shape)}")
    N, r = Zf.shape
    D = Rf.shape[1]

    if N == 0 or not torch.isfinite(Zf).all() or not torch.isfinite(Rf).all():
        return torch.zeros((D, r), dtype=torch.float32, device=Z.device)

    P_null: Optional[torch.Tensor] = None
    gram_preserve: Optional[torch.Tensor] = None
    if Z_preserve is not None:
        Zp = Z_preserve.detach().reshape(-1, r).to(dtype=torch.float64)
        if exact_null_rank > 0:
            k = min(int(exact_null_rank), r - 1, Zp.shape[0])
            if k > 0:
                _, _, Vh = torch.linalg.svd(Zp, full_matrices=False)
                Vk = Vh[:k, :]
                P_null = torch.eye(r, dtype=torch.float64, device=Zf.device) - Vk.T @ Vk
        elif null_weight > 0.0:
            gram_preserve = Zp.T @ Zp

    return cholesky_nullspace_ridge_solve_from_gram(
        gram_zz=Zf.T @ Zf,
        gram_zr=Zf.T @ Rf,
        scale=scale,
        ridge=ridge,
        gram_preserve=gram_preserve,
        null_weight=null_weight,
        P_null=P_null,
        max_delta_norm=max_delta_norm,
        out_device=Z.device,
    )


# =============================================================================
# 3. FP-Solve Aligner (Zero-Backprop Quant-to-Loop Cholesky Alignment)
# =============================================================================

@dataclass
class FPSolveConfig:
    """Configuration for zero-backprop FP-Solve Quant-to-Loop alignment."""

    align_passes: int = 4
    eval_passes: Tuple[int, ...] = (2, 3, 4)
    ridge_grid: Tuple[float, ...] = (1e-2, 5e-2, 2e-1, 1.0, 3.0, 10.0)
    null_weight: float = 0.05
    align_entry: bool = True
    align_mixer: bool = True
    align_lora: bool = True
    init_zero_gates_to: float = 0.25   # If gm/gamma == 0 at init, lift safely so B_e/B_m can act
    max_delta_norm: float = 10.0
    nll_degradation_tol: float = 1e-4  # Strictly reject held-out NLL degradation > tol
    norm_blowup_cap: float = 2.0       # Reject hidden-norm ratio blowup
    target_banach_contraction: float = 0.85  # Used in teacherless self-contraction mode
    in_think_mode: bool = True


@dataclass
class FPSolveReport:
    accepted: bool
    reason: str
    selected_ridge: Optional[float]
    t1_max_abs_err: float
    base_weights_unchanged: bool
    val_nll_before: Dict[int, float]
    val_nll_after: Dict[int, float]
    val_metrics_before: Dict[int, Dict[str, Any]]
    val_metrics_after: Dict[int, Dict[str, Any]]
    updated_tensors: int = 0


def _snapshot_adapter(adapter: LoopAdapterBundle) -> Dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in adapter.tensor_dict().items()}


@torch.no_grad()
def _lift_zero_gates_safely(
    gate_param: nn.Parameter,
    B_param: nn.Parameter,
    init_val: float,
    eps: float = 1e-6,
) -> None:
    """
    Safely lift zero/near-zero gate channel(s) to `init_val` after zeroing
    previously masked rows of `B_param` so `y_cur` is preserved bit-for-bit.
    Supports both scalar `[1]` and per-channel `[D]` gate tensors.
    """
    g_flat = gate_param.data.reshape(-1)
    zero_mask = g_flat.abs() < eps
    if not bool(zero_mask.any().item()):
        return
    if g_flat.numel() == 1:
        B_param.data.zero_()
        gate_param.data.fill_(float(init_val))
    else:
        B_param.data[zero_mask, :] = 0.0
        g_flat[zero_mask] = float(init_val)


@torch.no_grad()
def _capture_teacher_core_trace(
    model: LoopedHybridTransformer,
    input_ids: torch.Tensor,
    num_passes: int,
) -> Dict[str, Any]:
    """
    Capture per-pass & per-layer intermediate reference targets inside the core
    without gradients (used by FP-Solve to align quantized core passes).
    """
    cfg = model.config
    x = model.embed(input_ids)
    for l_idx in range(0, cfg.core_start):
        x, _, _ = model.layers[l_idx].forward_step(
            x, layer_idx=l_idx, visit_index=0, total_passes=1, apply_lora=False
        )

    anchor = x.detach().clone()
    pass_exits: List[torch.Tensor] = []
    entry_outs: Dict[int, torch.Tensor] = {}
    mixer_outs: Dict[Tuple[int, int], torch.Tensor] = {}
    layer_outs: Dict[Tuple[int, int], torch.Tensor] = {}
    proj_outs: Dict[Tuple[int, int, str], torch.Tensor] = {}

    prev_layer_outs: List[torch.Tensor] = []
    for p in range(num_passes):
        if p == 0:
            cur = anchor
            use_lora = bool(cfg.apply_lora_on_pass0 and model.adapter is not None and num_passes > 1)
        else:
            assert model.adapter is not None
            cur = model.adapter.get_entry(p)(
                anchor, pass_exits[-1], pass_idx=p, total_passes=num_passes
            )
            entry_outs[p] = cur.detach().clone()
            use_lora = True

        cur_layer_outs: List[torch.Tensor] = []
        for l_off, l_idx in enumerate(range(cfg.core_start, cfg.core_end)):
            if p >= 1:
                assert model.adapter is not None
                m_in = (
                    prev_layer_outs[l_off]
                    if (cfg.mixer_source == "layer_prev" and prev_layer_outs)
                    else pass_exits[-1]
                )
                cur = model.adapter.get_mixer(p, l_idx)(
                    cur, m_in, pass_idx=p, total_passes=num_passes
                )
                mixer_outs[(p, l_idx)] = cur.detach().clone()

            # Register forward hooks on core linears to capture reference projection outputs
            layer = model.layers[l_idx]
            handles = []
            for proj_name in cfg.target_projections:
                mod = getattr(layer, proj_name, None)
                if isinstance(mod, nn.Linear):
                    def _make_hook(pp: int, ll: int, pn: str):
                        def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                            u = inp[0]
                            y = out
                            if use_lora and model.adapter is not None and num_passes > 1:
                                lg = model.adapter.get_lora(ll, pn)
                                if lg is not None:
                                    y = lg(u, y, pass_idx=pp, total_passes=num_passes)
                            proj_outs[(pp, ll, pn)] = y.detach().clone()
                        return _hook
                    handles.append(mod.register_forward_hook(_make_hook(p, l_idx, proj_name)))
            try:
                cur, _, _ = layer.forward_step(
                    cur,
                    layer_idx=l_idx,
                    visit_index=p,
                    total_passes=num_passes,
                    adapter=model.adapter,
                    apply_lora=use_lora,
                )
            finally:
                for h in handles:
                    h.remove()

            cur_layer_outs.append(cur.detach().clone())
            layer_outs[(p, l_idx)] = cur.detach().clone()

        pass_exits.append(cur.detach().clone())
        prev_layer_outs = cur_layer_outs

    # Capture coda LoRA target projection outputs when num_passes > 1
    coda_proj_outs: Dict[Tuple[int, str], torch.Tensor] = {}
    if num_passes > 1 and model.adapter is not None and cfg.coda_lora_layers > 0:
        x_coda = pass_exits[-1]
        for l_idx in range(cfg.coda_start, cfg.coda_end):
            layer = model.layers[l_idx]
            handles = []
            for proj_name in cfg.target_projections:
                mod = getattr(layer, proj_name, None)
                lg = model.adapter.get_lora(l_idx, proj_name)
                if isinstance(mod, nn.Linear) and lg is not None:
                    def _mk_coda_hook(ll: int, pn: str, lgrp: Any):
                        def _hk(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                            coda_proj_outs[(ll, pn)] = lgrp(
                                inp[0], out, pass_idx=0, total_passes=1
                            ).detach().clone()
                        return _hk
                    handles.append(mod.register_forward_hook(_mk_coda_hook(l_idx, proj_name, lg)))
            try:
                x_coda, _, _ = layer.forward_step(
                    x_coda,
                    layer_idx=l_idx,
                    visit_index=0,
                    total_passes=1,
                    adapter=model.adapter,
                    apply_lora=True,
                )
            finally:
                for h in handles:
                    h.remove()

    return {
        "anchor": anchor,
        "pass_exits": pass_exits,
        "entry_outs": entry_outs,
        "mixer_outs": mixer_outs,
        "layer_outs": layer_outs,
        "proj_outs": proj_outs,
        "coda_proj_outs": coda_proj_outs,
    }


def _linearized_open_channel_features(
    mod: Any,
    z: torch.Tensor,
    ref: torch.Tensor,
    b_weight: torch.Tensor,
) -> torch.Tensor:
    """For v4/v4.1 ``delta_rms_match=True``, scale features ``z`` by per-token
    RMS gain ``rms(ref, 1e-6) / rms(delta_cur, 1e-6)`` for Gauss-Newton ridge step.
    For v3.1 ``delta_rms_match=False``, returns ``z`` unchanged."""
    if not getattr(mod, "delta_rms_match", False):
        return z
    delta_cur = F.linear(z.float(), b_weight.float())
    eps_m = float(getattr(mod, "rms_match_eps", 1e-6))
    gain = rms_fp32(ref, eps_m) / rms_fp32(delta_cur, eps_m)
    return z.float() * gain


def _apply_trust_region_delta(
    weight: nn.Parameter,
    delta: torch.Tensor,
    eval_err_fn: Any,
    is_nonlinear: bool,
) -> bool:
    """Apply ``delta`` to ``weight``; for nonlinear ``delta_rms_match=True`` perform
    a lightweight backtracking check over {1.0, 0.5, 0.25} so residual MSE never increases."""
    if not is_nonlinear:
        weight.add_(delta.to(device=weight.device, dtype=weight.dtype))
        return True
    base_err = float(eval_err_fn())
    orig = weight.detach().clone()
    best_err = base_err
    best_step = 0.0
    for alpha in (1.0, 0.5, 0.25):
        weight.copy_(orig + (alpha * delta).to(device=weight.device, dtype=weight.dtype))
        e = float(eval_err_fn())
        if math.isfinite(e) and e < best_err:
            best_err = e
            best_step = alpha
    if best_step > 0.0:
        weight.copy_(orig + (best_step * delta).to(device=weight.device, dtype=weight.dtype))
        return True
    weight.copy_(orig)
    return False


class FPSolveAligner:
    """
    Zero-backprop, zero-label Quant-to-Loop Cholesky Aligner (`FP-Solve`).

    Aligns ONLY FP32 loop-control weights (`entry.B_e`, `mixer.B_m`, `LoraGroup.B`)
    against live quantized (`V100-FP6`) activations with strict held-out NLL,
    Banach-contraction, hidden-norm, and `T=1` bit-identity gating.
    """

    def __init__(self, config: Optional[FPSolveConfig] = None) -> None:
        self.config = config or FPSolveConfig()

    @torch.no_grad()
    def _solve_single_ridge(
        self,
        quant_model: LoopedHybridTransformer,
        cal_input_ids: torch.Tensor,
        ridge: float,
        teacher_trace: Optional[Dict[str, Any]],
        teacher_traces_by_T: Optional[Mapping[int, Dict[str, Any]]] = None,
    ) -> int:
        assert not torch.is_grad_enabled(), "FP-Solve must execute strictly with zero backprop!"
        assert quant_model.adapter is not None, "quant_model has no LoopAdapterBundle."

        cfg = quant_model.config
        scfg = self.config
        T = min(scfg.align_passes, cfg.max_passes)
        adapter = quant_model.adapter
        updated = 0

        # Run prelude on live quantized model
        x = quant_model.embed(cal_input_ids)
        for l_idx in range(0, cfg.core_start):
            x, _, _ = quant_model.layers[l_idx].forward_step(
                x, layer_idx=l_idx, visit_index=0, total_passes=1, apply_lora=False
            )
        anchor_q = x.detach()

        # Pass 0 on live quantized model (collects preserve features & initial pass exit)
        pass_exits_q: List[torch.Tensor] = []
        prev_layer_outs_q: List[torch.Tensor] = []
        cur = anchor_q
        use_lora_p0 = bool(cfg.apply_lora_on_pass0 and T > 1)
        p0_proj_inputs: Dict[Tuple[int, str], torch.Tensor] = {}

        for l_idx in range(cfg.core_start, cfg.core_end):
            layer = quant_model.layers[l_idx]
            handles = []
            for proj_name in cfg.target_projections:
                mod = getattr(layer, proj_name, None)
                if isinstance(mod, nn.Linear):
                    def _mk(ll: int, pn: str):
                        def _hk(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                            p0_proj_inputs[(ll, pn)] = inp[0].detach()
                        return _hk
                    handles.append(mod.register_forward_hook(_mk(l_idx, proj_name)))
            try:
                cur, _, _ = layer.forward_step(
                    cur,
                    layer_idx=l_idx,
                    visit_index=0,
                    total_passes=T,
                    adapter=adapter,
                    apply_lora=use_lora_p0,
                )
            finally:
                for h in handles:
                    h.remove()
            prev_layer_outs_q.append(cur.detach())
        pass_exits_q.append(cur.detach())

        # Step 1: Error-propagating alignment of shared WorkspaceEntry.entry_b &
        # 16 shared CrossPassMixer.mix_b across p = 1..T-1 (supports BOTH v3.1 & v4.1!)
        entry_mod = adapter.workspace_entry
        if scfg.align_entry and T >= 2:
            _lift_zero_gates_safely(entry_mod.g_mix_base, entry_mod.entry_b, scfg.init_zero_gates_to)
        if scfg.align_mixer and T >= 2:
            for l_off in range(cfg.num_core_layers):
                mx = adapter.mixers[l_off]
                _lift_zero_gates_safely(mx.gamma, mx.mix_b, scfg.init_zero_gates_to)

        entry_obs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        mixer_obs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {
            l_off: [] for l_off in range(cfg.num_core_layers)
        }

        for p in range(1, T):
            s_prev_q = pass_exits_q[-1]
            if scfg.align_entry:
                _, z_e_raw, af_e = entry_mod.compute_features(anchor_q, s_prev_q)
                y_cur_e = entry_mod(anchor_q, s_prev_q, pass_idx=p, total_passes=T)
                _, gm_eff = entry_mod.effective_gates(pass_idx=p, total_passes=T)
                if teacher_trace is not None and p in teacher_trace["entry_outs"]:
                    y_tgt_e = teacher_trace["entry_outs"][p].to(device=y_cur_e.device, dtype=y_cur_e.dtype)
                else:
                    prev_m = s_prev_q.float()
                    anc_f = anchor_q.float()
                    damped = anc_f + scfg.target_banach_contraction * (prev_m - anc_f)
                    damped = damped * (rms_fp32(anc_f, cfg.rms_match_eps) / rms_fp32(damped, cfg.rms_match_eps))
                    y_tgt_e = damped.to(dtype=y_cur_e.dtype)
                entry_obs.append((s_prev_q, y_tgt_e, p))
                z_e = _linearized_open_channel_features(entry_mod, z_e_raw, af_e, entry_mod.entry_b)
                R_e = y_tgt_e.float() - y_cur_e.float()
                dB_e = cholesky_nullspace_ridge_solve(
                    Z=z_e,
                    R=R_e,
                    scale=gm_eff,
                    ridge=ridge,
                    max_delta_norm=scfg.max_delta_norm,
                )
                def _eval_entry_obs(obs=entry_obs) -> float:
                    return sum(
                        float((yt.float() - entry_mod(anchor_q, sp, pass_idx=pp, total_passes=T).float()).pow(2).mean().item())
                        for sp, yt, pp in obs
                    ) / float(len(obs))
                if _apply_trust_region_delta(
                    entry_mod.entry_b,
                    dB_e,
                    _eval_entry_obs,
                    is_nonlinear=(entry_mod.delta_rms_match or len(entry_obs) > 1),
                ):
                    updated += 1

            cur = entry_mod(anchor_q, s_prev_q, pass_idx=p, total_passes=T)
            cur_layer_outs_q: List[torch.Tensor] = []

            for l_off, l_idx in enumerate(range(cfg.core_start, cfg.core_end)):
                mixer_mod = adapter.mixers[l_off]
                m_in = (
                    prev_layer_outs_q[l_off]
                    if (cfg.mixer_source == "layer_prev" and prev_layer_outs_q)
                    else s_prev_q
                )
                if scfg.align_mixer:
                    z_m_raw = mixer_mod.compute_features(m_in)
                    y_cur_m = mixer_mod(cur, m_in, pass_idx=p, total_passes=T)
                    _, g_eff = mixer_mod.effective_gates(pass_idx=p, total_passes=T)
                    if teacher_trace is not None and (p, l_idx) in teacher_trace["mixer_outs"]:
                        y_tgt_m = teacher_trace["mixer_outs"][(p, l_idx)].to(
                            device=y_cur_m.device, dtype=y_cur_m.dtype
                        )
                    else:
                        ref_l = prev_layer_outs_q[l_off].float()
                        cur_f = y_cur_m.float()
                        damped = ref_l + scfg.target_banach_contraction * (cur_f - ref_l)
                        damped = damped * (rms_fp32(ref_l, cfg.rms_match_eps) / rms_fp32(damped, cfg.rms_match_eps))
                        y_tgt_m = damped.to(dtype=y_cur_m.dtype)
                    cur_snap = cur
                    mixer_obs[l_off].append((cur_snap, m_in, y_tgt_m, p))
                    z_m = _linearized_open_channel_features(mixer_mod, z_m_raw, cur.float(), mixer_mod.mix_b)
                    R_m = y_tgt_m.float() - y_cur_m.float()
                    dB_m = cholesky_nullspace_ridge_solve(
                        Z=z_m,
                        R=R_m,
                        scale=g_eff,
                        ridge=ridge,
                        max_delta_norm=scfg.max_delta_norm,
                    )
                    m_obs = mixer_obs[l_off]
                    if _apply_trust_region_delta(
                        mixer_mod.mix_b,
                        dB_m,
                        lambda obs=m_obs, mm=mixer_mod: sum(
                            float((yt_s.float() - mm(c_s, m_s, pass_idx=pp, total_passes=T).float()).pow(2).mean().item())
                            for c_s, m_s, yt_s, pp in obs
                        ) / float(len(obs)),
                        is_nonlinear=(mixer_mod.delta_rms_match or len(m_obs) > 1),
                    ):
                        updated += 1

                cur = mixer_mod(cur, m_in, pass_idx=p, total_passes=T)
                cur, _, _ = quant_model.layers[l_idx].forward_step(
                    cur,
                    layer_idx=l_idx,
                    visit_index=p,
                    total_passes=T,
                    adapter=adapter,
                    apply_lora=True,
                )
                cur_layer_outs_q.append(cur.detach())

            pass_exits_q.append(cur.detach())
            prev_layer_outs_q = cur_layer_outs_q

        # Step 2: Joint multi-depth `(p', r')` alignment of shared LoraGroup.B across all eval depths!
        if scfg.align_lora:
            traces_map: Dict[int, Dict[str, Any]] = {}
            if teacher_traces_by_T:
                traces_map.update(teacher_traces_by_T)
            elif teacher_trace is not None:
                traces_map[T] = teacher_trace

            lora_gzz: Dict[Tuple[int, str], torch.Tensor] = {}
            lora_gzr: Dict[Tuple[int, str], torch.Tensor] = {}

            for t_depth, t_tr in sorted(traces_map.items()):
                if t_depth < 2 or t_depth > cfg.max_passes:
                    continue
                # Run live quantized passes up to t_depth to capture exact (p', r') projection residuals
                if cfg.mixer_source == "layer_prev" or cfg.apply_lora_on_pass0:
                    c0 = anchor_q
                    prev_l_t = []
                    for l_i in range(cfg.core_start, cfg.core_end):
                        c0, _, _ = quant_model.layers[l_i].forward_step(
                            c0,
                            layer_idx=l_i,
                            visit_index=0,
                            total_passes=t_depth,
                            adapter=adapter,
                            apply_lora=bool(cfg.apply_lora_on_pass0),
                        )
                        prev_l_t.append(c0.detach())
                    p_exits_t = [c0.detach()]
                else:
                    p_exits_t = [pass_exits_q[0]]
                    prev_l_t = []

                for p in range(1, t_depth):
                    cur_t = adapter.get_entry(p)(
                        anchor_q, p_exits_t[-1], pass_idx=p, total_passes=t_depth
                    )
                    next_l_t: List[torch.Tensor] = []
                    for l_off, l_idx in enumerate(range(cfg.core_start, cfg.core_end)):
                        m_in = (
                            prev_l_t[l_off]
                            if (cfg.mixer_source == "layer_prev" and prev_l_t)
                            else p_exits_t[-1]
                        )
                        cur_t = adapter.get_mixer(p, l_idx)(
                            cur_t, m_in, pass_idx=p, total_passes=t_depth
                        )
                        layer = quant_model.layers[l_idx]
                        handles = []
                        for proj_name in cfg.target_projections:
                            mod = getattr(layer, proj_name, None)
                            lg = adapter.get_lora(l_idx, proj_name)
                            if isinstance(mod, nn.Linear) and lg is not None:
                                def _mk_lora(pp: int, td: int, ll: int, pn: str, lgrp: Any, tr_ref: Dict[str, Any]):
                                    def _hk(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                                        if (pp, ll, pn) not in tr_ref["proj_outs"]:
                                            return
                                        u_q = inp[0].detach()
                                        y_q = lgrp(u_q, out.detach(), pass_idx=pp, total_passes=td)
                                        z_l = lgrp.compute_gated_features(u_q, pass_idx=pp, total_passes=td)
                                        y_tgt = tr_ref["proj_outs"][(pp, ll, pn)].to(
                                            device=y_q.device, dtype=y_q.dtype
                                        )
                                        zf = z_l.reshape(-1, z_l.shape[-1]).to(dtype=torch.float64)
                                        rf = (y_tgt.float() - y_q.float()).reshape(-1, y_q.shape[-1]).to(dtype=torch.float64)
                                        k_lp = (ll, pn)
                                        if k_lp not in lora_gzz:
                                            lora_gzz[k_lp] = zf.T @ zf
                                            lora_gzr[k_lp] = zf.T @ rf
                                        else:
                                            lora_gzz[k_lp] = lora_gzz[k_lp] + (zf.T @ zf)
                                            lora_gzr[k_lp] = lora_gzr[k_lp] + (zf.T @ rf)
                                    return _hk
                                handles.append(
                                    mod.register_forward_hook(_mk_lora(p, t_depth, l_idx, proj_name, lg, t_tr))
                                )
                        try:
                            cur_t, _, _ = layer.forward_step(
                                cur_t,
                                layer_idx=l_idx,
                                visit_index=p,
                                total_passes=t_depth,
                                adapter=adapter,
                                apply_lora=True,
                            )
                        finally:
                            for h in handles:
                                h.remove()
                        next_l_t.append(cur_t.detach())
                    p_exits_t.append(cur_t.detach())
                    prev_l_t = next_l_t

                # Also accumulate coda.{0..11} LoRA Gram matrices when present!
                coda_targets = t_tr.get("coda_proj_outs", {})
                if coda_targets and cfg.coda_lora_layers > 0:
                    x_coda_q = p_exits_t[-1]
                    for l_idx in range(cfg.coda_start, cfg.coda_end):
                        layer = quant_model.layers[l_idx]
                        handles = []
                        for proj_name in cfg.target_projections:
                            mod = getattr(layer, proj_name, None)
                            lg = adapter.get_lora(l_idx, proj_name)
                            if isinstance(mod, nn.Linear) and lg is not None and (l_idx, proj_name) in coda_targets:
                                def _mk_coda(ll: int, pn: str, lgrp: Any, y_ref: torch.Tensor):
                                    def _hk(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                                        u_q = inp[0].detach()
                                        y_q = lgrp(u_q, out.detach(), pass_idx=0, total_passes=1)
                                        z_l = lgrp.compute_gated_features(u_q, pass_idx=0, total_passes=1)
                                        y_tgt = y_ref.to(device=y_q.device, dtype=y_q.dtype)
                                        zf = z_l.reshape(-1, z_l.shape[-1]).to(dtype=torch.float64)
                                        rf = (y_tgt.float() - y_q.float()).reshape(-1, y_q.shape[-1]).to(dtype=torch.float64)
                                        k_lp = (ll, pn)
                                        if k_lp not in lora_gzz:
                                            lora_gzz[k_lp] = zf.T @ zf
                                            lora_gzr[k_lp] = zf.T @ rf
                                        else:
                                            lora_gzz[k_lp] = lora_gzz[k_lp] + (zf.T @ zf)
                                            lora_gzr[k_lp] = lora_gzr[k_lp] + (zf.T @ rf)
                                    return _hk
                                handles.append(
                                    mod.register_forward_hook(
                                        _mk_coda(l_idx, proj_name, lg, coda_targets[(l_idx, proj_name)])
                                    )
                                )
                        try:
                            x_coda_q, _, _ = layer.forward_step(
                                x_coda_q,
                                layer_idx=l_idx,
                                visit_index=0,
                                total_passes=1,
                                adapter=adapter,
                                apply_lora=True,
                            )
                        finally:
                            for h in handles:
                                h.remove()

            for (l_idx, proj_name), gzz in sorted(lora_gzz.items()):
                lg = adapter.get_lora(l_idx, proj_name)
                if lg is None:
                    continue
                gpres: Optional[torch.Tensor] = None
                if scfg.null_weight > 0.0 and (l_idx, proj_name) in p0_proj_inputs:
                    u0 = p0_proj_inputs[(l_idx, proj_name)]
                    zp = lg.compute_gated_features(u0, pass_idx=0, total_passes=T).reshape(-1, lg.rank).to(dtype=torch.float64)
                    gpres = zp.T @ zp
                dB_l = cholesky_nullspace_ridge_solve_from_gram(
                    gram_zz=gzz,
                    gram_zr=lora_gzr[(l_idx, proj_name)],
                    scale=lg.scale,
                    ridge=ridge,
                    gram_preserve=gpres,
                    null_weight=scfg.null_weight,
                    max_delta_norm=scfg.max_delta_norm,
                    out_device=lg.B.device,
                )
                lg.B.add_(dB_l.to(device=lg.B.device, dtype=lg.B.dtype))
                updated += 1

        # Step 3: Post-LoRA polish of BOTH entry_p.B_e & mixer_{p,i}.B_m on updated multi-pass dynamics
        if (scfg.align_entry or scfg.align_mixer) and teacher_trace is not None:
            cur0 = anchor_q
            p0_layers = []
            for l_idx in range(cfg.core_start, cfg.core_end):
                cur0, _, _ = quant_model.layers[l_idx].forward_step(
                    cur0,
                    layer_idx=l_idx,
                    visit_index=0,
                    total_passes=T,
                    adapter=adapter,
                    apply_lora=use_lora_p0,
                )
                p0_layers.append(cur0.detach())
            pass_exits_post = [cur0.detach()]
            prev_layer_post = p0_layers

            post_entry_obs: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
            post_mixer_obs: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {
                l_off: [] for l_off in range(cfg.num_core_layers)
            }
            for p in range(1, T):
                s_prev_post = pass_exits_post[-1]
                entry_mod = adapter.workspace_entry
                if scfg.align_entry and p in teacher_trace["entry_outs"]:
                    _, z_e_raw, af_e = entry_mod.compute_features(anchor_q, s_prev_post)
                    y_cur_e = entry_mod(anchor_q, s_prev_post, pass_idx=p, total_passes=T)
                    _, gm_eff = entry_mod.effective_gates(pass_idx=p, total_passes=T)
                    y_tgt_e = teacher_trace["entry_outs"][p].to(device=y_cur_e.device, dtype=y_cur_e.dtype)
                    post_entry_obs.append((s_prev_post, y_tgt_e, p))
                    z_e = _linearized_open_channel_features(entry_mod, z_e_raw, af_e, entry_mod.entry_b)
                    dB_e = cholesky_nullspace_ridge_solve(
                        Z=z_e,
                        R=y_tgt_e.float() - y_cur_e.float(),
                        scale=gm_eff,
                        ridge=ridge,
                        max_delta_norm=scfg.max_delta_norm,
                    )
                    if _apply_trust_region_delta(
                        entry_mod.entry_b,
                        dB_e,
                        lambda obs=post_entry_obs: sum(
                            float((yt.float() - entry_mod(anchor_q, sp, pass_idx=pp, total_passes=T).float()).pow(2).mean().item())
                            for sp, yt, pp in obs
                        ) / float(len(obs)),
                        is_nonlinear=(entry_mod.delta_rms_match or len(post_entry_obs) > 1),
                    ):
                        updated += 1
                cur = entry_mod(anchor_q, s_prev_post, pass_idx=p, total_passes=T)
                next_layers: List[torch.Tensor] = []
                for l_off, l_idx in enumerate(range(cfg.core_start, cfg.core_end)):
                    mixer_mod = adapter.mixers[l_off]
                    m_in = (
                        prev_layer_post[l_off]
                        if (cfg.mixer_source == "layer_prev" and prev_layer_post)
                        else s_prev_post
                    )
                    if scfg.align_mixer and (p, l_idx) in teacher_trace["mixer_outs"]:
                        z_m_raw = mixer_mod.compute_features(m_in)
                        y_cur_m = mixer_mod(cur, m_in, pass_idx=p, total_passes=T)
                        _, g_eff = mixer_mod.effective_gates(pass_idx=p, total_passes=T)
                        y_tgt_m = teacher_trace["mixer_outs"][(p, l_idx)].to(
                            device=y_cur_m.device, dtype=y_cur_m.dtype
                        )
                        cur_snap = cur
                        post_mixer_obs[l_off].append((cur_snap, m_in, y_tgt_m, p))
                        z_m = _linearized_open_channel_features(mixer_mod, z_m_raw, cur.float(), mixer_mod.mix_b)
                        dB_m = cholesky_nullspace_ridge_solve(
                            Z=z_m,
                            R=y_tgt_m.float() - y_cur_m.float(),
                            scale=g_eff,
                            ridge=ridge,
                            max_delta_norm=scfg.max_delta_norm,
                        )
                        pm_obs = post_mixer_obs[l_off]
                        if _apply_trust_region_delta(
                            mixer_mod.mix_b,
                            dB_m,
                            lambda obs=pm_obs, mm=mixer_mod: sum(
                                float((yt_s.float() - mm(c_s, m_s, pass_idx=pp, total_passes=T).float()).pow(2).mean().item())
                                for c_s, m_s, yt_s, pp in obs
                            ) / float(len(obs)),
                            is_nonlinear=(mixer_mod.delta_rms_match or len(pm_obs) > 1),
                        ):
                            updated += 1
                    cur = mixer_mod(cur, m_in, pass_idx=p, total_passes=T)
                    cur, _, _ = quant_model.layers[l_idx].forward_step(
                        cur,
                        layer_idx=l_idx,
                        visit_index=p,
                        total_passes=T,
                        adapter=adapter,
                        apply_lora=True,
                    )
                    next_layers.append(cur.detach())
                pass_exits_post.append(cur.detach())
                prev_layer_post = next_layers

        return updated

    @torch.no_grad()
    def _evaluate_split(
        self,
        quant_model: LoopedHybridTransformer,
        val_input_ids: torch.Tensor,
        ref_val_exits: Optional[Dict[int, List[torch.Tensor]]],
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        nlls: Dict[int, float] = {}
        metrics: Dict[int, Dict[str, Any]] = {}
        for T in self.config.eval_passes:
            if T > quant_model.config.max_passes:
                continue
            nll, trace = compute_causal_nll(
                quant_model,
                val_input_ids,
                num_passes=T,
                in_think_mode=self.config.in_think_mode,
            )
            nlls[T] = nll
            ref_ex = None if ref_val_exits is None else ref_val_exits.get(T)
            metrics[T] = compute_loop_dynamics_metrics(trace["pass_exits"], ref_pass_exits=ref_ex)
        return nlls, metrics

    @torch.no_grad()
    def align(
        self,
        quant_model: LoopedHybridTransformer,
        cal_input_ids: torch.Tensor,
        val_input_ids: torch.Tensor,
        ref_model: Optional[LoopedHybridTransformer] = None,
        override_teacher_trace: Optional[Dict[str, Any]] = None,
    ) -> FPSolveReport:
        """
        Run zero-backprop FP-Solve across `ridge_grid`, selecting the best ridge
        on held-out `val_input_ids` and strictly rejecting/rolling back if:
          - base weights changed by even 1 bit,
          - `T=1` output differs by > 0.0,
          - held-out calibration NLL degrades beyond `nll_degradation_tol`,
          - hidden-norm ratio exceeds `norm_blowup_cap`, or
          - alignment MSE / contraction fails to improve.
        """
        if quant_model.adapter is None:
            raise ValueError("quant_model must have an initialized LoopAdapterBundle.")

        base_sha_before = quant_model.base_weights_sha256()
        orig_adapter_state = _snapshot_adapter(quant_model.adapter)
        t1_logits_before = quant_model(val_input_ids, num_passes=1, in_think_mode=False).detach().clone()

        # Reference traces on calibration and held-out validation splits
        T_align = min(self.config.align_passes, quant_model.config.max_passes)
        teacher_cal_trace: Optional[Dict[str, Any]] = override_teacher_trace
        teacher_cal_by_T: Optional[Dict[int, Dict[str, Any]]] = None
        ref_val_exits: Optional[Dict[int, List[torch.Tensor]]] = None
        if ref_model is not None:
            if teacher_cal_trace is None:
                teacher_cal_by_T = {}
                for t_d in sorted(set(self.config.eval_passes) | {T_align}):
                    if 2 <= t_d <= ref_model.config.max_passes:
                        teacher_cal_by_T[t_d] = _capture_teacher_core_trace(ref_model, cal_input_ids, num_passes=t_d)
                teacher_cal_trace = teacher_cal_by_T.get(T_align)
            ref_val_exits = {}
            for T in self.config.eval_passes:
                if T <= ref_model.config.max_passes:
                    _, tr = ref_model(
                        val_input_ids,
                        num_passes=T,
                        in_think_mode=self.config.in_think_mode,
                        return_trace=True,
                    )
                    ref_val_exits[T] = [m.detach().clone() for m in tr["pass_exits"]]

        val_nll_before, val_metrics_before = self._evaluate_split(quant_model, val_input_ids, ref_val_exits)

        def _objective(nlls: Dict[int, float], mets: Dict[int, Dict[str, Any]]) -> float:
            if ref_val_exits is not None:
                vals = [
                    float(mets[t]["recurrent_alignment_mse"])
                    for t in mets
                    if mets[t].get("recurrent_alignment_mse") is not None
                ]
                return sum(vals) / max(len(vals), 1)
            # Teacherless mode: penalize norm drift and high contraction ratio + NLL
            penalties = [
                float(mets[t]["max_contraction_ratio"]) + abs(float(mets[t]["max_norm_ratio"]) - 1.0)
                for t in mets
            ]
            mean_nll = sum(nlls.values()) / max(len(nlls), 1)
            return mean_nll + 0.1 * (sum(penalties) / max(len(penalties), 1))

        base_obj = _objective(val_nll_before, val_metrics_before)

        best_obj = base_obj
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_ridge: Optional[float] = None
        best_nll: Optional[Dict[int, float]] = None
        best_metrics: Optional[Dict[int, Dict[str, Any]]] = None
        best_updated = 0
        last_reject_reason = "no_ridge_improved_objective"

        for ridge in self.config.ridge_grid:
            quant_model.adapter.load_tensor_dict(orig_adapter_state, strict=True)
            n_upd = self._solve_single_ridge(
                quant_model=quant_model,
                cal_input_ids=cal_input_ids,
                ridge=float(ridge),
                teacher_trace=teacher_cal_trace,
                teacher_traces_by_T=teacher_cal_by_T,
            )

            # Strict Gate 1: Base weights frozen bit-for-bit
            if quant_model.base_weights_sha256() != base_sha_before:
                last_reject_reason = "base_weights_mutated"
                continue

            # Strict Gate 2: T=1 exact bit-identity
            t1_after = quant_model(val_input_ids, num_passes=1, in_think_mode=False)
            t1_err = float((t1_after - t1_logits_before).abs().max().item())
            if t1_err != 0.0:
                last_reject_reason = f"t1_identity_violated ({t1_err:.3e})"
                continue

            val_nll_cand, val_metrics_cand = self._evaluate_split(quant_model, val_input_ids, ref_val_exits)

            # Strict Gate 3: Finite & zero held-out calibration NLL degradation
            nll_ok = True
            for t, n_after in val_nll_cand.items():
                if not math.isfinite(n_after) or n_after > val_nll_before[t] + self.config.nll_degradation_tol:
                    nll_ok = False
                    last_reject_reason = (
                        f"heldout_nll_degraded_T{t} ({val_nll_before[t]:.5f} -> {n_after:.5f})"
                    )
                    break
            if not nll_ok:
                continue

            # Strict Gate 4: Zero hidden-norm blowup
            norm_ok = True
            for t, m_after in val_metrics_cand.items():
                if float(m_after["max_norm_ratio"]) > self.config.norm_blowup_cap:
                    norm_ok = False
                    last_reject_reason = f"hidden_norm_blowup_T{t} ({m_after['max_norm_ratio']:.3f})"
                    break
            if not norm_ok:
                continue

            cand_obj = _objective(val_nll_cand, val_metrics_cand)
            if cand_obj < best_obj:
                best_obj = cand_obj
                best_state = _snapshot_adapter(quant_model.adapter)
                best_ridge = float(ridge)
                best_nll = val_nll_cand
                best_metrics = val_metrics_cand
                best_updated = n_upd

        if best_state is None:
            quant_model.adapter.load_tensor_dict(orig_adapter_state, strict=True)
            t1_final = quant_model(val_input_ids, num_passes=1, in_think_mode=False)
            return FPSolveReport(
                accepted=False,
                reason=f"rejected_and_rolled_back: {last_reject_reason}",
                selected_ridge=None,
                t1_max_abs_err=float((t1_final - t1_logits_before).abs().max().item()),
                base_weights_unchanged=(quant_model.base_weights_sha256() == base_sha_before),
                val_nll_before=val_nll_before,
                val_nll_after=val_nll_before,
                val_metrics_before=val_metrics_before,
                val_metrics_after=val_metrics_before,
                updated_tensors=0,
            )

        quant_model.adapter.load_tensor_dict(best_state, strict=True)
        t1_final = quant_model(val_input_ids, num_passes=1, in_think_mode=False)
        return FPSolveReport(
            accepted=True,
            reason="accepted",
            selected_ridge=best_ridge,
            t1_max_abs_err=float((t1_final - t1_logits_before).abs().max().item()),
            base_weights_unchanged=(quant_model.base_weights_sha256() == base_sha_before),
            val_nll_before=val_nll_before,
            val_nll_after=best_nll or val_nll_before,
            val_metrics_before=val_metrics_before,
            val_metrics_after=best_metrics or val_metrics_before,
            updated_tensors=best_updated,
        )


# =============================================================================
# 4. Adapter-Only SelfWrite / GSPO Generational Trainer
# =============================================================================

def compute_gspo_rewards_and_advantages(
    base_rewards: Sequence[float],
    num_passes: Sequence[int],
    t1_solved: Optional[Sequence[bool]] = None,
    deeper_pass_bonus: float = 0.35,
    solve_threshold: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply deeper-pass solve bonus (`+0.35` default) and group-normalize advantages.

    If `t1_solved` is given, the deeper-pass solve bonus is granted whenever a
    trajectory solves the task (`base_reward >= solve_threshold`) at `T >= 2`
    on a prompt where `T=1` failed. If `t1_solved` is omitted, any solved `T >= 2`
    trajectory receives the bonus.
    """
    n = len(base_rewards)
    if n == 0 or len(num_passes) != n:
        raise ValueError("base_rewards and num_passes must be non-empty and equal length.")
    if t1_solved is not None and len(t1_solved) != n:
        raise ValueError("t1_solved length must match base_rewards.")

    shaped = []
    for i in range(n):
        r = float(base_rewards[i])
        solved = r >= solve_threshold
        deeper = int(num_passes[i]) >= 2
        eligible_bonus = solved and deeper and (True if t1_solved is None else (not bool(t1_solved[i])))
        shaped.append(r + (float(deeper_pass_bonus) if eligible_bonus else 0.0))

    r_t = torch.tensor(shaped, dtype=torch.float32)
    mean = r_t.mean()
    std = r_t.std(unbiased=False)
    if float(std.item()) < eps:
        adv = torch.zeros_like(r_t)
    else:
        adv = (r_t - mean) / (std + eps)
    return r_t, adv


def compute_gspo_sequence_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_coef: float = 0.01,
    logp_ref: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Sequence-level asymmetric-clipped GSPO objective (`0.20 / 0.28` clip band):
      s_i = exp( mean_{t in resp} (log pi_new(y_{i,t}) - log pi_old(y_{i,t})) )
      L_policy = -mean_i min(s_i * A_i, clip(s_i, 1 - eps_low, 1 + eps_high) * A_i)
    """
    if logp_new.shape != logp_old.shape or logp_new.shape != response_mask.shape:
        raise ValueError(
            f"Shape mismatch in compute_gspo_sequence_loss: "
            f"logp_new={tuple(logp_new.shape)}, logp_old={tuple(logp_old.shape)}, "
            f"response_mask={tuple(response_mask.shape)}"
        )
    if logp_ref is not None and logp_ref.shape != logp_new.shape:
        raise ValueError(f"logp_ref shape {tuple(logp_ref.shape)} != logp_new shape {tuple(logp_new.shape)}")

    mask = response_mask.float()
    raw_lens = mask.sum(dim=-1)
    valid = raw_lens > 0.0
    valid_f = valid.float()
    n_valid = valid_f.sum()

    seq_lens = raw_lens.clamp(min=1.0)
    log_ratio_seq = (((logp_new.float() - logp_old.float()) * mask).sum(dim=-1) / seq_lens).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio_seq)
    clipped = torch.clamp(ratio, 1.0 - float(eps_low), 1.0 + float(eps_high))

    adv = advantages.float().to(device=ratio.device)
    surr1 = ratio * adv
    surr2 = clipped * adv
    per_seq_obj = torch.minimum(surr1, surr2) * valid_f
    if float(n_valid.item()) == 0.0:
        policy_loss = (logp_new.float() * 0.0).sum()
        kl_loss = torch.zeros((), dtype=torch.float32, device=ratio.device)
        mean_ratio, clip_lo, clip_hi = 1.0, 0.0, 0.0
    else:
        policy_loss = -per_seq_obj.sum() / n_valid
        kl_loss = torch.zeros((), dtype=torch.float32, device=ratio.device)
        if logp_ref is not None and kl_coef > 0.0:
            log_r_ref = (logp_ref.float() - logp_new.float()).clamp(-10.0, 10.0)
            kl_tok = torch.exp(log_r_ref) - log_r_ref - 1.0
            per_seq_kl = ((kl_tok * mask).sum(dim=-1) / seq_lens) * valid_f
            kl_loss = per_seq_kl.sum() / n_valid
        valid_ratio = ratio.detach()[valid]
        mean_ratio = float(valid_ratio.mean().item())
        clip_lo = float((valid_ratio < (1.0 - eps_low)).float().mean().item())
        clip_hi = float((valid_ratio > (1.0 + eps_high)).float().mean().item())

    total_loss = policy_loss + float(kl_coef) * kl_loss
    diag = {
        "total_loss": float(total_loss.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "mean_ratio": mean_ratio,
        "clip_frac_low": clip_lo,
        "clip_frac_high": clip_hi,
        "valid_sequences": int(n_valid.item()),
    }
    return total_loss, diag


@dataclass
class GSPORolloutBatch:
    """Group of rollouts for a single GSPO policy update (uniform or mixed depth T)."""

    input_ids: torch.Tensor                  # [G, L]
    response_mask: torch.Tensor              # [G, L-1] float/bool mask over predicted tokens
    base_rewards: List[float]                # length G
    num_passes: Union[int, Sequence[int]]    # Uniform int T or per-trajectory depths [G]
    in_think_mode: bool = True
    t1_solved: Optional[List[bool]] = None

    def resolved_num_passes(self) -> List[int]:
        G = int(self.input_ids.shape[0])
        if isinstance(self.num_passes, int):
            return [int(self.num_passes)] * G
        out = [int(x) for x in self.num_passes]
        if len(out) != G:
            raise ValueError(f"num_passes length {len(out)} != batch size {G}")
        return out


@dataclass
class AdapterGSPOConfig:
    """Configuration for Adapter-Only SelfWrite/GSPO generational training."""

    eps_low: float = 0.20
    eps_high: float = 0.28
    deeper_pass_bonus: float = 0.35
    solve_threshold: float = 0.5
    kl_coef: float = 0.01
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    inner_steps: int = 2
    required_holdout_depths: Tuple[int, ...] = (2, 3, 4)
    min_mean_holdout_gain: float = 1e-6
    max_per_depth_regression: float = 0.0  # Strictly Pareto non-regressive across T=2/3/4


@dataclass
class GenerationRecord:
    candidate_index: int
    accepted: bool
    generation_after: int
    reason: str
    holdout_scores: Dict[int, float]
    mean_holdout_score: float
    train_loss: float
    base_weights_intact: bool
    t1_max_abs_err: float


def _sequence_token_logprobs(
    model: LoopedHybridTransformer,
    input_ids: torch.Tensor,
    num_passes: Union[int, Sequence[int]],
    in_think_mode: bool,
) -> torch.Tensor:
    if isinstance(num_passes, int):
        logits = model(input_ids=input_ids, num_passes=num_passes, in_think_mode=in_think_mode)
        log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        targets = input_ids[:, 1:].long().unsqueeze(-1)
        return log_probs.gather(dim=-1, index=targets).squeeze(-1)
    depths = [int(x) for x in num_passes]
    if len(set(depths)) == 1:
        return _sequence_token_logprobs(model, input_ids, depths[0], in_think_mode)
    out_rows: Dict[int, torch.Tensor] = {}
    groups: Dict[int, List[int]] = {}
    for idx, d in enumerate(depths):
        groups.setdefault(d, []).append(idx)
    for d, idxs in groups.items():
        sub_lp = _sequence_token_logprobs(model, input_ids[idxs], d, in_think_mode)
        for pos, orig_i in enumerate(idxs):
            out_rows[orig_i] = sub_lp[pos]
    return torch.stack([out_rows[i] for i in range(len(depths))], dim=0)


class AdapterGSPORunner:
    """
    Adapter-Only `SelfWrite / GSPO` generational trainer.

    Strict engineering invariants:
      - 100% of base model weights are frozen (`requires_grad=False`) and verified
        via SHA-256 on every generation.
      - ONLY the FP32 `LoopAdapterBundle` parameters are updated.
      - Every candidate generation is gated by an immutable hidden-holdout
        evaluator across `T in {2, 3, 4}`; regressions are automatically rolled
        back bit-identically without advancing the generation counter.
    """

    def __init__(
        self,
        model: LoopedHybridTransformer,
        holdout_evaluator: Callable[[LoopedHybridTransformer], Dict[int, float]],
        config: Optional[AdapterGSPOConfig] = None,
        t1_canary_ids: Optional[torch.Tensor] = None,
    ) -> None:
        if model.adapter is None:
            raise ValueError("Model must contain an initialized LoopAdapterBundle.")
        self.model = model
        self.holdout_evaluator = holdout_evaluator
        self.config = config or AdapterGSPOConfig()
        self.t1_canary_ids = t1_canary_ids

        # Freeze 100% of base weights; unfreeze ONLY adapter weights
        for p in self.model.base_parameters():
            p.requires_grad_(False)
        for p in self.model.adapter.parameters():
            p.requires_grad_(True)

        self.frozen_base_sha256: str = self.model.base_weights_sha256()
        self._t1_ref_logits: Optional[torch.Tensor] = None
        if self.t1_canary_ids is not None:
            with torch.no_grad():
                self._t1_ref_logits = self.model(
                    self.t1_canary_ids, num_passes=1, in_think_mode=False
                ).detach().clone()

        # Reference (anchor) adapter snapshot for KL regularization & initial best checkpoint
        self.ref_adapter_state: Dict[str, torch.Tensor] = _snapshot_adapter(self.model.adapter)
        self.best_adapter_state: Dict[str, torch.Tensor] = _snapshot_adapter(self.model.adapter)
        self.generation: int = 0
        self.candidate_count: int = 0
        self.best_holdout_scores: Dict[int, float] = self._eval_holdout_strict()
        self.best_mean_score: float = self._mean_required(self.best_holdout_scores)
        self.history: List[GenerationRecord] = []

    def _eval_holdout_strict(self) -> Dict[int, float]:
        with torch.no_grad():
            scores = dict(self.holdout_evaluator(self.model))
        for d in self.config.required_holdout_depths:
            if d not in scores:
                raise KeyError(f"holdout_evaluator missing required depth T={d}; got {sorted(scores.keys())}")
            if not math.isfinite(float(scores[d])):
                raise ValueError(f"Non-finite holdout score for T={d}: {scores[d]}")
        return {int(k): float(v) for k, v in scores.items()}

    def _mean_required(self, scores: Mapping[int, float]) -> float:
        ds = self.config.required_holdout_depths
        return float(sum(scores[d] for d in ds) / float(len(ds)))

    def rollback_to_best(self) -> None:
        assert self.model.adapter is not None
        self.model.adapter.load_tensor_dict(self.best_adapter_state, strict=True)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def run_generation(
        self,
        rollout_batches: Sequence[GSPORolloutBatch],
        custom_step_hook: Optional[Callable[[LoopedHybridTransformer], None]] = None,
    ) -> GenerationRecord:
        """
        Execute one candidate GSPO generation and apply strict hidden-holdout gating.

        If the candidate fails to strictly beat the current best holdout score or
        regresses on ANY required depth `T in {2, 3, 4}`, adapter weights are
        automatically rolled back to `best_adapter_state`.
        """
        assert self.model.adapter is not None
        self.candidate_count += 1
        pre_state = _snapshot_adapter(self.model.adapter)

        # Ensure base weights remain strictly frozen before stepping
        for p in self.model.base_parameters():
            p.requires_grad_(False)
        for p in self.model.adapter.parameters():
            p.requires_grad_(True)

        # Cache old-policy and reference-policy logprobs under no_grad
        cached_old: List[torch.Tensor] = []
        cached_ref: List[Optional[torch.Tensor]] = []
        cached_adv: List[torch.Tensor] = []
        with torch.no_grad():
            for batch in rollout_batches:
                lp_old = _sequence_token_logprobs(
                    self.model, batch.input_ids, batch.num_passes, batch.in_think_mode
                ).detach()
                cached_old.append(lp_old)
                _, adv = compute_gspo_rewards_and_advantages(
                    base_rewards=batch.base_rewards,
                    num_passes=batch.resolved_num_passes(),
                    t1_solved=batch.t1_solved,
                    deeper_pass_bonus=self.config.deeper_pass_bonus,
                    solve_threshold=self.config.solve_threshold,
                )
                cached_adv.append(adv)

            if self.config.kl_coef > 0.0:
                self.model.adapter.load_tensor_dict(self.ref_adapter_state, strict=True)
                for batch in rollout_batches:
                    lp_ref = _sequence_token_logprobs(
                        self.model, batch.input_ids, batch.num_passes, batch.in_think_mode
                    ).detach()
                    cached_ref.append(lp_ref)
                self.model.adapter.load_tensor_dict(pre_state, strict=True)
            else:
                cached_ref = [None] * len(rollout_batches)

        optimizer = torch.optim.AdamW(
            list(self.model.adapter.parameters()),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

        last_loss = 0.0
        for _ in range(self.config.inner_steps):
            optimizer.zero_grad(set_to_none=True)
            step_losses = []
            for b_idx, batch in enumerate(rollout_batches):
                lp_new = _sequence_token_logprobs(
                    self.model, batch.input_ids, batch.num_passes, batch.in_think_mode
                )
                loss, _ = compute_gspo_sequence_loss(
                    logp_new=lp_new,
                    logp_old=cached_old[b_idx],
                    response_mask=batch.response_mask,
                    advantages=cached_adv[b_idx],
                    eps_low=self.config.eps_low,
                    eps_high=self.config.eps_high,
                    kl_coef=self.config.kl_coef,
                    logp_ref=cached_ref[b_idx],
                )
                step_losses.append(loss)
            if step_losses:
                mean_loss = torch.stack(step_losses).mean()
                mean_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.adapter.parameters()), max_norm=self.config.grad_clip_norm
                )
                optimizer.step()
                last_loss = float(mean_loss.detach().item())

        if custom_step_hook is not None:
            custom_step_hook(self.model)

        # Hard Integrity Checks: frozen base weights & T=1 exactness
        base_intact = self.model.base_weights_sha256() == self.frozen_base_sha256
        t1_err = 0.0
        if self.t1_canary_ids is not None and self._t1_ref_logits is not None:
            with torch.no_grad():
                t1_now = self.model(self.t1_canary_ids, num_passes=1, in_think_mode=False)
                t1_err = float((t1_now - self._t1_ref_logits).abs().max().item())

        cand_scores = self._eval_holdout_strict()
        cand_mean = self._mean_required(cand_scores)

        accepted = True
        reason = "accepted"
        if not base_intact:
            accepted = False
            reason = "rejected_base_weights_mutated"
        elif t1_err != 0.0:
            accepted = False
            reason = f"rejected_t1_drift ({t1_err:.3e})"
        elif cand_mean <= self.best_mean_score + self.config.min_mean_holdout_gain:
            accepted = False
            reason = (
                f"rejected_no_mean_holdout_gain ({cand_mean:.6f} <= "
                f"{self.best_mean_score + self.config.min_mean_holdout_gain:.6f})"
            )
        else:
            for d in self.config.required_holdout_depths:
                if cand_scores[d] < self.best_holdout_scores[d] - self.config.max_per_depth_regression:
                    accepted = False
                    reason = (
                        f"rejected_depth_T{d}_regression ({cand_scores[d]:.6f} < "
                        f"{self.best_holdout_scores[d]:.6f})"
                    )
                    break

        if accepted:
            self.generation += 1
            self.best_adapter_state = _snapshot_adapter(self.model.adapter)
            self.best_holdout_scores = cand_scores
            self.best_mean_score = cand_mean
        else:
            self.rollback_to_best()

        rec = GenerationRecord(
            candidate_index=self.candidate_count,
            accepted=accepted,
            generation_after=self.generation,
            reason=reason,
            holdout_scores=cand_scores,
            mean_holdout_score=cand_mean,
            train_loss=last_loss,
            base_weights_intact=base_intact,
            t1_max_abs_err=t1_err,
        )
        self.history.append(rec)
        return rec
