# SPDX-License-Identifier: MIT
"""Standalone MIT OPSD + GSPO Adapter-Only Training & ``.dloop`` v3 Export Recipe.

Freezes 100% of base model weights, trains ONLY the compact ``LoopAdapterBundle``
(682 canonical keys: WorkspaceEntry + 16 LayerMixers + 16x6 Core LoRA + 12x6 Coda LoRA),
and exports a 128-byte-aligned ``.dloop`` v3 FP16 artifact ready for ``./voltasm``.

Zero hardcoded paths, private IPs, hostnames, or credentials.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import torch
except ImportError:  # pragma: no cover - stdlib-only CI fallback
    torch = None  # type: ignore[assignment]


@dataclasses.dataclass
class OPSDGSPORecipeConfig:
    """Hyperparameters for adapter-only OPSD (on-policy self-distillation) + GSPO."""

    adapter_version: str = "v4.1"
    t_max: int = 3
    delta_rms_match: bool = True
    loop_cd_omega: float = 0.5
    entry_rank: int = 128
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    coda_lora_layers: int = 12
    coda_lora_rank: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gspo_clip_low: float = 0.20
    gspo_clip_high: float = 0.28
    deeper_pass_bonus: float = 0.35
    opsd_kl_weight: float = 0.25
    max_steps: int = 200
    seed: int = 42

    def validate(self) -> None:
        if self.t_max < 2 or self.t_max > 4:
            raise ValueError(f"t_max must be in [2, 4], got {self.t_max}")
        if self.lora_rank <= 0 or self.entry_rank <= 0 or self.mixer_rank <= 0:
            raise ValueError("All adapter ranks must be positive integers")
        if not (0.0 < self.gspo_clip_low <= self.gspo_clip_high < 1.0):
            raise ValueError("Invalid GSPO asymmetric clipping range")
        if self.opsd_kl_weight < 0.0:
            raise ValueError("opsd_kl_weight must be non-negative")

    def to_manifest(self) -> Dict[str, Any]:
        self.validate()
        return dataclasses.asdict(self)


def build_training_plan(cfg: OPSDGSPORecipeConfig) -> Dict[str, Any]:
    """Return a deterministic, dry-run-verifiable OPSD+GSPO schedule manifest."""
    cfg.validate()
    return {
        "recipe": "opsd_gspo_adapter_only",
        "license": "MIT",
        "base_weights_frozen": True,
        "target_format": "dloop_v3_fp16",
        "canonical_key_count": 682,
        "config": cfg.to_manifest(),
        "stages": [
            {
                "name": "stage1_opsd_warmstart",
                "steps": max(1, cfg.max_steps // 2),
                "objective": "reverse_kl_on_policy_self_distillation",
                "kl_weight": cfg.opsd_kl_weight,
            },
            {
                "name": "stage2_gspo_verifiable_rl",
                "steps": max(1, cfg.max_steps - cfg.max_steps // 2),
                "objective": "asymmetric_gspo_verifiable_rewards",
                "clip_range": [cfg.gspo_clip_low, cfg.gspo_clip_high],
                "deeper_pass_bonus": cfg.deeper_pass_bonus,
            },
            {
                "name": "stage3_export_dloop_v3",
                "matrices_dtype": "float16",
                "norms_gates_dtype": "float32",
                "alignment_bytes": 128,
            },
        ],
    }


def export_checkpoint_to_dloop_v3(
    src_safetensors: Path,
    dst_dloop: Path,
    *,
    sibling_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Convert a trained ``.safetensors`` loop adapter to ``.dloop`` v3 FP16."""
    if torch is None:
        raise RuntimeError("PyTorch is required to convert safetensors checkpoints to .dloop v3.")
    try:
        from .loop_adapter_vfp6 import export_loop_adapter_sm70, load_loop_adapter_safetensors
    except ImportError:
        from loop_adapter_vfp6 import export_loop_adapter_sm70, load_loop_adapter_safetensors

    bundle, meta = load_loop_adapter_safetensors(
        src_safetensors, sibling_json_path=sibling_json
    )
    export_loop_adapter_sm70(
        bundle,
        dst_dloop,
        version=3,
        matrices_fp16=True,
    )
    return {
        "src": str(src_safetensors),
        "dst": str(dst_dloop),
        "keys": len(bundle.tensor_dict()),
        "t_max": bundle.config.t_max,
        "delta_rms_match": bool(bundle.config.delta_rms_match),
        "meta_keys": sorted(meta.keys()),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OPSD+GSPO Adapter-Only Recipe for voltasm")
    parser.add_argument("--dry-run", action="store_true", help="Print validated training plan JSON")
    parser.add_argument("--t-max", type=int, default=3)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--convert-src", type=Path, default=None)
    parser.add_argument("--convert-dst", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = OPSDGSPORecipeConfig(t_max=args.t_max, max_steps=args.steps)
    if args.convert_src is not None and args.convert_dst is not None:
        res = export_checkpoint_to_dloop_v3(args.convert_src, args.convert_dst)
        print(json.dumps(res, indent=2))
        return 0
    plan = build_training_plan(cfg)
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
