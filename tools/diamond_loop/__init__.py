# SPDX-License-Identifier: MIT
"""Project Diamond-Loop Python tooling for voltasm.

Provides:
- ``loop_adapter_vfp6``: Real weight loader and ``.dloop`` v3 FP16 exporter.
- ``fp_solve_vfp6``: Zero-backprop quantization alignment and adapter-only GSPO trainer.
- ``sass_evo_sm70``: SM70 schedule DAG verifier and evolutionary search framework.
- ``tree_verifier``: Parallel process-isolated CPU sandbox verifier for Python/math tasks.
- ``tree_search_verifier``: Verifier-pruned tree search and playbook curation.
- ``ace_gepa_runner``: In-RAM ACE/GEPA playbook runner for live ``voltasm --serve``.
- ``opsd_gspo_colab``: Standalone MIT OPSD+GSPO adapter-only training recipe.
"""

__all__ = [
    "ace_gepa_runner",
    "fp_solve_vfp6",
    "loop_adapter_vfp6",
    "opsd_gspo_colab",
    "sass_evo_sm70",
    "tree_search_verifier",
    "tree_verifier",
]
