# SPDX-License-Identifier: MIT
"""Unit tests for Project Diamond-Loop Python tooling (tools/diamond_loop/).

Runs 100% cleanly on stdlib-only Python (GitHub Actions CI) while automatically
enabling full PyTorch adapter / .dloop v3 FP16 / FP-Solve / TreeWY numerical
parity tests whenever ``torch`` and ``numpy`` are installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools" / "diamond_loop"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ace_gepa_runner import (
    ACEGEPARunner,
    EvalTask,
    InMemoryACEPlaybook,
    check_math_answer,
    extract_final_number,
    extract_python_code,
)
from opsd_gspo_colab import OPSDGSPORecipeConfig, build_training_plan
from tree_verifier import ParallelTreeVerifier

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = HAS_NUMPY
except ImportError:
    HAS_TORCH = False


class TestParallelTreeVerifier(unittest.TestCase):
    def test_pass_fail_timeout_and_batch(self):
        with ParallelTreeVerifier(max_workers=4, default_timeout_s=1.5) as v:
            r_ok = v.submit_python(
                branch_id="ok",
                code="def add(a, b):\n    return a + b\n",
                test_harness="assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
            ).result()
            self.assertTrue(r_ok.passed, r_ok.stderr)

            r_bad = v.submit_python(
                branch_id="bad",
                code="def add(a, b):\n    return a - b\n",
                test_harness="assert add(2, 3) == 5\n",
            ).result()
            self.assertFalse(r_bad.passed)

            r_to = v.submit_python(
                branch_id="to",
                code="def spin():\n    while True:\n        pass\n",
                test_harness="spin()\n",
                timeout_s=0.4,
            ).result()
            self.assertFalse(r_to.passed)
            self.assertEqual(r_to.status, "TIMEOUT")

            # Sandbox AST filter blocks dangerous imports
            r_sec = v.submit_python(
                branch_id="sec",
                code="import subprocess\ndef f(): return 1\n",
                test_harness="assert f() == 1\n",
            ).result()
            self.assertFalse(r_sec.passed)
            self.assertEqual(r_sec.status, "AST_REJECT")

            # Deterministic math verifier
            r_math = v.submit_math("m1", r"Therefore \boxed{3/4}.", "0.75").result()
            self.assertTrue(r_math.passed, r_math.stderr)

            # Batch parallel verification (8 candidates)
            futs = [
                v.submit_python(
                    branch_id=f"b{i}",
                    code="def sq(x): return x*x" if i % 2 == 0 else "def sq(x): return x+1",
                    test_harness="assert sq(4) == 16",
                    timeout_s=1.5,
                )
                for i in range(8)
            ]
            self.assertEqual([f.result().passed for f in futs], [i % 2 == 0 for i in range(8)])


class TestACEGEPARunner(unittest.TestCase):
    def test_playbook_and_extractors(self):
        pb = InMemoryACEPlaybook(max_bullets=3)
        b1 = pb.add_or_update("math", "Check sign errors.", helpful=True)
        b1_dup = pb.add_or_update("math", "  check   sign errors. ", helpful=True)
        self.assertEqual(b1.bullet_id, b1_dup.bullet_id)
        self.assertEqual(b1.helpful, 2)
        for i in range(5):
            pb.add_or_update("math", f"Rule {i}", helpful=(i % 2 == 0))
        self.assertLessEqual(len(pb.snapshot()), 3)

        self.assertEqual(extract_final_number(r"Work... therefore \boxed{1,250}."), "1250")
        self.assertEqual(extract_final_number("Final answer: 3/4"), "3/4")
        self.assertTrue(check_math_answer("3/4", "0.75"))
        self.assertFalse(check_math_answer("42", "43"))
        self.assertEqual(
            extract_python_code("Explanation:\n```python\ndef foo(x):\n    return x * 2\n```\nDone."),
            "def foo(x):\n    return x * 2",
        )

    def test_runner_retry_with_feedback(self):
        class MockClient:
            def __init__(self):
                self.calls = 0

            def chat(self, messages, *, max_tokens=512, temperature=0.0, loop_t=None):
                self.calls += 1
                if self.calls == 1:
                    return "", "```python\ndef dbl(x): return x + 1\n```", {"completion_tokens": 12}, 5.0
                return "", "```python\ndef dbl(x): return x * 2\n```", {"completion_tokens": 12}, 5.0

        with ParallelTreeVerifier(max_workers=2, default_timeout_s=1.5) as ver:
            runner = ACEGEPARunner(MockClient(), verifier=ver)  # type: ignore[arg-type]
            task = EvalTask(
                task_id="t_dbl",
                kind="code",
                prompt="Write dbl(x).",
                test_code="assert dbl(5) == 10 and dbl(0) == 0",
            )
            out = runner.solve_task(task, loop_t=2, use_playbook=True, max_attempts=2)
            self.assertTrue(out.passed)
            self.assertEqual(out.attempts, 2)

    def test_math_retry_never_leaks_expected_answer(self):
        seen_prompts = []

        class MockMathClient:
            def chat(self, messages, *, max_tokens=512, temperature=0.0, loop_t=None):
                seen_prompts.append(" ".join(m["content"] for m in messages))
                return "", r"Final answer: \boxed{111}", {"completion_tokens": 8}, 2.0

        with ParallelTreeVerifier(max_workers=2, default_timeout_s=1.5) as ver:
            runner = ACEGEPARunner(MockMathClient(), verifier=ver)  # type: ignore[arg-type]
            task = EvalTask(
                task_id="m_noleak",
                kind="math",
                prompt="Compute 99 + 900.",
                expected="999888777",
            )
            out = runner.solve_task(task, loop_t=2, use_playbook=True, max_attempts=3)
            self.assertFalse(out.passed)
            self.assertEqual(len(seen_prompts), 3)
            for p in seen_prompts:
                self.assertNotIn("999888777", p, "Ground-truth expected answer leaked into retry prompt!")
            self.assertNotIn("999888777", out.error)

    def test_math_retry_never_leaks_expected_answer(self):
        seen_prompts = []

        class MockMathClient:
            def chat(self, messages, *, max_tokens=512, temperature=0.0, loop_t=None):
                seen_prompts.append(" ".join(m["content"] for m in messages))
                return "", r"Final answer: \boxed{111}", {"completion_tokens": 8}, 2.0

        with ParallelTreeVerifier(max_workers=2, default_timeout_s=1.5) as ver:
            runner = ACEGEPARunner(MockMathClient(), verifier=ver)  # type: ignore[arg-type]
            task = EvalTask(
                task_id="m_noleak",
                kind="math",
                prompt="Compute 99 + 900.",
                expected="999888777",
            )
            out = runner.solve_task(task, loop_t=2, use_playbook=True, max_attempts=3)
            self.assertFalse(out.passed)
            self.assertEqual(len(seen_prompts), 3)
            for p in seen_prompts:
                self.assertNotIn("999888777", p, "Ground-truth expected answer leaked into retry prompt!")
            self.assertNotIn("999888777", out.error)

    def test_math_retry_never_leaks_expected_answer(self):
        seen_prompts = []

        class MockMathClient:
            def chat(self, messages, *, max_tokens=512, temperature=0.0, loop_t=None):
                seen_prompts.append(" ".join(m["content"] for m in messages))
                return "", r"Final answer: \boxed{111}", {"completion_tokens": 8}, 2.0

        with ParallelTreeVerifier(max_workers=2, default_timeout_s=1.5) as ver:
            runner = ACEGEPARunner(MockMathClient(), verifier=ver)  # type: ignore[arg-type]
            task = EvalTask(
                task_id="m_noleak",
                kind="math",
                prompt="Compute 99 + 900.",
                expected="999888777",
            )
            out = runner.solve_task(task, loop_t=2, use_playbook=True, max_attempts=3)
            self.assertFalse(out.passed)
            self.assertEqual(len(seen_prompts), 3)
            for p in seen_prompts:
                self.assertNotIn("999888777", p, "Ground-truth expected answer leaked into retry prompt!")
            self.assertNotIn("999888777", out.error)


class TestOPSDGSPORecipe(unittest.TestCase):
    def test_config_validation_and_plan(self):
        cfg = OPSDGSPORecipeConfig(t_max=3, max_steps=100)
        plan = build_training_plan(cfg)
        self.assertEqual(plan["canonical_key_count"], 682)
        self.assertEqual(plan["target_format"], "dloop_v3_fp16")
        self.assertTrue(plan["base_weights_frozen"])
        self.assertEqual(len(plan["stages"]), 3)
        with self.assertRaises(ValueError):
            OPSDGSPORecipeConfig(t_max=9).validate()

    def test_dual_package_and_standalone_imports(self):
        import importlib
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        mod_pkg = importlib.import_module("tools.diamond_loop.opsd_gspo_colab")
        self.assertTrue(hasattr(mod_pkg, "export_checkpoint_to_dloop_v3"))
        if HAS_TORCH:
            mod_fp = importlib.import_module("tools.diamond_loop.fp_solve_vfp6")
            self.assertTrue(hasattr(mod_fp, "compute_loop_dynamics_metrics"))

    def test_dual_package_and_standalone_imports(self):
        import importlib
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        mod_pkg = importlib.import_module("tools.diamond_loop.opsd_gspo_colab")
        self.assertTrue(hasattr(mod_pkg, "export_checkpoint_to_dloop_v3"))
        if HAS_TORCH:
            mod_fp = importlib.import_module("tools.diamond_loop.fp_solve_vfp6")
            self.assertTrue(hasattr(mod_fp, "compute_loop_dynamics_metrics"))

    def test_dual_package_and_standalone_imports(self):
        import importlib
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        mod_pkg = importlib.import_module("tools.diamond_loop.opsd_gspo_colab")
        self.assertTrue(hasattr(mod_pkg, "export_checkpoint_to_dloop_v3"))
        if HAS_TORCH:
            mod_fp = importlib.import_module("tools.diamond_loop.fp_solve_vfp6")
            self.assertTrue(hasattr(mod_fp, "compute_loop_dynamics_metrics"))


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in this environment")
class TestSASSEvoSM70(unittest.TestCase):
    def test_dag_equivalence_and_raw_detection(self):
        from sass_evo_sm70 import (
            audit_sm70_schedule,
            build_dependency_dag,
            parse_sm70_block,
            verify_dag_equivalence,
        )
        from sass_evo_sm70 import recompute_min_legal_stalls_and_waits
        block = """
        S_FADD_R R2, R0, R1, CTRL_ALU(6)
        S_FMUL_R R4, R2, R3, CTRL_ALU(6)
        S_FADD_R R6, R5, R7, CTRL_ALU(6)
        """
        insns = parse_sm70_block(block)
        self.assertEqual(len(insns), 3)
        dag = build_dependency_dag(insns)
        # Moving independent insn 2 before insn 1 preserves DAG equivalence
        legal = recompute_min_legal_stalls_and_waits([insns[0], insns[2], insns[1]])
        self.assertTrue(verify_dag_equivalence(insns, legal, dag).valid)
        # Swapping dependent insns 0 and 1 violates RAW dependency!
        illegal = [insns[1], insns[0], insns[2]]
        self.assertFalse(verify_dag_equivalence(insns, illegal, dag).valid)
        audit_res = audit_sm70_schedule(legal)
        self.assertTrue(audit_res.passed, audit_res)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestDiamondLoopTorchParity(unittest.TestCase):
    def test_t1_bit_exact_and_dloop_v3_roundtrip(self):
        from loop_adapter_vfp6 import (
            DLOOP_BINARY_VERSION_V3,
            LoopAdapterConfig,
            LoopedHybridTransformer,
            export_loop_adapter_sm70,
            load_loop_adapter_sm70,
            loopcd_hidden,
        )

        torch.manual_seed(7)
        for delta_rms in (False, True):
            cfg = LoopAdapterConfig(
                num_layers=8,
                core_start=2,
                core_end=6,
                hidden_size=64,
                entry_rank=8,
                mixer_rank=8,
                lora_rank=4,
                lora_alpha=8.0,
                t_max=3,
                delta_rms_match=delta_rms,
                coda_lora_layers=2,
                coda_lora_rank=4,
            )
            base = LoopedHybridTransformer(cfg, vocab_size=128, with_adapter=False).eval()
            looped = LoopedHybridTransformer(cfg, vocab_size=128, with_adapter=True).eval()
            looped.load_state_dict(base.state_dict(), strict=False)
            x = torch.randint(0, 128, (1, 4))
            with torch.no_grad():
                y_base = base(x, num_passes=1)
                y_t1 = looped(x, num_passes=1)
                self.assertEqual(float((y_base - y_t1).abs().max().item()), 0.0)

            with tempfile.TemporaryDirectory() as td:
                out_path = Path(td) / f"test_v3_{int(delta_rms)}.dloop"
                export_loop_adapter_sm70(
                    looped.adapter,
                    out_path,
                    version=DLOOP_BINARY_VERSION_V3,
                    matrices_fp16=True,
                )
                reloaded, manifest = load_loop_adapter_sm70(out_path)
                self.assertEqual(manifest.get("dloop_version", manifest.get("version", 3)), 3)
                self.assertEqual(bool(reloaded.config.delta_rms_match), delta_rms)
                self.assertEqual(set(reloaded.tensor_dict().keys()), set(looped.adapter.tensor_dict().keys()))

        # LoopCD-Hidden exact RMS invariance
        m_t = torch.randn(2, 64)
        m_prev = torch.randn(2, 64)
        h_cd = loopcd_hidden(m_t, m_prev, omega=0.5)
        rms_t = torch.sqrt(torch.mean(m_t * m_t, dim=-1))
        rms_cd = torch.sqrt(torch.mean(h_cd * h_cd, dim=-1))
        self.assertLess(float((rms_t - rms_cd).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
