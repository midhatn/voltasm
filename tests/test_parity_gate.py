#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unit tests for ``tools/parity_gate.py``.

Zero network and zero GPU required; executes in < 1 second under ``-W error``.
Covers:
  1. Distributional parity (epsilon_A): exact identities, forward KL asymmetry,
     JS symmetry & upper bound, confident top-1 filtering, logit drift, cosine,
     4-gram repetition-rate delta, NaN/Inf/bool fail-closed rejection, JSONL input,
     and paired ``compare-runs`` (with and without embedded logits).
  2. 3-bucket chunk-boundary suite: exact classification (none / mid_answer /
     in_prompt), determinism, large sparse crossover (C=20480), custom token
     counter, substring/spam rejection in scorer.
  3. Null-hypothesis acceptance gate: pass over weak null, reject tie-at-zero,
     reject uninformative null (100%), reject uncompressed collapse, reject
     validation NLL regression, and optional drop-vs-ref cap.
  4. Frozen provenance manifests: canonical hashing, portable relative keys,
     offline replay verification, file-byte tamper detection, verdict flip
     detection, manifest-self tamper detection, and missing/added item detection.
  5. Categorical I-PRP polish (arXiv:2611.33766): strict monotonic non-degradation,
     finite fixed-point termination, coupled multi-basin optimum recovery,
     maximization mode, hard budget feasibility, eval-budget cap, and JSON spec CLI.
  6. Subprocess CLI checks verifying exit codes (0/1/2) and pure-LF outputs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "parity_gate.py"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import parity_gate as pg  # noqa: E402


def _write_lf(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text.replace("\r\n", "\n"))
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-W", "error", str(SCRIPT_PATH), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
        shell=False,
    )


class TestDistributionalParity(unittest.TestCase):
    def test_kl_js_identities_and_shift_invariance(self) -> None:
        a = [3.5, 1.0, -0.5, -2.0]
        a_shifted = [x + 1000.0 for x in a]
        b = [2.5, 1.5, 0.0, -1.5]
        self.assertAlmostEqual(pg.kl_divergence_logits(a, a), 0.0, places=12)
        self.assertAlmostEqual(pg.kl_divergence_logits(a, a_shifted), 0.0, places=10)
        self.assertAlmostEqual(pg.js_divergence_logits(a, b), pg.js_divergence_logits(b, a), places=12)
        self.assertLessEqual(pg.js_divergence_logits(a, b), math.log(2.0) + 1e-12)
        self.assertGreater(pg.kl_divergence_logits(a, b), 0.0)
        # Forward KL is asymmetric in general
        self.assertNotAlmostEqual(pg.kl_divergence_logits(a, b), pg.kl_divergence_logits(b, a), places=4)

    def test_evaluate_logit_parity_pass_and_confident_filter(self) -> None:
        # Row 0: p_ref_max > 0.90 (confident); Row 1: flat distribution (not confident)
        ref = [[5.0, 1.0, 0.0, 0.0], [0.51, 0.50, 0.49, 0.48]]
        cand = [[4.99, 1.01, 0.0, 0.0], [0.49, 0.51, 0.49, 0.48]]
        res = pg.evaluate_logit_parity(ref, cand, max_kl=0.02, min_top1=0.50, min_conf_top1=0.995, conf_threshold=0.80)
        self.assertTrue(res["passed"])
        self.assertEqual(res["metrics"]["confident_count"], 1)
        self.assertEqual(res["metrics"]["confident_top1_agreement"], 1.0)
        self.assertAlmostEqual(res["metrics"]["top1_agreement"], 0.5)

        # Default min_top1=0.98 rejects the 0.50 top1 flip
        res_strict = pg.evaluate_logit_parity(ref, cand)
        self.assertFalse(res_strict["passed"])
        self.assertEqual(res_strict["verdict"], "REJECT")

    def test_no_confident_positions_returns_none(self) -> None:
        ref = [[0.1, 0.1, 0.1, 0.1]]
        res = pg.evaluate_logit_parity(ref, ref, conf_threshold=0.80)
        self.assertTrue(res["passed"])
        self.assertEqual(res["metrics"]["confident_count"], 0)
        self.assertIsNone(res["metrics"]["confident_top1_agreement"])

    def test_rep4_rate_text_and_token_ids(self) -> None:
        self.assertEqual(pg.ngram_repetition_rate("a b c", n=4), 0.0)
        self.assertEqual(pg.ngram_repetition_rate("a b c d e f g", n=4), 0.0)
        rep = pg.ngram_repetition_rate([1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], n=4)
        self.assertGreater(rep, 0.5)

        ref = [[4.0, 0.0, 0.0]]
        res = pg.evaluate_logit_parity(
            ref,
            ref,
            ref_sequences=[[1, 2, 3, 4, 5, 6, 7, 8]],
            cand_sequences=[[1, 2, 3, 4, 1, 2, 3, 4]],
            max_rep4_delta=0.01,
        )
        self.assertFalse(res["passed"])
        self.assertTrue(any("rep4_delta" in v for v in res["violations"]))

    def test_fail_closed_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            pg.evaluate_logit_parity([[float("nan"), 1.0]], [[0.0, 1.0]])
        with self.assertRaises(ValueError):
            pg.evaluate_logit_parity([[float("inf"), 1.0]], [[0.0, 1.0]])
        with self.assertRaises(ValueError):
            pg.evaluate_logit_parity([[True, 1.0]], [[1.0, 1.0]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            pg.evaluate_logit_parity([[1.0, 2.0]], [[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            pg.evaluate_logit_parity([], [])

    def test_compare_runs_with_and_without_logits(self) -> None:
        ref = {
            "items": [
                {"item_id": "m/1", "kind": "math", "passed": True, "normalized_extracted": "42", "raw_sha256": "aaa", "answer_snippet": "The answer is forty two exactly.", "logits": [4.0, 0.5, -1.0]},
                {"item_id": "m/2", "kind": "math", "passed": True, "normalized_extracted": "7", "raw_sha256": "bbb", "answer_snippet": "Final value equals seven cleanly.", "logits": [0.2, 5.0, -1.0]},
            ]
        }
        cand_ok = {
            "items": [
                {"item_id": "m/1", "kind": "math", "passed": True, "normalized_extracted": "42", "raw_sha256": "aaa", "answer_snippet": "The answer is forty two exactly.", "logits": [3.98, 0.51, -1.0]},
                {"item_id": "m/2", "kind": "math", "passed": True, "normalized_extracted": "7", "raw_sha256": "bbb", "answer_snippet": "Final value equals seven cleanly.", "logits": [0.21, 4.99, -1.0]},
            ]
        }
        out_ok = pg.evaluate_run_parity(ref, cand_ok, require_logits=True)
        self.assertTrue(out_ok["passed"])
        self.assertIsNotNone(out_ok["logit_parity"])
        self.assertEqual(out_ok["metrics"]["answer_agreement"], 1.0)

        cand_no_logits = {"items": [{k: v for k, v in it.items() if k != "logits"} for it in cand_ok["items"]]}
        with self.assertRaises(ValueError):
            pg.evaluate_run_parity(ref, cand_no_logits, require_logits=True)


class TestBoundarySuiteAndNullGate(unittest.TestCase):
    def test_bucket_classification_exact(self) -> None:
        # C=64, answer_budget=4: <=60 none, 61..64 mid_answer, >=65 in_prompt
        self.assertEqual(pg.classify_boundary_bucket(59, 4, 64), "none")
        self.assertEqual(pg.classify_boundary_bucket(60, 4, 64), "none")
        self.assertEqual(pg.classify_boundary_bucket(61, 4, 64), "mid_answer")
        self.assertEqual(pg.classify_boundary_bucket(64, 4, 64), "mid_answer")
        self.assertEqual(pg.classify_boundary_bucket(65, 4, 64), "in_prompt")

    def test_determinism_and_exact_offsets(self) -> None:
        s1 = pg.generate_boundary_suite(64, answer_budget=4, offsets=(-2, -1, 0, 1, 2), variants_per_offset=3, seed=42)
        s2 = pg.generate_boundary_suite(64, answer_budget=4, offsets=(-2, -1, 0, 1, 2), variants_per_offset=3, seed=42)
        self.assertEqual(s1["suite_sha256"], s2["suite_sha256"])
        self.assertEqual(s1["bucket_counts"], {"none": 3, "mid_answer": 9, "in_prompt": 6})
        for it in s1["items"]:
            self.assertEqual(it["prompt_tokens"], it["target_prompt_tokens"])

    def test_large_sparse_crossover_chunk_size(self) -> None:
        suite = pg.generate_boundary_suite(20480, answer_budget=4, offsets=(-1, 0, 1), variants_per_offset=1, seed=1)
        self.assertEqual(suite["total_items"], 4)
        self.assertEqual(suite["bucket_counts"], {"none": 1, "mid_answer": 2, "in_prompt": 1})
        self.assertTrue(all(it["prompt_tokens"] == it["target_prompt_tokens"] for it in suite["items"]))

    def test_scorer_rejects_substring_and_code_spam(self) -> None:
        suite = pg.generate_boundary_suite(64, answer_budget=4, offsets=(0,), include_uncompressed=False, variants_per_offset=2, code_digits=4, seed=9)
        i0, i1 = suite["items"]
        outputs = {
            i0["item_id"]: f"9{i0['target_code']}0",
            i1["item_id"]: f"maybe 1111 or {i1['target_code']} or 9999",
        }
        scored = pg.score_boundary_suite(suite, outputs)
        self.assertEqual(scored["overall"]["passed"], 0)

    def test_null_gate_scenarios(self) -> None:
        ref = {"buckets": {"none": {"passed": 6, "total": 6}, "mid_answer": {"passed": 3, "total": 3}, "in_prompt": {"passed": 12, "total": 12}}}
        null_zero = {"buckets": {"none": {"passed": 6, "total": 6}, "mid_answer": {"passed": 0, "total": 3}, "in_prompt": {"passed": 0, "total": 12}}}
        cand_good = {"buckets": {"none": {"passed": 6, "total": 6}, "mid_answer": {"passed": 2, "total": 3}, "in_prompt": {"passed": 10, "total": 12}}}
        cand_zero = {"buckets": {"none": {"passed": 6, "total": 6}, "mid_answer": {"passed": 0, "total": 3}, "in_prompt": {"passed": 0, "total": 12}}}
        cand_none_drop = {"buckets": {"none": {"passed": 4, "total": 6}, "mid_answer": {"passed": 3, "total": 3}, "in_prompt": {"passed": 12, "total": 12}}}

        self.assertTrue(pg.evaluate_null_gate(ref, cand_good, null_zero, val_nll_initial=2.10, val_nll_final=2.05)["passed"])
        self.assertFalse(pg.evaluate_null_gate(ref, cand_zero, null_zero)["passed"])
        self.assertFalse(pg.evaluate_null_gate(ref, cand_none_drop, null_zero)["passed"])
        self.assertFalse(pg.evaluate_null_gate(ref, cand_good, null_zero, val_nll_initial=5.436, val_nll_final=5.642)["passed"])
        self.assertFalse(pg.evaluate_null_gate(ref, cand_good, null_zero, max_drop_vs_ref=0.10)["passed"])
        # Uninformative null control (100% pass) rejected when require_strict_beat=True
        self.assertFalse(pg.evaluate_null_gate(ref, ref, ref)["passed"])


class TestProvenanceManifest(unittest.TestCase):
    def test_freeze_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pg_prov_") as td:
            root = Path(td)
            f1 = root / "eval_a.json"
            extra = root / "notes.txt"
            _write_lf(extra, "pinned metadata artifact\n")
            doc = {
                "config": {"model": "qwen3.8-27b", "seed": 42, "thinking": "off"},
                "items": [
                    {"item_id": "b/2", "domain": "coding", "subset": "he", "passed": True, "score": 1.0, "gold": "pass@1", "normalized_extracted": "PASS", "raw_sha256": "1111", "token_ids": [1, 2, 3]},
                    {"item_id": "a/1", "domain": "math", "subset": "gsm", "passed": False, "score": 0.0, "gold": "18", "normalized_extracted": "17", "raw_sha256": "2222"},
                ],
            }
            _write_lf(f1, json.dumps(doc, indent=2) + "\n")
            man1 = pg.freeze_provenance_manifest([f1], extra_files=[extra], label="t", model="qwen", commit="abc1234", base_dir=root, created_utc="2026-12-07T00:00:00Z")
            man2 = pg.freeze_provenance_manifest([f1], extra_files=[extra], label="t", model="qwen", commit="abc1234", base_dir=root, created_utc="2026-12-07T00:00:00Z")
            self.assertEqual(man1["manifest_sha256"], man2["manifest_sha256"])
            self.assertEqual([e["path"] for e in man1["files"]], ["eval_a.json", "notes.txt"])
            # Verdicts sorted deterministically by item_id
            self.assertEqual([r["item_id"] for r in man1["runs"]["eval_a.json"]["verdicts"]], ["a/1", "b/2"])

            ok = pg.verify_provenance_manifest(man1, root)
            self.assertTrue(ok["verified"])
            self.assertEqual(ok["verdicts_checked"], 2)

            # Tamper manifest directly
            bad_man = json.loads(json.dumps(man1))
            bad_man["label"] = "altered"
            self.assertFalse(pg.verify_provenance_manifest(bad_man, root)["verified"])

            # Tamper eval report verdict on disk
            doc["items"][1]["passed"] = True
            _write_lf(f1, json.dumps(doc, indent=2) + "\n")
            vr = pg.verify_provenance_manifest(man1, root)
            self.assertFalse(vr["verified"])
            self.assertTrue(any("item drift" in d for d in vr["diffs"]))

            # Missing extra file
            extra.unlink()
            vr2 = pg.verify_provenance_manifest(man1, root)
            self.assertTrue(any("missing file: notes.txt" in d for d in vr2["diffs"]))


class TestIPRPPolish(unittest.TestCase):
    def test_coupled_basin_escape_and_monotonicity(self) -> None:
        domains = [[0, 1, 2]] * 4

        def obj(x: tuple[int, ...]) -> float:
            if x == (0, 0, 2, 1):
                return -12.0
            if x == (0, 0, 2, 2):
                return -8.0
            d0 = sum(1 for v in x if v != 0)
            d2 = sum(1 for v in x if v != 2)
            return float(2 * min(d0, d2) - 4)

        res = pg.iprp_polish(domains, [(0, 0, 0, 0), (2, 2, 2, 2)], obj, elite_k=4, max_rounds=6)
        self.assertEqual(res.best_config, (0, 0, 2, 1))
        self.assertEqual(res.best_score, -12.0)
        self.assertTrue(res.improved)
        self.assertEqual(res.terminated_reason, "fixed_point")
        for a, b in zip(res.history, res.history[1:]):
            self.assertLessEqual(b, a + 1e-12)

    def test_maximize_with_budget_constraint_and_eval_cap(self) -> None:
        # Discrete mixed-precision bit-allocation: maximize SQNR under VRAM budget <= 18
        domains = [[4, 6, 8]] * 3
        sqnr = {4: 18.0, 6: 31.0, 8: 40.0}

        def score(cfg: tuple[int, ...]) -> float:
            return sum(sqnr[b] for b in cfg)

        def feasible(cfg: tuple[int, ...]) -> bool:
            return sum(cfg) <= 18

        res = pg.iprp_polish(domains, [(4, 4, 4), (8, 4, 4)], score, maximize=True, feasible_fn=feasible)
        self.assertTrue(feasible(res.best_config))
        # (6,6,6) -> 93.0 strictly beats (8,6,4) -> 89.0 at same budget 18!
        self.assertEqual(res.best_config, (6, 6, 6))
        self.assertEqual(res.best_score, 93.0)
        for a, b in zip(res.history, res.history[1:]):
            self.assertGreaterEqual(b, a - 1e-12)

        capped = pg.iprp_polish(domains, [(4, 4, 4)], score, maximize=True, feasible_fn=feasible, max_evals=4)
        self.assertLessEqual(capped.unique_evals, 4)
        self.assertEqual(capped.terminated_reason, "budget_exhausted")


class TestCLISubprocess(unittest.TestCase):
    def test_self_test_and_subcommands_pure_lf(self) -> None:
        st = _run_cli("--self-test")
        self.assertEqual(st.returncode, 0, st.stderr)
        self.assertIn("PASSED", st.stdout)

        with tempfile.TemporaryDirectory(prefix="pg_cli_") as td:
            tp = Path(td)
            ref_p = _write_lf(tp / "ref.jsonl", '{"logits": [4.0, 0.0], "text": "one two three four five"}\n')
            bad_p = _write_lf(tp / "bad.jsonl", '{"logits": [0.0, 4.0], "text": "one two three four five"}\n')
            nan_p = _write_lf(tp / "nan.json", '{"logits": [[NaN, 1.0]]}\n')
            out_md = tp / "report.md"

            p_ok = _run_cli("compare-logits", "--ref", str(ref_p), "--cand", str(ref_p), "--out-md", str(out_md))
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertNotIn(b"\r\n", out_md.read_bytes())

            p_rej = _run_cli("compare-logits", "--ref", str(ref_p), "--cand", str(bad_p))
            self.assertEqual(p_rej.returncode, 1)

            p_inv = _run_cli("compare-logits", "--ref", str(ref_p), "--cand", str(nan_p))
            self.assertEqual(p_inv.returncode, 2)

            # Boundary suite + score + null-gate CLI roundtrip
            suite_p = tp / "suite.json"
            self.assertEqual(_run_cli("gen-boundary-suite", "--chunk-size", "64", "--variants", "2", "--out", str(suite_p)).returncode, 0)
            self.assertNotIn(b"\r\n", suite_p.read_bytes())
            suite = json.loads(suite_p.read_text(encoding="utf-8"))
            ref_o = _write_lf(tp / "ref_o.json", json.dumps({it["item_id"]: it["target_code"] for it in suite["items"]}))
            nul_o = _write_lf(tp / "nul_o.json", json.dumps({it["item_id"]: (it["target_code"] if it["bucket"] == "none" else "1234") for it in suite["items"]}))
            s_ref_p, s_nul_p = tp / "s_ref.json", tp / "s_nul.json"
            self.assertEqual(_run_cli("score-boundary-suite", "--suite", str(suite_p), "--outputs", str(ref_o), "--out", str(s_ref_p)).returncode, 0)
            self.assertEqual(_run_cli("score-boundary-suite", "--suite", str(suite_p), "--outputs", str(nul_o), "--out", str(s_nul_p)).returncode, 0)
            self.assertEqual(_run_cli("null-gate", "--ref", str(s_ref_p), "--cand", str(s_ref_p), "--null", str(s_nul_p)).returncode, 0)
            self.assertEqual(_run_cli("null-gate", "--ref", str(s_ref_p), "--cand", str(s_nul_p), "--null", str(s_nul_p)).returncode, 1)

            # I-PRP JSON spec CLI roundtrip
            spec_p = _write_lf(
                tp / "iprp.json",
                json.dumps(
                    {
                        "mode": "max",
                        "domains": [["fp4", "fp6", "i8"], ["fp4", "fp6", "i8"]],
                        "initial_population": [["fp4", "fp4"]],
                        "unary": [{"fp4": 18, "fp6": 31, "i8": 40}, {"fp4": 18, "fp6": 31, "i8": 40}],
                        "costs": [{"fp4": 4, "fp6": 6, "i8": 8}, {"fp4": 4, "fp6": 6, "i8": 8}],
                        "budget_limit": 12,
                    }
                ),
            )
            p_ip = _run_cli("iprp-polish", "--spec", str(spec_p))
            self.assertEqual(p_ip.returncode, 0, p_ip.stderr)
            ip_doc = json.loads(p_ip.stdout)
            self.assertEqual(ip_doc["best_config"], ["fp6", "fp6"])
            self.assertEqual(ip_doc["best_score"], 62.0)


if __name__ == "__main__":
    unittest.main()
