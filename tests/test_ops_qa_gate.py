#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cross-platform unit tests for `tools/v100_ops_qa_gate.py` (`multi-gate` & `quantum-sim`).

Covers:
  1. `MultiMetricGate`: `KEEP`, `REJECT_REGRESSION` (single tail metric beats
     `-2.0%` while throughput rises), `NOISE_REJECT` (`+1.1%` within `1.5%`
     floor), `vram_delta_mib` cap failure (explicit and derived),
     `greedy_exact=False` / missing required exactness fail-closed, invalid
     JSON / `NaN` / `Inf` / zero or negative baseline / bool fail-closed.
  2. `GraphQuantumScheduler`: measured Dual-V100 `QMDv02_02` catalog + `EV-tau`
     step cost fit, starvation freedom, fairness index, stale graph refresh,
     and unserviceable workload handling.
  3. `CopyEngineGate`: deterministic `MAX_PEER_STREAK=4` yield & wave grant,
     single-thread `allow_reentrant_peer=True` safety, offload timeout cleanup,
     multi-threaded mutual exclusion + streak bound stress check.
  4. CLI subprocess smoke tests under `-W error` with pure-LF `--out` reports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT_PATH = TOOLS_DIR / "v100_ops_qa_gate.py"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import v100_ops_qa_gate as qa_gate  # noqa: E402


def _write_lf(path: Path, text: str) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


class TestMultiMetricGate(unittest.TestCase):
    def test_keep_when_all_metrics_safe_and_signal_clears_noise(self) -> None:
        gate = qa_gate.MultiMetricGate(
            noise_floor_pct=1.5,
            max_regression_pct=2.0,
            max_vram_delta_mib=128.0,
            require_greedy_exact=True,
        )
        base = {
            "c1_tps": 200.0,
            "c4_tps": 350.0,
            "c8_tps": 370.4,
            "c16_tps": 542.73,
            "long_ctx_tps": 145.8,
            "ttft_p50_ms": 50.0,
            "ttft_p95_ms": 80.0,
            "itl_p95_ms": 18.0,
            "vram_mib": 12877.0,
            "greedy_exact": True,
        }
        cand = {
            "c1_tps": 199.0,         # -0.50% (within 2% regression cap)
            "c4_tps": 352.0,         # +0.57% (within noise)
            "c8_tps": 371.0,         # +0.16% (within noise)
            "c16_tps": 542.83,       # +0.02% (within noise)
            "long_ctx_tps": 158.39,  # +8.64% (exceeds 1.5% noise floor)
            "ttft_p50_ms": 49.5,     # -1.00% latency (improved 1.0%)
            "ttft_p95_ms": 81.2,     # +1.50% latency (within 2% cap)
            "itl_p95_ms": 17.4,      # -3.33% latency (improved 3.33%)
            "vram_mib": 12965.0,     # +88 MiB <= 128 MiB
            "greedy_exact": True,
        }
        res = gate.evaluate(base, cand)
        self.assertEqual(res.verdict, qa_gate.VERDICT_KEEP)
        self.assertTrue(res.passed)
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.best_metric, "long_ctx_tps")
        self.assertAlmostEqual(res.max_gain_pct or 0.0, 8.635117, places=4)
        self.assertEqual(res.metrics["long_ctx_tps"]["status"], "IMPROVED")
        self.assertEqual(res.metrics["itl_p95_ms"]["status"], "IMPROVED")
        self.assertEqual(res.metrics["c1_tps"]["status"], "WITHIN_NOISE")
        self.assertEqual(res.regressions, [])
        self.assertEqual(res.invariant_failures, [])
        self.assertTrue(res.invariants["greedy_exact"]["passed"])
        self.assertEqual(res.invariants["vram_delta_mib"]["value"], 88.0)

    def test_keep_with_measured_burst_and_ev_tau_snapshots(self) -> None:
        gate = qa_gate.MultiMetricGate(max_vram_delta_mib=0.0, require_greedy_exact=True)
        # Dual-V100 N=4 13K burst coalescing + ABBA solo TTFT snapshot
        res_burst = gate.evaluate(
            {
                "burst_wall_ms": 90741.1,
                "ttft_p50_ms": 56302.82,
                "ttft_p95_ms": 86961.59,
                "ttft_ms": 1273.28,
                "vram_mib": 13017,
                "greedy_exact": True,
            },
            {
                "burst_wall_ms": 24534.66,
                "ttft_p50_ms": 23486.47,
                "ttft_p95_ms": 24296.12,
                "ttft_ms": 1272.79,
                "vram_mib": 13017,
                "greedy_exact": True,
            },
        )
        self.assertEqual(res_burst.verdict, qa_gate.VERDICT_KEEP)
        self.assertEqual(res_burst.exit_code, 0)

        # Dual-V100 11K T=0.6 EV-tau snapshot
        res_ev = gate.evaluate(
            {"c1_tps": 245.77, "long_ctx_tps": 145.80, "vram_mib": 12877},
            {"c1_tps": 245.75, "long_ctx_tps": 158.39, "vram_delta_mib": 0.0, "greedy_exact": True},
        )
        self.assertEqual(res_ev.verdict, qa_gate.VERDICT_KEEP)

    def test_reject_regression_single_tail_latency_blows_cap_while_tps_rises(self) -> None:
        gate = qa_gate.MultiMetricGate(noise_floor_pct=1.5, max_regression_pct=2.0)
        base = {"c1_tps": 200.0, "c8_tps": 370.0, "ttft_p50_ms": 48.0, "itl_p95_ms": 20.0}
        cand = {
            "c1_tps": 240.0,      # +20.0% throughput jump
            "c8_tps": 430.0,      # +16.2% throughput jump
            "ttft_p50_ms": 45.0,  # -6.25% better p50
            "itl_p95_ms": 20.50,  # +2.50% worse tail latency (> 2.0% cap!)
        }
        res = gate.evaluate(base, cand)
        self.assertEqual(res.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertFalse(res.passed)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.metrics["itl_p95_ms"]["status"], "REGRESSED")
        self.assertEqual(len(res.regressions), 1)
        self.assertIn("itl_p95_ms", res.regressions[0])

    def test_reject_regression_single_throughput_metric_drops(self) -> None:
        gate = qa_gate.MultiMetricGate(noise_floor_pct=1.5, max_regression_pct=2.0)
        res = gate.evaluate(
            {"c1_tps": 200.0, "c8_tps": 400.0},
            {"c1_tps": 230.0, "c8_tps": 391.0},  # c8_tps = -2.25%
        )
        self.assertEqual(res.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertEqual(res.exit_code, 1)
        self.assertEqual(res.metrics["c8_tps"]["status"], "REGRESSED")

    def test_noise_reject_within_1p5_floor_and_boundary(self) -> None:
        gate = qa_gate.MultiMetricGate(noise_floor_pct=1.5, max_regression_pct=2.0)
        res_noise = gate.evaluate(
            {"c1_tps": 100.0, "ttft_p95_ms": 50.0},
            {"c1_tps": 101.1, "ttft_p95_ms": 49.8},  # +1.1% < 1.5%
        )
        self.assertEqual(res_noise.verdict, qa_gate.VERDICT_NOISE_REJECT)
        self.assertFalse(res_noise.passed)
        self.assertEqual(res_noise.exit_code, 2)
        self.assertAlmostEqual(res_noise.max_gain_pct or 0.0, 1.1, places=5)

        res_just_below = gate.evaluate({"c1_tps": 100.0}, {"c1_tps": 101.49})
        self.assertEqual(res_just_below.verdict, qa_gate.VERDICT_NOISE_REJECT)

        res_exact = gate.evaluate({"c1_tps": 100.0}, {"c1_tps": 101.5})
        self.assertEqual(res_exact.verdict, qa_gate.VERDICT_KEEP)

    def test_vram_delta_cap_explicit_derived_and_missing(self) -> None:
        gate = qa_gate.MultiMetricGate(max_vram_delta_mib=88.0)

        # Explicit vram_delta_mib exceeds cap
        res_over = gate.evaluate(
            {"c1_tps": 200.0},
            {"c1_tps": 260.0, "vram_delta_mib": 174.0},
        )
        self.assertEqual(res_over.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertFalse(res_over.invariants["vram_delta_mib"]["passed"])
        self.assertIn("vram_delta_mib", res_over.invariant_failures[0])

        # Exact cap passes
        res_eq = gate.evaluate(
            {"c1_tps": 200.0, "vram_mib": 12877.0},
            {"c1_tps": 260.0, "vram_mib": 12965.0},
        )
        self.assertEqual(res_eq.verdict, qa_gate.VERDICT_KEEP)
        self.assertTrue(res_eq.invariants["vram_delta_mib"]["passed"])

        # Missing VRAM info when cap configured -> fail closed
        res_missing = gate.evaluate({"c1_tps": 200.0}, {"c1_tps": 260.0})
        self.assertEqual(res_missing.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertFalse(res_missing.invariants["vram_delta_mib"]["passed"])

    def test_greedy_exact_fail_closed(self) -> None:
        # Even without require_greedy_exact, explicit False MUST reject
        gate = qa_gate.MultiMetricGate(require_greedy_exact=False)
        res_false = gate.evaluate(
            {"c1_tps": 200.0},
            {"c1_tps": 260.0, "greedy_exact": False},
        )
        self.assertEqual(res_false.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertFalse(res_false.invariants["greedy_exact"]["passed"])

        # With require_greedy_exact=True, missing field MUST reject
        strict_gate = qa_gate.MultiMetricGate(require_greedy_exact=True)
        res_missing = strict_gate.evaluate({"c1_tps": 200.0}, {"c1_tps": 260.0})
        self.assertEqual(res_missing.verdict, qa_gate.VERDICT_REJECT_REGRESSION)
        self.assertFalse(res_missing.invariants["greedy_exact"]["passed"])

        # Non-bool greedy_exact raises ValueError
        with self.assertRaises(ValueError):
            gate.evaluate({"c1_tps": 200.0}, {"c1_tps": 260.0, "greedy_exact": 1})
        with self.assertRaises(ValueError):
            gate.evaluate({"c1_tps": 200.0, "greedy_exact": "true"}, {"c1_tps": 260.0})

    def test_invalid_inputs_nan_zero_bool_asymmetric_fail_closed(self) -> None:
        gate = qa_gate.MultiMetricGate()
        bad_pairs = [
            ({"c1_tps": 0.0}, {"c1_tps": 100.0}),
            ({"c1_tps": -10.0}, {"c1_tps": 100.0}),
            ({"c1_tps": 100.0}, {"c1_tps": 0.0}),
            ({"c1_tps": 100.0}, {"c1_tps": -5.0}),
            ({"c1_tps": float("nan")}, {"c1_tps": 100.0}),
            ({"c1_tps": 100.0}, {"c1_tps": float("inf")}),
            ({"c1_tps": 100.0}, {"c1_tps": float("-inf")}),
            ({"c1_tps": True}, {"c1_tps": 100.0}),
            ({"c1_tps": 100.0}, {"c1_tps": "105.0"}),
            ({"c1_tps": 100.0, "c8_tps": 300.0}, {"c1_tps": 110.0}),
            ({"c1_tps": 100.0}, {"c1_tps": 110.0, "ttft_p95_ms": 50.0}),
            ({"c1_tps": 100.0}, {"c1_tps": 110.0, "vram_delta_mib": float("nan")}),
            ({"c1_tps": 100.0}, {"c1_tps": 110.0, "vram_delta_mib": False}),
            ({"unrelated": 1.0}, {"unrelated": 2.0}),
            ({}, {}),
        ]
        for base, cand in bad_pairs:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {base!r} vs {cand!r}"):
                gate.evaluate(base, cand)

        with self.assertRaises(ValueError):
            gate.evaluate([], {})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            qa_gate.MultiMetricGate(noise_floor_pct=-0.1)
        with self.assertRaises(ValueError):
            qa_gate.MultiMetricGate(max_regression_pct=float("nan"))
        with self.assertRaises(ValueError):
            qa_gate.MultiMetricGate(throughput_metrics=("x",), latency_metrics=("x",))

    def test_evaluate_files_rejects_malformed_and_nan_json(self) -> None:
        gate = qa_gate.MultiMetricGate()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good = _write_lf(root / "base.json", '{"c1_tps": 200.0}\n')
            nan_file = _write_lf(root / "nan.json", '{"c1_tps": NaN}\n')
            inf_file = _write_lf(root / "inf.json", '{"c1_tps": Infinity}\n')
            bad_json = _write_lf(root / "bad.json", '{not-json')
            missing = root / "does_not_exist.json"

            for bad in (nan_file, inf_file, bad_json, missing):
                rep = qa_gate.evaluate_multi_metric_files(good, bad, gate)
                self.assertEqual(rep["verdict"], qa_gate.VERDICT_INVALID_INPUT)
                self.assertFalse(rep["passed"])
                self.assertEqual(rep["exit_code"], 3)

    def test_custom_metric_keys(self) -> None:
        gate = qa_gate.MultiMetricGate(
            throughput_metrics=("custom_tps",),
            latency_metrics=("custom_p99_ms",),
        )
        res = gate.evaluate(
            {"custom_tps": 100.0, "custom_p99_ms": 20.0},
            {"custom_tps": 100.0, "custom_p99_ms": 19.0},  # -5% latency gain
        )
        self.assertEqual(res.verdict, qa_gate.VERDICT_KEEP)
        self.assertEqual(res.best_metric, "custom_p99_ms")
        self.assertAlmostEqual(res.max_gain_pct or 0.0, 5.0, places=5)


class TestGraphQuantumScheduler(unittest.TestCase):
    def test_default_catalog_and_ev_tau_step_cost_model(self) -> None:
        quanta = qa_gate.default_voltasm_qmd_quanta(context_k=10.6, sampling=True, far_kv=True)
        names = {q.name for q in quanta}
        for expected in (
            "decode_b1", "decode_b2", "decode_b4", "decode_b8", "decode_b16",
            "jspec_u2_r8", "jspec_u3_r5", "jspec_u4_r4",
            "ev_tau_b2", "ev_tau_b4", "ev_tau_b6", "ev_tau_b8",
            "prefill_64", "prefill_512",
        ):
            self.assertIn(expected, names)

        # Verify exact even->odd k_cnt staircase & switch hysteresis matching ev_tau_runtime.inc
        c2 = qa_gate.ev_tau_step_cost_ms(2, 10.6)
        c3 = qa_gate.ev_tau_step_cost_ms(3, 10.6)
        c4 = qa_gate.ev_tau_step_cost_ms(4, 10.6)
        self.assertGreater(c3 - c2, 1.5)   # ~1.526 ms jump at 10.6K across k_cnt boundary
        self.assertAlmostEqual(c4 - c3, 0.135, places=6)
        self.assertAlmostEqual(
            qa_gate.ev_tau_step_cost_ms(4, 10.6, prev_b=6) - c4, 0.020, places=6
        )
        self.assertAlmostEqual(
            qa_gate.ev_tau_step_cost_ms(4, 10.6, sampling=True, far_kv=True) - c4,
            0.28 + 0.35,
            places=6,
        )

    def test_starvation_freedom_and_proportional_fairness(self) -> None:
        quanta = qa_gate.default_voltasm_qmd_quanta(context_k=2.0)
        sched = qa_gate.GraphQuantumScheduler(quanta, beta_output_value=2.0)
        mixed = [
            qa_gate.RequestStreamState("heavy_doc", remaining_prompt_tokens=2048, max_output_tokens=64, mean_accept_len=5.5),
            qa_gate.RequestStreamState("short_a", remaining_prompt_tokens=64, max_output_tokens=48, mean_accept_len=3.2),
            qa_gate.RequestStreamState("short_b", remaining_prompt_tokens=64, max_output_tokens=48, mean_accept_len=4.0),
            qa_gate.RequestStreamState("code_c", remaining_prompt_tokens=512, max_output_tokens=64, mean_accept_len=4.8),
            qa_gate.RequestStreamState("ready_d", remaining_prompt_tokens=0, max_output_tokens=40, mean_accept_len=3.5),
        ]
        summary = sched.simulate_discrete_event(mixed, max_steps=500)
        self.assertTrue(summary["all_finished"])
        self.assertGreater(summary["total_ms"], 0.0)
        self.assertEqual(summary["total_output_tokens"], 264)
        for req_info in summary["requests"]:
            self.assertTrue(req_info["finished"])
            self.assertIsNotNone(req_info["first_token_ms"])
            self.assertIsNotNone(req_info["finish_ms"])
            self.assertLessEqual(req_info["first_token_ms"], req_info["finish_ms"])
            self.assertGreater(req_info["service_received_ms"], 0.0)

        # Symmetric equal-priority decode streams should achieve high Jain fairness (>= 0.95)
        sym_sched = qa_gate.GraphQuantumScheduler(
            [qa_gate.GraphQuantum("jspec_u2_r8", 0, 2, 4, 20.55)],
            beta_output_value=2.0,
        )
        sym_reqs = [
            qa_gate.RequestStreamState(f"s{i}", remaining_prompt_tokens=0, max_output_tokens=40, mean_accept_len=4.0)
            for i in range(6)
        ]
        sym_res = sym_sched.simulate_discrete_event(sym_reqs, max_steps=200)
        self.assertTrue(sym_res["all_finished"])
        self.assertGreaterEqual(sym_res["jain_fairness_index"], 0.99)
        self.assertLessEqual(sym_res["max_wait_steps"], 3)

    def test_stale_quantum_refresh_with_funded_credit(self) -> None:
        quanta = [
            qa_gate.GraphQuantum("decode_b2_fresh", 0, 2, 1, 15.66, stale=False),
            qa_gate.GraphQuantum("decode_b2_stale", 0, 2, 1, 16.50, stale=True),
        ]
        sched = qa_gate.GraphQuantumScheduler(quanta, remeasure_budget_ms=25.0)
        reqs = [
            qa_gate.RequestStreamState("r0", remaining_prompt_tokens=0, max_output_tokens=20),
            qa_gate.RequestStreamState("r1", remaining_prompt_tokens=0, max_output_tokens=20),
        ]
        res = sched.simulate_discrete_event(reqs, max_steps=100)
        self.assertTrue(res["all_finished"])
        self.assertGreaterEqual(res["stale_refreshes"], 1)
        refreshed = [q for q in sched.quanta if q.name == "decode_b2_stale"][0]
        self.assertFalse(refreshed.stale)
        self.assertLess(refreshed.duration_ms, 16.50)

    def test_unserviceable_workload_and_validation(self) -> None:
        decode_only = [qa_gate.GraphQuantum("decode_b1", 0, 1, 1, 14.58)]
        sched = qa_gate.GraphQuantumScheduler(decode_only)
        res = sched.simulate_discrete_event(
            [qa_gate.RequestStreamState("p0", remaining_prompt_tokens=128, max_output_tokens=8)]
        )
        self.assertFalse(res["all_finished"])
        self.assertEqual(res["steps"], 0)

        with self.assertRaises(ValueError):
            qa_gate.GraphQuantumScheduler(decode_only, beta_output_value=0.0)
        with self.assertRaises(ValueError):
            qa_gate.GraphQuantumScheduler([qa_gate.GraphQuantum("bad", 0, 1, 1, math.nan)])
        with self.assertRaises(ValueError):
            sched.update_graph_timing("decode_b1", 10.0, ema=1.5)
        with self.assertRaises(KeyError):
            sched.update_graph_timing("missing", 10.0)
        with self.assertRaises(ValueError):
            qa_gate.RequestStreamState("bad", remaining_prompt_tokens=-1)
        with self.assertRaises(ValueError):
            qa_gate.ev_tau_step_cost_ms(0, 1.0)
        with self.assertRaises(ValueError):
            qa_gate.ev_tau_step_cost_ms(True, 1.0)  # type: ignore[arg-type]


class TestCopyEngineGate(unittest.TestCase):
    def test_deterministic_max_peer_streak_4_fairness(self) -> None:
        gate = qa_gate.CopyEngineGate(max_peer_streak=4, timeout_sec=5.0)
        self.assertEqual(qa_gate.MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING, 4)

        order: list[str] = []
        offload_entered = threading.Event()
        offload_release = threading.Event()
        fifth_peer_entered = threading.Event()
        errors: list[BaseException] = []

        # Hold an initial peer slot so the offload waiter enters the waiting queue.
        g_init = gate.acquire_peer_graph()

        def offload_worker() -> None:
            try:
                with gate.acquire_offload_batch(timeout_sec=5.0):
                    order.append("offload")
                    offload_entered.set()
                    offload_release.wait(timeout=5.0)
            except BaseException as exc:
                errors.append(exc)

        t_off = threading.Thread(target=offload_worker)
        t_off.start()

        # Wait deterministically until the offload thread has registered as waiting.
        deadline = time.monotonic() + 3.0
        while gate.stats.offload_wait_events < 1:
            if time.monotonic() >= deadline:
                g_init.close()
                self.fail("Offload thread did not enter wait queue in time")
            time.sleep(0.001)

        # Entries 1..3 keep should_yield_to_offload() False; entry 4 arms yield.
        for i in range(1, 5):
            g_tmp = gate.acquire_peer_graph(timeout_sec=2.0)
            if i < 4:
                self.assertFalse(gate.should_yield_to_offload(), f"Yield armed early at streak {i}")
            else:
                self.assertTrue(gate.should_yield_to_offload(), "Yield did not arm at streak 4")
            g_tmp.close()

        # A 5th non-reentrant peer MUST wait until the offload wave finishes.
        def fifth_peer() -> None:
            try:
                with gate.acquire_peer_graph(timeout_sec=5.0):
                    order.append("peer_5")
                    fifth_peer_entered.set()
            except BaseException as exc:
                errors.append(exc)

        t_p5 = threading.Thread(target=fifth_peer)
        t_p5.start()

        deadline = time.monotonic() + 3.0
        while gate.stats.peer_wait_events < 1:
            if time.monotonic() >= deadline:
                g_init.close()
                offload_release.set()
                self.fail("5th peer thread did not block once MAX_PEER_STREAK=4 was reached")
            time.sleep(0.001)
        self.assertFalse(fifth_peer_entered.is_set())

        # Releasing the initial active peer drains peer_active to 0 -> grants offload wave.
        g_init.close()
        self.assertTrue(offload_entered.wait(timeout=3.0), "Offload wave was not granted")
        self.assertFalse(fifth_peer_entered.is_set(), "5th peer bypassed active offload wave")

        offload_release.set()
        self.assertTrue(fifth_peer_entered.wait(timeout=3.0), "5th peer did not resume after offload")
        t_off.join(timeout=3.0)
        t_p5.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(order, ["offload", "peer_5"])
        self.assertEqual(gate.stats.max_observed_peer_streak, 4)
        self.assertGreaterEqual(gate.stats.offload_waves_granted, 1)

    def test_reentrant_peer_avoids_single_thread_self_deadlock(self) -> None:
        gate = qa_gate.CopyEngineGate(max_peer_streak=1, timeout_sec=3.0)
        offload_done = threading.Event()
        errors: list[BaseException] = []

        frame0 = gate.acquire_peer_graph()

        def offload_worker() -> None:
            try:
                with gate.acquire_offload_batch(timeout_sec=3.0):
                    offload_done.set()
            except BaseException as exc:
                errors.append(exc)

        t_off = threading.Thread(target=offload_worker)
        t_off.start()
        deadline = time.monotonic() + 2.0
        while gate.stats.offload_wait_events < 1 and time.monotonic() < deadline:
            time.sleep(0.001)

        # Hit streak=1 while holding frame0; reentrant frame1 must not self-deadlock.
        frame1 = gate.acquire_peer_graph(timeout_sec=1.0, allow_reentrant_peer=True)
        self.assertTrue(gate.should_yield_to_offload())
        frame2 = gate.acquire_peer_graph(timeout_sec=1.0, allow_reentrant_peer=True)
        frame2.close()
        frame1.close()
        frame0.close()

        self.assertTrue(offload_done.wait(timeout=3.0))
        t_off.join(timeout=3.0)
        self.assertEqual(errors, [])

    def test_offload_timeout_does_not_strand_peer_threads(self) -> None:
        gate = qa_gate.CopyEngineGate(max_peer_streak=1, timeout_sec=2.0)
        with gate.acquire_peer_graph():
            with self.assertRaises(TimeoutError):
                gate.acquire_offload_batch(timeout_sec=0.02)
        # Subsequent peer acquisition must succeed immediately
        with gate.acquire_peer_graph(timeout_sec=1.0):
            pass

    def test_concurrent_stress_mutual_exclusion_and_streak_bound(self) -> None:
        lock = threading.Lock()
        peer_in = 0
        off_in = 0
        overlap_detected = False

        def on_peer(_idx: int) -> None:
            nonlocal peer_in, overlap_detected
            with lock:
                peer_in += 1
                if off_in > 0:
                    overlap_detected = True
            time.sleep(0.0003)
            with lock:
                peer_in -= 1

        def on_offload(_idx: int) -> None:
            nonlocal off_in, overlap_detected
            with lock:
                off_in += 1
                if peer_in > 0:
                    overlap_detected = True
            time.sleep(0.0005)
            with lock:
                off_in -= 1

        stats = qa_gate.run_copy_gate_contention_sim(
            max_peer_streak=4,
            peer_iters=20,
            offload_iters=8,
            num_peer_threads=3,
            num_offload_threads=2,
            work_fn_peer=on_peer,
            work_fn_offload=on_offload,
        )
        self.assertFalse(overlap_detected)
        self.assertEqual(stats.peer_admissions, 60)
        self.assertEqual(stats.offload_admissions, 16)
        self.assertLessEqual(stats.max_observed_peer_streak, 4)

    def test_validation_and_idempotent_close(self) -> None:
        with self.assertRaises(ValueError):
            qa_gate.CopyEngineGate(max_peer_streak=0)
        with self.assertRaises(ValueError):
            qa_gate.CopyEngineGate(max_peer_streak=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            qa_gate.CopyEngineGate(timeout_sec=0.0)

        gate = qa_gate.CopyEngineGate()
        pg = gate.acquire_peer_graph()
        pg.close()
        pg.close()  # safe no-op
        og = gate.acquire_offload_batch()
        og.close()
        og.close()  # safe no-op


class TestOpsQaGateCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-W", "error", str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_multi_gate_cli_exit_codes_and_out_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _write_lf(
                root / "base.json",
                json.dumps({"c1_tps": 200.0, "c8_tps": 370.0, "itl_p95_ms": 20.0, "vram_mib": 12877}),
            )
            cand_keep = _write_lf(
                root / "keep.json",
                json.dumps(
                    {
                        "c1_tps": 212.0,
                        "c8_tps": 371.0,
                        "itl_p95_ms": 19.9,
                        "vram_mib": 12877,
                        "greedy_exact": True,
                    }
                ),
            )
            cand_reg = _write_lf(
                root / "reg.json",
                json.dumps({"c1_tps": 250.0, "c8_tps": 390.0, "itl_p95_ms": 20.6, "greedy_exact": True}),
            )
            cand_noise = _write_lf(
                root / "noise.json",
                json.dumps({"c1_tps": 202.2, "c8_tps": 370.0, "itl_p95_ms": 20.0, "greedy_exact": True}),
            )
            cand_nan = _write_lf(root / "nan.json", '{"c1_tps": NaN, "c8_tps": 370.0, "itl_p95_ms": 20.0}')

            out_keep = root / "reports" / "keep_report.json"
            p_keep = self._run_cli(
                "multi-gate",
                "--baseline", str(base),
                "--candidate", str(cand_keep),
                "--max-vram-delta-mib", "0",
                "--require-greedy-exact",
                "--out", str(out_keep),
            )
            self.assertEqual(p_keep.returncode, 0, p_keep.stderr)
            self.assertEqual(p_keep.stderr, "")
            raw_out = out_keep.read_bytes()
            self.assertNotIn(b"\r\n", raw_out)
            rep_keep = json.loads(raw_out.decode("utf-8"))
            self.assertEqual(rep_keep["verdict"], "KEEP")
            self.assertEqual(rep_keep, json.loads(p_keep.stdout))

            p_reg = self._run_cli("multi-gate", "--baseline", str(base), "--candidate", str(cand_reg))
            self.assertEqual(p_reg.returncode, 1, p_reg.stderr)
            self.assertEqual(json.loads(p_reg.stdout)["verdict"], "REJECT_REGRESSION")

            p_noise = self._run_cli("multi-gate", "--baseline", str(base), "--candidate", str(cand_noise))
            self.assertEqual(p_noise.returncode, 2, p_noise.stderr)
            self.assertEqual(json.loads(p_noise.stdout)["verdict"], "NOISE_REJECT")

            p_nan = self._run_cli("multi-gate", "--baseline", str(base), "--candidate", str(cand_nan))
            self.assertEqual(p_nan.returncode, 3, p_nan.stderr)
            self.assertEqual(json.loads(p_nan.stdout)["verdict"], "INVALID_INPUT")

    def test_quantum_sim_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "qsim.json"
            proc = self._run_cli(
                "quantum-sim",
                "--context-k", "10.5",
                "--sampling",
                "--far-kv",
                "--run-copy-gate-sim",
                "--max-peer-streak", "4",
                "--out", str(out_path),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stderr, "")
            raw = out_path.read_bytes()
            self.assertNotIn(b"\r\n", raw)
            data = json.loads(raw.decode("utf-8"))
            self.assertEqual(data["scope"], "offline_policy_simulator")
            self.assertTrue(data["passed"])
            self.assertTrue(data["simulation"]["all_finished"])
            self.assertTrue(data["copy_engine_gate"]["fairness_ok"])
            self.assertLessEqual(data["copy_engine_gate"]["stats"]["max_observed_peer_streak"], 4)


if __name__ == "__main__":
    unittest.main()
