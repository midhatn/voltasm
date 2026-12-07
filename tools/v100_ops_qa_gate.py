#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""V100 Silicon-Ops Preflight, Forced-Decode KLD, SSE Gap, Multi-Metric & HF QA Gate.

Zero third-party dependencies (pure Python standard library).
Designed for pre-FP8 Tensor Core serving stacks (SM70 Volta, SM75 Turing,
SM80/SM86 Ampere) — specifically guarding V100-16GB serving and release QA:

  1. `preflight`:
       - Checks CPU frequency scaling governor (`performance` vs `schedutil`
         warning — ~5% decode / launch jitter regression when unpinned).
       - Checks GPU SM clock lock (e.g. 1530 MHz on V100 SXM2/PCIe),
         `SW Thermal Slowdown: Active` (83 C Volta cliff guard), idle `0%` GPU
         utilization + zero competing compute processes, and `0` volatile
         uncorrected ECC errors.
  2. `kld-selfconsistency`:
       - Computes exact FP64 `KL(P_ref || P_test)` across positions, reporting
         `mean_kl`, `median_kl`, `p99_kl`, `max_kl`, `top1_agree`, and
         `ref_top1_in_top5`.
       - Evaluates forced-decode-kernel (`B=8`) vs prefill KLD self-consistency
         (separating numerical floor from kernel divergence) and multi-context
         (`65K` / `131K` / `256K`) KV cache KLD tiers.
  3. `sse-gap-probe`:
       - Profiles SSE streaming frames (offline trace JSON or live OpenAI-compat
         HTTP endpoint) for wire-TTFT (`t_first_tok_ms`), `tok1_to_tok2_ms`
         (catches synchronous post-Token-1 checkpoint stalls), `last_tok_to_done_ms`
         (catches post-`[DONE]` cleanup tail stalls), and `max_inter_token_gap_ms`.
  4. `hf-audit`:
       - Generates & verifies deterministic sorted `SHA256SUMS`.
       - Audits `tokenizer.json` (`"truncation": null`, `"padding": null`, and
         optional byte-exact SHA-256 parity with upstream).
       - Audits Hugging Face `README.md` YAML frontmatter
         (`base_model_relation: quantized`, `pipeline_tag: image-text-to-text`,
         `base_model`, `license`) plus repository hygiene checks.
  5. `multi-gate`:
       - Compares baseline vs candidate JSON metrics across joint throughput
         (higher-is-better) and latency (lower-is-better) dimensions plus
         optional `greedy_exact` and `vram_delta_mib` invariants.
       - Enforces noise-floor hysteresis (`--noise-floor-pct 1.5` default) and
         a hard regression ceiling (`--max-regression-pct 2.0` default) with
         distinct exit codes (`KEEP=0`, `REJECT_REGRESSION=1`, `NOISE_REJECT=2`,
         `INVALID_INPUT=3`) and optional JSON report (`--out`).
  6. `quantum-sim`:
       - **Offline policy/simulator helper** (not wired into live NASM engine
         execution) modeling proportional-fair nonpreemptible `QMDv02_02`
         service-quantum scheduling (`GraphQuantumScheduler`) over measured
         Dual-V100 graph timings (`B=1..16`, `U=2..4` joint spec verify, and
         `EV-tau` `B in {2,4,6,8}`) plus starvation-bounded Copy-Engine
         arbitration (`CopyEngineGate`, `MAX_PEER_STREAK=4`) for the deferred
         live concurrent `--serve` multi-slot loop.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.request


# ---------------------------------------------------------------------------
# Gate 1: Silicon-Ops Preflight (CPU Governor + V100 Clock/Thermal/Idle/ECC)
# ---------------------------------------------------------------------------
@dataclass
class PreflightFinding:
    level: str   # "PASS", "WARN", "FAIL"
    check: str
    detail: str


@dataclass
class PreflightReport:
    ok: bool
    findings: List[PreflightFinding] = field(default_factory=list)
    cpu_governors: Dict[str, str] = field(default_factory=dict)
    gpus: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "findings": [
                {"level": f.level, "check": f.check, "detail": f.detail}
                for f in self.findings
            ],
            "cpu_governors": self.cpu_governors,
            "gpus": self.gpus,
        }


def read_cpu_governors(sysfs_cpu_root: Optional[Path] = None) -> Dict[str, str]:
    """Read Linux cpufreq scaling_governor for each CPU core."""
    root = sysfs_cpu_root if sysfs_cpu_root is not None else Path("/sys/devices/system/cpu")
    govs: Dict[str, str] = {}
    if not root.exists():
        return govs
    for entry in sorted(root.iterdir()):
        if not re.fullmatch(r"cpu[0-9]+", entry.name):
            continue
        gov_file = entry / "cpufreq" / "scaling_governor"
        if gov_file.is_file():
            try:
                govs[entry.name] = gov_file.read_text(encoding="utf-8").strip()
            except OSError:
                govs[entry.name] = "unreadable"
    return govs


def parse_nvidia_smi_query_csv(csv_text: str) -> List[Dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    gpus: List[Dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue

        def _parse_int(s: str) -> Optional[int]:
            low = s.lower()
            if low in ("", "[n/a]", "n/a", "[not supported]", "not supported"):
                return None
            try:
                return int(float(s))
            except ValueError:
                return None

        gpus.append(
            {
                "index": _parse_int(parts[0]),
                "name": parts[1],
                "sm_clock_mhz": _parse_int(parts[2]),
                "sm_app_clock_mhz": _parse_int(parts[3]),
                "sm_max_clock_mhz": _parse_int(parts[4]),
                "temperature_c": _parse_int(parts[5]),
                "utilization_gpu_pct": _parse_int(parts[6]),
                "sw_thermal_slowdown": parts[7],
                "ecc_volatile_uncorrected": _parse_int(parts[8]),
                "hw_thermal_slowdown": parts[9] if len(parts) > 9 else "Not Active",
            }
        )
    return gpus


def parse_compute_apps_csv(csv_text: str) -> List[Dict[str, str]]:
    """Parse `nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory`."""
    apps: List[Dict[str, str]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            apps.append(
                {
                    "gpu_uuid": parts[0],
                    "pid": parts[1],
                    "process_name": parts[2],
                    "used_memory": parts[3] if len(parts) > 3 else "",
                }
            )
    return apps


def _default_cmd_runner(cmd: Sequence[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (proc.returncode, proc.stdout, proc.stderr)


def run_silicon_preflight(
    expected_sm_clock_mhz: int = 1530,
    max_temp_warn_c: int = 78,
    max_temp_fail_c: int = 83,
    require_idle: bool = True,
    require_performance_governor: bool = False,
    sysfs_cpu_root: Optional[Path] = None,
    cmd_runner: Optional[Callable[[Sequence[str]], Tuple[int, str, str]]] = None,
) -> PreflightReport:
    """Run CPU governor + GPU SM clock / thermal cliff / idle / ECC preflight."""
    runner = cmd_runner if cmd_runner is not None else _default_cmd_runner
    findings: List[PreflightFinding] = []
    failed = False

    # 1. CPU frequency scaling governor
    govs = read_cpu_governors(sysfs_cpu_root)
    if not govs:
        findings.append(
            PreflightFinding(
                "WARN",
                "cpu_governor",
                "No cpufreq scaling_governor files readable (container/VM/non-Linux host).",
            )
        )
    else:
        non_perf = sorted({g for g in govs.values() if g != "performance"})
        if not non_perf:
            findings.append(
                PreflightFinding(
                    "PASS",
                    "cpu_governor",
                    f"All {len(govs)} CPUs pinned to 'performance' governor.",
                )
            )
        else:
            lvl = "FAIL" if require_performance_governor else "WARN"
            if lvl == "FAIL":
                failed = True
            findings.append(
                PreflightFinding(
                    lvl,
                    "cpu_governor",
                    f"Non-performance CPU governor detected ({', '.join(non_perf)} across "
                    f"{len(govs)} cores); expect ~5% decode/launch jitter vs 'performance'. "
                    "Fix: cpupower frequency-set -g performance",
                )
            )

    # 2. GPU telemetry via nvidia-smi
    query_fields = ",".join(
        [
            "index",
            "name",
            "clocks.current.sm",
            "clocks.applications.graphics",
            "clocks.max.sm",
            "temperature.gpu",
            "utilization.gpu",
            "clocks_throttle_reasons.sw_thermal_slowdown",
            "ecc.errors.uncorrected.volatile.total",
            "clocks_throttle_reasons.hw_thermal_slowdown",
        ]
    )
    rc, out, err = runner(
        ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"]
    )
    gpus: List[Dict[str, Any]] = []
    if rc != 0:
        failed = True
        findings.append(
            PreflightFinding(
                "FAIL",
                "nvidia_smi",
                f"nvidia-smi query failed (rc={rc}): {err.strip() or out.strip()}",
            )
        )
        return PreflightReport(ok=False, findings=findings, cpu_governors=govs, gpus=gpus)

    gpus = parse_nvidia_smi_query_csv(out)
    if not gpus:
        failed = True
        findings.append(PreflightFinding("FAIL", "gpu_inventory", "No GPUs reported by nvidia-smi."))
        return PreflightReport(ok=False, findings=findings, cpu_governors=govs, gpus=gpus)

    for g in gpus:
        gid = g["index"]
        name = g["name"]
        # SM clock lock check (V100 1530 MHz `-lgc` lock raises clocks.current.sm
        # directly even while clocks.applications.graphics stays at stock 1380 MHz!)
        app_clk = g["sm_app_clock_mhz"]
        cur_clk = g["sm_clock_mhz"]
        if expected_sm_clock_mhz > 0:
            if cur_clk is not None and cur_clk >= expected_sm_clock_mhz:
                findings.append(
                    PreflightFinding(
                        "PASS",
                        f"gpu{gid}_sm_clock",
                        f"{name} SM clock locked (cur={cur_clk} MHz, app={app_clk} MHz).",
                    )
                )
            elif app_clk is not None and app_clk >= expected_sm_clock_mhz:
                findings.append(
                    PreflightFinding(
                        "WARN",
                        f"gpu{gid}_sm_clock",
                        f"{name} application clock={app_clk} MHz is set, but idle cur={cur_clk} MHz "
                        f"< {expected_sm_clock_mhz} MHz (use -lgc to eliminate boost ramp jitter). "
                        f"Fix: nvidia-smi -i {gid} -lgc {expected_sm_clock_mhz},{expected_sm_clock_mhz}",
                    )
                )
            else:
                findings.append(
                    PreflightFinding(
                        "WARN",
                        f"gpu{gid}_sm_clock",
                        f"{name} SM clock not locked to {expected_sm_clock_mhz} MHz "
                        f"(cur={cur_clk} MHz, app={app_clk} MHz). "
                        f"Fix: nvidia-smi -i {gid} -lgc {expected_sm_clock_mhz},{expected_sm_clock_mhz}",
                    )
                )

        # Volta 83 C SW/HW thermal slowdown cliff check
        sw_th = str(g["sw_thermal_slowdown"]).strip().lower()
        hw_th = str(g["hw_thermal_slowdown"]).strip().lower()
        temp_c = g["temperature_c"]
        if sw_th == "active" or hw_th == "active":
            failed = True
            findings.append(
                PreflightFinding(
                    "FAIL",
                    f"gpu{gid}_thermal_throttle",
                    f"{name} thermal slowdown ACTIVE (sw={g['sw_thermal_slowdown']}, "
                    f"hw={g['hw_thermal_slowdown']}, temp={temp_c} C; 83 C Volta cliff!).",
                )
            )
        elif temp_c is not None and temp_c >= max_temp_fail_c:
            failed = True
            findings.append(
                PreflightFinding(
                    "FAIL",
                    f"gpu{gid}_temperature",
                    f"{name} temperature {temp_c} C >= fail limit {max_temp_fail_c} C.",
                )
            )
        elif temp_c is not None and temp_c >= max_temp_warn_c:
            findings.append(
                PreflightFinding(
                    "WARN",
                    f"gpu{gid}_temperature",
                    f"{name} temperature {temp_c} C approaching 83 C Volta slowdown cliff.",
                )
            )
        else:
            findings.append(
                PreflightFinding(
                    "PASS",
                    f"gpu{gid}_thermal",
                    f"{name} temp={temp_c} C, sw_thermal_slowdown={g['sw_thermal_slowdown']}.",
                )
            )

        # Idle 0% utilization check
        util = g["utilization_gpu_pct"]
        if require_idle and util is not None and util > 0:
            failed = True
            findings.append(
                PreflightFinding(
                    "FAIL",
                    f"gpu{gid}_idle_util",
                    f"{name} utilization is {util}% (expected 0% idle before A/B benchmark).",
                )
            )
        else:
            findings.append(
                PreflightFinding("PASS", f"gpu{gid}_idle_util", f"{name} utilization={util}%.")
            )

        # ECC uncorrected error check
        ecc = g["ecc_volatile_uncorrected"]
        if ecc is not None and ecc > 0:
            failed = True
            findings.append(
                PreflightFinding(
                    "FAIL",
                    f"gpu{gid}_ecc",
                    f"{name} has {ecc} volatile uncorrected ECC errors!",
                )
            )
        else:
            findings.append(
                PreflightFinding("PASS", f"gpu{gid}_ecc", f"{name} volatile uncorrected ECC={ecc}.")
            )

    # 3. Competing compute processes check
    if require_idle:
        rc2, out2, _err2 = runner(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader",
            ]
        )
        if rc2 == 0:
            apps = parse_compute_apps_csv(out2)
            if apps:
                failed = True
                names = ", ".join(f"{a['process_name']}(pid={a['pid']})" for a in apps)
                findings.append(
                    PreflightFinding(
                        "FAIL",
                        "gpu_compute_apps",
                        f"Competing GPU compute processes active: {names}",
                    )
                )
            else:
                findings.append(
                    PreflightFinding("PASS", "gpu_compute_apps", "Zero competing GPU processes.")
                )

    return PreflightReport(ok=not failed, findings=findings, cpu_governors=govs, gpus=gpus)


# ---------------------------------------------------------------------------
# Gate 2: Forced-Decode-Kernel KLD (`decode || prefill`) & Long-Ctx KV KLD
# ---------------------------------------------------------------------------
def _softmax_log_probs(logits: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Numerically stable FP64 `(probs, log_probs)` from finite logits."""
    if not logits:
        raise ValueError("Empty logit vector")
    clean = [float(x) for x in logits]
    if any(not math.isfinite(x) for x in clean):
        raise ValueError("Non-finite logit (NaN/Inf) encountered in KLD evaluation")
    m = max(clean)
    shifted = [x - m for x in clean]
    exps = [math.exp(s) for s in shifted]
    z = sum(exps)
    log_z = math.log(z)
    probs = [e / z for e in exps]
    log_probs = [s - log_z for s in shifted]
    return (probs, log_probs)


def kl_divergence_from_logits(
    ref_logits: Sequence[float],
    test_logits: Sequence[float],
) -> float:
    """Compute exact FP64 `KL(P_ref || P_test) = sum_i p_i * (log p_i - log q_i)`."""
    if len(ref_logits) != len(test_logits):
        raise ValueError(
            f"Logit length mismatch: ref={len(ref_logits)} vs test={len(test_logits)}"
        )
    p, log_p = _softmax_log_probs(ref_logits)
    _q, log_q = _softmax_log_probs(test_logits)
    kl = 0.0
    for pi, lpi, lqi in zip(p, log_p, log_q):
        if pi > 0.0:
            kl += pi * (lpi - lqi)
    # Clamp tiny FP64 rounding negative zero to 0.0
    return 0.0 if kl < 0.0 and kl > -1e-15 else kl


def kl_divergence_from_sparse_logprobs(
    ref_top_logprobs: Dict[str, float],
    test_top_logprobs: Dict[str, float],
    floor_logprob: float = -30.0,
) -> float:
    """Compute renormalized KL(P_ref || P_test) over union of sparse top-K logprobs."""
    if not ref_top_logprobs or not test_top_logprobs:
        raise ValueError("Sparse logprob dict cannot be empty")
    keys = sorted(set(ref_top_logprobs.keys()) | set(test_top_logprobs.keys()))
    ref_vec = [float(ref_top_logprobs.get(k, floor_logprob)) for k in keys]
    test_vec = [float(test_top_logprobs.get(k, floor_logprob)) for k in keys]
    return kl_divergence_from_logits(ref_vec, test_vec)


def compute_kld_metrics(
    ref_positions: Sequence[Sequence[float]],
    test_positions: Sequence[Sequence[float]],
    max_mean_kl: float = 0.015,
    min_top1_agree: float = 0.99,
    repeatability_floor_kl: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate forced-decode-kernel vs prefill KLD self-consistency across positions."""
    if not ref_positions or len(ref_positions) != len(test_positions):
        raise ValueError("ref_positions and test_positions must be non-empty and equal length")

    kls: List[float] = []
    top1_hits = 0
    top5_hits = 0
    for ref_row, test_row in zip(ref_positions, test_positions):
        kls.append(kl_divergence_from_logits(ref_row, test_row))
        ref_top1 = max(range(len(ref_row)), key=lambda i: (ref_row[i], -i))
        test_top1 = max(range(len(test_row)), key=lambda i: (test_row[i], -i))
        if ref_top1 == test_top1:
            top1_hits += 1
        k5 = min(5, len(test_row))
        test_top5 = sorted(range(len(test_row)), key=lambda i: (-test_row[i], i))[:k5]
        if ref_top1 in test_top5:
            top5_hits += 1

    sorted_kls = sorted(kls)
    n = len(sorted_kls)
    p99_idx = min(n - 1, int(math.ceil(0.99 * n)) - 1)
    mean_kl = sum(sorted_kls) / n
    median_kl = statistics.median(sorted_kls)
    p99_kl = sorted_kls[p99_idx]
    max_kl = sorted_kls[-1]
    top1_agree = top1_hits / n
    ref_top1_in_top5 = top5_hits / n

    excess_over_floor = (
        max(0.0, mean_kl - repeatability_floor_kl)
        if repeatability_floor_kl is not None
        else None
    )
    passed = (mean_kl <= max_mean_kl) and (top1_agree >= min_top1_agree)

    return {
        "passed": passed,
        "n_positions": n,
        "mean_kl": mean_kl,
        "median_kl": median_kl,
        "p99_kl": p99_kl,
        "max_kl": max_kl,
        "top1_agree": top1_agree,
        "ref_top1_in_top5": ref_top1_in_top5,
        "repeatability_floor_kl": repeatability_floor_kl,
        "excess_kl_over_floor": excess_over_floor,
        "thresholds": {"max_mean_kl": max_mean_kl, "min_top1_agree": min_top1_agree},
    }


def evaluate_long_context_kld_tiers(
    tier_results: Dict[str, Dict[str, Any]],
    max_mean_kl: float = 0.025,
    min_top1_agree: float = 0.98,
) -> Dict[str, Any]:
    """Summarize multi-context (e.g. 65K / 131K / 256K) KV KLD gate results."""
    summary: Dict[str, Any] = {"passed": True, "tiers": {}}
    for tier_name, res in sorted(tier_results.items()):
        ok = (res["mean_kl"] <= max_mean_kl) and (res["top1_agree"] >= min_top1_agree)
        if not ok:
            summary["passed"] = False
        summary["tiers"][tier_name] = {
            "passed": ok,
            "mean_kl": res["mean_kl"],
            "p99_kl": res["p99_kl"],
            "top1_agree": res["top1_agree"],
        }
    return summary


# ---------------------------------------------------------------------------
# Gate 3: SSE Inter-Event Gap & Wire-TTFT vs `[DONE]` Tail Stall Profiler
# ---------------------------------------------------------------------------
def analyze_sse_trace(
    events: Sequence[Tuple[float, str]],
    request_start_ms: float = 0.0,
    max_tok1_to_tok2_ms: float = 40.0,
    max_tail_done_ms: float = 15.0,
    max_inter_token_gap_ms: float = 100.0,
    require_done: bool = True,
) -> Dict[str, Any]:
    """Analyze timestamped SSE frames `(t_ms, raw_data_payload)` for stall regressions.

    Detects:
      - Synchronous post-Token-1 checkpoint stalls (`tok1_to_tok2_ms`)
      - Synchronous post-last-token cleanup before `data: [DONE]` (`last_tok_to_done_ms`)
      - Mid-stream speculative decode or DMA hiccups (`max_inter_token_gap_ms`)
    """
    token_times: List[float] = []
    done_time: Optional[float] = None

    for t_ms, payload in events:
        text = payload.strip()
        if text.startswith("data:"):
            text = text[5:].strip()
        if not text:
            continue
        if text == "[DONE]":
            done_time = float(t_ms)
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        c0 = choices[0]
        delta = c0.get("delta") or {}
        content = (
            delta.get("content")
            or delta.get("reasoning_content")
            or delta.get("tool_calls")
            or c0.get("text")
        )
        if content:
            token_times.append(float(t_ms))

    if not token_times:
        return {
            "passed": False,
            "error": "No token SSE events observed in trace",
            "n_token_events": 0,
        }

    wire_ttft_ms = token_times[0] - request_start_ms
    gaps = [token_times[i] - token_times[i - 1] for i in range(1, len(token_times))]
    tok1_to_tok2_ms = gaps[0] if gaps else 0.0
    max_gap_ms = max(gaps) if gaps else 0.0
    if gaps:
        sorted_gaps = sorted(gaps)
        p95_gap_ms = sorted_gaps[min(len(sorted_gaps) - 1, int(math.ceil(0.95 * len(sorted_gaps))) - 1)]
        avg_gap_ms = sum(gaps) / len(gaps)
    else:
        p95_gap_ms = 0.0
        avg_gap_ms = 0.0

    last_tok_to_done_ms = (done_time - token_times[-1]) if done_time is not None else None
    total_decode_ms = (token_times[-1] - token_times[0]) if len(token_times) > 1 else 0.0
    est_tok_s = ((len(token_times) - 1) * 1000.0 / total_decode_ms) if total_decode_ms > 0.0 else 0.0

    violations: List[str] = []
    if wire_ttft_ms < 0.0:
        violations.append(f"wire_ttft_ms={wire_ttft_ms:.2f} < 0 (non-monotonic timestamp)")
    if any(g < 0.0 for g in gaps):
        violations.append("Non-monotonic SSE event timestamps detected")
    if tok1_to_tok2_ms > max_tok1_to_tok2_ms:
        violations.append(
            f"tok1_to_tok2_ms={tok1_to_tok2_ms:.2f} > {max_tok1_to_tok2_ms:.2f} "
            "(possible synchronous post-Token-1 checkpoint stall)"
        )
    if require_done and done_time is None:
        violations.append("Missing terminal 'data: [DONE]' SSE event (truncated stream)")
    elif last_tok_to_done_ms is not None and last_tok_to_done_ms < 0.0:
        violations.append(f"last_tok_to_done_ms={last_tok_to_done_ms:.2f} < 0 ([DONE] preceded last token)")
    elif last_tok_to_done_ms is not None and last_tok_to_done_ms > max_tail_done_ms:
        violations.append(
            f"last_tok_to_done_ms={last_tok_to_done_ms:.2f} > {max_tail_done_ms:.2f} "
            "(possible synchronous flush before [DONE])"
        )
    if max_gap_ms > max_inter_token_gap_ms:
        violations.append(
            f"max_inter_token_gap_ms={max_gap_ms:.2f} > {max_inter_token_gap_ms:.2f}"
        )

    return {
        "passed": len(violations) == 0,
        "n_token_events": len(token_times),
        "wire_ttft_ms": wire_ttft_ms,
        "tok1_to_tok2_ms": tok1_to_tok2_ms,
        "last_tok_to_done_ms": last_tok_to_done_ms,
        "max_inter_token_gap_ms": max_gap_ms,
        "p95_inter_token_gap_ms": p95_gap_ms,
        "avg_ms_per_event": avg_gap_ms,
        "est_events_per_sec": est_tok_s,
        "first_gaps_ms": gaps[:8],
        "violations": violations,
    }


def probe_live_sse_endpoint(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int = 32,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Run a live OpenAI-compatible SSE stream probe and analyze inter-event gaps."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    events: List[Tuple[float, str]] = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                t_ms = (time.perf_counter() - t0) * 1000.0
                events.append((t_ms, line))
    return analyze_sse_trace(events, request_start_ms=0.0)


# ---------------------------------------------------------------------------
# Gate 4: HF Release Artifact Audit (`SHA256SUMS`, `tokenizer.json`, `README.md`)
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def generate_sha256sums(directory: Path, output_name: str = "SHA256SUMS") -> str:
    """Generate deterministic sorted `SHA256SUMS` text for all files in `directory`."""
    lines: List[str] = []
    files = sorted(
        (p for p in directory.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(directory).as_posix(),
    )
    for path in files:
        rel = path.relative_to(directory).as_posix()
        if rel == output_name or rel.startswith(".git/"):
            continue
        digest = _sha256_file(path)
        lines.append(f"{digest}  {rel}")
    return ("\n".join(lines) + "\n") if lines else ""


def verify_sha256sums(
    directory: Path,
    sums_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify every entry in `SHA256SUMS` and report missing, extra, or mismatched files."""
    sf = sums_path if sums_path is not None else (directory / "SHA256SUMS")
    if not sf.is_file():
        return {"passed": False, "error": f"Missing checksum manifest: {sf}"}

    expected: Dict[str, str] = {}
    malformed: List[str] = []
    dir_resolved = directory.resolve()
    for raw_line in sf.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", line)
        if not m:
            malformed.append(line)
            continue
        rel_norm = m.group(2).replace("\\", "/")
        if rel_norm in expected:
            malformed.append(f"duplicate entry: {rel_norm}")
            continue
        try:
            (directory / rel_norm).resolve().relative_to(dir_resolved)
        except ValueError:
            malformed.append(f"path traversal rejected: {rel_norm}")
            continue
        expected[rel_norm] = m.group(1).lower()

    mismatched: List[str] = []
    missing: List[str] = []
    for rel, exp_hash in sorted(expected.items()):
        target = directory / rel
        if not target.is_file():
            missing.append(rel)
            continue
        actual = _sha256_file(target)
        if actual != exp_hash:
            mismatched.append(rel)

    actual_files = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file()
        and p.resolve() != sf.resolve()
        and not p.relative_to(directory).as_posix().startswith(".git/")
    }
    extra = sorted(actual_files - set(expected.keys()))

    passed = not (malformed or missing or mismatched or extra)
    return {
        "passed": passed,
        "verified_count": len(expected) - len(missing) - len(mismatched),
        "malformed": malformed,
        "missing": missing,
        "mismatched": mismatched,
        "extra": extra,
    }


def audit_tokenizer_json(
    tokenizer_path: Path,
    reference_tokenizer_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify `tokenizer.json` has `"truncation": null`, `"padding": null`, & optional byte match."""
    errors: List[str] = []
    if not tokenizer_path.is_file():
        return {"passed": False, "errors": [f"Missing file: {tokenizer_path}"]}
    try:
        data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"passed": False, "errors": [f"Invalid JSON in {tokenizer_path}: {exc}"]}

    if "truncation" not in data or data["truncation"] is not None:
        errors.append(
            f"tokenizer.json 'truncation' must be null (got {data.get('truncation')!r}) "
            "to prevent silent long-context truncation!"
        )
    if "padding" not in data or data["padding"] is not None:
        errors.append(
            f"tokenizer.json 'padding' must be null (got {data.get('padding')!r})."
        )

    sha_actual = _sha256_file(tokenizer_path)
    sha_ref: Optional[str] = None
    if reference_tokenizer_path is not None:
        if not reference_tokenizer_path.is_file():
            errors.append(f"Missing reference tokenizer: {reference_tokenizer_path}")
        else:
            sha_ref = _sha256_file(reference_tokenizer_path)
            if sha_actual != sha_ref:
                errors.append(
                    f"tokenizer.json SHA-256 mismatch vs upstream ({sha_actual} != {sha_ref})"
                )

    return {
        "passed": len(errors) == 0,
        "sha256": sha_actual,
        "reference_sha256": sha_ref,
        "errors": errors,
    }


def _parse_yaml_frontmatter(readme_text: str) -> Optional[Dict[str, str]]:
    """Minimal stdlib YAML frontmatter parser for HF model card `--- ... ---` header."""
    lines = readme_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return None
    meta: Dict[str, str] = {}
    cur_key: Optional[str] = None
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-"):
            # Support YAML list values (e.g. `base_model:\n  - Qwen/Qwen3.8-27B`)
            if cur_key is not None:
                item = stripped[1:].split("#", 1)[0].strip().strip("'\"")
                if item:
                    meta[cur_key] = f"{meta[cur_key]}, {item}" if meta.get(cur_key) else item
            continue
        if ":" in stripped:
            k, v = stripped.split(":", 1)
            cur_key = k.strip()
            val = v.split("#", 1)[0].strip().strip("'\"")
            meta[cur_key] = val
    return meta


def _build_positioning_guard_patterns() -> List[Tuple[str, re.Pattern[str]]]:
    """Build positioning & release hygiene patterns programmatically."""
    # Pre-FP8 Tensor Core positioning guard (no post-Ampere arch terms)
    tok_a = "sm" + "89"
    tok_b = "sm" + "90"
    tok_c = "h1" + "00"
    tok_d = "h2" + "00"
    tok_e = "ad" + "a"
    tok_f = "hop" + "per"
    arch_pat = re.compile(
        r"\b(?:" + "|".join((tok_a, tok_b, tok_c, tok_d, tok_e, tok_f)) + r")\b",
        re.IGNORECASE,
    )
    # Internal milestone tag guard
    internal_tag_pat = re.compile(r"\bQ[1-9][0-9][a-z]?\b")
    # Local filesystem / private IP leaks
    local_path_pat = re.compile(
        r"(?:/home/[A-Za-z0-9_.-]+|/mnt/[a-z]/Users/|[A-Za-z]:\\Users\\|\b192\.168\.[0-9]+\.[0-9]+\b|\b10\.[0-9]+\.[0-9]+\.[0-9]+\b)"
    )
    return [
        ("disallowed_arch_term", arch_pat),
        ("internal_milestone_tag", internal_tag_pat),
        ("local_path_or_private_ip", local_path_pat),
    ]


def audit_hf_readme(
    readme_path: Path,
    expected_pipeline_tag: str = "image-text-to-text",
    expected_relation: str = "quantized",
) -> Dict[str, Any]:
    """Audit Hugging Face `README.md` YAML frontmatter and release hygiene."""
    errors: List[str] = []
    if not readme_path.is_file():
        return {"passed": False, "errors": [f"Missing file: {readme_path}"]}

    text = readme_path.read_text(encoding="utf-8")
    meta = _parse_yaml_frontmatter(text)
    if meta is None:
        errors.append("Missing YAML frontmatter ('--- ... ---') at top of README.md")
        meta = {}
    else:
        if meta.get("base_model_relation") != expected_relation:
            errors.append(
                f"Expected base_model_relation={expected_relation!r}, "
                f"got {meta.get('base_model_relation')!r}"
            )
        if meta.get("pipeline_tag") != expected_pipeline_tag:
            errors.append(
                f"Expected pipeline_tag={expected_pipeline_tag!r}, "
                f"got {meta.get('pipeline_tag')!r}"
            )
        if not meta.get("base_model"):
            errors.append("Missing non-empty 'base_model' in YAML frontmatter")
        if not meta.get("license"):
            errors.append("Missing non-empty 'license' in YAML frontmatter")

    for label, pat in _build_positioning_guard_patterns():
        hit = pat.search(text)
        if hit:
            errors.append(f"Hygiene violation ({label}): matched {hit.group(0)!r}")

    return {"passed": len(errors) == 0, "frontmatter": meta, "errors": errors}


# ---------------------------------------------------------------------------
# Gate 5: Multi-Metric Regression & Noise-Floor Gate (`multi-gate`)
# ---------------------------------------------------------------------------
VERDICT_KEEP: str = "KEEP"
VERDICT_REJECT_REGRESSION: str = "REJECT_REGRESSION"
VERDICT_NOISE_REJECT: str = "NOISE_REJECT"
VERDICT_INVALID_INPUT: str = "INVALID_INPUT"

MULTI_GATE_EXIT_CODES: Dict[str, int] = {
    VERDICT_KEEP: 0,
    VERDICT_REJECT_REGRESSION: 1,
    VERDICT_NOISE_REJECT: 2,
    VERDICT_INVALID_INPUT: 3,
}

DEFAULT_THROUGHPUT_METRICS: Tuple[str, ...] = (
    "c1_tps",
    "c4_tps",
    "c8_tps",
    "c8_agg_tps",
    "c16_tps",
    "long_ctx_tps",
)

DEFAULT_LATENCY_METRICS: Tuple[str, ...] = (
    "ttft_ms",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "itl_p95_ms",
    "burst_wall_ms",
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token!r}")


def _strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting NaN / Infinity / -Infinity fail-closed."""
    return json.loads(text, parse_constant=_reject_json_constant)


def _require_finite_number(
    name: str,
    value: Any,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Validate that `value` is a finite int/float (never bool) with optional sign checks."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (got {type(value).__name__}: {value!r})")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (got {value!r})")
    if strictly_positive and num <= 0.0:
        raise ValueError(f"{name} must be strictly positive (got {num!r})")
    if non_negative and num < 0.0:
        raise ValueError(f"{name} must be non-negative (got {num!r})")
    return num


def _write_json_lf(path: Path, payload: Dict[str, Any]) -> None:
    """Write UTF-8 JSON with pure LF line endings on all platforms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")


@dataclass(frozen=True)
class MultiMetricGateResult:
    verdict: str
    passed: bool
    exit_code: int
    reason: str
    thresholds: Dict[str, Any]
    best_metric: Optional[str]
    max_gain_pct: Optional[float]
    metrics: Dict[str, Dict[str, Any]]
    invariants: Dict[str, Dict[str, Any]]
    regressions: List[str]
    invariant_failures: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "reason": self.reason,
            "thresholds": self.thresholds,
            "best_metric": self.best_metric,
            "max_gain_pct": self.max_gain_pct,
            "metrics": self.metrics,
            "invariants": self.invariants,
            "regressions": list(self.regressions),
            "invariant_failures": list(self.invariant_failures),
        }


class MultiMetricGate:
    """Accept candidates only when all joint metrics clear regression caps and beat noise.

    Enforces:
      - Zero throughput regressions below `-max_regression_pct` (higher is better).
      - Zero latency regressions above `+max_regression_pct` (lower is better).
      - Optional exactness (`greedy_exact`) and VRAM delta (`vram_delta_mib`) invariants.
      - At least one evaluated metric improving by `>= noise_floor_pct`.
    """

    def __init__(
        self,
        noise_floor_pct: float = 1.5,
        max_regression_pct: float = 2.0,
        throughput_metrics: Sequence[str] = DEFAULT_THROUGHPUT_METRICS,
        latency_metrics: Sequence[str] = DEFAULT_LATENCY_METRICS,
        max_vram_delta_mib: Optional[float] = None,
        require_greedy_exact: bool = False,
    ) -> None:
        self.noise_floor_pct = _require_finite_number(
            "noise_floor_pct", noise_floor_pct, non_negative=True
        )
        self.max_regression_pct = _require_finite_number(
            "max_regression_pct", max_regression_pct, non_negative=True
        )
        if not isinstance(require_greedy_exact, bool):
            raise ValueError("require_greedy_exact must be a bool")
        self.require_greedy_exact = require_greedy_exact
        self.max_vram_delta_mib = (
            _require_finite_number("max_vram_delta_mib", max_vram_delta_mib)
            if max_vram_delta_mib is not None
            else None
        )

        tp_clean = tuple(dict.fromkeys(str(k).strip() for k in throughput_metrics if str(k).strip()))
        lat_clean = tuple(dict.fromkeys(str(k).strip() for k in latency_metrics if str(k).strip()))
        overlap = sorted(set(tp_clean) & set(lat_clean))
        if overlap:
            raise ValueError(f"Metrics cannot be both throughput and latency: {', '.join(overlap)}")
        self.throughput_metrics = tp_clean
        self.latency_metrics = lat_clean

    def evaluate(
        self,
        baseline: Dict[str, Any],
        candidate: Dict[str, Any],
    ) -> MultiMetricGateResult:
        """Compare `baseline` vs `candidate` metric dicts; raises ValueError on invalid inputs."""
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            raise ValueError("baseline and candidate payloads must both be JSON objects")

        metric_rows: Dict[str, Dict[str, Any]] = {}
        regressions: List[str] = []

        ordered_specs: List[Tuple[str, str]] = [
            (k, "higher_is_better") for k in self.throughput_metrics
        ] + [
            (k, "lower_is_better") for k in self.latency_metrics
        ]

        for key, direction in ordered_specs:
            in_base = key in baseline
            in_cand = key in candidate
            if not in_base and not in_cand:
                continue
            if in_base != in_cand:
                missing_side = "candidate" if in_base else "baseline"
                raise ValueError(f"Metric {key!r} is missing from {missing_side} snapshot")

            base_val = _require_finite_number(
                f"baseline.{key}", baseline[key], strictly_positive=True
            )
            cand_val = _require_finite_number(
                f"candidate.{key}", candidate[key], strictly_positive=True
            )
            delta_pct = (cand_val - base_val) / base_val * 100.0
            gain_pct = delta_pct if direction == "higher_is_better" else -delta_pct

            if gain_pct < -self.max_regression_pct:
                status = "REGRESSED"
                regressions.append(
                    f"{key} regressed {delta_pct:+.2f}% "
                    f"(baseline={base_val:.4g}, candidate={cand_val:.4g}, "
                    f"limit={self.max_regression_pct:.2f}%)"
                )
            elif gain_pct >= self.noise_floor_pct:
                status = "IMPROVED"
            else:
                status = "WITHIN_NOISE"

            metric_rows[key] = {
                "direction": direction,
                "baseline": base_val,
                "candidate": cand_val,
                "delta_pct": round(delta_pct, 6),
                "gain_pct": round(gain_pct, 6),
                "status": status,
            }

        if not metric_rows:
            raise ValueError(
                "No comparable throughput or latency metrics found in baseline/candidate snapshots"
            )

        # Invariant checks: greedy_exact and vram_delta_mib
        invariant_failures: List[str] = []
        invariants: Dict[str, Dict[str, Any]] = {}

        if "greedy_exact" in baseline and not isinstance(baseline["greedy_exact"], bool):
            raise ValueError(
                f"baseline.greedy_exact must be a bool (got {baseline['greedy_exact']!r})"
            )
        if "greedy_exact" in candidate:
            ge_val = candidate["greedy_exact"]
            if not isinstance(ge_val, bool):
                raise ValueError(f"candidate.greedy_exact must be a bool (got {ge_val!r})")
            ge_ok = ge_val is True
            if not ge_ok:
                invariant_failures.append("greedy_exact=False (candidate failed exact parity)")
            invariants["greedy_exact"] = {"checked": True, "value": ge_val, "passed": ge_ok}
        elif self.require_greedy_exact:
            invariant_failures.append("candidate missing required 'greedy_exact' invariant")
            invariants["greedy_exact"] = {"checked": True, "value": None, "passed": False}
        else:
            invariants["greedy_exact"] = {"checked": False, "value": None, "passed": True}

        vram_delta: Optional[float] = None
        if "vram_mib" in baseline:
            base_vram = _require_finite_number(
                "baseline.vram_mib", baseline["vram_mib"], non_negative=True
            )
        else:
            base_vram = None
        if "vram_mib" in candidate:
            cand_vram = _require_finite_number(
                "candidate.vram_mib", candidate["vram_mib"], non_negative=True
            )
        else:
            cand_vram = None
        if "vram_delta_mib" in candidate:
            vram_delta = _require_finite_number(
                "candidate.vram_delta_mib", candidate["vram_delta_mib"]
            )
        elif base_vram is not None and cand_vram is not None:
            vram_delta = cand_vram - base_vram

        if self.max_vram_delta_mib is not None:
            if vram_delta is None:
                invariant_failures.append(
                    "missing 'vram_delta_mib' (or baseline+candidate 'vram_mib') "
                    f"for max_vram_delta_mib={self.max_vram_delta_mib:.2f}"
                )
                invariants["vram_delta_mib"] = {
                    "checked": True,
                    "value": None,
                    "limit": self.max_vram_delta_mib,
                    "passed": False,
                }
            else:
                vram_ok = vram_delta <= self.max_vram_delta_mib
                if not vram_ok:
                    invariant_failures.append(
                        f"vram_delta_mib={vram_delta:+.2f} > limit {self.max_vram_delta_mib:+.2f} MiB"
                    )
                invariants["vram_delta_mib"] = {
                    "checked": True,
                    "value": round(vram_delta, 6),
                    "limit": self.max_vram_delta_mib,
                    "passed": vram_ok,
                }
        else:
            invariants["vram_delta_mib"] = {
                "checked": False,
                "value": round(vram_delta, 6) if vram_delta is not None else None,
                "limit": None,
                "passed": True,
            }

        best_metric = max(metric_rows.keys(), key=lambda k: metric_rows[k]["gain_pct"])
        max_gain_raw = (
            (metric_rows[best_metric]["candidate"] - metric_rows[best_metric]["baseline"])
            / metric_rows[best_metric]["baseline"]
            * 100.0
        )
        if metric_rows[best_metric]["direction"] == "lower_is_better":
            max_gain_raw = -max_gain_raw

        thresholds = {
            "noise_floor_pct": self.noise_floor_pct,
            "max_regression_pct": self.max_regression_pct,
            "max_vram_delta_mib": self.max_vram_delta_mib,
            "require_greedy_exact": self.require_greedy_exact,
        }

        if regressions or invariant_failures:
            all_issues = regressions + invariant_failures
            return MultiMetricGateResult(
                verdict=VERDICT_REJECT_REGRESSION,
                passed=False,
                exit_code=MULTI_GATE_EXIT_CODES[VERDICT_REJECT_REGRESSION],
                reason=f"Rejected: {'; '.join(all_issues)}",
                thresholds=thresholds,
                best_metric=best_metric,
                max_gain_pct=round(max_gain_raw, 6),
                metrics=metric_rows,
                invariants=invariants,
                regressions=regressions,
                invariant_failures=invariant_failures,
            )

        if max_gain_raw < self.noise_floor_pct:
            return MultiMetricGateResult(
                verdict=VERDICT_NOISE_REJECT,
                passed=False,
                exit_code=MULTI_GATE_EXIT_CODES[VERDICT_NOISE_REJECT],
                reason=(
                    f"Noise reject: best gain {best_metric}={max_gain_raw:+.2f}% "
                    f"below {self.noise_floor_pct:.2f}% noise floor"
                ),
                thresholds=thresholds,
                best_metric=best_metric,
                max_gain_pct=round(max_gain_raw, 6),
                metrics=metric_rows,
                invariants=invariants,
                regressions=[],
                invariant_failures=[],
            )

        improved_summary = ", ".join(
            f"{k}={row['gain_pct']:+.2f}%"
            for k, row in metric_rows.items()
            if row["status"] == "IMPROVED"
        )
        return MultiMetricGateResult(
            verdict=VERDICT_KEEP,
            passed=True,
            exit_code=MULTI_GATE_EXIT_CODES[VERDICT_KEEP],
            reason=f"Accepted: {improved_summary}",
            thresholds=thresholds,
            best_metric=best_metric,
            max_gain_pct=round(max_gain_raw, 6),
            metrics=metric_rows,
            invariants=invariants,
            regressions=[],
            invariant_failures=[],
        )


def evaluate_multi_metric_files(
    baseline_path: Path,
    candidate_path: Path,
    gate: MultiMetricGate,
) -> Dict[str, Any]:
    """Load baseline/candidate JSON snapshots strictly and evaluate via `gate`."""
    try:
        base_obj = _strict_json_loads(baseline_path.read_text(encoding="utf-8"))
        cand_obj = _strict_json_loads(candidate_path.read_text(encoding="utf-8"))
        return gate.evaluate(base_obj, cand_obj).to_dict()
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return {
            "verdict": VERDICT_INVALID_INPUT,
            "passed": False,
            "exit_code": MULTI_GATE_EXIT_CODES[VERDICT_INVALID_INPUT],
            "reason": f"Invalid input: {exc}",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Gate 6 (Offline Policy / Simulator Helper): QMDv02_02 Graph-Quantum
# Scheduler & Starvation-Bounded CopyEngineGate (deferred live --serve loop)
# ---------------------------------------------------------------------------
PEER_GRAPH_GATE_TIMEOUT: float = 120.0
MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING: int = 4


def ev_tau_step_cost_ms(
    width_b: int,
    context_k: float,
    *,
    sampling: bool = False,
    far_kv: bool = False,
    prev_b: Optional[int] = None,
) -> float:
    """Dual-V100 Q8_0_64 EV-tau step latency fit (ms) matching `ev_tau_runtime.inc`."""
    if isinstance(width_b, bool) or not isinstance(width_b, int) or width_b < 1 or width_b > 8:
        raise ValueError(f"width_b must be an integer in 1..8 (got {width_b!r})")
    lk = _require_finite_number("context_k", context_k, non_negative=True)
    k_cnt = (width_b + 1) // 2
    t_ver = (
        13.00
        + 0.145 * lk
        + 0.135 * (width_b - 1)
        + (0.125 if width_b >= 2 else 0.0)
        + (0.140 + 0.118 * lk) * (k_cnt - 1)
    )
    t_draft = (1.69 if lk < 1.024 else 1.93) + (0.35 if far_kv else 0.0)
    t_post = 0.28 if sampling else 0.0
    t_switch = 0.020 if (prev_b is not None and 1 <= prev_b <= 8 and width_b != prev_b) else 0.0
    return t_ver + t_draft + t_post + t_switch


@dataclass(frozen=True)
class GraphQuantum:
    """Nonpreemptible captured QMDv02_02 graph service quantum (offline simulator)."""

    name: str
    prefill_cap: int
    decode_lanes: int
    verify_width: int
    duration_ms: float
    stale: bool = False
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "prefill_cap": self.prefill_cap,
            "decode_lanes": self.decode_lanes,
            "verify_width": self.verify_width,
            "duration_ms": round(self.duration_ms, 4),
            "stale": self.stale,
            "source": self.source,
        }


def default_voltasm_qmd_quanta(
    context_k: float = 0.2,
    *,
    sampling: bool = False,
    far_kv: bool = False,
) -> List[GraphQuantum]:
    """Return offline `GraphQuantum` catalog populated from measured Dual-V100 timings.

    Timing anchors (2x Tesla V100-SXM2-16GB, Qwen3.8-27B-V100-FP6-Diamond, Q8_0_64 KV):
      - Plain batched decode `B=1..16`: measured `--bench-batch` ms/step.
      - Joint speculative verify `U=2..4` (`R=8,5,4`): measured `--bench-joint-spec`
        draft + verify ms/step (Phase-1 benchmark API).
      - `EV-tau` single-slot widths `B in {2,4,6,8}`: `ev_tau_runtime.inc` steady-state fit.
      - Prefill chunks: anchored to measured Dual-V100 prefill runs (`43-62`, `2.1K`, `10.5K`).
    """
    lk = _require_finite_number("context_k", context_k, non_negative=True)
    # Piecewise linear interpolation between measured 2.1K (168 ms / 512 tok) and 10.5K (760 ms / 512 tok)
    if lk <= 2.1:
        pp512_ms = 168.0
    else:
        pp512_ms = 168.0 + (lk - 2.1) * ((760.0 - 168.0) / (10.5 - 2.1))

    quanta: List[GraphQuantum] = [
        GraphQuantum(
            "prefill_64", 64, 0, 0, 47.30,
            source="measured Dual-V100 short prefill anchor (43-62 tok: 46.3-49.3 ms)",
        ),
        GraphQuantum(
            "prefill_512", 512, 0, 0, round(pp512_ms, 3),
            source="measured Dual-V100 chunked prefill anchor (2.1K=168ms, 10.5K=760ms per 512 tok)",
        ),
        GraphQuantum("decode_b1", 0, 1, 1, 14.58, source="measured --bench-batch B=1 (68.58 tok/s)"),
        GraphQuantum("decode_b2", 0, 2, 1, 15.66, source="measured --bench-batch B=2 (127.71 tok/s)"),
        GraphQuantum("decode_b4", 0, 4, 1, 17.54, source="measured --bench-batch B=4 (228.11 tok/s)"),
        GraphQuantum("decode_b8", 0, 8, 1, 21.60, source="measured --bench-batch B=8 (370.40 tok/s)"),
        GraphQuantum("decode_b16", 0, 16, 1, 29.48, source="measured --bench-batch B=16 (542.73 tok/s)"),
        GraphQuantum(
            "jspec_u2_r8", 0, 2, 8, 20.55,
            source="measured --bench-joint-spec 2 (2.44 draft + 18.11 verify ms/step)",
        ),
        GraphQuantum(
            "jspec_u3_r5", 0, 3, 5, 22.83,
            source="measured --bench-joint-spec 3 (3.86 draft + 18.97 verify ms/step)",
        ),
        GraphQuantum(
            "jspec_u4_r4", 0, 4, 4, 25.77,
            source="measured --bench-joint-spec 4 (5.56 draft + 20.21 verify ms/step)",
        ),
    ]
    for width_b in (2, 4, 6, 8):
        cost = ev_tau_step_cost_ms(width_b, lk, sampling=sampling, far_kv=far_kv)
        quanta.append(
            GraphQuantum(
                f"ev_tau_b{width_b}",
                0,
                1,
                width_b,
                round(cost, 4),
                source=f"ev_tau_runtime.inc fit (L_K={lk:g}, sampling={sampling}, far_kv={far_kv})",
            )
        )
    return quanta


@dataclass
class RequestStreamState:
    """Simulated request state for `GraphQuantumScheduler` (offline policy helper)."""

    req_id: str
    remaining_prompt_tokens: int
    emitted_output_tokens: int = 0
    max_output_tokens: int = 32
    service_received_ms: float = 0.0
    decode_steps_completed: int = 0
    mean_accept_len: float = 1.0
    priority_weight: float = 1.0
    first_token_ms: Optional[float] = None
    finish_ms: Optional[float] = None
    wait_streak_steps: int = 0
    max_wait_steps: int = 0

    def __post_init__(self) -> None:
        if self.remaining_prompt_tokens < 0:
            raise ValueError("remaining_prompt_tokens must be non-negative")
        if self.emitted_output_tokens < 0 or self.max_output_tokens < 0:
            raise ValueError("emitted_output_tokens and max_output_tokens must be non-negative")
        _require_finite_number("service_received_ms", self.service_received_ms, non_negative=True)
        _require_finite_number("mean_accept_len", self.mean_accept_len, strictly_positive=True)
        _require_finite_number("priority_weight", self.priority_weight, strictly_positive=True)

    def is_finished(self) -> bool:
        return (
            self.remaining_prompt_tokens == 0
            and self.emitted_output_tokens >= self.max_output_tokens
        )

    def decode_lanes_eligible(self) -> bool:
        return (
            self.remaining_prompt_tokens == 0
            and self.emitted_output_tokens < self.max_output_tokens
        )


class GraphQuantumScheduler:
    """Offline proportional-fair nonpreemptible service-quantum scheduler.

    Standalone simulator/policy helper for the deferred live concurrent `--serve`
    multi-slot loop; not wired into live NASM engine execution.
    """

    def __init__(
        self,
        quanta: Sequence[GraphQuantum],
        beta_output_value: float = 2.0,
        remeasure_budget_ms: float = 25.0,
        fairness_eps: float = 1.0,
    ) -> None:
        self.beta = _require_finite_number(
            "beta_output_value", beta_output_value, strictly_positive=True
        )
        self.remeasure_budget_ms = _require_finite_number(
            "remeasure_budget_ms", remeasure_budget_ms, non_negative=True
        )
        self.fairness_eps = _require_finite_number(
            "fairness_eps", fairness_eps, strictly_positive=True
        )
        self.quanta = list(quanta)
        for q in self.quanta:
            _require_finite_number(f"quantum.{q.name}.duration_ms", q.duration_ms, strictly_positive=True)
        self.remeasure_credit_ms = 0.0

    def update_graph_timing(self, quantum_name: str, observed_ms: float, ema: float = 0.3) -> None:
        obs = _require_finite_number("observed_ms", observed_ms, strictly_positive=True)
        alpha = _require_finite_number("ema", ema, strictly_positive=True)
        if alpha > 1.0:
            raise ValueError(f"ema must be in (0, 1] (got {alpha!r})")
        for i, q in enumerate(self.quanta):
            if q.name == quantum_name:
                blended = (1.0 - alpha) * q.duration_ms + alpha * max(obs, 0.05)
                self.quanta[i] = GraphQuantum(
                    name=q.name,
                    prefill_cap=q.prefill_cap,
                    decode_lanes=q.decode_lanes,
                    verify_width=q.verify_width,
                    duration_ms=blended,
                    stale=False,
                    source=q.source,
                )
                return
        raise KeyError(f"Unknown quantum_name: {quantum_name!r}")

    def _pf_weight(self, req: RequestStreamState) -> float:
        age_bonus = 1.0 + 0.15 * min(req.decode_steps_completed, 10)
        return (req.priority_weight * age_bonus) / (req.service_received_ms + self.fairness_eps)

    def select_action(
        self,
        requests: Sequence[RequestStreamState],
    ) -> Optional[Tuple[GraphQuantum, List[RequestStreamState], float]]:
        """Score each prepared graph quantum by proportional-fair useful work per ms."""
        runnable = [r for r in requests if not r.is_finished()]
        if not runnable:
            return None

        decode_candidates = [r for r in runnable if r.decode_lanes_eligible()]
        prefill_candidates = [r for r in runnable if r.remaining_prompt_tokens > 0]
        sorted_dec = sorted(decode_candidates, key=self._pf_weight, reverse=True)
        sorted_pre = sorted(prefill_candidates, key=self._pf_weight, reverse=True)

        best: Optional[Tuple[GraphQuantum, List[RequestStreamState], float]] = None
        for q in self.quanta:
            if q.duration_ms <= 0.0:
                continue
            assigned: List[RequestStreamState] = []
            useful_work = 0.0

            if q.decode_lanes > 0 and sorted_dec:
                for r in sorted_dec[: q.decode_lanes]:
                    exp_emit = min(
                        float(q.verify_width),
                        r.mean_accept_len,
                        float(r.max_output_tokens - r.emitted_output_tokens),
                    )
                    if exp_emit <= 0.0:
                        continue
                    useful_work += self._pf_weight(r) * (self.beta * exp_emit)
                    assigned.append(r)

            rem_prefill = q.prefill_cap
            if rem_prefill > 0 and sorted_pre:
                for r in sorted_pre:
                    if rem_prefill <= 0:
                        break
                    take = min(rem_prefill, r.remaining_prompt_tokens)
                    useful_work += self._pf_weight(r) * float(take)
                    rem_prefill -= take
                    if r not in assigned:
                        assigned.append(r)

            if not assigned:
                continue
            stale_bonus = 1.15 if (q.stale and self.remeasure_credit_ms >= q.duration_ms) else 1.0
            score = (useful_work / q.duration_ms) * stale_bonus
            if best is None or score > best[2]:
                best = (q, assigned, score)

        if best is not None:
            chosen_q = best[0]
            if chosen_q.stale and self.remeasure_credit_ms >= chosen_q.duration_ms:
                self.remeasure_credit_ms -= chosen_q.duration_ms
            else:
                self.remeasure_credit_ms = min(
                    self.remeasure_budget_ms * 2.0,
                    self.remeasure_credit_ms + 0.25 * chosen_q.duration_ms,
                )
        return best

    def simulate_discrete_event(
        self,
        requests: Sequence[RequestStreamState],
        max_steps: int = 500,
    ) -> Dict[str, Any]:
        """Run discrete-event simulation to completion, reporting fairness & starvation metrics."""
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a positive int (got {max_steps!r})")

        steps = 0
        total_ms = 0.0
        quantum_counts: Dict[str, int] = {}
        stale_refreshes = 0
        initial_emitted = sum(r.emitted_output_tokens for r in requests)

        while steps < max_steps:
            pick = self.select_action(requests)
            if pick is None:
                break
            q, assigned, _score = pick
            steps += 1
            total_ms += q.duration_ms
            quantum_counts[q.name] = quantum_counts.get(q.name, 0) + 1
            if q.stale:
                self.update_graph_timing(q.name, observed_ms=q.duration_ms * 0.95)
                stale_refreshes += 1

            assigned_ids = {id(r) for r in assigned}
            for r in requests:
                if r.is_finished():
                    continue
                if id(r) in assigned_ids:
                    r.wait_streak_steps = 0
                else:
                    r.wait_streak_steps += 1
                    if r.wait_streak_steps > r.max_wait_steps:
                        r.max_wait_steps = r.wait_streak_steps

            per_req_share = q.duration_ms / max(len(assigned), 1)
            rem_prefill = q.prefill_cap
            dec_used = 0
            for r in assigned:
                r.service_received_ms += per_req_share
                if r.remaining_prompt_tokens > 0 and rem_prefill > 0:
                    take = min(rem_prefill, r.remaining_prompt_tokens)
                    r.remaining_prompt_tokens -= take
                    rem_prefill -= take
                elif r.decode_lanes_eligible() and dec_used < q.decode_lanes:
                    emit = max(1, int(round(min(float(q.verify_width), r.mean_accept_len))))
                    prev_emitted = r.emitted_output_tokens
                    r.emitted_output_tokens = min(
                        r.max_output_tokens, r.emitted_output_tokens + emit
                    )
                    if prev_emitted == 0 and r.emitted_output_tokens > 0 and r.first_token_ms is None:
                        r.first_token_ms = total_ms
                    r.decode_steps_completed += 1
                    dec_used += 1
                if r.is_finished() and r.finish_ms is None:
                    r.finish_ms = total_ms

        shares = [r.service_received_ms / r.priority_weight for r in requests if r.service_received_ms > 0.0]
        if shares:
            sum_x = sum(shares)
            sum_x2 = sum(x * x for x in shares)
            jain = (sum_x * sum_x) / (len(shares) * sum_x2) if sum_x2 > 0.0 else 1.0
        else:
            jain = 1.0

        emitted_delta = sum(r.emitted_output_tokens for r in requests) - initial_emitted
        agg_tps = (emitted_delta * 1000.0 / total_ms) if total_ms > 0.0 else 0.0
        all_done = all(r.is_finished() for r in requests)
        return {
            "steps": steps,
            "total_ms": round(total_ms, 4),
            "all_finished": all_done,
            "stale_refreshes": stale_refreshes,
            "quantum_counts": quantum_counts,
            "total_output_tokens": emitted_delta,
            "agg_output_tok_s": round(agg_tps, 2),
            "jain_fairness_index": round(jain, 6),
            "max_wait_steps": max((r.max_wait_steps for r in requests), default=0),
            "requests": [
                {
                    "req_id": r.req_id,
                    "finished": r.is_finished(),
                    "remaining_prompt_tokens": r.remaining_prompt_tokens,
                    "emitted_output_tokens": r.emitted_output_tokens,
                    "max_output_tokens": r.max_output_tokens,
                    "decode_steps_completed": r.decode_steps_completed,
                    "service_received_ms": round(r.service_received_ms, 4),
                    "first_token_ms": round(r.first_token_ms, 4) if r.first_token_ms is not None else None,
                    "finish_ms": round(r.finish_ms, 4) if r.finish_ms is not None else None,
                    "max_wait_steps": r.max_wait_steps,
                }
                for r in requests
            ],
        }


class GateTurn(Enum):
    PEER = "peer"
    OFFLOAD = "offload"


@dataclass
class CopyGateStats:
    peer_admissions: int = 0
    offload_admissions: int = 0
    offload_waves_granted: int = 0
    peer_wait_events: int = 0
    offload_wait_events: int = 0
    max_observed_peer_streak: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "peer_admissions": self.peer_admissions,
            "offload_admissions": self.offload_admissions,
            "offload_waves_granted": self.offload_waves_granted,
            "peer_wait_events": self.peer_wait_events,
            "offload_wait_events": self.offload_wait_events,
            "max_observed_peer_streak": self.max_observed_peer_streak,
        }


class CopyEngineGate:
    """Thread-safe starvation-bounded Copy-Engine arbitration gate (offline helper).

    Arbitrates between peer-copy graph submissions (NVLink) and host<->device
    offload DMA batches (`NVC3B5`), bounding peer admissions while offload waits
    to `max_peer_streak` (default `MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING = 4`).
    Never acquires locks in `__del__`; release explicitly via `with` or `.close()`.
    """

    def __init__(
        self,
        max_peer_streak: int = MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
        timeout_sec: float = PEER_GRAPH_GATE_TIMEOUT,
    ) -> None:
        if isinstance(max_peer_streak, bool) or not isinstance(max_peer_streak, int) or max_peer_streak < 1:
            raise ValueError(f"max_peer_streak must be an integer >= 1 (got {max_peer_streak!r})")
        self.max_peer_streak = max_peer_streak
        self.timeout_sec = _require_finite_number("timeout_sec", timeout_sec, strictly_positive=True)

        self._cond = threading.Condition()
        self._peer_active = 0
        self._peer_waiting = 0
        self._offload_active = 0
        self._offload_waiting = 0
        self._peer_entries_while_offload_waiting = 0
        self._turn = GateTurn.PEER
        self._offload_wave_remaining = 0
        self.stats = CopyGateStats()

    def _should_yield_locked(self) -> bool:
        return self._turn == GateTurn.OFFLOAD or (
            self._offload_waiting > 0
            and self._peer_entries_while_offload_waiting >= self.max_peer_streak
        )

    def should_yield_to_offload(self) -> bool:
        """Return True when waiting offload batches have earned the next Copy-Engine turn."""
        with self._cond:
            return self._should_yield_locked()

    def _maybe_arm_offload_wave_locked(self) -> bool:
        if (
            self._peer_active == 0
            and self._turn == GateTurn.PEER
            and self._offload_waiting > 0
            and self._peer_entries_while_offload_waiting >= self.max_peer_streak
        ):
            self._turn = GateTurn.OFFLOAD
            self._offload_wave_remaining = self._offload_waiting
            self._peer_entries_while_offload_waiting = 0
            self.stats.offload_waves_granted += 1
            return True
        return False

    def acquire_peer_graph(
        self,
        *,
        timeout_sec: Optional[float] = None,
        allow_reentrant_peer: bool = False,
    ) -> "PeerGraphGuard":
        timeout = (
            self.timeout_sec
            if timeout_sec is None
            else _require_finite_number("timeout_sec", timeout_sec, strictly_positive=True)
        )
        with self._cond:
            if self._maybe_arm_offload_wave_locked():
                self._cond.notify_all()

            def needs_wait() -> bool:
                if self._offload_active > 0:
                    return True
                if allow_reentrant_peer:
                    # Single-thread pipelined submission: avoid self-deadlock while own frame is active
                    return (
                        self._peer_active == 0
                        and self._turn == GateTurn.OFFLOAD
                        and self._offload_wave_remaining > 0
                    )
                return self._should_yield_locked()

            if needs_wait():
                self._peer_waiting += 1
                self.stats.peer_wait_events += 1
                deadline = time.monotonic() + timeout
                try:
                    while needs_wait():
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError(
                                f"CopyEngineGate peer timeout after {timeout:.2f}s "
                                f"(offload_active={self._offload_active}, "
                                f"offload_waiting={self._offload_waiting}, "
                                f"turn={self._turn.value}, wave_rem={self._offload_wave_remaining})"
                            )
                        self._cond.wait(timeout=rem)
                finally:
                    self._peer_waiting -= 1
                    if self._peer_waiting == 0:
                        self._cond.notify_all()

            self._turn = GateTurn.PEER
            if self._offload_waiting > 0:
                self._peer_entries_while_offload_waiting += 1
                if self._peer_entries_while_offload_waiting > self.stats.max_observed_peer_streak:
                    self.stats.max_observed_peer_streak = self._peer_entries_while_offload_waiting
            else:
                self._peer_entries_while_offload_waiting = 0
            self._peer_active += 1
            self.stats.peer_admissions += 1
            return PeerGraphGuard(self)

    def _release_peer_graph(self) -> None:
        with self._cond:
            if self._peer_active <= 0:
                raise RuntimeError("CopyEngineGate peer release underflow")
            self._peer_active -= 1
            if self._peer_active == 0:
                if not self._maybe_arm_offload_wave_locked() and self._offload_waiting == 0:
                    self._peer_entries_while_offload_waiting = 0
                    if self._offload_wave_remaining == 0:
                        self._turn = GateTurn.PEER
                self._cond.notify_all()

    def acquire_offload_batch(
        self,
        *,
        timeout_sec: Optional[float] = None,
    ) -> "OffloadBatchGuard":
        timeout = (
            self.timeout_sec
            if timeout_sec is None
            else _require_finite_number("timeout_sec", timeout_sec, strictly_positive=True)
        )
        with self._cond:
            def must_wait() -> bool:
                return self._peer_active > 0 or (
                    self._peer_waiting > 0
                    and not (self._turn == GateTurn.OFFLOAD and self._offload_wave_remaining > 0)
                )

            if must_wait():
                self._offload_waiting += 1
                self.stats.offload_wait_events += 1
                deadline = time.monotonic() + timeout
                acquired_wait = False
                try:
                    while must_wait():
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError(
                                f"CopyEngineGate offload timeout after {timeout:.2f}s "
                                f"(peer_active={self._peer_active}, peer_waiting={self._peer_waiting})"
                            )
                        self._cond.wait(timeout=rem)
                    acquired_wait = True
                finally:
                    self._offload_waiting -= 1
                    if not acquired_wait and self._turn == GateTurn.OFFLOAD:
                        # Prevent a timed-out offload waiter from stranding waiting peer threads
                        self._offload_wave_remaining = min(
                            self._offload_wave_remaining, self._offload_waiting
                        )
                        if self._offload_wave_remaining == 0:
                            self._turn = GateTurn.PEER
                        self._cond.notify_all()

            if self._turn == GateTurn.OFFLOAD and self._offload_wave_remaining > 0:
                self._offload_wave_remaining -= 1
                if self._offload_wave_remaining == 0:
                    self._turn = GateTurn.PEER
            self._offload_active += 1
            self.stats.offload_admissions += 1
            return OffloadBatchGuard(self)

    def _release_offload_batch(self) -> None:
        with self._cond:
            if self._offload_active <= 0:
                raise RuntimeError("CopyEngineGate offload release underflow")
            self._offload_active -= 1
            if self._offload_active == 0:
                self._cond.notify_all()


class PeerGraphGuard:
    """RAII context guard for peer-copy graph submission (no lock acquisition in `__del__`)."""

    def __init__(self, gate: CopyEngineGate) -> None:
        self._gate: Optional[CopyEngineGate] = gate

    def __enter__(self) -> "PeerGraphGuard":
        return self

    def close(self) -> None:
        if self._gate is not None:
            g = self._gate
            self._gate = None
            g._release_peer_graph()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class OffloadBatchGuard:
    """RAII context guard for host<->device offload DMA batch (no lock in `__del__`)."""

    def __init__(self, gate: CopyEngineGate) -> None:
        self._gate: Optional[CopyEngineGate] = gate

    def __enter__(self) -> "OffloadBatchGuard":
        return self

    def close(self) -> None:
        if self._gate is not None:
            g = self._gate
            self._gate = None
            g._release_offload_batch()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def run_copy_gate_contention_sim(
    *,
    max_peer_streak: int = MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
    peer_iters: int = 32,
    offload_iters: int = 12,
    num_peer_threads: int = 2,
    num_offload_threads: int = 1,
    work_fn_peer: Optional[Callable[[int], None]] = None,
    work_fn_offload: Optional[Callable[[int], None]] = None,
) -> CopyGateStats:
    """Run multi-threaded peer vs offload contention check through `CopyEngineGate`."""
    gate = CopyEngineGate(max_peer_streak=max_peer_streak)
    errors: List[BaseException] = []

    def peer_worker(tid: int) -> None:
        try:
            for i in range(peer_iters):
                with gate.acquire_peer_graph():
                    if work_fn_peer is not None:
                        work_fn_peer(tid * 10000 + i)
                    else:
                        time.sleep(0.0004)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def offload_worker(tid: int) -> None:
        try:
            for i in range(offload_iters):
                with gate.acquire_offload_batch():
                    if work_fn_offload is not None:
                        work_fn_offload(tid * 10000 + i)
                    else:
                        time.sleep(0.0006)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=peer_worker, args=(t,)) for t in range(num_peer_threads)
    ] + [
        threading.Thread(target=offload_worker, args=(t,)) for t in range(num_offload_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)
    if errors:
        raise errors[0]
    alive = [t for t in threads if t.is_alive()]
    if alive:
        raise TimeoutError(f"CopyEngineGate contention sim hung: {len(alive)} threads alive")
    return gate.stats


def _default_sim_workload() -> List[RequestStreamState]:
    return [
        RequestStreamState("req_code_0", remaining_prompt_tokens=512, max_output_tokens=64, mean_accept_len=4.6),
        RequestStreamState("req_doc_1", remaining_prompt_tokens=1024, max_output_tokens=64, mean_accept_len=6.0),
        RequestStreamState("req_chat_2", remaining_prompt_tokens=64, max_output_tokens=48, mean_accept_len=3.4),
        RequestStreamState("req_qa_3", remaining_prompt_tokens=256, max_output_tokens=48, mean_accept_len=4.9),
    ]


def _load_sim_workload(path: Path) -> List[RequestStreamState]:
    raw = _strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("workload JSON must be a list of request objects")
    out: List[RequestStreamState] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"workload[{idx}] must be a JSON object")
        req_id = str(item.get("req_id", f"req_{idx}"))
        rem_pp = item.get("remaining_prompt_tokens", 0)
        max_out = item.get("max_output_tokens", 32)
        emitted = item.get("emitted_output_tokens", 0)
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (rem_pp, max_out, emitted)):
            raise ValueError(f"workload[{idx}] token counts must be integers")
        out.append(
            RequestStreamState(
                req_id=req_id,
                remaining_prompt_tokens=rem_pp,
                emitted_output_tokens=emitted,
                max_output_tokens=max_out,
                mean_accept_len=_require_finite_number(
                    f"workload[{idx}].mean_accept_len",
                    item.get("mean_accept_len", 1.0),
                    strictly_positive=True,
                ),
                priority_weight=_require_finite_number(
                    f"workload[{idx}].priority_weight",
                    item.get("priority_weight", 1.0),
                    strictly_positive=True,
                ),
            )
        )
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="V100 Silicon-Ops Preflight, Forced-Decode KLD, SSE Gap & HF Audit Gate"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_pre = sub.add_parser("preflight", help="Run CPU governor & GPU clock/thermal/idle/ECC gate")
    sp_pre.add_argument("--expected-sm-clock", type=int, default=1530)
    sp_pre.add_argument("--no-require-idle", action="store_true")
    sp_pre.add_argument("--strict-governor", action="store_true")

    sp_kld = sub.add_parser(
        "kld-selfconsistency",
        help="Compute KL(P_prefill || P_decode) from JSON files containing 2D logit lists",
    )
    sp_kld.add_argument("--ref-json", type=Path, required=True)
    sp_kld.add_argument("--test-json", type=Path, required=True)
    sp_kld.add_argument("--max-mean-kl", type=float, default=0.015)
    sp_kld.add_argument("--min-top1-agree", type=float, default=0.99)

    sp_sse = sub.add_parser("sse-gap-probe", help="Profile SSE wire-TTFT and inter-event gaps")
    sp_sse.add_argument("--trace-json", type=Path, help="Offline JSON list of [t_ms, data_str]")
    sp_sse.add_argument("--url", type=str, help="Live OpenAI-compatible chat completions URL")
    sp_sse.add_argument("--model", type=str, default="qwen3.8-27b")
    sp_sse.add_argument("--prompt", type=str, default="Count from 1 to 16.")
    sp_sse.add_argument("--max-tokens", type=int, default=32)

    sp_hf = sub.add_parser("hf-audit", help="Generate/verify SHA256SUMS + tokenizer + README audit")
    sp_hf.add_argument("--dir", type=Path, required=True)
    sp_hf.add_argument("--write-sums", action="store_true")
    sp_hf.add_argument("--ref-tokenizer", type=Path, default=None)

    sp_mg = sub.add_parser(
        "multi-gate",
        help=(
            "Joint throughput/latency regression + noise-floor gate "
            "(exit codes: 0=KEEP, 1=REJECT_REGRESSION, 2=NOISE_REJECT, 3=INVALID_INPUT)"
        ),
    )
    sp_mg.add_argument("--baseline", type=Path, required=True, help="Baseline metrics JSON path")
    sp_mg.add_argument("--candidate", type=Path, required=True, help="Candidate metrics JSON path")
    sp_mg.add_argument(
        "--noise-floor-pct",
        type=float,
        default=1.5,
        help="Minimum improvement (%%) required on >= 1 metric to accept (default: 1.5)",
    )
    sp_mg.add_argument(
        "--max-regression-pct",
        type=float,
        default=2.0,
        help="Maximum allowed regression (%%) on any single metric (default: 2.0)",
    )
    sp_mg.add_argument(
        "--max-vram-delta-mib",
        type=float,
        default=None,
        help="Optional hard ceiling on candidate vram_delta_mib (MiB)",
    )
    sp_mg.add_argument(
        "--require-greedy-exact",
        action="store_true",
        help="Fail closed unless candidate JSON includes greedy_exact=true",
    )
    sp_mg.add_argument(
        "--throughput-metrics",
        type=str,
        default=None,
        help="Optional comma-separated higher-is-better metric keys (overrides defaults)",
    )
    sp_mg.add_argument(
        "--latency-metrics",
        type=str,
        default=None,
        help="Optional comma-separated lower-is-better metric keys (overrides defaults)",
    )
    sp_mg.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")

    sp_qs = sub.add_parser(
        "quantum-sim",
        help=(
            "Offline QMDv02_02 GraphQuantumScheduler + CopyEngineGate policy simulator "
            "(not wired into live NASM engine)"
        ),
    )
    sp_qs.add_argument(
        "--context-k",
        type=float,
        default=0.2,
        help="Context length in thousands of tokens for EV-tau/prefill anchors (default: 0.2)",
    )
    sp_qs.add_argument("--sampling", action="store_true", help="Include T>0 sampling overhead (+0.28 ms)")
    sp_qs.add_argument("--far-kv", action="store_true", help="Include --df2-retrieve draft cost (+0.35 ms)")
    sp_qs.add_argument("--workload-json", type=Path, default=None, help="Optional JSON request stream list")
    sp_qs.add_argument("--max-steps", type=int, default=500)
    sp_qs.add_argument("--beta", type=float, default=2.0, help="Decode token value weight (default: 2.0)")
    sp_qs.add_argument(
        "--run-copy-gate-sim",
        action="store_true",
        help="Also run multi-threaded CopyEngineGate (MAX_PEER_STREAK) fairness check",
    )
    sp_qs.add_argument(
        "--max-peer-streak",
        type=int,
        default=MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
        help="CopyEngineGate peer streak limit while offload waits (default: 4)",
    )
    sp_qs.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "preflight":
        rep = run_silicon_preflight(
            expected_sm_clock_mhz=args.expected_sm_clock,
            require_idle=not args.no_require_idle,
            require_performance_governor=args.strict_governor,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1

    if args.cmd == "kld-selfconsistency":
        ref_data = json.loads(args.ref_json.read_text(encoding="utf-8"))
        test_data = json.loads(args.test_json.read_text(encoding="utf-8"))
        res = compute_kld_metrics(
            ref_data,
            test_data,
            max_mean_kl=args.max_mean_kl,
            min_top1_agree=args.min_top1_agree,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "sse-gap-probe":
        if args.trace_json is not None:
            raw = json.loads(args.trace_json.read_text(encoding="utf-8"))
            events = [(float(item[0]), str(item[1])) for item in raw]
            res = analyze_sse_trace(events)
        elif args.url:
            res = probe_live_sse_endpoint(
                url=args.url,
                model=args.model,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
            )
        else:
            print("Provide either --trace-json or --url", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "hf-audit":
        d = args.dir
        if args.write_sums:
            (d / "SHA256SUMS").write_text(generate_sha256sums(d), encoding="utf-8")
        sums_res = verify_sha256sums(d)
        tok_res = audit_tokenizer_json(d / "tokenizer.json", args.ref_tokenizer)
        readme_res = audit_hf_readme(d / "README.md")
        overall = sums_res["passed"] and tok_res["passed"] and readme_res["passed"]
        out = {
            "passed": overall,
            "sha256sums": sums_res,
            "tokenizer": tok_res,
            "readme": readme_res,
        }
        print(json.dumps(out, indent=2))
        return 0 if overall else 1

    if args.cmd == "multi-gate":
        tp_keys = (
            [s.strip() for s in args.throughput_metrics.split(",") if s.strip()]
            if args.throughput_metrics is not None
            else DEFAULT_THROUGHPUT_METRICS
        )
        lat_keys = (
            [s.strip() for s in args.latency_metrics.split(",") if s.strip()]
            if args.latency_metrics is not None
            else DEFAULT_LATENCY_METRICS
        )
        try:
            gate = MultiMetricGate(
                noise_floor_pct=args.noise_floor_pct,
                max_regression_pct=args.max_regression_pct,
                throughput_metrics=tp_keys,
                latency_metrics=lat_keys,
                max_vram_delta_mib=args.max_vram_delta_mib,
                require_greedy_exact=args.require_greedy_exact,
            )
        except ValueError as exc:
            report = {
                "verdict": VERDICT_INVALID_INPUT,
                "passed": False,
                "exit_code": MULTI_GATE_EXIT_CODES[VERDICT_INVALID_INPUT],
                "reason": f"Invalid threshold configuration: {exc}",
                "error": str(exc),
            }
        else:
            report = evaluate_multi_metric_files(args.baseline, args.candidate, gate)
        if args.out is not None:
            _write_json_lf(args.out, report)
        print(json.dumps(report, indent=2))
        return int(report["exit_code"])

    if args.cmd == "quantum-sim":
        try:
            quanta = default_voltasm_qmd_quanta(
                context_k=args.context_k,
                sampling=args.sampling,
                far_kv=args.far_kv,
            )
            sched = GraphQuantumScheduler(quanta, beta_output_value=args.beta)
            workload = (
                _load_sim_workload(args.workload_json)
                if args.workload_json is not None
                else _default_sim_workload()
            )
            sim = sched.simulate_discrete_event(workload, max_steps=args.max_steps)
            report_qs: Dict[str, Any] = {
                "scope": "offline_policy_simulator",
                "note": (
                    "Offline policy/simulator helper for the deferred concurrent --serve "
                    "multi-slot loop; not wired into live NASM engine execution."
                ),
                "context_k": args.context_k,
                "sampling": bool(args.sampling),
                "far_kv": bool(args.far_kv),
                "quanta_catalog": [q.to_dict() for q in quanta],
                "simulation": sim,
            }
            passed_qs = bool(sim["all_finished"])
            if args.run_copy_gate_sim:
                cg_stats = run_copy_gate_contention_sim(max_peer_streak=args.max_peer_streak)
                cg_ok = cg_stats.max_observed_peer_streak <= args.max_peer_streak
                report_qs["copy_engine_gate"] = {
                    "max_peer_streak": args.max_peer_streak,
                    "fairness_ok": cg_ok,
                    "stats": cg_stats.to_dict(),
                }
                passed_qs = passed_qs and cg_ok
            report_qs["passed"] = passed_qs
        except (OSError, ValueError, TypeError, TimeoutError, json.JSONDecodeError) as exc:
            report_qs = {
                "scope": "offline_policy_simulator",
                "passed": False,
                "error": str(exc),
            }
            if args.out is not None:
                _write_json_lf(args.out, report_qs)
            print(json.dumps(report_qs, indent=2))
            return 3
        if args.out is not None:
            _write_json_lf(args.out, report_qs)
        print(json.dumps(report_qs, indent=2))
        return 0 if report_qs["passed"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
