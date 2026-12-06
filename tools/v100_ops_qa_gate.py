#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""V100 Silicon-Ops Preflight, Forced-Decode KLD, SSE Gap & HF Model-Card QA Gate.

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
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
