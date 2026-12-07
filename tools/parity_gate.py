#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Clean-room distributional parity, boundary, null-control, provenance, and I-PRP gate.

Pure Python 3.10+ standard library (zero third-party dependencies, zero network,
zero GPU required). Designed for pre-FP8 Tensor Core (SM70/SM75/SM80/SM86)
quantization, sparse-attention, and KV-cache regression gating.

Subcommands:
  compare-logits       Distributional parity gate over paired logit matrices
                       (forward KL in nats, JS divergence, top-1, confident
                       top-1 at p_ref >= 0.80, max-abs drift, cosine, 4-gram rep).
  compare-runs         Paired evaluation-report parity gate (verdicts, extracted
                       answer agreement, raw hashes, 4-gram repetition delta,
                       McNemar exact p-value, optional embedded logits).
  gen-boundary-suite   Deterministic 3-bucket chunk-boundary recall generator
                       around C-2, C-1, C, C+1, C+2 (none / mid_answer / in_prompt).
  score-boundary-suite Exact word-boundary code/fact scorer broken down by bucket.
  null-gate            Fail-closed null-hypothesis control gate requiring strict
                       improvement over null control on compressed buckets and
                       non-increasing validation NLL when supplied.
  freeze-manifest      Canonical SHA-256 provenance manifest pinning file digests,
                       metadata, sorted boolean verdicts, and text/token hashes.
  verify-manifest      Offline replay verifier reporting exact file or item drift.
  iprp-polish          Discrete elite-set Iterative Path-Relinking Polish helper
                       (arXiv:2611.33766) with strict monotonic acceptance.
  --self-test          Run built-in zero-GPU verification suite.

Exit codes:
  0  PASS / VERIFIED
  1  REJECT / MISMATCH (regression or gate violation)
  2  INVALID_INPUT (malformed JSON, NaN/Inf, empty overlap, bad arguments)
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0.0"

EXIT_PASS = 0
EXIT_REJECT = 1
EXIT_INVALID = 2

BOUNDARY_BUCKETS: Tuple[str, ...] = ("none", "mid_answer", "in_prompt")
COMPRESSED_BUCKETS: Tuple[str, ...] = ("mid_answer", "in_prompt")


# =============================================================================
# Shared Validation, Canonical JSON & Pure-LF I/O Helpers
# =============================================================================

def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_float_vector(vec: Any, label: str) -> List[float]:
    if not isinstance(vec, (list, tuple)) or len(vec) == 0:
        raise ValueError(f"{label} must be a non-empty list of finite numbers")
    out: List[float] = []
    for idx, val in enumerate(vec):
        if not _is_finite_number(val):
            raise ValueError(f"{label}[{idx}] is not a finite number: {val!r}")
        out.append(float(val))
    return out


def _canonical_json_bytes(obj: Any) -> bytes:
    """Serialize deterministically for cross-platform SHA-256 stability."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="strict")).hexdigest()


def _sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _write_lf_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(normalized)


def _write_lf_json(path: Path, obj: Any) -> None:
    payload = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    _write_lf_text(path, payload)


def _load_json_strict(path: Path) -> Any:
    def _bad_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad_const)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def mcnemar_exact_pvalue(wins_b: int, losses_c: int) -> float:
    """Exact two-sided binomial McNemar p-value computed in log space."""
    if wins_b < 0 or losses_c < 0:
        raise ValueError("McNemar counts must be non-negative")
    n = wins_b + losses_c
    if n == 0:
        return 1.0
    k = min(wins_b, losses_c)
    if 2 * k == n:
        return 1.0
    log_half = -math.log(2.0)
    lg_n = math.lgamma(n + 1)
    terms = [lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half for i in range(k + 1)]
    top = max(terms)
    tail = math.exp(top) * sum(math.exp(t - top) for t in terms)
    return min(1.0, 2.0 * tail)


# =============================================================================
# 1. Distributional Parity Gate (epsilon_A)
# =============================================================================

def log_softmax(logits: Sequence[float]) -> List[float]:
    """Numerically stable log-softmax returning natural-log probabilities."""
    vals = _validate_float_vector(logits, "logits")
    m = max(vals)
    shifted = [v - m for v in vals]
    lse = m + math.log(sum(math.exp(s) for s in shifted))
    return [v - lse for v in vals]


def softmax(logits: Sequence[float]) -> List[float]:
    """Numerically stable softmax distribution."""
    return [math.exp(lp) for lp in log_softmax(logits)]


def kl_divergence_logits(ref_logits: Sequence[float], cand_logits: Sequence[float]) -> float:
    """Forward KL divergence D_KL(p_ref || p_cand) in nats."""
    lp_ref = log_softmax(ref_logits)
    lp_cand = log_softmax(cand_logits)
    if len(lp_ref) != len(lp_cand):
        raise ValueError(f"Vocab mismatch: ref={len(lp_ref)} vs cand={len(lp_cand)}")
    total = 0.0
    for lr, lc in zip(lp_ref, lp_cand):
        pr = math.exp(lr)
        if pr > 0.0:
            total += pr * (lr - lc)
    return max(0.0, total)


def js_divergence_logits(ref_logits: Sequence[float], cand_logits: Sequence[float]) -> float:
    """Symmetric Jensen-Shannon divergence JS(p_ref || p_cand) in nats."""
    lp_ref = log_softmax(ref_logits)
    lp_cand = log_softmax(cand_logits)
    if len(lp_ref) != len(lp_cand):
        raise ValueError(f"Vocab mismatch: ref={len(lp_ref)} vs cand={len(lp_cand)}")
    total = 0.0
    for lr, lc in zip(lp_ref, lp_cand):
        pr = math.exp(lr)
        pc = math.exp(lc)
        pm = 0.5 * (pr + pc)
        if pm <= 0.0:
            continue
        lm = math.log(pm)
        if pr > 0.0:
            total += 0.5 * pr * (lr - lm)
        if pc > 0.0:
            total += 0.5 * pc * (lc - lm)
    return max(0.0, total)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length finite vectors."""
    va = _validate_float_vector(a, "vec_a")
    vb = _validate_float_vector(b, "vec_b")
    if len(va) != len(vb):
        raise ValueError(f"Length mismatch: {len(va)} vs {len(vb)}")
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _argmax_lowest_tie(vec: Sequence[float]) -> int:
    best_i = 0
    best_v = vec[0]
    for i in range(1, len(vec)):
        if vec[i] > best_v:
            best_v = vec[i]
            best_i = i
    return best_i


_WORD_TOK_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def ngram_repetition_rate(seq: Any, n: int = 4) -> float:
    """Compute duplicate n-gram ratio: ``1 - unique(n-grams) / total(n-grams)``.

    Accepts either a text string (tokenized into word/punctuation symbols) or
    any sequence of hashable items (e.g., integer token IDs). Returns ``0.0``
    when the sequence contains fewer than ``n`` tokens.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if isinstance(seq, str):
        tokens: Sequence[Any] = _WORD_TOK_RE.findall(seq.lower())
    elif isinstance(seq, (list, tuple)):
        tokens = seq
    else:
        raise ValueError(f"Unsupported sequence type for repetition rate: {type(seq).__name__}")
    total = len(tokens) - n + 1
    if total <= 0:
        return 0.0
    seen = {tuple(tokens[i : i + n]) for i in range(total)}
    return max(0.0, min(1.0, 1.0 - (len(seen) / total)))


def mean_ngram_repetition_rate(sequences: Sequence[Any], n: int = 4) -> float:
    """Compute token-weighted pooled duplicate n-gram rate across sequences."""
    if not sequences:
        return 0.0
    total_grams = 0
    dup_grams = 0
    for seq in sequences:
        if isinstance(seq, str):
            tokens: Sequence[Any] = _WORD_TOK_RE.findall(seq.lower())
        elif isinstance(seq, (list, tuple)):
            tokens = seq
        else:
            raise ValueError(f"Unsupported sequence type: {type(seq).__name__}")
        cnt = len(tokens) - n + 1
        if cnt <= 0:
            continue
        uniq = len({tuple(tokens[i : i + n]) for i in range(cnt)})
        total_grams += cnt
        dup_grams += cnt - uniq
    return (dup_grams / total_grams) if total_grams > 0 else 0.0


def evaluate_logit_parity(
    ref_logits: Sequence[Sequence[float]],
    cand_logits: Sequence[Sequence[float]],
    *,
    ref_sequences: Optional[Sequence[Any]] = None,
    cand_sequences: Optional[Sequence[Any]] = None,
    max_kl: float = 0.02,
    min_top1: float = 0.98,
    min_conf_top1: float = 0.995,
    conf_threshold: float = 0.80,
    max_rep4_delta: float = 0.01,
    max_js: Optional[float] = None,
    max_abs_drift: Optional[float] = None,
    min_cosine: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate epsilon_A distributional parity over paired logit rows."""
    if not ref_logits or not cand_logits:
        raise ValueError("ref_logits and cand_logits must be non-empty")
    if len(ref_logits) != len(cand_logits):
        raise ValueError(f"Position count mismatch: ref={len(ref_logits)} vs cand={len(cand_logits)}")
    for name, val in (
        ("max_kl", max_kl),
        ("min_top1", min_top1),
        ("min_conf_top1", min_conf_top1),
        ("conf_threshold", conf_threshold),
        ("max_rep4_delta", max_rep4_delta),
    ):
        if not _is_finite_number(val):
            raise ValueError(f"Threshold {name} must be finite, got {val!r}")
    if max_kl < 0.0 or max_rep4_delta < 0.0:
        raise ValueError("max_kl and max_rep4_delta must be >= 0")
    if not (0.0 <= min_top1 <= 1.0 and 0.0 <= min_conf_top1 <= 1.0 and 0.0 <= conf_threshold <= 1.0):
        raise ValueError("Probability and agreement thresholds must lie in [0, 1]")

    kls: List[float] = []
    jss: List[float] = []
    cosines: List[float] = []
    top1_hits = 0
    conf_total = 0
    conf_hits = 0
    global_max_abs = 0.0
    vocab_size: Optional[int] = None

    for idx, (r_raw, c_raw) in enumerate(zip(ref_logits, cand_logits)):
        r_vec = _validate_float_vector(r_raw, f"ref_logits[{idx}]")
        c_vec = _validate_float_vector(c_raw, f"cand_logits[{idx}]")
        if len(r_vec) != len(c_vec):
            raise ValueError(f"Row {idx} vocab mismatch: ref={len(r_vec)} vs cand={len(c_vec)}")
        if vocab_size is None:
            vocab_size = len(r_vec)
        elif len(r_vec) != vocab_size:
            raise ValueError(f"Inconsistent vocab size at row {idx}: {len(r_vec)} vs {vocab_size}")

        lp_r = log_softmax(r_vec)
        lp_c = log_softmax(c_vec)
        p_r = [math.exp(x) for x in lp_r]
        p_c = [math.exp(x) for x in lp_c]

        kl = 0.0
        js = 0.0
        for pr, pc, lr, lc in zip(p_r, p_c, lp_r, lp_c):
            if pr > 0.0:
                kl += pr * (lr - lc)
            pm = 0.5 * (pr + pc)
            if pm > 0.0:
                lm = math.log(pm)
                if pr > 0.0:
                    js += 0.5 * pr * (lr - lm)
                if pc > 0.0:
                    js += 0.5 * pc * (lc - lm)
        kls.append(max(0.0, kl))
        jss.append(max(0.0, js))
        cosines.append(cosine_similarity(r_vec, c_vec))

        row_drift = max(abs(a - b) for a, b in zip(r_vec, c_vec))
        if row_drift > global_max_abs:
            global_max_abs = row_drift

        r_top = _argmax_lowest_tie(r_vec)
        c_top = _argmax_lowest_tie(c_vec)
        if r_top == c_top:
            top1_hits += 1
        if p_r[r_top] >= conf_threshold:
            conf_total += 1
            if r_top == c_top:
                conf_hits += 1

    n = len(ref_logits)
    mean_kl = statistics.fmean(kls)
    max_kl_obs = max(kls)
    p99_kl = _percentile(kls, 0.99)
    mean_js = statistics.fmean(jss)
    max_js_obs = max(jss)
    mean_cos = statistics.fmean(cosines)
    min_cos_obs = min(cosines)
    top1_agree = top1_hits / n
    conf_top1_agree: Optional[float] = (conf_hits / conf_total) if conf_total > 0 else None

    ref_rep4: Optional[float] = None
    cand_rep4: Optional[float] = None
    rep4_delta: Optional[float] = None
    if ref_sequences is not None or cand_sequences is not None:
        if ref_sequences is None or cand_sequences is None:
            raise ValueError("Both ref_sequences and cand_sequences must be provided together")
        ref_rep4 = mean_ngram_repetition_rate(ref_sequences, n=4)
        cand_rep4 = mean_ngram_repetition_rate(cand_sequences, n=4)
        rep4_delta = cand_rep4 - ref_rep4

    violations: List[str] = []
    if mean_kl > max_kl + 1e-15:
        violations.append(f"mean_kl_nats {mean_kl:.6f} > max_kl {max_kl:.6f}")
    if top1_agree < min_top1 - 1e-15:
        violations.append(f"top1_agreement {top1_agree:.6f} < min_top1 {min_top1:.6f}")
    if conf_top1_agree is not None and conf_top1_agree < min_conf_top1 - 1e-15:
        violations.append(
            f"confident_top1_agreement {conf_top1_agree:.6f} < min_conf_top1 {min_conf_top1:.6f} "
            f"(n_conf={conf_total}, p_ref>={conf_threshold:.2f})"
        )
    if rep4_delta is not None and rep4_delta > max_rep4_delta + 1e-15:
        violations.append(f"rep4_delta {rep4_delta:+.6f} > max_rep4_delta {max_rep4_delta:.6f}")
    if max_js is not None and mean_js > max_js + 1e-15:
        violations.append(f"mean_js_nats {mean_js:.6f} > max_js {max_js:.6f}")
    if max_abs_drift is not None and global_max_abs > max_abs_drift + 1e-15:
        violations.append(f"max_abs_logit_drift {global_max_abs:.6f} > max_abs_drift {max_abs_drift:.6f}")
    if min_cosine is not None and mean_cos < min_cosine - 1e-15:
        violations.append(f"mean_cosine_similarity {mean_cos:.6f} < min_cosine {min_cosine:.6f}")

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "epsilon_a_logits",
        "verdict": "PASS" if not violations else "REJECT",
        "passed": not violations,
        "metrics": {
            "num_positions": n,
            "vocab_size": vocab_size,
            "mean_kl_nats": round(mean_kl, 8),
            "p99_kl_nats": round(p99_kl, 8),
            "max_kl_nats": round(max_kl_obs, 8),
            "mean_js_nats": round(mean_js, 8),
            "max_js_nats": round(max_js_obs, 8),
            "top1_hits": top1_hits,
            "top1_agreement": round(top1_agree, 8),
            "confident_threshold": conf_threshold,
            "confident_count": conf_total,
            "confident_top1_hits": conf_hits,
            "confident_top1_agreement": round(conf_top1_agree, 8) if conf_top1_agree is not None else None,
            "max_abs_logit_drift": round(global_max_abs, 8),
            "mean_cosine_similarity": round(mean_cos, 8),
            "min_cosine_similarity": round(min_cos_obs, 8),
            "ref_rep4": round(ref_rep4, 8) if ref_rep4 is not None else None,
            "cand_rep4": round(cand_rep4, 8) if cand_rep4 is not None else None,
            "rep4_delta": round(rep4_delta, 8) if rep4_delta is not None else None,
        },
        "thresholds": {
            "max_kl": max_kl,
            "min_top1": min_top1,
            "min_conf_top1": min_conf_top1,
            "conf_threshold": conf_threshold,
            "max_rep4_delta": max_rep4_delta,
            "max_js": max_js,
            "max_abs_drift": max_abs_drift,
            "min_cosine": min_cosine,
        },
        "violations": violations,
    }


def _load_logit_payload(path: Path) -> Tuple[List[List[float]], Optional[List[Any]]]:
    """Load logits from JSON (dict or 2D list) or JSONL."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty logit file: {path.name}")
    if path.suffix.lower() == ".jsonl":
        rows: List[List[float]] = []
        seqs: List[Any] = []
        has_seq = False
        for lineno, raw in enumerate(text.splitlines(), 1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"Bad constant {t}")))
            if not isinstance(obj, dict) or "logits" not in obj:
                raise ValueError(f"{path.name}:{lineno}: expected object with 'logits'")
            rows.append(_validate_float_vector(obj["logits"], f"row[{lineno}].logits"))
            if "token_ids" in obj:
                seqs.append(obj["token_ids"])
                has_seq = True
            elif "text" in obj:
                seqs.append(obj["text"])
                has_seq = True
        return rows, (seqs if has_seq else None)

    obj = _load_json_strict(path)
    if isinstance(obj, list):
        return [_validate_float_vector(r, f"logits[{i}]") for i, r in enumerate(obj)], None
    if isinstance(obj, dict) and "logits" in obj:
        raw_logits = obj["logits"]
        if not isinstance(raw_logits, list) or not raw_logits:
            raise ValueError(f"{path.name}: 'logits' must be a non-empty list")
        rows = [_validate_float_vector(r, f"logits[{i}]") for i, r in enumerate(raw_logits)]
        if "token_ids" in obj and obj["token_ids"] is not None:
            tids = obj["token_ids"]
            seqs = tids if (tids and isinstance(tids[0], list)) else [tids]
            return rows, seqs
        if "texts" in obj and obj["texts"] is not None:
            return rows, list(obj["texts"])
        return rows, None
    raise ValueError(f"{path.name}: expected 2D list or object containing 'logits'")


def _extract_item_text(item: Dict[str, Any]) -> Any:
    if isinstance(item.get("token_ids"), list):
        return item["token_ids"]
    for key in ("answer_snippet", "text", "output", "content", "response"):
        val = item.get(key)
        if isinstance(val, str):
            return val
    return ""


def evaluate_run_parity(
    ref_doc: Dict[str, Any],
    cand_doc: Dict[str, Any],
    *,
    max_kl: float = 0.02,
    min_top1: float = 0.98,
    min_conf_top1: float = 0.995,
    conf_threshold: float = 0.80,
    max_rep4_delta: float = 0.01,
    max_drop_pp: float = 5.0,
    max_loop_increase: int = 2,
    min_answer_agree: Optional[float] = None,
    require_logits: bool = False,
) -> Dict[str, Any]:
    """Compare two structured evaluation JSON runs with optional logit parity."""
    if not isinstance(ref_doc, dict) or not isinstance(cand_doc, dict):
        raise ValueError("Run reports must be JSON objects")
    ref_list = ref_doc.get("items")
    cand_list = cand_doc.get("items")
    if not isinstance(ref_list, list) or not isinstance(cand_list, list):
        raise ValueError("Run reports must contain list field 'items'")

    ref_map: Dict[str, Dict[str, Any]] = {}
    for it in ref_list:
        iid = str(it["item_id"])
        ref_map[iid] = it
    cand_map: Dict[str, Dict[str, Any]] = {}
    for it in cand_list:
        iid = str(it["item_id"])
        cand_map[iid] = it

    shared = sorted(set(ref_map) & set(cand_map))
    if not shared:
        raise ValueError("Zero overlapping item_ids between reference and candidate runs")

    n = len(shared)
    ref_pass = sum(1 for i in shared if bool(ref_map[i].get("passed")))
    cand_pass = sum(1 for i in shared if bool(cand_map[i].get("passed")))
    verdict_agree = sum(1 for i in shared if bool(ref_map[i].get("passed")) == bool(cand_map[i].get("passed")))
    wins_b = sum(1 for i in shared if (not bool(ref_map[i].get("passed"))) and bool(cand_map[i].get("passed")))
    losses_c = sum(1 for i in shared if bool(ref_map[i].get("passed")) and (not bool(cand_map[i].get("passed"))))

    ans_agree_n = 0
    raw_exact_n = 0
    ref_seqs: List[Any] = []
    cand_seqs: List[Any] = []
    ref_logits_all: List[Sequence[float]] = []
    cand_logits_all: List[Sequence[float]] = []

    for i in shared:
        ri, ci = ref_map[i], cand_map[i]
        if ri.get("kind") == "coding":
            if ri.get("answer_sha256") is not None and ri.get("answer_sha256") == ci.get("answer_sha256"):
                ans_agree_n += 1
        elif ri.get("normalized_extracted", "") == ci.get("normalized_extracted", ""):
            ans_agree_n += 1
        if ri.get("raw_sha256") and ri.get("raw_sha256") == ci.get("raw_sha256"):
            raw_exact_n += 1
        ref_seqs.append(_extract_item_text(ri))
        cand_seqs.append(_extract_item_text(ci))
        if isinstance(ri.get("logits"), list) and isinstance(ci.get("logits"), list):
            rl, cl = ri["logits"], ci["logits"]
            if rl and isinstance(rl[0], list):
                ref_logits_all.extend(rl)
                cand_logits_all.extend(cl)
            elif rl:
                ref_logits_all.append(rl)
                cand_logits_all.append(cl)

    ref_rep4 = mean_ngram_repetition_rate(ref_seqs, n=4)
    cand_rep4 = mean_ngram_repetition_rate(cand_seqs, n=4)
    rep4_delta = cand_rep4 - ref_rep4
    ref_loops = sum(1 for i in shared if bool(ref_map[i].get("degenerate_loop")))
    cand_loops = sum(1 for i in shared if bool(cand_map[i].get("degenerate_loop")))
    ref_acc = 100.0 * ref_pass / n
    cand_acc = 100.0 * cand_pass / n
    delta_pp = cand_acc - ref_acc
    ans_agree = ans_agree_n / n
    raw_exact = raw_exact_n / n
    pval = mcnemar_exact_pvalue(wins_b, losses_c)

    violations: List[str] = []
    logit_report: Optional[Dict[str, Any]] = None
    if ref_logits_all:
        logit_report = evaluate_logit_parity(
            ref_logits_all,
            cand_logits_all,
            ref_sequences=ref_seqs,
            cand_sequences=cand_seqs,
            max_kl=max_kl,
            min_top1=min_top1,
            min_conf_top1=min_conf_top1,
            conf_threshold=conf_threshold,
            max_rep4_delta=max_rep4_delta,
        )
        violations.extend(logit_report["violations"])
    elif require_logits:
        raise ValueError("--require-logits set, but runs contain no embedded 'logits' arrays")
    elif rep4_delta > max_rep4_delta + 1e-15:
        violations.append(f"rep4_delta {rep4_delta:+.6f} > max_rep4_delta {max_rep4_delta:.6f}")

    if delta_pp < -abs(max_drop_pp) - 1e-12:
        violations.append(f"accuracy delta {delta_pp:+.2f} pp exceeds -{abs(max_drop_pp):.2f} pp cap")
    if (cand_loops - ref_loops) > max_loop_increase:
        violations.append(f"degenerate_loops increased {ref_loops} -> {cand_loops} (> +{max_loop_increase})")
    if min_answer_agree is not None and ans_agree < min_answer_agree - 1e-15:
        violations.append(f"answer_agreement {ans_agree:.4f} < min_answer_agree {min_answer_agree:.4f}")

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "epsilon_a_runs",
        "verdict": "PASS" if not violations else "REJECT",
        "passed": not violations,
        "metrics": {
            "paired_items": n,
            "ref_total_items": len(ref_map),
            "cand_total_items": len(cand_map),
            "ref_passed": ref_pass,
            "cand_passed": cand_pass,
            "ref_acc_pct": round(ref_acc, 4),
            "cand_acc_pct": round(cand_acc, 4),
            "delta_pp": round(delta_pp, 4),
            "wins_b": wins_b,
            "losses_c": losses_c,
            "mcnemar_p": round(pval, 6),
            "verdict_agreement": round(verdict_agree / n, 6),
            "answer_agreement": round(ans_agree, 6),
            "raw_exact_agreement": round(raw_exact, 6),
            "ref_loops": ref_loops,
            "cand_loops": cand_loops,
            "ref_rep4": round(ref_rep4, 8),
            "cand_rep4": round(cand_rep4, 8),
            "rep4_delta": round(rep4_delta, 8),
        },
        "logit_parity": logit_report["metrics"] if logit_report else None,
        "violations": violations,
    }


# =============================================================================
# 2. 3-Bucket Chunk-Boundary Suite (none / mid_answer / in_prompt)
# =============================================================================

_ENTITY_ADJ = (
    "amber", "cobalt", "cedar", "granite", "silver", "crimson", "ochre", "ivory",
    "slate", "copper", "indium", "quartz", "basalt", "vermilion", "nickel", "topaz",
)
_ENTITY_NOUN = (
    "locker", "beacon", "ledger", "cabinet", "vault", "relay", "module", "sector",
    "drawer", "console", "archive", "marker", "sensor", "panel", "socket", "channel",
)
_FILLER_VOCAB = (
    "note", "record", "audit", "index", "frame", "cycle", "batch", "trace",
    "clock", "gauge", "phase", "meter", "drift", "state", "entry", "value",
    "range", "scale", "count", "ratio", "level", "delta", "pulse", "check",
    "table", "queue", "block", "chunk", "slice", "track", "field", "label",
)


def classify_boundary_bucket(prompt_tokens: int, answer_budget: int, chunk_size: int) -> str:
    """Classify a prompt into one of three exact chunk-boundary regimes.

    - ``none``:       ``prompt_tokens + answer_budget <= chunk_size`` (uncompressed)
    - ``mid_answer``: ``prompt_tokens <= chunk_size < prompt_tokens + answer_budget``
    - ``in_prompt``:  ``prompt_tokens > chunk_size`` (chunk boundary inside prompt)
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if prompt_tokens < 0 or answer_budget < 0:
        raise ValueError("prompt_tokens and answer_budget must be >= 0")
    if prompt_tokens > chunk_size:
        return "in_prompt"
    if prompt_tokens + answer_budget > chunk_size:
        return "mid_answer"
    return "none"


def default_whitespace_token_count(text: str) -> int:
    """Exact whitespace-delimited token proxy for deterministic offline sizing."""
    return len(text.split())


def generate_boundary_suite(
    chunk_size: int,
    *,
    answer_budget: int = 4,
    offsets: Sequence[int] = (-2, -1, 0, 1, 2),
    include_uncompressed: bool = True,
    variants_per_offset: int = 3,
    code_digits: int = 4,
    seed: int = 42,
    token_counter: Optional[Callable[[str], int]] = None,
) -> Dict[str, Any]:
    """Generate deterministic multi-digit recall items around exact chunk boundaries.

    Every prompt carries an exact measured token count ``prompt_tokens`` matching
    ``chunk_size + offset`` (when the minimal template fits) and is tagged with
    its bucket (``none``, ``mid_answer``, or ``in_prompt``).
    """
    if chunk_size < 16:
        raise ValueError(f"chunk_size must be >= 16, got {chunk_size}")
    if answer_budget < 1:
        raise ValueError(f"answer_budget must be >= 1, got {answer_budget}")
    if variants_per_offset < 1:
        raise ValueError(f"variants_per_offset must be >= 1, got {variants_per_offset}")
    if code_digits < 2 or code_digits > 12:
        raise ValueError(f"code_digits must be in [2, 12], got {code_digits}")

    count_fn = token_counter or default_whitespace_token_count
    rng = random.Random(f"boundary:{seed}:{chunk_size}:{answer_budget}:{code_digits}")

    eff_offsets: List[int] = list(offsets)
    if include_uncompressed:
        # Ensure at least one strictly uncompressed offset (prompt + answer_budget <= chunk_size).
        if not any((chunk_size + o) + answer_budget <= chunk_size and (chunk_size + o) >= 16 for o in eff_offsets):
            safe_off = -max(answer_budget + 4, min(12, chunk_size // 4))
            if chunk_size + safe_off >= 16:
                eff_offsets = [safe_off] + eff_offsets
            elif chunk_size - answer_budget >= 12:
                eff_offsets = [-answer_budget] + eff_offsets

    # Deduplicate preserving ascending order
    sorted_offsets = sorted(set(eff_offsets))
    lo_code = 10 ** (code_digits - 1)
    hi_code = (10 ** code_digits) - 1

    items: List[Dict[str, Any]] = []
    bucket_counts = {b: 0 for b in BOUNDARY_BUCKETS}
    item_num = 0

    for off in sorted_offsets:
        target_tok = chunk_size + int(off)
        if target_tok < 1:
            raise ValueError(f"chunk_size + offset ({chunk_size} + {off}) must be >= 1")
        for var in range(variants_per_offset):
            item_num += 1
            adj = _ENTITY_ADJ[(item_num * 3 + rng.randrange(len(_ENTITY_ADJ))) % len(_ENTITY_ADJ)]
            noun = _ENTITY_NOUN[(item_num * 5 + rng.randrange(len(_ENTITY_NOUN))) % len(_ENTITY_NOUN)]
            entity = f"{adj}_{noun}_{var + 1}"
            # Avoid trivial placeholder sequences like 1234 or all-same digits
            while True:
                code = str(rng.randint(lo_code, hi_code))
                if len(set(code)) >= 2 and code not in ("1234", "12345", "123456", "9876"):
                    break

            head = f"Fact: {entity} code is {code} ."
            tail = f"Question: reply with only the {code_digits} digit code for {entity} :"
            base_tokens = count_fn(f"{head} {tail}")
            pad_needed = max(0, target_tok - base_tokens)

            filler: List[str] = []
            for p_idx in range(pad_needed):
                word = _FILLER_VOCAB[(item_num * 7 + p_idx * 11 + rng.randrange(len(_FILLER_VOCAB))) % len(_FILLER_VOCAB)]
                filler.append(word)

            prompt = f"{head} {' '.join(filler)} {tail}" if filler else f"{head} {tail}"
            # Fine-tune if custom token_counter has non-1:1 whitespace tokenization
            if token_counter is not None:
                while count_fn(prompt) < target_tok:
                    filler.append(_FILLER_VOCAB[len(filler) % len(_FILLER_VOCAB)])
                    prompt = f"{head} {' '.join(filler)} {tail}"
                while filler and count_fn(prompt) > target_tok:
                    filler.pop()
                    prompt = f"{head} {' '.join(filler)} {tail}" if filler else f"{head} {tail}"

            actual_tok = count_fn(prompt)
            bucket = classify_boundary_bucket(actual_tok, answer_budget, chunk_size)
            bucket_counts[bucket] += 1
            off_tag = f"m{abs(off)}" if off < 0 else (f"p{off}" if off > 0 else "eq0")
            items.append(
                {
                    "item_id": f"bnd_c{chunk_size}_{off_tag}_v{var}",
                    "chunk_size": chunk_size,
                    "offset": int(off),
                    "target_prompt_tokens": target_tok,
                    "prompt_tokens": actual_tok,
                    "answer_budget": answer_budget,
                    "bucket": bucket,
                    "entity": entity,
                    "target_code": code,
                    "code_digits": code_digits,
                    "prompt": prompt,
                }
            )

    suite_body = {
        "schema_version": SCHEMA_VERSION,
        "kind": "chunk_boundary_suite",
        "chunk_size": chunk_size,
        "answer_budget": answer_budget,
        "offsets": sorted_offsets,
        "variants_per_offset": variants_per_offset,
        "code_digits": code_digits,
        "seed": seed,
        "total_items": len(items),
        "bucket_counts": bucket_counts,
        "items": items,
    }
    suite_body["suite_sha256"] = _sha256_bytes(_canonical_json_bytes(suite_body))
    return suite_body


def _parse_outputs_map(raw_outputs: Any) -> Dict[str, str]:
    """Normalize output JSON (dict, item list, or eval report) to ``item_id -> text``."""
    if isinstance(raw_outputs, dict):
        if "items" in raw_outputs and isinstance(raw_outputs["items"], list):
            raw_outputs = raw_outputs["items"]
        else:
            out: Dict[str, str] = {}
            for k, v in raw_outputs.items():
                if isinstance(v, str):
                    out[str(k)] = v
                elif isinstance(v, dict):
                    out[str(k)] = str(
                        v.get("output") or v.get("answer") or v.get("text") or v.get("answer_snippet") or ""
                    )
                else:
                    raise ValueError(f"Output for {k!r} must be string or object")
            return out
    if isinstance(raw_outputs, list):
        out = {}
        for idx, entry in enumerate(raw_outputs):
            if not isinstance(entry, dict) or "item_id" not in entry:
                raise ValueError(f"Output entry {idx} missing 'item_id'")
            iid = str(entry["item_id"])
            val = entry.get("output")
            if val is None:
                val = entry.get("answer")
            if val is None:
                val = entry.get("text")
            if val is None:
                val = entry.get("answer_snippet", "")
            out[iid] = str(val)
        return out
    raise ValueError("Outputs JSON must be a dict, list of objects, or report with 'items'")


def score_boundary_suite(suite: Dict[str, Any], raw_outputs: Any) -> Dict[str, Any]:
    """Score exact recall on a 3-bucket chunk-boundary suite."""
    if not isinstance(suite, dict) or not isinstance(suite.get("items"), list):
        raise ValueError("Invalid boundary suite JSON: missing 'items' list")
    out_map = _parse_outputs_map(raw_outputs)

    chunk_size = int(suite["chunk_size"])
    scored_items: List[Dict[str, Any]] = []
    per_bucket_rows: Dict[str, List[Dict[str, Any]]] = {b: [] for b in BOUNDARY_BUCKETS}

    for entry in suite["items"]:
        iid = str(entry["item_id"])
        code = str(entry["target_code"]).strip()
        digits = int(entry.get("code_digits", len(code)))
        ptok = int(entry["prompt_tokens"])
        abud = int(entry.get("answer_budget", suite.get("answer_budget", 4)))
        bucket = classify_boundary_bucket(ptok, abud, chunk_size)

        missing = iid not in out_map
        text = out_map.get(iid, "")
        stripped = text.strip()
        empty = not bool(stripped)
        # Word-boundary digit match avoids matching "517" inside "15172".
        matches = re.findall(rf"(?<!\d)\d{{{digits}}}(?!\d)", stripped)
        has_valid_format = bool(matches)
        exact = bool(re.search(rf"(?<!\d){re.escape(code)}(?!\d)", stripped))
        # Fail closed if model outputs multiple conflicting candidate codes (spam).
        unique_codes = set(matches)
        passed = exact and (len(unique_codes) == 1)
        extracted = matches[-1] if matches else ""
        rep4 = ngram_repetition_rate(stripped, n=4)

        row = {
            "item_id": iid,
            "bucket": bucket,
            "offset": int(entry.get("offset", ptok - chunk_size)),
            "prompt_tokens": ptok,
            "target_code": code,
            "extracted": extracted,
            "unique_code_count": len(unique_codes),
            "valid_format": has_valid_format,
            "empty": empty,
            "missing": missing,
            "passed": passed,
            "rep4": round(rep4, 6),
            "output_sha256": _sha256_text(text)[:16],
        }
        scored_items.append(row)
        per_bucket_rows[bucket].append(row)

    def _agg(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        total = len(rows)
        passed_n = sum(1 for r in rows if r["passed"])
        fmt_n = sum(1 for r in rows if r["valid_format"])
        empty_n = sum(1 for r in rows if r["empty"])
        miss_n = sum(1 for r in rows if r["missing"])
        return {
            "passed": passed_n,
            "total": total,
            "accuracy": round((passed_n / total) if total else 0.0, 6),
            "accuracy_pct": round((100.0 * passed_n / total) if total else 0.0, 2),
            "valid_format_count": fmt_n,
            "empty_count": empty_n,
            "missing_count": miss_n,
        }

    buckets_summary = {b: _agg(per_bucket_rows[b]) for b in BOUNDARY_BUCKETS}
    compressed_rows = per_bucket_rows["mid_answer"] + per_bucket_rows["in_prompt"]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "chunk_boundary_score",
        "chunk_size": chunk_size,
        "suite_sha256": suite.get("suite_sha256", ""),
        "overall": _agg(scored_items),
        "compressed_pooled": _agg(compressed_rows),
        "buckets": buckets_summary,
        "items": scored_items,
    }


# =============================================================================
# 3. Null-Hypothesis Acceptance Gate
# =============================================================================

def _extract_bucket_record(doc: Dict[str, Any], bucket: str, label: str) -> Tuple[int, int, float]:
    if not isinstance(doc, dict):
        raise ValueError(f"{label} must be a JSON object")
    src = doc.get("buckets") if isinstance(doc.get("buckets"), dict) else doc
    if bucket not in src:
        raise ValueError(f"{label} missing bucket {bucket!r}")
    entry = src[bucket]
    if not isinstance(entry, dict):
        raise ValueError(f"{label}.buckets.{bucket} must be an object")
    passed = entry.get("passed")
    total = entry.get("total")
    if isinstance(passed, bool) or isinstance(total, bool) or not isinstance(passed, int) or not isinstance(total, int):
        raise ValueError(f"{label}.buckets.{bucket} requires integer 'passed' and 'total'")
    if total < 0 or passed < 0 or passed > total:
        raise ValueError(f"{label}.buckets.{bucket} invalid counts: {passed}/{total}")
    acc = (passed / total) if total > 0 else 0.0
    return passed, total, acc


def evaluate_null_gate(
    ref_doc: Dict[str, Any],
    cand_doc: Dict[str, Any],
    null_doc: Dict[str, Any],
    *,
    val_nll_initial: Optional[float] = None,
    val_nll_final: Optional[float] = None,
    min_margin_over_null: float = 0.0,
    require_strict_beat: bool = True,
    min_uncompressed_ratio: float = 0.98,
    max_drop_vs_ref: Optional[float] = None,
    max_nll_tolerance: float = 0.0,
) -> Dict[str, Any]:
    """Reject candidate unless it strictly beats null control on compressed buckets.

    Also enforces ``val_nll_final <= val_nll_initial + max_nll_tolerance`` whenever
    validation NLL values are supplied (either directly or inside ``cand_doc``).
    """
    if not _is_finite_number(min_margin_over_null) or min_margin_over_null < 0.0:
        raise ValueError("min_margin_over_null must be a finite number >= 0")
    if not _is_finite_number(min_uncompressed_ratio) or not (0.0 <= min_uncompressed_ratio <= 1.0):
        raise ValueError("min_uncompressed_ratio must lie in [0, 1]")
    if not _is_finite_number(max_nll_tolerance) or max_nll_tolerance < 0.0:
        raise ValueError("max_nll_tolerance must be a finite number >= 0")
    if max_drop_vs_ref is not None and (not _is_finite_number(max_drop_vs_ref) or max_drop_vs_ref < 0.0):
        raise ValueError("max_drop_vs_ref must be a finite number >= 0")

    if val_nll_initial is None and "val_nll_initial" in cand_doc:
        val_nll_initial = cand_doc["val_nll_initial"]
    if val_nll_final is None and "val_nll_final" in cand_doc:
        val_nll_final = cand_doc["val_nll_final"]

    if (val_nll_initial is None) != (val_nll_final is None):
        raise ValueError("Both val_nll_initial and val_nll_final must be provided together")
    if val_nll_initial is not None:
        if not (_is_finite_number(val_nll_initial) and _is_finite_number(val_nll_final)):
            raise ValueError("val_nll_initial and val_nll_final must be finite numbers")

    table: Dict[str, Dict[str, Any]] = {}
    violations: List[str] = []

    comp_ref_p = comp_ref_t = 0
    comp_cand_p = comp_cand_t = 0
    comp_null_p = comp_null_t = 0

    for b in BOUNDARY_BUCKETS:
        rp, rt, ra = _extract_bucket_record(ref_doc, b, "reference")
        cp, ct, ca = _extract_bucket_record(cand_doc, b, "candidate")
        np_, nt, na = _extract_bucket_record(null_doc, b, "null_control")
        if not (rt == ct == nt):
            raise ValueError(f"Bucket {b!r} total mismatch: ref={rt}, cand={ct}, null={nt}")
        table[b] = {
            "total": rt,
            "ref_passed": rp,
            "cand_passed": cp,
            "null_passed": np_,
            "ref_acc": round(ra, 6),
            "cand_acc": round(ca, 6),
            "null_acc": round(na, 6),
            "delta_vs_null": round(ca - na, 6),
            "delta_vs_ref": round(ca - ra, 6),
        }
        if b == "none":
            if rt > 0 and ra > 0.0 and ca + 1e-15 < ra * min_uncompressed_ratio:
                violations.append(
                    f"uncompressed bucket 'none' dropped: cand={ca:.4f} < "
                    f"{min_uncompressed_ratio:.3f}*ref ({ra * min_uncompressed_ratio:.4f})"
                )
        else:
            comp_ref_p += rp
            comp_ref_t += rt
            comp_cand_p += cp
            comp_cand_t += ct
            comp_null_p += np_
            comp_null_t += nt
            if rt > 0:
                if na >= 1.0 - 1e-15 and require_strict_beat:
                    violations.append(
                        f"bucket {b!r}: uninformative null control (null_acc=1.0000); cannot verify strict gain"
                    )
                elif require_strict_beat:
                    if not (ca > na + min_margin_over_null + 1e-15):
                        violations.append(
                            f"bucket {b!r}: candidate ({cp}/{ct}={ca:.4f}) failed to strictly beat "
                            f"null_control ({np_}/{nt}={na:.4f}) + margin {min_margin_over_null:.4f}"
                        )
                else:
                    if ca + 1e-15 < na + min_margin_over_null:
                        violations.append(
                            f"bucket {b!r}: candidate ({ca:.4f}) < null_control ({na:.4f}) + {min_margin_over_null:.4f}"
                        )
                if max_drop_vs_ref is not None and (ra - ca) > max_drop_vs_ref + 1e-15:
                    violations.append(
                        f"bucket {b!r}: drop vs reference ({ca - ra:+.4f}) exceeds -{max_drop_vs_ref:.4f}"
                    )

    if comp_ref_t > 0:
        cra = comp_ref_p / comp_ref_t
        cca = comp_cand_p / comp_cand_t
        cna = comp_null_p / comp_null_t
        if require_strict_beat and not (cca > cna + min_margin_over_null + 1e-15):
            msg = (
                f"compressed_pooled: candidate ({comp_cand_p}/{comp_cand_t}={cca:.4f}) failed to strictly beat "
                f"null_control ({comp_null_p}/{comp_null_t}={cna:.4f})"
            )
            if not any("failed to strictly beat" in v for v in violations):
                violations.append(msg)
    else:
        cra = cca = cna = 0.0

    nll_info: Optional[Dict[str, Any]] = None
    if val_nll_initial is not None and val_nll_final is not None:
        delta_nll = float(val_nll_final) - float(val_nll_initial)
        nll_ok = delta_nll <= max_nll_tolerance + 1e-15
        nll_info = {
            "val_nll_initial": round(float(val_nll_initial), 8),
            "val_nll_final": round(float(val_nll_final), 8),
            "delta_nll": round(delta_nll, 8),
            "max_nll_tolerance": max_nll_tolerance,
            "passed": nll_ok,
        }
        if not nll_ok:
            violations.append(
                f"validation NLL regressed: {float(val_nll_initial):.6f} -> {float(val_nll_final):.6f} "
                f"({delta_nll:+.6f} > tol {max_nll_tolerance:.6f})"
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "null_hypothesis_control",
        "verdict": "PASS" if not violations else "REJECT",
        "passed": not violations,
        "buckets": table,
        "compressed_pooled": {
            "total": comp_ref_t,
            "ref_passed": comp_ref_p,
            "cand_passed": comp_cand_p,
            "null_passed": comp_null_p,
            "ref_acc": round(cra, 6),
            "cand_acc": round(cca, 6),
            "null_acc": round(cna, 6),
            "delta_vs_null": round(cca - cna, 6),
            "delta_vs_ref": round(cca - cra, 6),
        },
        "validation_nll": nll_info,
        "violations": violations,
    }


# =============================================================================
# 4. Frozen Provenance & Deterministic Verdict Replay
# =============================================================================

def _portable_rel_key(path: Path, base_dir: Optional[Path]) -> str:
    resolved = path.resolve()
    if base_dir is not None:
        try:
            return resolved.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return resolved.name


def _extract_verdict_records(doc: Any) -> Optional[Dict[str, Any]]:
    """Extract sorted deterministic per-item verdicts if ``doc`` is an eval report."""
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        return None
    records: List[Dict[str, Any]] = []
    domain_buckets: Dict[str, List[bool]] = {}
    for entry in doc["items"]:
        if not isinstance(entry, dict) or "item_id" not in entry or "passed" not in entry:
            continue
        iid = str(entry["item_id"])
        dom = str(entry.get("domain", ""))
        passed = bool(entry["passed"])
        rec: Dict[str, Any] = {
            "item_id": iid,
            "domain": dom,
            "subset": str(entry.get("subset", "")),
            "passed": passed,
            "status": str(entry.get("status", "PASS" if passed else "FAIL")),
            "score": float(entry["score"]) if _is_finite_number(entry.get("score")) else (1.0 if passed else 0.0),
            "gold_sha256": _sha256_text(str(entry.get("gold", "")))[:16],
            "extracted_sha256": _sha256_text(str(entry.get("normalized_extracted", entry.get("extracted", ""))))[:16],
        }
        if entry.get("raw_sha256"):
            rec["raw_sha256"] = str(entry["raw_sha256"])
        if entry.get("answer_sha256"):
            rec["answer_sha256"] = str(entry["answer_sha256"])
        if entry.get("output_sha256"):
            rec["output_sha256"] = str(entry["output_sha256"])
        if isinstance(entry.get("token_ids"), list):
            rec["token_ids_sha256"] = _sha256_bytes(_canonical_json_bytes(entry["token_ids"]))[:16]
        records.append(rec)
        if dom:
            domain_buckets.setdefault(dom, []).append(passed)

    if not records:
        return None
    records.sort(key=lambda r: r["item_id"])
    total = len(records)
    passed_n = sum(1 for r in records if r["passed"])
    core_doms = [d for d in ("math", "coding", "science", "reasoning") if d in domain_buckets]
    macro_keys = core_doms if core_doms else sorted(domain_buckets.keys())
    macro_pct = (
        statistics.fmean(100.0 * sum(domain_buckets[d]) / len(domain_buckets[d]) for d in macro_keys)
        if macro_keys
        else (100.0 * passed_n / total)
    )
    cfg = doc.get("config") if isinstance(doc.get("config"), dict) else {}
    safe_cfg = {
        k: cfg[k]
        for k in (
            "backend", "source", "domains", "per_domain", "seed", "offline",
            "include_longctx", "longctx_lengths", "thinking", "max_tokens",
            "temperature", "model", "kv_mode", "max_seq", "checkpoint", "commit",
        )
        if k in cfg
    }
    return {
        "total": total,
        "passed": passed_n,
        "accuracy_pct": round(100.0 * passed_n / total, 4),
        "macro_accuracy_pct": round(macro_pct, 4),
        "config": safe_cfg,
        "run_verdicts_sha256": _sha256_bytes(_canonical_json_bytes(records)),
        "verdicts": records,
    }


def freeze_provenance_manifest(
    input_paths: Sequence[Path],
    *,
    label: str = "",
    model: str = "",
    commit: str = "",
    extra_files: Sequence[Path] = (),
    metadata: Optional[Dict[str, Any]] = None,
    base_dir: Optional[Path] = None,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a canonical SHA-256 provenance manifest over eval JSONs & artifacts."""
    if not input_paths:
        raise ValueError("At least one input file is required to freeze a manifest")

    seen_keys: Dict[str, Path] = {}
    file_entries: List[Dict[str, Any]] = []
    runs: Dict[str, Dict[str, Any]] = {}

    def _register(path: Path, role: str) -> str:
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        rel = _portable_rel_key(path, base_dir)
        if rel in seen_keys:
            raise ValueError(f"Duplicate portable file key {rel!r}; pass distinct --base-dir")
        seen_keys[rel] = path
        digest, size = _sha256_file(path)
        file_entries.append({"path": rel, "role": role, "bytes": size, "sha256": digest})
        return rel

    for p in sorted((Path(x) for x in input_paths), key=lambda x: _portable_rel_key(x, base_dir)):
        rel = _register(p, "eval_report")
        if p.suffix.lower() == ".json":
            doc = _load_json_strict(p)
            extracted = _extract_verdict_records(doc)
            if extracted is not None:
                runs[rel] = extracted

    for p in sorted((Path(x) for x in extra_files), key=lambda x: _portable_rel_key(x, base_dir)):
        _register(p, "artifact")

    file_entries.sort(key=lambda e: e["path"])
    files_sha = _sha256_bytes(_canonical_json_bytes(file_entries))
    verdicts_sha = _sha256_bytes(_canonical_json_bytes(runs))
    stamp = created_utc or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    core_payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "frozen_provenance_manifest",
        "label": label,
        "model": model,
        "commit": commit,
        "metadata": dict(sorted((metadata or {}).items())),
        "created_utc": stamp,
        "files_sha256": files_sha,
        "verdicts_sha256": verdicts_sha,
        "total_files": len(file_entries),
        "total_runs": len(runs),
        "total_verdicts": sum(r["total"] for r in runs.values()),
        "total_passed": sum(r["passed"] for r in runs.values()),
        "files": file_entries,
        "runs": {k: runs[k] for k in sorted(runs.keys())},
    }
    manifest = dict(core_payload)
    manifest["manifest_sha256"] = _sha256_bytes(_canonical_json_bytes(core_payload))
    return manifest


def verify_provenance_manifest(
    manifest: Dict[str, Any],
    base_dir: Path,
    *,
    max_diffs: int = 25,
) -> Dict[str, Any]:
    """Verify a frozen provenance manifest offline against files on disk."""
    if not isinstance(manifest, dict) or manifest.get("kind") != "frozen_provenance_manifest":
        raise ValueError("Invalid manifest JSON: expected kind='frozen_provenance_manifest'")
    if "manifest_sha256" not in manifest or not isinstance(manifest.get("files"), list):
        raise ValueError("Invalid manifest JSON: missing 'manifest_sha256' or 'files'")

    diffs: List[str] = []
    claimed_manifest_sha = str(manifest["manifest_sha256"])
    core_copy = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    actual_manifest_sha = _sha256_bytes(_canonical_json_bytes(core_copy))
    if actual_manifest_sha != claimed_manifest_sha:
        diffs.append(
            f"manifest_sha256 mismatch: expected {claimed_manifest_sha[:16]}..., got {actual_manifest_sha[:16]}..."
        )

    claimed_files_sha = str(manifest.get("files_sha256", ""))
    actual_files_sha = _sha256_bytes(_canonical_json_bytes(manifest["files"]))
    if actual_files_sha != claimed_files_sha:
        diffs.append(
            f"files_sha256 mismatch: expected {claimed_files_sha[:16]}..., got {actual_files_sha[:16]}..."
        )

    runs = manifest.get("runs") or {}
    claimed_verdicts_sha = str(manifest.get("verdicts_sha256", ""))
    actual_verdicts_sha = _sha256_bytes(_canonical_json_bytes(runs))
    if actual_verdicts_sha != claimed_verdicts_sha:
        diffs.append(
            f"verdicts_sha256 mismatch: expected {claimed_verdicts_sha[:16]}..., got {actual_verdicts_sha[:16]}..."
        )

    files_checked = 0
    verdicts_checked = 0
    for fentry in manifest["files"]:
        rel = str(fentry["path"])
        target = base_dir / rel
        if not target.is_file():
            diffs.append(f"missing file: {rel}")
            continue
        files_checked += 1
        got_sha, got_size = _sha256_file(target)
        if got_size != int(fentry["bytes"]):
            diffs.append(f"size drift [{rel}]: expected {fentry['bytes']} B, got {got_size} B")
        if got_sha != str(fentry["sha256"]):
            diffs.append(
                f"sha256 drift [{rel}]: expected {str(fentry['sha256'])[:16]}..., got {got_sha[:16]}..."
            )

        if rel in runs:
            try:
                live_doc = _load_json_strict(target)
                live_ext = _extract_verdict_records(live_doc)
            except Exception as exc:
                diffs.append(f"unreadable eval report [{rel}]: {exc}")
                continue
            if live_ext is None:
                diffs.append(f"missing verdicts [{rel}]: report has no 'items'")
                continue
            exp_run = runs[rel]
            exp_map = {r["item_id"]: r for r in exp_run["verdicts"]}
            got_map = {r["item_id"]: r for r in live_ext["verdicts"]}
            verdicts_checked += len(exp_map)
            for mid in sorted(set(exp_map) - set(got_map)):
                diffs.append(f"removed item [{rel}]: {mid}")
            for aid in sorted(set(got_map) - set(exp_map)):
                diffs.append(f"added item [{rel}]: {aid}")
            for iid in sorted(set(exp_map) & set(got_map)):
                er, gr = exp_map[iid], got_map[iid]
                if er != gr:
                    changed = [k for k in sorted(set(er) | set(gr)) if er.get(k) != gr.get(k)]
                    detail = ", ".join(f"{k}:{er.get(k)!r}->{gr.get(k)!r}" for k in changed[:4])
                    diffs.append(f"item drift [{rel}::{iid}]: {detail}")

    return {
        "schema_version": SCHEMA_VERSION,
        "gate": "provenance_verify",
        "verdict": "VERIFIED" if not diffs else "MISMATCH",
        "verified": not diffs,
        "label": manifest.get("label", ""),
        "manifest_sha256": claimed_manifest_sha,
        "files_sha256": claimed_files_sha,
        "verdicts_sha256": claimed_verdicts_sha,
        "files_checked": files_checked,
        "files_expected": len(manifest["files"]),
        "verdicts_checked": verdicts_checked,
        "diff_count": len(diffs),
        "diffs": diffs[:max_diffs],
    }


# =============================================================================
# 5. Categorical Iterative Path-Relinking Polish (I-PRP, arXiv:2611.33766)
# =============================================================================

@dataclasses.dataclass
class IPRPResult:
    """Outcome of discrete Iterative Path-Relinking Polish."""

    best_config: Tuple[Any, ...]
    best_score: float
    initial_best_score: float
    improved: bool
    mode: str
    rounds_run: int
    total_evals: int
    unique_evals: int
    history: List[float]
    elites: List[Dict[str, Any]]
    terminated_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "best_config": list(self.best_config),
            "best_score": self.best_score,
            "initial_best_score": self.initial_best_score,
            "improved": self.improved,
            "mode": self.mode,
            "rounds_run": self.rounds_run,
            "total_evals": self.total_evals,
            "unique_evals": self.unique_evals,
            "history": self.history,
            "elites": self.elites,
            "terminated_reason": self.terminated_reason,
        }


def iprp_polish(
    domains: Sequence[Sequence[Any]],
    initial_population: Sequence[Sequence[Any]],
    score_fn: Callable[[Tuple[Any, ...]], float],
    *,
    elite_k: int = 5,
    max_rounds: int = 8,
    max_evals: Optional[int] = None,
    maximize: bool = False,
    bidirectional: bool = True,
    polish_intermediates: bool = True,
    pairwise_polish: Optional[bool] = None,
    eps: float = 1e-12,
    feasible_fn: Optional[Callable[[Tuple[Any, ...]], bool]] = None,
) -> IPRPResult:
    """Clean-room discrete elite-set Iterative Path-Relinking Polish (I-PRP).

    Algorithm (arXiv:2611.33766 post-anneal discrete refinement math):
      1. Memoize all objective evaluations (strict finite-budget safe).
      2. Deduplicate feasible initial candidates, keep top-``elite_k`` elites,
         and run greedy steepest 1-coordinate local polish on each elite (plus
         steepest feasible 2-coordinate exchange polish when ``pairwise_polish``
         is enabled, defaulting to auto-on for constrained ``feasible_fn`` runs
         with ``dim <= 64`` so tight budget ridges do not trap 1-coord moves).
      3. Repeat up to ``max_rounds``: relink differing coordinates between the
         incumbent best elite and each distinct peer elite (forward, and
         optionally reverse), greedily picking the best improving/least-harmful
         next step; run local polish on intermediate path states.
      4. Accept strictly improving updates only (``eps`` tolerance), giving
         guaranteed monotonic non-degradation and finite termination on fixed
         point or budget exhaustion.
    """
    if not domains or any(len(d) == 0 for d in domains):
        raise ValueError("domains must be a non-empty sequence of non-empty discrete choice lists")
    if not initial_population:
        raise ValueError("initial_population must be non-empty")
    if elite_k < 1:
        raise ValueError("elite_k must be >= 1")
    if max_rounds < 0:
        raise ValueError("max_rounds must be >= 0")
    if max_evals is not None and max_evals < 1:
        raise ValueError("max_evals must be >= 1 when set")

    dim = len(domains)
    domain_tuples: List[Tuple[Any, ...]] = [tuple(dict.fromkeys(d)) for d in domains]
    domain_sets = [set(d) for d in domain_tuples]
    sign = -1.0 if maximize else 1.0  # internally minimize sign * score

    cache: Dict[Tuple[Any, ...], float] = {}
    total_calls = 0
    budget_hit = False

    def _is_valid(cfg: Tuple[Any, ...]) -> bool:
        if len(cfg) != dim:
            return False
        if not all(cfg[j] in domain_sets[j] for j in range(dim)):
            return False
        if feasible_fn is not None and not feasible_fn(cfg):
            return False
        return True

    def _eval(cfg: Tuple[Any, ...]) -> Optional[float]:
        nonlocal total_calls, budget_hit
        if cfg in cache:
            total_calls += 1
            return cache[cfg]
        if max_evals is not None and len(cache) >= max_evals:
            budget_hit = True
            return None
        raw = float(score_fn(cfg))
        if not math.isfinite(raw):
            raise ValueError(f"Non-finite objective value {raw!r} for config {cfg!r}")
        total_calls += 1
        val = sign * raw
        cache[cfg] = val
        return val

    def _is_strictly_better(a: float, b: float) -> bool:
        return a < b - eps

    use_2coord = (
        bool(pairwise_polish)
        if pairwise_polish is not None
        else (feasible_fn is not None and 2 <= dim <= 64)
    )

    def _polish_1coord(start: Tuple[Any, ...], start_val: float) -> Tuple[Tuple[Any, ...], float]:
        cur = start
        cur_val = start_val
        while not budget_hit:
            best_nb = cur
            best_val = cur_val
            for j in range(dim):
                orig = cur[j]
                for choice in domain_tuples[j]:
                    if choice == orig:
                        continue
                    cand = cur[:j] + (choice,) + cur[j + 1 :]
                    if feasible_fn is not None and not feasible_fn(cand):
                        continue
                    v = _eval(cand)
                    if v is None:
                        return best_nb, best_val
                    if _is_strictly_better(v, best_val):
                        best_val = v
                        best_nb = cand
            if best_nb != cur:
                cur, cur_val = best_nb, best_val
                continue
            if not use_2coord:
                break
            # Tight constraint boundary: try feasible 2-coordinate exchanges
            for i in range(dim):
                oi = cur[i]
                for j in range(i + 1, dim):
                    oj = cur[j]
                    for ci in domain_tuples[i]:
                        if ci == oi:
                            continue
                        for cj in domain_tuples[j]:
                            if cj == oj:
                                continue
                            cand = cur[:i] + (ci,) + cur[i + 1 : j] + (cj,) + cur[j + 1 :]
                            if feasible_fn is not None and not feasible_fn(cand):
                                continue
                            v = _eval(cand)
                            if v is None:
                                return best_nb, best_val
                            if _is_strictly_better(v, best_val):
                                best_val = v
                                best_nb = cand
            if best_nb == cur:
                break
            cur, cur_val = best_nb, best_val
        return cur, cur_val

    def _relink(src: Tuple[Any, ...], dst: Tuple[Any, ...]) -> List[Tuple[Tuple[Any, ...], float]]:
        diff = [j for j in range(dim) if src[j] != dst[j]]
        if len(diff) <= 1:
            return []
        cur = src
        remaining = list(diff)
        visited: List[Tuple[Tuple[Any, ...], float]] = []
        while len(remaining) > 1 and not budget_hit:
            step_best_j: Optional[int] = None
            step_best_cfg: Optional[Tuple[Any, ...]] = None
            step_best_val = math.inf
            for j in remaining:
                cand = cur[:j] + (dst[j],) + cur[j + 1 :]
                if feasible_fn is not None and not feasible_fn(cand):
                    continue
                v = _eval(cand)
                if v is None:
                    return visited
                if v < step_best_val - eps:
                    step_best_val = v
                    step_best_cfg = cand
                    step_best_j = j
            if step_best_cfg is None or step_best_j is None:
                break
            cur = step_best_cfg
            remaining.remove(step_best_j)
            visited.append((cur, step_best_val))
        return visited

    # Validate & score initial population
    init_scored: Dict[Tuple[Any, ...], float] = {}
    for raw_cfg in initial_population:
        cfg = tuple(raw_cfg)
        if not _is_valid(cfg):
            continue
        if cfg in init_scored:
            continue
        v = _eval(cfg)
        if v is None:
            break
        init_scored[cfg] = v

    if not init_scored:
        raise ValueError("No valid feasible configurations in initial_population")

    ranked_init = sorted(init_scored.items(), key=lambda kv: (kv[1], repr(kv[0])))
    initial_best_internal = ranked_init[0][1]
    history: List[float] = [sign * initial_best_internal]

    # Polish top-K distinct initial elites
    elite_pool: Dict[Tuple[Any, ...], float] = {}
    for cfg, val in ranked_init[:elite_k]:
        pcfg, pval = _polish_1coord(cfg, val)
        if pcfg not in elite_pool or pval < elite_pool[pcfg]:
            elite_pool[pcfg] = pval
        if budget_hit:
            break

    elites = sorted(elite_pool.items(), key=lambda kv: (kv[1], repr(kv[0])))[:elite_k]
    best_cfg, best_val = elites[0]
    history.append(sign * best_val)

    rounds_run = 0
    reason = "budget_exhausted" if budget_hit else "max_rounds"

    if not budget_hit:
        for _ in range(max_rounds):
            rounds_run += 1
            round_improved = False
            anchor_cfg, anchor_val = elites[0]
            new_candidates: Dict[Tuple[Any, ...], float] = dict(elites)

            for peer_cfg, _ in elites[1:]:
                if budget_hit:
                    break
                directions = [(anchor_cfg, peer_cfg)]
                if bidirectional:
                    directions.append((peer_cfg, anchor_cfg))
                for src, dst in directions:
                    if budget_hit:
                        break
                    path_states = _relink(src, dst)
                    if not path_states:
                        continue
                    for m_cfg, m_val in path_states:
                        if m_cfg not in new_candidates or m_val < new_candidates[m_cfg]:
                            new_candidates[m_cfg] = m_val
                    if polish_intermediates and not budget_hit:
                        # Polish the best intermediate state along the relinking trajectory
                        top_mid_cfg, top_mid_val = min(path_states, key=lambda kv: (kv[1], repr(kv[0])))
                        pcfg, pval = _polish_1coord(top_mid_cfg, top_mid_val)
                        if pcfg not in new_candidates or pval < new_candidates[pcfg]:
                            new_candidates[pcfg] = pval

            next_elites = sorted(new_candidates.items(), key=lambda kv: (kv[1], repr(kv[0])))[:elite_k]
            if _is_strictly_better(next_elites[0][1], best_val):
                best_cfg, best_val = next_elites[0]
                round_improved = True
            elif [c for c, _ in next_elites] != [c for c, _ in elites]:
                # Accept strictly better elite-set average even if rank-0 tied
                old_sum = sum(v for _, v in elites)
                new_sum = sum(v for _, v in next_elites)
                if _is_strictly_better(new_sum, old_sum):
                    round_improved = True
            elites = next_elites
            # Guarantee monotone non-degradation of recorded best score
            assert not _is_strictly_better(anchor_val, best_val)
            history.append(sign * best_val)

            if budget_hit:
                reason = "budget_exhausted"
                break
            if not round_improved:
                reason = "fixed_point"
                break

    final_score = sign * best_val
    init_score = sign * initial_best_internal
    improved = _is_strictly_better(best_val, initial_best_internal)
    return IPRPResult(
        best_config=best_cfg,
        best_score=round(final_score, 10),
        initial_best_score=round(init_score, 10),
        improved=improved,
        mode="max" if maximize else "min",
        rounds_run=rounds_run,
        total_evals=total_calls,
        unique_evals=len(cache),
        history=[round(x, 10) for x in history],
        elites=[{"config": list(c), "score": round(sign * v, 10)} for c, v in elites],
        terminated_reason=reason,
    )


def _run_iprp_spec(spec: Dict[str, Any], *, elite_k: int, max_rounds: int, max_evals: Optional[int]) -> IPRPResult:
    """Run I-PRP from a JSON table-driven specification (unary + pairwise + budget)."""
    domains = spec.get("domains")
    init_pop = spec.get("initial_population")
    if not isinstance(domains, list) or not isinstance(init_pop, list):
        raise ValueError("I-PRP spec requires 'domains' and 'initial_population' lists")
    mode = str(spec.get("mode", "min")).lower()
    if mode not in ("min", "max"):
        raise ValueError(f"I-PRP spec mode must be 'min' or 'max', got {mode!r}")

    unary = spec.get("unary") or []
    pairwise = spec.get("pairwise") or []
    costs = spec.get("costs") or []
    budget_limit = spec.get("budget_limit")
    if budget_limit is not None and not _is_finite_number(budget_limit):
        raise ValueError("budget_limit must be finite")

    def _feasible(cfg: Tuple[Any, ...]) -> bool:
        if budget_limit is None or not costs:
            return True
        tot = sum(float(costs[j][str(cfg[j])]) for j in range(len(cfg)))
        return tot <= float(budget_limit) + 1e-12

    def _score(cfg: Tuple[Any, ...]) -> float:
        val = 0.0
        for j, choice in enumerate(cfg):
            if j < len(unary):
                val += float(unary[j][str(choice)])
        for term in pairwise:
            i_idx = int(term["i"])
            j_idx = int(term["j"])
            key = f"{cfg[i_idx]}|{cfg[j_idx]}"
            table = term.get("weights") or {}
            if key in table:
                val += float(table[key])
        return val

    return iprp_polish(
        domains,
        init_pop,
        _score,
        elite_k=elite_k,
        max_rounds=max_rounds,
        max_evals=max_evals,
        maximize=(mode == "max"),
        feasible_fn=_feasible if budget_limit is not None else None,
    )


# =============================================================================
# Built-In Self-Test (--self-test)
# =============================================================================

def run_self_test() -> int:
    """Verify all five parity-gate subsystems offline with zero GPU."""
    checks: List[Tuple[str, bool, str]] = []

    def _chk(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))
        if not cond:
            print(f"[FAIL] {name}: {detail}", file=sys.stderr)

    # 1. epsilon_A logit parity
    ref = [[4.0, 1.0, 0.0, -1.0], [0.2, 5.0, 0.1, -0.5], [1.2, 1.1, 0.0, -2.0]]
    cand_ok = [[3.98, 1.01, 0.0, -1.0], [0.2, 4.97, 0.11, -0.5], [1.21, 1.09, 0.0, -2.0]]
    cand_bad = [[1.0, 4.0, 0.0, -1.0], [0.2, 5.0, 0.1, -0.5], [1.2, 1.1, 0.0, -2.0]]
    r_id = evaluate_logit_parity(ref, ref)
    _chk("logits_identical_pass", r_id["passed"] and r_id["metrics"]["mean_kl_nats"] == 0.0 and r_id["metrics"]["top1_agreement"] == 1.0)
    r_ok = evaluate_logit_parity(ref, cand_ok, ref_sequences=["a b c d e f g h"], cand_sequences=["a b c d e f g h"])
    _chk("logits_small_drift_pass", r_ok["passed"] and r_ok["metrics"]["mean_kl_nats"] < 0.001)
    r_bad = evaluate_logit_parity(ref, cand_bad)
    _chk("logits_flip_reject", (not r_bad["passed"]) and r_bad["metrics"]["confident_top1_agreement"] < 0.995)
    r_rep = evaluate_logit_parity(
        ref,
        cand_ok,
        ref_sequences=["one two three four five six seven eight nine ten"],
        cand_sequences=["one two three four one two three four one two three four"],
        max_rep4_delta=0.01,
    )
    _chk("logits_rep4_reject", (not r_rep["passed"]) and r_rep["metrics"]["rep4_delta"] > 0.3)

    # 2. 3-bucket chunk-boundary suite
    suite = generate_boundary_suite(64, answer_budget=4, offsets=(-2, -1, 0, 1, 2), variants_per_offset=2, seed=7)
    _chk("boundary_all_3_buckets", all(suite["bucket_counts"][b] > 0 for b in BOUNDARY_BUCKETS), str(suite["bucket_counts"]))
    _chk("boundary_exact_tokens", all(it["prompt_tokens"] == it["target_prompt_tokens"] for it in suite["items"]))
    perfect_out = {it["item_id"]: f"Code: {it['target_code']}" for it in suite["items"]}
    null_out = {it["item_id"]: (it["target_code"] if it["bucket"] == "none" else "1234") for it in suite["items"]}
    broken_out = {it["item_id"]: (it["target_code"] if it["bucket"] == "none" else "||||||") for it in suite["items"]}
    s_ref = score_boundary_suite(suite, perfect_out)
    s_null = score_boundary_suite(suite, null_out)
    s_brk = score_boundary_suite(suite, broken_out)
    _chk("boundary_score_ref_100", s_ref["overall"]["accuracy"] == 1.0)
    _chk("boundary_score_null_zero_comp", s_null["buckets"]["none"]["accuracy"] == 1.0 and s_null["compressed_pooled"]["passed"] == 0)

    # Substring false-positive protection
    sub_out = {it["item_id"]: f"9{it['target_code']}9" for it in suite["items"]}
    _chk("boundary_no_substring_fp", score_boundary_suite(suite, sub_out)["overall"]["passed"] == 0)

    # 3. Null-hypothesis acceptance gate
    ng_pass = evaluate_null_gate(s_ref, s_ref, s_null, val_nll_initial=2.5, val_nll_final=2.3)
    _chk("null_gate_pass", ng_pass["passed"])
    ng_tie = evaluate_null_gate(s_ref, s_brk, s_null)
    _chk("null_gate_reject_tie_zero", not ng_tie["passed"])
    ng_nll = evaluate_null_gate(s_ref, s_ref, s_null, val_nll_initial=5.436, val_nll_final=5.642)
    _chk("null_gate_reject_nll_regress", not ng_nll["passed"])

    # 4. Frozen provenance freeze + verify + tamper detection
    with tempfile.TemporaryDirectory(prefix="parity_gate_test_") as td:
        tp = Path(td)
        rep = tp / "run.json"
        _write_lf_json(
            rep,
            {
                "config": {"model": "demo", "seed": 42},
                "items": [
                    {"item_id": "m/1", "domain": "math", "subset": "s", "passed": True, "score": 1.0, "gold": "4", "normalized_extracted": "4", "raw_sha256": "aaaa"},
                    {"item_id": "c/1", "domain": "coding", "subset": "s", "passed": False, "score": 0.0, "gold": "pass@1", "normalized_extracted": "FAIL", "raw_sha256": "bbbb"},
                ],
            },
        )
        man = freeze_provenance_manifest([rep], label="selftest", model="demo", commit="0000000", base_dir=tp)
        vr_ok = verify_provenance_manifest(man, tp)
        _chk("provenance_verify_ok", vr_ok["verified"] and vr_ok["verdicts_checked"] == 2)
        # Tamper one boolean verdict
        tampered = _load_json_strict(rep)
        tampered["items"][1]["passed"] = True
        _write_lf_json(rep, tampered)
        vr_bad = verify_provenance_manifest(man, tp)
        _chk("provenance_detect_tamper", (not vr_bad["verified"]) and vr_bad["diff_count"] >= 2)

    # 5. I-PRP monotonic non-degradation & optimum recovery across a barrier
    # Elites (0,0,0,0) and (2,2,2,2) are both strict 1-opt local minima (-4 vs -2);
    # relinking visits recombinant (0,0,2,2) (-8) and intermediate 1-coord polish reaches (0,0,2,1) (-12).
    doms = [[0, 1, 2]] * 4

    def _coupled(x: Tuple[Any, ...]) -> float:
        if x == (0, 0, 2, 1):
            return -12.0
        if x == (0, 0, 2, 2):
            return -8.0
        d0 = sum(1 for v in x if v != 0)
        d2 = sum(1 for v in x if v != 2)
        return float(2 * min(d0, d2) - 4)

    res = iprp_polish(doms, [(0, 0, 0, 0), (2, 2, 2, 2)], _coupled, elite_k=4, max_rounds=4)
    monotone = all(res.history[i + 1] <= res.history[i] + 1e-12 for i in range(len(res.history) - 1))
    _chk("iprp_monotone_and_global", monotone and res.best_config == (0, 0, 2, 1) and res.best_score == -12.0, str(res.to_dict()))

    ok_n = sum(1 for _, ok, _ in checks if ok)
    print(f"PARITY_GATE SELF-TEST: {ok_n}/{len(checks)} PASSED")
    return EXIT_PASS if ok_n == len(checks) else EXIT_REJECT


# =============================================================================
# Markdown Formatting & CLI
# =============================================================================

def _format_markdown(doc: Dict[str, Any]) -> str:
    gate = doc.get("gate") or doc.get("kind") or "report"
    if gate == "epsilon_a_logits":
        m = doc["metrics"]
        conf_val = m["confident_top1_agreement"]
        conf_str = f"{100.0 * conf_val:.3f}%" if conf_val is not None else "N/A"
        lines = [
            f"### Distributional Parity Gate (`epsilon_A`) — **{doc['verdict']}**",
            "",
            "| Metric | Value | Threshold |",
            "|---|---:|---:|",
            f"| Positions / Vocab | `{m['num_positions']}` / `{m['vocab_size']}` | — |",
            f"| Mean KL (nats) | `{m['mean_kl_nats']:.6f}` | `<= {doc['thresholds']['max_kl']}` |",
            f"| P99 / Max KL (nats) | `{m['p99_kl_nats']:.6f}` / `{m['max_kl_nats']:.6f}` | — |",
            f"| Mean JS (nats) | `{m['mean_js_nats']:.6f}` | `{doc['thresholds']['max_js'] if doc['thresholds']['max_js'] is not None else '—'}` |",
            f"| Top-1 Exact | `{100.0 * m['top1_agreement']:.3f}%` ({m['top1_hits']}/{m['num_positions']}) | `>= {100.0 * doc['thresholds']['min_top1']:.2f}%` |",
            f"| Confident Top-1 (`p>={m['confident_threshold']:.2f}`) | `{conf_str}` ({m['confident_top1_hits']}/{m['confident_count']}) | `>= {100.0 * doc['thresholds']['min_conf_top1']:.2f}%` |",
            f"| Max-Abs Logit Drift | `{m['max_abs_logit_drift']:.6f}` | `{doc['thresholds']['max_abs_drift'] if doc['thresholds']['max_abs_drift'] is not None else '—'}` |",
            f"| Mean / Min Cosine | `{m['mean_cosine_similarity']:.6f}` / `{m['min_cosine_similarity']:.6f}` | `{doc['thresholds']['min_cosine'] if doc['thresholds']['min_cosine'] is not None else '—'}` |",
        ]
        if m["rep4_delta"] is not None:
            lines.append(f"| 4-Gram Rep Δ | `{m['rep4_delta']:+.6f}` (`{m['ref_rep4']:.4f} -> {m['cand_rep4']:.4f}`) | `<= {doc['thresholds']['max_rep4_delta']}` |")
        if doc["violations"]:
            lines.append("")
            lines.extend(f"- VIOLATION: {v}" for v in doc["violations"])
        return "\n".join(lines)

    if gate == "null_hypothesis_control":
        lines = [
            f"### Null-Hypothesis Control Gate — **{doc['verdict']}**",
            "",
            "| Bucket | N | Ref | Cand | Null Control | Δ vs Null | Δ vs Ref |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for b in BOUNDARY_BUCKETS:
            row = doc["buckets"][b]
            lines.append(
                f"| `{b}` | {row['total']} | {row['ref_passed']}/{row['total']} ({100*row['ref_acc']:.1f}%) | "
                f"{row['cand_passed']}/{row['total']} ({100*row['cand_acc']:.1f}%) | "
                f"{row['null_passed']}/{row['total']} ({100*row['null_acc']:.1f}%) | "
                f"{100*row['delta_vs_null']:+.1f} pp | {100*row['delta_vs_ref']:+.1f} pp |"
            )
        cp = doc["compressed_pooled"]
        lines.append(
            f"| **`compressed_pooled`** | **{cp['total']}** | **{cp['ref_passed']}/{cp['total']}** | "
            f"**{cp['cand_passed']}/{cp['total']}** | **{cp['null_passed']}/{cp['total']}** | "
            f"**{100*cp['delta_vs_null']:+.1f} pp** | **{100*cp['delta_vs_ref']:+.1f} pp** |"
        )
        if doc["validation_nll"] is not None:
            nv = doc["validation_nll"]
            lines.append(f"\nValidation NLL: `{nv['val_nll_initial']:.6f} -> {nv['val_nll_final']:.6f}` (`Δ={nv['delta_nll']:+.6f}`)")
        if doc["violations"]:
            lines.append("")
            lines.extend(f"- VIOLATION: {v}" for v in doc["violations"])
        return "\n".join(lines)

    return json.dumps(doc, indent=2, sort_keys=True)


def _parse_int_csv(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_kv_list(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for s in items:
        if "=" not in s:
            raise ValueError(f"--meta expects KEY=VALUE, got {s!r}")
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parity_gate.py",
        description="Clean-room distributional parity, boundary, null-control, provenance, and I-PRP gate.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in offline verification suite.")
    sub = parser.add_subparsers(dest="cmd")

    # compare-logits
    p_cl = sub.add_parser("compare-logits", help="Evaluate epsilon_A parity over paired logit files.")
    p_cl.add_argument("--ref", required=True, help="Reference logits JSON/JSONL.")
    p_cl.add_argument("--cand", required=True, help="Candidate logits JSON/JSONL.")
    p_cl.add_argument("--max-kl", type=float, default=0.02, help="Max mean forward KL in nats (default: 0.02).")
    p_cl.add_argument("--min-top1", type=float, default=0.98, help="Min top-1 agreement in [0,1] (default: 0.98).")
    p_cl.add_argument("--min-conf-top1", type=float, default=0.995, help="Min confident top-1 agreement (default: 0.995).")
    p_cl.add_argument("--conf-threshold", type=float, default=0.80, help="Confidence threshold p_ref_max (default: 0.80).")
    p_cl.add_argument("--max-rep4-delta", type=float, default=0.01, help="Max 4-gram repetition delta (default: 0.01).")
    p_cl.add_argument("--max-js", type=float, default=None, help="Optional max mean JS divergence in nats.")
    p_cl.add_argument("--max-abs-drift", type=float, default=None, help="Optional max abs logit drift.")
    p_cl.add_argument("--min-cosine", type=float, default=None, help="Optional min mean cosine similarity.")
    p_cl.add_argument("--out", default="", help="Write JSON output.")
    p_cl.add_argument("--out-md", default="", help="Write Markdown output.")

    # compare-runs
    p_cr = sub.add_parser("compare-runs", help="Evaluate parity over paired eval report JSONs.")
    p_cr.add_argument("--ref", required=True, help="Reference eval report JSON.")
    p_cr.add_argument("--cand", required=True, help="Candidate eval report JSON.")
    p_cr.add_argument("--max-kl", type=float, default=0.02)
    p_cr.add_argument("--min-top1", type=float, default=0.98)
    p_cr.add_argument("--min-conf-top1", type=float, default=0.995)
    p_cr.add_argument("--conf-threshold", type=float, default=0.80)
    p_cr.add_argument("--max-rep4-delta", type=float, default=0.01)
    p_cr.add_argument("--max-drop-pp", type=float, default=5.0)
    p_cr.add_argument("--max-loop-increase", type=int, default=2)
    p_cr.add_argument("--min-answer-agree", type=float, default=None)
    p_cr.add_argument("--require-logits", action="store_true")
    p_cr.add_argument("--out", default="")

    # gen-boundary-suite
    p_gb = sub.add_parser("gen-boundary-suite", help="Generate deterministic 3-bucket chunk-boundary suite.")
    p_gb.add_argument("--chunk-size", type=int, required=True, help="Boundary length C (e.g. 64, 512, 2048, 20480).")
    p_gb.add_argument("--answer-budget", type=int, default=4, help="Expected answer tokens (default: 4).")
    p_gb.add_argument("--offsets", default="-2,-1,0,1,2", help="Comma-separated offsets around C.")
    p_gb.add_argument("--no-uncompressed", action="store_true", help="Do not auto-prepend an uncompressed offset.")
    p_gb.add_argument("--variants", type=int, default=3, help="Variants per offset (default: 3).")
    p_gb.add_argument("--code-digits", type=int, default=4, help="Digits per recall code (default: 4).")
    p_gb.add_argument("--seed", type=int, default=42)
    p_gb.add_argument("--out", required=True, help="Output suite JSON path.")

    # score-boundary-suite
    p_sb = sub.add_parser("score-boundary-suite", help="Score model outputs against a 3-bucket suite.")
    p_sb.add_argument("--suite", required=True, help="Boundary suite JSON.")
    p_sb.add_argument("--outputs", required=True, help="Model outputs JSON.")
    p_sb.add_argument("--out", default="", help="Optional scored JSON path.")

    # null-gate
    p_ng = sub.add_parser("null-gate", help="Enforce strict improvement over null-hypothesis control.")
    p_ng.add_argument("--ref", required=True, help="Reference scored boundary JSON.")
    p_ng.add_argument("--cand", required=True, help="Candidate scored boundary JSON.")
    p_ng.add_argument("--null", required=True, dest="null_ctrl", help="Null-control scored boundary JSON.")
    p_ng.add_argument("--val-nll-initial", type=float, default=None)
    p_ng.add_argument("--val-nll-final", type=float, default=None)
    p_ng.add_argument("--min-margin", type=float, default=0.0)
    p_ng.add_argument("--allow-tie", action="store_true", help="Allow >= instead of strict > over null control.")
    p_ng.add_argument("--min-uncompressed-ratio", type=float, default=0.98)
    p_ng.add_argument("--max-drop-vs-ref", type=float, default=None)
    p_ng.add_argument("--max-nll-tolerance", type=float, default=0.0)
    p_ng.add_argument("--out", default="")
    p_ng.add_argument("--out-md", default="")

    # freeze-manifest
    p_fm = sub.add_parser("freeze-manifest", help="Create canonical SHA-256 provenance manifest.")
    p_fm.add_argument("--inputs", nargs="+", required=True, help="Eval report JSON paths.")
    p_fm.add_argument("--extra-files", nargs="*", default=[], help="Additional artifact files to pin.")
    p_fm.add_argument("--base-dir", default="", help="Base directory for portable relative keys.")
    p_fm.add_argument("--label", default="")
    p_fm.add_argument("--model", default="")
    p_fm.add_argument("--commit", default="")
    p_fm.add_argument("--meta", nargs="*", default=[], help="Extra KEY=VALUE metadata pairs.")
    p_fm.add_argument("--created-utc", default="", help="Optional deterministic ISO-8601 UTC timestamp.")
    p_fm.add_argument("--out", required=True, help="Output manifest JSON path.")

    # verify-manifest
    p_vm = sub.add_parser("verify-manifest", help="Verify frozen provenance manifest offline.")
    p_vm.add_argument("--manifest", required=True, help="Manifest JSON path.")
    p_vm.add_argument("--base-dir", default="", help="Directory containing pinned files (default: manifest dir).")
    p_vm.add_argument("--max-diffs", type=int, default=25)
    p_vm.add_argument("--out", default="")

    # iprp-polish
    p_ip = sub.add_parser("iprp-polish", help="Run categorical I-PRP polish on a JSON spec.")
    p_ip.add_argument("--spec", required=True, help="Discrete optimization spec JSON.")
    p_ip.add_argument("--elite-k", type=int, default=5)
    p_ip.add_argument("--max-rounds", type=int, default=8)
    p_ip.add_argument("--max-evals", type=int, default=None)
    p_ip.add_argument("--out", default="")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.cmd:
        parser.print_help()
        return EXIT_INVALID

    try:
        if args.cmd == "compare-logits":
            ref_l, ref_s = _load_logit_payload(Path(args.ref))
            cand_l, cand_s = _load_logit_payload(Path(args.cand))
            doc = evaluate_logit_parity(
                ref_l,
                cand_l,
                ref_sequences=ref_s,
                cand_sequences=cand_s,
                max_kl=args.max_kl,
                min_top1=args.min_top1,
                min_conf_top1=args.min_conf_top1,
                conf_threshold=args.conf_threshold,
                max_rep4_delta=args.max_rep4_delta,
                max_js=args.max_js,
                max_abs_drift=args.max_abs_drift,
                min_cosine=args.min_cosine,
            )
            md = _format_markdown(doc)
            print(md)
            if args.out:
                _write_lf_json(Path(args.out), doc)
            if args.out_md:
                _write_lf_text(Path(args.out_md), md + "\n")
            return EXIT_PASS if doc["passed"] else EXIT_REJECT

        if args.cmd == "compare-runs":
            doc = evaluate_run_parity(
                _load_json_strict(Path(args.ref)),
                _load_json_strict(Path(args.cand)),
                max_kl=args.max_kl,
                min_top1=args.min_top1,
                min_conf_top1=args.min_conf_top1,
                conf_threshold=args.conf_threshold,
                max_rep4_delta=args.max_rep4_delta,
                max_drop_pp=args.max_drop_pp,
                max_loop_increase=args.max_loop_increase,
                min_answer_agree=args.min_answer_agree,
                require_logits=args.require_logits,
            )
            print(json.dumps(doc, indent=2, sort_keys=True))
            if args.out:
                _write_lf_json(Path(args.out), doc)
            return EXIT_PASS if doc["passed"] else EXIT_REJECT

        if args.cmd == "gen-boundary-suite":
            suite = generate_boundary_suite(
                args.chunk_size,
                answer_budget=args.answer_budget,
                offsets=_parse_int_csv(args.offsets),
                include_uncompressed=not args.no_uncompressed,
                variants_per_offset=args.variants,
                code_digits=args.code_digits,
                seed=args.seed,
            )
            _write_lf_json(Path(args.out), suite)
            print(
                f"GENERATED {suite['total_items']} items (C={suite['chunk_size']}, "
                f"buckets={suite['bucket_counts']}, sha256={suite['suite_sha256'][:16]}...)"
            )
            return EXIT_PASS

        if args.cmd == "score-boundary-suite":
            scored = score_boundary_suite(
                _load_json_strict(Path(args.suite)),
                _load_json_strict(Path(args.outputs)),
            )
            if args.out:
                _write_lf_json(Path(args.out), scored)
            print(json.dumps({k: v for k, v in scored.items() if k != "items"}, indent=2, sort_keys=True))
            return EXIT_PASS

        if args.cmd == "null-gate":
            doc = evaluate_null_gate(
                _load_json_strict(Path(args.ref)),
                _load_json_strict(Path(args.cand)),
                _load_json_strict(Path(args.null_ctrl)),
                val_nll_initial=args.val_nll_initial,
                val_nll_final=args.val_nll_final,
                min_margin_over_null=args.min_margin,
                require_strict_beat=not args.allow_tie,
                min_uncompressed_ratio=args.min_uncompressed_ratio,
                max_drop_vs_ref=args.max_drop_vs_ref,
                max_nll_tolerance=args.max_nll_tolerance,
            )
            md = _format_markdown(doc)
            print(md)
            if args.out:
                _write_lf_json(Path(args.out), doc)
            if args.out_md:
                _write_lf_text(Path(args.out_md), md + "\n")
            return EXIT_PASS if doc["passed"] else EXIT_REJECT

        if args.cmd == "freeze-manifest":
            base_dir = Path(args.base_dir) if args.base_dir else Path(args.out).resolve().parent
            man = freeze_provenance_manifest(
                [Path(p) for p in args.inputs],
                label=args.label,
                model=args.model,
                commit=args.commit,
                extra_files=[Path(p) for p in args.extra_files],
                metadata=_parse_kv_list(args.meta),
                base_dir=base_dir,
                created_utc=args.created_utc or None,
            )
            _write_lf_json(Path(args.out), man)
            print(
                f"FROZEN {man['total_files']} files / {man['total_runs']} runs / "
                f"{man['total_passed']}/{man['total_verdicts']} passed | "
                f"manifest_sha256={man['manifest_sha256']} | "
                f"files_sha256={man['files_sha256']} | "
                f"verdicts_sha256={man['verdicts_sha256']}"
            )
            return EXIT_PASS

        if args.cmd == "verify-manifest":
            mpath = Path(args.manifest)
            base_dir = Path(args.base_dir) if args.base_dir else mpath.resolve().parent
            res = verify_provenance_manifest(
                _load_json_strict(mpath),
                base_dir,
                max_diffs=args.max_diffs,
            )
            print(json.dumps(res, indent=2, sort_keys=True))
            if args.out:
                _write_lf_json(Path(args.out), res)
            return EXIT_PASS if res["verified"] else EXIT_REJECT

        if args.cmd == "iprp-polish":
            res = _run_iprp_spec(
                _load_json_strict(Path(args.spec)),
                elite_k=args.elite_k,
                max_rounds=args.max_rounds,
                max_evals=args.max_evals,
            )
            doc = res.to_dict()
            print(json.dumps(doc, indent=2, sort_keys=True))
            if args.out:
                _write_lf_json(Path(args.out), doc)
            return EXIT_PASS
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"INVALID_INPUT: {exc}", file=sys.stderr)
        return EXIT_INVALID

    return EXIT_INVALID


if __name__ == "__main__":
    raise SystemExit(main())
