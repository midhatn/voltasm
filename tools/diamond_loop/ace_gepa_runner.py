# SPDX-License-Identifier: MIT
"""In-RAM ACE/GEPA Playbook & Multi-Agent Verifier Runner for ``voltasm --serve``.

Connects to an OpenAI-compatible ``voltasm --serve`` endpoint, orchestrates
verifier-gated candidate synthesis using ``tree_verifier.ParallelTreeVerifier``,
and evolves a compact in-RAM playbook of verified strategies (zero disk writes,
strictly bounded token budget).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .tree_verifier import ParallelTreeVerifier, VerificationResult
except ImportError:
    from tree_verifier import ParallelTreeVerifier, VerificationResult  # type: ignore


@dataclasses.dataclass
class PlaybookBullet:
    """Single deduplicated in-RAM strategy bullet curated from verified wins."""

    bullet_id: str
    category: str
    text: str
    helpful: int = 0
    harmful: int = 0

    @property
    def score(self) -> float:
        return (self.helpful + 1.0) / (self.helpful + self.harmful + 2.0)


@dataclasses.dataclass
class EvalTask:
    """Held-out math or Python coding task with deterministic verification."""

    task_id: str
    kind: str  # "math" or "code"
    prompt: str
    expected: str = ""
    test_code: str = ""


@dataclasses.dataclass
class EvalOutcome:
    """Result of evaluating a single task under a specific inference configuration."""

    task_id: str
    kind: str
    passed: bool
    latency_ms: float
    completion_tokens: int
    attempts: int
    extracted: str
    error: str = ""


class InMemoryACEPlaybook:
    """Zero-disk RAM-only ACE/GEPA strategy playbook with Pareto pruning."""

    def __init__(self, max_bullets: int = 8) -> None:
        self.max_bullets = max(1, int(max_bullets))
        self._bullets: Dict[str, PlaybookBullet] = {}

    def add_or_update(self, category: str, text: str, helpful: bool = True) -> PlaybookBullet:
        norm = " ".join(text.strip().split())
        bid = hashlib.sha256(f"{category}:{norm.lower()}".encode("utf-8")).hexdigest()[:12]
        if bid not in self._bullets:
            self._bullets[bid] = PlaybookBullet(bullet_id=bid, category=category, text=norm)
        b = self._bullets[bid]
        if helpful:
            b.helpful += 1
        else:
            b.harmful += 1
        self._prune()
        return b

    def _prune(self) -> None:
        if len(self._bullets) <= self.max_bullets:
            return
        ordered = sorted(
            self._bullets.values(),
            key=lambda b: (b.score, b.helpful, -len(b.text)),
            reverse=True,
        )
        self._bullets = {b.bullet_id: b for b in ordered[: self.max_bullets]}

    def render(self, category: Optional[str] = None) -> str:
        items = [
            b
            for b in self._bullets.values()
            if (category is None or b.category == category or b.category == "general")
        ]
        if not items:
            return ""
        items.sort(key=lambda b: (b.score, b.helpful), reverse=True)
        lines = ["Verified problem-solving rules (follow strictly):"]
        for idx, b in enumerate(items, 1):
            lines.append(f"{idx}. {b.text}")
        return "\n".join(lines)

    def snapshot(self) -> List[Dict[str, Any]]:
        return [dataclasses.asdict(b) for b in self._bullets.values()]


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block, or raw ``def `` body fallback."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"(^def\s+\w+\(.*)", text, flags=re.M | re.S)
    return m.group(1).strip() if m else text.strip()


def extract_final_number(text: str) -> str:
    """Extract final numeric/boxed answer from reasoning + answer text."""
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed[-1].strip().replace(",", "").replace("$", "")
    ans_line = re.findall(
        r"(?:final answer|answer)\s*(?:is|:|=)\s*\$?\s*([-+]?\d+(?:\.\d+)?(?:/\d+)?)",
        text,
        flags=re.I,
    )
    if ans_line:
        return ans_line[-1].strip()
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1].strip() if nums else ""


def check_math_answer(extracted: str, expected: str) -> bool:
    """Compare extracted numeric/rational string against ground truth exactly."""
    ex = extracted.strip().replace(",", "").replace(" ", "")
    gt = expected.strip().replace(",", "").replace(" ", "")
    if not ex:
        return False
    if ex == gt:
        return True
    try:
        def _to_float(s: str) -> float:
            if "/" in s:
                n, d = s.split("/", 1)
                return float(n) / float(d)
            return float(s)

        return abs(_to_float(ex) - _to_float(gt)) <= 1e-6
    except (ValueError, ZeroDivisionError):
        return False


class VoltasmHTTPClient:
    """Minimal zero-dependency OpenAI-compatible client for ``voltasm --serve``."""

    def __init__(self, base_url: str = "http://127.0.0.1:18088", timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def chat(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        loop_t: Optional[int] = None,
    ) -> Tuple[str, str, Dict[str, Any], float]:
        payload: Dict[str, Any] = {
            "model": "voltasm",
            "messages": list(messages),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if loop_t is not None:
            payload["loop_t"] = int(loop_t)
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        msg = data["choices"][0]["message"]
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        usage = data.get("usage") or {}
        return reasoning, content, usage, dt_ms


class ACEGEPARunner:
    """Verifier-guided multi-candidate + ACE/GEPA playbook evaluation runner."""

    def __init__(
        self,
        client: VoltasmHTTPClient,
        verifier: Optional[ParallelTreeVerifier] = None,
        playbook: Optional[InMemoryACEPlaybook] = None,
    ) -> None:
        self.client = client
        self.verifier = verifier or ParallelTreeVerifier(max_workers=8, default_timeout_s=2.0)
        self.playbook = playbook or InMemoryACEPlaybook(max_bullets=8)
        # Seed compact general verification heuristics
        self.playbook.add_or_update(
            "math",
            "Verify every arithmetic step backward and put only the exact final number in \\boxed{...}.",
            helpful=True,
        )
        self.playbook.add_or_update(
            "code",
            "Return a single clean ```python``` block implementing the exact required function signature with edge-case checks.",
            helpful=True,
        )

    def _verify_candidate(self, task: EvalTask, answer_text: str) -> Tuple[bool, str, str]:
        if task.kind == "math":
            extracted = extract_final_number(answer_text)
            ok = check_math_answer(extracted, task.expected)
            if ok:
                return True, extracted, ""
            # Never leak ground-truth task.expected into retry feedback!
            err = (
                f"extracted answer {extracted!r} failed verification; re-check arithmetic and final formatting"
                if extracted
                else "no final numeric answer could be extracted; end with \\boxed{...}"
            )
            return False, extracted, err
        code = extract_python_code(answer_text)
        res: VerificationResult = self.verifier.submit_python(
            branch_id=task.task_id,
            code=code,
            test_harness=task.test_code,
            timeout_s=2.0,
        ).result()
        ok = bool(res.passed)
        err = "" if ok else (res.stderr or res.stdout or res.status or "test_failed")[:200]
        return ok, code[:120], err

    def solve_task(
        self,
        task: EvalTask,
        *,
        loop_t: int = 2,
        max_tokens: int = 768,
        use_playbook: bool = False,
        max_attempts: int = 1,
        retry_temp: float = 0.0,
    ) -> EvalOutcome:
        total_ms = 0.0
        total_toks = 0
        last_ext = ""
        last_err = ""
        sys_prompt = self.playbook.render(task.kind) if use_playbook else ""

        for attempt in range(1, max(1, int(max_attempts)) + 1):
            msgs: List[Dict[str, str]] = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            user_text = task.prompt
            if attempt > 1 and last_err:
                user_text = (
                    f"{task.prompt}\n\n"
                    f"Previous attempt failed verification ({last_err}). "
                    f"Fix the error carefully and double-check all edge cases."
                )
            msgs.append({"role": "user", "content": user_text})
            temp = 0.0 if attempt == 1 else retry_temp
            reasoning, content, usage, dt_ms = self.client.chat(
                msgs, max_tokens=max_tokens, temperature=temp, loop_t=loop_t
            )
            total_ms += dt_ms
            total_toks += int(usage.get("completion_tokens", 0))
            target_text = content if content.strip() else reasoning
            ok, extracted, err = self._verify_candidate(task, target_text)
            last_ext, last_err = extracted, err
            if ok:
                if use_playbook and attempt > 1:
                    self.playbook.add_or_update(
                        task.kind,
                        f"Avoid error class seen on {task.task_id}: double-check boundary/sign conditions before finalizing.",
                        helpful=True,
                    )
                return EvalOutcome(
                    task_id=task.task_id,
                    kind=task.kind,
                    passed=True,
                    latency_ms=total_ms,
                    completion_tokens=total_toks,
                    attempts=attempt,
                    extracted=extracted,
                    error="",
                )
        return EvalOutcome(
            task_id=task.task_id,
            kind=task.kind,
            passed=False,
            latency_ms=total_ms,
            completion_tokens=total_toks,
            attempts=max(1, int(max_attempts)),
            extracted=last_ext,
            error=last_err,
        )
