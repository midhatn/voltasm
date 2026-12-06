# SPDX-License-Identifier: MIT
"""
Project Diamond-Loop: Verifier-Pruned `B=8..16` Branching Tree Search,
Mid-Thought Parallel CPU Sandbox Verifier, `GEPA / ACE` RAM Playbook Curator,
and Forkable-State `voltasm --serve` Daemon Protocol.

Components:
  1. Forkable-State Daemon Protocol (`ForkableStateProtocol`, `AsmLlmServeRPCClient`,
     `LocalForkableDaemon`): supports `fork_state`, `restore_state`, `kill_branch`,
     `step_batch`, and `attach_playbook` for `B=8..16` parallel trajectories.
  2. `ParallelBranchVerifier`: OS-isolated multi-process CPU verification pool
     (deterministic AST safety, sandboxed Python/pytest execution with strict
     wall-clock timeout & crash containment, exact SymPy/numeric math verification;
     ZERO LLM-as-judge).
  3. `VerifierPrunedTreeSearch`: overlaps mid-thought CPU verification with GPU
     `step_batch`, immediately pruning failed branches (`kill_branch`) and cloning
     winning GDN+KV handles (`fork_state`).
  4. `ACEPlaybookCurator` (`GEPA` + `ACE`): structured, versioned, deduplicated
     `Generator -> Reflector -> Curator` incremental delta playbooks mapped to
     `121 GiB` host-RAM prefix cache snapshot IDs (`Qwen3.8-27B` hybrid byte math).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

try:
    import sympy as _sympy
    _HAS_SYMPY = True
except ImportError:
    _sympy = None  # type: ignore[assignment]
    _HAS_SYMPY = False


# =============================================================================
# 1. Forkable-State `voltasm --serve` Daemon Protocol (`B=8..16`)
# =============================================================================

MAX_SUPPORTED_BRANCHES = 16


@dataclass
class BranchHandle:
    """Handle to an active GPU GDN+KV trajectory slot inside `voltasm --serve`."""

    branch_id: str
    parent_id: Optional[str]
    gdn_state_handle: str
    kv_cache_handle: str
    playbook_snapshot_id: Optional[str] = None
    depth: int = 0
    tokens_generated: int = 0
    alive: bool = True
    score: float = 0.0
    tag: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BranchHandle":
        return cls(**dict(d))


@dataclass
class StepResult:
    """Output of a single batched decode step for one branch."""

    branch_id: str
    new_token_ids: List[int]
    new_text: str
    full_text: str
    finished: bool = False
    loop_passes_used: int = 1
    logprob_sum: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "StepResult":
        return cls(**dict(d))


class ForkableStateProtocol:
    """Canonical client interface for forkable GDN+KV state serving (`voltasm --serve`)."""

    def fork_state(self, parent_branch_id: str, count: int = 1, tag: str = "") -> List[BranchHandle]:
        raise NotImplementedError

    def restore_state(self, snapshot_id: str, branch_id: Optional[str] = None) -> BranchHandle:
        raise NotImplementedError

    def kill_branch(self, branch_id: str) -> bool:
        raise NotImplementedError

    def step_batch(
        self,
        branch_ids: Sequence[str],
        max_tokens: int = 16,
        temperature: float = 0.6,
        loop_passes: Union[int, str] = "auto",
    ) -> Dict[str, StepResult]:
        raise NotImplementedError

    def attach_playbook(self, branch_id: str, playbook_snapshot_id: str) -> BranchHandle:
        raise NotImplementedError


class AsmLlmServeRPCClient(ForkableStateProtocol):
    """
    Wire-level JSON-RPC 2.0 client for `voltasm --serve` forkable-state daemon.
    Takes any synchronous byte transport `(request_bytes) -> response_bytes`
    (Unix socket, TCP stream, or in-process mock transport for CPU tests).
    """

    def __init__(
        self,
        transport: Callable[[bytes], bytes],
        max_branches: int = MAX_SUPPORTED_BRANCHES,
    ) -> None:
        if not (1 <= max_branches <= MAX_SUPPORTED_BRANCHES):
            raise ValueError(f"max_branches must be in [1, {MAX_SUPPORTED_BRANCHES}], got {max_branches}")
        self._transport = transport
        self.max_branches = int(max_branches)
        self._req_id = 0
        self._lock = threading.Lock()

    def _call(self, method: str, params: Dict[str, Any]) -> Any:
        with self._lock:
            self._req_id += 1
            rid = self._req_id
        frame = (
            json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}, sort_keys=True)
            + "\n"
        ).encode("utf-8")
        raw_resp = self._transport(frame)
        resp = json.loads(raw_resp.decode("utf-8"))
        if resp.get("id") != rid:
            raise RuntimeError(f"RPC id mismatch: expected {rid}, got {resp.get('id')}")
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            raise RuntimeError(f"voltasm --serve RPC error ({err.get('code')}): {err.get('message')}")
        return resp["result"]

    def fork_state(self, parent_branch_id: str, count: int = 1, tag: str = "") -> List[BranchHandle]:
        if count < 1 or count > self.max_branches:
            raise ValueError(f"fork_state count must be in [1, {self.max_branches}], got {count}")
        res = self._call("fork_state", {"parent_branch_id": parent_branch_id, "count": int(count), "tag": tag})
        return [BranchHandle.from_dict(x) for x in res["handles"]]

    def restore_state(self, snapshot_id: str, branch_id: Optional[str] = None) -> BranchHandle:
        res = self._call("restore_state", {"snapshot_id": snapshot_id, "branch_id": branch_id})
        return BranchHandle.from_dict(res["handle"])

    def kill_branch(self, branch_id: str) -> bool:
        res = self._call("kill_branch", {"branch_id": branch_id})
        return bool(res["killed"])

    def step_batch(
        self,
        branch_ids: Sequence[str],
        max_tokens: int = 16,
        temperature: float = 0.6,
        loop_passes: Union[int, str] = "auto",
    ) -> Dict[str, StepResult]:
        if not branch_ids:
            return {}
        if len(branch_ids) > self.max_branches:
            raise ValueError(f"step_batch size {len(branch_ids)} exceeds max_branches={self.max_branches}")
        res = self._call(
            "step_batch",
            {
                "branch_ids": list(branch_ids),
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "loop_passes": loop_passes,
            },
        )
        return {bid: StepResult.from_dict(sr) for bid, sr in res["steps"].items()}

    def attach_playbook(self, branch_id: str, playbook_snapshot_id: str) -> BranchHandle:
        res = self._call(
            "attach_playbook",
            {"branch_id": branch_id, "playbook_snapshot_id": playbook_snapshot_id},
        )
        return BranchHandle.from_dict(res["handle"])


@dataclass
class _InternalBranchState:
    handle: BranchHandle
    gdn_state: List[float]
    kv_tokens: List[int]
    text: str
    step_index: int = 0
    finished: bool = False


class LocalForkableDaemon(ForkableStateProtocol):
    """
    Thread-safe in-memory reference daemon implementing the exact `voltasm --serve`
    forkable GDN+KV state protocol (for CPU testing and offline simulation).
    """

    def __init__(
        self,
        step_fn: Callable[[_InternalBranchState, int, float, Union[int, str]], Tuple[List[int], str, bool, int]],
        max_branches: int = MAX_SUPPORTED_BRANCHES,
    ) -> None:
        if not (1 <= max_branches <= MAX_SUPPORTED_BRANCHES):
            raise ValueError(f"max_branches must be in [1, {MAX_SUPPORTED_BRANCHES}]")
        self._step_fn = step_fn
        self.max_branches = int(max_branches)
        self._lock = threading.Lock()
        self._branches: Dict[str, _InternalBranchState] = {}
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._seq_id = 0
        self._handle_id = 0

    def _next_branch_id(self, prefix: str = "br") -> str:
        self._seq_id += 1
        return f"{prefix}_{self._seq_id:04d}"

    def _next_handle(self, kind: str) -> str:
        self._handle_id += 1
        return f"{kind}_{self._handle_id:06d}"

    def register_snapshot(
        self,
        snapshot_id: str,
        initial_text: str = "",
        kv_tokens: Optional[Sequence[int]] = None,
        gdn_state: Optional[Sequence[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self._snapshots[snapshot_id] = {
                "text": str(initial_text),
                "kv_tokens": list(kv_tokens or []),
                "gdn_state": list(gdn_state or [0.0, 0.0, 0.0, 0.0]),
                "metadata": dict(metadata or {}),
            }

    def active_branch_count(self) -> int:
        with self._lock:
            return sum(1 for b in self._branches.values() if b.handle.alive)

    def get_internal_state(self, branch_id: str) -> _InternalBranchState:
        with self._lock:
            if branch_id not in self._branches:
                raise KeyError(f"Unknown branch_id {branch_id!r}")
            return copy.deepcopy(self._branches[branch_id])

    def restore_state(self, snapshot_id: str, branch_id: Optional[str] = None) -> BranchHandle:
        with self._lock:
            if snapshot_id not in self._snapshots:
                raise KeyError(f"Unknown RAM prefix snapshot_id {snapshot_id!r}")
            alive = sum(1 for b in self._branches.values() if b.handle.alive)
            if alive >= self.max_branches:
                raise RuntimeError(f"Active branch limit ({self.max_branches}) reached.")
            snap = self._snapshots[snapshot_id]
            bid = branch_id or self._next_branch_id("root")
            handle = BranchHandle(
                branch_id=bid,
                parent_id=None,
                gdn_state_handle=self._next_handle("gdn"),
                kv_cache_handle=self._next_handle("kv"),
                playbook_snapshot_id=snapshot_id,
                depth=0,
                tokens_generated=len(snap["kv_tokens"]),
                alive=True,
                metadata=dict(snap["metadata"]),
            )
            self._branches[bid] = _InternalBranchState(
                handle=handle,
                gdn_state=list(snap["gdn_state"]),
                kv_tokens=list(snap["kv_tokens"]),
                text=str(snap["text"]),
            )
            return copy.deepcopy(handle)

    def fork_state(self, parent_branch_id: str, count: int = 1, tag: str = "") -> List[BranchHandle]:
        if count < 1:
            raise ValueError("fork_state count must be >= 1")
        with self._lock:
            if parent_branch_id not in self._branches:
                raise KeyError(f"Unknown parent_branch_id {parent_branch_id!r}")
            parent = self._branches[parent_branch_id]
            if not parent.handle.alive:
                raise RuntimeError(f"Cannot fork dead branch {parent_branch_id!r}")
            alive = sum(1 for b in self._branches.values() if b.handle.alive)
            if alive + count > self.max_branches:
                raise RuntimeError(
                    f"Forking {count} branches from {alive} active exceeds max_branches={self.max_branches}"
                )
            created: List[BranchHandle] = []
            for _ in range(count):
                cid = self._next_branch_id("br")
                h = BranchHandle(
                    branch_id=cid,
                    parent_id=parent_branch_id,
                    gdn_state_handle=self._next_handle("gdn"),
                    kv_cache_handle=self._next_handle("kv"),
                    playbook_snapshot_id=parent.handle.playbook_snapshot_id,
                    depth=parent.handle.depth + 1,
                    tokens_generated=parent.handle.tokens_generated,
                    alive=True,
                    score=parent.handle.score,
                    tag=tag,
                    metadata=copy.deepcopy(parent.handle.metadata),
                )
                self._branches[cid] = _InternalBranchState(
                    handle=h,
                    gdn_state=list(parent.gdn_state),
                    kv_tokens=list(parent.kv_tokens),
                    text=parent.text,
                    step_index=parent.step_index,
                    finished=parent.finished,
                )
                created.append(copy.deepcopy(h))
            return created

    def kill_branch(self, branch_id: str) -> bool:
        with self._lock:
            st = self._branches.get(branch_id)
            if st is None or not st.handle.alive:
                return False
            st.handle.alive = False
            return True

    def attach_playbook(self, branch_id: str, playbook_snapshot_id: str) -> BranchHandle:
        with self._lock:
            if branch_id not in self._branches:
                raise KeyError(f"Unknown branch_id {branch_id!r}")
            if playbook_snapshot_id not in self._snapshots:
                raise KeyError(f"Unknown playbook_snapshot_id {playbook_snapshot_id!r}")
            st = self._branches[branch_id]
            if not st.handle.alive:
                raise RuntimeError(f"Cannot attach playbook to dead branch {branch_id!r}")
            snap = self._snapshots[playbook_snapshot_id]
            st.handle.playbook_snapshot_id = playbook_snapshot_id
            st.handle.metadata["playbook_attached"] = playbook_snapshot_id
            # Merge playbook GDN signature without silently truncating mismatched lengths
            snap_gdn = snap["gdn_state"]
            max_len = max(len(st.gdn_state), len(snap_gdn))
            merged_gdn = []
            for i in range(max_len):
                a = st.gdn_state[i] if i < len(st.gdn_state) else 0.0
                b = snap_gdn[i] if i < len(snap_gdn) else 0.0
                merged_gdn.append(a + b)
            st.gdn_state = merged_gdn
            return copy.deepcopy(st.handle)

    def step_batch(
        self,
        branch_ids: Sequence[str],
        max_tokens: int = 16,
        temperature: float = 0.6,
        loop_passes: Union[int, str] = "auto",
    ) -> Dict[str, StepResult]:
        if len(branch_ids) > self.max_branches:
            raise ValueError(f"Batch size {len(branch_ids)} exceeds max_branches={self.max_branches}")
        out: Dict[str, StepResult] = {}
        with self._lock:
            for bid in branch_ids:
                if bid not in self._branches:
                    raise KeyError(f"Unknown branch_id {bid!r}")
                st = self._branches[bid]
                if not st.handle.alive:
                    raise RuntimeError(f"Cannot step dead branch {bid!r}")
                new_ids, new_txt, done, passes_used = self._step_fn(st, max_tokens, temperature, loop_passes)
                st.kv_tokens.extend(new_ids)
                st.text += new_txt
                st.step_index += 1
                st.finished = bool(done)
                st.handle.tokens_generated += len(new_ids)
                # Update deterministic mock GDN state signature
                sig = float(sum(new_ids) % 97) / 97.0 if new_ids else 0.0
                st.gdn_state = [0.9 * v + 0.1 * (sig + 0.01 * i) for i, v in enumerate(st.gdn_state)]
                out[bid] = StepResult(
                    branch_id=bid,
                    new_token_ids=list(new_ids),
                    new_text=new_txt,
                    full_text=st.text,
                    finished=st.finished,
                    loop_passes_used=int(passes_used),
                    logprob_sum=-0.1 * len(new_ids),
                )
        return out

    def handle_jsonrpc(self, request_bytes: bytes) -> bytes:
        """Process one newline-delimited JSON-RPC 2.0 wire frame."""
        req = json.loads(request_bytes.decode("utf-8"))
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        try:
            if method == "fork_state":
                hs = self.fork_state(
                    parent_branch_id=params["parent_branch_id"],
                    count=int(params.get("count", 1)),
                    tag=str(params.get("tag", "")),
                )
                result: Any = {"handles": [h.to_dict() for h in hs]}
            elif method == "restore_state":
                h = self.restore_state(
                    snapshot_id=params["snapshot_id"],
                    branch_id=params.get("branch_id"),
                )
                result = {"handle": h.to_dict()}
            elif method == "kill_branch":
                killed = self.kill_branch(branch_id=params["branch_id"])
                result = {"killed": killed}
            elif method == "step_batch":
                steps = self.step_batch(
                    branch_ids=params["branch_ids"],
                    max_tokens=int(params.get("max_tokens", 16)),
                    temperature=float(params.get("temperature", 0.6)),
                    loop_passes=params.get("loop_passes", "auto"),
                )
                result = {"steps": {k: v.to_dict() for k, v in steps.items()}}
            elif method == "attach_playbook":
                h = self.attach_playbook(
                    branch_id=params["branch_id"],
                    playbook_snapshot_id=params["playbook_snapshot_id"],
                )
                result = {"handle": h.to_dict()}
            else:
                raise ValueError(f"Unknown RPC method {method!r}")
            resp = {"jsonrpc": "2.0", "id": rid, "result": result, "error": None}
        except Exception as exc:
            resp = {
                "jsonrpc": "2.0",
                "id": rid,
                "result": None,
                "error": {"code": -32000, "message": f"{type(exc).__name__}: {exc}"},
            }
        return (json.dumps(resp, sort_keys=True) + "\n").encode("utf-8")


# =============================================================================
# 2. Mid-Thought Parallel CPU Verifier (Zero LLM-as-Judge!)
# =============================================================================

DEFAULT_FORBIDDEN_IMPORTS: Tuple[str, ...] = (
    "subprocess",
    "socket",
    "ctypes",
    "shutil",
    "multiprocessing",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "importlib",
    "builtins",
    "posix",
    "nt",
    "pty",
    "fcntl",
    "webbrowser",
    "pickle",
)

DEFAULT_FORBIDDEN_CALLS: Tuple[str, ...] = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
)


@dataclass
class VerificationResult:
    """Deterministic outcome of CPU code/AST/math verification."""

    branch_id: str
    verifier_kind: str  # "python", "ast", "math"
    passed: bool
    status: str         # "PASS", "FAIL", "TIMEOUT", "AST_REJECT", "CRASH"
    score: float        # 1.0 on full pass, 0.0 on fail
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    evidence_hash: str


def _hash_evidence(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def verify_python_ast(
    code: str,
    forbidden_imports: Sequence[str] = DEFAULT_FORBIDDEN_IMPORTS,
    forbidden_calls: Sequence[str] = DEFAULT_FORBIDDEN_CALLS,
) -> Tuple[bool, str]:
    """Parse candidate Python code and reject syntax errors or disallowed sandbox calls."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    forb_imp = set(forbidden_imports)
    forb_call = set(forbidden_calls)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forb_imp:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in forb_imp:
                return False, f"Forbidden from-import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forb_call:
                return False, f"Forbidden call: {node.func.id}()"
            if isinstance(node.func, ast.Attribute) and node.func.attr in forb_call:
                return False, f"Forbidden attribute call: .{node.func.attr}()"
    return True, "OK"


def _extract_boxed_or_raw(text: str) -> str:
    """Extract the last `\\boxed{...}` span (supporting nested braces) or return trimmed text."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    return text.strip()


_SAFE_MATH_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "factorial": math.factorial,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
}

_DISALLOWED_MATH_NAMES: Set[str] = {
    "True",
    "False",
    "None",
    "lambda",
    "import",
    "__import__",
    "eval",
    "exec",
    "open",
    "compile",
    "getattr",
    "setattr",
    "globals",
    "locals",
    "builtins",
    "__builtins__",
}


def _extract_brace_group(text: str, start_brace: int) -> Tuple[str, int]:
    """Extract balanced `{...}` contents starting at `start_brace`, returning `(inner, next_pos)`."""
    if start_brace >= len(text) or text[start_brace] != "{":
        raise ValueError("Expected '{' in LaTeX macro")
    depth = 1
    pos = start_brace + 1
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise ValueError("Unbalanced braces in LaTeX expression")
    return text[start_brace + 1 : pos - 1], pos


def _replace_latex_macros(s: str) -> str:
    """Deterministically expand safe LaTeX math macros (`\\frac`, `\\sqrt`, `\\cdot`, `\\pi`, ...)."""
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|quad|qquad|\s)", " ", s)
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = re.sub(r"\\pi\b", "pi", s)
    s = re.sub(r"\\(?:sin|cos|tan|exp|log|ln)\b", lambda m: m.group(0)[1:], s)

    # Recursively expand \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}, and \sqrt{a}
    for _ in range(16):
        m_frac = re.search(r"\\[dt]?frac\s*\{", s)
        if m_frac:
            b1 = s.find("{", m_frac.start())
            num, p1 = _extract_brace_group(s, b1)
            while p1 < len(s) and s[p1].isspace():
                p1 += 1
            den, p2 = _extract_brace_group(s, p1)
            s = s[: m_frac.start()] + f"(({num})/({den}))" + s[p2:]
            continue
        m_sqrt = re.search(r"\\sqrt\s*\{", s)
        if m_sqrt:
            b1 = s.find("{", m_sqrt.start())
            arg, p1 = _extract_brace_group(s, b1)
            s = s[: m_sqrt.start()] + f"sqrt({arg})" + s[p1:]
            continue
        break

    # Remove thousands separators between digits (e.g., 1,000 -> 1000)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Convert `^{...}` to `**(...)` and remaining `^` to `**`
    while "^{" in s:
        idx = s.find("^{")
        inner, nxt = _extract_brace_group(s, idx + 1)
        s = s[:idx] + f"**({inner})" + s[nxt:]
    s = s.replace("^", "**")
    return s.strip()


def _insert_implicit_multiplication(s: str) -> str:
    """Insert explicit `*` for standard algebraic implicit multiplication (e.g. `2x`, `2(x+1)`)."""
    s = re.sub(r"(\d)\s*([A-Za-z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([0-9A-Za-z(])", r")*\1", s)
    return s


def _validate_and_normalize_math_expr(expr: str) -> Tuple[str, ast.AST]:
    """
    Strictly sanitize, normalize, and AST-validate a math expression BEFORE any
    symbolic or numeric evaluation (eliminates arbitrary code execution via sympify!).
    """
    s = _replace_latex_macros(expr)
    if not s or len(s) > 512:
        raise ValueError("Empty or overlong mathematical expression")
    if any(tok in s for tok in ("__", "'", '"', ";", "[", "]", "{", "}", "\\", "=", "<", ">", "~", "`", "\n", "\r")):
        raise ValueError("Disallowed token or syntax in mathematical expression")
    s = _insert_implicit_multiplication(s)
    node = ast.parse(s, mode="eval").body

    func_names = {k for k, v in _SAFE_MATH_FUNCS.items() if callable(v)}

    def _check(n: ast.AST) -> None:
        if isinstance(n, ast.Constant):
            # Explicitly reject bool (bool is a subclass of int in Python!)
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                raise ValueError(f"Disallowed constant type: {type(n.value).__name__}")
            return
        if isinstance(n, ast.Name):
            if n.id in _DISALLOWED_MATH_NAMES or n.id.startswith("_"):
                raise ValueError(f"Disallowed identifier: {n.id}")
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            _check(n.operand)
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            _check(n.left)
            _check(n.right)
            return
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in func_names or n.keywords:
                raise ValueError("Disallowed function call in mathematical expression")
            for a in n.args:
                _check(a)
            return
        raise ValueError(f"Disallowed AST node in mathematical expression: {type(n).__name__}")

    _check(node)
    return s, node


def _safe_numeric_eval(expr: str) -> float:
    """Safely evaluate a pure arithmetic expression via allowlisted AST (zero eval())."""
    _, node = _validate_and_normalize_math_expr(expr)

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and not isinstance(n.value, bool) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in _SAFE_MATH_FUNCS and isinstance(_SAFE_MATH_FUNCS[n.id], (int, float)):
            return float(_SAFE_MATH_FUNCS[n.id])
        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.UAdd):
                return +v
            if isinstance(n.op, ast.USub):
                return -v
            raise ValueError("Unsupported unary operator")
        if isinstance(n, ast.BinOp):
            l, r = _eval(n.left), _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.Div):
                return l / r
            if isinstance(n.op, ast.Pow):
                return l ** r
            raise ValueError("Unsupported binary operator")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and callable(_SAFE_MATH_FUNCS.get(n.func.id)):
            args = [_eval(a) for a in n.args]
            return float(_SAFE_MATH_FUNCS[n.func.id](*args))
        raise ValueError(f"Disallowed AST node in numeric expression: {type(n).__name__}")

    val = _eval(node)
    if not math.isfinite(val):
        raise ValueError("Non-finite numeric value")
    return val


def _ast_to_sympy(node: ast.AST) -> Any:
    """Translate a strictly validated Python math AST directly into a SymPy Expr (zero eval!)."""
    assert _sympy is not None
    sym_funcs = {
        "abs": _sympy.Abs,
        "sqrt": _sympy.sqrt,
        "sin": _sympy.sin,
        "cos": _sympy.cos,
        "tan": _sympy.tan,
        "exp": _sympy.exp,
        "log": _sympy.log,
        "ln": _sympy.log,
        "factorial": _sympy.factorial,
        "floor": _sympy.floor,
        "ceil": _sympy.ceiling,
    }
    sym_consts = {
        "pi": _sympy.pi,
        "e": _sympy.E,
    }

    def _conv(n: ast.AST) -> Any:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, int):
                return _sympy.Integer(n.value)
            return _sympy.Float(str(n.value))
        if isinstance(n, ast.Name):
            if n.id in sym_consts:
                return sym_consts[n.id]
            return _sympy.Symbol(n.id)
        if isinstance(n, ast.UnaryOp):
            v = _conv(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            l, r = _conv(n.left), _conv(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.Div):
                return _sympy.Rational(l, r) if (isinstance(l, _sympy.Integer) and isinstance(r, _sympy.Integer)) else l / r
            if isinstance(n.op, ast.Pow):
                return l ** r
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            return sym_funcs[n.func.id](*(_conv(a) for a in n.args))
        raise ValueError(f"Unsupported AST node for SymPy conversion: {type(n).__name__}")

    return _conv(node)


def verify_math_deterministic(
    branch_id: str,
    candidate_text: str,
    expected_expr: str,
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> VerificationResult:
    """
    Deterministic, zero-eval symbolic (SymPy) + numeric math verifier. ZERO LLM-as-judge.
    Safely handles LaTeX (`\\frac`, `\\sqrt`, `\\cdot`, `\\pi`), implicit multiplication,
    and rejects code-injection / boolean / relational tricks.
    """
    t0 = time.perf_counter()
    cand_raw = _extract_boxed_or_raw(candidate_text)
    exp_raw = _extract_boxed_or_raw(expected_expr)
    if not cand_raw:
        dt = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="math",
            passed=False,
            status="FAIL",
            score=0.0,
            returncode=1,
            stdout="",
            stderr="Empty mathematical candidate.",
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, cand_raw, exp_raw, "EMPTY"),
        )

    passed = False
    detail = ""
    try:
        _, c_ast = _validate_and_normalize_math_expr(cand_raw)
        _, e_ast = _validate_and_normalize_math_expr(exp_raw)
    except Exception as exc:
        dt = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="math",
            passed=False,
            status="FAIL",
            score=0.0,
            returncode=1,
            stdout="",
            stderr=f"math_sanitize_reject: {exc}",
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, cand_raw, exp_raw, "REJECT"),
        )

    if _HAS_SYMPY:
        try:
            c_sym = _ast_to_sympy(c_ast)
            e_sym = _ast_to_sympy(e_ast)
            bad_atoms = (_sympy.nan, _sympy.zoo, _sympy.oo, -_sympy.oo)
            if not isinstance(c_sym, _sympy.Expr) or not isinstance(e_sym, _sympy.Expr):
                detail = "non_expr_sympy_result"
            elif c_sym.has(*bad_atoms) or e_sym.has(*bad_atoms):
                detail = "non_finite_symbolic_expression"
            else:
                diff = _sympy.simplify(c_sym - e_sym)
                if diff == 0:
                    passed = True
                    detail = "sympy_exact_zero"
                elif not diff.free_symbols:
                    c_val = complex(c_sym.evalf())
                    e_val = complex(e_sym.evalf())
                    if (
                        math.isfinite(c_val.real)
                        and math.isfinite(e_val.real)
                        and abs(c_val.imag) <= atol
                        and abs(e_val.imag) <= atol
                        and math.isclose(c_val.real, e_val.real, rel_tol=rtol, abs_tol=atol)
                    ):
                        passed = True
                        detail = "sympy_numeric_close"
                    else:
                        detail = f"mismatch: {c_val} != {e_val}"
                else:
                    if _sympy.expand(c_sym - e_sym) == 0:
                        passed = True
                        detail = "sympy_expand_zero"
                    else:
                        detail = f"symbolic_diff={diff}"
        except Exception as exc:
            detail = f"sympy_error: {exc}"
    else:
        try:
            c_val = _safe_numeric_eval(cand_raw)
            e_val = _safe_numeric_eval(exp_raw)
            passed = math.isclose(c_val, e_val, rel_tol=rtol, abs_tol=atol)
            detail = "numeric_close" if passed else f"mismatch: {c_val} != {e_val}"
        except Exception as exc:
            detail = f"numeric_eval_error: {exc}"

    dt = (time.perf_counter() - t0) * 1000.0
    status = "PASS" if passed else "FAIL"
    return VerificationResult(
        branch_id=branch_id,
        verifier_kind="math",
        passed=passed,
        status=status,
        score=1.0 if passed else 0.0,
        returncode=0 if passed else 1,
        stdout=detail if passed else "",
        stderr="" if passed else detail,
        elapsed_ms=dt,
        evidence_hash=_hash_evidence(branch_id, cand_raw, exp_raw, status),
    )


def _harness_has_pytest_functions(test_harness: str) -> bool:
    try:
        tree = ast.parse(test_harness)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            return True
    return False


def _make_posix_rlimit_preexec(memory_limit_mb: Optional[int], timeout_s: float) -> Optional[Callable[[], None]]:
    if memory_limit_mb is None or os.name != "posix":
        return None
    try:
        import resource  # type: ignore[import-not-found]
    except ImportError:
        return None
    mem_bytes = int(memory_limit_mb) * 1024 * 1024
    cpu_sec = max(1, int(math.ceil(timeout_s)) + 1)

    def _apply() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_sec, cpu_sec))
        except Exception:
            pass

    return _apply


def verify_python_sandboxed(
    branch_id: str,
    code: str,
    test_harness: str,
    timeout_s: float = 2.0,
    check_ast: bool = True,
    use_pytest: bool = False,
    memory_limit_mb: Optional[int] = None,
) -> VerificationResult:
    """
    Execute `code` + deterministic `test_harness` inside an isolated child Python
    process with strict wall-clock timeout and stdout/stderr capture.
    """
    t0 = time.perf_counter()
    if check_ast:
        ok, msg = verify_python_ast(code)
        if not ok:
            dt = (time.perf_counter() - t0) * 1000.0
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="ast",
                passed=False,
                status="AST_REJECT",
                score=0.0,
                returncode=2,
                stdout="",
                stderr=msg,
                elapsed_ms=dt,
                evidence_hash=_hash_evidence(branch_id, code, msg),
            )

    with tempfile.TemporaryDirectory(prefix="dloop_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        sol_path = tmp_path / "candidate_solution.py"
        test_path = tmp_path / "test_candidate.py"
        sol_path.write_text(code, encoding="utf-8")

        if use_pytest:
            if _harness_has_pytest_functions(test_harness):
                harness_body = test_harness
            else:
                indented = "\n".join("    " + ln if ln.strip() else "" for ln in test_harness.splitlines())
                harness_body = f"def test_harness_assertions():\n{indented or '    pass'}\n"
            test_src = (
                "import pathlib, sys\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))\n"
                "from candidate_solution import *\n\n"
                + harness_body
                + "\n"
            )
            test_path.write_text(test_src, encoding="utf-8")
            cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", str(test_path)]
        else:
            runner_src = (
                "import pathlib, sys\n"
                "sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))\n"
                "from candidate_solution import *\n\n"
                + test_harness
                + "\n"
            )
            test_path.write_text(runner_src, encoding="utf-8")
            cmd = [sys.executable, "-I", str(test_path)]

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(tmp_path)

        run_kwargs: Dict[str, Any] = {}
        preexec = _make_posix_rlimit_preexec(memory_limit_mb, timeout_s)
        if preexec is not None:
            run_kwargs["preexec_fn"] = preexec

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                **run_kwargs,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            passed = proc.returncode == 0
            combined_out = proc.stderr + "\n" + proc.stdout
            if passed:
                status = "PASS"
            elif "AssertionError" in combined_out or (use_pytest and proc.returncode == 1 and bool(re.search(r"(?m)^FAILED\b.* - (?:assert\b|AssertionError\b)", proc.stdout))):
                status = "FAIL"
            else:
                status = "CRASH"
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="python",
                passed=passed,
                status=status,
                score=1.0 if passed else 0.0,
                returncode=int(proc.returncode),
                stdout=proc.stdout[:4096],
                stderr=proc.stderr[:4096],
                elapsed_ms=dt,
                evidence_hash=_hash_evidence(branch_id, code, status, str(proc.returncode)),
            )
        except subprocess.TimeoutExpired as exc:
            dt = (time.perf_counter() - t0) * 1000.0
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="python",
                passed=False,
                status="TIMEOUT",
                score=0.0,
                returncode=-1,
                stdout=out_s[:2048],
                stderr=(err_s + f"\nKilled after timeout={timeout_s}s").strip()[:4096],
                elapsed_ms=dt,
                evidence_hash=_hash_evidence(branch_id, code, "TIMEOUT"),
            )


class ParallelBranchVerifier:
    """
    Parallel CPU verification pool dispatching isolated subprocesses concurrently
    while GPU batched generation continues.
    """

    def __init__(self, max_workers: int = 8, default_timeout_s: float = 2.0) -> None:
        self.max_workers = max(1, int(max_workers))
        self.default_timeout_s = float(default_timeout_s)
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="dloop_ver")

    def submit_code(
        self,
        branch_id: str,
        code: str,
        test_harness: str,
        timeout_s: Optional[float] = None,
        check_ast: bool = True,
        use_pytest: bool = False,
    ) -> Future[VerificationResult]:
        return self._pool.submit(
            verify_python_sandboxed,
            branch_id,
            code,
            test_harness,
            self.default_timeout_s if timeout_s is None else float(timeout_s),
            check_ast,
            use_pytest,
        )

    def submit_math(
        self,
        branch_id: str,
        candidate_text: str,
        expected_expr: str,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> Future[VerificationResult]:
        return self._pool.submit(
            verify_math_deterministic,
            branch_id,
            candidate_text,
            expected_expr,
            rtol,
            atol,
        )

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

    def __enter__(self) -> "ParallelBranchVerifier":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.shutdown(wait=True)


# =============================================================================
# 3. Verifier-Pruned `B=8..16` Branching Tree Search Orchestrator
# =============================================================================

@dataclass
class TreeSearchResult:
    solved: bool
    winning_branch_id: Optional[str]
    winning_text: str
    winning_verification: Optional[VerificationResult]
    rounds_executed: int
    pruned_branches: List[str]
    cloned_branches: List[str]
    surviving_branches: List[str]
    verification_log: List[VerificationResult]


class VerifierPrunedTreeSearch:
    """
    Mid-thought verifier-pruned `B=8..16` tree search over `ForkableStateProtocol`:
      - Launches `num_branches` parallel branches from a RAM prefix snapshot.
      - Overlaps `ParallelBranchVerifier` CPU checks with `step_batch` GPU steps.
      - Immediately calls `kill_branch` on any branch failing verification, and
        calls `fork_state` on the best surviving/verified branch to refill slots
        with winning GDN+KV handles.
    """

    def __init__(
        self,
        daemon: ForkableStateProtocol,
        verifier: ParallelBranchVerifier,
        num_branches: int = 8,
        max_rounds: int = 8,
        tokens_per_round: int = 16,
        temperature: float = 0.6,
        loop_passes: Union[int, str] = "auto",
    ) -> None:
        if not (2 <= num_branches <= MAX_SUPPORTED_BRANCHES):
            raise ValueError(f"num_branches must be in [2, {MAX_SUPPORTED_BRANCHES}], got {num_branches}")
        self.daemon = daemon
        self.verifier = verifier
        self.num_branches = int(num_branches)
        self.max_rounds = int(max_rounds)
        self.tokens_per_round = int(tokens_per_round)
        self.temperature = float(temperature)
        self.loop_passes = loop_passes

    def search_code(
        self,
        root_snapshot_id: str,
        mid_thought_test_harness: str,
        final_test_harness: str,
        snippet_extractor: Callable[[str], Optional[str]],
        playbook_snapshot_id: Optional[str] = None,
        timeout_s: float = 2.0,
    ) -> TreeSearchResult:
        """Run verifier-pruned tree search for a deterministic coding task."""
        root = self.daemon.restore_state(root_snapshot_id)
        if playbook_snapshot_id is not None and playbook_snapshot_id != root_snapshot_id:
            root = self.daemon.attach_playbook(root.branch_id, playbook_snapshot_id)

        children = self.daemon.fork_state(root.branch_id, count=self.num_branches - 1, tag="init")
        active: Dict[str, BranchHandle] = {root.branch_id: root}
        for c in children:
            active[c.branch_id] = c

        prev_round_futures: Dict[str, Tuple[Future[VerificationResult], bool]] = {}
        verified_snippets: Dict[str, str] = {}
        finished_branches: Set[str] = set()
        pruned: List[str] = []
        cloned: List[str] = []
        ver_log: List[VerificationResult] = []
        latest_text: Dict[str, str] = {bid: "" for bid in active}

        winning_id: Optional[str] = None
        winning_ver: Optional[VerificationResult] = None

        def _reap_and_prune(
            futures_map: Dict[str, Tuple[Future[VerificationResult], bool]],
            round_idx: int,
        ) -> Tuple[Optional[str], Optional[VerificationResult]]:
            win_id: Optional[str] = None
            win_ver: Optional[VerificationResult] = None
            failed_ids: List[str] = []
            passed_mid: List[str] = []

            for bid, (fut, is_final) in list(futures_map.items()):
                res = fut.result()
                ver_log.append(res)
                if bid not in active:
                    continue
                if res.passed:
                    active[bid].score += 1.0
                    if is_final and win_id is None:
                        win_id = bid
                        win_ver = res
                    elif not is_final:
                        passed_mid.append(bid)
                else:
                    failed_ids.append(bid)

            for bid in failed_ids:
                if bid in active:
                    self.daemon.kill_branch(bid)
                    del active[bid]
                    pruned.append(bid)

            slots_needed = self.num_branches - len(active)
            if slots_needed > 0 and active and win_id is None:
                donor_id = max(active.keys(), key=lambda b: (active[b].score, 1 if b in passed_mid else 0, b))
                new_clones = self.daemon.fork_state(donor_id, count=slots_needed, tag=f"clone_r{round_idx}")
                donor_sn = verified_snippets.get(donor_id)
                for cl in new_clones:
                    active[cl.branch_id] = cl
                    latest_text[cl.branch_id] = latest_text.get(donor_id, "")
                    if donor_sn is not None:
                        verified_snippets[cl.branch_id] = donor_sn
                    cloned.append(cl.branch_id)

            return win_id, win_ver

        rounds = 0
        for r_idx in range(1, self.max_rounds + 1):
            rounds = r_idx
            if not active:
                break

            # 1. GPU batched step runs CONCURRENTLY with `prev_round_futures` CPU verification!
            step_ids = [bid for bid in sorted(active.keys()) if bid not in finished_branches]
            if not step_ids and not prev_round_futures:
                break
            step_results = (
                self.daemon.step_batch(
                    branch_ids=step_ids,
                    max_tokens=self.tokens_per_round,
                    temperature=self.temperature,
                    loop_passes=self.loop_passes,
                )
                if step_ids
                else {}
            )
            for bid, sr in step_results.items():
                latest_text[bid] = sr.full_text
                if sr.finished:
                    finished_branches.add(bid)

            # 2. Reap previous round's overlapped CPU verifications, prune failed branches, and clone winners!
            if prev_round_futures:
                w_id, w_ver = _reap_and_prune(prev_round_futures, round_idx=r_idx)
                prev_round_futures = {}
                if w_id is not None:
                    winning_id, winning_ver = w_id, w_ver
                    break

            # 3. Dispatch new mid-thought / final verifications for surviving active branches
            cur_round_futures: Dict[str, Tuple[Future[VerificationResult], bool]] = {}
            any_final_submitted = False
            for bid in sorted(active.keys()):
                sr = step_results.get(bid)
                if sr is None:
                    continue
                snippet = snippet_extractor(sr.full_text)
                if snippet is None:
                    if sr.finished:
                        self.daemon.kill_branch(bid)
                        del active[bid]
                        pruned.append(bid)
                    continue
                is_final = bool(sr.finished)
                key = f"{'F' if is_final else 'M'}:{snippet}"
                if verified_snippets.get(bid) == key:
                    continue
                verified_snippets[bid] = key
                harness = final_test_harness if is_final else mid_thought_test_harness
                fut = self.verifier.submit_code(bid, snippet, harness, timeout_s=timeout_s)
                cur_round_futures[bid] = (fut, is_final)
                if is_final:
                    any_final_submitted = True

            # If a candidate reached final completion or this is the last round, reap immediately
            if any_final_submitted or r_idx == self.max_rounds:
                if cur_round_futures:
                    w_id, w_ver = _reap_and_prune(cur_round_futures, round_idx=r_idx)
                    if w_id is not None:
                        winning_id, winning_ver = w_id, w_ver
                        break
            else:
                prev_round_futures = cur_round_futures

        # Drain any outstanding overlapped futures cleanly
        if prev_round_futures and winning_id is None:
            w_id, w_ver = _reap_and_prune(prev_round_futures, round_idx=rounds)
            if w_id is not None:
                winning_id, winning_ver = w_id, w_ver

        return TreeSearchResult(
            solved=winning_id is not None,
            winning_branch_id=winning_id,
            winning_text=latest_text.get(winning_id, "") if winning_id is not None else "",
            winning_verification=winning_ver,
            rounds_executed=rounds,
            pruned_branches=pruned,
            cloned_branches=cloned,
            surviving_branches=sorted(active.keys()),
            verification_log=ver_log,
        )

    def search_math(
        self,
        root_snapshot_id: str,
        expected_expr: str,
        mid_thought_expected_expr: Optional[str] = None,
        snippet_extractor: Optional[Callable[[str], Optional[str]]] = None,
        playbook_snapshot_id: Optional[str] = None,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> TreeSearchResult:
        """
        Run verifier-pruned `B=8..16` tree search for a deterministic math task
        using `ParallelBranchVerifier.submit_math` (zero LLM-as-judge).
        """
        extractor = snippet_extractor or (lambda txt: _extract_boxed_or_raw(txt) if "\\boxed{" in txt else None)
        root = self.daemon.restore_state(root_snapshot_id)
        if playbook_snapshot_id is not None and playbook_snapshot_id != root_snapshot_id:
            root = self.daemon.attach_playbook(root.branch_id, playbook_snapshot_id)

        children = self.daemon.fork_state(root.branch_id, count=self.num_branches - 1, tag="init_math")
        active: Dict[str, BranchHandle] = {root.branch_id: root}
        for c in children:
            active[c.branch_id] = c

        prev_round_futures: Dict[str, Tuple[Future[VerificationResult], bool]] = {}
        verified_snippets: Dict[str, str] = {}
        finished_branches: Set[str] = set()
        pruned: List[str] = []
        cloned: List[str] = []
        ver_log: List[VerificationResult] = []
        latest_text: Dict[str, str] = {bid: "" for bid in active}
        winning_id: Optional[str] = None
        winning_ver: Optional[VerificationResult] = None

        def _reap(fmap: Dict[str, Tuple[Future[VerificationResult], bool]], r_idx: int) -> Tuple[Optional[str], Optional[VerificationResult]]:
            win_id: Optional[str] = None
            win_ver: Optional[VerificationResult] = None
            failed_ids: List[str] = []
            passed_mid: List[str] = []
            for bid, (fut, is_final) in list(fmap.items()):
                res = fut.result()
                ver_log.append(res)
                if bid not in active:
                    continue
                if res.passed:
                    active[bid].score += 1.0
                    if is_final and win_id is None:
                        win_id, win_ver = bid, res
                    elif not is_final:
                        passed_mid.append(bid)
                else:
                    failed_ids.append(bid)
            for bid in failed_ids:
                if bid in active:
                    self.daemon.kill_branch(bid)
                    del active[bid]
                    pruned.append(bid)
            slots_needed = self.num_branches - len(active)
            if slots_needed > 0 and active and win_id is None:
                donor_id = max(active.keys(), key=lambda b: (active[b].score, 1 if b in passed_mid else 0, b))
                donor_sn = verified_snippets.get(donor_id)
                for cl in self.daemon.fork_state(donor_id, count=slots_needed, tag=f"clone_math_r{r_idx}"):
                    active[cl.branch_id] = cl
                    latest_text[cl.branch_id] = latest_text.get(donor_id, "")
                    if donor_sn is not None:
                        verified_snippets[cl.branch_id] = donor_sn
                    cloned.append(cl.branch_id)
            return win_id, win_ver

        rounds = 0
        for r_idx in range(1, self.max_rounds + 1):
            rounds = r_idx
            if not active:
                break
            step_ids = [bid for bid in sorted(active.keys()) if bid not in finished_branches]
            if not step_ids and not prev_round_futures:
                break
            step_results = (
                self.daemon.step_batch(
                    branch_ids=step_ids,
                    max_tokens=self.tokens_per_round,
                    temperature=self.temperature,
                    loop_passes=self.loop_passes,
                )
                if step_ids
                else {}
            )
            for bid, sr in step_results.items():
                latest_text[bid] = sr.full_text
                if sr.finished:
                    finished_branches.add(bid)

            if prev_round_futures:
                w_id, w_ver = _reap(prev_round_futures, r_idx)
                prev_round_futures = {}
                if w_id is not None:
                    winning_id, winning_ver = w_id, w_ver
                    break

            cur_futures: Dict[str, Tuple[Future[VerificationResult], bool]] = {}
            any_final = False
            for bid in sorted(active.keys()):
                sr = step_results.get(bid)
                if sr is None:
                    continue
                is_final = bool(sr.finished)
                if not is_final and mid_thought_expected_expr is None:
                    continue
                cand = extractor(sr.full_text)
                if cand is None:
                    if is_final:
                        self.daemon.kill_branch(bid)
                        del active[bid]
                        pruned.append(bid)
                    continue
                key = f"{'F' if is_final else 'M'}:{cand}"
                if verified_snippets.get(bid) == key:
                    continue
                verified_snippets[bid] = key
                target_expr = expected_expr if is_final else str(mid_thought_expected_expr)
                cur_futures[bid] = (self.verifier.submit_math(bid, cand, target_expr, rtol=rtol, atol=atol), is_final)
                if is_final:
                    any_final = True

            if any_final or r_idx == self.max_rounds:
                if cur_futures:
                    w_id, w_ver = _reap(cur_futures, r_idx)
                    if w_id is not None:
                        winning_id, winning_ver = w_id, w_ver
                        break
            else:
                prev_round_futures = cur_futures

        if prev_round_futures and winning_id is None:
            w_id, w_ver = _reap(prev_round_futures, rounds)
            if w_id is not None:
                winning_id, winning_ver = w_id, w_ver

        return TreeSearchResult(
            solved=winning_id is not None,
            winning_branch_id=winning_id,
            winning_text=latest_text.get(winning_id, "") if winning_id is not None else "",
            winning_verification=winning_ver,
            rounds_executed=rounds,
            pruned_branches=pruned,
            cloned_branches=cloned,
            surviving_branches=sorted(active.keys()),
            verification_log=ver_log,
        )


# =============================================================================
# 4. `GEPA` + `ACE` RAM Playbook Curator (121 GiB Prefix Cache Mapping)
# =============================================================================

RAM_BUDGET_121_GIB = 121 * 1024 * 1024 * 1024
QWEN38_KV_BYTES_PER_TOK = 64 * 1024       # 16 FA layers * 4 KiB/tok FP16 KV
QWEN38_GDN_STATE_BYTES = 144 * 1024 * 1024  # 48 GDN layers * 3 MiB FP32 state


def estimate_qwen38_prefix_snapshot_bytes(token_count: int) -> int:
    """Exact Qwen3.8-27B hybrid KV + GDN RAM snapshot footprint in bytes."""
    return int(max(token_count, 0) * QWEN38_KV_BYTES_PER_TOK + QWEN38_GDN_STATE_BYTES)


def _normalize_rule_tokens(text: str) -> Set[str]:
    cleaned = re.sub(r"[^a-z0-9_]+", " ", text.lower()).strip()
    return {t for t in cleaned.split() if len(t) > 1}


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


@dataclass
class PlaybookEntry:
    entry_id: str
    section: str
    rule_text: str
    evidence_hashes: List[str] = field(default_factory=list)
    win_count: int = 1
    fail_count: int = 0
    version_added: int = 1
    version_updated: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PlaybookDelta:
    """Atomic ACE incremental delta (ADD / REFINE / PRUNE) preventing context collapse."""

    op: str                  # "ADD", "REFINE", "PRUNE"
    section: str
    rule_text: str = ""
    target_entry_id: Optional[str] = None
    evidence_hash: str = ""
    delta_win: int = 1
    delta_fail: int = 0


@dataclass
class ExecutionTrace:
    task_id: str
    domain: str
    passed: bool
    stdout: str
    stderr: str
    candidate_rule: Optional[str] = None
    section: str = "general"


@dataclass
class PlaybookVersion:
    version: int
    domain: str
    snapshot_id: str
    content_sha256: str
    token_count: int
    snapshot_bytes: int
    holdout_score: Optional[float]
    entries: List[PlaybookEntry]
    parent_version: Optional[int] = None


class RAMPrefixRegistry:
    """Tracks precomputed domain playbook prefix snapshots inside the 121 GiB host RAM budget."""

    def __init__(self, max_budget_bytes: int = RAM_BUDGET_121_GIB) -> None:
        self.max_budget_bytes = int(max_budget_bytes)
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []

    @property
    def used_bytes(self) -> int:
        return sum(int(v["snapshot_bytes"]) for v in self._snapshots.values())

    def register(
        self,
        snapshot_id: str,
        domain: str,
        version: int,
        token_count: int,
        content_sha256: str,
    ) -> Dict[str, Any]:
        nbytes = estimate_qwen38_prefix_snapshot_bytes(token_count)
        if nbytes > self.max_budget_bytes:
            raise ValueError(f"Single snapshot ({nbytes} B) exceeds RAM budget ({self.max_budget_bytes} B).")
        # Account cleanly when replacing an existing snapshot_id before LRU eviction
        existing_bytes = int(self._snapshots[snapshot_id]["snapshot_bytes"]) if snapshot_id in self._snapshots else 0
        while self._order and (self.used_bytes - existing_bytes + nbytes > self.max_budget_bytes):
            old_id = self._order.pop(0)
            if old_id == snapshot_id:
                existing_bytes = 0
            self._snapshots.pop(old_id, None)
        rec = {
            "snapshot_id": snapshot_id,
            "domain": domain,
            "version": int(version),
            "token_count": int(token_count),
            "snapshot_bytes": nbytes,
            "content_sha256": content_sha256,
        }
        self._snapshots[snapshot_id] = rec
        if snapshot_id in self._order:
            self._order.remove(snapshot_id)
        self._order.append(snapshot_id)
        return dict(rec)

    def get(self, snapshot_id: str) -> Optional[Dict[str, Any]]:
        rec = self._snapshots.get(snapshot_id)
        return None if rec is None else dict(rec)


class ACEPlaybookCurator:
    """
    `GEPA` + `ACE` Structured Incremental Playbook Curator.

    Implements Generator -> Reflector -> Curator atomic delta updates with:
      - Automatic semantic/token-Jaccard deduplication (merging evidence counts
        instead of duplicating rules).
      - Strictly incremental edits (`ADD`, `REFINE`, `PRUNE`) preventing context
        collapse and brevity bias.
      - GEPA Pareto frontier gating over `(holdout_score, token_count)` with
        instant rollback to any versioned `121 GiB` RAM prefix snapshot ID.
    """

    def __init__(
        self,
        domain: str,
        ram_registry: Optional[RAMPrefixRegistry] = None,
        dedup_jaccard_threshold: float = 0.72,
        max_tokens: int = 16384,
    ) -> None:
        self.domain = str(domain)
        self.ram_registry = ram_registry or RAMPrefixRegistry()
        self.dedup_jaccard_threshold = float(dedup_jaccard_threshold)
        self.max_tokens = int(max_tokens)

        self._entry_seq = 0
        self.version = 0
        self._max_version = 0
        self.entries: Dict[str, PlaybookEntry] = {}
        self.versions: Dict[int, PlaybookVersion] = {}
        self.pareto_frontier: List[int] = []  # version numbers on Pareto frontier
        self._commit_snapshot(holdout_score=None, parent_version=None)

    def _next_entry_id(self) -> str:
        self._entry_seq += 1
        return f"{self.domain}_r{self._entry_seq:04d}"

    @staticmethod
    def estimate_tokens(entries: Iterable[PlaybookEntry]) -> int:
        # Conservative BPE estimate (~1.3 tokens per whitespace-delimited word + header overhead)
        total = 16
        for e in entries:
            words = len(e.rule_text.split()) + len(e.section.split()) + 6
            total += int(math.ceil(words * 1.3))
        return total

    def render_markdown(self, entries: Optional[Sequence[PlaybookEntry]] = None) -> str:
        items = list(self.entries.values()) if entries is None else list(entries)
        sections: Dict[str, List[PlaybookEntry]] = {}
        for e in sorted(items, key=lambda x: (x.section, x.entry_id)):
            sections.setdefault(e.section, []).append(e)
        lines = [f"# Playbook: {self.domain} (v{self.version})"]
        for sec in sorted(sections.keys()):
            lines.append(f"\n## {sec}")
            for e in sections[sec]:
                lines.append(
                    f"- [{e.entry_id}] (w={e.win_count}, f={e.fail_count}) {e.rule_text}"
                )
        return "\n".join(lines) + "\n"

    def _commit_snapshot(
        self,
        holdout_score: Optional[float],
        parent_version: Optional[int] = None,
    ) -> PlaybookVersion:
        md = self.render_markdown()
        sha = hashlib.sha256(md.encode("utf-8")).hexdigest()
        snap_id = f"ram_pfx_{self.domain}_v{self.version}_{sha[:12]}"
        toks = self.estimate_tokens(self.entries.values())
        snap_rec = self.ram_registry.register(
            snapshot_id=snap_id,
            domain=self.domain,
            version=self.version,
            token_count=toks,
            content_sha256=sha,
        )
        pv = PlaybookVersion(
            version=self.version,
            domain=self.domain,
            snapshot_id=snap_id,
            content_sha256=sha,
            token_count=toks,
            snapshot_bytes=int(snap_rec["snapshot_bytes"]),
            holdout_score=holdout_score,
            entries=[copy.deepcopy(e) for e in sorted(self.entries.values(), key=lambda x: x.entry_id)],
            parent_version=parent_version,
        )
        self.versions[self.version] = pv
        if holdout_score is not None:
            self._update_pareto(pv.version)
        return pv

    def _update_pareto(self, new_ver: int) -> None:
        """Keep non-dominated versions maximizing holdout_score and minimizing token_count."""
        cand = self.versions[new_ver]
        assert cand.holdout_score is not None
        kept: List[int] = []
        dominated = False
        for v in self.pareto_frontier:
            pv = self.versions[v]
            if pv.holdout_score is None:
                continue
            # Does pv dominate cand?
            if (pv.holdout_score >= cand.holdout_score and pv.token_count <= cand.token_count) and (
                pv.holdout_score > cand.holdout_score or pv.token_count < cand.token_count
            ):
                dominated = True
            # Does cand dominate pv?
            if not (
                (cand.holdout_score >= pv.holdout_score and cand.token_count <= pv.token_count)
                and (cand.holdout_score > pv.holdout_score or cand.token_count < pv.token_count)
            ):
                kept.append(v)
        if not dominated:
            kept.append(new_ver)
        self.pareto_frontier = sorted(set(kept))

    def reflect_on_traces(self, traces: Sequence[ExecutionTrace]) -> List[PlaybookDelta]:
        """
        Reflector stage: convert verified execution traces into atomic incremental
        `PlaybookDelta` operations grounded in deterministic stdout/stderr evidence.
        """
        deltas: List[PlaybookDelta] = []
        for tr in traces:
            ev = _hash_evidence(tr.task_id, tr.domain, str(tr.passed), tr.stdout, tr.stderr)
            if tr.candidate_rule and tr.candidate_rule.strip():
                deltas.append(
                    PlaybookDelta(
                        op="ADD",
                        section=tr.section,
                        rule_text=tr.candidate_rule.strip(),
                        evidence_hash=ev,
                        delta_win=1 if tr.passed else 0,
                        delta_fail=0 if tr.passed else 1,
                    )
                )
            elif not tr.passed and tr.stderr.strip():
                first_err = tr.stderr.strip().splitlines()[-1][:200]
                deltas.append(
                    PlaybookDelta(
                        op="ADD",
                        section=tr.section,
                        rule_text=f"Guard against recurring error ({tr.task_id}): {first_err}",
                        evidence_hash=ev,
                        delta_win=0,
                        delta_fail=1,
                    )
                )
        return deltas

    def _find_duplicate(
        self,
        entries: Mapping[str, PlaybookEntry],
        section: str,
        rule_text: str,
    ) -> Optional[str]:
        cand_toks = _normalize_rule_tokens(rule_text)
        best_id: Optional[str] = None
        best_sim = 0.0
        for eid, ent in entries.items():
            if ent.section != section:
                continue
            if ent.rule_text.strip().lower() == rule_text.strip().lower():
                return eid
            sim = _jaccard_similarity(cand_toks, _normalize_rule_tokens(ent.rule_text))
            if sim >= self.dedup_jaccard_threshold and sim > best_sim:
                best_sim = sim
                best_id = eid
        return best_id

    def apply_deltas(
        self,
        deltas: Sequence[PlaybookDelta],
        holdout_score: Optional[float] = None,
        require_non_regressive: bool = True,
    ) -> Dict[str, Any]:
        """
        Curator stage: apply atomic deltas (`ADD` with deduplication, `REFINE`, `PRUNE`),
        enforce token budget and GEPA holdout gating, and allocate a fresh RAM prefix
        snapshot ID on acceptance.
        """
        cand_entries = copy.deepcopy(self.entries)
        orig_entry_seq = self._entry_seq
        parent_ver = self.version
        next_ver = self._max_version + 1
        added = 0
        dedup_merged = 0
        refined = 0
        pruned = 0

        for d in deltas:
            op = d.op.upper()
            if op == "ADD":
                text = d.rule_text.strip()
                if not text:
                    continue
                dup_id = self._find_duplicate(cand_entries, d.section, text)
                if dup_id is not None:
                    ent = cand_entries[dup_id]
                    ent.win_count += int(d.delta_win)
                    ent.fail_count += int(d.delta_fail)
                    ent.version_updated = next_ver
                    if d.evidence_hash and d.evidence_hash not in ent.evidence_hashes:
                        ent.evidence_hashes.append(d.evidence_hash)
                    dedup_merged += 1
                else:
                    eid = self._next_entry_id()
                    cand_entries[eid] = PlaybookEntry(
                        entry_id=eid,
                        section=d.section,
                        rule_text=text,
                        evidence_hashes=[d.evidence_hash] if d.evidence_hash else [],
                        win_count=int(d.delta_win),
                        fail_count=int(d.delta_fail),
                        version_added=next_ver,
                        version_updated=next_ver,
                    )
                    added += 1
            elif op == "REFINE":
                if d.target_entry_id and d.target_entry_id in cand_entries and d.rule_text.strip():
                    ent = cand_entries[d.target_entry_id]
                    ent.rule_text = d.rule_text.strip()
                    ent.win_count += int(d.delta_win)
                    ent.fail_count += int(d.delta_fail)
                    ent.version_updated = next_ver
                    if d.evidence_hash and d.evidence_hash not in ent.evidence_hashes:
                        ent.evidence_hashes.append(d.evidence_hash)
                    refined += 1
            elif op == "PRUNE":
                if d.target_entry_id and d.target_entry_id in cand_entries:
                    del cand_entries[d.target_entry_id]
                    pruned += 1
            else:
                raise ValueError(f"Unsupported ACE delta op {d.op!r}")

        cand_tokens = self.estimate_tokens(cand_entries.values())
        if cand_tokens > self.max_tokens:
            self._entry_seq = orig_entry_seq
            return {
                "accepted": False,
                "reason": f"token_budget_exceeded ({cand_tokens} > {self.max_tokens})",
                "version": self.version,
                "snapshot_id": self.versions[self.version].snapshot_id,
                "added": 0,
                "dedup_merged": 0,
                "refined": 0,
                "pruned": 0,
            }

        # GEPA holdout non-regression check against current best scored version
        if holdout_score is not None and require_non_regressive and self.pareto_frontier:
            best_prev = max(
                self.versions[v].holdout_score
                for v in self.pareto_frontier
                if self.versions[v].holdout_score is not None
            )
            best_prev_toks = min(
                self.versions[v].token_count
                for v in self.pareto_frontier
                if self.versions[v].holdout_score == best_prev
            )
            # Reject if strictly worse score, OR same score with more tokens (context bloat!)
            if holdout_score < best_prev or (holdout_score == best_prev and cand_tokens >= best_prev_toks):
                self._entry_seq = orig_entry_seq
                return {
                    "accepted": False,
                    "reason": (
                        f"pareto_dominated (score={holdout_score:.4f}, toks={cand_tokens} vs "
                        f"best={best_prev:.4f}, toks={best_prev_toks})"
                    ),
                    "version": self.version,
                    "snapshot_id": self.versions[self.version].snapshot_id,
                    "added": 0,
                    "dedup_merged": 0,
                    "refined": 0,
                    "pruned": 0,
                }

        self.entries = cand_entries
        self.version = next_ver
        self._max_version = max(self._max_version, next_ver)
        pv = self._commit_snapshot(holdout_score=holdout_score, parent_version=parent_ver)
        return {
            "accepted": True,
            "reason": "committed",
            "version": pv.version,
            "snapshot_id": pv.snapshot_id,
            "token_count": pv.token_count,
            "snapshot_bytes": pv.snapshot_bytes,
            "added": added,
            "dedup_merged": dedup_merged,
            "refined": refined,
            "pruned": pruned,
        }

    def rollback(self, target_version: int) -> PlaybookVersion:
        if target_version not in self.versions:
            raise KeyError(f"Playbook version {target_version} not found.")
        pv = self.versions[target_version]
        self.entries = {e.entry_id: copy.deepcopy(e) for e in pv.entries}
        self.version = target_version
        return pv

    def current_snapshot_id(self) -> str:
        return self.versions[self.version].snapshot_id

    def to_json(self) -> str:
        pv = self.versions[self.version]
        payload = {
            "domain": self.domain,
            "version": pv.version,
            "snapshot_id": pv.snapshot_id,
            "content_sha256": pv.content_sha256,
            "token_count": pv.token_count,
            "snapshot_bytes": pv.snapshot_bytes,
            "holdout_score": pv.holdout_score,
            "pareto_frontier": list(self.pareto_frontier),
            "entries": [e.to_dict() for e in pv.entries],
        }
        return json.dumps(payload, indent=2, sort_keys=True)
