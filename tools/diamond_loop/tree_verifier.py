# SPDX-License-Identifier: MIT
"""
Production-hardened parallel sandboxed CPU verifier bridge for Project Diamond-Loop.

Aligns with the deterministic zero-LLM-as-judge verification architecture:
  - Up to 72 CPU worker threads (`default = min(32, os.cpu_count())`).
  - Zero-eval AST symbolic + numeric math verifier with exponent/factorial DoS
    guards and pure-stdlib polynomial identity probing (optional SymPy upgrade
    via direct AST translation, never `eval()` / `sympify()`).
  - Isolated temporary-directory `subprocess` execution (`shell=False` always)
    for Python, pytest (with stdlib fallback), and C++ (`g++`/`clang++`) with:
      * Strictly scrubbed minimal environment (zero secret leakage).
      * Process-group isolation (`start_new_session=True` / `killpg` on POSIX,
        process-tree kill on Windows) preventing zombie/grandchild leaks.
      * Hard wall-clock timeouts, incremental stdout/stderr byte caps, and
        in-child POSIX `RLIMIT_CPU` / `RLIMIT_AS` / `RLIMIT_FSIZE` limits.
  - Mid-thought syntax/assertion pruning and immediate early-exit batch runner
    when any trajectory passes 100% of unit tests.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import sympy as _sympy  # type: ignore[import-not-found]
    _HAS_SYMPY = True
except ImportError:
    _sympy = None
    _HAS_SYMPY = False

MAX_VERIFIER_THREADS = 72
DEFAULT_VERIFIER_THREADS = max(1, min(32, os.cpu_count() or 4))
DEFAULT_TIMEOUT_S = 2.0
MAX_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_BYTES = 16384
DEFAULT_MEMORY_LIMIT_MB = 512
MAX_CODE_BYTES = 262144
MAX_MATH_EXPR_LEN = 512
MAX_MATH_AST_DEPTH = 32
MAX_MATH_EXPONENT = 200.0
MAX_MATH_FACTORIAL = 170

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
    "os",
    "sys",
    "signal",
    "resource",
    "pathlib",
    "io",
    "tempfile",
    "glob",
    "code",
    "inspect",
    "gc",
    "threading",
    "asyncio",
    "ssl",
    "xmlrpc",
)

DEFAULT_FORBIDDEN_CALLS: Tuple[str, ...] = (
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
    "memoryview",
)

DEFAULT_FORBIDDEN_NAMES: Set[str] = set(DEFAULT_FORBIDDEN_CALLS) | {
    "__builtins__",
    "__import__",
    "__loader__",
    "__spec__",
    "__build_class__",
    "exit",
    "quit",
}

_SAFE_DUNDER_ATTRS: Set[str] = {
    "__init__", "__repr__", "__str__", "__eq__", "__ne__", "__lt__", "__le__",
    "__gt__", "__ge__", "__hash__", "__len__", "__iter__", "__next__",
    "__getitem__", "__setitem__", "__delitem__", "__contains__", "__add__",
    "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__",
    "__floordiv__", "__mod__", "__pow__", "__neg__", "__pos__", "__abs__",
    "__bool__", "__int__", "__float__", "__index__", "__enter__", "__exit__",
    "__call__", "__slots__", "__name__",
}

DEFAULT_FORBIDDEN_ATTRS: Set[str] = {
    "__subclasses__", "__globals__", "__builtins__", "__class__", "__bases__",
    "__base__", "__mro__", "__mro_entries__", "__code__", "__closure__",
    "__import__", "__loader__", "__spec__", "__dict__", "__getattribute__",
    "__getattr__", "__setattr__", "__delattr__", "__init_subclass__",
    "__set_name__", "__prepare__", "__reduce__", "__reduce_ex__", "__func__",
    "__self__", "__traceback__", "__context__", "__cause__", "__defaults__",
    "__kwdefaults__", "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame",
    "cr_code", "cr_await", "ag_frame", "ag_code", "ag_await", "tb_frame",
    "tb_next", "f_builtins", "f_globals", "f_locals", "f_back", "f_code",
    "f_trace", "f_lineno", "f_lasti", "co_code", "co_consts", "co_names",
    "func_globals", "func_code", "im_func", "im_self",
}

_CPP_FORBIDDEN_IDENT_RE = re.compile(
    r"\b(?:"
    r"system|popen|_popen|fork|vfork|"
    r"exec(?:l|le|lp|v|ve|vp|vpe)|posix_spawn|posix_spawnp|"
    r"syscall|dlopen|dlsym|kill|mmap|mprotect|"
    r"fopen|freopen|fdopen|open|openat|creat|tmpfile|"
    r"remove|unlink|rename|rmdir|mkdir|chmod|chown|"
    r"socket|connect|bind|listen|accept|"
    r"__asm__|__asm|asm|"
    r"WinExec|ShellExecuteA|ShellExecuteW|CreateProcessA|CreateProcessW"
    r")\b"
)

_CPP_FORBIDDEN_HEADERS_RE = re.compile(
    r"(?:^|/)(?:unistd|spawn|syscall|fcntl|dlfcn|mman|fstream|filesystem|"
    r"socket|netdb|netinet|arpa|dirent|stat|signal|pthread|thread|"
    r"process|windows|winsock2?|io)(?:\.h)?$",
    re.IGNORECASE,
)


@dataclass
class VerificationResult:
    """Deterministic outcome of CPU sandboxed code/AST/math verification."""

    branch_id: str
    verifier_kind: str  # "python", "cpp", "ast", "math"
    passed: bool
    status: str         # "PASS", "FAIL", "TIMEOUT", "AST_REJECT", "COMPILE_ERR", "CRASH", "TOOL_UNAVAILABLE"
    score: float        # 1.0 on full pass, 0.0 on fail
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    evidence_hash: str
    output_truncated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _hash_evidence(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _clamp_timeout(timeout_s: float) -> float:
    if not isinstance(timeout_s, (int, float)) or isinstance(timeout_s, bool) or not math.isfinite(timeout_s):
        return DEFAULT_TIMEOUT_S
    return max(0.05, min(float(timeout_s), MAX_TIMEOUT_S))


# =============================================================================
# 1. Code Block Extraction & Python AST Static Safety Gate
# =============================================================================

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


def extract_code_block(
    text: str,
    languages: Sequence[str] = ("python", "py", ""),
    fallback_raw: bool = False,
) -> Optional[str]:
    """
    Extract the last completed fenced code block matching `languages` (case-insensitive).
    Returns None if no completed code block is present (unless `fallback_raw=True`).
    """
    if not text:
        return None
    allowed = {lang.lower() for lang in languages}
    matched: List[str] = []
    for m in _FENCE_RE.finditer(text):
        lang = m.group(1).strip().lower()
        body = m.group(2)
        if not allowed or lang in allowed or ("" in allowed and lang == ""):
            if body.strip():
                matched.append(body.strip("\n"))
    if matched:
        return matched[-1]
    if fallback_raw and text.strip():
        return text.strip()
    return None


def verify_python_ast(
    code: str,
    forbidden_imports: Sequence[str] = DEFAULT_FORBIDDEN_IMPORTS,
    forbidden_calls: Sequence[str] = DEFAULT_FORBIDDEN_CALLS,
) -> Tuple[bool, str]:
    """Parse candidate Python code and reject syntax errors or disallowed sandbox escapes."""
    if not isinstance(code, str) or not code.strip():
        return False, "Empty Python source"
    if len(code.encode("utf-8", errors="replace")) > MAX_CODE_BYTES:
        return False, f"Source exceeds maximum allowed size ({MAX_CODE_BYTES} B)"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    forb_imp = set(forbidden_imports)
    forb_call = set(forbidden_calls)
    forb_names = DEFAULT_FORBIDDEN_NAMES | forb_call
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forb_imp:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "Forbidden relative import"
            root = (node.module or "").split(".")[0]
            if root in forb_imp:
                return False, f"Forbidden from-import: {root}"
        elif isinstance(node, ast.Attribute):
            if node.attr in DEFAULT_FORBIDDEN_ATTRS:
                return False, f"Forbidden attribute access: .{node.attr}"
            if node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in _SAFE_DUNDER_ATTRS:
                return False, f"Forbidden dunder attribute access: .{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id in forb_names:
                return False, f"Forbidden identifier: {node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forb_call:
                return False, f"Forbidden call: {node.func.id}()"
            if isinstance(node.func, ast.Attribute) and node.func.attr in forb_call:
                return False, f"Forbidden attribute call: .{node.func.attr}()"
    return True, "OK"


# =============================================================================
# 2. Zero-Eval AST Deterministic Math Verifier
# =============================================================================

def _safe_factorial(x: float) -> float:
    if not math.isfinite(x) or x < 0.0 or x > MAX_MATH_FACTORIAL or x != math.floor(x):
        raise ValueError("Factorial argument out of safe integer range [0, 170]")
    return float(math.factorial(int(x)))


_SAFE_MATH_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "factorial": _safe_factorial,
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


def extract_balanced_boxed(text: str) -> Optional[str]:
    """Extract the last balanced `\\boxed{...}` span, or None if absent/unclosed."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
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
    return None


def _extract_boxed_or_raw(text: str) -> str:
    boxed = extract_balanced_boxed(text)
    if boxed is not None:
        return boxed
    return text.strip()


def _extract_brace_group(text: str, start_brace: int) -> Tuple[str, int]:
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
    s = s.strip()
    if len(s) > 4096:
        raise ValueError("Overlong mathematical input")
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

    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    for _ in range(64):
        idx = s.find("^{")
        if idx == -1:
            break
        inner, nxt = _extract_brace_group(s, idx + 1)
        s = s[:idx] + f"**({inner})" + s[nxt:]
    if "^{" in s:
        raise ValueError("Excessive exponent nesting in mathematical expression")
    s = s.replace("^", "**")
    return s.strip()


def _insert_implicit_multiplication(s: str) -> str:
    # Preserve scientific notation (e.g., 1e-5, 2.5E+3) while supporting 2x, 2e, 2(x+1)
    s = re.sub(r"(\d)\s*(?![eE][+-]?\d)([A-Za-z(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([0-9A-Za-z(])", r")*\1", s)
    return s


def _validate_and_normalize_math_expr(expr: str) -> Tuple[str, ast.AST, Set[str]]:
    """
    Strictly sanitize, normalize, and AST-validate a math expression BEFORE any
    evaluation (zero eval(), zero sympify(), depth-bounded).
    """
    s = _replace_latex_macros(expr)
    if not s or len(s) > MAX_MATH_EXPR_LEN:
        raise ValueError("Empty or overlong mathematical expression")
    if s.count("(") > MAX_MATH_AST_DEPTH:
        raise ValueError("Excessive parenthesis nesting in mathematical expression")
    if any(tok in s for tok in ("__", "'", '"', ";", "[", "]", "{", "}", "\\", "=", "<", ">", "~", "`", "\n", "\r")):
        raise ValueError("Disallowed token or syntax in mathematical expression")
    s = _insert_implicit_multiplication(s)
    node = ast.parse(s, mode="eval").body

    func_names = {k for k, v in _SAFE_MATH_FUNCS.items() if callable(v)}
    const_names = {k for k, v in _SAFE_MATH_FUNCS.items() if not callable(v)}
    free_vars: Set[str] = set()

    def _check(n: ast.AST, depth: int) -> None:
        if depth > MAX_MATH_AST_DEPTH:
            raise ValueError("Mathematical expression AST depth exceeded")
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                raise ValueError(f"Disallowed constant type: {type(n.value).__name__}")
            return
        if isinstance(n, ast.Name):
            if n.id in _DISALLOWED_MATH_NAMES or n.id.startswith("_"):
                raise ValueError(f"Disallowed identifier: {n.id}")
            if n.id not in const_names and n.id not in func_names:
                free_vars.add(n.id)
            return
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            _check(n.operand, depth + 1)
            return
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            _check(n.left, depth + 1)
            _check(n.right, depth + 1)
            return
        if isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name) or n.func.id not in func_names or n.keywords or len(n.args) != 1:
                raise ValueError("Disallowed function call in mathematical expression")
            for a in n.args:
                _check(a, depth + 1)
            return
        raise ValueError(f"Disallowed AST node: {type(n).__name__}")

    _check(node, 0)
    return s, node, free_vars


def _eval_math_ast(node: ast.AST, env: Optional[Dict[str, float]] = None) -> float:
    """Evaluate a validated math AST with hard exponent/overflow DoS protection."""
    var_map = env or {}

    def _ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and not isinstance(n.value, bool) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in _SAFE_MATH_FUNCS and isinstance(_SAFE_MATH_FUNCS[n.id], (int, float)):
                return float(_SAFE_MATH_FUNCS[n.id])
            if n.id in var_map:
                return float(var_map[n.id])
            raise ValueError(f"Unbound symbol: {n.id}")
        if isinstance(n, ast.UnaryOp):
            v = _ev(n.operand)
            return +v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            l = _ev(n.left)
            r = _ev(n.right)
            if isinstance(n.op, ast.Add):
                out = l + r
            elif isinstance(n.op, ast.Sub):
                out = l - r
            elif isinstance(n.op, ast.Mult):
                out = l * r
            elif isinstance(n.op, ast.Div):
                out = l / r
            elif isinstance(n.op, ast.Pow):
                if abs(r) > MAX_MATH_EXPONENT:
                    raise ValueError(f"Exponent {r} exceeds safe bound {MAX_MATH_EXPONENT}")
                if l < 0.0 and r != math.floor(r):
                    raise ValueError("Complex fractional power of negative base")
                if abs(l) > 1.0 and r > 0.0 and r * math.log10(abs(l)) > 300.0:
                    raise ValueError("Power expression overflows float64")
                out = math.pow(l, r)
            else:
                raise ValueError("Unsupported operator")
            if not math.isfinite(out):
                raise ValueError("Non-finite intermediate value")
            return out
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            fn = _SAFE_MATH_FUNCS.get(n.func.id)
            if not callable(fn):
                raise ValueError("Disallowed function call")
            arg = _ev(n.args[0])
            if n.func.id == "exp" and arg > 700.0:
                raise ValueError("exp() argument exceeds safe bound")
            out = float(fn(arg))
            if not math.isfinite(out):
                raise ValueError("Non-finite function result")
            return out
        raise ValueError(f"Disallowed AST node: {type(n).__name__}")

    val = _ev(node)
    if not math.isfinite(val):
        raise ValueError("Non-finite numeric value")
    return val


def _ast_to_sympy(node: ast.AST) -> Any:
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
    sym_consts = {"pi": _sympy.pi, "e": _sympy.E}

    def _conv(n: ast.AST) -> Any:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, int):
                return _sympy.Integer(n.value)
            return _sympy.Float(str(n.value))
        if isinstance(n, ast.Name):
            return sym_consts[n.id] if n.id in sym_consts else _sympy.Symbol(n.id)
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
                if r.is_number and abs(complex(r.evalf())) > MAX_MATH_EXPONENT:
                    raise ValueError("Exponent exceeds safe symbolic bound")
                return l ** r
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            arg_s = _conv(n.args[0])
            if n.func.id == "factorial" and arg_s.is_number:
                av = complex(arg_s.evalf())
                if abs(av.imag) > 1e-12 or av.real < 0 or av.real > MAX_MATH_FACTORIAL:
                    raise ValueError("Factorial argument exceeds safe symbolic bound")
            if n.func.id == "exp" and arg_s.is_number and complex(arg_s.evalf()).real > 700.0:
                raise ValueError("exp() argument exceeds safe symbolic bound")
            return sym_funcs[n.func.id](arg_s)
        raise ValueError(f"Unsupported AST node: {type(n).__name__}")

    return _conv(node)


def verify_math_deterministic(
    branch_id: str,
    candidate_text: str,
    expected_expr: str,
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> VerificationResult:
    """Deterministic zero-eval AST math verifier (pure stdlib + optional SymPy)."""
    t0 = time.perf_counter()
    cand_raw = _extract_boxed_or_raw(candidate_text)
    exp_raw = _extract_boxed_or_raw(expected_expr)
    if not cand_raw:
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="math",
            passed=False,
            status="FAIL",
            score=0.0,
            returncode=1,
            stdout="",
            stderr="Empty mathematical candidate.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            evidence_hash=_hash_evidence(branch_id, cand_raw, exp_raw, "EMPTY"),
        )

    try:
        _, c_ast, c_vars = _validate_and_normalize_math_expr(cand_raw)
        _, e_ast, e_vars = _validate_and_normalize_math_expr(exp_raw)
    except Exception as exc:
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="math",
            passed=False,
            status="FAIL",
            score=0.0,
            returncode=1,
            stdout="",
            stderr=f"math_sanitize_reject: {exc}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            evidence_hash=_hash_evidence(branch_id, cand_raw, exp_raw, "REJECT"),
        )

    passed = False
    detail = ""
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
                if diff == 0 or _sympy.expand(c_sym - e_sym) == 0:
                    passed = True
                    detail = "sympy_exact_zero"
                elif not diff.free_symbols:
                    cv = complex(c_sym.evalf())
                    ev = complex(e_sym.evalf())
                    if (
                        math.isfinite(cv.real)
                        and math.isfinite(ev.real)
                        and abs(cv.imag) <= atol
                        and abs(ev.imag) <= atol
                        and math.isclose(cv.real, ev.real, rel_tol=rtol, abs_tol=atol)
                    ):
                        passed = True
                        detail = "sympy_numeric_close"
                    else:
                        detail = f"mismatch: {cv} != {ev}"
                else:
                    detail = f"symbolic_diff={diff}"
        except Exception as exc:
            detail = f"sympy_error: {exc}"
    else:
        try:
            all_vars = sorted(c_vars | e_vars)
            if not all_vars:
                cv = _eval_math_ast(c_ast)
                ev = _eval_math_ast(e_ast)
                passed = math.isclose(cv, ev, rel_tol=rtol, abs_tol=atol)
                detail = "numeric_close" if passed else f"mismatch: {cv} != {ev}"
            else:
                # Deterministic 12-point mixed-sign irrational identity probe
                probe_bases = (
                    -4.17319, -2.83171, -1.41923, -0.63177, -0.27183, -0.11937,
                    0.31711, 0.71319, 1.37291, 2.19437, 3.11829, 4.53917,
                )
                ok_probes = 0
                mismatch = ""
                for p_idx, base in enumerate(probe_bases):
                    env = {
                        v: base + (0.19317 * vi * (-1.0 if base < 0 else 1.0))
                        for vi, v in enumerate(all_vars)
                    }
                    try:
                        ev = _eval_math_ast(e_ast, env)
                    except Exception:
                        continue
                    try:
                        cv = _eval_math_ast(c_ast, env)
                    except Exception as exc:
                        mismatch = f"probe_{p_idx}_domain_err: {exc}"
                        break
                    if not math.isclose(cv, ev, rel_tol=rtol, abs_tol=atol):
                        mismatch = f"probe_{p_idx}: {cv} != {ev}"
                        break
                    ok_probes += 1
                if not mismatch and ok_probes >= 4:
                    passed = True
                    detail = f"symbolic_probe_match({ok_probes})"
                else:
                    detail = mismatch or "insufficient_valid_probes"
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


# =============================================================================
# 3. Hardened Process-Group Subprocess Sandbox (Python / pytest / C++)
# =============================================================================

def _build_scrubbed_env(tmp_path: Path) -> Dict[str, str]:
    """Construct a minimal environment stripping all host secrets/tokens/credentials."""
    env: Dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
    }
    if os.name == "posix":
        env["PATH"] = os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")
    else:
        env["PATH"] = os.environ.get("PATH", "")
        for key in ("SystemRoot", "COMSPEC", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def _kill_process_group(proc: subprocess.Popen[bytes], wait: bool = True) -> None:
    """Terminate an entire child process group/tree cleanly with zero zombie leakage."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                    timeout=2.0,
                    check=False,
                )
            except Exception:
                pass
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    if wait:
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _run_sandboxed_process(
    cmd: Sequence[str],
    cwd: Path,
    env: Dict[str, str],
    timeout_s: float,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[int, str, str, bool, bool]:
    """
    Execute `cmd` with `shell=False`, process-group isolation, bounded stdout/stderr
    capture, output-flood protection, early-exit cancellation, and guaranteed cleanup.

    Returns: `(returncode, stdout_text, stderr_text, timed_out, output_truncated)`.
    """
    if cancel_event is not None and cancel_event.is_set():
        return -3, "", "Cancelled before launch (early-exit)", False, False

    popen_kwargs: Dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": False,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(list(cmd), **popen_kwargs)
    hard_cap = max(max_output_bytes * 4, 65536)

    out_chunks: List[bytes] = []
    err_chunks: List[bytes] = []
    out_meta = {"kept": 0, "total": 0, "trunc": False, "flood": False}
    err_meta = {"kept": 0, "total": 0, "trunc": False, "flood": False}

    def _drain(pipe: Any, sink: List[bytes], meta: Dict[str, Any]) -> None:
        try:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                meta["total"] += len(chunk)
                if meta["kept"] < max_output_bytes:
                    rem = max_output_bytes - meta["kept"]
                    sink.append(chunk[:rem])
                    meta["kept"] += min(len(chunk), rem)
                    if len(chunk) > rem:
                        meta["trunc"] = True
                else:
                    meta["trunc"] = True
                if meta["total"] > hard_cap:
                    meta["flood"] = True
                    _kill_process_group(proc, wait=False)
                    break
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, out_meta), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, err_meta), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    cancelled = False
    deadline = time.monotonic() + timeout_s
    try:
        if cancel_event is None:
            rc = proc.wait(timeout=timeout_s)
        else:
            while True:
                if cancel_event.is_set():
                    cancelled = True
                    _kill_process_group(proc, wait=True)
                    rc = -3
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    timed_out = True
                    _kill_process_group(proc, wait=True)
                    rc = -1
                    break
                try:
                    rc = proc.wait(timeout=min(0.05, rem))
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc, wait=True)
        rc = -1
    finally:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        t_out.join(timeout=1.5)
        t_err.join(timeout=1.5)
        if proc.poll() is None:
            _kill_process_group(proc, wait=True)

    stdout_s = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_s = b"".join(err_chunks).decode("utf-8", errors="replace")
    truncated = bool(out_meta["trunc"] or err_meta["trunc"])
    if cancelled:
        stderr_s = (stderr_s + "\nCancelled: early-exit winner found").strip()
    elif out_meta["flood"] or err_meta["flood"]:
        stderr_s = (stderr_s + "\nKilled: output flood limit exceeded").strip()
        if rc == 0:
            rc = -2
    return int(rc), stdout_s, stderr_s, timed_out, truncated


def _harness_has_pytest_functions(test_harness: str) -> bool:
    try:
        tree = ast.parse(test_harness)
    except SyntaxError:
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body)


def _rlimit_bootstrap_src(memory_limit_mb: Optional[int], timeout_s: float) -> str:
    cpu_sec = max(1, int(math.ceil(timeout_s)) + 1)
    mem_bytes = int(memory_limit_mb) * 1024 * 1024 if memory_limit_mb is not None else 0
    return (
        "import os as _os, pathlib as _pathlib, sys as _sys\n"
        "if _os.name == 'posix':\n"
        "    try:\n"
        "        import resource as _res\n"
        f"        _res.setrlimit(_res.RLIMIT_CPU, ({cpu_sec}, {cpu_sec}))\n"
        "        _res.setrlimit(_res.RLIMIT_FSIZE, (1048576, 1048576))\n"
        + (f"        _res.setrlimit(_res.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n" if mem_bytes > 0 else "")
        + "    except Exception:\n"
        "        pass\n"
        "_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))\n"
        "del _os, _pathlib, _sys\n"
    )


def verify_python_sandboxed(
    branch_id: str,
    code: str,
    test_harness: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    check_ast: bool = True,
    use_pytest: bool = False,
    memory_limit_mb: Optional[int] = DEFAULT_MEMORY_LIMIT_MB,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> VerificationResult:
    """
    Execute candidate Python `code` + deterministic `test_harness` inside an
    isolated temp directory subprocess with scrubbed env, process-group kill,
    strict wall-clock timeout, output caps, and POSIX rlimits.
    """
    t0 = time.perf_counter()
    eff_timeout = _clamp_timeout(timeout_s)
    if check_ast:
        ok, msg = verify_python_ast(code)
        if not ok:
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="ast",
                passed=False,
                status="AST_REJECT",
                score=0.0,
                returncode=2,
                stdout="",
                stderr=msg,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                evidence_hash=_hash_evidence(branch_id, code, msg),
            )

    with tempfile.TemporaryDirectory(prefix="asm_pyver_") as tmpdir:
        tmp_path = Path(tmpdir)
        sol_path = tmp_path / "candidate_solution.py"
        test_path = tmp_path / "test_candidate.py"
        sol_path.write_text(code, encoding="utf-8")

        has_pytest = use_pytest and (importlib.util.find_spec("pytest") is not None)
        bootstrap = _rlimit_bootstrap_src(memory_limit_mb, eff_timeout)

        if has_pytest:
            if _harness_has_pytest_functions(test_harness):
                harness_body = test_harness
            else:
                indented = "\n".join("    " + ln if ln.strip() else "" for ln in test_harness.splitlines())
                harness_body = f"def test_harness_assertions():\n{indented or '    pass'}\n"
            test_src = bootstrap + "from candidate_solution import *\n\n" + harness_body + "\n"
            test_path.write_text(test_src, encoding="utf-8")
            cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", str(test_path)]
        else:
            if use_pytest and _harness_has_pytest_functions(test_harness):
                footer = (
                    "\nfor _k, _v in sorted(list(globals().items())):\n"
                    "    if _k.startswith('test_') and callable(_v):\n"
                    "        _v()\n"
                )
            else:
                footer = ""
            runner_src = bootstrap + "from candidate_solution import *\n\n" + test_harness + "\n" + footer
            test_path.write_text(runner_src, encoding="utf-8")
            cmd = [sys.executable, "-I", str(test_path)]

        env = _build_scrubbed_env(tmp_path)
        rc, out_s, err_s, timed_out, truncated = _run_sandboxed_process(
            cmd=cmd,
            cwd=tmp_path,
            env=env,
            timeout_s=eff_timeout,
            max_output_bytes=max_output_bytes,
            cancel_event=cancel_event,
        )

    dt = (time.perf_counter() - t0) * 1000.0
    if rc == -3 and cancel_event is not None and cancel_event.is_set():
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="python",
            passed=False,
            status="CANCELLED",
            score=0.0,
            returncode=-3,
            stdout=out_s,
            stderr=err_s,
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, code, "CANCELLED"),
            output_truncated=truncated,
        )
    if timed_out:
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="python",
            passed=False,
            status="TIMEOUT",
            score=0.0,
            returncode=-1,
            stdout=out_s,
            stderr=(err_s + f"\nKilled after timeout={eff_timeout:.2f}s").strip(),
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, code, "TIMEOUT"),
            output_truncated=truncated,
        )

    passed = rc == 0
    combined = err_s + "\n" + out_s
    if passed:
        status = "PASS"
    elif "AssertionError" in combined or (
        has_pytest and rc == 1 and bool(re.search(r"(?m)^FAILED\b.* - (?:assert\b|AssertionError\b)", out_s))
    ):
        status = "FAIL"
    else:
        status = "CRASH"

    return VerificationResult(
        branch_id=branch_id,
        verifier_kind="python",
        passed=passed,
        status=status,
        score=1.0 if passed else 0.0,
        returncode=rc,
        stdout=out_s,
        stderr=err_s,
        elapsed_ms=dt,
        evidence_hash=_hash_evidence(branch_id, code, status, str(rc)),
        output_truncated=truncated,
    )


def _strip_cpp_comments_and_splices(code: str) -> Tuple[bool, str]:
    """Join backslash line continuations and replace C/C++ comments with spaces."""
    s = re.sub(r"\\\r?\n", "", code)
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c2 = s[i]
                out.append(c2)
                if c2 == "\\" and i + 1 < n:
                    out.append(s[i + 1])
                    i += 2
                    continue
                i += 1
                if c2 == quote:
                    break
        elif ch == "/" and i + 1 < n and s[i + 1] == "/":
            i += 2
            while i < n and s[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and s[i + 1] == "*":
            end = s.find("*/", i + 2)
            if end == -1:
                return False, "Unclosed C++ block comment"
            out.append(" ")
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return True, "".join(out)


def verify_cpp_safety(code: str) -> Tuple[bool, str]:
    """Static pre-compile safety gate for sandboxed C++ candidate verification."""
    if not isinstance(code, str) or not code.strip():
        return False, "Empty C++ source"
    if len(code.encode("utf-8", errors="replace")) > MAX_CODE_BYTES:
        return False, f"C++ source exceeds maximum size ({MAX_CODE_BYTES} B)"
    if re.search(r"\?\?[=/'()!<>-]", code):
        return False, "Forbidden C++ trigraph sequence"
    ok_strip, cleaned = _strip_cpp_comments_and_splices(code)
    if not ok_strip:
        return False, cleaned

    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln.startswith("#"):
            continue
        if "##" in ln:
            return False, "Forbidden C++ preprocessor token-pasting (##)"
        m_inc = re.match(r"^#\s*include\b(.*)$", ln)
        if m_inc:
            rest = m_inc.group(1).strip()
            m_lit = re.match(r"^[<\"]([^>\"]+)[>\"]$", rest)
            if not m_lit:
                return False, f"Forbidden non-literal #include directive: {ln}"
            hdr = m_lit.group(1).strip()
            if hdr.startswith(("/", "\\")) or ".." in hdr or "\\" in hdr:
                return False, f"Forbidden absolute or traversal #include: {hdr}"
            if _CPP_FORBIDDEN_HEADERS_RE.search(hdr):
                return False, f"Forbidden C++ header: {hdr}"

    m_id = _CPP_FORBIDDEN_IDENT_RE.search(cleaned)
    if m_id:
        return False, f"Forbidden C++ identifier: {m_id.group(0)}"
    return True, "OK"


def verify_cpp_sandboxed(
    branch_id: str,
    code: str,
    test_harness: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    compile_timeout_s: float = 8.0,
    check_safety: bool = True,
    memory_limit_mb: Optional[int] = DEFAULT_MEMORY_LIMIT_MB,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> VerificationResult:
    """
    Compile and run C++ `code` + `test_harness` inside an isolated temporary
    directory using `g++`/`clang++` (`shell=False`), scrubbed env, strict
    compile & run timeouts, output caps, and process-group cleanup.
    """
    t0 = time.perf_counter()
    eff_timeout = _clamp_timeout(timeout_s)
    eff_comp_timeout = _clamp_timeout(compile_timeout_s)

    if check_safety:
        ok, msg = verify_cpp_safety(code)
        if not ok:
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="cpp",
                passed=False,
                status="AST_REJECT",
                score=0.0,
                returncode=2,
                stdout="",
                stderr=msg,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                evidence_hash=_hash_evidence(branch_id, code, msg),
            )

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="cpp",
            passed=False,
            status="TOOL_UNAVAILABLE",
            score=0.0,
            returncode=127,
            stdout="",
            stderr="No C++ compiler (g++/clang++) found in PATH",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            evidence_hash=_hash_evidence(branch_id, code, "NO_COMPILER"),
        )

    with tempfile.TemporaryDirectory(prefix="asm_cppver_") as tmpdir:
        tmp_path = Path(tmpdir)
        src_path = tmp_path / "candidate.cpp"
        bin_path = tmp_path / ("candidate.exe" if os.name == "nt" else "candidate_bin")
        combined_src = code.rstrip() + "\n\n// --- Test Harness ---\n" + test_harness + "\n"
        src_path.write_text(combined_src, encoding="utf-8")

        env = _build_scrubbed_env(tmp_path)
        comp_cmd = [
            compiler,
            "-O1",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-o",
            str(bin_path),
            str(src_path),
        ]
        crc, cout, cerr, cto, ctrunc = _run_sandboxed_process(
            cmd=comp_cmd,
            cwd=tmp_path,
            env=env,
            timeout_s=eff_comp_timeout,
            max_output_bytes=max_output_bytes,
            cancel_event=cancel_event,
        )
        if crc == -3 and cancel_event is not None and cancel_event.is_set():
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="cpp",
                passed=False,
                status="CANCELLED",
                score=0.0,
                returncode=-3,
                stdout=cout,
                stderr=cerr,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                evidence_hash=_hash_evidence(branch_id, code, "CANCELLED"),
                output_truncated=ctrunc,
            )
        if cto:
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="cpp",
                passed=False,
                status="TIMEOUT",
                score=0.0,
                returncode=-1,
                stdout=cout,
                stderr=(cerr + "\nCompiler killed after timeout").strip(),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                evidence_hash=_hash_evidence(branch_id, code, "COMPILE_TIMEOUT"),
                output_truncated=ctrunc,
            )
        if crc != 0 or not bin_path.exists():
            return VerificationResult(
                branch_id=branch_id,
                verifier_kind="cpp",
                passed=False,
                status="COMPILE_ERR",
                score=0.0,
                returncode=crc,
                stdout=cout,
                stderr=cerr,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                evidence_hash=_hash_evidence(branch_id, code, "COMPILE_ERR", str(crc)),
                output_truncated=ctrunc,
            )

        if os.name == "posix":
            cpu_sec = max(1, int(math.ceil(eff_timeout)) + 1)
            mem_bytes = int(memory_limit_mb) * 1024 * 1024 if memory_limit_mb is not None else 0
            rlim_exec = (
                "import os, resource, sys\n"
                f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_sec}, {cpu_sec}))\n"
                "resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))\n"
                + (f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n" if mem_bytes > 0 else "")
                + "os.execv(sys.argv[1], [sys.argv[1]])\n"
            )
            run_cmd = [sys.executable, "-I", "-c", rlim_exec, str(bin_path)]
        else:
            run_cmd = [str(bin_path)]

        rc, out_s, err_s, timed_out, truncated = _run_sandboxed_process(
            cmd=run_cmd,
            cwd=tmp_path,
            env=env,
            timeout_s=eff_timeout,
            max_output_bytes=max_output_bytes,
            cancel_event=cancel_event,
        )

    dt = (time.perf_counter() - t0) * 1000.0
    if rc == -3 and cancel_event is not None and cancel_event.is_set():
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="cpp",
            passed=False,
            status="CANCELLED",
            score=0.0,
            returncode=-3,
            stdout=out_s,
            stderr=err_s,
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, code, "CANCELLED"),
            output_truncated=truncated,
        )
    if timed_out:
        return VerificationResult(
            branch_id=branch_id,
            verifier_kind="cpp",
            passed=False,
            status="TIMEOUT",
            score=0.0,
            returncode=-1,
            stdout=out_s,
            stderr=(err_s + f"\nKilled after timeout={eff_timeout:.2f}s").strip(),
            elapsed_ms=dt,
            evidence_hash=_hash_evidence(branch_id, code, "TIMEOUT"),
            output_truncated=truncated,
        )
    passed = rc == 0
    status = "PASS" if passed else ("FAIL" if "Assertion" in err_s or "assert" in err_s.lower() else "CRASH")
    return VerificationResult(
        branch_id=branch_id,
        verifier_kind="cpp",
        passed=passed,
        status=status,
        score=1.0 if passed else 0.0,
        returncode=rc,
        stdout=out_s,
        stderr=err_s,
        elapsed_ms=dt,
        evidence_hash=_hash_evidence(branch_id, code, status, str(rc)),
        output_truncated=truncated,
    )


# =============================================================================
# 4. 72-Thread Parallel Verifier Pool with Early-Exit & Mid-Thought Pruning
# =============================================================================

class ParallelTreeVerifier:
    """
    Production-hardened parallel CPU verification pool (configurable up to 72
    worker threads) supporting concurrent sandboxed Python/pytest/C++/Math
    verification, mid-thought pruning, and immediate early-exit on 100% pass.
    """

    def __init__(
        self,
        max_workers: Optional[int] = None,
        default_timeout_s: float = DEFAULT_TIMEOUT_S,
        memory_limit_mb: Optional[int] = DEFAULT_MEMORY_LIMIT_MB,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> None:
        workers = DEFAULT_VERIFIER_THREADS if max_workers is None else int(max_workers)
        if workers < 1 or workers > MAX_VERIFIER_THREADS:
            raise ValueError(f"max_workers must be in [1, {MAX_VERIFIER_THREADS}], got {workers}")
        self.max_workers = workers
        self.default_timeout_s = _clamp_timeout(default_timeout_s)
        self.memory_limit_mb = memory_limit_mb
        self.max_output_bytes = int(max_output_bytes)
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="asm_ver")
        self._lock = threading.Lock()
        self._stats: Dict[str, int] = {
            "submitted": 0,
            "passed": 0,
            "failed": 0,
            "timeouts": 0,
            "ast_rejected": 0,
            "early_exits": 0,
        }

    def _record(self, res: VerificationResult) -> VerificationResult:
        with self._lock:
            if res.passed:
                self._stats["passed"] += 1
            else:
                self._stats["failed"] += 1
                if res.status == "TIMEOUT":
                    self._stats["timeouts"] += 1
                elif res.status == "AST_REJECT":
                    self._stats["ast_rejected"] += 1
        return res

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def submit_python(
        self,
        branch_id: str,
        code: str,
        test_harness: str,
        timeout_s: Optional[float] = None,
        check_ast: bool = True,
        use_pytest: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> Future[VerificationResult]:
        with self._lock:
            self._stats["submitted"] += 1
        eff_to = self.default_timeout_s if timeout_s is None else _clamp_timeout(timeout_s)
        return self._pool.submit(
            lambda: self._record(
                verify_python_sandboxed(
                    branch_id=branch_id,
                    code=code,
                    test_harness=test_harness,
                    timeout_s=eff_to,
                    check_ast=check_ast,
                    use_pytest=use_pytest,
                    memory_limit_mb=self.memory_limit_mb,
                    max_output_bytes=self.max_output_bytes,
                    cancel_event=cancel_event,
                )
            )
        )

    def submit_cpp(
        self,
        branch_id: str,
        code: str,
        test_harness: str,
        timeout_s: Optional[float] = None,
        check_safety: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Future[VerificationResult]:
        with self._lock:
            self._stats["submitted"] += 1
        eff_to = self.default_timeout_s if timeout_s is None else _clamp_timeout(timeout_s)
        return self._pool.submit(
            lambda: self._record(
                verify_cpp_sandboxed(
                    branch_id=branch_id,
                    code=code,
                    test_harness=test_harness,
                    timeout_s=eff_to,
                    check_safety=check_safety,
                    memory_limit_mb=self.memory_limit_mb,
                    max_output_bytes=self.max_output_bytes,
                    cancel_event=cancel_event,
                )
            )
        )

    def submit_math(
        self,
        branch_id: str,
        candidate_text: str,
        expected_expr: str,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> Future[VerificationResult]:
        with self._lock:
            self._stats["submitted"] += 1
        return self._pool.submit(
            lambda: self._record(
                verify_math_deterministic(
                    branch_id=branch_id,
                    candidate_text=candidate_text,
                    expected_expr=expected_expr,
                    rtol=rtol,
                    atol=atol,
                )
            )
        )

    def verify_batch_parallel(
        self,
        jobs: Iterable[Tuple[str, Callable[..., VerificationResult]]],
        early_exit: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[List[VerificationResult], Optional[VerificationResult]]:
        """
        Execute verification callables across the worker thread pool.
        Callables may accept `()` or `(cancel_event,)`.
        When `early_exit=True`, immediately sets `cancel_event`, cancels queued
        futures, and returns as soon as ANY branch achieves 100% pass.
        """
        eff_cancel = cancel_event if cancel_event is not None else threading.Event()
        futures: Dict[Future[VerificationResult], str] = {}

        def _invoke(fn: Callable[..., VerificationResult]) -> VerificationResult:
            try:
                return self._record(fn(eff_cancel))
            except TypeError as exc:
                if "positional argument" in str(exc):
                    return self._record(fn())
                raise

        for bid, fn in jobs:
            with self._lock:
                self._stats["submitted"] += 1
            fut = self._pool.submit(_invoke, fn)
            futures[fut] = bid

        results: List[VerificationResult] = []
        winner: Optional[VerificationResult] = None
        for fut in as_completed(list(futures.keys())):
            res = fut.result()
            results.append(res)
            if early_exit and res.passed and winner is None:
                winner = res
                eff_cancel.set()
                with self._lock:
                    self._stats["early_exits"] += 1
                for other in futures:
                    if other is not fut:
                        other.cancel()
                break
        return results, winner

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=not wait)

    def __enter__(self) -> "ParallelTreeVerifier":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.shutdown(wait=True)
