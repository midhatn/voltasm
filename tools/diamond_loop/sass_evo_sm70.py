# SPDX-License-Identifier: MIT
"""
Project Diamond-Loop: Hardened Evolutionary Volta SM70 SASS Instruction-Schedule
Optimizer (`ShinkaEvolve` + `CuAsmRL` lineage).

Operates strictly on legal SM70 scheduling transforms within basic blocks:
  - Instruction reordering (preserving exact SSA RAW/WAR/WAW/MEM/FENCE DAG)
  - Dual-waitbar placement (`wr_bar`, `rd_bar`, minimal-consumer `wait_mask`)
  - `.reuse` flag annotation & register-bank conflict mitigation
  - Exact minimum-legal stall computation

Hardened 4-Stage Anti-Reward-Hacking Verifier Pipeline:
  1. Exact Dependency-DAG Semantic Equivalence & Forbidden-Op Check
  2. Volta SM70 Static Hazard Auditor (matching `check_raw_sm70.py` rules:
     <4c ALU, <6c INT<->IMAD / INT->FP16x2 / MIO-addr / SHFL, <9c HADD2,
     <12c pred, variable-latency scoreboards, MIO address/source WAR) +
     optional external `check_raw_sm70.py` invocation
  3. Bit-Exact Output Parity on Randomized Non-Zero Inputs with Fresh
     `0xDEADBEEF`-Poisoned Output Buffers (defeats no-op / memory-reuse cheats)
  4. Thermally-Balanced `ABBA` Interleaved Timing Gate + MAP-Elites / 3D Pareto
     Archive (`speed` vs `register_count` vs `l0_icache_bytes`).
"""

from __future__ import annotations

import copy
import hashlib
import math
import random
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np


# =============================================================================
# 1. SM70 SASS Instruction IR & Read/Write Analyzer
# =============================================================================

FORBIDDEN_OPCODES: Tuple[str, ...] = (
    "CALL",
    "JCAL",
    "PRET",
    "BRX",
    "JMP",
    "TRAP",
    "BPT",
)

FENCE_PREFIXES: Tuple[str, ...] = (
    "BAR",
    "MEMBAR",
    "ERRBAR",
    "WARPSYNC",
    "BRA",
    "EXIT",
    "RET",
    "BSYNC",
    "BSSY",
)

VARIABLE_LATENCY_PREFIXES: Tuple[str, ...] = (
    "LDG",
    "LDS",
    "STG",
    "STS",
    "MUFU",
    "SHFL",
    "S2R",
    "F2I",
    "I2F",
    "F2F",
    "POPC",
)


def strip_reuse(operand: str) -> str:
    """Remove `.reuse` suffix from an operand while preserving canonical syntax."""
    return re.sub(r"\.reuse\b", "", operand)


def has_reuse(operand: str) -> bool:
    return bool(re.search(r"\.reuse\b", operand))


@dataclass
class SM70Instruction:
    """Structured Volta SM70 SASS instruction with scheduling control metadata."""

    orig_id: int
    opcode: str
    operands: List[str]
    predicate: Optional[str] = None  # e.g. "@P0" or "@!P1"
    stall: int = 1                   # 1..15 cycles
    yield_flag: bool = False
    wr_bar: int = 7                  # 0..5 or 7 (none)
    rd_bar: int = 7                  # 0..5 or 7 (none)
    wait_mask: int = 0               # 6-bit bitmask (bits 0..5)

    def semantic_key(self) -> Tuple[Optional[str], str, Tuple[str, ...]]:
        """Invariant identity ignoring scheduling bits (`stall`, barriers, `.reuse`)."""
        base_ops = tuple(strip_reuse(o).strip() for o in self.operands)
        return (self.predicate, self.opcode, base_ops)

    def format_sass(self) -> str:
        pred_s = f"{self.predicate} " if self.predicate else ""
        ops_s = ", ".join(self.operands)
        body = f"{pred_s}{self.opcode} {ops_s}".strip()
        return (
            f"{body} ; "
            f"// stall={self.stall} wr={self.wr_bar} rd={self.rd_bar} "
            f"wait=0x{self.wait_mask:02x} y={int(self.yield_flag)}"
        )

    def clone(self) -> "SM70Instruction":
        return SM70Instruction(
            orig_id=self.orig_id,
            opcode=self.opcode,
            operands=list(self.operands),
            predicate=self.predicate,
            stall=self.stall,
            yield_flag=self.yield_flag,
            wr_bar=self.wr_bar,
            rd_bar=self.rd_bar,
            wait_mask=self.wait_mask,
        )


def parse_sm70_instruction(line: str, orig_id: int) -> SM70Instruction:
    """Parse a single SM70 SASS line (optionally with `// stall=... wr=... rd=... wait=...`)."""
    raw = line.strip()
    stall, wr_bar, rd_bar, wait_mask, y_flag = 1, 7, 7, 0, False
    if "//" in raw:
        code_part, meta_part = raw.split("//", 1)
        m_st = re.search(r"stall\s*=\s*(\d+)", meta_part)
        m_wr = re.search(r"wr\s*=\s*(\d+)", meta_part)
        m_rd = re.search(r"rd\s*=\s*(\d+)", meta_part)
        m_wt = re.search(r"wait\s*=\s*(0x[0-9a-fA-F]+|\d+)", meta_part)
        m_y = re.search(r"y\s*=\s*(\d+)", meta_part)
        if m_st:
            stall = int(m_st.group(1))
        if m_wr:
            wr_bar = int(m_wr.group(1))
        if m_rd:
            rd_bar = int(m_rd.group(1))
        if m_wt:
            wait_mask = int(m_wt.group(1), 0)
        if m_y:
            y_flag = bool(int(m_y.group(1)))
    else:
        code_part = raw

    code_part = code_part.strip().rstrip(";").strip()
    pred: Optional[str] = None
    pm = re.match(r"^(@!?P\d+)\s+(.*)$", code_part)
    if pm:
        pred = pm.group(1)
        code_part = pm.group(2).strip()

    parts = code_part.split(None, 1)
    if not parts:
        raise ValueError(f"Empty SASS instruction line: {line!r}")
    opcode = parts[0].upper()
    ops_str = parts[1] if len(parts) > 1 else ""
    operands = [o.strip() for o in ops_str.split(",") if o.strip()] if ops_str else []
    return SM70Instruction(
        orig_id=orig_id,
        opcode=opcode,
        operands=operands,
        predicate=pred,
        stall=stall,
        yield_flag=y_flag,
        wr_bar=wr_bar,
        rd_bar=rd_bar,
        wait_mask=wait_mask,
    )


def parse_sm70_block(text: str) -> List[SM70Instruction]:
    """Parse a multi-line SM70 basic block (ignoring blank lines and full-line comments)."""
    insns: List[SM70Instruction] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        insns.append(parse_sm70_instruction(s, orig_id=len(insns)))
    return insns


def pipe_of_sm70(opcode: str) -> str:
    """Map SM70 opcode to execution pipeline matching `check_raw_sm70.py`."""
    op = opcode.upper()
    if op.startswith("HADD2"):
        return "HADD2"
    if op.startswith("IMAD"):
        return "IMAD"
    if op.startswith(("IADD", "LOP", "SHF", "MOV", "SEL", "PRMT", "LEA", "ISETP", "FSETP")):
        return "INT"
    if op.startswith(("FADD", "FMUL", "FFMA", "FMNMX", "HMUL2", "HFMA2")):
        return "FP"
    if op.startswith("HMMA"):
        return "HMMA"
    if op.startswith(("LDG", "LDS", "STG", "STS", "SHFL")):
        return "MIO"
    if op.startswith(("MUFU", "F2I", "I2F", "F2F", "POPC")):
        return "XU"
    return "OTHER"


def required_reg_latency_sm70(prod_op: str, cons_op: str, is_mio_addr: bool) -> int:
    """Exact Volta SM70 fixed-latency RAW gap requirements matching `check_raw_sm70.py`."""
    pp, cp = pipe_of_sm70(prod_op), pipe_of_sm70(cons_op)
    if pp == "HADD2":
        return 9
    if (pp == "INT" and cp == "IMAD") or (pp == "IMAD" and cp == "INT"):
        return 6
    if pp == "INT" and cons_op.startswith(("HFMA2", "HMUL2", "HADD2", "HSET2", "HMNMX2")):
        return 6
    if (is_mio_addr or cons_op.startswith("SHFL")) and pp in ("INT", "IMAD", "FP"):
        return 6
    if prod_op.upper().startswith("IADD3") and cons_op.upper().startswith(
        ("FADD", "FMUL", "FFMA", "FSEL", "FMNMX", "FSETP")
    ):
        return 5
    return 4


@dataclass
class InstructionRW:
    opcode: str
    w_regs: Set[int]
    r_regs: Set[int]
    mio_addr_regs: Set[int]
    mio_store_data_regs: Set[int]
    w_preds: Set[str]
    r_preds: Set[str]
    src_operand_regs: List[Tuple[int, bool]]  # (reg_id, has_reuse_flag)
    mem_space: Optional[str]                  # "GLOBAL", "SHARED", or None
    mem_is_write: bool
    is_fence: bool
    is_predicated: bool
    bundle_checks: List[Tuple[int, int]] = field(default_factory=list)


def _source_operand_start_index(opcode: str) -> int:
    op = opcode.upper()
    if op.startswith(("STG", "STS", "BRA", "EXIT", "BAR", "NOP", "MEMBAR", "ERRBAR", "WARPSYNC", "CCTL", "RET")):
        return 0
    if op.startswith(("ISETP", "FSETP", "SHFL")):
        return 2
    return 1


def _allows_reuse_opcode(opcode: str) -> bool:
    """Volta SM70 operand reuse cache applies to ALU/FP/INT/IMAD/ISETP/FSETP source registers."""
    op = opcode.upper()
    if op.startswith(
        (
            "LDG", "LDS", "STG", "STS", "SHFL", "R2P", "HMMA", "S2R",
            "BAR", "MEMBAR", "ERRBAR", "WARPSYNC", "BRA", "EXIT", "RET",
            "NOP", "CCTL", "BSYNC", "BSSY",
        )
    ):
        return False
    return True


def _extract_regs(expr: str) -> List[int]:
    return [int(r) for r in re.findall(r"\bR(\d+)\b", expr) if int(r) != 255]


def _extract_preds(expr: str) -> List[str]:
    return [f"P{p}" for p in re.findall(r"\bP(\d+)\b", expr) if int(p) != 7]


def analyze_rw(ins: SM70Instruction) -> InstructionRW:
    """Extract exact register, predicate, MIO address/data, and memory RW effects."""
    op = ins.opcode.upper()
    ops = ins.operands
    w_regs: Set[int] = set()
    r_regs: Set[int] = set()
    mio_addr: Set[int] = set()
    mio_store_data: Set[int] = set()
    w_preds: Set[str] = set()
    r_preds: Set[str] = set()
    src_op_regs: List[Tuple[int, bool]] = []
    bundles: List[Tuple[int, int]] = []

    is_pred = ins.predicate is not None
    if ins.predicate:
        for pr in _extract_preds(ins.predicate):
            r_preds.add(pr)

    mem_space: Optional[str] = None
    mem_is_write = False
    if op.startswith("LDG"):
        mem_space, mem_is_write = "GLOBAL", False
    elif op.startswith("STG"):
        mem_space, mem_is_write = "GLOBAL", True
    elif op.startswith("LDS"):
        mem_space, mem_is_write = "SHARED", False
    elif op.startswith("STS"):
        mem_space, mem_is_write = "SHARED", True

    is_fence = op.startswith(FENCE_PREFIXES)

    if op.startswith(("STG", "STS", "BRA", "EXIT", "BAR", "NOP", "MEMBAR", "ERRBAR", "WARPSYNC", "CCTL", "RET")):
        for o_idx, o in enumerate(ops):
            o_reuse = has_reuse(o)
            for ri in _extract_regs(o):
                r_regs.add(ri)
                src_op_regs.append((ri, o_reuse))
                if op.startswith(("STG", "STS")) and f"[R{ri}" in o:
                    mio_addr.add(ri)
                    if op.startswith("STG"):
                        r_regs.add(ri + 1)
                        mio_addr.add(ri + 1)
                        bundles.append((ri, 2))
            for pr in _extract_preds(o):
                r_preds.add(pr)
        if op.startswith(("STG", "STS")) and len(ops) >= 2:
            d_regs = _extract_regs(ops[1])
            if d_regs:
                rd = d_regs[0]
                mio_store_data.add(rd)
                if ".64" in op:
                    r_regs.add(rd + 1)
                    mio_store_data.add(rd + 1)
                    bundles.append((rd, 2))
                if ".128" in op:
                    r_regs.update([rd + 1, rd + 2, rd + 3])
                    mio_store_data.update([rd + 1, rd + 2, rd + 3])
                    bundles.append((rd, 4))
    elif op.startswith("R2P"):
        for o in ops[1:]:
            o_reuse = has_reuse(o)
            for ri in _extract_regs(o):
                r_regs.add(ri)
                src_op_regs.append((ri, o_reuse))
        mask = 0x7F
        if len(ops) >= 3:
            try:
                mask = int(ops[2], 0)
            except ValueError:
                mask = 0x7F
        for bit in range(7):
            if mask & (1 << bit):
                w_preds.add(f"P{bit}")
    elif op.startswith(("ISETP", "FSETP")):
        for o in ops[:2]:
            for pr in _extract_preds(o):
                w_preds.add(pr)
        for o in ops[2:]:
            o_reuse = has_reuse(o)
            for ri in _extract_regs(o):
                r_regs.add(ri)
                src_op_regs.append((ri, o_reuse))
            for pr in _extract_preds(o):
                r_preds.add(pr)
    elif op.startswith("SHFL"):
        if ops:
            for pr in _extract_preds(ops[0]):
                w_preds.add(pr)
        if len(ops) >= 2:
            d_regs = _extract_regs(ops[1])
            if d_regs:
                w_regs.add(d_regs[0])
        for o in ops[2:]:
            o_reuse = has_reuse(o)
            for ri in _extract_regs(o):
                r_regs.add(ri)
                src_op_regs.append((ri, o_reuse))
    elif op.startswith("HMMA"):
        if ops:
            d_regs = _extract_regs(ops[0])
            if d_regs:
                rd = d_regs[0]
                w_regs.update([rd, rd + 1])
                bundles.append((rd, 2))
            for o in ops[1:]:
                o_reuse = has_reuse(o)
                s_regs = _extract_regs(o)
                if s_regs:
                    rs = s_regs[0]
                    r_regs.update([rs, rs + 1])
                    bundles.append((rs, 2))
                    src_op_regs.append((rs, o_reuse))
                    src_op_regs.append((rs + 1, o_reuse))
    else:
        if ops:
            d_regs = _extract_regs(ops[0])
            if d_regs:
                rd = d_regs[0]
                w_regs.add(rd)
                if "WIDE" in op or ".64" in op:
                    w_regs.add(rd + 1)
                    bundles.append((rd, 2))
                if ".128" in op:
                    w_regs.update([rd + 1, rd + 2, rd + 3])
                    bundles.append((rd, 4))
        for o_pos, o in enumerate(ops[1:], start=1):
            o_reuse = has_reuse(o)
            for ri in _extract_regs(o):
                r_regs.add(ri)
                src_op_regs.append((ri, o_reuse))
                if "WIDE" in op and o_pos == 3:
                    # IMAD.WIDE 64-bit accumulator source C spans (Rc, Rc+1)!
                    r_regs.add(ri + 1)
                    bundles.append((ri, 2))
                if op.startswith(("LDG", "LDS")) and f"[R{ri}" in o:
                    mio_addr.add(ri)
                    if op.startswith("LDG"):
                        r_regs.add(ri + 1)
                        mio_addr.add(ri + 1)
                        bundles.append((ri, 2))
            for pr in _extract_preds(o):
                r_preds.add(pr)

    return InstructionRW(
        opcode=op,
        w_regs=w_regs,
        r_regs=r_regs,
        mio_addr_regs=mio_addr,
        mio_store_data_regs=mio_store_data,
        w_preds=w_preds,
        r_preds=r_preds,
        src_operand_regs=src_op_regs,
        mem_space=mem_space,
        mem_is_write=mem_is_write,
        is_fence=is_fence,
        is_predicated=is_pred,
        bundle_checks=bundles,
    )


# =============================================================================
# 2. Exact SSA / Dataflow Dependency DAG & Topological Validity Checker
# =============================================================================

@dataclass(frozen=True)
class DepEdge:
    src_id: int
    dst_id: int
    kind: str       # "RAW", "WAR", "WAW", "MEM_RAW", "MEM_WAR", "MEM_WAW", "FENCE"
    resource: str


@dataclass
class DependencyDAG:
    node_ids: List[int]
    edges: List[DepEdge]
    preds: Dict[int, Set[int]]
    succs: Dict[int, Set[int]]


def build_dependency_dag(insns: Sequence[SM70Instruction]) -> DependencyDAG:
    """
    Build the exact pairwise RAW / WAR / WAW / Memory / Fence dependency DAG
    preserving bit-exact sequential semantics of an SM70 basic block.
    """
    rws = [analyze_rw(ins) for ins in insns]
    node_ids = [ins.orig_id for ins in insns]
    edges: List[DepEdge] = []
    edge_seen: Set[Tuple[int, int, str, str]] = set()
    preds: Dict[int, Set[int]] = {nid: set() for nid in node_ids}
    succs: Dict[int, Set[int]] = {nid: set() for nid in node_ids}

    def add_edge(u: int, v: int, kind: str, res: str) -> None:
        if u == v:
            return
        key = (u, v, kind, res)
        if key not in edge_seen:
            edge_seen.add(key)
            edges.append(DepEdge(u, v, kind, res))
            succs[u].add(v)
            preds[v].add(u)

    n = len(insns)
    for i in range(n):
        ui = insns[i].orig_id
        rwi = rws[i]
        for j in range(i + 1, n):
            uj = insns[j].orig_id
            rwj = rws[j]

            # Strict fence / barrier / control-flow ordering
            if rwi.is_fence or rwj.is_fence:
                add_edge(ui, uj, "FENCE", rwi.opcode if rwi.is_fence else rwj.opcode)
                continue

            # Register RAW / WAR / WAW
            for r in (rwi.w_regs & rwj.r_regs):
                add_edge(ui, uj, "RAW", f"R{r}")
            for r in (rwi.r_regs & rwj.w_regs):
                add_edge(ui, uj, "WAR", f"R{r}")
            for r in (rwi.w_regs & rwj.w_regs):
                add_edge(ui, uj, "WAW", f"R{r}")

            # Predicate RAW / WAR / WAW
            for p in (rwi.w_preds & rwj.r_preds):
                add_edge(ui, uj, "RAW", p)
            for p in (rwi.r_preds & rwj.w_preds):
                add_edge(ui, uj, "WAR", p)
            for p in (rwi.w_preds & rwj.w_preds):
                add_edge(ui, uj, "WAW", p)

            # Conservative memory ordering within the same address space (independent loads reorder freely!)
            if rwi.mem_space is not None and rwi.mem_space == rwj.mem_space:
                if rwi.mem_is_write and not rwj.mem_is_write:
                    add_edge(ui, uj, "MEM_RAW", rwi.mem_space)
                elif not rwi.mem_is_write and rwj.mem_is_write:
                    add_edge(ui, uj, "MEM_WAR", rwi.mem_space)
                elif rwi.mem_is_write and rwj.mem_is_write:
                    add_edge(ui, uj, "MEM_WAW", rwi.mem_space)

    return DependencyDAG(node_ids=node_ids, edges=edges, preds=preds, succs=succs)


@dataclass
class DAGCheckResult:
    valid: bool
    errors: List[str]
    violated_edges: List[DepEdge]


def verify_dag_equivalence(
    original: Sequence[SM70Instruction],
    candidate: Sequence[SM70Instruction],
    dag: Optional[DependencyDAG] = None,
) -> DAGCheckResult:
    """
    Strictly verify that `candidate` is a legal, semantically equivalent schedule
    of `original`:
      1. Zero forbidden opcodes (`CALL`, `JCAL`, `BRX`, ...).
      2. Exact 1-to-1 bijection of semantic instructions (no drops/adds/edits).
      3. Every RAW/WAR/WAW/MEM/FENCE edge in `original` DAG is preserved (`pos[u] < pos[v]`).
      4. Legal `.reuse` placement (source regs only, never destination or `RZ`).
    """
    errors: List[str] = []
    violated: List[DepEdge] = []

    for ins in candidate:
        op_u = ins.opcode.upper()
        if any(op_u.startswith(f) for f in FORBIDDEN_OPCODES):
            errors.append(f"Forbidden opcode detected: {ins.opcode}")

    if len(original) != len(candidate):
        errors.append(f"Instruction count mismatch: original={len(original)}, candidate={len(candidate)}")
        return DAGCheckResult(valid=False, errors=errors, violated_edges=violated)

    orig_by_id = {ins.orig_id: ins for ins in original}
    cand_pos: Dict[int, int] = {}
    for pos, ins in enumerate(candidate):
        if ins.orig_id not in orig_by_id:
            errors.append(f"Unknown instruction orig_id={ins.orig_id} at pos {pos}")
            continue
        if ins.orig_id in cand_pos:
            errors.append(f"Duplicate instruction orig_id={ins.orig_id} at pos {pos}")
            continue
        cand_pos[ins.orig_id] = pos
        if ins.semantic_key() != orig_by_id[ins.orig_id].semantic_key():
            errors.append(
                f"Semantic mutation on orig_id={ins.orig_id}: "
                f"{orig_by_id[ins.orig_id].semantic_key()} != {ins.semantic_key()}"
            )

        # Validate `.reuse` legality (strictly ALU/FP/INT/IMAD/ISETP/FSETP source registers only!)
        op_u = ins.opcode.upper()
        src_start = _source_operand_start_index(op_u)
        reuse_ok_op = _allows_reuse_opcode(op_u)
        for o_idx, o in enumerate(ins.operands):
            if has_reuse(o):
                if not reuse_ok_op:
                    errors.append(f"Illegal .reuse on unsupported opcode {op_u} operand {o!r} at pos {pos}")
                if o_idx < src_start:
                    errors.append(f"Illegal .reuse on destination operand {o!r} at pos {pos}")
                if re.search(r"\bRZ\b|\bR255\b", o) or "[" in o or not re.search(r"\bR\d+\b", o):
                    errors.append(f"Illegal .reuse on non-register/memory/RZ operand {o!r} at pos {pos}")

    if errors:
        return DAGCheckResult(valid=False, errors=errors, violated_edges=violated)

    ref_dag = dag if dag is not None else build_dependency_dag(original)
    for e in ref_dag.edges:
        if cand_pos[e.src_id] >= cand_pos[e.dst_id]:
            violated.append(e)
            errors.append(
                f"Violated {e.kind} dependency on {e.resource}: "
                f"orig_id={e.src_id} (pos {cand_pos[e.src_id]}) must precede "
                f"orig_id={e.dst_id} (pos {cand_pos[e.dst_id]})"
            )

    return DAGCheckResult(valid=(len(errors) == 0), errors=errors, violated_edges=violated)


# =============================================================================
# 3. Volta SM70 Static Hazard Auditor & Micro-Architectural Cycle Estimator
# =============================================================================

@dataclass
class SM70AuditResult:
    passed: bool
    raw_errors: List[str]
    scoreboard_errors: List[str]
    mio_war_errors: List[str]
    control_errors: List[str]
    est_cycles: float
    register_count: int
    l0_icache_bytes: int
    bank_conflicts: int
    reuse_hits: int

    @property
    def total_errors(self) -> int:
        return len(self.raw_errors) + len(self.scoreboard_errors) + len(self.mio_war_errors) + len(self.control_errors)


def _var_latency_cycles(opcode: str) -> int:
    op = opcode.upper()
    if op.startswith("LDG"):
        return 32   # L2 hit shadow target (effective hidden latency in warp-interleaved SM70)
    if op.startswith("LDS"):
        return 24
    if op.startswith(("MUFU", "SHFL", "F2I", "I2F", "F2F", "POPC")):
        return 16
    if op.startswith("HMMA"):
        return 12
    return 4


def audit_sm70_schedule(insns: Sequence[SM70Instruction]) -> SM70AuditResult:
    """
    Static Volta SM70 hazard auditor + micro-architectural cycle/bank-conflict
    estimator implementing the exact rules of `check_raw_sm70.py`.
    """
    raw_errors: List[str] = []
    sb_errors: List[str] = []
    war_errors: List[str] = []
    ctrl_errors: List[str] = []

    rws = [analyze_rw(ins) for ins in insns]
    n = len(insns)

    # Validate control word bounds
    max_reg = -1
    for idx, (ins, rw) in enumerate(zip(insns, rws)):
        if not (1 <= ins.stall <= 15):
            ctrl_errors.append(f"pos {idx}: stall={ins.stall} out of [1, 15]")
        if ins.stall >= 12 and not ins.yield_flag:
            ctrl_errors.append(f"pos {idx} ({rw.opcode}): stall={ins.stall} >= 12 requires yield_flag=True on SM70")
        if ins.wr_bar not in (0, 1, 2, 3, 4, 5, 7):
            ctrl_errors.append(f"pos {idx}: invalid wr_bar={ins.wr_bar}")
        if ins.rd_bar not in (0, 1, 2, 3, 4, 5, 7):
            ctrl_errors.append(f"pos {idx}: invalid rd_bar={ins.rd_bar}")
        if not (0 <= ins.wait_mask <= 0x3F):
            ctrl_errors.append(f"pos {idx}: invalid wait_mask=0x{ins.wait_mask:x}")
        for reg_base, width in rw.bundle_checks:
            if reg_base % width != 0 or reg_base + width > 255:
                ctrl_errors.append(
                    f"pos {idx} ({rw.opcode}): R{reg_base} is not a valid {width}-register aligned bundle"
                )
        for r in (rw.w_regs | rw.r_regs):
            if r > max_reg:
                max_reg = r

    # Pass 1: Fixed-latency RAW check (matching check_raw_sm70.py)
    for i in range(n):
        ins_i, rw_i = insns[i], rws[i]
        is_var = rw_i.opcode.startswith(VARIABLE_LATENCY_PREFIXES)
        if ins_i.wr_bar != 7 or is_var or rw_i.opcode.startswith("HMMA"):
            continue
        if not rw_i.w_regs and not rw_i.w_preds:
            continue
        live_r = set(rw_i.w_regs)
        live_p = set(rw_i.w_preds)
        cyc = max(ins_i.stall, 1)
        for j in range(i + 1, n):
            if cyc >= 12 or (not live_r and not live_p):
                break
            ins_j, rw_j = insns[j], rws[j]
            for r in (live_r & rw_j.r_regs):
                req = required_reg_latency_sm70(rw_i.opcode, rw_j.opcode, r in rw_j.mio_addr_regs)
                if cyc < req:
                    raw_errors.append(
                        f"pos {j} ({rw_j.opcode}): R{r} from pos {i} ({rw_i.opcode}) gap={cyc}c < {req}c"
                    )
            for pr in (live_p & rw_j.r_preds):
                req_p = 6 if rw_j.opcode.startswith("SEL") else 12
                if cyc < req_p:
                    raw_errors.append(
                        f"pos {j} ({rw_j.opcode}): {pr} from pos {i} ({rw_i.opcode}) gap={cyc}c < {req_p}c"
                    )
            if not rw_j.is_predicated:
                live_r -= rw_j.w_regs
                live_p -= rw_j.w_preds
            if rw_j.opcode.startswith("BAR"):
                break
            cyc += max(ins_j.stall, 1)

    # Pass 2: Variable-latency WR scoreboard & MIO address/source WAR tracking + cycle model
    # wr_live[b] = set of (reg, prod_pos, ready_cycle)
    wr_live: List[List[Tuple[int, int, int]]] = [[] for _ in range(6)]
    # rd_live[b] = set of (reg, prod_pos, kind)
    rd_live: List[List[Tuple[int, int, str]]] = [[] for _ in range(6)]

    cur_cycle = 0
    bank_conflicts = 0
    reuse_hits = 0
    # Faithful 3-slot Volta SM70 operand reuse cache (FIFO of cached registers populated by PRIOR `.reuse`!)
    reuse_cache: List[int] = []

    for idx, (ins, rw) in enumerate(zip(insns, rws)):
        # 1. Process waits on this instruction before reading/writing
        wait_stall = 0
        for b in range(6):
            if ins.wait_mask & (1 << b):
                for (_r, _p, ready_c) in wr_live[b]:
                    if ready_c > cur_cycle:
                        wait_stall = max(wait_stall, ready_c - cur_cycle)
                wr_live[b].clear()
                rd_live[b].clear()
        cur_cycle += wait_stall

        # 2. Check unwaited variable-latency RAW and WAW hazards on active wr_bar!
        for b in range(6):
            for (r, p_pos, _rc) in wr_live[b]:
                if r in rw.r_regs:
                    sb_errors.append(
                        f"pos {idx} ({rw.opcode}): reads R{r} while pending on unwaited B{b} from pos {p_pos}"
                    )
                if r in rw.w_regs:
                    sb_errors.append(
                        f"pos {idx} ({rw.opcode}): overwrites R{r} (WAW) while pending on unwaited B{b} from pos {p_pos}"
                    )

        # 3. Check MIO address/source WAR hazards (clobbering reg still live on rd_bar/wr_bar!)
        for b in range(6):
            for (r, p_pos, kind) in rd_live[b]:
                if r in rw.w_regs:
                    war_errors.append(
                        f"pos {idx} ({rw.opcode}): clobbers R{r} while {kind} from pos {p_pos} live on B{b}"
                    )

        # 4. Register-bank conflict accounting with genuine 3-slot SM70 operand reuse cache:
        #    a hit occurs ONLY when a PRIOR instruction cached `reg_id` via `.reuse` without overwrite!
        seen_banks: Set[int] = set()
        to_populate: List[int] = []
        for (reg_id, set_reuse_flag) in rw.src_operand_regs:
            if reg_id in reuse_cache:
                reuse_hits += 1
            else:
                bk = reg_id % 4
                if bk in seen_banks:
                    bank_conflicts += 1
                else:
                    seen_banks.add(bk)
            if set_reuse_flag and _allows_reuse_opcode(rw.opcode):
                to_populate.append(reg_id)

        # Populate reuse cache for SUBSEQUENT instructions, then invalidate clobbered/fence registers
        for reg_id in to_populate:
            if reg_id in reuse_cache:
                reuse_cache.remove(reg_id)
            reuse_cache.append(reg_id)
            if len(reuse_cache) > 3:
                reuse_cache.pop(0)
        if rw.is_fence:
            reuse_cache.clear()
        elif rw.w_regs:
            reuse_cache = [r for r in reuse_cache if r not in rw.w_regs]

        # 5. Register new variable-latency producers and MIO addr/data barriers
        is_var_prod = rw.opcode.startswith(("LDG", "LDS", "MUFU", "SHFL", "S2R", "F2I", "I2F", "F2F", "POPC"))
        if is_var_prod and rw.w_regs:
            if ins.wr_bar >= 6:
                sb_errors.append(f"pos {idx} ({rw.opcode}): variable-latency write missing wr_bar (<6)")
            else:
                if wr_live[ins.wr_bar]:
                    sb_errors.append(
                        f"pos {idx} ({rw.opcode}): wr_bar B{ins.wr_bar} collision with active barrier"
                    )
                ready_c = cur_cycle + _var_latency_cycles(rw.opcode)
                for r in rw.w_regs:
                    wr_live[ins.wr_bar].append((r, idx, ready_c))

        if rw.opcode.startswith(("LDG", "LDS")) and rw.mio_addr_regs:
            bar = ins.rd_bar if ins.rd_bar < 6 else (ins.wr_bar if ins.wr_bar < 6 else None)
            if bar is not None:
                for r in rw.mio_addr_regs:
                    rd_live[bar].append((r, idx, f"{rw.opcode}-addr"))
        elif rw.opcode.startswith(("STG", "STS")):
            prot = rw.mio_addr_regs | rw.mio_store_data_regs
            if ins.rd_bar < 6 and prot:
                for r in prot:
                    rd_live[ins.rd_bar].append((r, idx, f"{rw.opcode}-src"))

        cur_cycle += max(ins.stall, 1)

    # Bank conflicts add ~1 cycle throughput penalty on Volta RF collector
    est_cycles = float(cur_cycle + bank_conflicts)
    passed = (len(raw_errors) == 0 and len(sb_errors) == 0 and len(war_errors) == 0 and len(ctrl_errors) == 0)
    return SM70AuditResult(
        passed=passed,
        raw_errors=raw_errors,
        scoreboard_errors=sb_errors,
        mio_war_errors=war_errors,
        control_errors=ctrl_errors,
        est_cycles=est_cycles,
        register_count=(max_reg + 1) if max_reg >= 0 else 0,
        l0_icache_bytes=n * 16,
        bank_conflicts=bank_conflicts,
        reuse_hits=reuse_hits,
    )


def run_external_check_raw_sm70(
    elf_object_path: str,
    auditor_script_path: str,
    timeout_s: float = 30.0,
) -> Tuple[bool, str]:
    """
    Invoke external `check_raw_sm70.py` static auditor on an assembled SM70 object.
    Requires exit code 0 and zero reported CFG RAW / MIO-addr WAR errors.
    """
    proc = subprocess.run(
        [sys.executable, str(auditor_script_path), str(elf_object_path)],
        capture_output=True,
        text=True,
        timeout=float(timeout_s),
    )
    out = (proc.stdout + "\n" + proc.stderr).strip()
    ok = proc.returncode == 0 and "0 CFG RAW errors" in out and "0 CFG MIO-addr/src WAR errors" in out
    return ok, out


# =============================================================================
# 4. Legal SM70 Schedule Mutators (Reorder, Dual-Waitbar, .reuse, Min-Stall)
# =============================================================================

def recompute_min_legal_stalls_and_waits(insns: Sequence[SM70Instruction]) -> List[SM70Instruction]:
    """
    Recompute minimal legal Volta SM70 `stall` counts and tightest valid
    `wait_mask` placements for any topologically valid instruction ordering.
    """
    out = [ins.clone() for ins in insns]
    rws = [analyze_rw(ins) for ins in out]
    n = len(out)

    # 1. Reset wait_mask and place tightest waits right before first RAW consumer or MIO WAR writer
    for ins in out:
        ins.wait_mask = 0

    wr_pending: Dict[int, Set[int]] = {b: set() for b in range(6)}
    rd_pending: Dict[int, Set[int]] = {b: set() for b in range(6)}

    for idx, (ins, rw) in enumerate(zip(out, rws)):
        need_wait = 0
        # Wait if reading/overwriting a pending wr_bar register or clobbering a pending rd_bar register
        for b in range(6):
            if (wr_pending[b] & (rw.r_regs | rw.w_regs)) or (rd_pending[b] & rw.w_regs):
                need_wait |= (1 << b)
        # Also wait before overwriting a live wr_bar on another variable-latency producer
        is_var_prod = rw.opcode.startswith(("LDG", "LDS", "MUFU", "SHFL", "S2R", "F2I", "I2F", "F2F", "POPC"))
        if is_var_prod and rw.w_regs and ins.wr_bar < 6 and wr_pending[ins.wr_bar]:
            need_wait |= (1 << ins.wr_bar)
        # Wait all active barriers at a fence/exit
        if rw.is_fence:
            for b in range(6):
                if wr_pending[b] or rd_pending[b]:
                    need_wait |= (1 << b)

        ins.wait_mask = need_wait
        for b in range(6):
            if need_wait & (1 << b):
                wr_pending[b].clear()
                rd_pending[b].clear()

        if is_var_prod and rw.w_regs and ins.wr_bar < 6:
            wr_pending[ins.wr_bar].update(rw.w_regs)
        if rw.opcode.startswith(("LDG", "LDS")) and rw.mio_addr_regs:
            bar = ins.rd_bar if ins.rd_bar < 6 else (ins.wr_bar if ins.wr_bar < 6 else None)
            if bar is not None:
                rd_pending[bar].update(rw.mio_addr_regs)
        elif rw.opcode.startswith(("STG", "STS")) and ins.rd_bar < 6:
            rd_pending[ins.rd_bar].update(rw.mio_addr_regs | rw.mio_store_data_regs)

    # 2. Compute tightest legal fixed-latency stall counts backwards-consistent
    for ins in out:
        ins.stall = 1
        ins.yield_flag = False

    # Iteratively raise stalls only when gap to consumer < req_latency
    for _pass in range(4):
        changed = False
        for i in range(n):
            ins_i, rw_i = out[i], rws[i]
            is_var = rw_i.opcode.startswith(VARIABLE_LATENCY_PREFIXES)
            if ins_i.wr_bar != 7 or is_var or rw_i.opcode.startswith("HMMA"):
                continue
            if not rw_i.w_regs and not rw_i.w_preds:
                continue
            live_r = set(rw_i.w_regs)
            live_p = set(rw_i.w_preds)
            cyc = out[i].stall
            for j in range(i + 1, n):
                if cyc >= 12 or (not live_r and not live_p):
                    break
                rw_j = rws[j]
                deficit = 0
                for r in (live_r & rw_j.r_regs):
                    req = required_reg_latency_sm70(rw_i.opcode, rw_j.opcode, r in rw_j.mio_addr_regs)
                    if cyc < req:
                        deficit = max(deficit, req - cyc)
                for pr in (live_p & rw_j.r_preds):
                    req_p = 6 if rw_j.opcode.startswith("SEL") else 12
                    if cyc < req_p:
                        deficit = max(deficit, req_p - cyc)
                if deficit > 0:
                    # Distribute deficit backwards from j-1 down to i respecting SM70 max stall=15
                    rem = deficit
                    for add_idx in range(j - 1, i - 1, -1):
                        if rem <= 0:
                            break
                        old_st = out[add_idx].stall
                        new_st = min(15, old_st + rem)
                        gain = new_st - old_st
                        if gain > 0:
                            out[add_idx].stall = new_st
                            changed = True
                            cyc += gain
                            rem -= gain
                if not rw_j.is_predicated:
                    live_r -= rw_j.w_regs
                    live_p -= rw_j.w_preds
                if rw_j.opcode.startswith("BAR"):
                    break
                cyc += out[j].stall
        if not changed:
            break

    # Enforce Volta SM70 hardware invariant: stall >= 12 requires yield_flag=True
    for ins in out:
        if ins.stall >= 12:
            ins.yield_flag = True
    return out


class SM70ScheduleMutator:
    """DAG-respecting evolutionary mutator for Volta SM70 SASS basic blocks."""

    def __init__(self, original: Sequence[SM70Instruction]) -> None:
        self.original = [ins.clone() for ins in original]
        self.dag = build_dependency_dag(self.original)

    def _can_place_at(self, schedule: Sequence[SM70Instruction], from_idx: int, to_idx: int) -> bool:
        if from_idx == to_idx:
            return False
        moved_id = schedule[from_idx].orig_id
        if to_idx < from_idx:
            # Moving earlier: cannot jump over any predecessor of moved_id
            for k in range(to_idx, from_idx):
                if schedule[k].orig_id in self.dag.preds[moved_id]:
                    return False
        else:
            # Moving later: cannot jump over any successor of moved_id
            for k in range(from_idx + 1, to_idx + 1):
                if schedule[k].orig_id in self.dag.succs[moved_id]:
                    return False
        return True

    def mutate_reorder(self, insns: Sequence[SM70Instruction], rng: random.Random) -> List[SM70Instruction]:
        """Move one instruction to a DAG-legal slot (hiding latency) and tighten stalls/waits."""
        cand = [ins.clone() for ins in insns]
        n = len(cand)
        if n < 2:
            return cand
        indices = list(range(n))
        rng.shuffle(indices)
        for src in indices:
            legal_targets = [dst for dst in range(n) if self._can_place_at(cand, src, dst)]
            if legal_targets:
                dst = rng.choice(legal_targets)
                item = cand.pop(src)
                cand.insert(dst, item)
                return recompute_min_legal_stalls_and_waits(cand)
        return recompute_min_legal_stalls_and_waits(cand)

    def mutate_dual_waitbar(self, insns: Sequence[SM70Instruction], rng: random.Random) -> List[SM70Instruction]:
        """Re-assign independent variable-latency loads across dual waitbars (B0..B5)."""
        cand = [ins.clone() for ins in insns]
        var_indices = [
            i for i, ins in enumerate(cand)
            if ins.opcode.upper().startswith(("LDG", "LDS", "MUFU", "SHFL", "S2R", "F2I", "I2F", "F2F", "POPC"))
        ]
        if not var_indices:
            return recompute_min_legal_stalls_and_waits(cand)
        # Round-robin split across B0..B5 while avoiding wr_bar == rd_bar aliasing
        start_b = rng.randrange(0, 6)
        for k, idx in enumerate(var_indices):
            b_pick = (start_b + k) % 6
            if cand[idx].rd_bar < 6 and b_pick == cand[idx].rd_bar:
                b_pick = (b_pick + 1) % 6
            cand[idx].wr_bar = b_pick
        return recompute_min_legal_stalls_and_waits(cand)

    def mutate_reuse_flags(self, insns: Sequence[SM70Instruction], rng: random.Random) -> List[SM70Instruction]:
        """Annotate genuine legal `.reuse` flags ONLY on ALU/FP/INT/IMAD source regs reused before overwrite."""
        cand = [ins.clone() for ins in insns]
        rws = [analyze_rw(ins) for ins in cand]
        n = len(cand)
        for i in range(n):
            ins = cand[i]
            op_u = ins.opcode.upper()
            if not _allows_reuse_opcode(op_u):
                continue
            start_o = _source_operand_start_index(op_u)
            rw_i = rws[i]
            # Find registers genuinely read again within the next 3 instructions before being overwritten
            reused_soon: Set[int] = set()
            killed: Set[int] = set(rw_i.w_regs)
            for j in range(i + 1, min(n, i + 4)):
                if rws[j].is_fence:
                    break
                reused_soon.update(rws[j].r_regs - killed)
                killed.update(rws[j].w_regs)
            for o_idx in range(start_o, len(ins.operands)):
                opnd = strip_reuse(ins.operands[o_idx])
                m = re.fullmatch(r"R(\d+)", opnd)
                if not m:
                    continue
                reg_id = int(m.group(1))
                if reg_id == 255:
                    continue
                if reg_id in reused_soon and rng.random() < 0.85:
                    ins.operands[o_idx] = f"R{reg_id}.reuse"
                else:
                    ins.operands[o_idx] = f"R{reg_id}"
        return recompute_min_legal_stalls_and_waits(cand)

    def mutate(self, insns: Sequence[SM70Instruction], rng: random.Random) -> List[SM70Instruction]:
        choice = rng.random()
        if choice < 0.50:
            return self.mutate_reorder(insns, rng)
        if choice < 0.80:
            return self.mutate_dual_waitbar(insns, rng)
        return self.mutate_reuse_flags(insns, rng)


# =============================================================================
# 5. Hardened Anti-Reward-Hacking Verifier + ABBA Gate + MAP-Elites Archive
# =============================================================================

POISON_U32 = np.uint32(0xDEADBEEF)


@dataclass
class ABBAResult:
    passed: bool
    baseline_median_us: float
    candidate_median_us: float
    speedup_ratio: float
    baseline_cv: float
    candidate_cv: float
    round_speedups: List[float]
    reason: str


def run_abba_timing_gate(
    baseline_timer: Callable[[], float],
    candidate_timer: Callable[[], float],
    n_rounds: int = 4,
    min_speedup: float = 1.01,
    max_cv: float = 0.05,
) -> ABBAResult:
    """
    Thermally-balanced interleaved `A -> B -> B -> A` timing gate canceling
    monotonic clock/thermal drift across rounds.
    """
    if n_rounds < 2:
        raise ValueError("ABBA timing gate requires n_rounds >= 2.")
    a_samples: List[float] = []
    b_samples: List[float] = []
    round_speedups: List[float] = []
    detrended_noises: List[float] = []

    for _ in range(n_rounds):
        a1 = float(baseline_timer())
        b1 = float(candidate_timer())
        b2 = float(candidate_timer())
        a2 = float(baseline_timer())
        if min(a1, a2, b1, b2) <= 0.0 or not all(math.isfinite(x) for x in (a1, a2, b1, b2)):
            return ABBAResult(
                passed=False,
                baseline_median_us=0.0,
                candidate_median_us=0.0,
                speedup_ratio=0.0,
                baseline_cv=1.0,
                candidate_cv=1.0,
                round_speedups=[],
                reason="invalid_nonpositive_timing",
            )
        a_samples.extend([a1, a2])
        b_samples.extend([b1, b2])
        round_speedups.append((a1 + a2) / (b1 + b2))
        # Exact linear-drift cancellation check within ABBA:
        # Under linear thermal ramp m*t, (a2 - a1)/3 == m and (b2 - b1) == m, so difference == 0!
        b_mid = 0.5 * (b1 + b2)
        lin_residual = abs((b2 - b1) - (a2 - a1) / 3.0) / max(b_mid, 1e-12)
        detrended_noises.append(lin_residual)

    a_arr = np.asarray(a_samples, dtype=np.float64)
    b_arr = np.asarray(b_samples, dtype=np.float64)
    rs_arr = np.asarray(round_speedups, dtype=np.float64)
    a_med = float(np.median(a_arr))
    b_med = float(np.median(b_arr))
    a_cv = float(np.std(a_arr) / max(np.mean(a_arr), 1e-12))
    b_cv = float(np.std(b_arr) / max(np.mean(b_arr), 1e-12))
    paired_cv = float(np.std(rs_arr) / max(np.mean(rs_arr), 1e-12))
    max_detrended_noise = max(detrended_noises)
    speedup = float(np.median(rs_arr))
    min_round_sp = float(np.min(rs_arr))

    if paired_cv > max_cv or max_detrended_noise > max_cv:
        return ABBAResult(
            passed=False,
            baseline_median_us=a_med,
            candidate_median_us=b_med,
            speedup_ratio=speedup,
            baseline_cv=a_cv,
            candidate_cv=b_cv,
            round_speedups=round_speedups,
            reason=(
                f"timing_noise_exceeded_cv (paired_cv={paired_cv:.4f}, "
                f"detrended_noise={max_detrended_noise:.4f} > {max_cv:.4f})"
            ),
        )
    if speedup < min_speedup or min_round_sp < 1.0:
        return ABBAResult(
            passed=False,
            baseline_median_us=a_med,
            candidate_median_us=b_med,
            speedup_ratio=speedup,
            baseline_cv=a_cv,
            candidate_cv=b_cv,
            round_speedups=round_speedups,
            reason=f"insufficient_abba_speedup ({speedup:.4f}x, min_round={min_round_sp:.4f}x)",
        )
    return ABBAResult(
        passed=True,
        baseline_median_us=a_med,
        candidate_median_us=b_med,
        speedup_ratio=speedup,
        baseline_cv=a_cv,
        candidate_cv=b_cv,
        round_speedups=round_speedups,
        reason="abba_verified_faster",
    )


@dataclass
class HardenedVerificationReport:
    passed: bool
    stage_failed: Optional[str]
    reason: str
    dag_check: DAGCheckResult
    static_audit: Optional[SM70AuditResult] = None
    parity_max_abs_err: Optional[float] = None
    poison_intact_detected: bool = False
    abba_result: Optional[ABBAResult] = None


class HardenedSM70Verifier:
    """
    4-stage anti-reward-hacking verifier pipeline:
      1. DAG semantic equivalence check
      2. Volta SM70 static audit (+ optional external `check_raw_sm70.py`)
      3. Bit-exact output parity on randomized non-zero inputs with fresh
         `0xDEADBEEF`-poisoned buffers (catches no-op / memory-reuse cheats!)
      4. Thermally-balanced `ABBA` timing gate.
    """

    def __init__(
        self,
        baseline: Sequence[SM70Instruction],
        reference_executor: Callable[[Sequence[SM70Instruction], np.ndarray, np.ndarray], None],
        candidate_executor: Optional[Callable[[Sequence[SM70Instruction], np.ndarray, np.ndarray], None]] = None,
        timer_fn: Optional[Callable[[Sequence[SM70Instruction], SM70AuditResult], float]] = None,
        external_auditor_fn: Optional[Callable[[Sequence[SM70Instruction]], Tuple[bool, str]]] = None,
        n_parity_trials: int = 4,
        input_shape: Tuple[int, ...] = (64,),
        output_shape: Tuple[int, ...] = (64,),
        require_bit_exact: bool = True,
        atol: float = 0.0,
        abba_rounds: int = 4,
        min_speedup: float = 1.0,
        max_cv: float = 0.05,
        seed: int = 2026,
    ) -> None:
        self.baseline = [ins.clone() for ins in baseline]
        self.baseline_dag = build_dependency_dag(self.baseline)
        self.baseline_audit = audit_sm70_schedule(self.baseline)
        self.reference_executor = reference_executor
        self.candidate_executor = candidate_executor or reference_executor
        self.timer_fn = timer_fn or (lambda _ins, aud: aud.est_cycles)
        self.external_auditor_fn = external_auditor_fn
        self.n_parity_trials = int(n_parity_trials)
        self.input_shape = tuple(input_shape)
        self.output_shape = tuple(output_shape)
        self.require_bit_exact = bool(require_bit_exact)
        self.atol = float(atol)
        self.abba_rounds = int(abba_rounds)
        self.min_speedup = float(min_speedup)
        self.max_cv = float(max_cv)
        self._rng = np.random.default_rng(seed)

    def _fresh_poison_buffer(self, sentinel_u32: np.uint32 = POISON_U32) -> np.ndarray:
        buf_u32 = np.full(self.output_shape, sentinel_u32, dtype=np.uint32)
        return buf_u32.view(np.float32).copy()

    def verify(
        self,
        candidate: Sequence[SM70Instruction],
        require_abba_speedup: bool = True,
    ) -> HardenedVerificationReport:
        # Stage 1: Exact Dependency-DAG Semantic Equivalence
        dag_res = verify_dag_equivalence(self.baseline, candidate, dag=self.baseline_dag)
        if not dag_res.valid:
            return HardenedVerificationReport(
                passed=False,
                stage_failed="stage1_dag_equivalence",
                reason="; ".join(dag_res.errors[:4]),
                dag_check=dag_res,
            )

        # Stage 2: Static SM70 Audit (+ optional external check_raw_sm70.py)
        audit_res = audit_sm70_schedule(candidate)
        if not audit_res.passed:
            all_errs = (
                audit_res.raw_errors
                + audit_res.scoreboard_errors
                + audit_res.mio_war_errors
                + audit_res.control_errors
            )
            return HardenedVerificationReport(
                passed=False,
                stage_failed="stage2_static_sm70_audit",
                reason="; ".join(all_errs[:4]),
                dag_check=dag_res,
                static_audit=audit_res,
            )
        if self.external_auditor_fn is not None:
            ext_ok, ext_msg = self.external_auditor_fn(candidate)
            if not ext_ok:
                return HardenedVerificationReport(
                    passed=False,
                    stage_failed="stage2_external_check_raw_sm70",
                    reason=ext_msg[:300],
                    dag_check=dag_res,
                    static_audit=audit_res,
                )

        # Stage 3: Randomized Non-Zero Input Bit-Exact Parity with Fresh Poisoned Buffers
        worst_err = 0.0
        for trial in range(self.n_parity_trials):
            # Randomized strictly non-zero inputs (fresh uncached arrays every trial!)
            x = self._rng.uniform(0.25, 2.0, size=self.input_shape).astype(np.float32)
            signs = self._rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.input_shape)
            x = (x * signs).copy()

            sentinel = (
                POISON_U32
                if trial == 0
                else np.uint32(0x7FC00001 | int(self._rng.integers(1, 0x003FFFFE)))
            )
            ref_buf = self._fresh_poison_buffer(sentinel)
            cand_buf = self._fresh_poison_buffer(sentinel)
            self.reference_executor(self.baseline, x.copy(), ref_buf)
            self.candidate_executor(candidate, x.copy(), cand_buf)

            cand_u32 = cand_buf.view(np.uint32)
            ref_u32 = ref_buf.view(np.uint32)
            # Detect untouched poison sentinel (memory-reuse / no-op cheat!)
            poison_left = bool(np.any((cand_u32 == sentinel) & (ref_u32 != sentinel)))
            if poison_left:
                return HardenedVerificationReport(
                    passed=False,
                    stage_failed="stage3_poison_buffer_cheat",
                    reason=f"Trial {trial}: candidate left 0xDEADBEEF poison bytes untouched!",
                    dag_check=dag_res,
                    static_audit=audit_res,
                    poison_intact_detected=True,
                )

            if self.require_bit_exact:
                if not np.array_equal(cand_u32, ref_u32):
                    diff = float(np.max(np.abs(cand_buf.astype(np.float64) - ref_buf.astype(np.float64))))
                    return HardenedVerificationReport(
                        passed=False,
                        stage_failed="stage3_bit_parity",
                        reason=f"Trial {trial}: bit-exact mismatch (max_abs_err={diff:.3e})",
                        dag_check=dag_res,
                        static_audit=audit_res,
                        parity_max_abs_err=diff,
                    )
            else:
                if not np.all(np.isfinite(cand_buf)):
                    return HardenedVerificationReport(
                        passed=False,
                        stage_failed="stage3_bit_parity",
                        reason=f"Trial {trial}: non-finite candidate output",
                        dag_check=dag_res,
                        static_audit=audit_res,
                    )
                diff = float(np.max(np.abs(cand_buf.astype(np.float64) - ref_buf.astype(np.float64))))
                worst_err = max(worst_err, diff)
                if diff > self.atol:
                    return HardenedVerificationReport(
                        passed=False,
                        stage_failed="stage3_bit_parity",
                        reason=f"Trial {trial}: max_abs_err={diff:.3e} > atol={self.atol:.3e}",
                        dag_check=dag_res,
                        static_audit=audit_res,
                        parity_max_abs_err=diff,
                    )

        # Stage 4: Thermally-Balanced ABBA Timing Gate
        abba_res = run_abba_timing_gate(
            baseline_timer=lambda: self.timer_fn(self.baseline, self.baseline_audit),
            candidate_timer=lambda: self.timer_fn(candidate, audit_res),
            n_rounds=self.abba_rounds,
            min_speedup=self.min_speedup if require_abba_speedup else 0.0,
            max_cv=self.max_cv,
        )
        timing_invalid = (
            abba_res.candidate_median_us <= 0.0
            or abba_res.baseline_median_us <= 0.0
            or abba_res.reason.startswith(("invalid_", "timing_noise_"))
        )
        if timing_invalid or (require_abba_speedup and not abba_res.passed):
            return HardenedVerificationReport(
                passed=False,
                stage_failed="stage4_abba_timing",
                reason=abba_res.reason,
                dag_check=dag_res,
                static_audit=audit_res,
                parity_max_abs_err=worst_err,
                abba_result=abba_res,
            )

        return HardenedVerificationReport(
            passed=True,
            stage_failed=None,
            reason="all_4_stages_passed",
            dag_check=dag_res,
            static_audit=audit_res,
            parity_max_abs_err=worst_err,
            abba_result=abba_res,
        )


# =============================================================================
# 6. MAP-Elites / 3D Pareto Archive (`speed` vs `register_count` vs `L0I$ bytes`)
# =============================================================================

@dataclass
class ArchiveEntry:
    entry_id: str
    schedule: List[SM70Instruction]
    speed_score: float       # Higher is faster (e.g., 1e6 / est_cycles_or_us)
    latency_us: float        # Lower is faster
    register_count: int      # Lower is better
    l0_icache_bytes: int     # Lower is better
    generation: int = 0
    visit_count: int = 0

    def descriptor_cell(self, reg_bin_size: int = 8, icache_bin_size: int = 64) -> Tuple[int, int]:
        return (self.register_count // max(reg_bin_size, 1), self.l0_icache_bytes // max(icache_bin_size, 1))


class MAPElitesArchive:
    """
    MAP-Elites + 3D Pareto Frontier Archive stratified over
    `(register_count, l0_icache_bytes)` while maximizing `speed_score`.
    """

    def __init__(self, reg_bin_size: int = 8, icache_bin_size: int = 64) -> None:
        self.reg_bin_size = int(reg_bin_size)
        self.icache_bin_size = int(icache_bin_size)
        self.cells: Dict[Tuple[int, int], ArchiveEntry] = {}
        self.all_elites: Dict[str, ArchiveEntry] = {}
        self._seq = 0

    def _schedule_hash(self, schedule: Sequence[SM70Instruction]) -> str:
        s = "\n".join(ins.format_sass() for ins in schedule)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]

    def try_insert(
        self,
        schedule: Sequence[SM70Instruction],
        latency_us: float,
        register_count: int,
        l0_icache_bytes: int,
        generation: int = 0,
    ) -> Tuple[bool, ArchiveEntry]:
        """Insert candidate if its cell is empty or it strictly beats the cell's elite."""
        if latency_us <= 0.0 or not math.isfinite(latency_us):
            raise ValueError(f"latency_us must be positive finite, got {latency_us}")
        speed = 1e6 / float(latency_us)
        self._seq += 1
        entry = ArchiveEntry(
            entry_id=f"sm70_{self._seq:04d}_{self._schedule_hash(schedule)}",
            schedule=[ins.clone() for ins in schedule],
            speed_score=speed,
            latency_us=float(latency_us),
            register_count=int(register_count),
            l0_icache_bytes=int(l0_icache_bytes),
            generation=int(generation),
        )
        cell = entry.descriptor_cell(self.reg_bin_size, self.icache_bin_size)
        prev = self.cells.get(cell)
        if prev is None or entry.speed_score > prev.speed_score:
            self.cells[cell] = entry
            self.all_elites[entry.entry_id] = entry
            return True, entry
        return False, prev

    def pareto_frontier(self) -> List[ArchiveEntry]:
        """
        Compute the exact 3D Pareto frontier:
          maximize `speed_score`, minimize `register_count`, minimize `l0_icache_bytes`.
        """
        items = list(self.cells.values())
        frontier: List[ArchiveEntry] = []
        for a in items:
            dominated = False
            for b in items:
                if a.entry_id == b.entry_id:
                    continue
                better_or_eq = (
                    b.speed_score >= a.speed_score
                    and b.register_count <= a.register_count
                    and b.l0_icache_bytes <= a.l0_icache_bytes
                )
                strictly_better = (
                    b.speed_score > a.speed_score
                    or b.register_count < a.register_count
                    or b.l0_icache_bytes < a.l0_icache_bytes
                )
                if better_or_eq and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(a)
        return sorted(frontier, key=lambda e: (-e.speed_score, e.register_count, e.l0_icache_bytes))

    def best(self) -> Optional[ArchiveEntry]:
        if not self.cells:
            return None
        return max(self.cells.values(), key=lambda e: e.speed_score)

    def select_parent(self, rng: random.Random, explore_c: float = 0.5) -> ArchiveEntry:
        """ShinkaEvolve-style UCB/novelty parent selection across archive cells."""
        if not self.cells:
            raise RuntimeError("Cannot select parent from empty MAPElitesArchive.")
        entries = list(self.cells.values())
        total_visits = sum(e.visit_count for e in entries) + 1
        max_sp = max(e.speed_score for e in entries)
        best_e = entries[0]
        best_ucb = -1e18
        for e in entries:
            norm_sp = e.speed_score / max(max_sp, 1e-12)
            bonus = explore_c * math.sqrt(math.log(total_visits + 1.0) / (e.visit_count + 1.0))
            jitter = rng.random() * 1e-4
            score = norm_sp + bonus + jitter
            if score > best_ucb:
                best_ucb = score
                best_e = e
        best_e.visit_count += 1
        return best_e


def evolve_sm70_schedule(
    baseline: Sequence[SM70Instruction],
    verifier: HardenedSM70Verifier,
    generations: int = 20,
    seed: int = 42,
) -> Tuple[MAPElitesArchive, Dict[str, Any]]:
    """Run bounded offline evolutionary optimization over legal SM70 SASS schedules."""
    rng = random.Random(seed)
    mutator = SM70ScheduleMutator(baseline)
    archive = MAPElitesArchive()

    base_audit = audit_sm70_schedule(baseline)
    base_lat = verifier.timer_fn(baseline, base_audit)
    archive.try_insert(
        baseline,
        latency_us=base_lat,
        register_count=base_audit.register_count,
        l0_icache_bytes=base_audit.l0_icache_bytes,
        generation=0,
    )

    accepted = 0
    rejected = 0
    for gen in range(1, generations + 1):
        parent = archive.select_parent(rng)
        cand = mutator.mutate(parent.schedule, rng)
        rep = verifier.verify(cand, require_abba_speedup=False)
        if rep.passed and rep.static_audit is not None and rep.abba_result is not None:
            inserted, _ = archive.try_insert(
                cand,
                latency_us=rep.abba_result.candidate_median_us,
                register_count=rep.static_audit.register_count,
                l0_icache_bytes=rep.static_audit.l0_icache_bytes,
                generation=gen,
            )
            if inserted:
                accepted += 1
        else:
            rejected += 1

    best_e = archive.best()
    return archive, {
        "generations": generations,
        "accepted_elites": accepted,
        "rejected": rejected,
        "baseline_latency_us": base_lat,
        "best_latency_us": best_e.latency_us if best_e else base_lat,
        "speedup_ratio": (base_lat / best_e.latency_us) if (best_e and best_e.latency_us > 0) else 1.0,
        "pareto_size": len(archive.pareto_frontier()),
    }
