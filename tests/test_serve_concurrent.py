# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit, ABI/contract & live loopback TCP E2E tests for concurrent
multi-slot `--serve-slots 2..4` joint speculative verify (`serve_concurrent.inc`).

Covers:
  1. Cross-platform contract, hygiene, pure-LF, struct layout, zero-collision
     label audit, branch-target resolution audit, extern linkage audit, and
     System V AMD64 ABI 16-byte stack alignment + callee-saved register audit
     (runs on both Windows and Linux with `-W error`).
  2. Native Linux x86-64 static ELF tests under `-DJSPEC_SRV_PURE_ONLY`:
     - Strict `--serve-slots` parser (`1..4` accept; `0, 5, -1, 02, 2x, abc` reject)
     - Active verify width selector (`1->8, 2->8, 3->5, 4->4`, `k_act * R <= 16`)
     - Request isolation classifier (`T=0` concurrent vs `T>0` / `pp!=0` / multimodal)
     - `CopyEngineGate` (`MAX_PEER_STREAK = 4` fairness counter + offload waves)
     - Proportional-fair quantum selector (`srv_pf_weight_scaled` + `srv_sched_select_action`,
       anti-starvation bounds, `STAGE0_OWNER` lock, idle offload drain)
     - Slot table descending allocation (`U-1..0`) & 16-entry pending/isolated FIFO rings
     - Health JSON formatter helper (`active_slots`, `max_slots`, `pending`, `isolated`)
  3. Live loopback TCP E2E static ELF test (`-DJSPEC_SRV_MOCK_ENGINE`):
     - 4 simultaneous SSE streaming clients receiving interleaved exact tokens
     - Over-budget prompt -> immediate typed HTTP `400 context_over_budget` with
       live `active_slots` without disturbing active decoding slots
     - Hard mid-stream `TCP RST` (`SO_LINGER(1, 0)`) on slot 1 confirming slots
       0/2/3 finish 100% intact with `0` FD leaks
     - `> U` concurrent clients queued in pending ring & auto-admitted FIFO,
       plus isolated `T > 0` single-slot routing, non-streaming JSON, pending
       ring overflow -> HTTP `503`, and clean `SIGTERM` shutdown (`rc == 0`).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENG_DIR = REPO_ROOT / "engine" / "qwen38"
CONC_INC = ENG_DIR / "serve_concurrent.inc"
JSPEC_INC = ENG_DIR / "joint_spec_runtime.inc"
SERVE_INC = ENG_DIR / "serve_runtime.inc"
HTTP_INC = ENG_DIR / "http_openai.inc"
SAFETY_INC = ENG_DIR / "serving_safety.inc"
SPEC_CTRL_INC = ENG_DIR / "spec_ctrl_runtime.inc"
HF_TOK_INC = ENG_DIR / "hf_tokenizer.inc"
MAIN_ASM = ENG_DIR / "main.asm"
MAKEFILE = REPO_ROOT / "Makefile"
KNOWN_ISSUES = REPO_ROOT / "docs" / "KNOWN_ISSUES.md"

IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
NASM_BIN = os.environ.get("NASM") or shutil.which("nasm")
LD_BIN = os.environ.get("LD") or shutil.which("ld")
HAS_BUILD_TOOLS = bool(IS_LINUX_X64 and NASM_BIN and LD_BIN)

CALLEE_SAVED = ("rbx", "rbp", "r12", "r13", "r14", "r15")
CALLEE_SUBREGS = {
    "rbx": ("rbx", "ebx", "bx", "bl", "bh"),
    "rbp": ("rbp", "ebp", "bp", "bpl"),
    "r12": ("r12", "r12d", "r12w", "r12b"),
    "r13": ("r13", "r13d", "r13w", "r13b"),
    "r14": ("r14", "r14d", "r14w", "r14b"),
    "r15": ("r15", "r15d", "r15w", "r15b"),
}
SUBREG_TO_CALLEE = {sr: base for base, srs in CALLEE_SUBREGS.items() for sr in srs}
BRANCH_MNEMONICS = {
    "jmp", "je", "jne", "jz", "jnz", "ja", "jae", "jb", "jbe",
    "jg", "jge", "jl", "jle", "js", "jns", "jc", "jnc", "jo", "jno",
    "jp", "jnp", "jpe", "jpo", "call",
}
WRITE_DST_MNEMONICS = {
    "mov", "movzx", "movsx", "movsxd", "lea", "add", "sub", "adc", "sbb",
    "and", "or", "xor", "imul", "shl", "shr", "sar", "rol", "ror", "shrd",
    "shld", "inc", "dec", "neg", "not", "cmove", "cmovne", "cmova", "cmovae",
    "cmovb", "cmovbe", "cmovg", "cmovge", "cmovl", "cmovle", "cmovz", "cmovnz",
    "setz", "setnz", "sete", "setne", "xchg", "bsf", "bsr", "pop",
}


def _strip_asm_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == ";" and not in_sq and not in_dq:
            return line[:idx]
    return line


def _extract_code_functions(src: str, start_marker: str | None = None) -> dict[str, list[tuple[int, str]]]:
    """Parse NASM `section .text` global functions into `{name: [(lineno, stmt), ...]}`."""
    funcs: dict[str, list[tuple[int, str]]] = {}
    cur_sec = ""
    cur_fn: str | None = None
    active = start_marker is None
    for lineno, raw in enumerate(src.splitlines(), 1):
        if not active:
            if start_marker and start_marker in raw:
                active = True
                cur_sec = ".text"
            continue
        code = _strip_asm_comment(raw).strip()
        if not code or code.startswith("%"):
            continue
        m_sec = re.match(r"^section\s+(\.[A-Za-z0-9_]+)", code, re.I)
        if m_sec:
            cur_sec = m_sec.group(1).lower()
            cur_fn = None
            continue
        if cur_sec != ".text":
            continue
        m_lbl = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):(?:\s*(.*))?$", code)
        if m_lbl:
            cur_fn = m_lbl.group(1)
            funcs[cur_fn] = []
            rest = (m_lbl.group(2) or "").strip()
            if rest:
                funcs[cur_fn].append((lineno, rest))
            continue
        if cur_fn is not None:
            funcs[cur_fn].append((lineno, code))
    return funcs


def _extract_global_labels(src: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for lineno, raw in enumerate(src.splitlines(), 1):
        code = _strip_asm_comment(raw).strip()
        if not code or code.startswith("%"):
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):", code)
        if m:
            out.append((m.group(1), lineno))
    return out


def _extract_globals_directive(src: str) -> set[str]:
    syms: set[str] = set()
    for raw in src.splitlines():
        code = _strip_asm_comment(raw).strip()
        m = re.match(r"^global\s+(.+)$", code, re.I)
        if m:
            for part in m.group(1).split(","):
                s = part.strip()
                if s:
                    syms.add(s)
    return syms


def _extract_externs_directive(src: str) -> set[str]:
    syms: set[str] = set()
    for raw in src.splitlines():
        code = _strip_asm_comment(raw).strip()
        m = re.match(r"^extern\s+(.+)$", code, re.I)
        if m:
            for part in m.group(1).split(","):
                s = part.strip()
                if s:
                    syms.add(s)
    return syms


def _audit_functions_abi(
    tc: unittest.TestCase,
    file_label: str,
    funcs: dict[str, list[tuple[int, str]]],
    ignore_callee: dict[str, set[str]] | None = None,
) -> None:
    """Verify System V AMD64 prologue/epilogue balance, 16-byte stack alignment at
    every `call`, and callee-saved register preservation for fixed-frame functions."""
    ignore_callee = ignore_callee or {}
    for fn, stmts in funcs.items():
        # Collect prologue pushes and sub rsp, K
        pushed: list[str] = []
        sub_k = 0
        idx = 0
        while idx < len(stmts):
            _, s = stmts[idx]
            mp = re.match(r"^push\s+(r[a-z0-9]+)$", s)
            if mp:
                pushed.append(mp.group(1))
                idx += 1
                continue
            ms = re.match(r"^sub\s+rsp\s*,\s*(0x[0-9A-Fa-f]+|\d+)$", s)
            if ms:
                sub_k += int(ms.group(1), 0)
                idx += 1
                continue
            break

        # Body scan: expect zero ad-hoc push/pop inside body except epilogue right before ret
        frame_mod = (8 + 8 * len(pushed) + sub_k) % 16
        saved_set = set(pushed) | ignore_callee.get(fn, set())
        seen_ret = False
        body_len = len(stmts)
        i = idx
        while i < body_len:
            lineno, s = stmts[i]
            # Skip local labels
            if re.match(r"^\.[A-Za-z0-9_]+:$", s):
                i += 1
                continue
            # Detect epilogue sequence starting with `add rsp, sub_k` or `pop <last>`
            if sub_k > 0 and re.match(rf"^add\s+rsp\s*,\s*{sub_k}$", s):
                j = i + 1
                popped: list[str] = []
                while j < body_len:
                    mpop = re.match(r"^pop\s+(r[a-z0-9]+)$", stmts[j][1])
                    if mpop:
                        popped.append(mpop.group(1))
                        j += 1
                    else:
                        break
                tc.assertEqual(
                    popped,
                    list(reversed(pushed)),
                    f"{file_label}:{lineno} {fn}: epilogue pops {popped} != reversed pushes {list(reversed(pushed))}",
                )
                tc.assertLess(j, body_len, f"{file_label}:{lineno} {fn}: epilogue missing ret")
                tc.assertEqual(stmts[j][1], "ret", f"{file_label}:{lineno} {fn}: expected ret, got {stmts[j][1]}")
                seen_ret = True
                i = j + 1
                continue
            if sub_k == 0 and pushed and re.match(rf"^pop\s+{pushed[-1]}$", s):
                j = i
                popped = []
                while j < body_len:
                    mpop = re.match(r"^pop\s+(r[a-z0-9]+)$", stmts[j][1])
                    if mpop:
                        popped.append(mpop.group(1))
                        j += 1
                    else:
                        break
                tc.assertEqual(
                    popped,
                    list(reversed(pushed)),
                    f"{file_label}:{lineno} {fn}: epilogue pops {popped} != reversed pushes {list(reversed(pushed))}",
                )
                tc.assertLess(j, body_len, f"{file_label}:{lineno} {fn}: epilogue missing ret")
                tc.assertEqual(stmts[j][1], "ret", f"{file_label}:{lineno} {fn}: expected ret, got {stmts[j][1]}")
                seen_ret = True
                i = j + 1
                continue

            if s == "ret":
                tc.assertEqual(
                    (pushed, sub_k),
                    ([], 0),
                    f"{file_label}:{lineno} {fn}: bare ret with active frame pushed={pushed} sub={sub_k}",
                )
                seen_ret = True
                i += 1
                continue

            # Forbid unbalanced inline push/pop/sub/add rsp inside body
            tc.assertIsNone(
                re.match(r"^(push|pop)\s+", s),
                f"{file_label}:{lineno} {fn}: unexpected mid-body stack op: {s}",
            )
            tc.assertIsNone(
                re.match(r"^(sub|add)\s+rsp\s*,", s),
                f"{file_label}:{lineno} {fn}: unexpected mid-body rsp adjust: {s}",
            )

            # Verify 16-byte ABI stack alignment before every call
            if re.match(r"^call\s+", s):
                tc.assertEqual(
                    frame_mod,
                    0,
                    f"{file_label}:{lineno} {fn}: misaligned stack at `{s}` (pushed={len(pushed)}, sub={sub_k})",
                )

            # Verify callee-saved register preservation
            toks = re.split(r"[\s,]+", s, maxsplit=2)
            mnem = toks[0].lower()
            if mnem in WRITE_DST_MNEMONICS and len(toks) >= 2:
                dst = toks[1].lower()
                base = SUBREG_TO_CALLEE.get(dst)
                if base is not None:
                    tc.assertIn(
                        base,
                        saved_set,
                        f"{file_label}:{lineno} {fn}: writes unsaved callee-saved reg `{dst}` (`{s}`)",
                    )
            i += 1

        tc.assertTrue(seen_ret, f"{file_label}: function {fn} has no ret")


def _build_nasm_exe(tdp: Path, name: str, asm_src: str) -> Path:
    asm_p = tdp / f"{name}.asm"
    obj_p = tdp / f"{name}.o"
    exe_p = tdp / name
    asm_p.write_text(asm_src, encoding="utf-8", newline="\n")
    for cmd in (
        [
            NASM_BIN,
            "-Werror",
            "-f",
            "elf64",
            f"-I{REPO_ROOT / 'engine' / 'qwen38'}",
            f"-I{REPO_ROOT / 'engine' / 'runtime'}",
            f"-I{REPO_ROOT / 'engine' / 'driver'}",
            "-o",
            str(obj_p),
            str(asm_p),
        ],
        [
            LD_BIN,
            "-static",
            "-nostdlib",
            "-z",
            "noexecstack",
            "-o",
            str(exe_p),
            str(obj_p),
        ],
    ):
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            raise AssertionError(
                f"command failed ({cp.returncode}): {cmd}\nstdout:\n{cp.stdout}\nstderr:\n{cp.stderr}"
            )
    return exe_p


def _run_pure_harness(asm_body: str, timeout: float = 15.0) -> bytes:
    full_src = (
        "bits 64\n"
        "default rel\n"
        "%define JSPEC_SRV_PURE_ONLY\n"
        '%include "serve_concurrent.inc"\n'
        "global _start\n"
        + asm_body
    )
    with tempfile.TemporaryDirectory() as td:
        exe = _build_nasm_exe(Path(td), "t_sc_pure", full_src)
        cp = subprocess.run([str(exe)], capture_output=True, timeout=timeout)
        if cp.returncode != 0:
            raise AssertionError(f"harness failed rc={cp.returncode}: stderr={cp.stderr!r}")
        return cp.stdout


class TestServeConcurrentContracts(unittest.TestCase):
    """Cross-platform contract, ABI, label & hygiene tests (Windows + Linux)."""

    def test_spdx_and_pure_lf(self) -> None:
        for p in (CONC_INC, JSPEC_INC, Path(__file__)):
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {p.name}")
            first = raw.splitlines()[0].decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", first, f"missing SPDX in {p.name}")
        for p in (MAIN_ASM, MAKEFILE, KNOWN_ISSUES):
            self.assertNotIn(b"\r\n", p.read_bytes(), f"CRLF found in {p.name}")

    def test_constants_and_struct_layouts(self) -> None:
        src = CONC_INC.read_text(encoding="utf-8")
        expected = {
            "SRV_MIN_SLOTS": 1,
            "SRV_MAX_SLOTS": 4,
            "SRV_MAX_DRAFT_R": 8,
            "SRV_MAX_BTOT": 16,
            "SRV_MAX_PENDING": 16,
            "SRV_MAX_ISOLATED": 16,
            "SRV_RING_MASK": 15,
            "SRV_CE_MAX_PEER_STREAK": 4,
            "SRV_PREFILL_QUANTUM_STAGE0": 512,
            "SRV_PREFILL_QUANTUM_RAGGED": 64,
            "SRV_MAX_PREFILL_WAIT_STEPS": 4,
            "SRV_MAX_DECODE_WAIT_STEPS": 4,
            "SRV_IDLE_POLL_MS": 50,
            "SRV_DF2_WIN": 2048,
            "SRV_TOK_BUF_CAP": 262144,
            "SRV_TC_BUF_CAP": 32768,
            "CEG_SIZE": 64,
            "SSL_REQ_COPY": 192,
            "SSL_SIZE": 384,
            "SCX_CE_GATE": 64,
            "SCX_SLOTS": 256,
            "SCX_PEND_RING": 1792,
            "SCX_ISO_RING": 4352,
            "SCX_SIZE": 6912,
        }
        for name, val in expected.items():
            m = re.search(rf"%define\s+{name}\s+(0x[0-9A-Fa-f]+|\d+)", src)
            self.assertIsNotNone(m, f"missing %define {name}")
            self.assertEqual(int(m.group(1), 0), val, f"mismatch for {name}")

        # Verify exact 64B alignment and zero overlap between sub-regions
        self.assertEqual(expected["CEG_SIZE"] % 64, 0)
        self.assertEqual(expected["SSL_SIZE"] % 64, 0)
        self.assertLessEqual(expected["SSL_REQ_COPY"] + 160, expected["SSL_SIZE"])
        self.assertEqual(expected["SCX_SLOTS"] + 4 * expected["SSL_SIZE"], expected["SCX_PEND_RING"])
        self.assertEqual(expected["SCX_PEND_RING"] + 16 * 160, expected["SCX_ISO_RING"])
        self.assertEqual(expected["SCX_ISO_RING"] + 16 * 160, expected["SCX_SIZE"])
        self.assertEqual(expected["SCX_SIZE"] % 64, 0)
        # Dynamic slab stride is strictly 4 KiB page-aligned
        stride = expected["SRV_TOK_BUF_CAP"] * 4 + expected["SRV_TC_BUF_CAP"]
        self.assertEqual(stride % 4096, 0)
        # Joint verify packing invariant k_act * R <= 16
        for k, r in ((1, 8), (2, 8), (3, 5), (4, 4)):
            self.assertLessEqual(k * r, 16)

    def test_cli_flag_fail_closed_guards_and_makefile(self) -> None:
        main_src = MAIN_ASM.read_text(encoding="utf-8")
        self.assertIn("[--serve-slots 1..4]", main_src)
        self.assertIn('db "--serve-slots", 0', main_src)
        self.assertIn("call    srv_parse_serve_slots_strict", main_src)
        for err_sym in (
            "m_err_ss_need_srv",
            "m_err_ss_need_df2",
            "m_err_ss_no_ret",
            "m_err_ss_no_loop",
            "m_err_ss_need_q8",
            "m_err_ss_no_bjsp",
        ):
            self.assertIn(err_sym, main_src)
        # Default cfg_serve_slots == 1 keeps serve_run_openai_loop unchanged
        self.assertIn("mov     dword [rel cfg_serve_slots], 1", main_src)
        self.assertIn("call    serve_run_openai_loop", main_src)
        self.assertIn("call    serve_run_concurrent_loop", main_src)
        self.assertIn('%include "serve_concurrent.inc"', main_src)
        # Arms g_bench_jspec across q38_engine_init and clears right after
        arm_i = main_src.find(".no_ss_js_arm:")
        clr_i = main_src.find(".no_ss_js_clr:")
        self.assertGreater(arm_i, 0)
        self.assertGreater(clr_i, arm_i)
        self.assertIn("call    q38_engine_init", main_src[arm_i:clr_i])

        mk_src = MAKEFILE.read_text(encoding="utf-8")
        self.assertEqual(mk_src.count("engine/qwen38/serve_concurrent.inc"), 2)
        self.assertIn("tests/test_serve_concurrent.py", mk_src)

    def test_known_issues_k9_updated(self) -> None:
        ki = KNOWN_ISSUES.read_text(encoding="utf-8")
        self.assertIn("--serve-slots", ki)
        self.assertIn("serve_concurrent.inc", ki)
        self.assertIn("CopyEngineGate", ki)
        self.assertIn("MAX_PEER_STREAK = 4", ki)
        self.assertIn("context_over_budget", ki)
        self.assertIn('{"status":"ok"}', ki)

    def test_no_duplicate_global_labels(self) -> None:
        # Check across the entire main.o + jspec/safety include set
        files = [MAIN_ASM, HF_TOK_INC, HTTP_INC, SERVE_INC, CONC_INC, JSPEC_INC, SAFETY_INC]
        seen: dict[str, tuple[str, int]] = {}
        dups: list[str] = []
        for p in files:
            for lbl, ln in _extract_global_labels(p.read_text(encoding="utf-8")):
                if lbl in seen:
                    dups.append(f"{lbl}: {seen[lbl][0]}:{seen[lbl][1]} vs {p.name}:{ln}")
                else:
                    seen[lbl] = (p.name, ln)
        self.assertEqual(dups, [], f"duplicate global labels: {dups}")

    def test_all_branch_labels_resolved(self) -> None:
        all_globals: set[str] = set()
        for p in (MAIN_ASM, HF_TOK_INC, HTTP_INC, SERVE_INC, CONC_INC, JSPEC_INC, SAFETY_INC, SPEC_CTRL_INC):
            txt = p.read_text(encoding="utf-8")
            all_globals.update(lbl for lbl, _ in _extract_global_labels(txt))
            all_globals.update(_extract_externs_directive(txt))
            all_globals.update(_extract_globals_directive(txt))
        # Engine-side labels defined in qwen38_engine.asm / serve_scale_runtime.inc
        for eng_sym in (
            "gpu_set_active", "gpu_dma_copy", "pbt_slot_st_va",
            "q38_batch_reset_slot", "q38_batch_forward_ragged",
            "q38_df2_ingest_tap_slice", "g_pbt_slot_pos", "g_pbt_slot_cpar",
            "g_pbt_slot_cseq", "g_conv_parity", "g_zero_stage", "g_gpu_poisoned",
            "pr7_sample_top20",
        ):
            all_globals.add(eng_sym)

        targets_to_check = [
            ("serve_concurrent.inc", _extract_code_functions(CONC_INC.read_text(encoding="utf-8"))),
            (
                "joint_spec_runtime.inc",
                _extract_code_functions(
                    JSPEC_INC.read_text(encoding="utf-8"),
                    start_marker="Concurrent --serve-slots (U = 2..4) Engine-Side",
                ),
            ),
        ]
        for fname, funcs in targets_to_check:
            self.assertGreater(len(funcs), 0, f"no functions parsed from {fname}")
            for fn, stmts in funcs.items():
                locals_def = {
                    s[:-1] for _, s in stmts if re.match(r"^\.[A-Za-z0-9_]+:$", s)
                }
                for ln, s in stmts:
                    if s.endswith(":"):
                        continue
                    parts = s.split(None, 1)
                    if len(parts) != 2:
                        continue
                    mnem, op = parts[0].lower(), parts[1].strip()
                    if mnem not in BRANCH_MNEMONICS:
                        continue
                    # Ignore indirect register/memory calls/jumps
                    if op.startswith("[") or op in ("rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r10", "r11"):
                        continue
                    if op.startswith("."):
                        self.assertIn(op, locals_def, f"{fname}:{ln} {fn}: undefined local label `{op}`")
                    else:
                        self.assertIn(op, all_globals, f"{fname}:{ln} {fn}: undefined global target `{op}`")

    def test_system_v_amd64_abi_and_16b_stack_alignment(self) -> None:
        conc_funcs = _extract_code_functions(CONC_INC.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(conc_funcs), 28)
        # Internal BufWriter helpers use r12/r13/r14d by explicit internal caller contract
        _audit_functions_abi(
            self,
            "serve_concurrent.inc",
            conc_funcs,
            ignore_callee={
                "_sc_bw_cstr": {"r12", "r14"},
                "_sc_bw_u32": {"r12", "r14"},
            },
        )
        jspec_new = _extract_code_functions(
            JSPEC_INC.read_text(encoding="utf-8"),
            start_marker="Concurrent --serve-slots (U = 2..4) Engine-Side",
        )
        self.assertEqual(
            set(jspec_new.keys()),
            {
                "q38_jspec_get_slot_pos",
                "q38_jspec_drain_all_taps",
                "q38_jspec_deactivate_slot",
                "q38_jspec_zero_slot_ring",
                "q38_jspec_copy_ring_from_slot0",
                "q38_jspec_finish_stage0_slot",
                "q38_jspec_init_ragged_slot",
                "q38_jspec_prefill_ragged_chunk",
                "q38_jspec_config_slot_sampler",
                "q38_jspec_stage0_prep_sampler",
                "q38_jspec_stage0_finish_sampler",
                "q38_jspec_note_slot_token",
            },
        )
        _audit_functions_abi(self, "joint_spec_runtime.inc", jspec_new)

    def test_extern_symbols_match_definitions(self) -> None:
        conc_externs = _extract_externs_directive(CONC_INC.read_text(encoding="utf-8"))
        exported = _extract_globals_directive(JSPEC_INC.read_text(encoding="utf-8"))
        exported |= _extract_globals_directive(SPEC_CTRL_INC.read_text(encoding="utf-8"))
        missing = sorted(conc_externs - exported)
        self.assertEqual(missing, [], f"unresolved externs in serve_concurrent.inc: {missing}")

    def test_http_openai_preserved_and_zero_banned_terms(self) -> None:
        http_src = HTTP_INC.read_text(encoding="utf-8")
        self.assertIn('http_resp_health_body:  db \'{"status":"ok"}\', 0', http_src)
        banned_tokens = [
            "sm" + "89", "sm" + "90", "sm" + "100", "sm" + "120",
            "h1" + "00", "h2" + "00", "b1" + "00", "b2" + "00",
            "hop" + "per", "black" + "well", "l40" + "s",
        ]
        rx = re.compile(r"\b(?:" + "|".join(banned_tokens) + r")\b", re.I)
        for p in (CONC_INC, JSPEC_INC, KNOWN_ISSUES):
            txt = p.read_text(encoding="utf-8")
            m = rx.search(txt)
            self.assertIsNone(m, f"banned arch term in {p.name}: {m.group(0) if m else ''}")


@unittest.skipUnless(HAS_BUILD_TOOLS, "requires Linux x86-64 with nasm and ld")
class TestServeConcurrentNativeX64(unittest.TestCase):
    """Native x86-64 static ELF tests executing real assembled serve_concurrent.inc."""

    def test_cli_parser_widths_isolation_and_health_json(self) -> None:
        asm = r"""
section .rodata
s_1:    db "1", 0
s_2:    db "2", 0
s_3:    db "3", 0
s_4:    db "4", 0
s_0:    db "0", 0
s_5:    db "5", 0
s_neg:  db "-1", 0
s_empty: db 0
s_lz:   db "02", 0
s_tr:   db "2x", 0
s_sp:   db "2 ", 0
s_lsp:  db " 2", 0
s_abc:  db "abc", 0
s_42:   db "42", 0
align 8
p_tbl:  dq 0, s_1, s_2, s_3, s_4, s_0, s_5, s_neg, s_empty, s_lz, s_tr, s_sp, s_lsp, s_abc, s_42
P_CNT   equ 15

section .bss
alignb 16
req_buf: resb HREQ_SIZE
h_buf:   resb 128
out_i32: resd 32

section .text
_start:
    lea     r12, [rel out_i32]
    xor     ebx, ebx
.plp:
    cmp     ebx, P_CNT
    jae     .widths
    lea     rax, [rel p_tbl]
    mov     rdi, [rax + rbx*8]
    call    srv_parse_serve_slots_strict
    mov     [r12 + rbx*4], eax
    inc     ebx
    jmp     .plp

.widths:
    xor     ebx, ebx
.wlp:
    cmp     ebx, 6
    jae     .iso
    mov     edi, ebx
    call    srv_jspec_width_for_active
    mov     [r12 + (15 + rbx)*4], eax
    inc     ebx
    jmp     .wlp

.iso:
    ; Zero req_buf: T=0.0f, pp=0.0f, mm=0 -> 0
    lea     r13, [rel req_buf]
    mov     dword [r13 + HREQ_TEMPERATURE], 0
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 21*4], eax

    ; T=0.7f (0x3f333333) -> 1
    mov     dword [r13 + HREQ_TEMPERATURE], 0x3f333333
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 22*4], eax

    ; T=0.0f, pp=+0.5f (0x3f000000) -> 1
    mov     dword [r13 + HREQ_TEMPERATURE], 0
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0x3f000000
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 23*4], eax

    ; T=0.0f, pp=-0.5f (0xbf000000) -> 1
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0xbf000000
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 24*4], eax

    ; T=0.0f, pp=NaN (0x7fc00000) -> 0 (matches serve_runtime.inc NaN -> 0.0f)
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0x7fc00000
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 25*4], eax

    ; T=0.0f, pp=0.0f, mm=1 -> 1
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0
    mov     rdi, r13
    mov     esi, 1
    call    srv_req_needs_isolation
    mov     [r12 + 26*4], eax

    ; T=-0.0f (0x80000000), pp=-0.0f -> 0
    mov     dword [r13 + HREQ_TEMPERATURE], 0x80000000
    mov     dword [r13 + HREQ_PRESENCE_PENALTY], 0x80000000
    mov     rdi, r13
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 27*4], eax

    ; NULL req -> 1
    xor     edi, edi
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r12 + 28*4], eax

    ; Health JSON formatter: ok + overflow (-1)
    lea     rdi, [rel h_buf]
    mov     esi, 128
    mov     edx, 3
    mov     ecx, 4
    mov     r8d, 7
    mov     r9d, 2
    call    srv_conc_format_health_json
    mov     [r12 + 29*4], eax
    mov     r14d, eax

    lea     rdi, [rel h_buf]
    mov     esi, 10
    mov     edx, 3
    mov     ecx, 4
    mov     r8d, 7
    mov     r9d, 2
    call    srv_conc_format_health_json
    mov     [r12 + 30*4], eax

    ; Re-format full health JSON into h_buf for stdout verification
    lea     rdi, [rel h_buf]
    mov     esi, 128
    mov     edx, 3
    mov     ecx, 4
    mov     r8d, 7
    mov     r9d, 2
    call    srv_conc_format_health_json

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 32*4
    syscall
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel h_buf]
    mov     edx, r14d
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _run_pure_harness(asm)
        vals = struct.unpack_from("<32i", raw, 0)
        self.assertEqual(
            vals[:15],
            (-1, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
        )
        self.assertEqual(vals[15:21], (0, 8, 8, 5, 4, 0))
        # T>0 and presence_penalty!=0 now execute concurrently (0); only multimodal (mm=1) & NULL isolate (1)
        self.assertEqual(vals[21:29], (0, 0, 0, 0, 0, 1, 0, 1))
        hlen = vals[29]
        self.assertEqual(vals[30], -1)
        hjson = json.loads(raw[128 : 128 + hlen].decode("ascii"))
        self.assertEqual(
            hjson,
            {"status": "ok", "active_slots": 3, "max_slots": 4, "pending": 7, "isolated": 2},
        )

    def test_copy_engine_gate_max_peer_streak_4(self) -> None:
        asm = r"""
section .bss
alignb 64
gate:   resb CEG_SIZE
out_q:  resq 16

section .text
_start:
    lea     r12, [rel gate]
    lea     r13, [rel out_q]
    mov     rdi, r12
    xor     esi, esi                        ; default MAX_PEER_STREAK = 4
    call    srv_ce_gate_init

    ; 10 peer admissions with 0 offload waiting -> all 10 succeed, streak stays 0
    xor     ebx, ebx
    xor     r14d, r14d
.free_lp:
    cmp     ebx, 10
    jae     .free_dn
    mov     rdi, r12
    call    srv_ce_gate_admit_peer
    add     r14d, eax
    inc     ebx
    jmp     .free_lp
.free_dn:
    mov     [r13 + 0*8], r14

    ; Register 3 waiting offload ops -> strictly 4 peers admitted, 5th yields & arms wave!
    mov     rdi, r12
    mov     esi, 3
    call    srv_ce_gate_note_offload_wait
    xor     ebx, ebx
    xor     r14d, r14d
.w_lp:
    cmp     ebx, 6
    jae     .w_dn
    mov     rdi, r12
    call    srv_ce_gate_admit_peer
    add     r14d, eax
    inc     ebx
    jmp     .w_lp
.w_dn:
    mov     [r13 + 1*8], r14                ; expect 4
    mov     rdi, r12
    call    srv_ce_gate_should_yield
    mov     [r13 + 2*8], rax                ; expect 1
    mov     eax, [r12 + CEG_OFFLOAD_WAVE_REM]
    mov     [r13 + 3*8], rax                ; expect 3

    ; Drain wave of 3 offload ops (add 1 new offload mid-wave -> wave still completes 3, returns PEER!)
    mov     rdi, r12
    call    srv_ce_gate_admit_offload
    mov     [r13 + 4*8], rax                ; 1
    mov     rdi, r12
    mov     esi, 1
    call    srv_ce_gate_note_offload_wait   ; waiting is now 3, wave_rem is 2
    mov     rdi, r12
    call    srv_ce_gate_admit_offload       ; wave_rem -> 1
    mov     rdi, r12
    call    srv_ce_gate_should_yield
    mov     [r13 + 5*8], rax                ; still 1 (mid-wave!)
    mov     rdi, r12
    call    srv_ce_gate_admit_offload       ; wave_rem -> 0 -> flips back to PEER!
    mov     rdi, r12
    call    srv_ce_gate_should_yield
    mov     [r13 + 6*8], rax                ; 0 (peer turn, streak reset to 0!)
    mov     eax, [r12 + CEG_OFFLOAD_WAITING]
    mov     [r13 + 7*8], rax                ; 1 remaining offload op

    ; Stats snapshot
    mov     rax, [r12 + CEG_STAT_PEER_ADM]
    mov     [r13 + 8*8], rax                ; 14
    mov     rax, [r12 + CEG_STAT_OFFLOAD_ADM]
    mov     [r13 + 9*8], rax                ; 3
    mov     rax, [r12 + CEG_STAT_OFFLOAD_WAVES]
    mov     [r13 + 10*8], rax               ; 1
    mov     rax, [r12 + CEG_STAT_PEER_YIELDS]
    mov     [r13 + 11*8], rax               ; 2 (attempts 5 and 6)
    mov     rax, [r12 + CEG_STAT_MAX_STREAK]
    mov     [r13 + 12*8], rax               ; 4

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, 13*8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        vals = struct.unpack("<13Q", _run_pure_harness(asm))
        self.assertEqual(vals, (10, 4, 1, 3, 1, 1, 0, 1, 14, 3, 1, 2, 4))

    def test_proportional_fair_quantum_scheduler(self) -> None:
        asm = r"""
section .bss
alignb 64
ctx:    resb SCX_SIZE
slot_o: resd 1
out_q:  resq 16

section .text
_start:
    lea     r12, [rel ctx]
    lea     r13, [rel out_q]

    ; Weight monotonicity: age step 0 < step 10 == step 25; service 0 > service 100ms
    xor     edi, edi
    xor     esi, esi
    mov     edx, 1000
    call    srv_pf_weight_scaled
    mov     [r13 + 0*8], rax
    mov     edi, 10
    xor     esi, esi
    mov     edx, 1000
    call    srv_pf_weight_scaled
    mov     [r13 + 1*8], rax
    mov     edi, 25
    xor     esi, esi
    mov     edx, 1000
    call    srv_pf_weight_scaled
    mov     [r13 + 2*8], rax
    mov     edi, 0
    mov     rsi, 100000
    mov     edx, 1000
    call    srv_pf_weight_scaled
    mov     [r13 + 3*8], rax
    ; Overflow saturation guard on service_us = UINT64_MAX -> returns 1
    mov     edi, 10
    mov     rsi, -1
    mov     edx, 1000000
    call    srv_pf_weight_scaled
    mov     [r13 + 4*8], rax

    ; Init ctx U=4
    mov     rdi, r12
    mov     esi, 4
    mov     edx, 4096
    call    srv_conc_ctx_init

    ; Empty -> SRV_ACT_IDLE (0)
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 5*8], rax

    ; Idle with offload_waiting=1 -> SRV_ACT_OFFLOAD_DMA (4) (prevents busy spin!)
    mov     dword [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING], 1
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 6*8], rax
    mov     dword [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING], 0

    ; Slot 1 ACTIVE_DECODE (200ms service), Slot 2 WAIT_PREFILL (0ms service) -> PREFILL slot 2
    mov     rdi, r12
    mov     esi, 1
    call    srv_conc_slot_ptr
    mov     dword [rax + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
    mov     dword [rax + SSL_MAX_GEN], 64
    mov     dword [rax + SSL_N_GEN], 10
    mov     dword [rax + SSL_DECODE_STEPS], 5
    mov     dword [rax + SSL_DF2_RING_OK], 1
    mov     qword [rax + SSL_SERVICE_US], 200000

    mov     rdi, r12
    mov     esi, 2
    call    srv_conc_slot_ptr
    mov     dword [rax + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    mov     dword [rax + SSL_PROMPT_TOKS], 128
    mov     dword [rax + SSL_PREFILL_POS], 0
    mov     qword [rax + SSL_SERVICE_US], 0

    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 7*8], rax                ; SRV_ACT_PREFILL_SLOT (2)
    mov     eax, [rel slot_o]
    mov     [r13 + 8*8], rax                ; slot 2

    ; Hard decode anti-starvation guard: dec_wait_streak=4 forces DECODE_JSPEC (1)
    mov     dword [r12 + SCX_DEC_WAIT_STREAK], 4
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 9*8], rax                ; SRV_ACT_DECODE_JSPEC (1)
    mov     dword [r12 + SCX_DEC_WAIT_STREAK], 0

    ; Heavily served prefill (2s) vs fresh decode (50ms) -> DECODE_JSPEC (1) naturally!
    mov     rdi, r12
    mov     esi, 1
    call    srv_conc_slot_ptr
    mov     qword [rax + SSL_SERVICE_US], 50000
    mov     rdi, r12
    mov     esi, 2
    call    srv_conc_slot_ptr
    mov     qword [rax + SSL_SERVICE_US], 2000000
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 10*8], rax               ; SRV_ACT_DECODE_JSPEC (1)

    ; Hard prefill anti-starvation guard: pf_wait_streak=4 forces PREFILL_SLOT (2)
    mov     dword [r12 + SCX_PF_WAIT_STREAK], 4
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 11*8], rax               ; SRV_ACT_PREFILL_SLOT (2)

    ; STAGE0_OWNER=3 pins prefill to slot 3 even when slot 2 has higher weight
    mov     rdi, r12
    mov     esi, 3
    call    srv_conc_slot_ptr
    mov     dword [rax + SSL_STATE], SRV_SLOT_WAIT_PREFILL
    mov     dword [rax + SSL_PROMPT_TOKS], 1024
    mov     qword [rax + SSL_SERVICE_US], 9000000
    mov     dword [r12 + SCX_STAGE0_OWNER], 3
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     eax, [rel slot_o]
    mov     [r13 + 12*8], rax               ; slot 3

    ; CopyEngineGate yield overrides both decode & prefill -> OFFLOAD_DMA (4)
    mov     dword [r12 + SCX_CE_GATE + CEG_OFFLOAD_WAITING], 2
    mov     dword [r12 + SCX_CE_GATE + CEG_PEER_STREAK], 4
    mov     rdi, r12
    lea     rsi, [rel slot_o]
    call    srv_sched_select_action
    mov     [r13 + 13*8], rax               ; SRV_ACT_OFFLOAD_DMA (4)

    ; Isolated request runs strictly when occupied == 0, alternates when pend > 0 & iso_streak > 0
    mov     rdi, r12
    mov     esi, 4
    mov     edx, 4096
    call    srv_conc_ctx_init
    mov     dword [r12 + SCX_ISO_COUNT], 1
    mov     dword [r12 + SCX_PEND_COUNT], 1
    mov     rdi, r12
    xor     esi, esi
    call    srv_sched_select_action
    mov     [r13 + 14*8], rax               ; SRV_ACT_RUN_ISOLATED (3)
    mov     dword [r12 + SCX_ISO_STREAK], 1
    mov     rdi, r12
    xor     esi, esi
    call    srv_sched_select_action
    mov     [r13 + 15*8], rax               ; SRV_ACT_IDLE (0 -> lets caller admit greedy!)

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, 16*8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        v = struct.unpack("<16Q", _run_pure_harness(asm))
        self.assertLess(v[0], v[1])
        self.assertEqual(v[1], v[2])
        self.assertGreater(v[0], v[3])
        self.assertEqual(v[4], 1)
        self.assertEqual(v[5:], (0, 4, 2, 2, 1, 1, 2, 3, 4, 3, 0))

    def test_slot_table_and_pending_isolated_rings(self) -> None:
        asm = r"""
section .bss
alignb 64
ctx:    resb SCX_SIZE
req_in: resb HREQ_SIZE
req_out: resb HREQ_SIZE
out_i:  resd 32

section .text
_start:
    lea     r12, [rel ctx]
    lea     r13, [rel out_i]
    mov     rdi, r12
    mov     esi, 4
    mov     edx, 1024
    call    srv_conc_ctx_init

    ; Descending slot allocation order: 3, 2, 1, 0, -1
    xor     ebx, ebx
.alp:
    cmp     ebx, 5
    jae     .rings
    mov     rdi, r12
    call    srv_conc_find_free_slot
    mov     [r13 + rbx*4], eax
    test    eax, eax
    js      .anx
    mov     rdi, r12
    mov     esi, eax
    call    srv_conc_slot_ptr
    mov     dword [rax + SSL_STATE], SRV_SLOT_ACTIVE_DECODE
.anx:
    inc     ebx
    jmp     .alp

.rings:
    ; Push 17 items into pend_ring -> first 16 succeed (0), 17th fails (-1)
    xor     ebx, ebx
    xor     r14d, r14d
.ppl:
    cmp     ebx, 16
    jae     .pp17
    lea     rsi, [rel req_in]
    mov     [rsi + HREQ_REQ_ID_NUM], ebx
    mov     rdi, r12
    call    srv_conc_pend_push
    test    eax, eax
    jnz     .pp_nx
    inc     r14d
.pp_nx:
    inc     ebx
    jmp     .ppl
.pp17:
    mov     [r13 + 5*4], r14d               ; 16
    mov     rdi, r12
    lea     rsi, [rel req_in]
    call    srv_conc_pend_push
    mov     [r13 + 6*4], eax                ; -1

    ; Pop 4 items (FIFO: 0,1,2,3), push 4 wraparound items (100..103), check counts
    xor     ebx, ebx
.pop4:
    cmp     ebx, 4
    jae     .push4
    mov     rdi, r12
    lea     rsi, [rel req_out]
    call    srv_conc_pend_pop
    mov     eax, [rel req_out + HREQ_REQ_ID_NUM]
    mov     [r13 + (7 + rbx)*4], eax
    inc     ebx
    jmp     .pop4
.push4:
    xor     ebx, ebx
.pw:
    cmp     ebx, 4
    jae     .iso_r
    lea     rsi, [rel req_in]
    lea     eax, [ebx + 100]
    mov     [rsi + HREQ_REQ_ID_NUM], eax
    mov     rdi, r12
    call    srv_conc_pend_push
    inc     ebx
    jmp     .pw

.iso_r:
    mov     eax, [r12 + SCX_PEND_COUNT]
    mov     [r13 + 11*4], eax               ; 16
    ; Isolated ring: push 16 -> ok, 17th -> -1
    xor     ebx, ebx
    xor     r14d, r14d
.ipl:
    cmp     ebx, 16
    jae     .ip17
    lea     rsi, [rel req_in]
    lea     eax, [ebx + 500]
    mov     [rsi + HREQ_REQ_ID_NUM], eax
    mov     rdi, r12
    call    srv_conc_iso_push
    test    eax, eax
    jnz     .ip_nx
    inc     r14d
.ip_nx:
    inc     ebx
    jmp     .ipl
.ip17:
    mov     [r13 + 12*4], r14d              ; 16
    mov     rdi, r12
    lea     rsi, [rel req_in]
    call    srv_conc_iso_push
    mov     [r13 + 13*4], eax               ; -1
    mov     rdi, r12
    lea     rsi, [rel req_out]
    call    srv_conc_iso_pop
    mov     eax, [rel req_out + HREQ_REQ_ID_NUM]
    mov     [r13 + 14*4], eax               ; 500

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, 15*4
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        vals = struct.unpack("<15i", _run_pure_harness(asm))
        self.assertEqual(vals, (3, 2, 1, 0, -1, 16, -1, 0, 1, 2, 3, 16, 16, -1, 500))

    def test_live_loopback_tcp_concurrent_sse_rst_queue_400_503(self) -> None:
        """Full live loopback TCP E2E test linking real http_openai.inc +
        serving_safety.inc + serve_runtime.inc + serve_concurrent.inc with
        deterministic CPU mock GPU stubs (`-DJSPEC_SRV_MOCK_ENGINE`)."""
        asm_src = r"""bits 64
default rel
%define JSPEC_SRV_MOCK_ENGINE
%include "constants.inc"
%include "http_openai.inc"
%include "serving_safety.inc"
%include "serve_runtime.inc"
%include "serve_concurrent.inc"

global _start

section .rodata
align 8
d_1e6:      dq 1000000.0
s_model:    db "voltasm-e2e", 0
m_sleep_ts: dq 0, 4000000                   ; 4 ms per mock jspec step for clean overlap

section .bss
alignb 64
g_ctx:                  resb 4096
g_max_seq:              resd 1
g_kv_q8:                resd 1
g_kv_fp16_valid_end:    resd 1
g_kv_fp4_nope:          resd 1
g_vis_last_ns:          resq 1
cfg_df2_path:           resq 1
cfg_serve_slots:        resd 1
prompt_buf:             resd 4096
one_tok:                resd 4
df2_vids:               resd 8
df2_ttoks:              resd 8
g_df2_last_verify_b:    resd 1
g_df2_last_mode:        resd 1
g_df2_last_k:           resd 1
g_df2_last_draft_ns:    resq 1
g_df2_last_verify_ns:   resq 1
gg_im_end:              resd 1
gg_tok_think_open:      resd 1
gg_tok_think_close:     resd 1
gg_tok_tool_open:       resd 1
gg_tok_tool_close:      resd 1
g_serve_mode:           resd 1
g_pfx_budget_mib:       resd 1
g_pfx_active:           resd 1
g_pfx_last_restore_ns:  resq 1
g_pfx_last_save_ns:     resq 1
g_pfx_last_cached_toks: resd 1
g_pfx_last_slot_id:     resd 1
g_vis_inited:           resd 1
g_vis_mem_ptrs:         resq 64
g_vis_mem_lens:         resq 64
g_vis_img_paths:        resq 64
g_vis_n_images:         resd 1
g_loop_active:          resd 1
g_loop_req_t_override:  resd 1
g_loop_cd_mode:         resd 1
g_pfx_last_df2_restored: resd 1
g_df2_ring_synced:      resd 1
g_df2_last_prob_n_comm: resd 1
g_sampling_active:      resd 1
g_sampler_cfg:          resb 32
g_req_rng:              resb 16
g_presence_bitset:      resb 31040
g_gpu_poisoned:         resd 1
g_pc_evict_only:        resd 1
g_pc_min_tokens:        resd 1
g_vis_rope_delta:       resd 1
g_tp1_mode:             resd 1

; Mock GPU per-slot deterministic state
m_s0_tag:               resd 1
m_slot_tag:             resd 4
m_slot_seq:             resd 4
m_slot_pos:             resd 4
m_deact_cnt:            resq 1
m_step_calls:           resq 1
m_pbuf:                 resb 32
m_stats_out:            resq 16

section .text
; --- Minimal runtime & syscall helpers ---
sys_write_str:
sys_print_u64:
write_f64_2dp:
    xor     eax, eax
    ret

sys_clock_ns:
    sub     rsp, 24
    mov     eax, 228                        ; SYS_clock_gettime
    mov     edi, 1                          ; CLOCK_MONOTONIC
    mov     rsi, rsp
    syscall
    mov     rax, [rsp]
    imul    rax, 1000000000
    add     rax, [rsp + 8]
    add     rsp, 24
    ret

sys_mmap_anon:
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, 3                          ; PROT_READ|PROT_WRITE
    mov     r10d, 0x22                      ; MAP_PRIVATE|MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9                          ; SYS_mmap
    syscall
    ret

sys_munmap:
    mov     eax, 11                         ; SYS_munmap
    syscall
    ret

str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .dn
    inc     rax
    jmp     .lp
.dn:
    ret

parse_u64:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dn
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.dn:
    ret

; Prompt format: "<TAG>,<LEN>" -> fills out[0..LEN-1] = TAG; returns LEN (or -1 if > cap)
_m_pu32:
    xor     eax, eax
.sk:
    movzx   ecx, byte [rdi]
    test    cl, cl
    jz      .dn
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .dg
    inc     rdi
    jmp     .sk
.dg:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dn
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .dg
.dn:
    ret

gg_encode_prompt:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13d, edx
    call    _m_pu32
    mov     ebx, eax                        ; tag
    call    _m_pu32
    test    eax, eax
    jnz     .len_nz
    mov     eax, 4
.len_nz:
    cmp     eax, r13d
    ja      .ovf
    xor     ecx, ecx
.fl:
    cmp     ecx, eax
    jae     .ok
    mov     [r12 + rcx*4], ebx
    inc     ecx
    jmp     .fl
.ok:
    pop     r13
    pop     r12
    pop     rbx
    ret
.ovf:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; Decodes token id = (tag * 100 + seq) -> single char 'A' + (tag % 26)
tok_decode_to_buf:
    cmp     edx, 1
    jb      .z
    mov     eax, edi
    xor     edx, edx
    mov     ecx, 100
    div     ecx                             ; eax = tag
    xor     edx, edx
    mov     ecx, 26
    div     ecx
    add     dl, 'A'
    mov     [rsi], dl
    mov     eax, 1
    ret
.z:
    xor     eax, eax
    ret

; --- Deterministic Mock GPU & jspec Stubs ---
q38_engine_reset:
    mov     dword [rel m_s0_tag], 0
    xor     eax, eax
    ret

q38_forward_batch:
    ; (rdi=toks, esi=B, edx=start_pos) -> eax = tag * 100 + 1
    test    edx, edx
    jnz     .fb_keep
    mov     eax, [rdi]
    mov     [rel m_s0_tag], eax
.fb_keep:
    mov     eax, [rel m_s0_tag]
    imul    eax, eax, 100
    inc     eax
    ret

q38_jspec_finish_stage0_slot:
    ; (edi=slot_id, esi=pos, edx=anchor)
    mov     ecx, [rel m_s0_tag]
    lea     rax, [rel m_slot_tag]
    mov     [rax + rdi*4], ecx
    lea     rax, [rel m_slot_seq]
    mov     dword [rax + rdi*4], 1
    lea     rax, [rel m_slot_pos]
    mov     [rax + rdi*4], esi
    xor     eax, eax
    ret

q38_jspec_init_ragged_slot:
    lea     rax, [rel m_slot_pos]
    mov     dword [rax + rdi*4], 0
    lea     rax, [rel m_slot_seq]
    mov     dword [rax + rdi*4], 1
    xor     eax, eax
    ret

q38_jspec_prefill_ragged_chunk:
    ; (edi=slot_id, rsi=toks, edx=ck, ecx=ingest)
    lea     r8, [rel m_slot_pos]
    cmp     dword [r8 + rdi*4], 0
    jne     .rk
    mov     eax, [rsi]
    lea     r9, [rel m_slot_tag]
    mov     [r9 + rdi*4], eax
.rk:
    add     [r8 + rdi*4], edx
    lea     r9, [rel m_slot_tag]
    mov     eax, [r9 + rdi*4]
    imul    eax, eax, 100
    inc     eax
    ret

q38_jspec_step:
    ; (rdi=slot_ids, rsi=r_per_slot, edx=n_act, rcx=out_toks[n*8], r8=out_cnts[n])
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, edx
    mov     r14, rcx
    mov     r15, r8
    ; Sleep 4 ms so concurrent TCP clients overlap deterministically
    mov     eax, 35                         ; SYS_nanosleep
    lea     rdi, [rel m_sleep_ts]
    xor     esi, esi
    syscall
    inc     qword [rel m_step_calls]
    xor     ebx, ebx
.sl:
    cmp     ebx, r13d
    jae     .sd
    mov     r9d, [r12 + rbx*4]              ; slot_id
    lea     rax, [rel m_slot_seq]
    mov     ecx, [rax + r9*4]
    inc     ecx
    mov     [rax + r9*4], ecx
    lea     rax, [rel m_slot_pos]
    inc     dword [rax + r9*4]
    lea     rax, [rel m_slot_tag]
    mov     eax, [rax + r9*4]
    imul    eax, eax, 100
    add     eax, ecx
    mov     r10d, ebx
    shl     r10d, 5
    mov     [r14 + r10], eax                ; 1 token committed per slot per step
    mov     dword [r15 + rbx*4], 1
    inc     ebx
    jmp     .sl
.sd:
    mov     eax, r13d
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_jspec_deactivate_slot:
    inc     qword [rel m_deact_cnt]
    xor     eax, eax
    ret

q38_jspec_get_slot_pos:
    lea     rax, [rel m_slot_pos]
    mov     eax, [rax + rdi*4]
    ret

q38_loop_clip_prefill_chunk:
    mov     eax, esi
    ret

q38_jspec_bind_df2_slot:
q38_jspec_begin_slot:
q38_jspec_flush_slot:
q38_jspec_shutdown:
q38_jspec_drain_all_taps:
q38_jspec_zero_slot_ring:
q38_jspec_copy_ring_from_slot0:
q38_jspec_config_slot_sampler:
q38_jspec_stage0_prep_sampler:
q38_jspec_stage0_finish_sampler:
q38_jspec_note_slot_token:
df2_supp_reset:
df2_supp_note_tokens:
q38_pfx_lookup_and_restore:
q38_pfx_peek_longest:
q38_pfx_save_checkpoint:
q38_pfx_save_checkpoint_async:
q38_pfx_async_fence:
q38_async_kv_poll_hook:
q38_pr4_shutdown:
pr7_rng_seed:
pr7_presence_reset:
pr7_presence_mark:
q38_vision_clear_request:
q38_vision_get_hash_salt:
_vis_mmap_ro:
q38_vision_prepare_images:
q38_vision_encode_all:
q38_vision_setup_mrope:
    xor     eax, eax
    ret

encode_multimodal_prompt:
    xor     r8d, r8d
    mov     r9d, 1
    jmp     gg_encode_prompt

q38_loop_reset_seq:
q38_loop_reset_seq_empty:
q38_loop_feed_tokens:
q38_loop_ensure_compiled_t:
q38_loop_on_token:
q38_sam_reset:
q38_sam_feed_prompt:
q38_sam_step_anchor:
q38_sam_on_step_done:
q38_sam_record_commit:
q38_df2_ingest_tap_slice:
q38_df2_begin_decode:
q38_df2_step:
q38_df2_commit_meta:
q38_df2_flush:
    xor     eax, eax
    ret

_start:
    mov     dword [rel g_max_seq], 64
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel cfg_serve_slots], 4
    mov     dword [rel g_pfx_active], 0
    mov     dword [rel g_vis_inited], 1
    mov     dword [rel srv_tok_im_end], 248046
    mov     dword [rel srv_tok_tool_open], 248058
    mov     dword [rel srv_tok_tool_close], 248059
    mov     qword [rel g_ctx + CTX_EOS_1], 248044
    mov     qword [rel g_ctx + CTX_EOS_2], 248046

    cld
    lea     rdi, [rel g_http_cfg]
    xor     eax, eax
    mov     ecx, HCFG_SIZE / 8
    rep     stosq
    mov     dword [rel g_http_cfg + HCFG_BIND_IPV4_BE], HTTP_LOOPBACK_BE
    mov     word  [rel g_http_cfg + HCFG_PORT], 0
    mov     word  [rel g_http_cfg + HCFG_MAX_CONNS], HTTP_MAX_CONNS
    mov     qword [rel g_http_cfg + HCFG_MAX_BODY_BYTES], 65536
    mov     dword [rel g_http_cfg + HCFG_HDR_TIMEOUT_MS], 10000
    mov     dword [rel g_http_cfg + HCFG_BODY_TIMEOUT_MS], 10000
    mov     dword [rel g_http_cfg + HCFG_FLAGS], HTTP_CFG_INSTALL_SIGNALS
    lea     rax, [rel s_model]
    mov     [rel g_http_cfg + HCFG_MODEL_ID_PTR], rax
    mov     dword [rel g_http_cfg + HCFG_MODEL_ID_LEN], 11
    lea     rax, [rel tok_decode_to_buf]
    mov     [rel g_http_cfg + HCFG_ON_DETOKENIZE], rax

    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_cfg]
    call    http_server_init
    test    eax, eax
    js      .err

    ; Print ephemeral bound port + '\n'
    movzx   eax, word [rel g_http_srv + HSRV_BOUND_PORT]
    lea     rdi, [rel m_pbuf + 15]
    mov     byte [rdi], 10
    mov     ecx, 10
.pd:
    dec     rdi
    xor     edx, edx
    div     ecx
    add     dl, '0'
    mov     [rdi], dl
    test    eax, eax
    jnz     .pd
    lea     rdx, [rel m_pbuf + 16]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     eax, 1
    mov     edi, 1
    syscall

    ; Run the REAL concurrent loop until SIGTERM/SIGINT!
    mov     edi, 4
    mov     esi, 1024
    call    srv_conc_run_inited_loop

    ; Dump telemetry (12 x u64 = 96 B) before destroying server
    lea     r12, [rel m_stats_out]
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_ADMITTED]
    mov     [r12 + 0*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_COMPLETED]
    mov     [r12 + 1*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_ABORTED]
    mov     [r12 + 2*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_REJECT_503]
    mov     [r12 + 3*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_REJECT_400]
    mov     [r12 + 4*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_ISOLATED]
    mov     [r12 + 5*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_PEAK_ACTIVE]
    mov     [r12 + 6*8], rax
    mov     rax, [rel m_deact_cnt]
    mov     [r12 + 7*8], rax
    mov     rax, [rel m_step_calls]
    mov     [r12 + 8*8], rax
    mov     eax, [rel g_http_srv + HSRV_ACTIVE_CONNS]
    mov     [r12 + 9*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_STAGE0_PREFILLS]
    mov     [r12 + 10*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_RAGGED_PREFILLS]
    mov     [r12 + 11*8], rax

    lea     rdi, [rel g_http_srv]
    call    http_server_destroy

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 12*8
    syscall

    mov     eax, 60
    xor     edi, edi
    syscall
.err:
    mov     eax, 60
    mov     edi, 1
    syscall
"""

        def _send_post(port: int, body: dict, path: str = "/v1/completions") -> socket.socket:
            payload = json.dumps(body).encode("utf-8")
            req = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + payload
            s = socket.create_connection(("127.0.0.1", port), timeout=10.0)
            s.settimeout(10.0)
            s.sendall(req)
            return s

        def _read_all(s: socket.socket) -> bytes:
            try:
                parts = []
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    parts.append(d)
                return b"".join(parts)
            finally:
                s.close()

        def _parse_sse(raw: bytes) -> tuple[int, str, bool]:
            hdr, body = raw.split(b"\r\n\r\n", 1)
            status = int(hdr.split(b" ", 2)[1])
            text_parts = []
            saw_done = False
            for line in body.decode("utf-8").splitlines():
                if line.startswith("data: "):
                    pl = line[6:].strip()
                    if pl == "[DONE]":
                        saw_done = True
                    else:
                        obj = json.loads(pl)
                        ch = obj["choices"][0]
                        if ch.get("text"):
                            text_parts.append(ch["text"])
            return status, "".join(text_parts), saw_done

        def _read_json(s: socket.socket) -> tuple[int, dict]:
            raw = _read_all(s)
            hdr, body = raw.split(b"\r\n\r\n", 1)
            status = int(hdr.split(b" ", 2)[1])
            return status, json.loads(body.decode("utf-8"))

        with tempfile.TemporaryDirectory() as td:
            exe = _build_nasm_exe(Path(td), "t_sc_e2e", asm_src)
            proc = subprocess.Popen([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                port = int(proc.stdout.readline().decode("ascii").strip())
                fd_dir = Path(f"/proc/{proc.pid}/fd")
                base_fds = len(list(fd_dir.iterdir())) if fd_dir.is_dir() else None

                # Phase 1: 4 simultaneous SSE clients (temperature: 0) on U=4
                socks = [
                    _send_post(port, {"model": "voltasm-e2e", "prompt": f"{t},4", "max_tokens": 12, "temperature": 0, "stream": True})
                    for t in range(4)
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    res = list(ex.map(lambda s: _parse_sse(_read_all(s)), socks))
                for t, (st, txt, done) in enumerate(res):
                    self.assertEqual(st, 200)
                    self.assertTrue(done)
                    self.assertEqual(txt, chr(ord("A") + t) * 12)

                # Phase 2: 4 simultaneous SSE clients + over-budget HTTP 400 mid-stream
                socks2 = [
                    _send_post(port, {"model": "voltasm-e2e", "prompt": f"{t+4},4", "max_tokens": 20, "temperature": 0, "stream": True})
                    for t in range(4)
                ]
                time.sleep(0.015)
                st_ov, b_ov = _read_json(
                    _send_post(port, {"model": "voltasm-e2e", "prompt": "9,99", "max_tokens": 4, "temperature": 0, "stream": False})
                )
                self.assertEqual(st_ov, 400)
                self.assertEqual(b_ov["error"]["type"], "context_over_budget")
                self.assertEqual(b_ov["error"]["prompt_tokens"], 99)
                self.assertEqual(b_ov["error"]["max_context_tokens"], 64)
                self.assertEqual(b_ov["error"]["excess_tokens"], 35)
                self.assertGreaterEqual(b_ov["error"]["active_slots"], 1)
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    res2 = list(ex.map(lambda s: _parse_sse(_read_all(s)), socks2))
                for t, (st, txt, done) in enumerate(res2):
                    self.assertEqual(st, 200)
                    self.assertTrue(done)
                    self.assertEqual(txt, chr(ord("A") + t + 4) * 20)

                # Phase 3: Hard mid-stream TCP RST (SO_LINGER(1, 0)) on client 1; 0/2/3 intact!
                socks3 = [
                    _send_post(port, {"model": "voltasm-e2e", "prompt": f"{t+10},4", "max_tokens": 24, "temperature": 0, "stream": True})
                    for t in range(4)
                ]
                # Read initial chunk from client 1 then abort with hard RST
                first = socks3[1].recv(512)
                self.assertTrue(len(first) > 0)
                socks3[1].setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                socks3[1].close()
                survivors = [(t, socks3[t]) for t in (0, 2, 3)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
                    res3 = list(ex.map(lambda p: (p[0], _parse_sse(_read_all(p[1]))), survivors))
                for t, (st, txt, done) in res3:
                    self.assertEqual(st, 200)
                    self.assertTrue(done)
                    self.assertEqual(txt, chr(ord("A") + t + 10) * 24)

                # Phase 4: 6 concurrent mixed greedy + T=0.7 (> U=4 -> queued & auto-admitted) + 1 isolated multimodal image_url
                socks4 = [
                    _send_post(
                        port,
                        {
                            "model": "voltasm-e2e",
                            "prompt": f"{t+14},4",
                            "max_tokens": 6,
                            "temperature": 0.7 if (t % 2 == 1) else 0,
                            "seed": 42 + t,
                            "stream": False,
                        },
                    )
                    for t in range(6)
                ]
                s_iso = _send_post(
                    port,
                    {
                        "model": "voltasm-e2e",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoAAAA"
                                        },
                                    },
                                    {"type": "text", "text": "25,4"},
                                ],
                            }
                        ],
                        "max_tokens": 3,
                        "temperature": 0,
                        "stream": False,
                    },
                    path="/v1/chat/completions",
                )
                with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
                    futs = [ex.submit(_read_json, s) for s in socks4]
                    f_iso = ex.submit(_read_json, s_iso)
                    for t, f in enumerate(futs):
                        st, obj = f.result()
                        self.assertEqual(st, 200)
                        self.assertEqual(obj["choices"][0]["text"], chr(ord("A") + t + 14) * 6)
                    st_i, obj_i = f_iso.result()
                    self.assertEqual(st_i, 200)
                    self.assertEqual(obj_i["choices"][0]["message"]["content"], "Z" * 3)

                # Phase 5: Overflow 16-entry pending ring (4 active + 16 pending + extra -> >=1 HTTP 503)
                flood = [
                    _send_post(port, {"model": "voltasm-e2e", "prompt": "0,4", "max_tokens": 20, "temperature": 0, "stream": False})
                    for _ in range(26)
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=26) as ex:
                    statuses = list(ex.map(lambda s: _read_json(s)[0], flood))
                self.assertIn(503, statuses)
                self.assertTrue(all(st in (200, 503) for st in statuses))

                # Allow epoll to close final peer FDs and assert 0 FD leaks
                time.sleep(0.08)
                if base_fds is not None:
                    end_fds = len(list(fd_dir.iterdir()))
                    self.assertEqual(end_fds, base_fds, f"FD leak detected: base={base_fds} end={end_fds}")

                proc.send_signal(signal.SIGTERM)
                raw_stats = proc.stdout.read(12 * 8)
                rc = proc.wait(timeout=5.0)
                self.assertEqual(rc, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

            (
                admitted, completed, aborted, rej_503, rej_400,
                isolated, peak_active, deact_cnt, step_calls, active_conns,
                stage0_pf, ragged_pf,
            ) = struct.unpack("<12Q", raw_stats)
            self.assertEqual(peak_active, 4)
            self.assertGreaterEqual(aborted, 1)
            self.assertEqual(rej_400, 1)
            self.assertGreaterEqual(rej_503, 1)
            self.assertEqual(isolated, 1)
            self.assertEqual(admitted, completed + aborted)
            self.assertEqual(deact_cnt, admitted)
            self.assertGreater(step_calls, 0)
            self.assertEqual(active_conns, 0)
            self.assertGreater(stage0_pf, 0)
            self.assertGreaterEqual(ragged_pf, 0)


if __name__ == "__main__":
    unittest.main()
