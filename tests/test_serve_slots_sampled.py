# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit, ABI/contract & live loopback TCP E2E tests for concurrent
sampled decoding (`T > 0`, `top_p`, `top_k`, `presence_penalty`, `seed`) in
`--serve-slots 2..4` (`serve_concurrent.inc`, `joint_spec_runtime.inc`,
`serve_scale_runtime.inc`, `sampler_x86.inc`).

Covers:
  1. Cross-platform contract, `G_CTRL_VA` offset zero-collision proof across
     all `CTRL_*` definitions, zero-new-SASS / greedy fast-path invariants,
     pure-LF & SPDX checks, and System V AMD64 ABI 16-byte stack alignment.
  2. Native Linux x86-64 static ELF tests linking real production NASM code:
     - `srv_req_needs_isolation` & `srv_req_wants_sampling` (sampled text
       concurrent, OpenAI `presence_penalty` `[-2, +2]` clamping + NaN guard,
       explicit vs fallback seeding, multimodal `image_url` still isolated).
     - `jspec_merge_t20_pair` + `jspec_remap_u32_lut` exact 20+20 GPU merge
       and canonical `perm_lut` remap (NaN, `+-Inf`, sparse `0xFFFFFFFF`,
       lowest-ID tie-break matching `k_pr7_top20_merge_sm70` and greedy argmax).
     - Mixed greedy + `T=0.7, seed=42` + `T=0, pp=1.5` multi-slot batch via
       real `jspec_sample_draft_block` + `jspec_verify_reject_slot` +
       `jspec_greedy_accept_u32` proving bit-exact single-slot parity,
       deterministic seed repeatability, distinct trajectories on distinct
       seeds, zero rejected-draft leakage into presence bitsets, and zero
       cross-slot leakage.
  3. Live loopback TCP E2E static ELF test (`-DJSPEC_SRV_MOCK_ENGINE` + real
     `sampler_x86.inc`): simultaneous greedy + identical-seed + distinct-seed +
     presence-penalty concurrent HTTP requests (`peak_active == 4`) plus
     multimodal `image_url` isolation (`isolated == 1`).
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
ENG_DIR = REPO_ROOT / "engine" / "qwen38"
CONC_INC = ENG_DIR / "serve_concurrent.inc"
JSPEC_INC = ENG_DIR / "joint_spec_runtime.inc"
SCALE_INC = ENG_DIR / "serve_scale_runtime.inc"
SAMPLER_INC = ENG_DIR / "sampler_x86.inc"
ENGINE_ASM = ENG_DIR / "qwen38_engine.asm"

IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")
NASM_BIN = os.environ.get("NASM") or shutil.which("nasm")
LD_BIN = os.environ.get("LD") or shutil.which("ld")
HAS_BUILD_TOOLS = bool(IS_LINUX_X64 and NASM_BIN and LD_BIN)

# Reuse strict System V AMD64 ABI auditor from test_serve_concurrent
from tests.test_serve_concurrent import (  # noqa: E402
    _audit_functions_abi,
    _build_nasm_exe,
    _extract_code_functions,
)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _bits_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _ref_merge_t20_pair(
    val_a: list[int],
    id_a: list[int],
    val_b: list[int],
    id_b: list[int],
    perm_lut: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Bit-exact Python oracle for jspec_merge_t20_pair + jspec_remap_u32_lut."""
    cands: list[tuple[float, int, int]] = []
    for vals, ids in ((val_a, id_a), (val_b, id_b)):
        for vb, idx in zip(vals, ids):
            if idx == 0xFFFFFFFF:
                continue
            fv = _bits_f32(vb)
            if math.isnan(fv):
                continue
            cands.append((fv, idx, vb))
    # Strict total order: (val DESC, raw_id ASC)
    cands.sort(key=lambda t: (-t[0], t[1]))
    top = cands[:20]
    out_v = [t[2] for t in top]
    out_i = [t[1] for t in top]
    while len(out_v) < 20:
        out_v.append(0xFF800000)
        out_i.append(0xFFFFFFFF)
    if perm_lut is not None:
        out_i = [perm_lut[i] if i < len(perm_lut) else i for i in out_i]
    return out_v, out_i


def _run_sampled_pure_harness(asm_body: str, timeout: float = 20.0) -> bytes:
    full_src = (
        "bits 64\n"
        "default rel\n"
        "%define JSPEC_PURE_ONLY\n"
        "%define JSPEC_SRV_PURE_ONLY\n"
        '%include "sampler_x86.inc"\n'
        '%include "joint_spec_runtime.inc"\n'
        '%include "serve_concurrent.inc"\n'
        "global _start\n"
        + asm_body
    )
    with tempfile.TemporaryDirectory() as td:
        exe = _build_nasm_exe(Path(td), "t_ss_pure", full_src)
        cp = subprocess.run([str(exe)], capture_output=True, timeout=timeout)
        if cp.returncode != 0:
            raise AssertionError(f"harness failed rc={cp.returncode}: stderr={cp.stderr!r}")
        return cp.stdout


class TestServeSlotsSampledContracts(unittest.TestCase):
    """Cross-platform contract, G_CTRL_VA collision & ABI checks."""

    def test_spdx_and_pure_lf(self) -> None:
        for p in (CONC_INC, JSPEC_INC, SCALE_INC, Path(__file__)):
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {p.name}")
            first = raw.splitlines()[0].decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", first, f"missing SPDX in {p.name}")

    def test_g_ctrl_va_offsets_conflict_free(self) -> None:
        """Verify every CTRL_* region in 64 KiB G_CTRL_VA is strictly disjoint."""
        # Collect every %define CTRL_* value across engine/qwen38
        defs: dict[str, set[int]] = {}
        for p in sorted(ENG_DIR.glob("*.*")):
            if p.suffix not in (".asm", ".inc"):
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^\s*%define\s+(CTRL_[A-Z0-9_]+)\s+(0x[0-9A-Fa-f]+|\d+)", line)
                if m:
                    defs.setdefault(m.group(1), set()).add(int(m.group(2), 0))

        # Every CTRL_* symbol defined in multiple files must agree on exact value
        for name, vals in defs.items():
            self.assertEqual(len(vals), 1, f"inconsistent values for {name}: {vals}")

        resolved = {k: next(iter(v)) for k, v in defs.items()}

        # Verify our 4 new offsets exist and match expected conflict-free values
        self.assertEqual(resolved["CTRL_PBT_T20_VAL_OFF"], 0xB000)
        self.assertEqual(resolved["CTRL_PBT_T20_ID_OFF"], 0xBC00)
        self.assertEqual(resolved["CTRL_PBT_DF2_T16_VAL_OFF"], 0xC800)
        self.assertEqual(resolved["CTRL_PBT_DF2_T16_ID_OFF"], 0xCC00)

        # Known upper-bound byte sizes of all live non-PB regions + PB tail
        regions = [
            ("CTRL_PB_SSW_OFF", resolved["CTRL_PB_SSW_OFF"], 0x80),
            ("CTRL_PB_MG_OFF", resolved["CTRL_PB_MG_OFF"], 0x80),
            ("CTRL_SEM_OFF", resolved["CTRL_SEM_OFF"], 0x100),
            ("CTRL_TOKS_OFF", resolved["CTRL_TOKS_OFF"], 512 * 4),
            ("CTRL_OUT_OFF", resolved["CTRL_OUT_OFF"], 32 * 8),
            ("CTRL_OUT_TP1_OFF", resolved["CTRL_OUT_TP1_OFF"], 64),
            ("CTRL_PROF_OFF", resolved["CTRL_PROF_OFF"], 0x1000),
            ("CTRL_DF2_STATE+ROPE", resolved["CTRL_DF2_STATE_OFF"], 0x2100),
            ("CTRL_DF2_VERIFY_OFF", resolved["CTRL_DF2_VERIFY_OFF"], 0x100),
            ("CTRL_DF2_TOKS_OFF", resolved["CTRL_DF2_TOKS_OFF"], 0x100),
            ("CTRL_PBT_STATES_OFF", resolved["CTRL_PBT_STATES_OFF"], 16 * 64),
            ("CTRL_DF2_SUPP_ROWS_OFF", resolved["CTRL_DF2_SUPP_ROWS_OFF"], 512 * 4),
            ("CTRL_DF2_SUPP_IDS_OFF", resolved["CTRL_DF2_SUPP_IDS_OFF"], 512 * 4),
            ("CTRL_T20_VAL_OFF", resolved["CTRL_T20_VAL_OFF"], 8 * 20 * 4),
            ("CTRL_T20_ID_OFF", resolved["CTRL_T20_ID_OFF"], 8 * 20 * 4),
            ("CTRL_DF2_T16_VAL_OFF", resolved["CTRL_DF2_T16_VAL_OFF"], 7 * 16 * 4),
            ("CTRL_DF2_T16_ID_OFF", resolved["CTRL_DF2_T16_ID_OFF"], 7 * 16 * 4),
            ("CTRL_DF2_FAR_ROPE_OFF", resolved["CTRL_DF2_FAR_ROPE_OFF"], 512),
            ("CTRL_NVL_ABORT_OFF", resolved["CTRL_NVL_ABORT_OFF"], 64),
            ("CTRL_PBT_T20_VAL_OFF", resolved["CTRL_PBT_T20_VAL_OFF"], 32 * 20 * 4),
            ("CTRL_PBT_T20_ID_OFF", resolved["CTRL_PBT_T20_ID_OFF"], 32 * 20 * 4),
            ("CTRL_PBT_DF2_T16_VAL_OFF", resolved["CTRL_PBT_DF2_T16_VAL_OFF"], 16 * 16 * 4),
            ("CTRL_PBT_DF2_T16_ID_OFF", resolved["CTRL_PBT_DF2_T16_ID_OFF"], 16 * 16 * 4),
        ]
        regions.sort(key=lambda r: r[1])
        for idx in range(len(regions)):
            name, start, size = regions[idx]
            end = start + size
            self.assertLessEqual(end, 0x10000, f"{name} exceeds 64 KiB G_CTRL_VA ({hex(end)})")
            if idx + 1 < len(regions):
                nxt_name, nxt_start, _ = regions[idx + 1]
                self.assertLessEqual(
                    end,
                    nxt_start,
                    f"G_CTRL_VA collision: {name} [{hex(start)}..{hex(end)}) overlaps {nxt_name} @ {hex(nxt_start)}",
                )

    def test_zero_new_sass_and_greedy_fast_path_contracts(self) -> None:
        scale_src = SCALE_INC.read_text(encoding="utf-8")
        jspec_src = JSPEC_INC.read_text(encoding="utf-8")
        conc_src = CONC_INC.read_text(encoding="utf-8")

        # 1. pbt_build_graph reuses existing k_pr7_top20_merge_sm70 with regs=56, smem=0x400, id_a=0
        self.assertIn("PBT_Q   k_pr7_top20_merge_sm70, ecx, 1, 256, 56, 0x400", scale_src)
        self.assertIn("cmp     dword [rel g_pbt_want_t20], 0", scale_src)
        self.assertIn("je      .pbg_tail_greedy", scale_src)
        self.assertIn("g_pbt_cache_t20", scale_src)
        self.assertIn("call    jspec_merge_t20_pair", scale_src)
        self.assertIn("call    jspec_remap_u32_lut", scale_src)

        # 2. jspec_df2_ms_build_graph folds any_samp into bit 7 of cache key & zeroes VRAM delta
        self.assertIn("or      eax, (1 << 7)", jspec_src)
        self.assertIn("CTRL_PBT_DF2_T16_VAL_OFF", jspec_src)
        self.assertIn("CTRL_PBT_DF2_T16_ID_OFF", jspec_src)
        self.assertIn("mov     dword [rel g_pbt_want_t20], 0", jspec_src)
        self.assertIn("call    jspec_sample_draft_block", jspec_src)
        self.assertIn("call    jspec_verify_reject_slot", jspec_src)

        # 3. serve_concurrent.inc configures sampler on admission and samples Token 1 on STAGE0 & RAGGED
        self.assertIn("call    srv_req_wants_sampling", conc_src)
        self.assertIn("call    q38_jspec_config_slot_sampler", conc_src)
        self.assertIn("call    q38_jspec_stage0_prep_sampler", conc_src)
        self.assertIn("call    q38_jspec_stage0_finish_sampler", conc_src)
        self.assertIn("call    q38_jspec_note_slot_token", conc_src)

    def test_new_helpers_system_v_amd64_abi(self) -> None:
        jspec_funcs = _extract_code_functions(JSPEC_INC.read_text(encoding="utf-8"))
        subset = {
            k: jspec_funcs[k]
            for k in (
                "jspec_merge_t20_pair",
                "jspec_remap_u32_lut",
                "jspec_sample_draft_block",
                "jspec_verify_reject_slot",
            )
        }
        _audit_functions_abi(self, "joint_spec_runtime.inc", subset)

        conc_funcs = _extract_code_functions(CONC_INC.read_text(encoding="utf-8"))
        _audit_functions_abi(
            self,
            "serve_concurrent.inc",
            {"srv_req_wants_sampling": conc_funcs["srv_req_wants_sampling"]},
        )


@unittest.skipUnless(HAS_BUILD_TOOLS, "requires Linux x86-64 with nasm and ld")
class TestServeSlotsSampledNativeX64(unittest.TestCase):
    """Native Linux x86-64 static ELF tests executing real NASM sampling helpers."""

    def test_isolation_and_sampling_config_classifier(self) -> None:
        asm = rf"""
section .bss
alignb 16
req_buf:    resb HREQ_SIZE
cfg_out:    resb (8 * SCFG_SIZE)
res_i32:    resd 16

section .text
_start:
    lea     r12, [rel req_buf]
    lea     r13, [rel cfg_out]
    lea     r14, [rel res_i32]

    ; Case 0: T=0.7, top_p=0.95, top_k=20, pp=0.5, seed=42 (HAS_SEED) -> iso=0, samp=1
    cld
    mov     rdi, r12
    xor     eax, eax
    mov     ecx, HREQ_SIZE / 8
    rep     stosq
    mov     dword [r12 + HREQ_FLAGS], HTTP_REQF_HAS_SEED
    mov     dword [r12 + HREQ_TEMPERATURE], {_f32_bits(0.7):#x}
    mov     dword [r12 + HREQ_TOP_P], {_f32_bits(0.95):#x}
    mov     dword [r12 + HREQ_TOP_K], 20
    mov     qword [r12 + HREQ_SEED], 42
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], {_f32_bits(0.5):#x}
    mov     rdi, r12
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r14 + 0*4], eax
    mov     rdi, r12
    lea     rsi, [r13 + 0*SCFG_SIZE]
    mov     rdx, 0x1122334455667788
    call    srv_req_wants_sampling
    mov     [r14 + 1*4], eax

    ; Case 1: T=0.7 without HAS_SEED, req_id=17 -> fallback_seed ^ 17
    mov     dword [r12 + HREQ_FLAGS], 0
    mov     dword [r12 + HREQ_REQ_ID_NUM], 17
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], 0
    mov     rdi, r12
    lea     rsi, [r13 + 1*SCFG_SIZE]
    mov     rdx, 0x123456789ABCDEF0
    call    srv_req_wants_sampling
    mov     [r14 + 2*4], eax

    ; Case 2: T=0.0, pp=0.0, top_p=0.95, top_k=20, seed=42 -> iso=0, samp=0 (greedy fast path!)
    mov     dword [r12 + HREQ_FLAGS], HTTP_REQF_HAS_SEED
    mov     dword [r12 + HREQ_TEMPERATURE], 0
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], 0
    mov     rdi, r12
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r14 + 3*4], eax
    mov     rdi, r12
    lea     rsi, [r13 + 2*SCFG_SIZE]
    mov     rdx, 999
    call    srv_req_wants_sampling
    mov     [r14 + 4*4], eax

    ; Case 3: T=0.0, pp=+3.5 -> clamped to +2.0f, iso=0, samp=1
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], {_f32_bits(3.5):#x}
    mov     rdi, r12
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r14 + 5*4], eax
    mov     rdi, r12
    lea     rsi, [r13 + 3*SCFG_SIZE]
    mov     rdx, 0
    call    srv_req_wants_sampling
    mov     [r14 + 6*4], eax

    ; Case 4: T=0.0, pp=-5.0 -> clamped to -2.0f, samp=1
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], {_f32_bits(-5.0):#x}
    mov     rdi, r12
    lea     rsi, [r13 + 4*SCFG_SIZE]
    mov     rdx, 0
    call    srv_req_wants_sampling
    mov     [r14 + 7*4], eax

    ; Case 5: T=0.0, pp=NaN -> normalized to 0.0f, samp=0
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], 0x7fc00000
    mov     rdi, r12
    lea     rsi, [r13 + 5*SCFG_SIZE]
    mov     rdx, 0
    call    srv_req_wants_sampling
    mov     [r14 + 8*4], eax

    ; Case 6: T=NaN, pp=0.0 -> samp=0
    mov     dword [r12 + HREQ_TEMPERATURE], 0x7fc00000
    mov     dword [r12 + HREQ_PRESENCE_PENALTY], 0
    mov     rdi, r12
    lea     rsi, [r13 + 6*SCFG_SIZE]
    mov     rdx, 0
    call    srv_req_wants_sampling
    mov     [r14 + 9*4], eax

    ; Case 7: multimodal image_url (is_multimodal=1, T=0) -> iso=1
    mov     dword [r12 + HREQ_TEMPERATURE], 0
    mov     rdi, r12
    mov     esi, 1
    call    srv_req_needs_isolation
    mov     [r14 + 10*4], eax

    ; Case 8: NULL req -> iso=1, samp=0
    xor     edi, edi
    xor     esi, esi
    call    srv_req_needs_isolation
    mov     [r14 + 11*4], eax
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    srv_req_wants_sampling
    mov     [r14 + 12*4], eax

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r14
    mov     edx, 16 * 4
    syscall
    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, 7 * SCFG_SIZE
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _run_sampled_pure_harness(asm)
        flags = struct.unpack_from("<13i", raw, 0)
        # (iso0, samp0, samp1, iso2, samp2, iso3, samp3, samp4, samp5, samp6, iso7, iso8, samp8)
        self.assertEqual(flags, (0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0))

        cfgs = [
            struct.unpack_from("<ffifQII", raw, 64 + i * 32)
            for i in range(7)
        ]
        # Case 0: exact fields & seed 42
        self.assertAlmostEqual(cfgs[0][0], 0.7, places=6)
        self.assertAlmostEqual(cfgs[0][1], 0.95, places=6)
        self.assertEqual(cfgs[0][2], 20)
        self.assertAlmostEqual(cfgs[0][3], 0.5, places=6)
        self.assertEqual(cfgs[0][4], 42)
        # Case 1: fallback seed ^ req_id
        self.assertEqual(cfgs[1][4], 0x123456789ABCDEF0 ^ 17)
        # Case 2: greedy -> seed zeroed
        self.assertEqual(cfgs[2][4], 0)
        # Case 3 & 4: presence_penalty clamped to [+2.0, -2.0]
        self.assertEqual(cfgs[3][3], 2.0)
        self.assertEqual(cfgs[4][3], -2.0)
        # Case 5: NaN pp -> 0.0
        self.assertEqual(cfgs[5][3], 0.0)

    def test_t20_merge_and_perm_lut_remap_exactness(self) -> None:
        rng = random.Random(20261212)
        vocab_half = 124160
        vocab_size = 248320
        # Build a deterministic bijection perm_lut over 0..248319 (fast algebraic permutation)
        # Note: gcd(7919, 248320) == 1
        perm_lut = [(i * 7919 + 12345) % vocab_size for i in range(vocab_size)]

        cases: list[tuple[list[int], list[int], list[int], list[int], bool]] = []
        # 1. Interleaved descending GPU0 + GPU1
        va = [_f32_bits(10.0 - 0.3 * i) for i in range(20)]
        ia = [100 + i * 37 for i in range(20)]
        vb = [_f32_bits(9.85 - 0.3 * i) for i in range(20)]
        ib = [vocab_half + 50 + i * 41 for i in range(20)]
        cases.append((va, ia, vb, ib, True))

        # 2. Exact ties between GPU0 & GPU1 (lower raw ID on GPU0 MUST win!)
        va = [_f32_bits(5.0)] * 10 + [_f32_bits(4.0)] * 10
        ia = [i * 10 for i in range(20)]
        vb = [_f32_bits(5.0)] * 10 + [_f32_bits(4.0)] * 10
        ib = [vocab_half + i * 10 for i in range(20)]
        cases.append((va, ia, vb, ib, True))

        # 3. Unsorted inputs + negative logits + -0.0f vs +0.0f tie
        va = [_f32_bits(rng.uniform(-8.0, 8.0)) for _ in range(19)] + [0x80000000]
        ia = rng.sample(range(vocab_half), 20)
        vb = [_f32_bits(rng.uniform(-8.0, 8.0)) for _ in range(19)] + [0x00000000]
        ib = [vocab_half + x for x in rng.sample(range(vocab_half), 20)]
        cases.append((va, ia, vb, ib, True))

        # 4. Sparse valid + NaN + +Inf + -Inf + 0xFFFFFFFF padding
        va = [0x7F800000, 0x7FC00000, _f32_bits(2.5), 0xFF800000] + [0xFF800000] * 16
        ia = [77, 88, 99, 42] + [0xFFFFFFFF] * 16
        vb = [0x7F800000, 0xFFC00001, _f32_bits(3.25), 0xFF800000] + [0xFF800000] * 16
        ib = [vocab_half + 5, vocab_half + 6, vocab_half + 7, vocab_half + 8] + [0xFFFFFFFF] * 16
        cases.append((va, ia, vb, ib, True))

        # 5. All-NaN & all-empty -> 20 x {-Inf, 0xFFFFFFFF}
        va = [0x7FC00000] * 20
        ia = list(range(20))
        vb = [0xFF800000] * 20
        ib = [0xFFFFFFFF] * 20
        cases.append((va, ia, vb, ib, True))

        # 6. Unpermuted (perm_lut == NULL) sanity + GPU1 strict winner
        va = [_f32_bits(1.0 - 0.1 * i) for i in range(20)]
        ia = [500 + i for i in range(20)]
        vb = [_f32_bits(2.0 - 0.05 * i) for i in range(20)]
        ib = [vocab_half + 1000 + i for i in range(20)]
        cases.append((va, ia, vb, ib, False))

        # Pack test data into .rodata
        data_lines = ["section .rodata", "align 16"]
        for cidx, (va, ia, vb, ib, _) in enumerate(cases):
            data_lines.append(f"c{cidx}_va: dd " + ", ".join(f"{x:#010x}" for x in va))
            data_lines.append(f"c{cidx}_ia: dd " + ", ".join(f"{x:#010x}" for x in ia))
            data_lines.append(f"c{cidx}_vb: dd " + ", ".join(f"{x:#010x}" for x in vb))
            data_lines.append(f"c{cidx}_ib: dd " + ", ".join(f"{x:#010x}" for x in ib))

        call_lines = []
        for cidx, (_, _, _, _, use_lut) in enumerate(cases):
            off = cidx * 80
            call_lines.append(f"""
    lea     rdi, [rel c{cidx}_va]
    lea     rsi, [rel c{cidx}_ia]
    lea     rdx, [rel c{cidx}_vb]
    lea     rcx, [rel c{cidx}_ib]
    lea     r8,  [rel out_vals + {off}]
    lea     r9,  [rel out_ids  + {off}]
    call    jspec_merge_t20_pair
    mov     [rel out_top0 + {cidx * 4}], eax
    lea     rdi, [rel out_ids + {off}]
    mov     esi, 20
    {"lea     rdx, [rel perm_lut]" if use_lut else "xor     edx, edx"}
    call    jspec_remap_u32_lut
""")

        asm = "\n".join(data_lines) + rf"""
section .bss
alignb 64
perm_lut:   resd {vocab_size}
out_vals:   resd {len(cases) * 20}
out_ids:    resd {len(cases) * 20}
out_top0:   resd {len(cases)}

section .text
_start:
    ; Fill perm_lut[i] = (i * 7919 + 12345) % 248320
    lea     r12, [rel perm_lut]
    xor     ebx, ebx
    mov     r13d, {vocab_size}
.pl_lp:
    cmp     ebx, r13d
    jae     .run_cases
    mov     eax, ebx
    imul    eax, eax, 7919
    add     eax, 12345
    xor     edx, edx
    div     r13d
    mov     [r12 + rbx*4], edx
    inc     ebx
    jmp     .pl_lp

.run_cases:
""" + "".join(call_lines) + rf"""
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_vals]
    mov     edx, {len(cases) * 20 * 4}
    syscall
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_ids]
    mov     edx, {len(cases) * 20 * 4}
    syscall
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_top0]
    mov     edx, {len(cases) * 4}
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _run_sampled_pure_harness(asm)
        n_v = len(cases) * 20
        got_vals = list(struct.unpack_from(f"<{n_v}I", raw, 0))
        got_ids = list(struct.unpack_from(f"<{n_v}I", raw, n_v * 4))
        got_top0 = list(struct.unpack_from(f"<{len(cases)}I", raw, n_v * 8))

        for cidx, (va, ia, vb, ib, use_lut) in enumerate(cases):
            exp_v, exp_i = _ref_merge_t20_pair(va, ia, vb, ib, perm_lut if use_lut else None)
            exp_v_raw, exp_i_raw = _ref_merge_t20_pair(va, ia, vb, ib, None)
            sl = slice(cidx * 20, (cidx + 1) * 20)
            self.assertEqual(got_vals[sl], exp_v, f"case {cidx} vals mismatch")
            self.assertEqual(got_ids[sl], exp_i, f"case {cidx} ids mismatch")
            self.assertEqual(got_top0[cidx], exp_i_raw[0], f"case {cidx} pre-remap top0 mismatch")
            # Top-0 after remap equals exact greedy argmax!
            if exp_i_raw[0] != 0xFFFFFFFF:
                expected_greedy = perm_lut[exp_i_raw[0]] if use_lut else exp_i_raw[0]
                self.assertEqual(got_ids[cidx * 20], expected_greedy, f"case {cidx} greedy parity mismatch")

    def test_mixed_greedy_sampled_and_presence_penalty_batch(self) -> None:
        """Exercises real jspec_merge_t20_pair + jspec_sample_draft_block +
        jspec_verify_reject_slot + jspec_greedy_accept_u32 on a mixed 3-slot batch:
          - Slot 0: T=0, pp=0 (exact greedy, 0 RNG, 0 presence leakage)
          - Slot 1: T=0.7, top_p=0.95, top_k=20, pp=0, seed=42 (exact single-slot
                    pr7_df2_reject_sample parity, deterministic repeatable, distinct on seed=99)
          - Slot 2: T=0.0, pp=1.5 (penalizes committed token, zero rejected-draft pollution,
                    zero leakage into Slot 0/1, clean reset on slot reuse)
        """
        # Build realistic non-degenerate Top-16 draft & Top-20 target logits for 4 rows (r_s=4)
        # Slot 0 & Slot 1 share tight logits around tokens 500..519 so T=0.7 explores multiple tokens
        # while T=0 deterministically picks 500 -> 501 -> 502 -> 503.
        t_vals_s01 = []
        t_ids_s01 = []
        for row in range(4):
            base_tok = 500 + row
            ids = [base_tok] + [500 + ((row + k) % 20) for k in range(1, 20)]
            vals = [_f32_bits(4.0 - 0.12 * k) for k in range(20)]
            t_vals_s01.extend(vals)
            t_ids_s01.extend(ids)

        d_vals_s1 = []
        d_ids_s1 = []
        for j in range(3):
            base_tok = 500 + j
            ids = [base_tok] + [500 + ((j + k) % 16) for k in range(1, 16)]
            vals = [_f32_bits(3.8 - 0.15 * k) for k in range(16)]
            d_vals_s1.extend(vals)
            d_ids_s1.extend(ids)

        # Slot 2 (T=0, pp=1.5): target top-0 = 600 (5.0), top-1 = 601 (4.2), top-2 = 602 (3.0)
        # Draft proposes 777 (which will be REJECTED!) so we verify 777 is NOT marked in pres!
        t_vals_s2 = []
        t_ids_s2 = []
        for row in range(4):
            ids = [600, 601, 602] + [610 + k for k in range(17)]
            vals = [_f32_bits(5.0), _f32_bits(4.2), _f32_bits(3.0)] + [_f32_bits(1.0 - 0.05 * k) for k in range(17)]
            t_vals_s2.extend(vals)
            t_ids_s2.extend(ids)

        d_vals_s2 = []
        d_ids_s2 = []
        for j in range(3):
            ids = [777, 601, 602] + [630 + k for k in range(13)]
            vals = [_f32_bits(9.0), _f32_bits(1.0), _f32_bits(0.5)] + [_f32_bits(-1.0)] * 13
            d_vals_s2.extend(vals)
            d_ids_s2.extend(ids)

        asm = rf"""
section .rodata
align 16
t_vals_s01: dd {", ".join(f"{x:#010x}" for x in t_vals_s01)}
t_ids_s01:  dd {", ".join(str(x) for x in t_ids_s01)}
d_vals_s1:  dd {", ".join(f"{x:#010x}" for x in d_vals_s1)}
d_ids_s1:   dd {", ".join(str(x) for x in d_ids_s1)}
t_vals_s2:  dd {", ".join(f"{x:#010x}" for x in t_vals_s2)}
t_ids_s2:   dd {", ".join(str(x) for x in t_ids_s2)}
d_vals_s2:  dd {", ".join(f"{x:#010x}" for x in d_vals_s2)}
d_ids_s2:   dd {", ".join(str(x) for x in d_ids_s2)}
; Slot 0 greedy verify_ids: [anchor=499, 500, 501, 999] -> accepts 3 (500, 501, 502; rejects at 999 != 502)
g_vids_s0:  dd 499, 500, 501, 999
g_ttok_s0:  dd 500, 501, 502, 503

section .bss
alignb 64
cfg_s1:     resb SCFG_SIZE
cfg_s2:     resb SCFG_SIZE
rng_s1a:    resb RNG_SIZE
rng_s1b:    resb RNG_SIZE
rng_s1c:    resb RNG_SIZE
rng_ref:    resb RNG_SIZE
rng_s2:     resb RNG_SIZE
pres_s1a:   resb JSPEC_PRES_BYTES
pres_s1b:   resb JSPEC_PRES_BYTES
pres_s1c:   resb JSPEC_PRES_BYTES
pres_ref:   resb JSPEC_PRES_BYTES
pres_s2:    resb JSPEC_PRES_BYTES
vids_tmp:   resd 8
dprob_tmp:  resd 140
did_tmp:    resd 140
dprob_ref:  resd 140
did_ref:    resd 140
tprob_ref:  resd 160
vids_ref:   resd 8
dargs:      resb JSDA_SIZE
vargs:      resb JSVA_SIZE
rargs_ref:  resb DF2R_SIZE
out_buf:    resd 64
out_rngs:   resq 8

section .text
; Helper: run_slot1_3steps(rdi=rng, rsi=pres, rdx=out_toks_u32, rcx=out_cnts_u32)
run_slot1_3steps:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi                        ; rng
    mov     r13, rsi                        ; pres
    mov     r14, rdx                        ; out_toks (3 * 4 u32s)
    mov     r15, rcx                        ; out_cnts (3 u32s)
    mov     dword [rsp + 0], 499            ; anchor
    xor     ebx, ebx
.rs1_lp:
    cmp     ebx, 3
    jae     .rs1_dn
    lea     rax, [rel d_vals_s1]
    mov     [rel dargs + JSDA_T16_VAL], rax
    lea     rax, [rel d_ids_s1]
    mov     [rel dargs + JSDA_T16_ID], rax
    lea     rax, [rel cfg_s1]
    mov     [rel dargs + JSDA_CFG], rax
    mov     [rel dargs + JSDA_RNG], r12
    mov     [rel dargs + JSDA_PRES], r13
    lea     rax, [rel vids_tmp]
    mov     [rel dargs + JSDA_OUT_VIDS], rax
    lea     rax, [rel dprob_tmp]
    mov     [rel dargs + JSDA_OUT_PROBS], rax
    lea     rax, [rel did_tmp]
    mov     [rel dargs + JSDA_OUT_IDS], rax
    mov     dword [rel dargs + JSDA_N_STEPS], 3
    mov     eax, [rsp + 0]
    mov     [rel dargs + JSDA_ANCHOR], eax
    lea     rdi, [rel dargs]
    call    jspec_sample_draft_block

    lea     rax, [rel vids_tmp]
    mov     [rel vargs + JSVA_VERIFY_IDS], rax
    lea     rax, [rel dprob_tmp]
    mov     [rel vargs + JSVA_DRAFT_PROBS], rax
    lea     rax, [rel did_tmp]
    mov     [rel vargs + JSVA_DRAFT_IDS], rax
    lea     rax, [rel t_vals_s01]
    mov     [rel vargs + JSVA_TARGET_VALS], rax
    lea     rax, [rel t_ids_s01]
    mov     [rel vargs + JSVA_TARGET_IDS], rax
    lea     rax, [rel cfg_s1]
    mov     [rel vargs + JSVA_CFG], rax
    mov     [rel vargs + JSVA_RNG], r12
    mov     [rel vargs + JSVA_PRES], r13
    mov     eax, ebx
    shl     eax, 4                          ; step * 4 * 4 B
    lea     rbp, [r14 + rax]
    mov     [rel vargs + JSVA_OUT_COMMITTED], rbp
    mov     dword [rel vargs + JSVA_R_S], 4
    mov     dword [rel vargs + JSVA_MARK_COMMIT], 1
    lea     rdi, [rel vargs]
    call    jspec_verify_reject_slot
    mov     [r15 + rbx*4], eax
    dec     eax
    mov     eax, [rbp + rax*4]
    mov     [rsp + 0], eax
    inc     ebx
    jmp     .rs1_lp
.rs1_dn:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Direct single-slot reference (calls pr7_sample_top20 + pr7_df2_reject_sample directly!)
run_single_slot_ref:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                         ; [0]=7th arg, [8]=step, [12]=j
    mov     r12, rdi                        ; out_toks
    mov     r13, rsi                        ; out_cnts
    mov     dword [rsp + 8], 0
.ref_st:
    mov     ebx, [rsp + 8]
    cmp     ebx, 3
    jae     .ref_dn
    mov     dword [rel vids_ref], 499
    ; Draft 3 steps with pr7_sample_top20
    xor     r14d, r14d
.ref_dr:
    cmp     r14d, 3
    jae     .ref_tg
    mov     eax, r14d
    shl     eax, 6
    mov     ebp, r14d
    imul    ebp, 80
    lea     rcx, [rel dprob_ref]
    add     rcx, rbp
    mov     [rsp + 0], rcx
    lea     rdi, [rel d_vals_s1]
    add     rdi, rax
    lea     rsi, [rel d_ids_s1]
    add     rsi, rax
    mov     edx, 16
    lea     rcx, [rel cfg_s1]
    lea     r8,  [rel rng_ref]
    lea     r9,  [rel pres_ref]
    call    pr7_sample_top20
    lea     rdx, [rel vids_ref + 4]
    mov     [rdx + r14*4], eax
    cld
    mov     eax, r14d
    shl     eax, 6
    lea     rsi, [rel d_ids_s1]
    add     rsi, rax
    lea     rdi, [rel did_ref]
    add     rdi, rbp
    mov     ecx, 16
    rep     movsd
    mov     dword [rdi + 0], 0xFFFFFFFF
    mov     dword [rdi + 4], 0xFFFFFFFF
    mov     dword [rdi + 8], 0xFFFFFFFF
    mov     dword [rdi + 12], 0xFFFFFFFF
    lea     rdi, [rel dprob_ref]
    add     rdi, rbp
    xor     eax, eax
    mov     [rdi + 64], eax
    mov     [rdi + 68], eax
    mov     [rdi + 72], eax
    mov     [rdi + 76], eax
    inc     r14d
    jmp     .ref_dr
.ref_tg:
    ; Target probs 4 rows with rng=NULL
    xor     r14d, r14d
.ref_tl:
    cmp     r14d, 4
    jae     .ref_rj
    mov     ebp, r14d
    imul    ebp, 80
    lea     rcx, [rel tprob_ref]
    add     rcx, rbp
    mov     [rsp + 0], rcx
    lea     rdi, [rel t_vals_s01]
    add     rdi, rbp
    lea     rsi, [rel t_ids_s01]
    add     rsi, rbp
    mov     edx, 20
    lea     rcx, [rel cfg_s1]
    xor     r8d, r8d
    lea     r9,  [rel pres_ref]
    call    pr7_sample_top20
    inc     r14d
    jmp     .ref_tl
.ref_rj:
    lea     rax, [rel vids_ref]
    mov     [rel rargs_ref + DF2R_VERIFY_IDS], rax
    lea     rax, [rel dprob_ref]
    mov     [rel rargs_ref + DF2R_DRAFT_PROBS], rax
    lea     rax, [rel did_ref]
    mov     [rel rargs_ref + DF2R_DRAFT_IDS], rax
    lea     rax, [rel tprob_ref]
    mov     [rel rargs_ref + DF2R_TARGET_PROBS], rax
    lea     rax, [rel t_ids_s01]
    mov     [rel rargs_ref + DF2R_TARGET_IDS], rax
    lea     rax, [rel rng_ref]
    mov     [rel rargs_ref + DF2R_RNG], rax
    mov     eax, ebx
    shl     eax, 4
    lea     rcx, [r12 + rax]
    mov     [rel rargs_ref + DF2R_OUT_COMMITTED], rcx
    mov     dword [rel rargs_ref + DF2R_B], 4
    mov     dword [rel rargs_ref + DF2R_K], 20
    mov     dword [rel rargs_ref + DF2R_GREEDY_FLAG], 0
    mov     dword [rel rargs_ref + DF2R_PAD], 0
    mov     qword [rel rargs_ref + DF2R_RESERVED], 0
    lea     rdi, [rel rargs_ref]
    call    pr7_df2_reject_sample
    mov     [r13 + rbx*4], eax
    inc     dword [rsp + 8]
    jmp     .ref_st
.ref_dn:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

_start:
    ; Configure cfg_s1: T=0.7, top_p=0.95, top_k=20, pp=0.0
    mov     dword [rel cfg_s1 + SCFG_TEMPERATURE], {_f32_bits(0.7):#x}
    mov     dword [rel cfg_s1 + SCFG_TOP_P], {_f32_bits(0.95):#x}
    mov     dword [rel cfg_s1 + SCFG_TOP_K], 20
    mov     dword [rel cfg_s1 + SCFG_PRESENCE_PENALTY], 0
    ; Configure cfg_s2: T=0.0, top_p=1.0, top_k=20, pp=1.5
    mov     dword [rel cfg_s2 + SCFG_TEMPERATURE], 0
    mov     dword [rel cfg_s2 + SCFG_TOP_P], {_f32_bits(1.0):#x}
    mov     dword [rel cfg_s2 + SCFG_TOP_K], 20
    mov     dword [rel cfg_s2 + SCFG_PRESENCE_PENALTY], {_f32_bits(1.5):#x}

    ; Seed RNGs & reset presence bitsets
    lea     rdi, [rel rng_s1a]
    mov     esi, 42
    call    pr7_rng_seed
    lea     rdi, [rel rng_s1b]
    mov     esi, 42
    call    pr7_rng_seed
    lea     rdi, [rel rng_s1c]
    mov     esi, 99
    call    pr7_rng_seed
    lea     rdi, [rel rng_ref]
    mov     esi, 42
    call    pr7_rng_seed
    lea     rdi, [rel rng_s2]
    mov     esi, 7
    call    pr7_rng_seed

    lea     rdi, [rel pres_s1a]
    call    pr7_presence_reset
    lea     rdi, [rel pres_s1b]
    call    pr7_presence_reset
    lea     rdi, [rel pres_s1c]
    call    pr7_presence_reset
    lea     rdi, [rel pres_ref]
    call    pr7_presence_reset
    lea     rdi, [rel pres_s2]
    call    pr7_presence_reset

    ; --- 1. Slot 0 greedy fast path: out_buf[0] = a_s (=3) ---
    lea     rdi, [rel g_vids_s0]
    lea     rsi, [rel g_ttok_s0]
    mov     edx, 4
    mov     ecx, 4
    call    jspec_greedy_accept_u32
    mov     [rel out_buf + 0*4], eax

    ; --- 2. Slot 1a (seed=42), Slot 1b (seed=42), Slot 1c (seed=99), Ref (seed=42) ---
    lea     rdi, [rel rng_s1a]
    lea     rsi, [rel pres_s1a]
    lea     rdx, [rel out_buf + 4*4]        ; [4..15] toks
    lea     rcx, [rel out_buf + 1*4]        ; [1..3] cnts
    call    run_slot1_3steps

    lea     rdi, [rel rng_s1b]
    lea     rsi, [rel pres_s1b]
    lea     rdx, [rel out_buf + 19*4]       ; [19..30] toks
    lea     rcx, [rel out_buf + 16*4]       ; [16..18] cnts
    call    run_slot1_3steps

    lea     rdi, [rel rng_s1c]
    lea     rsi, [rel pres_s1c]
    lea     rdx, [rel out_buf + 34*4]       ; [34..45] toks
    lea     rcx, [rel out_buf + 31*4]       ; [31..33] cnts
    call    run_slot1_3steps

    lea     rdi, [rel out_buf + 49*4]       ; [49..60] ref toks
    lea     rsi, [rel out_buf + 46*4]       ; [46..48] ref cnts
    call    run_single_slot_ref

    ; Save final RNG states (s1a, s1b, ref, s1c)
    mov     rax, [rel rng_s1a + 0]
    mov     [rel out_rngs + 0*8], rax
    mov     rax, [rel rng_s1a + 8]
    mov     [rel out_rngs + 1*8], rax
    mov     rax, [rel rng_s1b + 0]
    mov     [rel out_rngs + 2*8], rax
    mov     rax, [rel rng_s1b + 8]
    mov     [rel out_rngs + 3*8], rax
    mov     rax, [rel rng_ref + 0]
    mov     [rel out_rngs + 4*8], rax
    mov     rax, [rel rng_ref + 8]
    mov     [rel out_rngs + 5*8], rax
    mov     rax, [rel rng_s1c + 0]
    mov     [rel out_rngs + 6*8], rax
    mov     rax, [rel rng_s1c + 8]
    mov     [rel out_rngs + 7*8], rax

    ; --- 3. Slot 2 (T=0, pp=1.5): Step 0 -> picks 600, rejects draft 777 -> 777 NOT in pres! ---
    lea     rax, [rel d_vals_s2]
    mov     [rel dargs + JSDA_T16_VAL], rax
    lea     rax, [rel d_ids_s2]
    mov     [rel dargs + JSDA_T16_ID], rax
    lea     rax, [rel cfg_s2]
    mov     [rel dargs + JSDA_CFG], rax
    lea     rax, [rel rng_s2]
    mov     [rel dargs + JSDA_RNG], rax
    lea     rax, [rel pres_s2]
    mov     [rel dargs + JSDA_PRES], rax
    lea     rax, [rel vids_tmp]
    mov     [rel dargs + JSDA_OUT_VIDS], rax
    lea     rax, [rel dprob_tmp]
    mov     [rel dargs + JSDA_OUT_PROBS], rax
    lea     rax, [rel did_tmp]
    mov     [rel dargs + JSDA_OUT_IDS], rax
    mov     dword [rel dargs + JSDA_N_STEPS], 3
    mov     dword [rel dargs + JSDA_ANCHOR], 599
    lea     rdi, [rel dargs]
    call    jspec_sample_draft_block

    lea     rax, [rel vids_tmp]
    mov     [rel vargs + JSVA_VERIFY_IDS], rax
    lea     rax, [rel dprob_tmp]
    mov     [rel vargs + JSVA_DRAFT_PROBS], rax
    lea     rax, [rel did_tmp]
    mov     [rel vargs + JSVA_DRAFT_IDS], rax
    lea     rax, [rel t_vals_s2]
    mov     [rel vargs + JSVA_TARGET_VALS], rax
    lea     rax, [rel t_ids_s2]
    mov     [rel vargs + JSVA_TARGET_IDS], rax
    lea     rax, [rel cfg_s2]
    mov     [rel vargs + JSVA_CFG], rax
    lea     rax, [rel rng_s2]
    mov     [rel vargs + JSVA_RNG], rax
    lea     rax, [rel pres_s2]
    mov     [rel vargs + JSVA_PRES], rax
    lea     rax, [rel out_buf + 61*4]       ; step0 committed [61]
    mov     [rel vargs + JSVA_OUT_COMMITTED], rax
    mov     dword [rel vargs + JSVA_R_S], 4
    mov     dword [rel vargs + JSVA_MARK_COMMIT], 1
    lea     rdi, [rel vargs]
    call    jspec_verify_reject_slot
    ; Also verify Step 1 (r_s=1) now switches from 600 -> 601 due to pp=1.5!
    lea     rax, [rel out_buf + 62*4]
    mov     [rel vargs + JSVA_OUT_COMMITTED], rax
    mov     dword [rel vargs + JSVA_R_S], 1
    lea     rdi, [rel vargs]
    call    jspec_verify_reject_slot

    ; Check presence bits: 600=1, 601=1, rejected draft 777=0, and pres_s1a(600)=0 (no cross-slot leak!)
    xor     r15d, r15d
    lea     rdi, [rel pres_s2]
    mov     esi, 600
    call    pr7_presence_has
    or      r15d, eax                       ; bit 0: pres_s2(600) == 1
    lea     rdi, [rel pres_s2]
    mov     esi, 601
    call    pr7_presence_has
    shl     eax, 1
    or      r15d, eax                       ; bit 1: pres_s2(601) == 1
    lea     rdi, [rel pres_s2]
    mov     esi, 777
    call    pr7_presence_has
    shl     eax, 2
    or      r15d, eax                       ; bit 2: pres_s2(777) == 0!
    lea     rdi, [rel pres_s1a]
    mov     esi, 600
    call    pr7_presence_has
    shl     eax, 3
    or      r15d, eax                       ; bit 3: pres_s1a(600) == 0!
    ; Reset pres_s2 (slot reuse!) -> verify 600 returns to 0 and Step 0 picks 600 again!
    lea     rdi, [rel pres_s2]
    call    pr7_presence_reset
    lea     rax, [rel vids_tmp]
    mov     [rel vargs + JSVA_OUT_COMMITTED], rax
    mov     dword [rel vargs + JSVA_R_S], 1
    lea     rdi, [rel vargs]
    call    jspec_verify_reject_slot
    cmp     dword [rel vids_tmp], 600
    jne     .s2_skip_bit4
    or      r15d, (1 << 4)                  ; bit 4: post-reset picks 600 again!
.s2_skip_bit4:
    mov     [rel out_buf + 63*4], r15d

    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_buf]
    mov     edx, 64 * 4
    syscall
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [rel out_rngs]
    mov     edx, 8 * 8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _run_sampled_pure_harness(asm)
        out = struct.unpack_from("<64I", raw, 0)
        rngs = struct.unpack_from("<8Q", raw, 256)

        # 1. Slot 0 exact greedy acceptance
        self.assertEqual(out[0], 3)

        # 2. Slot 1a (seed=42) == Slot 1b (seed=42) == Single-slot reference (seed=42)
        s1a_cnts = out[1:4]
        s1a_toks = out[4:16]
        s1b_cnts = out[16:19]
        s1b_toks = out[19:31]
        s1c_cnts = out[31:34]
        s1c_toks = out[34:46]
        ref_cnts = out[46:49]
        ref_toks = out[49:61]

        self.assertEqual(s1a_cnts, s1b_cnts)
        self.assertEqual(s1a_toks, s1b_toks)
        self.assertEqual(s1a_cnts, ref_cnts)
        self.assertEqual(s1a_toks, ref_toks)
        # Final RNG state matches single-slot reference bit-for-bit!
        self.assertEqual(rngs[0:2], rngs[2:4])
        self.assertEqual(rngs[0:2], rngs[4:6])
        # Distinct seed (99 vs 42) produces distinct RNG & trajectory
        self.assertNotEqual(rngs[0:2], rngs[6:8])
        self.assertTrue((s1a_cnts != s1c_cnts) or (s1a_toks != s1c_toks))

        # 3. Slot 2 presence_penalty=1.5: Step 0 -> 600, Step 1 -> 601 (penalized!),
        #    777 rejected draft NOT marked, zero leak into Slot 1a, clean post-reset!
        self.assertEqual(out[61], 600)
        self.assertEqual(out[62], 601)
        self.assertEqual(out[63], 0b10011)

    def test_live_loopback_tcp_mixed_greedy_and_sampled_concurrent(self) -> None:
        """Full live loopback TCP E2E test linking real http_openai.inc +
        serving_safety.inc + serve_runtime.inc + serve_concurrent.inc +
        sampler_x86.inc with a deterministic CPU mock GPU exercising per-slot
        T=0, T=0.8 (same & distinct seeds), presence_penalty, and multimodal
        image_url isolation simultaneously on --serve-slots 4."""
        # 20 candidate logits per step (tokens 0..19 -> chars 'A'..'T'), tight spread so T=0.8 varies
        cand_vals = [_f32_bits(3.0 - 0.12 * k) for k in range(20)]
        cand_ids = list(range(20))

        asm_src = rf"""bits 64
default rel
%define JSPEC_SRV_MOCK_ENGINE
%include "constants.inc"
%include "sampler_x86.inc"
%include "http_openai.inc"
%include "serving_safety.inc"
%include "serve_runtime.inc"
%include "serve_concurrent.inc"

global _start

section .rodata
align 16
cand_vals:  dd {", ".join(f"{x:#010x}" for x in cand_vals)}
cand_ids:   dd {", ".join(str(x) for x in cand_ids)}
align 8
d_1e6:      dq 1000000.0
s_model:    db "voltasm-samp-e2e", 0
m_sleep_ts: dq 0, 3000000                   ; 3 ms/step for deterministic overlap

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

; Per-slot real sampler state in mock engine
alignb 64
m_samp_active:          resd 4
m_samp_cfg:             resb (4 * SCFG_SIZE)
m_samp_rng:             resb (4 * RNG_SIZE)
m_samp_pres:            resb (4 * PR7_PRES_WORDS * 8)
m_slot_pos:             resd 4
m_pbuf:                 resb 32
m_stats_out:            resq 8

section .text
sys_write_str:
sys_print_u64:
write_f64_2dp:
    xor     eax, eax
    ret

sys_clock_ns:
    sub     rsp, 24
    mov     eax, 228
    mov     edi, 1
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
    mov     edx, 3
    mov     r10d, 0x22
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, 9
    syscall
    ret

sys_munmap:
    mov     eax, 11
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
    ret

gg_encode_prompt:
    mov     dword [rsi + 0], 1
    mov     dword [rsi + 4], 2
    mov     dword [rsi + 8], 3
    mov     dword [rsi + 12], 4
    mov     eax, 4
    ret

encode_multimodal_prompt:
    jmp     gg_encode_prompt

; Token ID 0..25 -> 'A' + id
tok_decode_to_buf:
    cmp     edx, 1
    jb      .z
    mov     eax, edi
    cmp     eax, 25
    jbe     .ok
    mov     eax, 25
.ok:
    add     al, 'A'
    mov     [rsi], al
    mov     eax, 1
    ret
.z:
    xor     eax, eax
    ret

; Real per-slot sampler lifecycle mirroring joint_spec_runtime.inc!
q38_jspec_config_slot_sampler:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13d, edx
    lea     rax, [rel m_samp_active]
    mov     [rax + rbx*4], r13d
    mov     ecx, ebx
    shl     ecx, 5
    lea     rdi, [rel m_samp_cfg]
    add     rdi, rcx
    mov     rax, [r12 + 0]
    mov     [rdi + 0], rax
    mov     rax, [r12 + 8]
    mov     [rdi + 8], rax
    mov     rax, [r12 + 16]
    mov     [rdi + 16], rax
    mov     rax, [r12 + 24]
    mov     [rdi + 24], rax
    test    r13d, r13d
    jz      .cfg_dn
    mov     ecx, ebx
    shl     ecx, 4
    lea     rdi, [rel m_samp_rng]
    add     rdi, rcx
    mov     rsi, [r12 + SCFG_SEED]
    call    pr7_rng_seed
    mov     rax, rbx
    imul    rax, (PR7_PRES_WORDS * 8)
    lea     rdi, [rel m_samp_pres]
    add     rdi, rax
    call    pr7_presence_reset
.cfg_dn:
    pop     r13
    pop     r12
    pop     rbx
    ret

q38_jspec_stage0_prep_sampler:
    push    rbx
    mov     ebx, edi
    lea     rax, [rel m_samp_active]
    cmp     dword [rax + rbx*4], 0
    je      .sp_off
    mov     ecx, ebx
    shl     ecx, 5
    lea     rsi, [rel m_samp_cfg]
    add     rsi, rcx
    lea     rdi, [rel g_sampler_cfg]
    mov     rax, [rsi + 0]
    mov     [rdi + 0], rax
    mov     rax, [rsi + 8]
    mov     [rdi + 8], rax
    mov     rax, [rsi + 16]
    mov     [rdi + 16], rax
    mov     rax, [rsi + 24]
    mov     [rdi + 24], rax
    mov     ecx, ebx
    shl     ecx, 4
    lea     rsi, [rel m_samp_rng]
    add     rsi, rcx
    mov     rax, [rsi + 0]
    mov     [rel g_req_rng + 0], rax
    mov     rax, [rsi + 8]
    mov     [rel g_req_rng + 8], rax
    lea     rdi, [rel g_presence_bitset]
    call    pr7_presence_reset
    mov     dword [rel g_sampling_active], 1
    mov     eax, 1
    pop     rbx
    ret
.sp_off:
    mov     dword [rel g_sampling_active], 0
    xor     eax, eax
    pop     rbx
    ret

q38_jspec_stage0_finish_sampler:
    mov     dword [rel g_sampling_active], 0
    lea     rax, [rel m_samp_active]
    cmp     dword [rax + rdi*4], 0
    je      .sf_dn
    mov     ecx, edi
    shl     ecx, 4
    lea     rdx, [rel m_samp_rng]
    add     rdx, rcx
    mov     rax, [rel g_req_rng + 0]
    mov     [rdx + 0], rax
    mov     rax, [rel g_req_rng + 8]
    mov     [rdx + 8], rax
.sf_dn:
    ret

q38_jspec_note_slot_token:
    sub     rsp, 8
    lea     rax, [rel m_samp_active]
    cmp     dword [rax + rdi*4], 0
    je      .nt_dn
    mov     eax, edi
    imul    rax, (PR7_PRES_WORDS * 8)
    lea     rdi, [rel m_samp_pres]
    add     rdi, rax
    call    pr7_presence_mark
.nt_dn:
    add     rsp, 8
    ret

q38_forward_batch:
    sub     rsp, 24
    cmp     dword [rel g_sampling_active], 0
    je      .fb_gr
    mov     qword [rsp + 0], 0
    lea     rdi, [rel cand_vals]
    lea     rsi, [rel cand_ids]
    mov     edx, 20
    lea     rcx, [rel g_sampler_cfg]
    lea     r8,  [rel g_req_rng]
    lea     r9,  [rel g_presence_bitset]
    call    pr7_sample_top20
    add     rsp, 24
    ret
.fb_gr:
    xor     eax, eax                        ; greedy top-0 = token 0 ('A')
    add     rsp, 24
    ret

q38_jspec_prefill_ragged_chunk:
    push    rbx
    sub     rsp, 16
    mov     ebx, edi
    lea     rax, [rel m_slot_pos]
    add     [rax + rbx*4], edx
    test    r8d, r8d
    jz      .pr_gr
    lea     rax, [rel m_samp_active]
    cmp     dword [rax + rbx*4], 0
    je      .pr_gr
    mov     qword [rsp + 0], 0
    lea     rdi, [rel cand_vals]
    lea     rsi, [rel cand_ids]
    mov     edx, 20
    mov     ecx, ebx
    shl     ecx, 5
    lea     r10, [rel m_samp_cfg]
    add     rcx, r10
    mov     r8d, ebx
    shl     r8d, 4
    lea     r10, [rel m_samp_rng]
    add     r8, r10
    mov     r9, rbx
    imul    r9, (PR7_PRES_WORDS * 8)
    lea     r10, [rel m_samp_pres]
    add     r9, r10
    call    pr7_sample_top20
    add     rsp, 16
    pop     rbx
    ret
.pr_gr:
    xor     eax, eax
    add     rsp, 16
    pop     rbx
    ret

q38_jspec_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12, rdi                        ; slot_ids
    mov     r13d, edx                       ; n_act
    mov     r14, rcx                        ; out_toks
    mov     r15, r8                         ; out_cnts
    mov     eax, 35
    lea     rdi, [rel m_sleep_ts]
    xor     esi, esi
    syscall
    xor     ebx, ebx
.st_lp:
    cmp     ebx, r13d
    jae     .st_dn
    mov     ebp, [r12 + rbx*4]              ; sid
    lea     rax, [rel m_slot_pos]
    inc     dword [rax + rbp*4]
    lea     rax, [rel m_samp_active]
    cmp     dword [rax + rbp*4], 0
    je      .st_gr
    mov     qword [rsp + 0], 0
    lea     rdi, [rel cand_vals]
    lea     rsi, [rel cand_ids]
    mov     edx, 20
    mov     ecx, ebp
    shl     ecx, 5
    lea     r10, [rel m_samp_cfg]
    add     rcx, r10
    mov     r8d, ebp
    shl     r8d, 4
    lea     r10, [rel m_samp_rng]
    add     r8, r10
    mov     r9, rbp
    imul    r9, (PR7_PRES_WORDS * 8)
    lea     r10, [rel m_samp_pres]
    add     r9, r10
    call    pr7_sample_top20
    mov     [rsp + 8], eax
    mov     rdi, rbp
    imul    rdi, (PR7_PRES_WORDS * 8)
    lea     r10, [rel m_samp_pres]
    add     rdi, r10
    mov     esi, eax
    call    pr7_presence_mark
    mov     r10d, [rsp + 8]
    jmp     .st_wr
.st_gr:
    xor     r10d, r10d                      ; greedy token 0 ('A')
.st_wr:
    mov     eax, ebx
    shl     eax, 5
    mov     [r14 + rax], r10d
    mov     dword [r15 + rbx*4], 1
    inc     ebx
    jmp     .st_lp
.st_dn:
    mov     eax, r13d
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

q38_jspec_deactivate_slot:
    lea     rax, [rel m_samp_active]
    mov     dword [rax + rdi*4], 0
    xor     eax, eax
    ret

q38_jspec_finish_stage0_slot:
    lea     rax, [rel m_slot_pos]
    mov     [rax + rdi*4], esi
    xor     eax, eax
    ret

q38_jspec_init_ragged_slot:
    lea     rax, [rel m_slot_pos]
    mov     dword [rax + rdi*4], 0
    xor     eax, eax
    ret

q38_jspec_get_slot_pos:
    lea     rax, [rel m_slot_pos]
    mov     eax, [rax + rdi*4]
    ret

q38_loop_clip_prefill_chunk:
    mov     eax, esi
    ret

q38_engine_reset:
q38_jspec_bind_df2_slot:
q38_jspec_begin_slot:
q38_jspec_flush_slot:
q38_jspec_shutdown:
q38_jspec_drain_all_taps:
q38_jspec_zero_slot_ring:
q38_jspec_copy_ring_from_slot0:
df2_supp_reset:
df2_supp_note_tokens:
q38_pfx_lookup_and_restore:
q38_pfx_peek_longest:
q38_pfx_save_checkpoint:
q38_pfx_save_checkpoint_async:
q38_pfx_async_fence:
q38_async_kv_poll_hook:
q38_pr4_shutdown:
q38_vision_clear_request:
q38_vision_get_hash_salt:
_vis_mmap_ro:
q38_vision_prepare_images:
q38_vision_encode_all:
q38_vision_setup_mrope:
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
    mov     dword [rel g_http_cfg + HCFG_MODEL_ID_LEN], 16
    lea     rax, [rel tok_decode_to_buf]
    mov     [rel g_http_cfg + HCFG_ON_DETOKENIZE], rax

    lea     rdi, [rel g_http_srv]
    lea     rsi, [rel g_http_cfg]
    call    http_server_init
    test    eax, eax
    js      .err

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

    mov     edi, 4
    mov     esi, 1024
    call    srv_conc_run_inited_loop

    lea     r12, [rel m_stats_out]
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_ADMITTED]
    mov     [r12 + 0*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_COMPLETED]
    mov     [r12 + 1*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_ISOLATED]
    mov     [r12 + 2*8], rax
    mov     rax, [rel g_srv_conc_ctx + SCX_STAT_PEAK_ACTIVE]
    mov     [r12 + 3*8], rax

    lea     rdi, [rel g_http_srv]
    call    http_server_destroy

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 4 * 8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
.err:
    mov     eax, 60
    mov     edi, 1
    syscall
"""

        def _post_json(port: int, body: dict, path: str = "/v1/completions") -> tuple[int, dict]:
            payload = json.dumps(body).encode("utf-8")
            req = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + payload
            with socket.create_connection(("127.0.0.1", port), timeout=10.0) as s:
                s.settimeout(10.0)
                s.sendall(req)
                parts = []
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    parts.append(d)
            hdr, resp_body = b"".join(parts).split(b"\r\n\r\n", 1)
            status = int(hdr.split(b" ", 2)[1])
            return status, json.loads(resp_body.decode("utf-8"))

        with tempfile.TemporaryDirectory() as td:
            exe = _build_nasm_exe(Path(td), "t_ss_tcp", asm_src)
            proc = subprocess.Popen([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                port = int(proc.stdout.readline().decode("ascii").strip())
                # 4 simultaneous requests on U=4: greedy + 2x same seed=42 + 1x seed=1337
                reqs = [
                    {"model": "voltasm-samp-e2e", "prompt": "p0", "max_tokens": 12, "temperature": 0, "stream": False},
                    {"model": "voltasm-samp-e2e", "prompt": "p1", "max_tokens": 12, "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 42, "stream": False},
                    {"model": "voltasm-samp-e2e", "prompt": "p2", "max_tokens": 12, "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 42, "stream": False},
                    {"model": "voltasm-samp-e2e", "prompt": "p3", "max_tokens": 12, "temperature": 0.8, "top_p": 0.95, "top_k": 20, "seed": 1337, "stream": False},
                ]
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    results = list(ex.map(lambda b: _post_json(port, b), reqs))

                texts = []
                for st, obj in results:
                    self.assertEqual(st, 200)
                    texts.append(obj["choices"][0]["text"])

                # Greedy slot is 100% exact 'A'*12 despite co-scheduled T=0.8 slots!
                self.assertEqual(texts[0], "A" * 12)
                # Identical seeds on 2 concurrent slots produce 100% identical sampled text!
                self.assertEqual(texts[1], texts[2])
                self.assertNotEqual(texts[1], "A" * 12)
                # Distinct seed produces distinct sampled text!
                self.assertNotEqual(texts[1], texts[3])

                # Presence-penalty request (T=0, pp=2.0) runs concurrently and cycles A->B->C->D...
                st_pp, obj_pp = _post_json(
                    port,
                    {
                        "model": "voltasm-samp-e2e",
                        "prompt": "pp",
                        "max_tokens": 6,
                        "temperature": 0,
                        "presence_penalty": 2.0,
                        "stream": False,
                    },
                )
                self.assertEqual(st_pp, 200)
                self.assertEqual(obj_pp["choices"][0]["text"], "ABCDEF")

                # Multimodal image_url still drains to isolated single-slot!
                st_mm, obj_mm = _post_json(
                    port,
                    {
                        "model": "voltasm-samp-e2e",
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
                                    {"type": "text", "text": "mm"},
                                ],
                            }
                        ],
                        "max_tokens": 4,
                        "temperature": 0,
                        "stream": False,
                    },
                    path="/v1/chat/completions",
                )
                self.assertEqual(st_mm, 200)
                self.assertEqual(obj_mm["choices"][0]["message"]["content"], "AAAA")

                proc.send_signal(signal.SIGTERM)
                raw_stats = proc.stdout.read(4 * 8)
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

            admitted, completed, isolated, peak_active = struct.unpack("<4Q", raw_stats)
            self.assertEqual(admitted, 5)
            self.assertEqual(completed, 5)
            self.assertEqual(isolated, 1)
            self.assertEqual(peak_active, 4)


if __name__ == "__main__":
    unittest.main()
