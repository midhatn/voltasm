# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Phase-1 Multi-Slot Joint Speculative Verify (U=2..4 x R=4..8)
and pbt_build_graph FP64 RoPE fix (L > 4096).

Executes the REAL assembled x86-64 NASM helpers from engine/qwen38/joint_spec_runtime.inc
under -DJSPEC_PURE_ONLY on Linux x86-64 (zero GPU access!), plus cross-platform source
contract and layout checks.
"""
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
JSPEC_INC = REPO_ROOT / "engine" / "qwen38" / "joint_spec_runtime.inc"
SCALE_INC = REPO_ROOT / "engine" / "qwen38" / "serve_scale_runtime.inc"
MAIN_ASM = REPO_ROOT / "engine" / "qwen38" / "main.asm"

IS_LINUX_X64 = platform.system() == "Linux" and platform.machine() in ("x86_64", "AMD64")


def _find_nasm():
    env = os.environ.get("NASM")
    if env and shutil.which(env):
        return env
    return shutil.which("nasm")


def _find_ld():
    return shutil.which("ld")


def _round_up_2m(n: int) -> int:
    return (n + 0x1FFFFF) & ~0x1FFFFF


def _expected_vram_bytes(
    u_spec: int,
    b_max: int,
    max_seq: int,
    embed_host: int,
    kv_b_per_tok: int = 17408,
) -> int:
    total = 12599 << 20
    if embed_host:
        total -= 1309032448
    total += 0x400000
    total += (b_max - 1) * 0x5000000
    total += _round_up_2m((u_spec - 1) * 0x2A80000)
    total += b_max * max_seq * kv_b_per_tok
    total += max_seq * 256 + 256
    return total


def _build_and_run_harness(asm_body: str) -> bytes:
    nasm = _find_nasm()
    ld = _find_ld()
    if not nasm or not ld:
        raise unittest.SkipTest("requires nasm and ld")
    full_src = f"""bits 64
default rel
%define JSPEC_PURE_ONLY
%include "joint_spec_runtime.inc"

section .text
global _start
{asm_body}
"""
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        asm_p = tdp / "harness.asm"
        obj_p = tdp / "harness.o"
        exe_p = tdp / "harness"
        asm_p.write_text(full_src, encoding="utf-8", newline="\n")
        subprocess.run(
            [
                nasm,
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
            check=True,
        )
        subprocess.run(
            [ld, "-static", "-nostdlib", "-z", "noexecstack", "-o", str(exe_p), str(obj_p)],
            check=True,
        )
        cp = subprocess.run([str(exe_p)], check=True, capture_output=True)
        return cp.stdout


class TestJointSpecContracts(unittest.TestCase):
    """Cross-platform source/contract tests verifying zero-SASS hooks and CLI wiring."""

    def test_constants_match_v100_fp6_diamond_budget(self) -> None:
        src = JSPEC_INC.read_text(encoding="utf-8")
        expected = {
            "JSPEC_RING_BYTES": 0x1400000,
            "JSPEC_MECHD_BYTES": 0x1680000,
            "JSPEC_EXTRA_SLOT_BYTES": 0x2A80000,
            "JSPEC_TAP_STRIDE_B": 51200,
            "JSPEC_TAP_SLAB_BYTES": 0x1900000,
            "JSPEC_BASE_DF2_NO_KV_MIB": 12599,
            "JSPEC_EMBED_HOST_SAVE_B": 1309032448,
            "JSPEC_KV_Q8_B_PER_TOK": 17408,
            "JSPEC_KV_K8V4_B_PER_TOK": 13312,
            "JSPEC_ROPE_B_PER_TOK": 256,
            "JSPEC_SAFE_VRAM_MIB_ECC_OFF": 15767,
            "JSPEC_SAFE_VRAM_MIB_ECC_ON": 14743,
            "JSPEC_MIN_DRF_PATCHES": 12,
            "JSPEC_MIN_ING_PATCHES": 2,
        }
        for name, val in expected.items():
            m = re.search(rf"%define\s+{name}\s+(0x[0-9A-Fa-f]+|\d+)", src)
            self.assertIsNotNone(m, f"missing %define {name}")
            self.assertEqual(int(m.group(1), 0), val, f"mismatch for {name}")
        # 16 rows * 51,200 B = 819,200 B strictly inside 25 MiB shared DF2_TAP_OFF
        self.assertEqual(16 * 51200, 819200)
        self.assertLess(16 * 51200, 0x1900000)
        # 20.0 + 22.5 = 42.5 MiB exact, plus 80 MiB ST = 122.5 MiB/extra-slot/GPU
        self.assertEqual(0x1400000 + 0x1680000, 0x2A80000)
        self.assertEqual(48 * 0x78000, 0x1680000)
        self.assertEqual(0x5000000 + 0x2A80000, 128450560)

    def test_serve_scale_hooks_present(self) -> None:
        src = SCALE_INC.read_text(encoding="utf-8")
        # 1. FP64 RoPE gate in pbt_build_graph (L > 4096 fix)
        self.assertIn("cmp     dword [rel g_rope_fp64], 0", src)
        self.assertIn("call    pbt_emit_rope_fp64_slots", src)
        # 2. Mechanism-D log wiring when g_jspec_build_mode != 0
        self.assertIn("call    jspec_slot_mechd_va", src)
        self.assertIn("MECHD_CONVH_OFF", src)
        self.assertIn("MECHD_KVPOST_OFF", src)
        self.assertIn("MECHD_GBLOG_OFF", src)
        # 3. Tap-layer AR #2 swap to k_nvlink_ar_f16_res_rmsnorm_b8_sm70
        self.assertIn("call    jspec_is_tap_layer", src)
        self.assertIn("call    pbt_emit_ar2_tap_qmd", src)
        # 4. Graph cache key includes g_pbt_cache_jspec
        self.assertIn("g_pbt_cache_jspec", src)
        # 5. Post-verify position advance deferral
        self.assertIn("jne     .bfr_adv_nx", src)
        # 6. Pre-allocation VRAM preflight & shutdown cleanup
        self.assertIn("call    q38_jspec_preflight_init", src)
        self.assertIn("call    q38_jspec_shutdown", src)
        self.assertIn('%include "joint_spec_runtime.inc"', src)

    def test_rope_fp64_helper_sets_mode_b_flags(self) -> None:
        src = JSPEC_INC.read_text(encoding="utf-8")
        m = re.search(r"pbt_emit_rope_fp64_slots:.*?\n    ret", src, re.S)
        self.assertIsNotNone(m)
        body = m.group(0)
        self.assertIn("PBT_Q   k_rope64_mod_fp64_sm70, 1, ebp, 32, 32, 0", body)
        self.assertIn("g_rope_invf_off", body)
        self.assertIn("g_rope_sin_off", body)
        self.assertIn("mov     dword [rdx + 0x1a4], 1", body)
        self.assertIn("cmp     ebp, 8", body)

    def test_shared_tap_drain_before_phase_b_overwrite(self) -> None:
        src = JSPEC_INC.read_text(encoding="utf-8")
        pos_drain = src.find(".jst_drn_lp:")
        pos_phase_b = src.find("mov     dword [rel g_jspec_build_mode], 1")
        self.assertGreater(pos_drain, 0)
        self.assertGreater(pos_phase_b, pos_drain)
        self.assertIn("call    q38_df2_ingest_tap_slice", src[pos_drain:pos_phase_b])

    def test_k8v4_bench_ref_uses_bn16_ragged_b1(self) -> None:
        src = JSPEC_INC.read_text(encoding="utf-8")
        scale = SCALE_INC.read_text(encoding="utf-8")
        pos_ref = src.find(".rbj_ref_go:")
        pos_pref = src.find(".rbj_pref_go:")
        pos_fl = src.find(".rbj_fl_ver:")
        pos_fail = src.find(".rbj_fail:")
        self.assertGreater(pos_ref, 0)
        self.assertGreater(pos_pref, pos_ref)
        self.assertGreater(pos_fl, pos_pref)
        self.assertGreater(pos_fail, pos_fl)
        ref_body = src[pos_ref:pos_pref]
        self.assertIn("cmp     dword [rel g_kv_k8v4], 0", ref_body)
        self.assertIn("mov     dword [rel g_jspec_build_mode], 0", ref_body)
        self.assertIn("mov     dword [rel g_pbt_want_t20], 0", ref_body)
        self.assertIn("mov     dword [rel g_pbt_tap_ar512], 1", ref_body)
        self.assertIn("call    q38_forward_batch", ref_body)
        self.assertIn(".rbj_ref_tk_k8v4:", ref_body)
        self.assertIn("call    q38_batch_forward_ragged", ref_body)
        # Flush verification shares exact 5-tap AR512 symmetry under --kv-k8v4 and resets after
        fl_body = src[pos_fl:pos_fail + 80]
        self.assertIn("mov     [rel g_pbt_tap_ar512], eax", fl_body)
        self.assertIn("mov     dword [rel g_pbt_tap_ar512], 0", fl_body)
        # Non-speculative g_pbt_tap_ar512 emits AR512 on tap layers with tap_en=0 (no DF2_TAP write)
        self.assertIn("or      eax, [rel g_pbt_tap_ar512]", scale)
        self.assertIn("g_pbt_cache_tap512", scale)
        pat_pos = src.find("pbt_emit_ar2_tap_qmd:")
        pat_body = src[pat_pos:pat_pos + 1600]
        self.assertIn("je      .pat_wr_tap", pat_body)

    def test_cli_flag_and_usage_wired(self) -> None:
        src = MAIN_ASM.read_text(encoding="utf-8")
        self.assertIn("--bench-joint-spec [2..4]", src)
        self.assertIn('db "--bench-joint-spec", 0', src)
        self.assertIn("call    q38_run_bench_joint_spec", src)
        # Verify bounds check [2..4] and --df2-retrieve fail-closed guard
        self.assertIn("cmp     eax, 2", src)
        self.assertIn("cmp     eax, 4", src)
        self.assertIn("cmp     dword [rel g_df2_ret_cap], 0", src)
        self.assertIn("m_err_js_ret", src)
        jsrc = JSPEC_INC.read_text(encoding="utf-8")
        self.assertIn("m_js_no_df2r", jsrc)
        self.assertGreaterEqual(jsrc.count("cmp     dword [rel g_df2_ret_cap], 0"), 2)

    def test_vram_max_seq_bounds_ecc_off_and_on(self) -> None:
        # Cross-check exact max_seq under 2 MiB slab rounding on 16 GiB ECC-off vs ECC-on
        cases = [
            # (u, eh, ceiling_mib, min_expected_ctx, max_expected_ctx)
            (2, 0, 15767, 90800, 91000),
            (3, 0, 15767, 58200, 58400),
            (4, 0, 15767, 41900, 42000),
            (2, 1, 15767, 128100, 128300),
            (3, 1, 15767, 83150, 83350),
            (4, 1, 15767, 60600, 60750),
            (2, 0, 14743, 60200, 60400),
            (2, 1, 14743, 97500, 97700),
            (4, 0, 14743, 26500, 26650),
            (4, 1, 14743, 45250, 45400),
        ]
        for u, eh, ceil_mib, lo, hi in cases:
            ceil_b = ceil_mib << 20
            # Binary search exact max_seq
            a, b = 1, 500000
            while a < b:
                mid = (a + b + 1) // 2
                if _expected_vram_bytes(u, u, mid, eh) <= ceil_b:
                    a = mid
                else:
                    b = mid - 1
            self.assertGreaterEqual(a, lo, f"U={u} eh={eh} ceil={ceil_mib}: got {a}")
            self.assertLessEqual(a, hi, f"U={u} eh={eh} ceil={ceil_mib}: got {a}")


@unittest.skipUnless(IS_LINUX_X64 and _find_nasm() and _find_ld(), "requires Linux x86-64 nasm + ld")
class TestJointSpecNativeX64(unittest.TestCase):
    """Native static ELF execution of real NASM helpers in joint_spec_runtime.inc."""

    def test_widths_tap_layers_and_offsets(self) -> None:
        asm = r"""
section .bss
out_buf: resq 16
section .text
_start:
    lea     r12, [rel out_buf]
    ; default widths: 0,1,2,3,4,5
    xor     ebx, ebx
.wlp:
    mov     edi, ebx
    call    jspec_default_width
    mov     [r12 + rbx*8], rax
    inc     ebx
    cmp     ebx, 6
    jl      .wlp

    ; tap layer bitmask over layers 0..63 -> out_buf[6]
    xor     r13, r13
    xor     ebx, ebx
.tlp:
    mov     edi, ebx
    call    jspec_is_tap_layer
    test    eax, eax
    jz      .tnx
    bts     r13, rbx
.tnx:
    inc     ebx
    cmp     ebx, 64
    jl      .tlp
    mov     [r12 + 6*8], r13

    ; ring offsets for slots 0,1,2,3 -> out_buf[7..10]
    xor     ebx, ebx
.rlp:
    mov     edi, ebx
    call    jspec_slot_ring_offset
    mov     [r12 + (7 + rbx)*8], rax
    inc     ebx
    cmp     ebx, 4
    jl      .rlp

    ; mechd offsets: (0,0), (0,47), (1,0), (2,17), (3,47) -> out_buf[11..15]
    xor     edi, edi
    xor     esi, esi
    call    jspec_slot_mechd_offset
    mov     [r12 + 11*8], rax
    xor     edi, edi
    mov     esi, 47
    call    jspec_slot_mechd_offset
    mov     [r12 + 12*8], rax
    mov     edi, 1
    xor     esi, esi
    call    jspec_slot_mechd_offset
    mov     [r12 + 13*8], rax
    mov     edi, 2
    mov     esi, 17
    call    jspec_slot_mechd_offset
    mov     [r12 + 14*8], rax
    mov     edi, 3
    mov     esi, 47
    call    jspec_slot_mechd_offset
    mov     [r12 + 15*8], rax

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, 16*8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _build_and_run_harness(asm)
        vals = struct.unpack("<16Q", raw)
        self.assertEqual(vals[:6], (0, 0, 8, 5, 4, 0))
        expected_mask = sum(1 << l for l in (5, 19, 33, 47, 61))
        self.assertEqual(vals[6], expected_mask)
        self.assertEqual(vals[7:11], (0, 0, 0x2A80000, 2 * 0x2A80000))
        self.assertEqual(vals[11], 0x2D00000)
        self.assertEqual(vals[12], 0x2D00000 + 47 * 0x78000)
        self.assertEqual(vals[13], 0x1400000)
        self.assertEqual(vals[14], 0x2A80000 + 0x1400000 + 17 * 0x78000)
        self.assertEqual(vals[15], 2 * 0x2A80000 + 0x1400000 + 47 * 0x78000)
        # Disjointness: slot s mechd end == slot s+1 ring start
        self.assertEqual(vals[15] + 0x78000, 3 * 0x2A80000)

    def test_vram_admission_gate_native(self) -> None:
        # Compute exact boundary max_seq for U=2 (ECC-off, no-EH) and U=2 (ECC-off, EH)
        def exact_max(u, bmax, eh, ceil_mib):
            lo, hi = 1, 500000
            cb = ceil_mib << 20
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _expected_vram_bytes(u, bmax, mid, eh) <= cb:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        m_u2_off = exact_max(2, 2, 0, 15767)
        m_u2_on = exact_max(2, 2, 1, 15767)
        m_u4_ecc = exact_max(4, 4, 0, 14743)
        m_u3_off = exact_max(3, 3, 0, 15767)

        cases = [
            # (u, bmax, max_seq, eh, ceil_mib, expect_rc)
            (2, 2, 4096, 0, 15767, 0),
            (3, 3, 4096, 0, 15767, 0),
            (4, 4, 4096, 0, 15767, 0),
            (2, 2, m_u2_off, 0, 15767, 0),
            (2, 2, m_u2_off + 1, 0, 15767, -1),
            (2, 2, m_u2_on, 1, 15767, 0),
            (2, 2, m_u2_on + 1, 1, 15767, -1),
            (3, 3, m_u3_off, 0, 15767, 0),
            (3, 3, m_u3_off + 1, 0, 15767, -1),
            (4, 4, m_u4_ecc, 0, 14743, 0),
            (4, 4, m_u4_ecc + 1, 0, 14743, -1),
            # Invalid arguments fail closed
            (1, 2, 4096, 0, 15767, -1),
            (5, 5, 4096, 0, 15767, -1),
            (3, 2, 4096, 0, 15767, -1),
            (2, 17, 4096, 0, 15767, -1),
            (2, 2, 0, 0, 15767, -1),
            (2, 2, 2000000, 0, 15767, -1),
            # Mixed b_max > u_spec accounts for extra plain slots
            (2, 16, 4096, 0, 15767, 0),
            (2, 16, 16384, 0, 15767, -1),
        ]
        calls = []
        for idx, (u, bm, ms, eh, cm, _) in enumerate(cases):
            calls.append(
                f"    mov edi, {u}\n"
                f"    mov esi, {bm}\n"
                f"    mov edx, {ms}\n"
                f"    mov ecx, {eh}\n"
                f"    mov r8d, {cm}\n"
                f"    lea r9, [r12 + {idx * 16 + 8}]\n"
                f"    mov qword [r9], 0\n"
                f"    call jspec_check_vram_admission\n"
                f"    movsxd rax, eax\n"
                f"    mov [r12 + {idx * 16}], rax\n"
            )
        asm = f"""
section .bss
out_buf: resb {len(cases) * 16}
section .text
_start:
    lea     r12, [rel out_buf]
{''.join(calls)}
    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, {len(cases) * 16}
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _build_and_run_harness(asm)
        for idx, (u, bm, ms, eh, cm, exp_rc) in enumerate(cases):
            rc, est_mib = struct.unpack_from("<qQ", raw, idx * 16)
            self.assertEqual(rc, exp_rc, f"case {idx} {(u, bm, ms, eh, cm)}: rc={rc} est={est_mib}")
            if 2 <= u <= 4 and u <= bm <= 16 and 1 <= ms <= 1048576:
                exp_mib = (_expected_vram_bytes(u, bm, ms, eh) + 0xFFFFF) >> 20
                self.assertEqual(est_mib, exp_mib, f"case {idx} est_mib mismatch")

    def test_vram_admission_k8v4_vs_q8_native(self) -> None:
        """Verify jspec_check_vram_admission switches 17,408 -> 13,312 B/tok when g_kv_k8v4 != 0."""
        def exact_max(u, bmax, eh, ceil_mib, kv_bpt):
            lo, hi = 1, 500000
            cb = ceil_mib << 20
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _expected_vram_bytes(u, bmax, mid, eh, kv_bpt) <= cb:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        m_u4_q8 = exact_max(4, 4, 0, 15767, 17408)
        m_u4_k8 = exact_max(4, 4, 0, 15767, 13312)
        m_u4_k8_eh = exact_max(4, 4, 1, 15767, 13312)
        m_u4_k8_ecc = exact_max(4, 4, 0, 14743, 13312)
        # K8V4 must yield >= +30% longer concurrent context than Q8 at identical VRAM ceiling
        self.assertGreater(m_u4_k8, int(m_u4_q8 * 1.30))

        cases = [
            # (k8v4, u, bmax, max_seq, eh, ceil_mib, exp_rc)
            (0, 4, 4, 16384, 0, 15767, 0),
            (1, 4, 4, 16384, 0, 15767, 0),
            (0, 4, 4, m_u4_q8, 0, 15767, 0),
            (0, 4, 4, m_u4_q8 + 1, 0, 15767, -1),
            (1, 4, 4, m_u4_q8 + 1, 0, 15767, 0),
            (1, 4, 4, m_u4_k8, 0, 15767, 0),
            (1, 4, 4, m_u4_k8 + 1, 0, 15767, -1),
            (1, 4, 4, m_u4_k8_eh, 1, 15767, 0),
            (1, 4, 4, m_u4_k8_eh + 1, 1, 15767, -1),
            (1, 4, 4, m_u4_k8_ecc, 0, 14743, 0),
            (1, 4, 4, m_u4_k8_ecc + 1, 0, 14743, -1),
        ]
        calls = []
        for idx, (k8, u, bm, ms, eh, cm, _) in enumerate(cases):
            calls.append(
                f"    mov dword [rel g_kv_k8v4], {k8}\n"
                f"    mov edi, {u}\n"
                f"    mov esi, {bm}\n"
                f"    mov edx, {ms}\n"
                f"    mov ecx, {eh}\n"
                f"    mov r8d, {cm}\n"
                f"    lea r9, [r12 + {idx * 16 + 8}]\n"
                f"    mov qword [r9], 0\n"
                f"    call jspec_check_vram_admission\n"
                f"    movsxd rax, eax\n"
                f"    mov [r12 + {idx * 16}], rax\n"
            )
        asm = f"""
section .bss
out_buf: resb {len(cases) * 16}
section .text
_start:
    lea     r12, [rel out_buf]
{''.join(calls)}
    mov     eax, 1
    mov     edi, 1
    mov     rsi, r12
    mov     edx, {len(cases) * 16}
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _build_and_run_harness(asm)
        est_by_idx = {}
        for idx, (k8, u, bm, ms, eh, cm, exp_rc) in enumerate(cases):
            rc, est_mib = struct.unpack_from("<qQ", raw, idx * 16)
            est_by_idx[idx] = est_mib
            self.assertEqual(rc, exp_rc, f"k8v4 case {idx} {(k8, u, bm, ms, eh, cm)}: rc={rc} est={est_mib}")
            kv_bpt = 13312 if k8 else 17408
            exp_mib = (_expected_vram_bytes(u, bm, ms, eh, kv_bpt) + 0xFFFFF) >> 20
            self.assertEqual(est_mib, exp_mib, f"k8v4 case {idx} est_mib={est_mib} != {exp_mib}")
        # Exact 256 MiB/GPU savings at U=4, max_seq=16384 (4 * 16384 * (17408 - 13312) = 256 MiB)
        self.assertEqual(est_by_idx[0] - est_by_idx[1], 256)

    def test_pack_slot_plan_accept_and_post_verify_commit(self) -> None:
        asm = r"""
section .data
s_u2:   dd 0, 1
r_u2:   dd 8, 8
s_u3:   dd 0, 1, 2
r_u3:   dd 5, 5, 5
s_u4:   dd 0, 1, 2, 3
r_u4:   dd 4, 4, 4, 4
s_rag:  dd 2, 0
r_rag:  dd 3, 7
s_dup:  dd 1, 1
r_dup:  dd 4, 4
s_oob:  dd 0, 3
r_ovr:  dd 8, 5, 4
r_r9:   dd 9, 4
r_zero: dd 4, 0

; Greedy accept vectors
v_all:  dd 10, 20, 30, 40, 50
t_all:  dd 20, 30, 40, 50, 99
t_mid:  dd 20, 30, 777, 50, 99
t_none: dd 888, 30, 40, 50, 99

section .bss
alignb 64
offs:   resd 16
meta:   resb 32
spos:   resd 1
out:    resd 32

section .text
_start:
    lea     r12, [rel out]
    ; 0: U=2x8 -> 16, offs=[0,8]
    lea rdi, [rel s_u2]
    lea rsi, [rel r_u2]
    mov edx, 2
    mov ecx, 2
    lea r8, [rel offs]
    call jspec_pack_slot_plan
    mov [r12 + 0*4], eax
    mov eax, [rel offs + 4]
    mov [r12 + 1*4], eax

    ; 2: U=3x5 -> 15, offs=[0,5,10]
    lea rdi, [rel s_u3]
    lea rsi, [rel r_u3]
    mov edx, 3
    mov ecx, 3
    lea r8, [rel offs]
    call jspec_pack_slot_plan
    mov [r12 + 2*4], eax
    mov eax, [rel offs + 8]
    mov [r12 + 3*4], eax

    ; 4: U=4x4 -> 16, offs=[0,4,8,12]
    lea rdi, [rel s_u4]
    lea rsi, [rel r_u4]
    mov edx, 4
    mov ecx, 4
    lea r8, [rel offs]
    call jspec_pack_slot_plan
    mov [r12 + 4*4], eax
    mov eax, [rel offs + 12]
    mov [r12 + 5*4], eax

    ; 6: ragged [2,0] x [3,7] -> 10, offs=[0,3]
    lea rdi, [rel s_rag]
    lea rsi, [rel r_rag]
    mov edx, 2
    mov ecx, 4
    lea r8, [rel offs]
    call jspec_pack_slot_plan
    mov [r12 + 6*4], eax
    mov eax, [rel offs + 4]
    mov [r12 + 7*4], eax

    ; 8..12: negative cases all must return -1
    lea rdi, [rel s_dup]
    lea rsi, [rel r_dup]
    mov edx, 2
    mov ecx, 4
    xor r8d, r8d
    call jspec_pack_slot_plan
    mov [r12 + 8*4], eax

    lea rdi, [rel s_oob]
    lea rsi, [rel r_dup]
    mov edx, 2
    mov ecx, 3
    xor r8d, r8d
    call jspec_pack_slot_plan
    mov [r12 + 9*4], eax

    lea rdi, [rel s_u3]
    lea rsi, [rel r_ovr]
    mov edx, 3
    mov ecx, 4
    xor r8d, r8d
    call jspec_pack_slot_plan
    mov [r12 + 10*4], eax

    lea rdi, [rel s_u2]
    lea rsi, [rel r_r9]
    mov edx, 2
    mov ecx, 4
    xor r8d, r8d
    call jspec_pack_slot_plan
    mov [r12 + 11*4], eax

    lea rdi, [rel s_u2]
    lea rsi, [rel r_zero]
    mov edx, 2
    mov ecx, 4
    xor r8d, r8d
    call jspec_pack_slot_plan
    mov [r12 + 12*4], eax

    ; 13..17: greedy accept (all=5, clamped=3, mid=3, none=1, zero=0)
    lea rdi, [rel v_all]
    lea rsi, [rel t_all]
    mov edx, 5
    mov ecx, 5
    call jspec_greedy_accept_u32
    mov [r12 + 13*4], eax

    lea rdi, [rel v_all]
    lea rsi, [rel t_all]
    mov edx, 5
    mov ecx, 3
    call jspec_greedy_accept_u32
    mov [r12 + 14*4], eax

    lea rdi, [rel v_all]
    lea rsi, [rel t_mid]
    mov edx, 5
    mov ecx, 5
    call jspec_greedy_accept_u32
    mov [r12 + 15*4], eax

    lea rdi, [rel v_all]
    lea rsi, [rel t_none]
    mov edx, 5
    mov ecx, 5
    call jspec_greedy_accept_u32
    mov [r12 + 16*4], eax

    lea rdi, [rel v_all]
    lea rsi, [rel t_all]
    mov edx, 5
    xor ecx, ecx
    call jspec_greedy_accept_u32
    mov [r12 + 17*4], eax

    ; 18..31: two consecutive post-verify commits starting from pos=12 (simulating R=8 with a=3 then a=5!)
    mov dword [rel spos], 12
    lea rdi, [rel meta]
    lea rsi, [rel spos]
    mov edx, 3
    mov ecx, 777
    mov r8d, 8
    call jspec_commit_slot_meta
    mov [r12 + 18*4], eax
    mov eax, [rel meta + JSPEC_META_PREV_A]
    mov [r12 + 19*4], eax
    mov eax, [rel meta + JSPEC_META_LOG_SLOT]
    mov [r12 + 20*4], eax
    mov eax, [rel meta + JSPEC_META_N_CTX]
    mov [r12 + 21*4], eax
    mov eax, [rel meta + JSPEC_META_CTX_POS0]
    mov [r12 + 22*4], eax
    mov eax, [rel meta + JSPEC_META_CTX_LEN]
    mov [r12 + 23*4], eax
    mov eax, [rel meta + JSPEC_META_ANCHOR]
    mov [r12 + 24*4], eax
    mov eax, [rel meta + JSPEC_META_ROW_OFF]
    mov [r12 + 25*4], eax

    ; Second commit: a=5, anchor=999, row_off=4 -> pos=20, log_slot toggles back 1->0!
    lea rdi, [rel meta]
    lea rsi, [rel spos]
    mov edx, 5
    mov ecx, 999
    mov r8d, 4
    call jspec_commit_slot_meta
    mov [r12 + 26*4], eax
    mov eax, [rel meta + JSPEC_META_PREV_A]
    mov [r12 + 27*4], eax
    mov eax, [rel meta + JSPEC_META_LOG_SLOT]
    mov [r12 + 28*4], eax
    mov eax, [rel meta + JSPEC_META_CTX_POS0]
    mov [r12 + 29*4], eax
    mov eax, [rel meta + JSPEC_META_CTX_LEN]
    mov [r12 + 30*4], eax
    mov eax, [rel meta + JSPEC_META_ROW_OFF]
    mov [r12 + 31*4], eax

    mov eax, 1
    mov edi, 1
    mov rsi, r12
    mov edx, 32*4
    syscall
    mov eax, 60
    xor edi, edi
    syscall
"""
        raw = _build_and_run_harness(asm)
        v = struct.unpack("<32i", raw)
        # Slot packing
        self.assertEqual(v[0:8], (16, 8, 15, 10, 16, 12, 10, 3))
        # Negative fail-closed cases (dup, oob, B_tot=17, R=9, R=0)
        self.assertEqual(v[8:13], (-1, -1, -1, -1, -1))
        # Greedy accept
        self.assertEqual(v[13:18], (5, 3, 3, 1, 0))
        # Post-verify commit #1 (pos 12 -> 15, NOT 12+8=20!)
        self.assertEqual(v[18:26], (15, 3, 1, 3, 12, 15, 777, 8))
        # Post-verify commit #2 (pos 15 -> 20, log_slot 1 -> 0!)
        self.assertEqual(v[26:32], (20, 5, 0, 15, 20, 4))

    def test_scan_qmd_ring_refs_and_inv_const_marking(self) -> None:
        # Synthesize 8 mock QMDs mimicking Phase-2A (1 tap + 1 ring write) + 5L SWA ring reads + 1 unrelated QMD
        asm = r"""
section .bss
alignb 1024
qmds:    resb (8 * QSLOT_STRIDE)
patches: resb (32 * 16)
out:     resq 18

section .text
_start:
    mov     rbx, 0x00000020_10000000        ; mock aux0_va
    lea     r12, [rel qmds]

    ; QMD 0: tap ptr at cbuf0+0x168 (= aux0 + DF2_TAP_OFF, MUST NOT match ring!)
    lea     rax, [rbx + DF2_TAP_OFF]
    mov     [r12 + 0*QSLOT_STRIDE + QSLOT_CBUF_OFF + 0x168], rax

    ; QMD 1: Phase-2A ring write K (+0) and V (+0xA00000)
    mov     [r12 + 1*QSLOT_STRIDE + QSLOT_CBUF_OFF + 0x170], rbx
    lea     rax, [rbx + 0x0A00000]
    mov     [r12 + 1*QSLOT_STRIDE + QSLOT_CBUF_OFF + 0x178], rax

    ; QMDs 2..6: 5L SWA ring reads (l * 2 MiB K and +10 MiB V)
    xor     ecx, ecx
.slp:
    lea     rdx, [rcx + 2]
    shl     rdx, 10                         ; * QSLOT_STRIDE
    mov     rax, rcx
    shl     rax, 21                         ; l * 2 MiB
    add     rax, rbx
    mov     [r12 + rdx + QSLOT_CBUF_OFF + 0x170], rax
    add     rax, 0x0A00000
    mov     [r12 + rdx + QSLOT_CBUF_OFF + 0x178], rax
    inc     ecx
    cmp     ecx, 5
    jl      .slp

    ; QMD 7: Mech-D ptr (aux0 + DF2_MECHD_OFF, MUST NOT match ring!)
    lea     rax, [rbx + DF2_MECHD_OFF]
    mov     [r12 + 7*QSLOT_STRIDE + QSLOT_CBUF_OFF + 0x160], rax

    ; Scan all 8 QMDs with mark_inv_const=1
    mov     rdi, r12
    lea     rsi, [r12 + 7*QSLOT_STRIDE]
    mov     rdx, rbx
    lea     rcx, [rel patches]
    mov     r8d, 32
    mov     r9d, 1
    call    jspec_scan_qmd_ring_refs

    lea     r13, [rel out]
    movsxd  rax, eax
    mov     [r13 + 0*8], rax                ; count (expect 12)
    ; Capture DW5 and DW33 of QMD 0 (untouched), QMD 1 (marked), QMD 7 (untouched)
    mov     eax, [r12 + 0*QSLOT_STRIDE + 5*4]
    mov     [r13 + 1*8], rax
    mov     eax, [r12 + 1*QSLOT_STRIDE + 5*4]
    mov     [r13 + 2*8], rax
    mov     eax, [r12 + 1*QSLOT_STRIDE + 33*4]
    mov     [r13 + 3*8], rax
    mov     eax, [r12 + 7*QSLOT_STRIDE + 5*4]
    mov     [r13 + 4*8], rax
    ; Capture all 12 rel_offs
    xor     ecx, ecx
.clp:
    mov     rdx, rcx
    shl     rdx, 4
    lea     r8, [rel patches]
    mov     rax, [r8 + rdx + 8]
    mov     [r13 + (5 + rcx)*8], rax
    inc     ecx
    cmp     ecx, 12
    jl      .clp

    ; Overflow test: max_patches=11 must fail closed (-1)
    mov     rdi, r12
    lea     rsi, [r12 + 7*QSLOT_STRIDE]
    mov     rdx, rbx
    lea     rcx, [rel patches]
    mov     r8d, 11
    xor     r9d, r9d
    call    jspec_scan_qmd_ring_refs
    movsxd  rax, eax
    mov     [r13 + 17*8], rax

    mov     eax, 1
    mov     edi, 1
    mov     rsi, r13
    mov     edx, 18*8
    syscall
    mov     eax, 60
    xor     edi, edi
    syscall
"""
        raw = _build_and_run_harness(asm)
        vals = struct.unpack("<qQQQQ12Qq", raw)
        self.assertEqual(vals[0], 12)
        self.assertEqual(vals[1], 0)
        self.assertEqual(vals[2], 0x80000000)
        self.assertEqual(vals[3], 0x00040000)
        self.assertEqual(vals[4], 0)
        expected_rel = (
            0x0000000, 0x0A00000,
            0x0000000, 0x0A00000,
            0x0200000, 0x0C00000,
            0x0400000, 0x0E00000,
            0x0600000, 0x1000000,
            0x0800000, 0x1200000,
        )
        self.assertEqual(vals[5:17], expected_rel)
        self.assertEqual(vals[17], -1)


if __name__ == "__main__":
    unittest.main()
