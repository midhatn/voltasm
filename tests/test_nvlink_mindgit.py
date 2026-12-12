# SPDX-License-Identifier: MIT
"""CPU-only contract, CLI validation, and x86-64 ABI tests for the Mind-Git rollback vault (TP=1 & TP=2)."""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "voltasm"
INC = ROOT / "engine" / "qwen38" / "spec_sass_mindgit.inc"
ENG = ROOT / "engine" / "qwen38" / "qwen38_engine.asm"
MAIN = ROOT / "engine" / "qwen38" / "main.asm"
ACE = ROOT / "engine" / "driver" / "async_ce_nvrm.inc"
VIS = ROOT / "engine" / "qwen38" / "vision_engine.inc"


def _run_cli(args):
    return subprocess.run(
        [str(BIN), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=10,
    )


class TestNvlinkMindGitContract(unittest.TestCase):
    def test_01_source_constants_and_non_overlapping_ace_offsets(self):
        inc = INC.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: MIT", inc)
        # Strict NON_PIPELINED 2D pitch copy (0x00000382 = PITCH_BOTH|MULTI_LINE|NON_PIPELINED)
        self.assertIn("0x00000382", inc)
        # Active GDN slice covers conv0 + ssm + conv1 (0x4DD0000 <= ST_TOTAL_BYTES 0x5000000)
        m_dma = re.search(r"%define\s+MG_HALF_GDN_DMA\s+(0x[0-9A-Fa-f]+)", inc)
        m_str = re.search(r"%define\s+MG_HALF_GDN_STRIDE\s+(0x[0-9A-Fa-f]+)", inc)
        m_res = re.search(r"%define\s+MG_TP2_RESERVE_BYTES\s+\(512\s*<<\s*20\)", inc)
        self.assertIsNotNone(m_dma)
        self.assertIsNotNone(m_str)
        self.assertIsNotNone(m_res)
        dma = int(m_dma.group(1), 16)
        stride = int(m_str.group(1), 16)
        self.assertEqual(dma, 0x04B00000 + 48 * 3 * 5120 * 4)
        self.assertLessEqual(dma, stride)
        self.assertLessEqual(stride, 0x05000000)
        self.assertEqual(stride % 0x200000, 0)
        self.assertEqual(stride, 78 << 20)

        # Verify dedicated ACE_PB_VA offsets do not collide with default or vision offsets
        m_pb = re.search(r"%define\s+MG_ACE_PB_OFF\s+(0x[0-9A-Fa-f]+)", inc)
        m_sem = re.search(r"%define\s+MG_ACE_SEM_OFF\s+(0x[0-9A-Fa-f]+)", inc)
        mg_pb = int(m_pb.group(1), 16)
        mg_sem = int(m_sem.group(1), 16)
        ace = ACE.read_text(encoding="utf-8")
        vis = VIS.read_text(encoding="utf-8")
        ace_sem = int(re.search(r"%define\s+ACE_HOST_SEM_OFF\s+(0x[0-9A-Fa-f]+)", ace).group(1), 16)
        vis_pb1 = int(re.search(r"%define\s+VIS_ACE_PB1_OFF\s+(0x[0-9A-Fa-f]+)", vis).group(1), 16)
        vis_sem = int(re.search(r"%define\s+VIS_ACE_SEM_OFF\s+(0x[0-9A-Fa-f]+)", vis).group(1), 16)
        self.assertGreaterEqual(mg_pb, vis_pb1 + 0x400)
        self.assertLess(mg_pb + 0x2000, ace_sem)
        self.assertNotIn(mg_sem, (ace_sem, vis_sem))
        self.assertGreaterEqual(mg_sem, vis_sem + 0x100)

    def test_02_mg_slot_layout_and_dual_rank_l1d_invalidation(self):
        inc = INC.read_text(encoding="utf-8")
        self.assertRegex(inc, r"%define\s+MG_SLOT_SIZE\s+128\b")
        # tok_sha256[32] at +80..111, slot_va1 (TP=2 rank 1 VA) at +112..119 <= 128
        m_sha = re.search(r"%define\s+MGS_TOK_SHA256\s+(\d+)", inc)
        m_va1 = re.search(r"%define\s+MGS_SLOT_VA1\s+(\d+)", inc)
        self.assertEqual(int(m_sha.group(1)), 80)
        self.assertEqual(int(m_va1.group(1)), 112)
        # Terminates pushbuffer with strict flush+rel and flushes L1D on restore
        self.assertIn("ace_pb_emit_flush_rel_overwrite", inc)
        self.assertIn("NVC3C0_INV_SHADER_CACHES_NO_WFI", inc)
        self.assertIn("NVC3C0_INV_GLOBAL_DATA_VAL", inc)
        # mg_inv_rank_l1d must use dedicated CTRL_PB_MG_OFF so static CTRL_PB_OFF (+0) is never clobbered
        m_fn = re.search(r"(?m)^mg_inv_rank_l1d:.*?(?=^[A-Za-z_]\w*:)", inc, re.S)
        self.assertIsNotNone(m_fn)
        fn_body = m_fn.group(0)
        self.assertRegex(fn_body, r"add\s+r8,\s*CTRL_PB_MG_OFF\b")
        self.assertLess(
            fn_body.index("CTRL_SEM_OFF"),
            fn_body.index("CTRL_PB_MG_OFF"),
            "CTRL_SEM_OFF must be computed from G_CTRL_VA before offsetting r8",
        )
        # TP=1 compatibility wrapper delegates cleanly to mg_inv_rank_l1d(0)
        m_wrap = re.search(r"(?m)^mg_inv_gpu0_l1d:.*?(?=^[A-Za-z_]\w*:)", inc, re.S)
        self.assertIsNotNone(m_wrap)
        self.assertIn("mg_inv_rank_l1d", m_wrap.group(0))

        # TP=2 restore invokes mg_inv_rank_l1d on BOTH rank 0 and rank 1
        m_rst = re.search(r"(?m)^mg_vault_restore:.*?(?=^[A-Za-z_]\w*:)", inc, re.S)
        self.assertIsNotNone(m_rst)
        rst_body = m_rst.group(0)
        self.assertRegex(rst_body, r"xor\s+edi,\s*edi\s+call\s+mg_inv_rank_l1d")
        self.assertRegex(rst_body, r"mov\s+edi,\s*1\s+call\s+mg_inv_rank_l1d")

        # Save path flushes pending DFlash2 lazy GDN delta before DMA
        m_sav = re.search(r"(?m)^mg_vault_save:.*?(?=^[A-Za-z_]\w*:)", inc, re.S)
        self.assertIsNotNone(m_sav)
        sav_body = m_sav.group(0)
        self.assertIn("df2_enabled", sav_body)
        self.assertIn("g_df2_prev_a", sav_body)
        self.assertIn("call    q38_df2_flush", sav_body)

        eng = ENG.read_text(encoding="utf-8")
        m_mg = re.search(r"%define\s+CTRL_PB_MG_OFF\s+(0x[0-9A-Fa-f]+|\d+)", eng)
        m_ssw = re.search(r"%define\s+CTRL_PB_SSW_OFF\s+(0x[0-9A-Fa-f]+|\d+)", eng)
        self.assertIsNotNone(m_mg)
        self.assertIsNotNone(m_ssw)
        mg_off = int(m_mg.group(1), 0)
        ssw_off = int(m_ssw.group(1), 0)
        self.assertGreaterEqual(mg_off, 0x0A80)
        self.assertLess(mg_off + 40, 0x1000)
        self.assertTrue(
            mg_off >= ssw_off + 48 or ssw_off >= mg_off + 40,
            f"CTRL_PB_MG_OFF ({mg_off:#x}..{mg_off + 40:#x}) overlaps CTRL_PB_SSW_OFF ({ssw_off:#x}..{ssw_off + 48:#x})",
        )

    def test_03_plain_tp1_and_tp2_engine_wiring_preserved(self):
        eng = ENG.read_text(encoding="utf-8")
        self.assertIn('%include "spec_sass_mindgit.inc"', eng)
        # Plain --single-card (g_nvl_vault_slots == 0) must still jump to .skip_peer_init
        self.assertIn("g_nvl_vault_slots", eng)
        self.assertIn(".skip_peer_init", eng)
        self.assertIn("call    mg_state_alloc_flags", eng)
        self.assertIn("call    mg_vault_init", eng)
        # TP=2 unconditionally initializes Async CEs on both rank 0 and rank 1
        self.assertIn(".init_peer_tp2", eng)
        self.assertRegex(eng, r"xor\s+edi,\s*edi\s+call\s+ace_init_rank")
        self.assertRegex(eng, r"mov\s+edi,\s*1\s+call\s+ace_init_rank")

    @unittest.skipUnless(sys.platform.startswith("linux") and BIN.is_file(), "Linux static ELF binary required")
    def test_04_cli_help_lists_vault_flags(self):
        r = _run_cli(["--help"])
        out = r.stdout + r.stderr
        self.assertIn("--nvlink-vault", out)
        self.assertIn("--nvlink-vault-full", out)
        self.assertIn("--bench-nvlink-vault", out)

    @unittest.skipUnless(sys.platform.startswith("linux") and BIN.is_file(), "Linux static ELF binary required")
    def test_05_cli_tp1_and_tp2_validation(self):
        fail_cases = [
            (["-m", "nonexistent", "--nvlink-vault", "0"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--nvlink-vault", "65"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--nvlink-vault", "abc"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "0"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "65"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault", "abc"], "expected slot count in 1..64"),
            (["-m", "nonexistent", "--nvlink-vault-full"], "--nvlink-vault-full requires --nvlink-vault"),
            (["-m", "nonexistent", "--single-card", "--nvlink-vault-full"], "--nvlink-vault-full requires --nvlink-vault"),
            (["-m", "nonexistent", "--bench-nvlink-vault"], "--bench-nvlink-vault requires --nvlink-vault"),
            (["-m", "nonexistent", "--single-card", "--bench-nvlink-vault"], "--bench-nvlink-vault requires --nvlink-vault"),
            # --spec-sass / --spec-sass-tune / --bench-spec-sass MUST remain TP=1-only
            (["-m", "nonexistent", "--spec-sass"], "require --single-card"),
            (["-m", "nonexistent", "--spec-sass-tune", "/tmp/out.spatch"], "require --single-card"),
            (["-m", "nonexistent", "--bench-spec-sass"], "require --single-card"),
        ]
        for args, expected in fail_cases:
            with self.subTest(fail_args=args):
                r = _run_cli(args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(expected, r.stdout + r.stderr)

        # TP=2 (no --single-card) MUST accept --nvlink-vault, --nvlink-vault-full, and --bench-nvlink-vault
        # (fails only later when opening nonexistent model, never on CLI flag validation)
        accept_cases = [
            ["-m", "nonexistent", "--nvlink-vault"],
            ["-m", "nonexistent", "--nvlink-vault", "8"],
            ["-m", "nonexistent", "--nvlink-vault", "8", "--nvlink-vault-full"],
            ["-m", "nonexistent", "--nvlink-vault", "8", "--bench-nvlink-vault"],
            ["-m", "nonexistent", "--nvlink-vault", "8", "--nvlink-vault-full", "--bench-nvlink-vault"],
        ]
        for args in accept_cases:
            with self.subTest(accept_args=args):
                r = _run_cli(args)
                out = r.stdout + r.stderr
                self.assertNotIn("requires --single-card", out)
                self.assertNotIn("requires --nvlink-vault", out)
                self.assertNotIn("expected slot count", out)
                self.assertNotIn("Usage: voltasm", out)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("nasm") and shutil.which("ld"),
        "Linux x86-64 with nasm and ld required for native ABI execution test",
    )
    def test_06_native_abi_tp2_layout_reserve_parallel_dma_l1d_and_tp1_parity(self):
        harness = r"""
bits 64
default rel

%include "nvrm_consts.inc"

; Engine struct & constant mirrors matching qwen38_engine.asm / async_ce_nvrm.inc
%define GPU_ALLOC_PEER          64
%define PROG_ARENA_BYTES        0x300000
%define QMD_ARENA_BYTES         (6144 * 0x400)
%define ACT_TOTAL_BYTES         0x4D00000
%define ST_TOTAL_BYTES          0x5000000
%define KV_LAYER_BYTES          (4096 * 2 * 256 * 2)
%define KV_TOTAL_BYTES          0x8000000
%define KV_V_OFF                0x4000000
%define PEER_TOTAL_BYTES        0x2100000
%define DF2_AUX_TOTAL_BYTES     0x4400000
%define LMH1B_ALLOC_BYTES       0x04e00000
%define PBT_QMD_ARENA_BYTES     0x400000
%define JSPEC_EXTRA_SLOT_BYTES  0x2A80000

%define G_CTRL_VA               16
%define G_ST_VA                 40
%define G_KV_VA                 48
%define G_SEM_SEQ               80
%define G_KV_Q8_VA              216
%define G_STRIDE                256

%define CTRL_PB_MG_OFF          0x0A80
%define CTRL_SEM_OFF            0x1000

%define ACE_PB_VA               56
%define ACE_INITIALIZED         88
%define ACE_CTX_SIZE            128

%define NVC3B5_PITCH_IN         0x0410
%define NVC3B5_PITCH_OUT        0x0414
%define NVC3B5_LINE_COUNT       0x041c
%define NVC3B5_DMA_1D_NP        0x00000182
%define NVC3B5_DMA_NONE_FLUSH_REL1W 0x0000000c

; Event log codes for exact ordering assertions
%define EV_DF2_FLUSH            1
%define EV_ACE_SUB_R0           2
%define EV_ACE_SUB_R1           3
%define EV_WAIT_ACE_R0          4
%define EV_WAIT_ACE_R1          5
%define EV_COMP_R0              6
%define EV_COMP_R1              7
%define EV_WAIT_COMP_R0         8
%define EV_WAIT_COMP_R1         9

%include "spec_sass_mindgit.inc"

section .bss
alignb 64
g_dev:                  resb (2 * G_STRIDE)
g_async_ce:             resb (2 * ACE_CTX_SIZE)
g_ctrl_buf0:            resb 0x10000
g_ctrl_buf1:            resb 0x10000
g_ace_pb0:              resb 0x10000
g_ace_pb1:              resb 0x10000

g_tp1_mode:             resd 1
g_gpu_index:            resd 1
g_peer_enabled:         resd 1
g_gpu_poisoned:         resd 1
g_max_seq:              resd 1
g_kv_q8:                resd 1
g_kv_k8v4:              resd 1
g_kv_fp4_nope:          resd 1
g_conv_parity:          resd 1
g_kv_fp16_valid_end:    resd 1
df2_enabled:            resd 1
g_df2_prev_a:           resd 1
g_df2_log_slot:         resd 1
g_df2_n_ctx:            resd 1
g_df2_ctx_len:          resd 1
g_df2_anchor_tok:       resd 1
g_df2_ret_cap:          resd 1
g_lmh_1bit_kg:          resd 1
g_embed_host:           resd 1
g_batch_max:            resd 1
g_bench_batch:          resd 1
g_bench_jspec:          resd 1
g_decode_raw:           resd 1
g_decode_compact:       resd 1
g_vis_n_images:         resd 1

alignb 8
g_vfp6_dir:             resq 1
g_vis_mmproj_path:      resq 1
g_rope_invf_off:        resq 1
g_kv_q8_layer_bytes:    resq 1
g_kv_fp4_layer_bytes:   resq 1
g_kv_fp4_sub_off:       resq 6
g_kv_fp4_va:            resq 2
g_tp1_st_va:            resq 1
g_tp1_kv_va:            resq 1
g_tp1_kv_q8_va:         resq 1
g_zero_stage:           resq 1

; Mock driver instrumentation state
m_active_gpu:           resd 1
m_alloc_cnt:            resd 1
m_alloc_fail_on:        resd 1
m_alloc_flags:          resd 8
m_alloc_rank:           resd 8
m_free_cnt:             resd 1
m_free_hmem:            resd 1
m_flush_cnt:            resd 1
m_comp_cnt:             resd 2
m_comp_dwords:          resd 2
m_ev_cnt:               resd 1
alignb 8
m_fb_size:              resq 2
m_mock_weights:         resq 1
m_mock_embd:            resq 1
m_alloc_va_next:        resq 2
m_free_va:              resq 1
m_comp_pb:              resq 2
m_clock_ns:             resq 1
m_rng_in:               resq 2
m_rng_out:              resq 2
m_ev_log:               resd 64

section .text
global _start

; --- Fail helper: exit(code) ---
fail_code:
    mov     eax, SYS_exit_group
    syscall

; --- Mock driver / engine symbols ---
sys_write_str:
sys_print_u64:
sys_print_hex64:
vis_sha256:
q38_engine_reset:
q38_forward_batch:
gpu_dma_copy:
    xor     eax, eax
    ret

sys_clock_ns:
    add     qword [rel m_clock_ns], 1000
    mov     rax, [rel m_clock_ns]
    ret

ev_push:
    mov     ecx, [rel m_ev_cnt]
    cmp     ecx, 64
    jae     .ep_done
    lea     rdx, [rel m_ev_log]
    mov     [rdx + rcx*4], edi
    inc     dword [rel m_ev_cnt]
.ep_done:
    ret

gpu_set_active:
    mov     [rel m_active_gpu], edi
    ret

gpu_get_fb_size:
    lea     rax, [rel m_fb_size]
    test    edi, edi
    jz      .fb0
    mov     rax, [rax + 8]
    ret
.fb0:
    mov     rax, [rax]
    ret

gpu_alloc:
    inc     dword [rel m_alloc_cnt]
    mov     ecx, [rel m_alloc_cnt]
    cmp     ecx, [rel m_alloc_fail_on]
    je      .ga_fail
    dec     ecx
    cmp     ecx, 8
    jae     .ga_ok_rec
    lea     r8, [rel m_alloc_flags]
    mov     [r8 + rcx*4], esi
    mov     eax, [rel m_active_gpu]
    lea     r8, [rel m_alloc_rank]
    mov     [r8 + rcx*4], eax
.ga_ok_rec:
    mov     r8d, [rel m_active_gpu]
    lea     r9, [rel m_alloc_va_next]
    mov     rax, [r9 + r8*8]
    add     [r9 + r8*8], rdi
    mov     edx, [rel m_alloc_cnt]
    add     edx, 0x100
    ret
.ga_fail:
    xor     eax, eax
    xor     edx, edx
    ret

gpu_free:
    inc     dword [rel m_free_cnt]
    mov     [rel m_free_va], rdi
    mov     [rel m_free_hmem], edx
    xor     eax, eax
    ret

gpu_submit_compute:
    mov     eax, [rel m_active_gpu]
    lea     rcx, [rel m_comp_cnt]
    inc     dword [rcx + rax*4]
    lea     rcx, [rel m_comp_pb]
    mov     [rcx + rax*8], rdi
    lea     rcx, [rel m_comp_dwords]
    mov     [rcx + rax*4], esi
    push    rax
    mov     edi, EV_COMP_R0
    test    eax, eax
    jz      .gsc_ev
    mov     edi, EV_COMP_R1
.gsc_ev:
    call    ev_push
    pop     rax
    ret

gpu_wait_u64:
    ; Classify semaphore pointer into ACE R0/R1 or COMP R0/R1
    lea     rax, [rel g_ace_pb0 + MG_ACE_SEM_OFF]
    cmp     rdi, rax
    jne     .gw_c1
    mov     edi, EV_WAIT_ACE_R0
    call    ev_push
    xor     eax, eax
    ret
.gw_c1:
    lea     rax, [rel g_ace_pb1 + MG_ACE_SEM_OFF]
    cmp     rdi, rax
    jne     .gw_c2
    mov     edi, EV_WAIT_ACE_R1
    call    ev_push
    xor     eax, eax
    ret
.gw_c2:
    lea     rax, [rel g_ctrl_buf0 + CTRL_SEM_OFF]
    cmp     rdi, rax
    jne     .gw_c3
    mov     edi, EV_WAIT_COMP_R0
    call    ev_push
    xor     eax, eax
    ret
.gw_c3:
    lea     rax, [rel g_ctrl_buf1 + CTRL_SEM_OFF]
    cmp     rdi, rax
    jne     .gw_ok
    mov     edi, EV_WAIT_COMP_R1
    call    ev_push
.gw_ok:
    xor     eax, eax
    ret

ace_ctx_ptr:
    lea     rax, [rel g_async_ce]
    test    edi, edi
    jz      .acp0
    add     rax, ACE_CTX_SIZE
.acp0:
    ret

ace_submit:
    mov     eax, EV_ACE_SUB_R0
    test    edi, edi
    jz      .as_ev
    mov     eax, EV_ACE_SUB_R1
.as_ev:
    mov     edi, eax
    call    ev_push
    ret

; Exact NVC3B5 builders mirrored from async_ce_nvrm.inc
ace_pb_emit_dma_1d_bare:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_OFFSET_IN_UPPER, 4)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     rax, rdx
    shr     rax, 32
    mov     [rdi + 12],       eax
    mov     [rdi + 16],       edx
    mov     dword [rdi + 20], NVM_HDR(4, NVC3B5_LINE_LENGTH_IN, 1)
    mov     [rdi + 24],       ecx
    mov     dword [rdi + 28], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 32], NVC3B5_DMA_1D_NP
    lea     rax, [rdi + 36]
    ret

ace_pb_emit_flush_rel_overwrite:
    mov     dword [rdi + 0],  NVM_HDR(4, NVC3B5_SET_SEMAPHORE_A, 3)
    mov     rax, rsi
    shr     rax, 32
    mov     [rdi + 4],        eax
    mov     [rdi + 8],        esi
    mov     [rdi + 12],       edx
    mov     dword [rdi + 16], NVM_HDR(4, NVC3B5_LAUNCH_DMA, 1)
    mov     dword [rdi + 20], NVC3B5_DMA_NONE_FLUSH_REL1W
    lea     rax, [rdi + 24]
    ret

st_vfp6_estimate_vram_tp2:
    test    rsi, rsi
    jz      .st_no_e
    mov     rax, [rel m_mock_embd]
    mov     [rsi], rax
.st_no_e:
    mov     rax, [rel m_mock_weights]
    ret

q38_gguf_estimate_vram_tp2:
    test    rdi, rdi
    jz      .gg_no_e
    mov     rax, [rel m_mock_embd]
    mov     [rdi], rax
.gg_no_e:
    mov     rax, [rel m_mock_weights]
    ret

q38_df2_flush:
    inc     dword [rel m_flush_cnt]
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_df2_n_ctx], 0
    mov     dword [rel g_conv_parity], 0
    mov     edi, EV_DF2_FLUSH
    call    ev_push
    xor     eax, eax
    ret

reset_mocks:
    mov     dword [rel m_active_gpu], 0
    mov     dword [rel m_alloc_cnt], 0
    mov     dword [rel m_alloc_fail_on], 0
    mov     dword [rel m_free_cnt], 0
    mov     dword [rel m_free_hmem], 0
    mov     qword [rel m_free_va], 0
    mov     dword [rel m_flush_cnt], 0
    mov     dword [rel m_comp_cnt], 0
    mov     dword [rel m_comp_cnt + 4], 0
    mov     dword [rel m_ev_cnt], 0
    mov     rax, 0x0000002100000000
    mov     [rel m_alloc_va_next], rax
    mov     rax, 0x0000003100000000
    mov     [rel m_alloc_va_next + 8], rax
    ret

_start:
    ; Initialize mock g_dev[0..1] and g_async_ce[0..1]
    lea     rax, [rel g_ctrl_buf0]
    mov     [rel g_dev + G_CTRL_VA], rax
    lea     rax, [rel g_ctrl_buf1]
    mov     [rel g_dev + G_STRIDE + G_CTRL_VA], rax
    mov     rax, 0x0000002010000000
    mov     [rel g_dev + G_ST_VA], rax
    mov     rax, 0x0000003010000000
    mov     [rel g_dev + G_STRIDE + G_ST_VA], rax
    mov     rax, 0x0000002020000000
    mov     [rel g_tp1_st_va], rax

    mov     rax, 0x0000002040000000
    mov     [rel g_dev + G_KV_VA], rax
    mov     rax, 0x0000003040000000
    mov     [rel g_dev + G_STRIDE + G_KV_VA], rax
    mov     rax, 0x0000002050000000
    mov     [rel g_tp1_kv_va], rax

    mov     rax, 0x0000002060000000
    mov     [rel g_dev + G_KV_Q8_VA], rax
    mov     rax, 0x0000003060000000
    mov     [rel g_dev + G_STRIDE + G_KV_Q8_VA], rax
    mov     rax, 0x0000002070000000
    mov     [rel g_tp1_kv_q8_va], rax

    mov     rax, 0x0000002080000000
    mov     [rel g_kv_fp4_va], rax
    mov     rax, 0x0000003080000000
    mov     [rel g_kv_fp4_va + 8], rax

    lea     rax, [rel g_ace_pb0]
    mov     [rel g_async_ce + ACE_PB_VA], rax
    mov     dword [rel g_async_ce + ACE_INITIALIZED], 1
    lea     rax, [rel g_ace_pb1]
    mov     [rel g_async_ce + ACE_CTX_SIZE + ACE_PB_VA], rax
    mov     dword [rel g_async_ce + ACE_CTX_SIZE + ACE_INITIALIZED], 1

    mov     dword [rel g_max_seq], 4096
    mov     qword [rel g_rope_invf_off], 0x100000
    mov     qword [rel g_vfp6_dir], 1
    mov     rax, (16 << 30)                     ; 16 GiB per V100
    mov     [rel m_fb_size], rax
    mov     [rel m_fb_size + 8], rax
    mov     rax, (11090 << 20)                  ; Diamond v2 weights/GPU
    mov     [rel m_mock_weights], rax
    mov     rax, (684 << 20)
    mov     [rel m_mock_embd], rax

    ; ========================================================================
    ; TEST 1: TP=2 slot stride (GDN_ONLY = 78 MiB/GPU + all 4 FULL_VAULT KV modes)
    ; ========================================================================
    mov     dword [rel g_tp1_mode], 0
    mov     dword [rel g_nvl_vault_slots], 8
    mov     dword [rel g_nvl_vault_full], 0
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_fp4_nope], 0
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 1088)
    call    mg_compute_slot_layout
    cmp     dword [rel g_mg_mode_tp2], 1
    mov     edi, 10
    jne     fail_code
    mov     rcx, (78 << 20)
    cmp     rax, rcx
    mov     edi, 11
    jne     fail_code
    cmp     qword [rel g_mg_kv_half_stride], 0
    mov     edi, 12
    jne     fail_code
    mov     rcx, (8 * 78) << 20
    cmp     rdx, rcx
    mov     edi, 13
    jne     fail_code
    mov     rcx, (16 * 78) << 20
    cmp     qword [rel g_mg_total_bytes], rcx
    mov     edi, 14
    jne     fail_code

    ; FULL_VAULT + FP16: 78 + 128 = 206 MiB/GPU
    mov     dword [rel g_nvl_vault_full], 1
    mov     dword [rel g_kv_q8], 0
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_fp4_nope], 0
    call    mg_compute_slot_layout
    cmp     dword [rel g_mg_kv_mode], MG_KVM_FP16
    mov     edi, 15
    jne     fail_code
    mov     rcx, (206 << 20)
    cmp     rax, rcx
    mov     edi, 16
    jne     fail_code

    ; FULL_VAULT + Q8_0_64 (4096 * 1088 * 16 = 68 MiB): 78 + 68 = 146 MiB/GPU
    mov     dword [rel g_kv_q8], 1
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 1088)
    call    mg_compute_slot_layout
    cmp     dword [rel g_mg_kv_mode], MG_KVM_Q8
    mov     edi, 17
    jne     fail_code
    mov     rcx, (146 << 20)
    cmp     rax, rcx
    mov     edi, 18
    jne     fail_code

    ; FULL_VAULT + K8V4 (4096 * 832 * 16 = 52 MiB): 78 + 52 = 130 MiB/GPU
    mov     dword [rel g_kv_k8v4], 1
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 832)
    call    mg_compute_slot_layout
    cmp     dword [rel g_mg_kv_mode], MG_KVM_K8V4
    mov     edi, 19
    jne     fail_code
    mov     rcx, (130 << 20)
    cmp     rax, rcx
    mov     edi, 20
    jne     fail_code

    ; FULL_VAULT + FP4-NoPE (4096 * 640 * 16 = 40 MiB): 78 + 40 = 118 MiB/GPU
    mov     dword [rel g_kv_q8], 0
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_fp4_nope], 1
    mov     qword [rel g_kv_fp4_layer_bytes], (4096 * 640)
    call    mg_compute_slot_layout
    cmp     dword [rel g_mg_kv_mode], MG_KVM_FP4
    mov     edi, 21
    jne     fail_code
    mov     rcx, (118 << 20)
    cmp     rax, rcx
    mov     edi, 22
    jne     fail_code

    ; Non-2MiB KV alignment check: Q8_0_64 at max_seq=512 (8.5 MiB -> 10 MiB, stride=88 MiB/GPU)
    mov     dword [rel g_kv_fp4_nope], 0
    mov     dword [rel g_kv_q8], 1
    mov     qword [rel g_kv_q8_layer_bytes], (512 * 1088)
    call    mg_compute_slot_layout
    mov     rcx, (88 << 20)
    cmp     rax, rcx
    mov     edi, 23
    jne     fail_code

    ; Restore Q8 4096 config
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 1088)

    ; ========================================================================
    ; TEST 2: VRAM reserve helper (overflow-safe) & fail-closed admission guard
    ; ========================================================================
    mov     rdi, (16 << 30)
    mov     rsi, (12800 << 20)                  ; 12.5 GiB used
    call    mg_compute_tp2_avail_vram
    mov     rcx, (3072 << 20)                   ; 16384 - 12800 - 512 = 3072 MiB
    cmp     rax, rcx
    mov     edi, 30
    jne     fail_code

    mov     rdi, (16 << 30)
    mov     rsi, (16000 << 20)                  ; used + 512 MiB > 16 GiB -> 0
    call    mg_compute_tp2_avail_vram
    test    rax, rax
    mov     edi, 31
    jnz     fail_code

    mov     rdi, (16 << 30)
    mov     rsi, -256                           ; unsigned overflow guard -> 0
    call    mg_compute_tp2_avail_vram
    test    rax, rax
    mov     edi, 32
    jnz     fail_code

    ; Request 48 GDN_ONLY slots (3744 MiB/GPU) on Diamond v2 + DF2 (~3.1 GiB free) -> MUST fail closed!
    call    reset_mocks
    mov     dword [rel g_tp1_mode], 0
    mov     dword [rel df2_enabled], 1
    mov     dword [rel g_nvl_vault_full], 0
    mov     dword [rel g_nvl_vault_slots], 48
    call    mg_vault_init
    test    rax, rax
    mov     edi, 33
    jns     fail_code
    cmp     dword [rel g_mg_vault_ready], 0
    mov     edi, 34
    jne     fail_code
    cmp     dword [rel m_alloc_cnt], 0          ; 0 GPU allocations on fail-closed OOM!
    mov     edi, 35
    jne     fail_code

    ; Partial allocation failure (rank 1 fails) -> MUST free rank 0 cleanly!
    call    reset_mocks
    mov     dword [rel g_nvl_vault_slots], 8
    mov     dword [rel m_alloc_fail_on], 2
    call    mg_vault_init
    test    rax, rax
    mov     edi, 36
    jns     fail_code
    cmp     dword [rel m_free_cnt], 1
    mov     edi, 37
    jne     fail_code
    cmp     qword [rel g_mg_vault_va_r], 0
    mov     edi, 38
    jne     fail_code
    cmp     dword [rel m_active_gpu], 0
    mov     edi, 39
    jne     fail_code

    ; ========================================================================
    ; TEST 3: TP=2 init (8 slots FULL_VAULT Q8_0_64) + concurrent save + DFlash2 flush
    ; ========================================================================
    call    reset_mocks
    mov     dword [rel g_tp1_mode], 0
    mov     dword [rel df2_enabled], 1
    mov     dword [rel g_nvl_vault_slots], 8
    mov     dword [rel g_nvl_vault_full], 1
    mov     dword [rel g_kv_q8], 1
    mov     dword [rel g_kv_k8v4], 0
    mov     dword [rel g_kv_fp4_nope], 0
    call    mg_vault_init
    test    rax, rax
    mov     edi, 40
    js      fail_code
    cmp     dword [rel g_mg_vault_ready], 1
    mov     edi, 41
    jne     fail_code
    cmp     dword [rel g_mg_mode_tp2], 1
    mov     edi, 42
    jne     fail_code
    cmp     dword [rel m_alloc_cnt], 2
    mov     edi, 43
    jne     fail_code
    ; Both rank 0 and rank 1 allocations must be local HBM2 (flags == 0, NO GPU_ALLOC_PEER!)
    cmp     dword [rel m_alloc_rank], 0
    mov     edi, 44
    jne     fail_code
    cmp     dword [rel m_alloc_rank + 4], 1
    mov     edi, 45
    jne     fail_code
    cmp     dword [rel m_alloc_flags], 0
    mov     edi, 46
    jne     fail_code
    cmp     dword [rel m_alloc_flags + 4], 0
    mov     edi, 47
    jne     fail_code
    ; mg_state_alloc_flags() MUST return 0 in TP=2
    call    mg_state_alloc_flags
    test    esi, esi
    mov     edi, 48
    jnz     fail_code

    ; Check slot 1 VAs stamped for BOTH ranks
    mov     edi, 1
    call    mg_vault_get_slot
    mov     rcx, [rel g_mg_vault_va_r]
    add     rcx, (146 << 20)
    cmp     [rax + MGS_SLOT_VA], rcx
    mov     edi, 49
    jne     fail_code
    mov     rcx, [rel g_mg_vault_va_r + 8]
    add     rcx, (146 << 20)
    cmp     [rax + MGS_SLOT_VA1], rcx
    mov     edi, 50
    jne     fail_code

    ; Save with df2_enabled=1 & g_df2_prev_a=3 -> MUST flush DFlash2 BEFORE rank-parallel save!
    mov     dword [rel m_ev_cnt], 0
    mov     dword [rel m_flush_cnt], 0
    mov     dword [rel g_df2_prev_a], 3
    mov     dword [rel g_conv_parity], 1
    mov     rax, 0x1122334455667788
    mov     [rel m_rng_in], rax
    mov     rax, 0x99AABBCCDDEEFF00
    mov     [rel m_rng_in + 8], rax

    xor     edi, edi                            ; slot 0
    mov     esi, 32                             ; pos = 32
    mov     edx, 4                              ; step = 4
    mov     ecx, 4242                           ; next_tok = 4242
    mov     r8d, 1                              ; full_kv = 1
    lea     r9, [rel m_rng_in]
    call    mg_vault_save
    test    rax, rax
    mov     edi, 51
    js      fail_code
    cmp     dword [rel m_flush_cnt], 1
    mov     edi, 52
    jne     fail_code
    ; Exact event ordering: [DF2_FLUSH, ACE_SUB_R0, ACE_SUB_R1, WAIT_ACE_R0, WAIT_ACE_R1]
    cmp     dword [rel m_ev_cnt], 5
    mov     edi, 53
    jne     fail_code
    cmp     dword [rel m_ev_log + 0], EV_DF2_FLUSH
    mov     edi, 54
    jne     fail_code
    cmp     dword [rel m_ev_log + 4], EV_ACE_SUB_R0
    mov     edi, 55
    jne     fail_code
    cmp     dword [rel m_ev_log + 8], EV_ACE_SUB_R1
    mov     edi, 56
    jne     fail_code
    cmp     dword [rel m_ev_log + 12], EV_WAIT_ACE_R0
    mov     edi, 57
    jne     fail_code
    cmp     dword [rel m_ev_log + 16], EV_WAIT_ACE_R1
    mov     edi, 58
    jne     fail_code

    ; Verify slot 0 metadata & aggregate Q8_0_64 KV byte count (2 * 16 * 32 * 1088 = 1,114,112)
    xor     edi, edi
    call    mg_vault_get_slot
    cmp     dword [rax + MGS_VALID], 2
    mov     edi, 59
    jne     fail_code
    cmp     dword [rax + MGS_POS], 32
    mov     edi, 60
    jne     fail_code
    cmp     dword [rax + MGS_STEP], 4
    mov     edi, 61
    jne     fail_code
    cmp     dword [rax + MGS_NEXT_TOK], 4242
    mov     edi, 62
    jne     fail_code
    cmp     dword [rax + MGS_CONV_PARITY], 0    ; flushed to 0 by q38_df2_flush!
    mov     edi, 63
    jne     fail_code
    mov     rcx, (2 * MG_HALF_GDN_DMA)
    cmp     [rax + MGS_GDN_BYTES], rcx
    mov     edi, 64
    jne     fail_code
    mov     rcx, (2 * 16 * 32 * 1088)
    cmp     [rax + MGS_KV_BYTES], rcx
    mov     edi, 65
    jne     fail_code

    ; Verify rank 0 and rank 1 NVC3B5 1D DMA pushbuffer contents
    lea     rcx, [rel g_ace_pb0 + MG_ACE_PB_OFF]
    cmp     dword [rcx + 24], MG_HALF_GDN_DMA
    mov     edi, 66
    jne     fail_code
    cmp     dword [rcx + 32], NVC3B5_DMA_1D_NP
    mov     edi, 67
    jne     fail_code
    lea     rcx, [rel g_ace_pb1 + MG_ACE_PB_OFF]
    cmp     dword [rcx + 24], MG_HALF_GDN_DMA
    mov     edi, 68
    jne     fail_code
    cmp     dword [rcx + 32], NVC3B5_DMA_1D_NP
    mov     edi, 69
    jne     fail_code

    ; Save with df2_enabled=1 & g_df2_prev_a=0 -> MUST NOT flush, MUST preserve g_conv_parity=1
    mov     dword [rel m_flush_cnt], 0
    mov     dword [rel g_df2_prev_a], 0
    mov     dword [rel g_conv_parity], 1
    mov     edi, 1
    mov     esi, 32
    mov     edx, 5
    mov     ecx, 7777
    xor     r8d, r8d
    lea     r9, [rel m_rng_in]
    call    mg_vault_save
    test    rax, rax
    mov     edi, 70
    js      fail_code
    cmp     dword [rel m_flush_cnt], 0
    mov     edi, 71
    jne     fail_code
    mov     edi, 1
    call    mg_vault_get_slot
    cmp     dword [rax + MGS_CONV_PARITY], 1
    mov     edi, 72
    jne     fail_code

    ; ========================================================================
    ; TEST 4: TP=2 FULL_VAULT KV byte counts for K8V4, FP4-NoPE, and FP16
    ; ========================================================================
    ; K8V4: 2 * 16 * 32 * 832 = 851,968
    mov     dword [rel g_mg_kv_mode], MG_KVM_K8V4
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 832)
    mov     edi, 2
    mov     esi, 32
    mov     edx, 6
    mov     ecx, 100
    mov     r8d, 1
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    mov     edi, 73
    js      fail_code
    mov     edi, 2
    call    mg_vault_get_slot
    mov     rcx, (2 * 16 * 32 * 832)
    cmp     [rax + MGS_KV_BYTES], rcx
    mov     edi, 74
    jne     fail_code

    ; FP4-NoPE: 2 * 16 * 32 * 640 = 655,360
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP4
    mov     qword [rel g_kv_fp4_layer_bytes], (4096 * 640)
    mov     edi, 3
    mov     esi, 32
    mov     edx, 7
    mov     ecx, 101
    mov     r8d, 1
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    mov     edi, 75
    js      fail_code
    mov     edi, 3
    call    mg_vault_get_slot
    mov     rcx, (2 * 16 * 32 * 640)
    cmp     [rax + MGS_KV_BYTES], rcx
    mov     edi, 76
    jne     fail_code

    ; FP16: 2 * 16 * 32 * 2048 = 2,097,152
    mov     dword [rel g_mg_kv_mode], MG_KVM_FP16
    mov     edi, 4
    mov     esi, 32
    mov     edx, 8
    mov     ecx, 102
    mov     r8d, 1
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    mov     edi, 77
    js      fail_code
    mov     edi, 4
    call    mg_vault_get_slot
    mov     rcx, (2 * 16 * 32 * 2048)
    cmp     [rax + MGS_KV_BYTES], rcx
    mov     edi, 78
    jne     fail_code

    ; Restore Q8 mode for slot 0 restore test
    mov     dword [rel g_mg_kv_mode], MG_KVM_Q8
    mov     qword [rel g_kv_q8_layer_bytes], (4096 * 1088)

    ; ========================================================================
    ; TEST 5: TP=2 rank-parallel restore + BOTH rank 0 & rank 1 CTRL_PB_MG_OFF L1D inv
    ; ========================================================================
    mov     rax, 0xDEADBEEFCAFEBABE
    mov     [rel g_ctrl_buf0 + 0], rax          ; static PB sentinel rank 0
    mov     [rel g_ctrl_buf1 + 0], rax          ; static PB sentinel rank 1
    mov     dword [rel g_conv_parity], 1
    mov     dword [rel g_kv_fp16_valid_end], 500
    mov     dword [rel g_df2_prev_a], 5
    mov     dword [rel g_df2_n_ctx], 5
    mov     dword [rel m_ev_cnt], 0
    mov     dword [rel m_comp_cnt], 0
    mov     dword [rel m_comp_cnt + 4], 0
    mov     qword [rel m_rng_out], 0
    mov     qword [rel m_rng_out + 8], 0

    xor     edi, edi                            ; slot 0
    mov     esi, 1                              ; restore_kv = 1
    lea     rdx, [rel m_rng_out]
    call    mg_vault_restore
    test    rax, rax
    mov     edi, 80
    js      fail_code

    ; Exact event ordering: [SUB_R0, SUB_R1, WAIT_R0, WAIT_R1, COMP_R0, WAIT_COMP_R0, COMP_R1, WAIT_COMP_R1]
    cmp     dword [rel m_ev_cnt], 8
    mov     edi, 81
    jne     fail_code
    cmp     dword [rel m_ev_log + 0], EV_ACE_SUB_R0
    mov     edi, 82
    jne     fail_code
    cmp     dword [rel m_ev_log + 4], EV_ACE_SUB_R1
    mov     edi, 83
    jne     fail_code
    cmp     dword [rel m_ev_log + 8], EV_WAIT_ACE_R0
    mov     edi, 84
    jne     fail_code
    cmp     dword [rel m_ev_log + 12], EV_WAIT_ACE_R1
    mov     edi, 85
    jne     fail_code
    cmp     dword [rel m_ev_log + 16], EV_COMP_R0
    mov     edi, 86
    jne     fail_code
    cmp     dword [rel m_ev_log + 20], EV_WAIT_COMP_R0
    mov     edi, 87
    jne     fail_code
    cmp     dword [rel m_ev_log + 24], EV_COMP_R1
    mov     edi, 88
    jne     fail_code
    cmp     dword [rel m_ev_log + 28], EV_WAIT_COMP_R1
    mov     edi, 89
    jne     fail_code

    ; Verify CTRL_PB_MG_OFF used on BOTH ranks & G_CTRL_VA+0 untouched
    lea     rax, [rel g_ctrl_buf0 + CTRL_PB_MG_OFF]
    cmp     [rel m_comp_pb], rax
    mov     edi, 90
    jne     fail_code
    lea     rax, [rel g_ctrl_buf1 + CTRL_PB_MG_OFF]
    cmp     [rel m_comp_pb + 8], rax
    mov     edi, 91
    jne     fail_code
    cmp     dword [rel m_comp_dwords], 10
    mov     edi, 92
    jne     fail_code
    cmp     dword [rel m_comp_dwords + 4], 10
    mov     edi, 93
    jne     fail_code
    cmp     dword [rel g_ctrl_buf0 + CTRL_PB_MG_OFF], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     edi, 94
    jne     fail_code
    cmp     dword [rel g_ctrl_buf0 + CTRL_PB_MG_OFF + 4], NVC3C0_INV_GLOBAL_DATA_VAL
    mov     edi, 95
    jne     fail_code
    cmp     dword [rel g_ctrl_buf1 + CTRL_PB_MG_OFF], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    mov     edi, 96
    jne     fail_code
    cmp     dword [rel g_ctrl_buf1 + CTRL_PB_MG_OFF + 4], NVC3C0_INV_GLOBAL_DATA_VAL
    mov     edi, 97
    jne     fail_code
    mov     rax, 0xDEADBEEFCAFEBABE
    cmp     [rel g_ctrl_buf0 + 0], rax
    mov     edi, 98
    jne     fail_code
    cmp     [rel g_ctrl_buf1 + 0], rax
    mov     edi, 99
    jne     fail_code
    cmp     dword [rel m_active_gpu], 0
    mov     edi, 100
    jne     fail_code

    ; Verify restored metadata + RNG + DFlash2 reset
    cmp     dword [rel g_conv_parity], 0
    mov     edi, 101
    jne     fail_code
    cmp     dword [rel g_kv_fp16_valid_end], 32
    mov     edi, 102
    jne     fail_code
    cmp     dword [rel g_df2_prev_a], 0
    mov     edi, 103
    jne     fail_code
    cmp     dword [rel g_df2_n_ctx], 0
    mov     edi, 104
    jne     fail_code
    cmp     dword [rel g_df2_ctx_len], 32
    mov     edi, 105
    jne     fail_code
    cmp     dword [rel g_df2_anchor_tok], 4242
    mov     edi, 106
    jne     fail_code
    mov     rax, 0x1122334455667788
    cmp     [rel m_rng_out], rax
    mov     edi, 107
    jne     fail_code
    mov     rax, 0x99AABBCCDDEEFF00
    cmp     [rel m_rng_out + 8], rax
    mov     edi, 108
    jne     fail_code

    ; ========================================================================
    ; TEST 6: TP=1 zero-regression (peer GPU 1 vault, 156 MiB stride, rank 0 L1D only)
    ; ========================================================================
    call    reset_mocks
    mov     dword [rel g_tp1_mode], 1
    mov     dword [rel g_peer_enabled], 1
    mov     dword [rel df2_enabled], 0
    mov     dword [rel g_nvl_vault_slots], 8
    mov     dword [rel g_nvl_vault_full], 0
    call    mg_state_alloc_flags
    cmp     esi, GPU_ALLOC_PEER
    mov     edi, 110
    jne     fail_code

    call    mg_vault_init
    test    rax, rax
    mov     edi, 111
    js      fail_code
    cmp     dword [rel g_mg_mode_tp2], 0
    mov     edi, 112
    jne     fail_code
    mov     rcx, (156 << 20)
    cmp     qword [rel g_mg_slot_stride], rcx
    mov     edi, 113
    jne     fail_code
    cmp     dword [rel m_alloc_cnt], 1
    mov     edi, 114
    jne     fail_code
    cmp     dword [rel m_alloc_rank], 1
    mov     edi, 115
    jne     fail_code
    cmp     dword [rel m_alloc_flags], GPU_ALLOC_PEER
    mov     edi, 116
    jne     fail_code
    xor     edi, edi
    call    mg_vault_get_slot
    cmp     qword [rax + MGS_SLOT_VA1], 0
    mov     edi, 117
    jne     fail_code

    ; TP=1 save -> ONLY rank 0 Async CE
    mov     dword [rel m_ev_cnt], 0
    xor     edi, edi
    mov     esi, 20
    mov     edx, 4
    mov     ecx, 999
    xor     r8d, r8d
    xor     r9d, r9d
    call    mg_vault_save
    test    rax, rax
    mov     edi, 118
    js      fail_code
    cmp     dword [rel m_ev_cnt], 2
    mov     edi, 119
    jne     fail_code
    cmp     dword [rel m_ev_log + 0], EV_ACE_SUB_R0
    mov     edi, 120
    jne     fail_code
    cmp     dword [rel m_ev_log + 4], EV_WAIT_ACE_R0
    mov     edi, 121
    jne     fail_code

    ; TP=1 restore -> ONLY rank 1 Async CE + ONLY rank 0 L1D inv
    mov     dword [rel m_ev_cnt], 0
    xor     edi, edi
    xor     esi, esi
    xor     edx, edx
    call    mg_vault_restore
    test    rax, rax
    mov     edi, 122
    js      fail_code
    cmp     dword [rel m_ev_cnt], 4
    mov     edi, 123
    jne     fail_code
    cmp     dword [rel m_ev_log + 0], EV_ACE_SUB_R1
    mov     edi, 124
    jne     fail_code
    cmp     dword [rel m_ev_log + 4], EV_WAIT_ACE_R1
    mov     edi, 125
    jne     fail_code
    cmp     dword [rel m_ev_log + 8], EV_COMP_R0
    mov     edi, 126
    jne     fail_code
    cmp     dword [rel m_ev_log + 12], EV_WAIT_COMP_R0
    mov     edi, 127
    jne     fail_code

    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "test_mg_abi.asm"
            obj = pathlib.Path(td) / "test_mg_abi.o"
            exe = pathlib.Path(td) / "test_mg_abi"
            src.write_text(harness, encoding="utf-8", newline="\n")
            r_asm = subprocess.run(
                [
                    "nasm",
                    "-Werror",
                    "-f",
                    "elf64",
                    f"-I{ROOT / 'engine' / 'driver'}",
                    f"-I{ROOT / 'engine' / 'qwen38'}",
                    "-o",
                    str(obj),
                    str(src),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_asm.returncode, 0, f"nasm failed:\n{r_asm.stderr}")
            r_ld = subprocess.run(
                ["ld", "-static", "-nostdlib", "-o", str(exe), str(obj)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r_ld.returncode, 0, f"ld failed:\n{r_ld.stderr}")
            r_run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(
                r_run.returncode,
                0,
                f"Mind-Git ABI harness failed at assertion code {r_run.returncode}\nstdout={r_run.stdout}\nstderr={r_run.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
