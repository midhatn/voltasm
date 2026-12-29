; ============================================================================
; loop_engine.inc -- Project Diamond-Loop Dual-V100 TP=2 Runtime & Graph Engine
;   - 682-key .dloop v3 FP16 & .safetensors loader with TP=2 HF->local GDN
;     V-head permutation (matching Diamond VFP6 & GGUF identically!)
;   - Dedicated Looped B<=8 Main Graph + DFlash2 TreeWY (K10) Spec-Verify &
;     In-Place Commit Graphs in isolated g_loop_qmd_va (0.0% stock impact!)
;   - 80-SM/GPU (160-SM Dual-V100) persistent cooperative FP16 K1_v2/K2_v2/
;     K3_v2 with K2_v2 fused downstream input_layernorm epilogue
;   - Supports BOTH v3/v3.1 (delta_rms_match=0) AND v4/v4.1 (delta_rms_match=1),
;     token-ID <think>-only LoopCD-Hidden (K4), CHASE (K5), EchoLock/Riccati
;     (K6), TreeWY (K10), BallotCompact (K11), and pfx_set_namespace_salt!
;   - Part 2: --bench-loop live Dual-V100 silicon verification & A/B suite.
; ============================================================================

%ifndef LOOP_ENGINE_INC
%define LOOP_ENGINE_INC

; --- External SM70 Loop Kernels (11 kernels in kernels_loop_adapter_sm70.asm) ---
extern k_loop_workspace_entry_sm70
extern k_loop_layer_mixer_sm70
extern k_loop_lora_shared_a_add_sm70
extern k_loop_cd_hidden_sm70
extern k_loop_gdn_chase_decay_sm70
extern k_loop_echolock_riccati_sm70
extern k_loop_workspace_entry_v2_sm70
extern k_loop_layer_mixer_v2_sm70
extern k_loop_lora_shared_a_add_v2_sm70
extern k_loop_treewy_gdn_verify_sm70
extern k_loop_ballot_compact_sm70
extern gg_tok_think_open, gg_tok_think_close, write_f64_2dp

; --- Exported Globals for main.asm / serve_runtime.inc / pr4 / dflash2 ---
global g_loop_path, g_loop_t, g_loop_cd_mode, g_loop_omega
global g_loop_echolock, g_loop_riccati, g_loop_chase, g_bench_loop
global g_loop_req_t_override, g_loop_active, g_loop_eff_t
global g_loop_in_think, g_loop_cd_think_steps, g_loop_cd_nonthink_steps
global g_loop_st_va, g_loop_kv_va, g_loop_kv_q8_va
global q38_loop_init, q38_loop_reset, q38_loop_shutdown
global q38_loop_effective_t, q38_loop_mix_ns_salt
global q38_loop_reset_seq, q38_loop_reset_seq_empty, q38_loop_feed_tokens
global q38_loop_clip_prefill_chunk, q38_loop_ensure_compiled_t
global q38_loop_on_token, q38_loop_sync_conv_for_spec
global q38_loop_forward_batch, q38_loop_spec_verify, q38_loop_spec_commit
global q38_loop_print_stats, q38_run_bench_loop

; --- Dedicated non-overlapping pushbuffer slots inside G_CTRL_VA (0x0600..0x087F) ---
; (0x0480=VIS_TMP, 0x0500=HGCA_ONE, 0x0580=PBT; 0x0600..0x0FFF is 100% free before CTRL_SEM_OFF=0x1000!)
%define CTRL_PB_LOOP_MAIN_OFF   0x0600
%define CTRL_PB_LOOP_SPEC_OFF   0x0680
%define CTRL_PB_LOOP_COMMIT_OFF 0x0700
%define CTRL_PB_LOOP_BENCH_OFF  0x0780
%define CTRL_PB_LOOP_VIS_OFF    0x0800

; --- Dedicated Looped QMD BAR1 slab (6 MiB = 6144 QMD slots per GPU) ---
%define MAX_LOOP_QMDS           6144
%define LOOP_QMD_SLAB_BYTES     (MAX_LOOP_QMDS * QSLOT_STRIDE)

; --- Dedicated Looped FP16 Weight Slab (144 MiB per GPU; ~103 MiB used) ---
%define LOOP_WEIGHT_SLAB_BYTES  (144 << 20)

; --- Extra-pass GDN State Layout per pass (19.50 MiB/GPU/extra_pass) ---
%define LOOP_ST_CONV0_OFF       0x0000000               ; 12 * 61,440 = 737,280 B
%define LOOP_ST_CONV1_OFF       0x00C0000               ; 12 * 61,440 = 737,280 B
%define LOOP_ST_SSM_OFF         0x0180000               ; 12 * 1,572,864 = 18,874,368 B (0x1200000)
%define LOOP_ST_PASS_STRIDE     0x1380000               ; 20,447,232 B (19.50 MiB)

; --- Extra-pass FP16 KV Layout per pass (32 MiB/GPU/extra_pass: 4 FA layers K + 4 V) ---
%define LOOP_KV_V_OFF           (4 * KV_LAYER_BYTES)    ; 16 MiB
%define LOOP_KV_PASS_STRIDE     (8 * KV_LAYER_BYTES)    ; 32 MiB

; --- Looped Scratch Slab (2 MiB/GPU, zeroed on init) ---
%define LOOP_SCR_TOTAL_BYTES    0x0200000
%define LP_SCR_COOP_OFF         0x000000                ; 16 KiB L2 cooperative barrier scratch
%define LP_SCR_ANCHOR_OFF       0x008000                ; [8, 5120] f32 (160 KiB)
%define LP_SCR_PREV_S_OFF       0x030000                ; [8, 5120] f32 (160 KiB)
%define LP_SCR_FIRST_S_OFF      0x058000                ; [8, 5120] f32 (160 KiB)
%define LP_SCR_PREVD_OFF        0x080000                ; [8, 5120] f32 (160 KiB)
%define LP_SCR_METRICS_OFF      0x0D0000                ; [8, 4] f32 (128 B)
%define LP_SCR_CONST_OFF        0x0D0200                ; [0.0f, 1.0f] scalar f32 constants

; --- Looped DFlash2 TreeWY Spec Buffer per virtual GDN slot (356 KiB) ---
%define LP_SPEC_CONVH_OFF       0x00000                 ; [11, 5120] f32 (225,280 B)
%define LP_SPEC_KVPOST_OFF      0x38000                 ; [8, 4096]  f32 (131,072 B, curr_slot=0)
%define LP_SPEC_SA_OFF          0x58000                 ; [8, 64]    f32 (2,048 B: +0=g, +128B=log2_g)
%define LP_SPEC_SB_OFF          0x58800                 ; [8, 64]    f32 (2,048 B: +0=beta)
%define LP_SPEC_LAYER_STRIDE    0x59000                 ; 364,544 B (356 KiB)

; --- Manifest Tensor Entry (32 bytes, max 1024 entries) ---
%define LP_MAX_TENSORS          1024
%define LPT_NAME_PTR            0
%define LPT_NAME_LEN            8
%define LPT_DTYPE               12                      ; 0=F32, 1=F16, 2=BF16
%define LPT_DATA_PTR            16
%define LPT_NBYTES              24
%define LPT_SIZE                32

; --- WorkspaceEntry GPU VA Table (80 bytes/rank) ---
%define LPWE_NORM_A             0
%define LPWE_NORM_S             8
%define LPWE_ENTRY_A            16
%define LPWE_ENTRY_B            24
%define LPWE_GS_BASE            32
%define LPWE_GS_PASS            40
%define LPWE_GS_REM             48
%define LPWE_GM_BASE            56
%define LPWE_GM_PASS            64
%define LPWE_GM_REM             72
%define LPWE_SIZE               80

; --- Core LayerMixer GPU VA Table (80 bytes/layer/rank) ---
%define LPMX_NORM               0
%define LPMX_MIX_A              8
%define LPMX_MIX_B              16
%define LPMX_DK_BASE            24
%define LPMX_DK_PASS            32
%define LPMX_DK_REM             40
%define LPMX_G_BASE             48
%define LPMX_G_PASS             56
%define LPMX_G_REM              64
%define LPMX_SIZE               80

; --- Per-Layer LoRA GPU VA Table (256 bytes/layer/rank, unified GDN/FA/Coda) ---
; Group 0 (3-target fused QKV+a+b for GDN or Q+K+V for FA):
%define LPL_G0_ACAT             0
%define LPL_G0_B0               8
%define LPL_G0_PD0              16
%define LPL_G0_RD0              24
%define LPL_G0_B1               32
%define LPL_G0_PD1              40
%define LPL_G0_RD1              48
%define LPL_G0_B2               56
%define LPL_G0_PD2              64
%define LPL_G0_RD2              72
; Group 1 (out_proj for GDN or o_proj for FA):
%define LPL_G1_A                80
%define LPL_G1_B                88
%define LPL_G1_PD               96
%define LPL_G1_RD               104
; Group 2 (mlp.up_proj):
%define LPL_G2_A                112
%define LPL_G2_B                120
%define LPL_G2_PD               128
%define LPL_G2_RD               136
; Group 3 (mlp.down_proj):
%define LPL_G3_A                144
%define LPL_G3_B                152
%define LPL_G3_PD               160
%define LPL_G3_RD               168
%define LPL_SIZE                256

%define LP_MAX_COMMIT_TWY       96

section .rodata
align 16
lp_hfv_lut:
    db 0,3,6,9,12,15,18,21, 1,4,7,10,13,16,19,22, 2,5,8,11,14,17,20,23

; Key suffix strings for manifest lookups
lp_s_we_na:     db "workspace_entry.norm_a.weight", 0
lp_s_we_ns:     db "workspace_entry.norm_s.weight", 0
lp_s_we_ea:     db "workspace_entry.entry_a", 0
lp_s_we_eb:     db "workspace_entry.entry_b", 0
lp_s_we_gsb:    db "workspace_entry.g_state_base", 0
lp_s_we_gsp:    db "workspace_entry.g_state_pass", 0
lp_s_we_gsr:    db "workspace_entry.g_state_rem", 0
lp_s_we_gmb:    db "workspace_entry.g_mix_base", 0
lp_s_we_gmp:    db "workspace_entry.g_mix_pass", 0
lp_s_we_gmr:    db "workspace_entry.g_mix_rem", 0

lp_s_p_core:    db "core_steps.", 0
lp_s_p_coda:    db "coda.", 0
lp_s_mx_n:      db ".mixer.norm.weight", 0
lp_s_mx_a:      db ".mixer.mix_a", 0
lp_s_mx_b:      db ".mixer.mix_b", 0
lp_s_mx_dkb:    db ".mixer.delta_kappa", 0
lp_s_mx_dkp:    db ".mixer.dkappa_pass", 0
lp_s_mx_dkr:    db ".mixer.dkappa_rem", 0
lp_s_mx_gb:     db ".mixer.gamma", 0
lp_s_mx_gp:     db ".mixer.gamma_pass", 0
lp_s_mx_gr:     db ".mixer.gamma_rem", 0

lp_s_l_gdn_qkv: db ".layer.linear_attn.in_proj_qkv.", 0
lp_s_l_gdn_a:   db ".layer.linear_attn.in_proj_a.", 0
lp_s_l_gdn_b:   db ".layer.linear_attn.in_proj_b.", 0
lp_s_l_gdn_o:   db ".layer.linear_attn.out_proj.", 0
lp_s_l_att_q:   db ".layer.self_attn.q_proj.", 0
lp_s_l_att_k:   db ".layer.self_attn.k_proj.", 0
lp_s_l_att_v:   db ".layer.self_attn.v_proj.", 0
lp_s_l_att_o:   db ".layer.self_attn.o_proj.", 0
lp_s_l_mlp_u:   db ".layer.mlp.up_proj.", 0
lp_s_l_mlp_d:   db ".layer.mlp.down_proj.", 0

lp_s_c_gdn_qkv: db ".linear_attn.in_proj_qkv.", 0
lp_s_c_gdn_a:   db ".linear_attn.in_proj_a.", 0
lp_s_c_gdn_b:   db ".linear_attn.in_proj_b.", 0
lp_s_c_gdn_o:   db ".linear_attn.out_proj.", 0
lp_s_c_att_q:   db ".self_attn.q_proj.", 0
lp_s_c_att_k:   db ".self_attn.k_proj.", 0
lp_s_c_att_v:   db ".self_attn.v_proj.", 0
lp_s_c_att_o:   db ".self_attn.o_proj.", 0
lp_s_c_mlp_u:   db ".mlp.up_proj.", 0
lp_s_c_mlp_d:   db ".mlp.down_proj.", 0

lp_s_la:        db "lora_a", 0
lp_s_lb:        db "lora_b", 0
lp_s_pd:        db "pass_delta", 0
lp_s_rd:        db "rem_delta", 0

lp_s_f16:       db "float16", 0
lp_s_f32:       db "float32", 0
lp_s_bf16:      db "bfloat16", 0
lp_s_st_f16:    db "F16", 0
lp_s_st_f32:    db "F32", 0
lp_s_st_bf16:   db "BF16", 0

lp_s_k_name:    db '"name"', 0
lp_s_k_dtype:   db '"dtype"', 0
lp_s_k_off:     db '"offset"', 0
lp_s_k_nbytes:  db '"nbytes"', 0
lp_s_k_doffs:   db '"data_offsets"', 0
lp_s_k_tensors: db '"tensors"', 0

msg_lp_open_err: db "[loop] ERROR: failed to open loop adapter file!", 10, 0
msg_lp_man_err:  db "[loop] ERROR: failed to parse loop adapter manifest!", 10, 0
msg_lp_key_err:  db "[loop] ERROR: missing required adapter tensor key: ", 0
msg_lp_vram_err: db "[loop] ERROR: failed to allocate Dual-V100 loop VRAM!", 10, 0
msg_lp_qmd_err:  db "[loop] ERROR: looped QMD graph exceeded MAX_LOOP_QMDS!", 10, 0
msg_lp_zero_warn:  db "[loop] WARNING: adapter weights are all-zero (untrained sidecar); skipping loop injection (0 extra VRAM)", 10, 0
msg_lp_zero_bench: db "[loop] WARNING: adapter weights are all-zero (--bench-loop active; proceeding for timing only)", 10, 0
msg_lp_ok_a:     db "[loop] Project Diamond-Loop ready: T=", 0
msg_lp_ok_b:     db " (T_max=", 0
msg_lp_ok_c:     db ", keys=", 0
msg_lp_ok_d:     db ", delta_rms_match=", 0
msg_lp_ok_e:     db ", weights=", 0
msg_lp_ok_f:     db " MiB/GPU, state+QMD=", 0
msg_lp_ok_g:     db " MiB/GPU, LoopCD=", 0
msg_lp_cd_off:   db "off", 0
msg_lp_cd_hid:   db "hidden", 0
msg_lp_cd_log:   db "hidden(logits-alias)", 0
msg_lp_ok_end:   db ")", 10, 0
msg_lp_stat_a:   db "[loop] calls=", 0
msg_lp_stat_b:   db " cd_think_steps=", 0
msg_lp_stat_c:   db " cd_nonthink_steps=", 0
msg_lp_stat_d:   db " in_think=", 0
msg_lp_nl:       db 10, 0

align 8
lp_d_1m:         dq 1048576.0
lp_f_zero:       dd 0x00000000
lp_f_one:        dd 0x3f800000
lp_f_1e5:        dd 0x3727c5ac                  ; 1e-5f
lp_f_1e6:        dd 0x358637bd                  ; 1e-6f
lp_s_ext_dloop:  db ".dloop", 0
lp_s_ext_st:     db ".safetensors", 0
align 16

section .data
align 8
g_loop_path:            dq 0
g_loop_t:               dd 2
g_loop_cd_mode:         dd 0                    ; 0=off, 1=hidden, 2=logits
g_loop_omega:           dd 0x3e19999a           ; 0.15f
g_loop_echolock:        dd 0
g_loop_riccati:         dd 0
g_loop_chase:           dd 0
g_bench_loop:           dd 0
g_loop_req_t_override:  dd 0
g_loop_active:          dd 0
g_loop_eff_t:           dd 1
g_loop_in_think:        dd 0

section .bss
alignb 64
g_loop_adapter_hash:    resq 1
g_loop_weight_bytes:    resq 1
g_loop_state_bytes:     resq 1
g_loop_cd_think_steps:  resq 1
g_loop_cd_nonthink_steps: resq 1
g_loop_total_calls:     resq 1
g_loop_last_main_B:     resd 1
g_loop_last_spec_B:     resd 1
g_loop_ar_seq:          resd 1
g_loop_n_tensors:       resd 1
g_loop_w_cursor:        resq 2

g_loop_laf:             resb LAF_SIZE
g_loop_ctrl_ctx:        resb LCTX_SIZE
g_loop_echo_cfg:        resb LECHO_SIZE
g_loop_echo_st:         resb LEST_SIZE

g_loop_qmd_va:          resq 2
g_loop_nqmd:            resd 2
g_loop_cur_gstart:      resd 2
g_loop_main_first:      resq 2
g_loop_main_last:       resq 2
g_loop_main_l0_norm:    resq 2
g_loop_compiled_t:      resd 1
alignb 16
g_loop_main_npatch:     resd 2
g_loop_spec_first:      resq 2
g_loop_spec_last:       resq 2
g_loop_spec_npatch:     resd 2
g_loop_commit_first:    resq 2
g_loop_commit_last:     resq 2
g_loop_bench_first:     resq 2
g_loop_bench_last:      resq 2

g_loop_cd_qmd:          resq 2
g_loop_spec_cd_qmd:     resq 2
g_loop_main_lmh_qmd:    resq 2
g_loop_spec_lmh_qmd:    resq 2
g_loop_commit_ntwy:     resd 2
g_loop_commit_twy_qmds: resq (2 * LP_MAX_COMMIT_TWY)

g_loop_w_va:            resq 2
g_loop_st_va:           resq 2
g_loop_kv_va:           resq 2
g_loop_kv_q8_va:        resq 2
g_loop_scr_va:          resq 2
g_loop_spec_va:         resq 2

g_lp_we:                resb (2 * LPWE_SIZE)
g_lp_mix:               resb (2 * 16 * LPMX_SIZE)
g_lp_clora:             resb (2 * 16 * LPL_SIZE)
g_lp_coda:              resb (2 * 12 * LPL_SIZE)

g_loop_tensors:         resb (LP_MAX_TENSORS * LPT_SIZE)
g_loop_main_patch_arr:  resb (2 * 2048 * 16)
g_loop_spec_patch_arr:  resb (2 * 2048 * 16)
g_lp_key_buf:           resb 256
g_lp_path_buf:          resb 1024

section .text

; ============================================================================
; 1. Small Utility Helpers (SplitMix64, String/Key Builder, FP16/BF16 Convert)
; ============================================================================

; lp_splitmix64(rdi = x) -> rax = mixed u64
lp_splitmix64:
    mov     rax, 0x9e3779b97f4a7c15
    add     rdi, rax
    mov     rax, rdi
    shr     rax, 30
    xor     rdi, rax
    mov     rax, 0xbf58476d1ce4e5b9
    imul    rdi, rax
    mov     rax, rdi
    shr     rax, 27
    xor     rdi, rax
    mov     rax, 0x94d049bb133111eb
    imul    rdi, rax
    mov     rax, rdi
    shr     rax, 31
    xor     rax, rdi
    ret

; lp_append_cstr(rdi = dst, rsi = src) -> rax = end_ptr (pointing at NUL)
lp_append_cstr:
.lp:
    mov     al, [rsi]
    mov     [rdi], al
    test    al, al
    jz      .dn
    inc     rdi
    inc     rsi
    jmp     .lp
.dn:
    mov     rax, rdi
    ret

; lp_append_u32(rdi = dst, esi = val) -> rax = end_ptr (writes decimal ASCII + NUL)
lp_append_u32:
    mov     eax, esi
    cmp     eax, 10
    jb      .d1
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    mov     [rdi], al
    add     dl, '0'
    mov     [rdi + 1], dl
    mov     byte [rdi + 2], 0
    lea     rax, [rdi + 2]
    ret
.d1:
    add     al, '0'
    mov     [rdi], al
    mov     byte [rdi + 1], 0
    lea     rax, [rdi + 1]
    ret

; lp_f32_to_f16(edi = u32 f32_bits) -> ax = u16 IEEE-754 half (round-to-nearest-even)
lp_f32_to_f16:
    mov     eax, edi
    mov     edx, eax
    shr     edx, 16
    and     edx, 0x8000                         ; sign bit in bit 15
    and     eax, 0x7fffffff                     ; abs(x)
    cmp     eax, 0x477fe000                     ; >= 65504.0 -> Inf / clamp max finite
    jb      .norm_chk
    cmp     eax, 0x7f800000
    ja      .nan
    or      edx, 0x7bff                         ; clamp huge finite to 65504.0 (safer for weights!)
    mov     eax, edx
    ret
.nan:
    or      edx, 0x7e00
    mov     eax, edx
    ret
.norm_chk:
    cmp     eax, 0x38800000                     ; < 2^-14 (subnormal or zero)
    jae     .normal
    cmp     eax, 0x33000000                     ; < 2^-25 -> zero
    jae     .subnorm
    mov     eax, edx
    ret
.subnorm:
    mov     ecx, eax
    shr     ecx, 23                             ; exp
    and     eax, 0x007fffff
    or      eax, 0x00800000                     ; implicit 1
    mov     r8d, 125
    sub     r8d, ecx                            ; shift = 125 - exp (13..23; +1 shr 1 -> 126-exp!)
    mov     ecx, r8d
    shr     eax, cl
    add     eax, 1
    shr     eax, 1
    or      eax, edx
    ret
.normal:
    sub     eax, 0x38000000                     ; bias -112
    mov     ecx, eax
    shr     ecx, 13
    and     ecx, 1                              ; round-to-even LSB
    add     eax, 0x00000fff
    add     eax, ecx
    shr     eax, 13
    or      eax, edx
    ret

; lp_f16_to_f32(edi = u16 half) -> eax = u32 f32_bits
lp_f16_to_f32:
    movzx   eax, di
    mov     edx, eax
    and     edx, 0x8000
    shl     edx, 16                             ; sign in bit 31
    mov     ecx, eax
    shr     ecx, 10
    and     ecx, 0x1f                           ; exp
    and     eax, 0x03ff                         ; mant
    test    ecx, ecx
    jz      .sub
    cmp     ecx, 31
    je      .inf
    add     ecx, 112
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    ret
.inf:
    shl     eax, 13
    or      eax, 0x7f800000
    or      eax, edx
    ret
.sub:
    test    eax, eax
    jz      .zero
    mov     ecx, 113
.slp:
    test    eax, 0x0400
    jnz     .sdn
    shl     eax, 1
    dec     ecx
    jmp     .slp
.sdn:
    and     eax, 0x03ff
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    ret
.zero:
    mov     eax, edx
    ret

; lp_copy_to_f16(rdi = dst_f16, rsi = src, edx = n_elems, ecx = src_dtype [0=F32,1=F16,2=BF16])
lp_copy_to_f16:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
    cmp     ecx, 1
    je      .cf16_raw
    cmp     ecx, 2
    je      .cf16_bf16
.cf16_f32:
    test    ebx, ebx
    jz      .cf16_done
    mov     edi, [r13]
    call    lp_f32_to_f16
    mov     [r12], ax
    add     r13, 4
    add     r12, 2
    dec     ebx
    jmp     .cf16_f32
.cf16_bf16:
    test    ebx, ebx
    jz      .cf16_done
    movzx   edi, word [r13]
    shl     edi, 16
    call    lp_f32_to_f16
    mov     [r12], ax
    add     r13, 2
    add     r12, 2
    dec     ebx
    jmp     .cf16_bf16
.cf16_raw:
    cld
    mov     rdi, r12
    mov     rsi, r13
    mov     ecx, ebx
    rep     movsw
.cf16_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; lp_copy_to_f32(rdi = dst_f32, rsi = src, edx = n_elems, ecx = src_dtype [0=F32,1=F16,2=BF16])
lp_copy_to_f32:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
    test    ecx, ecx
    jz      .cf32_raw
    cmp     ecx, 2
    je      .cf32_bf16
.cf32_f16:
    test    ebx, ebx
    jz      .cf32_done
    movzx   edi, word [r13]
    call    lp_f16_to_f32
    mov     [r12], eax
    add     r13, 2
    add     r12, 4
    dec     ebx
    jmp     .cf32_f16
.cf32_bf16:
    test    ebx, ebx
    jz      .cf32_done
    movzx   eax, word [r13]
    shl     eax, 16
    mov     [r12], eax
    add     r13, 2
    add     r12, 4
    dec     ebx
    jmp     .cf32_bf16
.cf32_raw:
    cld
    mov     rdi, r12
    mov     rsi, r13
    mov     ecx, ebx
    rep     movsd
.cf32_done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; 2. Manifest Parser (.dloop v1/v2/v3 JSON manifest AND .safetensors JSON)
; ============================================================================

; lp_skip_ws(rdi = cur, rsi = end) -> rax = ptr
lp_skip_ws:
.lp:
    cmp     rdi, rsi
    jae     .dn
    movzx   eax, byte [rdi]
    cmp     al, ' '
    je      .nx
    cmp     al, 9
    je      .nx
    cmp     al, 10
    je      .nx
    cmp     al, 13
    je      .nx
    cmp     al, ':'
    je      .nx
    cmp     al, ','
    je      .nx
    jmp     .dn
.nx:
    inc     rdi
    jmp     .lp
.dn:
    mov     rax, rdi
    ret

; lp_parse_json_u64(rdi = cur, rsi = end) -> rax = val, rdx = next_ptr
lp_parse_json_u64:
    call    lp_skip_ws
    mov     rdi, rax
    xor     eax, eax
.lp:
    cmp     rdi, rsi
    jae     .dn
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .dn
    imul    rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.dn:
    mov     rdx, rdi
    ret

; lp_parse_json_str(rdi = cur, rsi = end) -> rax = str_ptr (or 0), edx = len, rcx = next_ptr
lp_parse_json_str:
    call    lp_skip_ws
    mov     rdi, rax
    cmp     rdi, rsi
    jae     .fail
    cmp     byte [rdi], '"'
    jne     .fail
    inc     rdi
    mov     rax, rdi
.lp:
    cmp     rdi, rsi
    jae     .fail
    cmp     byte [rdi], '"'
    je      .ok
    inc     rdi
    jmp     .lp
.ok:
    mov     rdx, rdi
    sub     rdx, rax
    lea     rcx, [rdi + 1]
    ret
.fail:
    xor     eax, eax
    xor     edx, edx
    mov     rcx, rdi
    ret

; lp_find_substr(rdi = hay, rsi = end, rdx = needle_cstr) -> rax = ptr after needle or 0
lp_find_substr:
    push    rbx
    push    r12
    mov     r12, rdx
    ; compute needle len in rbx
    xor     ebx, ebx
.nlen:
    cmp     byte [r12 + rbx], 0
    je      .nlen_ok
    inc     rbx
    jmp     .nlen
.nlen_ok:
    mov     rax, rsi
    sub     rax, rbx
    jb      .nf
.slp:
    cmp     rdi, rax
    ja      .nf
    xor     ecx, ecx
.cmp:
    cmp     rcx, rbx
    jae     .hit
    mov     r8b, [rdi + rcx]
    cmp     r8b, [r12 + rcx]
    jne     .nxt
    inc     rcx
    jmp     .cmp
.nxt:
    inc     rdi
    jmp     .slp
.hit:
    lea     rax, [rdi + rbx]
    pop     r12
    pop     rbx
    ret
.nf:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; lp_parse_dtype(rdi = str_ptr, esi = len) -> eax = 0(F32), 1(F16), 2(BF16)
lp_parse_dtype:
    cmp     esi, 7
    je      .chk7
    cmp     esi, 8
    je      .chk8
    cmp     esi, 3
    je      .chk3
    cmp     esi, 4
    je      .chk4
    xor     eax, eax
    ret
.chk7:
    ; "float16" vs "float32"
    cmp     byte [rdi + 5], '1'
    je      .ret_f16
    xor     eax, eax
    ret
.chk8:
    ; "bfloat16"
    mov     eax, 2
    ret
.chk3:
    ; "F16" vs "F32"
    cmp     byte [rdi + 1], '1'
    je      .ret_f16
    xor     eax, eax
    ret
.chk4:
    ; "BF16"
    mov     eax, 2
    ret
.ret_f16:
    mov     eax, 1
    ret

; lp_parse_manifest() -> eax = 0 on success, -1 on error
; Parses g_loop_laf manifest (both .dloop and .safetensors!) into g_loop_tensors[].
lp_parse_manifest:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     dword [rel g_loop_n_tensors], 0
    mov     r12, [rel g_loop_laf + LAF_MANIFEST_PTR]
    mov     r13d, [rel g_loop_laf + LAF_MANIFEST_LEN]
    add     r13, r12                            ; r13 = manifest_end
    mov     r14, [rel g_loop_laf + LAF_DATA_PTR]
    mov     eax, [rel g_loop_laf + LAF_FORMAT]
    cmp     eax, LOOP_FMT_SAFETENSORS
    je      .pm_st

    ; --- .dloop v1/v2/v3 JSON manifest: order-independent per-{...} parser inside "tensors":[...] ---
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [rel lp_s_k_tensors]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_err
    mov     rbx, rax
.pm_dl_arr:
    cmp     rbx, r13
    jae     .pm_err
    cmp     byte [rbx], '['
    je      .pm_dl_in
    inc     rbx
    jmp     .pm_dl_arr
.pm_dl_in:
    inc     rbx
.pm_dl_lp:
    cmp     rbx, r13
    jae     .pm_done
    mov     al, [rbx]
    cmp     al, ']'
    je      .pm_done
    cmp     al, '{'
    je      .pm_dl_obj
    inc     rbx
    jmp     .pm_dl_lp
.pm_dl_obj:
    mov     r15, rbx                            ; obj_start
    inc     rbx
.pm_dl_oc:
    cmp     rbx, r13
    jae     .pm_err
    cmp     byte [rbx], '}'
    je      .pm_dl_oc_ok
    inc     rbx
    jmp     .pm_dl_oc
.pm_dl_oc_ok:
    inc     rbx                                 ; rbx = obj_end (past '}')

    ; Extract "name", "dtype", "offset", "nbytes" INDEPENDENTLY inside [r15, rbx)!
    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_name]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_err
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_str
    test    rax, rax
    jz      .pm_err
    mov     [rsp + 0], rax
    mov     [rsp + 8], edx

    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_dtype]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_err
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_str
    test    rax, rax
    jz      .pm_err
    mov     rdi, rax
    mov     esi, edx
    call    lp_parse_dtype
    mov     [rsp + 12], eax

    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_off]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_err
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_u64
    mov     [rsp + 16], rax

    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_nbytes]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_err
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_u64
    mov     [rsp + 24], rax

    ; Store entry in g_loop_tensors
    mov     eax, [rel g_loop_n_tensors]
    cmp     eax, LP_MAX_TENSORS
    jae     .pm_err
    mov     ecx, eax
    inc     dword [rel g_loop_n_tensors]
    shl     rcx, 5                              ; * 32
    lea     rbp, [rel g_loop_tensors]
    add     rbp, rcx
    mov     rax, [rsp + 0]
    mov     [rbp + LPT_NAME_PTR], rax
    mov     eax, [rsp + 8]
    mov     [rbp + LPT_NAME_LEN], eax
    mov     eax, [rsp + 12]
    mov     [rbp + LPT_DTYPE], eax
    mov     rax, [rsp + 16]
    add     rax, r14
    mov     [rbp + LPT_DATA_PTR], rax
    mov     rax, [rsp + 24]
    mov     [rbp + LPT_NBYTES], rax
    jmp     .pm_dl_lp

    ; --- Raw .safetensors JSON header: {"key":{"dtype":"BF16","shape":[...],"data_offsets":[s,e]}, ...} ---
.pm_st:
    mov     rbx, r12
    ; Skip opening '{'
.pm_st_open:
    cmp     rbx, r13
    jae     .pm_done
    cmp     byte [rbx], '{'
    je      .pm_st_in
    inc     rbx
    jmp     .pm_st_open
.pm_st_in:
    inc     rbx
.pm_st_lp:
    mov     rdi, rbx
    mov     rsi, r13
    call    lp_skip_ws
    mov     rbx, rax
    cmp     rbx, r13
    jae     .pm_done
    cmp     byte [rbx], '}'
    je      .pm_done
    mov     rdi, rbx
    mov     rsi, r13
    call    lp_parse_json_str
    test    rax, rax
    jz      .pm_done
    mov     [rsp + 0], rax                      ; key_ptr
    mov     [rsp + 8], edx                      ; key_len
    mov     rbx, rcx

    ; Skip ':' and whitespace, then check if value is '{' or non-object (e.g. "__metadata__":null)!
.pm_st_col:
    cmp     rbx, r13
    jae     .pm_done
    cmp     byte [rbx], ':'
    je      .pm_st_col_ok
    inc     rbx
    jmp     .pm_st_col
.pm_st_col_ok:
    inc     rbx
    mov     rdi, rbx
    mov     rsi, r13
    call    lp_skip_ws
    mov     rbx, rax
    cmp     rbx, r13
    jae     .pm_done
    cmp     byte [rbx], '{'
    je      .pm_st_vo_ok
    ; Non-object JSON value (e.g. "__metadata__": null): skip cleanly to ',' or '}'!
.pm_st_skv:
    cmp     rbx, r13
    jae     .pm_done
    mov     al, [rbx]
    cmp     al, ','
    je      .pm_st_skv_c
    cmp     al, '}'
    je      .pm_done
    inc     rbx
    jmp     .pm_st_skv
.pm_st_skv_c:
    inc     rbx
    jmp     .pm_st_lp
.pm_st_vo_ok:
    mov     r15, rbx                            ; obj start
    ; Find matching '}' of this value object
    xor     ecx, ecx
.pm_st_vc:
    cmp     rbx, r13
    jae     .pm_done
    mov     al, [rbx]
    cmp     al, '{'
    jne     .pm_st_vc1
    inc     ecx
    jmp     .pm_st_vcn
.pm_st_vc1:
    cmp     al, '}'
    jne     .pm_st_vcn
    dec     ecx
    jz      .pm_st_vc_ok
.pm_st_vcn:
    inc     rbx
    jmp     .pm_st_vc
.pm_st_vc_ok:
    inc     rbx                                 ; rbx = right after '}'

    ; Skip "__metadata__"
    cmp     dword [rsp + 8], 12
    jne     .pm_st_parse_obj
    mov     rax, [rsp + 0]
    cmp     word [rax], '__'
    je      .pm_st_lp

.pm_st_parse_obj:
    ; Inside [r15, rbx): extract "dtype" and "data_offsets":[s, e]
    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_dtype]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_st_lp
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_str
    test    rax, rax
    jz      .pm_st_lp
    mov     rdi, rax
    mov     esi, edx
    call    lp_parse_dtype
    mov     [rsp + 12], eax

    mov     rdi, r15
    mov     rsi, rbx
    lea     rdx, [rel lp_s_k_doffs]
    call    lp_find_substr
    test    rax, rax
    jz      .pm_st_lp
    ; Skip to '['
.pm_st_br:
    cmp     rax, rbx
    jae     .pm_st_lp
    cmp     byte [rax], '['
    je      .pm_st_br_ok
    inc     rax
    jmp     .pm_st_br
.pm_st_br_ok:
    inc     rax
    mov     rdi, rax
    mov     rsi, rbx
    call    lp_parse_json_u64
    mov     [rsp + 16], rax                     ; off_start
    mov     rdi, rdx
    mov     rsi, rbx
    call    lp_parse_json_u64
    sub     rax, [rsp + 16]                     ; nbytes = off_end - off_start
    mov     [rsp + 24], rax

    mov     eax, [rel g_loop_n_tensors]
    cmp     eax, LP_MAX_TENSORS
    jae     .pm_err
    mov     ecx, eax
    inc     dword [rel g_loop_n_tensors]
    shl     rcx, 5
    lea     rbp, [rel g_loop_tensors]
    add     rbp, rcx
    mov     rax, [rsp + 0]
    mov     [rbp + LPT_NAME_PTR], rax
    mov     eax, [rsp + 8]
    mov     [rbp + LPT_NAME_LEN], eax
    mov     eax, [rsp + 12]
    mov     [rbp + LPT_DTYPE], eax
    mov     rax, [rsp + 16]
    add     rax, r14
    mov     [rbp + LPT_DATA_PTR], rax
    mov     rax, [rsp + 24]
    mov     [rbp + LPT_NBYTES], rax
    jmp     .pm_st_lp

.pm_done:
    cmp     dword [rel g_loop_n_tensors], 10
    jb      .pm_err
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.pm_err:
    mov     eax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_find_tensor(rdi = key_cstr) -> rax = LPTen* or 0
lp_find_tensor:
    push    rbx
    push    r12
    ; compute cstr len in r8d
    xor     r8d, r8d
.len:
    cmp     byte [rdi + r8], 0
    je      .len_ok
    inc     r8d
    jmp     .len
.len_ok:
    mov     ecx, [rel g_loop_n_tensors]
    lea     rbx, [rel g_loop_tensors]
.lp:
    test    ecx, ecx
    jz      .nf
    cmp     [rbx + LPT_NAME_LEN], r8d
    jne     .nx
    mov     rsi, [rbx + LPT_NAME_PTR]
    xor     edx, edx
.cmp:
    cmp     edx, r8d
    jae     .hit
    mov     r9b, [rdi + rdx]
    cmp     r9b, [rsi + rdx]
    jne     .nx
    inc     edx
    jmp     .cmp
.nx:
    add     rbx, LPT_SIZE
    dec     ecx
    jmp     .lp
.hit:
    mov     rax, rbx
    pop     r12
    pop     rbx
    ret
.nf:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; lp_w_alloc(edi = rank, rsi = nbytes) -> rax = aligned GPU VA inside g_loop_w_va[rank] (or 0 if overflow)
lp_w_alloc:
    add     rsi, 127
    and     rsi, ~127
    mov     eax, edi
    lea     rcx, [rel g_loop_w_cursor]
    mov     rdx, [rcx + rax*8]
    lea     r8, [rdx + rsi]
    cmp     r8, LOOP_WEIGHT_SLAB_BYTES
    ja      .ovf
    mov     [rcx + rax*8], r8
    lea     rcx, [rel g_loop_w_va]
    mov     rax, [rcx + rax*8]
    add     rax, rdx
    ret
.ovf:
    xor     eax, eax
    ret

; lp_upload_raw(edi = rank, rsi = key_cstr, edx = n_elems, ecx = dst_is_f16) -> rax = GPU VA or 0
lp_upload_raw:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                           ; rank
    mov     rbp, rsi                            ; save key_cstr for error msg
    mov     r13d, edx                           ; n_elems
    mov     r14d, ecx                           ; dst_is_f16
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .ur_miss
    mov     rbx, rax                            ; LPTen*

    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rbx + LPT_DATA_PTR]
    mov     edx, r13d
    mov     ecx, [rbx + LPT_DTYPE]
    test    r14d, r14d
    jz      .ur_f32
    call    lp_copy_to_f16
    mov     ebp, r13d
    shl     ebp, 1                              ; bytes = n_elems * 2
    jmp     .ur_dma
.ur_f32:
    call    lp_copy_to_f32
    mov     ebp, r13d
    shl     ebp, 2                              ; bytes = n_elems * 4
.ur_dma:
    sfence
    mov     edi, r12d
    mov     rsi, rbp
    call    lp_w_alloc
    test    rax, rax
    jz      .ur_err
    mov     r14, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    gpu_dma_copy
    mov     rax, r14
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ur_miss:
    lea     rdi, [rel msg_lp_key_err]
    call    sys_write_str
    mov     rdi, rbp
    call    sys_write_str
    lea     rdi, [rel msg_lp_nl]
    call    sys_write_str
.ur_err:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_opt_f32(edi = rank, rsi = key_cstr, edx = n_elems) -> rax = GPU VA or 0 (silent if absent!)
lp_upload_opt_f32:
    push    rdi
    push    rsi
    push    rdx
    mov     rdi, rsi
    call    lp_find_tensor
    pop     rdx
    pop     rsi
    pop     rdi
    test    rax, rax
    jz      .opt_none
    xor     ecx, ecx
    jmp     lp_upload_raw
.opt_none:
    xor     eax, eax
    ret

; lp_upload_3cat_a_f16(edi=rank, rsi=key0, rdx=key1, rcx=key2, r8d=Cin) -> rax = GPU VA [48, Cin] FP16
lp_upload_3cat_a_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                             ; 6 pushes(48) + 40 + 8 = 96 (16B aligned!)
    mov     r12d, edi                           ; rank
    mov     [rsp + 0], rsi                      ; k0
    mov     [rsp + 8], rdx                      ; k1
    mov     [rsp + 16], rcx                     ; k2
    mov     r13d, r8d                           ; Cin
    mov     r14d, r13d
    shl     r14d, 4                             ; 16 * Cin elems per target
    mov     r15, [rel g_zero_stage]

    xor     ebx, ebx                            ; t = 0..2
.c3_lp:
    mov     rdi, [rsp + rbx*8]
    call    lp_find_tensor
    test    rax, rax
    jz      .c3_err
    mov     rdi, r15
    mov     rsi, [rax + LPT_DATA_PTR]
    mov     edx, r14d
    mov     ecx, [rax + LPT_DTYPE]
    call    lp_copy_to_f16
    mov     eax, r14d
    shl     eax, 1
    add     r15, rax
    inc     ebx
    cmp     ebx, 3
    jl      .c3_lp

    sfence
    mov     ebp, r14d
    imul    ebp, 6                              ; 3 * 16 * Cin * 2 bytes
    mov     edi, r12d
    mov     rsi, rbp
    call    lp_w_alloc
    test    rax, rax
    jz      .c3_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    gpu_dma_copy
    mov     rax, rbx
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.c3_err:
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_slice_rows_f16(edi=rank, rsi=key, edx=local_rows, ecx=cols) -> rax = GPU VA
; Slices rows [rank*local_rows .. (rank+1)*local_rows) of [2*local_rows, cols] into FP16 on GPU.
lp_upload_slice_rows_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                           ; rank
    mov     r13d, edx
    imul    r13d, ecx                           ; local_elems = local_rows * cols
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .sr_err
    mov     rbx, rax
    mov     ecx, [rbx + LPT_DTYPE]
    mov     r14d, 2                             ; elem bytes (F16/BF16 = 2)
    test    ecx, ecx
    jnz     .sr_es_ok
    mov     r14d, 4                             ; F32 = 4
.sr_es_ok:
    mov     rsi, [rbx + LPT_DATA_PTR]
    test    r12d, r12d
    jz      .sr_p_ok
    mov     rax, r13
    imul    rax, r14
    add     rsi, rax
.sr_p_ok:
    mov     rdi, [rel g_zero_stage]
    mov     edx, r13d
    call    lp_copy_to_f16
    sfence
    mov     ebp, r13d
    shl     ebp, 1                              ; bytes = local_elems * 2
    mov     edi, r12d
    mov     rsi, rbp
    call    lp_w_alloc
    test    rax, rax
    jz      .sr_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    gpu_dma_copy
    mov     rax, rbx
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sr_err:
    xor     eax, eax
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_slice_cols_f16(edi=rank, rsi=key, edx=rows, ecx=local_cols) -> rax = GPU VA
; Slices cols [rank*local_cols .. (rank+1)*local_cols) of [rows, 2*local_cols] into FP16 on GPU.
lp_upload_slice_cols_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                             ; 6 pushes(48) + 24 + 8 = 80 (16B aligned!)
    mov     r12d, edi                           ; rank
    mov     r13d, edx                           ; rows
    mov     r14d, ecx                           ; local_cols
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .sc_err
    mov     [rsp + 0], rax                      ; LPTen*
    mov     ecx, [rax + LPT_DTYPE]
    mov     [rsp + 8], ecx                      ; dtype
    mov     ebp, 2
    test    ecx, ecx
    jnz     .sc_es_ok
    mov     ebp, 4
.sc_es_ok:
    mov     [rsp + 12], ebp                     ; src_elem_bytes
    mov     r15, [rel g_zero_stage]
    xor     ebx, ebx                            ; r = 0..rows-1
.sc_lp:
    cmp     ebx, r13d
    jae     .sc_dma
    mov     rax, [rsp + 0]
    mov     rsi, [rax + LPT_DATA_PTR]
    ; src_off = (r * 2 * local_cols + rank * local_cols) * src_elem_bytes
    mov     eax, ebx
    shl     eax, 1
    add     eax, r12d
    imul    rax, r14
    imul    rax, rbp
    add     rsi, rax
    mov     rdi, r15
    mov     edx, r14d
    mov     ecx, [rsp + 8]
    call    lp_copy_to_f16
    mov     eax, r14d
    shl     eax, 1
    add     r15, rax
    inc     ebx
    jmp     .sc_lp
.sc_dma:
    sfence
    mov     ebp, r13d
    imul    ebp, r14d
    shl     ebp, 1                              ; total bytes = rows * local_cols * 2
    mov     edi, r12d
    mov     rsi, rbp
    call    lp_w_alloc
    test    rax, rax
    jz      .sc_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    gpu_dma_copy
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.sc_err:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_gdn_qkv_b_f16(edi=rank, rsi=key) -> rax = GPU VA [5120, 16] FP16 (TP=2 HF->local V-permuted!)
; HF [10240, 16]: Q[0..2047] -> rank*1024, K[2048..4095] -> 2048+rank*1024,
; V[4096..10239] -> lvh 0..23 gets HF gvh = lp_hfv_lut[lvh] + rank*24 (128 rows each)!
lp_upload_gdn_qkv_b_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi                           ; rank
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .gqb_err
    mov     r14, [rax + LPT_DATA_PTR]
    mov     r13d, [rax + LPT_DTYPE]
    mov     ebp, 32                             ; src row bytes = 16 * 2 (F16/BF16)
    test    r13d, r13d
    jnz     .gqb_rb_ok
    mov     ebp, 64                             ; F32 = 16 * 4
.gqb_rb_ok:
    mov     r15, [rel g_zero_stage]

    ; 1. Q: 1024 rows starting at HF row (rank * 1024)
    mov     eax, r12d
    shl     eax, 10
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdi, r15
    mov     edx, (1024 * 16)
    mov     ecx, r13d
    call    lp_copy_to_f16
    add     r15, (1024 * 32)

    ; 2. K: 1024 rows starting at HF row (2048 + rank * 1024)
    mov     eax, r12d
    shl     eax, 10
    add     eax, 2048
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdi, r15
    mov     edx, (1024 * 16)
    mov     ecx, r13d
    call    lp_copy_to_f16
    add     r15, (1024 * 32)

    ; 3. V: 24 local V-heads, each 128 rows -> HF row 4096 + (lp_hfv_lut[lvh] + rank*24) * 128
    xor     ebx, ebx
.gqb_vlp:
    cmp     ebx, 24
    jae     .gqb_dma
    lea     rax, [rel lp_hfv_lut]
    movzx   eax, byte [rax + rbx]
    imul    edx, r12d, 24
    add     eax, edx                            ; gvh
    shl     eax, 7                              ; * 128
    add     eax, 4096
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdi, r15
    mov     edx, (128 * 16)
    mov     ecx, r13d
    call    lp_copy_to_f16
    add     r15, (128 * 32)
    inc     ebx
    jmp     .gqb_vlp
.gqb_dma:
    sfence
    mov     edi, r12d
    mov     rsi, (5120 * 32)
    call    lp_w_alloc
    test    rax, rax
    jz      .gqb_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (5120 * 32)
    call    gpu_dma_copy
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.gqb_err:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_gdn_ab_b_f16(edi=rank, rsi=key) -> rax = GPU VA [24, 16] FP16 (V-permuted!)
lp_upload_gdn_ab_b_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .gab_err
    mov     r14, [rax + LPT_DATA_PTR]
    mov     r13d, [rax + LPT_DTYPE]
    mov     ebp, 32
    test    r13d, r13d
    jnz     .gab_rb_ok
    mov     ebp, 64
.gab_rb_ok:
    mov     r15, [rel g_zero_stage]
    xor     ebx, ebx
.gab_lp:
    cmp     ebx, 24
    jae     .gab_dma
    lea     rax, [rel lp_hfv_lut]
    movzx   eax, byte [rax + rbx]
    imul    edx, r12d, 24
    add     eax, edx
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdi, r15
    mov     edx, 16
    mov     ecx, r13d
    call    lp_copy_to_f16
    add     r15, 32
    inc     ebx
    jmp     .gab_lp
.gab_dma:
    sfence
    mov     edi, r12d
    mov     rsi, (24 * 32)
    call    lp_w_alloc
    test    rax, rax
    jz      .gab_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (24 * 32)
    call    gpu_dma_copy
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.gab_err:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; lp_upload_gdn_out_a_f16(edi=rank, rsi=key) -> rax = GPU VA [16, 3072] FP16 (V-permuted cols!)
; HF [16, 6144]: row r, local V-head lvh (128 cols) <- HF row r, col (lp_hfv_lut[lvh] + rank*24)*128
lp_upload_gdn_out_a_f16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi                           ; rank
    mov     rdi, rsi
    call    lp_find_tensor
    test    rax, rax
    jz      .goa_err
    mov     [rsp + 0], rax
    mov     r14, [rax + LPT_DATA_PTR]
    mov     r13d, [rax + LPT_DTYPE]
    mov     ebp, 2
    test    r13d, r13d
    jnz     .goa_es_ok
    mov     ebp, 4
.goa_es_ok:
    mov     r15, [rel g_zero_stage]
    xor     ebx, ebx                            ; r = 0..15
.goa_rlp:
    cmp     ebx, 16
    jae     .goa_dma
    mov     dword [rsp + 8], 0                  ; lvh = 0..23
.goa_vlp:
    mov     ecx, [rsp + 8]
    cmp     ecx, 24
    jae     .goa_rnxt
    lea     rax, [rel lp_hfv_lut]
    movzx   eax, byte [rax + rcx]
    imul    edx, r12d, 24
    add     eax, edx                            ; gvh
    shl     eax, 7                              ; gvh * 128
    imul    edx, ebx, 6144
    add     eax, edx                            ; r * 6144 + gvh * 128
    imul    rax, rbp
    lea     rsi, [r14 + rax]
    mov     rdi, r15
    mov     edx, 128
    mov     ecx, r13d
    call    lp_copy_to_f16
    add     r15, 256                            ; 128 * 2 B
    inc     dword [rsp + 8]
    jmp     .goa_vlp
.goa_rnxt:
    inc     ebx
    jmp     .goa_rlp
.goa_dma:
    sfence
    mov     edi, r12d
    mov     rsi, (16 * 3072 * 2)
    call    lp_w_alloc
    test    rax, rax
    jz      .goa_err
    mov     rbx, rax
    mov     edi, r12d
    call    gpu_set_active
    mov     rdi, rbx
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (16 * 3072 * 2)
    call    gpu_dma_copy
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.goa_err:
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Helper: build key in g_lp_key_buf = prefix + idx_decimal + mid + suffix
; lp_fmt_key(rdi = prefix, esi = idx, rdx = mid, rcx = suffix) -> rax = &g_lp_key_buf
lp_fmt_key:
    push    rdx
    push    rcx
    push    rsi
    mov     rsi, rdi
    lea     rdi, [rel g_lp_key_buf]
    call    lp_append_cstr
    pop     rsi
    mov     rdi, rax
    call    lp_append_u32
    pop     rcx
    pop     rsi
    push    rcx
    mov     rdi, rax
    call    lp_append_cstr
    pop     rsi
    mov     rdi, rax
    call    lp_append_cstr
    lea     rax, [rel g_lp_key_buf]
    ret

; Helper: build 3 keys into scratch stack/buffers and upload 3-cat A [48, 5120] FP16
; lp_upload_layer_weights(edi = rank) -> eax = 0 on success, -1 on error
lp_upload_all_weights:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, (768 + 40)                     ; 3x256B key bufs + locals (808+48+8=864, 16B aligned!)
    mov     r12d, edi                           ; rank

    ; --- 1. WorkspaceEntry (10 tensors) ---
    mov     rax, r12
    imul    rax, LPWE_SIZE
    lea     r13, [rel g_lp_we]
    add     r13, rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_na]
    mov     edx, DIM
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_NORM_A], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_ns]
    mov     edx, DIM
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_NORM_S], rax

    mov     r14d, [rel g_loop_laf + LAF_ENTRY_RANK]
    test    r14d, r14d
    jnz     .uw_er_ok
    mov     r14d, 128
.uw_er_ok:
    mov     edi, r12d
    lea     rsi, [rel lp_s_we_ea]
    mov     edx, r14d
    imul    edx, (2 * DIM)
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_ENTRY_A], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_eb]
    mov     edx, r14d
    imul    edx, DIM
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_ENTRY_B], rax

    ; Gate size: [5120] if per-channel, else [1]
    mov     ebp, DIM
    test    dword [rel g_loop_laf + LAF_FLAGS], DLOOP_FLAG_GATE_PER_CHANNEL
    jnz     .uw_gsz_ok
    mov     ebp, 1
.uw_gsz_ok:
    mov     r15d, ebp
    imul    r15d, 7                             ; [7, D] pass/rem tables
    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gsb]
    mov     edx, ebp
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_GS_BASE], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gsp]
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPWE_GS_PASS], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gsr]
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPWE_GS_REM], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gmb]
    mov     edx, ebp
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPWE_GM_BASE], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gmp]
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPWE_GM_PASS], rax

    mov     edi, r12d
    lea     rsi, [rel lp_s_we_gmr]
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPWE_GM_REM], rax

    ; --- 2. 16 Core Mixers (core_steps.0..15.mixer.*) ---
    mov     r14d, [rel g_loop_laf + LAF_MIXER_RANK]
    test    r14d, r14d
    jnz     .uw_mr_ok
    mov     r14d, 128
.uw_mr_ok:
    xor     ebx, ebx                            ; j = 0..15
.uw_mx_lp:
    mov     rax, r12
    shl     rax, 4
    add     rax, rbx
    imul    rax, LPMX_SIZE
    lea     r13, [rel g_lp_mix]
    add     r13, rax

    ; Helper macro for mixer keys
    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_n]
    lea     rcx, [rel msg_lp_nl + 1]            ; empty ""
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, DIM
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPMX_NORM], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_a]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r14d
    imul    edx, DIM
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPMX_MIX_A], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_b]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r14d
    imul    edx, DIM
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPMX_MIX_B], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_dkb]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, ebp
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPMX_DK_BASE], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_dkp]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPMX_DK_PASS], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_dkr]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPMX_DK_REM], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_gb]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, ebp
    xor     ecx, ecx
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPMX_G_BASE], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_gp]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPMX_G_PASS], rax

    lea     rdi, [rel lp_s_p_core]
    mov     esi, ebx
    lea     rdx, [rel lp_s_mx_gr]
    lea     rcx, [rel msg_lp_nl + 1]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, r15d
    call    lp_upload_opt_f32
    mov     [r13 + LPMX_G_REM], rax

    inc     ebx
    cmp     ebx, 16
    jl      .uw_mx_lp

    ; --- 3. 16 Core LoRAs (core_steps.0..15.layer.*) + 12 Coda LoRAs (coda.0..11.*) ---
    ; Unified loop: phase = 0 (core, 16 layers, has gates), phase = 1 (coda, 12 layers, no gates)
    mov     dword [rsp + 768], 0                ; phase = 0
.uw_ph_lp:
    xor     ebx, ebx                            ; j = 0..limit-1
.uw_lr_lp:
    mov     eax, [rsp + 768]
    test    eax, eax
    jnz     .uw_is_coda
    cmp     ebx, 16
    jge     .uw_ph_nxt
    mov     rax, r12
    shl     rax, 4
    add     rax, rbx
    shl     rax, 8                              ; * 256 (LPL_SIZE)
    lea     r13, [rel g_lp_clora]
    add     r13, rax
    lea     rax, [rel lp_s_p_core]
    mov     [rsp + 776], rax                    ; prefix_str
    jmp     .uw_lr_do
.uw_is_coda:
    cmp     ebx, 12
    jge     .uw_ok
    mov     rax, r12
    imul    rax, 12
    add     rax, rbx
    shl     rax, 8
    lea     r13, [rel g_lp_coda]
    add     r13, rax
    lea     rax, [rel lp_s_p_coda]
    mov     [rsp + 776], rax

.uw_lr_do:
    ; Zero 256B LPL struct first
    cld
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, (LPL_SIZE / 8)
    rep     stosq

    ; Check GDN (j % 4 != 3) vs FA (j % 4 == 3)
    ; Note: core starts at L24 (24%4==0) and coda starts at L40 (40%4==0), so j%4==3 is ALWAYS FA!
    mov     eax, ebx
    and     eax, 3
    cmp     eax, 3
    je      .uw_lr_fa

    ; --- GDN Layer LoRAs: (in_proj_qkv, in_proj_a, in_proj_b) + out_proj ---
    ; Pick mid strings (core vs coda)
    cmp     dword [rsp + 768], 0
    jne     .uw_gdn_c_mids
    lea     r14, [rel lp_s_l_gdn_qkv]
    lea     r15, [rel lp_s_l_gdn_a]
    lea     rbp, [rel lp_s_l_gdn_b]
    lea     rax, [rel lp_s_l_gdn_o]
    jmp     .uw_gdn_go
.uw_gdn_c_mids:
    lea     r14, [rel lp_s_c_gdn_qkv]
    lea     r15, [rel lp_s_c_gdn_a]
    lea     rbp, [rel lp_s_c_gdn_b]
    lea     rax, [rel lp_s_c_gdn_o]
.uw_gdn_go:
    mov     [rsp + 784], rax                    ; out_mid

    ; Format 3 lora_a keys into [rsp+0], [rsp+256], [rsp+512]
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 0]
    mov     rsi, rax
    call    lp_append_cstr

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 256]
    mov     rsi, rax
    call    lp_append_cstr

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 512]
    mov     rsi, rax
    call    lp_append_cstr

    ; Upload 3-target A_cat [48, 5120] FP16
    mov     edi, r12d
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 256]
    lea     rcx, [rsp + 512]
    mov     r8d, DIM
    call    lp_upload_3cat_a_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_ACAT], rax

    ; Upload B0 = in_proj_qkv.lora_b [5120, 16] V-permuted
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    call    lp_upload_gdn_qkv_b_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B0], rax

    ; Upload B1 = in_proj_a.lora_b [24, 16] V-permuted
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    call    lp_upload_gdn_ab_b_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B1], rax

    ; Upload B2 = in_proj_b.lora_b [24, 16] V-permuted
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    call    lp_upload_gdn_ab_b_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B2], rax

    ; Upload optional gates (core only!) for G0 targets 0,1,2
    cmp     dword [rsp + 768], 0
    jne     .uw_gdn_out
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD0], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD0], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD1], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD1], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD2], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD2], rax

.uw_gdn_out:
    ; Group 1: out_proj.lora_a [16, 3072] V-permuted cols + out_proj.lora_b [5120, 16] replicated
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    call    lp_upload_gdn_out_a_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G1_A], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (DIM * 16)
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G1_B], rax

    cmp     dword [rsp + 768], 0
    jne     .uw_lr_mlp
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G1_PD], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G1_RD], rax
    jmp     .uw_lr_mlp

    ; --- FA Layer LoRAs: (q_proj, k_proj, v_proj) + o_proj ---
.uw_lr_fa:
    cmp     dword [rsp + 768], 0
    jne     .uw_fa_c_mids
    lea     r14, [rel lp_s_l_att_q]
    lea     r15, [rel lp_s_l_att_k]
    lea     rbp, [rel lp_s_l_att_v]
    lea     rax, [rel lp_s_l_att_o]
    jmp     .uw_fa_go
.uw_fa_c_mids:
    lea     r14, [rel lp_s_c_att_q]
    lea     r15, [rel lp_s_c_att_k]
    lea     rbp, [rel lp_s_c_att_v]
    lea     rax, [rel lp_s_c_att_o]
.uw_fa_go:
    mov     [rsp + 784], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 0]
    mov     rsi, rax
    call    lp_append_cstr

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 256]
    mov     rsi, rax
    call    lp_append_cstr

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    lea     rdi, [rsp + 512]
    mov     rsi, rax
    call    lp_append_cstr

    mov     edi, r12d
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 256]
    lea     rcx, [rsp + 512]
    mov     r8d, DIM
    call    lp_upload_3cat_a_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_ACAT], rax

    ; B0 = q_proj.lora_b [6144, 16] row-sliced
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, 6144
    mov     ecx, 16
    call    lp_upload_slice_rows_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B0], rax

    ; B1 = k_proj.lora_b [512, 16] row-sliced
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, 512
    mov     ecx, 16
    call    lp_upload_slice_rows_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B1], rax

    ; B2 = v_proj.lora_b [512, 16] row-sliced
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, 512
    mov     ecx, 16
    call    lp_upload_slice_rows_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G0_B2], rax

    cmp     dword [rsp + 768], 0
    jne     .uw_fa_o
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD0], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD0], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD1], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD1], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_PD2], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, rbp
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G0_RD2], rax

.uw_fa_o:
    ; Group 1: o_proj.lora_a [16, 3072] col-sliced + o_proj.lora_b [5120, 16] replicated
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, 16
    mov     ecx, 3072
    call    lp_upload_slice_cols_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G1_A], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (DIM * 16)
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G1_B], rax

    cmp     dword [rsp + 768], 0
    jne     .uw_lr_mlp
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G1_PD], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, [rsp + 784]
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G1_RD], rax

    ; --- MLP LoRAs (up_proj + down_proj) ---
.uw_lr_mlp:
    cmp     dword [rsp + 768], 0
    jne     .uw_mlp_c_mids
    lea     r14, [rel lp_s_l_mlp_u]
    lea     r15, [rel lp_s_l_mlp_d]
    jmp     .uw_mlp_go
.uw_mlp_c_mids:
    lea     r14, [rel lp_s_c_mlp_u]
    lea     r15, [rel lp_s_c_mlp_d]
.uw_mlp_go:
    ; Group 2: up_proj.lora_a [16, 5120] + up_proj.lora_b [8704, 16] row-sliced
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (16 * DIM)
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G2_A], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, FFN_LOCAL
    mov     ecx, 16
    call    lp_upload_slice_rows_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G2_B], rax

    cmp     dword [rsp + 768], 0
    jne     .uw_mlp_dn
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G2_PD], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r14
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G2_RD], rax

.uw_mlp_dn:
    ; Group 3: down_proj.lora_a [16, 8704] col-sliced + down_proj.lora_b [5120, 16] replicated
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_la]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, 16
    mov     ecx, FFN_LOCAL
    call    lp_upload_slice_cols_f16
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G3_A], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_lb]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (DIM * 16)
    mov     ecx, 1
    call    lp_upload_raw
    test    rax, rax
    jz      .uw_err
    mov     [r13 + LPL_G3_B], rax

    cmp     dword [rsp + 768], 0
    jne     .uw_lr_nxt
    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_pd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G3_PD], rax

    mov     rdi, [rsp + 776]
    mov     esi, ebx
    mov     rdx, r15
    lea     rcx, [rel lp_s_rd]
    call    lp_fmt_key
    mov     edi, r12d
    mov     rsi, rax
    mov     edx, (7 * 16)
    call    lp_upload_opt_f32
    mov     [r13 + LPL_G3_RD], rax

.uw_lr_nxt:
    inc     ebx
    jmp     .uw_lr_lp

.uw_ph_nxt:
    mov     dword [rsp + 768], 1
    jmp     .uw_ph_lp

.uw_ok:
    xor     eax, eax
    add     rsp, (768 + 40)
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.uw_err:
    mov     eax, -1
    add     rsp, (768 + 40)
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 3. Looped QMD Graph Builders (Main B<=8 + DFlash2 TreeWY Spec-Verify & Commit)
; ============================================================================

; lp_fill_kv_q8_ptrs(r8 = layer_base_va, esi = cbuf_off, rdx = cbuf0_ptr) -- preserves rax, rdx!
lp_fill_kv_q8_ptrs:
    mov     r11d, [rel g_max_seq]
    mov     r9, r11
    shl     r9, 9                               ; max_seq * 512 (K_q8 / V_q8 bytes)
    mov     r10, r11
    shl     r10, 5                              ; max_seq * 32  (K_sc / V_sc bytes)
    mov     [rdx + rsi + 0],  r8                ; kv_k_q8_va
    add     r8, r9
    mov     [rdx + rsi + 8],  r8                ; kv_k_sc_va
    add     r8, r10
    mov     [rdx + rsi + 16], r8                ; kv_v_q8_va
    add     r8, r9
    mov     [rdx + rsi + 24], r8                ; kv_v_sc_va
    ret

; lp_emit_k4_copy(r12 = dev, rdi = dst_va, rsi = src_va) -- bit-exact [B, 5120] FP32 copy via K4!
lp_emit_k4_copy:
    push    rdi
    push    rsi
    EMIT_Q  k_loop_cd_hidden_sm70, 1, 1, 256, 48, 0x100
    pop     rsi
    pop     rdi
    mov     [rdx + 0x160], rdi                  ; h_out_va
    mov     [rdx + 0x168], rsi                  ; m_t_va
    mov     qword [rdx + 0x170], 0              ; m_prev_va = 0 -> identity copy!
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], 1
    mov     dword [rdx + 0x188], 0              ; omega = 0.0f
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    ret

; lp_emit_k3v2_1t(r12=dev, r13=rank, rdi=x_va, rsi=A_va, rdx=y_va, rcx=B_va,
;                 r8=pd_va, r9=rd_va, [stk]: Cin, Cout, pass_idx, total_passes, flags, sysmembar)
; Clean helper for 1-target 80-SM FP16 K3_v2 (out_proj, o_proj, up_proj, down_proj)!
lp_emit_k3v2_1t:
    push    rbx
    push    rbp
    push    r14
    push    r15
    ; Stack: [rsp+32]=ret, [rsp+40]=Cin, [rsp+48]=Cout, [rsp+56]=pass_idx,
    ;        [rsp+64]=total_passes, [rsp+72]=flags, [rsp+80]=sysmembar
    push    rdi                                 ; [rsp+40] x_va
    push    rsi                                 ; [rsp+32] A_va
    push    rdx                                 ; [rsp+24] y_va
    push    rcx                                 ; [rsp+16] B_va
    push    r8                                  ; [rsp+8]  pd_va
    push    r9                                  ; [rsp+0]  rd_va
    EMIT_Q  k_loop_lora_shared_a_add_v2_sm70, 80, 1, 256, 64, LOOP_K3V2_SMEM_BYTES
    pop     r9                                  ; rd_va
    pop     r8                                  ; pd_va
    pop     rcx                                 ; B_va
    pop     r10                                 ; y_va
    pop     rsi                                 ; A_va
    pop     rdi                                 ; x_va
    cmp     dword [rsp + 80], 0
    je      .k3_1_nosmb
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
.k3_1_nosmb:
    mov     [rdx + 0x160], rdi                  ; x_va
    mov     [rdx + 0x168], rsi                  ; A_cat_fp16_va
    mov     r11, [rel g_cur_state_va]
    mov     [rdx + 0x170], r11                  ; state_va
    lea     r11, [rel g_loop_scr_va]
    mov     r11, [r11 + r13*8]
    add     r11, LP_SCR_COOP_OFF
    mov     [rdx + 0x178], r11                  ; coop_scratch_va
    mov     ebx, [rsp + 40]                     ; Cin
    mov     [rdx + 0x180], ebx
    mov     [rdx + 0x184], ebx                  ; x_stride = Cin
    mov     dword [rdx + 0x188], 1              ; n_targets = 1
    mov     dword [rdx + 0x18c], 1              ; B_imm
    mov     ebx, [rsp + 56]                     ; pass_idx
    mov     [rdx + 0x190], ebx
    mov     ebx, [rsp + 64]                     ; total_passes
    mov     [rdx + 0x194], ebx
    mov     ebx, [rel g_loop_laf + LAF_T_MAX]
    dec     ebx
    cmp     ebx, 1
    jge     .k3_1_tr_ok
    mov     ebx, 1
.k3_1_tr_ok:
    mov     [rdx + 0x198], ebx                  ; table_rows = max(1, T_max - 1)
    movss   xmm0, [rel g_loop_laf + LAF_LORA_ALPHA]
    mov     ebx, [rel g_loop_laf + LAF_LORA_RANK]
    test    ebx, ebx
    jnz     .k3_1_rk_ok
    mov     ebx, 16
.k3_1_rk_ok:
    cvtsi2ss xmm1, ebx
    divss   xmm0, xmm1
    movss   [rdx + 0x19c], xmm0                 ; scale = alpha / rank
    mov     ebx, [rsp + 72]                     ; flags
    mov     [rdx + 0x1a0], ebx
    mov     dword [rdx + 0x1a4], 80             ; n_ctas = 80
    mov     dword [rdx + 0x1a8], 0xff           ; active_mask_imm
    mov     dword [rdx + 0x1ac], 0
    ; Target 0 descriptor at 0x1b0
    mov     [rdx + 0x1b0], r10                  ; y_va
    mov     [rdx + 0x1b8], rcx                  ; B_fp16_va
    mov     [rdx + 0x1c0], r8                   ; pd_va
    mov     [rdx + 0x1c8], r9                   ; rd_va
    mov     ebx, [rsp + 48]                     ; Cout
    mov     [rdx + 0x1d0], ebx
    mov     [rdx + 0x1d4], ebx                  ; y_stride = Cout
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; lp_emit_one_layer(r12=dev, r13=rank, rdi=peer_dev, esi=phys_layer, edx=pass_idx,
;                   ecx=total_passes, r8d=is_spec, r9d=vslot_idx)
; Emits one complete Qwen3.8 layer (GDN or FA + AR1 + MLP + AR2) with optional
; core/coda LoRAs (80-SM FP16 K3_v2) and TreeWY (K10) when is_spec == 1.
lp_emit_one_layer:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 72
    ; [rsp +  0] = peer_dev_ptr
    ; [rsp +  8] = layer_slots_ptr
    ; [rsp + 16] = phys_layer (0..63)
    ; [rsp + 20] = pass_idx (0..T-1)
    ; [rsp + 24] = total_passes (T)
    ; [rsp + 28] = is_spec (0=main, 1=spec_verify)
    ; [rsp + 32] = vslot_idx (GDN 0..83 or FA 0..27)
    ; [rsp + 36] = lora_mode (0=none, 1=core, 2=coda)
    ; [rsp + 40] = lora_struct_ptr
    ; [rsp + 48] = gdn_conv0_va
    ; [rsp + 56] = gdn_conv1_va
    ; [rsp + 64] = gdn_ssm_va
    mov     [rsp + 0],  rdi
    mov     [rsp + 16], esi
    mov     [rsp + 20], edx
    mov     [rsp + 24], ecx
    mov     [rsp + 28], r8d
    mov     [rsp + 32], r9d

    ; Compute layer_slots_ptr = &q38_gpu_layers[rank * 64 + phys_layer]
    mov     rax, r13
    shl     rax, 6
    mov     ebx, esi
    add     rax, rbx
    shl     rax, 8
    lea     rcx, [rel q38_gpu_layers]
    add     rcx, rax
    mov     [rsp + 8], rcx

    ; Determine lora_mode & lora_struct_ptr
    mov     dword [rsp + 36], 0
    mov     qword [rsp + 40], 0
    cmp     esi, 24
    jl      .el_lora_ok
    cmp     esi, 40
    jge     .el_chk_coda
    ; Core layer 24..39: active iff pass_idx >= 1 (or LORA_ON_PASS0 flag)
    test    edx, edx
    jnz     .el_set_core
    test    dword [rel g_loop_laf + LAF_FLAGS], DLOOP_FLAG_LORA_ON_PASS0
    jz      .el_lora_ok
.el_set_core:
    mov     dword [rsp + 36], 1
    lea     eax, [esi - 24]
    mov     rcx, r13
    shl     rcx, 4
    add     rcx, rax
    shl     rcx, 8
    lea     rax, [rel g_lp_clora]
    add     rax, rcx
    mov     [rsp + 40], rax
    jmp     .el_lora_ok
.el_chk_coda:
    cmp     esi, 52
    jge     .el_lora_ok
    ; Coda layer 40..51: always active in looped graph (T >= 2)!
    mov     dword [rsp + 36], 2
    lea     eax, [esi - 40]
    mov     rcx, r13
    imul    rcx, 12
    add     rcx, rax
    shl     rcx, 8
    lea     rax, [rel g_lp_coda]
    add     rax, rcx
    mov     [rsp + 40], rax
.el_lora_ok:

    ; Layer 0 initial input_layernorm (pass 0 only!)
    cmp     dword [rsp + 16], 0
    jne     .el_skip_l0norm
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    cmp     dword [rsp + 28], 0
    jne     .el_l0_nosave
    mov     [g_loop_main_l0_norm + r13*8], rax
.el_l0_nosave:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
.el_skip_l0norm:

    ; Branch GDN vs Full Attention
    mov     eax, [rsp + 16]
    and     eax, 3
    cmp     eax, 3
    je      .el_fa

    ; ======================== GDN LAYER ========================
    ; Resolve GDN state VAs (Pass 0 -> G_ST_VA[vslot 0..47]; Pass p>=1 -> G_LOOP_ST_VA[(p-1), local_gdn 0..11])
    mov     eax, [rsp + 32]                     ; vslot_idx
    cmp     eax, 48
    jae     .el_gdn_extra_st
    mov     r8, rax
    imul    r8, ST_CONV_LAYER
    add     r8, [r12 + G_ST_VA]
    mov     [rsp + 48], r8                      ; conv0_va
    add     r8, ST_CONV1_OFF
    mov     [rsp + 56], r8                      ; conv1_va
    mov     r8, rax
    imul    r8, ST_SSM_LAYER
    add     r8, [r12 + G_ST_VA]
    add     r8, ST_SSM_OFF
    mov     [rsp + 64], r8                      ; ssm_va
    jmp     .el_gdn_st_ok
.el_gdn_extra_st:
    ; extra_idx = vslot_idx - 48; extra_p = extra_idx / 12, gdn_j = extra_idx % 12
    sub     eax, 48
    xor     edx, edx
    mov     ecx, 12
    div     ecx                                 ; eax = extra_p (0..2), edx = gdn_j (0..11)
    imul    rax, LOOP_ST_PASS_STRIDE
    lea     rcx, [rel g_loop_st_va]
    add     rax, [rcx + r13*8]                  ; pass_base_va
    mov     r8, rdx
    imul    r8, ST_CONV_LAYER
    lea     r9, [rax + r8 + LOOP_ST_CONV0_OFF]
    mov     [rsp + 48], r9
    lea     r9, [rax + r8 + LOOP_ST_CONV1_OFF]
    mov     [rsp + 56], r9
    mov     r8, rdx
    imul    r8, ST_SSM_LAYER
    lea     r9, [rax + r8 + LOOP_ST_SSM_OFF]
    mov     [rsp + 64], r9
.el_gdn_st_ok:

    ; 1. Base QKV + Gate projections
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_GDN_QKV*GSLOT_SIZE  + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_GDN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .el_gdn_qkv_unfused
    cmp     ecx, QT_VFP6_RD32
    je      .el_gdn_qkv_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .el_gdn_qkv_unfused
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 256, 1, 256, 64, 0x2400
%endif
    jmp     .el_gdn_qkv_cbuf
.el_gdn_qkv_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 256, 1, 256, 64, 0x2400
.el_gdn_qkv_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_QKV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 8192
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 5120
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 160
    mov     dword [rdx + 0x194], 0
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_GDN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 3072
    mov     dword [rdx + 0x1b4], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    jmp     .el_gdn_qkv_done
.el_gdn_qkv_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_QKV * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm

    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 3072
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
.el_gdn_qkv_done:

    ; 2. GDN alpha/beta SK=10 partials -> ACT_SK_OFF ([10, 512, 48] FP32)
    EMIT_Q  k_gdn_ab_f16_sk10_sm70, 10, 1, 256, 96, 0x8000
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_ALPHA*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8

    ; 3. Optional 3-target 80-SM FP16 K3_v2 LoRA (in_proj_qkv + in_proj_a + in_proj_b)!
    cmp     dword [rsp + 36], 0
    je      .el_gdn_no_lora0
    EMIT_Q  k_loop_lora_shared_a_add_v2_sm70, 80, 1, 256, 64, LOOP_K3V2_SMEM_BYTES
    mov     r14, [rsp + 40]                     ; LPL*
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8                   ; x_va (FP16)
    mov     r8, [r14 + LPL_G0_ACAT]
    mov     [rdx + 0x168], r8                   ; A_cat [48, 5120] FP16
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    lea     r8, [rel g_loop_scr_va]
    mov     r8, [r8 + r13*8]
    add     r8, LP_SCR_COOP_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM            ; Cin = 5120
    mov     dword [rdx + 0x184], DIM            ; x_stride = 5120
    mov     dword [rdx + 0x188], 3              ; n_targets = 3
    mov     dword [rdx + 0x18c], 1              ; B_imm
    mov     eax, [rsp + 20]                     ; pass_idx (1..T-1 for core; use 1 for coda)
    cmp     dword [rsp + 36], 2
    jne     .el_gl0_p_ok
    mov     eax, 1
.el_gl0_p_ok:
    mov     [rdx + 0x190], eax
    mov     eax, [rsp + 24]
    mov     [rdx + 0x194], eax                  ; total_passes
    mov     eax, [rel g_loop_laf + LAF_T_MAX]
    dec     eax
    cmp     eax, 1
    jge     .el_gl0_tr_ok
    mov     eax, 1
.el_gl0_tr_ok:
    mov     [rdx + 0x198], eax
    movss   xmm0, [rel g_loop_laf + LAF_LORA_ALPHA]
    mov     eax, [rel g_loop_laf + LAF_LORA_RANK]
    test    eax, eax
    jnz     .el_gl0_rk_ok
    mov     eax, 16
.el_gl0_rk_ok:
    cvtsi2ss xmm1, eax
    divss   xmm0, xmm1
    movss   [rdx + 0x19c], xmm0
    mov     eax, 1                              ; bit0=x FP16, bit1=0(y FP32)
    cmp     dword [rsp + 36], 2
    jne     .el_gl0_fl_ok
    or      eax, 8                              ; coda always active
.el_gl0_fl_ok:
    mov     [rdx + 0x1a0], eax
    mov     dword [rdx + 0x1a4], 80
    mov     dword [rdx + 0x1a8], 0xff
    mov     dword [rdx + 0x1ac], 0
    ; Target 0: in_proj_qkv -> ACT_BUFA_OFF [B, 5120] FP32
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r14 + LPL_G0_B0]
    mov     [rdx + 0x1b8], r8
    mov     r8, [r14 + LPL_G0_PD0]
    mov     [rdx + 0x1c0], r8
    mov     r8, [r14 + LPL_G0_RD0]
    mov     [rdx + 0x1c8], r8
    mov     dword [rdx + 0x1d0], 5120
    mov     dword [rdx + 0x1d4], 5120
    ; Target 1: in_proj_a -> ACT_SK_OFF + 0 [B, 24] FP32 (y_stride=48, split 0!)
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x1d8], r8
    mov     r8, [r14 + LPL_G0_B1]
    mov     [rdx + 0x1e0], r8
    mov     r8, [r14 + LPL_G0_PD1]
    mov     [rdx + 0x1e8], r8
    mov     r8, [r14 + LPL_G0_RD1]
    mov     [rdx + 0x1f0], r8
    mov     dword [rdx + 0x1f8], 24
    mov     dword [rdx + 0x1fc], 48
    ; Target 2: in_proj_b -> ACT_SK_OFF + 96 [B, 24] FP32 (y_stride=48, split 0!)
    lea     r8, [rcx + ACT_SK_OFF + 96]
    mov     [rdx + 0x200], r8
    mov     r8, [r14 + LPL_G0_B2]
    mov     [rdx + 0x208], r8
    mov     r8, [r14 + LPL_G0_PD2]
    mov     [rdx + 0x210], r8
    mov     r8, [r14 + LPL_G0_RD2]
    mov     [rdx + 0x218], r8
    mov     dword [rdx + 0x220], 24
    mov     dword [rdx + 0x224], 48
.el_gdn_no_lora0:

    ; 4. Reduce SK=10 -> sa_va (+0=g, +128B=log2_g) & sb_va (+0=beta)
    ;    Main mode: ACT_SA_OFF / ACT_SB_OFF; Spec-Verify mode: per-vslot LP_SPEC_{SA,SB}_OFF!
    EMIT_Q  k_ab_gates_sk10_reduce_sm70, 1, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    cmp     dword [rsp + 28], 0
    jne     .el_ab_spec_dst
    lea     r8, [rcx + ACT_SA_OFF]
    lea     r9, [rcx + ACT_SB_OFF]
    jmp     .el_ab_dst_ok
.el_ab_spec_dst:
    mov     r14d, [rsp + 32]
    imul    r14, LP_SPEC_LAYER_STRIDE
    lea     r8, [rel g_loop_spec_va]
    add     r14, [r8 + r13*8]
    lea     r8, [r14 + LP_SPEC_SA_OFF]
    lea     r9, [r14 + LP_SPEC_SB_OFF]
.el_ab_dst_ok:
    mov     [rdx + 0x160], r8                   ; sa_va
    mov     [rdx + 0x168], r9                   ; sb_va
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x170], r8                   ; partials_va
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_GDN_A*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8
    mov     r8, [r9 + SL_GDN_DT*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_CEIL4
    call    add_patch

    ; 5. Conv4 + L2-Norm + DeltaNet Recurrence (Main vs Spec-Verify TreeWY K10!)
    cmp     dword [rsp + 28], 0
    jne     .el_gdn_spec_twy

    ; --- Main Graph GDN ---
    EMIT_Q  k_conv4_silu_l2_fused_q38, 40, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 48]                      ; conv0_va
    mov     [rdx + 0x178], r8
    mov     r8, [rsp + 56]                      ; conv1_va
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8

    EMIT_Q  k_delta128_prefill_sm70, 192, 1, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_SB_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 64]                      ; ssm_va
    mov     [rdx + 0x178], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    jmp     .el_gdn_norm_out

    ; --- Spec-Verify Graph GDN: Non-Mutating Conv4 + L2-Norm + K10 TreeWY (win_node=-1)! ---
.el_gdn_spec_twy:
    mov     r14d, [rsp + 32]
    imul    r14, LP_SPEC_LAYER_STRIDE
    lea     r8, [rel g_loop_spec_va]
    add     r14, [r8 + r13*8]                   ; r14 = slot_spec_base

    EMIT_Q  k_conv4_silu_spec_q38, 40, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 48]                      ; conv0_va (non-mutated because prev_a=0!)
    mov     [rdx + 0x178], r8
    lea     r8, [r14 + LP_SPEC_CONVH_OFF]
    mov     [rdx + 0x180], r8                   ; conv_hist_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     dword [rdx + 0x190], 1              ; C3 transposed conv weight

    EMIT_Q  k_l2_norm_qk_spec_q38, 40, 1, 32, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [r14 + LP_SPEC_KVPOST_OFF]
    mov     [rdx + 0x168], r8                   ; kv_post [8, 4096] (curr_slot=0!)
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    ; Live Silicon K10 TreeWY Verify (win_node=-1 -> ZERO S_0 mutation, flags=2 log2(g)!)
    EMIT_Q  k_loop_treewy_gdn_verify_sm70, 24, 1, 128, 64, LOOP_TREEWY_SMEM_BYTES
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r8                   ; q_va
    add     r8, (1024 * 4)
    mov     [rdx + 0x168], r8                   ; k_va
    add     r8, (1024 * 4)
    mov     [rdx + 0x170], r8                   ; v_va
    lea     r8, [r14 + LP_SPEC_SA_OFF + 128]
    mov     [rdx + 0x178], r8                   ; g_va = log2(g)
    lea     r8, [r14 + LP_SPEC_SB_OFF]
    mov     [rdx + 0x180], r8                   ; beta_va
    mov     r8, [rsp + 64]
    mov     [rdx + 0x188], r8                   ; ssm_state_va
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x190], r8                   ; y_out_va
    mov     qword [rdx + 0x198], 0              ; parent_va = 0 (linear chain)
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a0], r8                   ; state_va (reads N=[+16]=B!)
    mov     dword [rdx + 0x1a8], 0              ; N_imm = 0 -> read state_va[+16]
    mov     dword [rdx + 0x1ac], -1             ; win_node = -1 (NON-MUTATING!)
    mov     dword [rdx + 0x1b0], 24             ; n_vheads
    mov     dword [rdx + 0x1b4], 8              ; n_kheads
    mov     dword [rdx + 0x1b8], 5120           ; q_stride
    mov     dword [rdx + 0x1bc], 5120           ; k_stride
    mov     dword [rdx + 0x1c0], 5120           ; v_stride
    mov     dword [rdx + 0x1c4], 3072           ; y_stride
    mov     dword [rdx + 0x1c8], 64             ; g_stride
    mov     dword [rdx + 0x1cc], 64             ; b_stride
    mov     dword [rdx + 0x1d0], 2              ; flags = 2 (log2(g))

.el_gdn_norm_out:
    ; 6. RMSNorm + SwiGLU gate on GDN heads -> ACT_XF16_OFF [B, 3072] FP16
    EMIT_Q  k_rmsnorm_swiglu_heads_f16_q38, 24, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_GDN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x178], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    ; 7. Base out_proj -> PEER_PART0_OFF (FP16)
    mov     rdi, [rsp + 8]
    add     rdi, SL_GDN_OUT * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    ; 8. Optional out_proj LoRA (K3_v2 FP16->FP16 + QMD_DW11_SYSMEMBAR!)
    cmp     dword [rsp + 36], 0
    je      .el_after_seq
    mov     r14, [rsp + 40]
    mov     eax, [rsp + 20]
    mov     edx, 3                              ; x=FP16, y=FP16
    cmp     dword [rsp + 36], 2
    jne     .el_g1_fl
    mov     eax, 1
    or      edx, 8
.el_g1_fl:
    push    qword 1                             ; sysmembar = 1!
    push    rdx                                 ; flags
    mov     ecx, [rsp + 24 + 16]
    push    rcx                                 ; total_passes
    push    rax                                 ; pass_idx
    push    qword 5120                          ; Cout
    push    qword 3072                          ; Cin
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_XF16_OFF
    mov     rsi, [r14 + LPL_G1_A]
    mov     rdx, [r12 + G_PEER_VA]
    add     rdx, PEER_PART0_OFF
    mov     rcx, [r14 + LPL_G1_B]
    mov     r8,  [r14 + LPL_G1_PD]
    mov     r9,  [r14 + LPL_G1_RD]
    call    lp_emit_k3v2_1t
    add     rsp, 48
    jmp     .el_after_seq

    ; ======================== FULL ATTENTION LAYER ========================
.el_fa:
    ; 1. Base Q, K, V projections
    mov     rax, [rsp + 8]
    mov     ecx, [rax + SL_ATT_Q*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rax + SL_ATT_K*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .el_att_unfused
    cmp     ecx, [rax + SL_ATT_V*GSLOT_SIZE + GSLOT_QTYPE]
    jne     .el_att_unfused
    cmp     ecx, QT_VFP6_RD32
    je      .el_att_qkv_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .el_att_unfused
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_i3g128_bm32_multi_v2_sm70, 224, 1, 256, 64, 0x2400
%endif
    jmp     .el_att_qkv_cbuf
.el_att_qkv_vfp6:
    EMIT_Q  k_gemv_bn8_vfp6_bm32_multi_sm70, 224, 1, 256, 64, 0x2400
.el_att_qkv_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_Q*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 7168
    mov     dword [rdx + 0x184], 5120
    mov     dword [rdx + 0x188], 6144
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 192
    mov     dword [rdx + 0x194], 208
    mov     dword [rdx + 0x198], 1
    mov     r8, [r9 + SL_ATT_K*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 512
    mov     dword [rdx + 0x1b4], 512
    mov     r8, [r9 + SL_ATT_V*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1b8], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x1c0], r8
    jmp     .el_att_qkv_done
.el_att_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_Q * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 6144
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm

    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_K * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFC_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm

    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_V * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFY_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 512
    mov     r8d, 5120
    xor     r9d, r9d
    call    emit_bn8_gemm
.el_att_qkv_done:

    ; 2. Optional 3-target 80-SM FP16 K3_v2 LoRA (q_proj + k_proj + v_proj)!
    cmp     dword [rsp + 36], 0
    je      .el_att_no_lora0
    EMIT_Q  k_loop_lora_shared_a_add_v2_sm70, 80, 1, 256, 64, LOOP_K3V2_SMEM_BYTES
    mov     r14, [rsp + 40]
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r14 + LPL_G0_ACAT]
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    lea     r8, [rel g_loop_scr_va]
    mov     r8, [r8 + r13*8]
    add     r8, LP_SCR_COOP_OFF
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], 3
    mov     dword [rdx + 0x18c], 1
    mov     eax, [rsp + 20]
    cmp     dword [rsp + 36], 2
    jne     .el_al0_p_ok
    mov     eax, 1
.el_al0_p_ok:
    mov     [rdx + 0x190], eax
    mov     eax, [rsp + 24]
    mov     [rdx + 0x194], eax
    mov     eax, [rel g_loop_laf + LAF_T_MAX]
    dec     eax
    cmp     eax, 1
    jge     .el_al0_tr_ok
    mov     eax, 1
.el_al0_tr_ok:
    mov     [rdx + 0x198], eax
    movss   xmm0, [rel g_loop_laf + LAF_LORA_ALPHA]
    mov     eax, [rel g_loop_laf + LAF_LORA_RANK]
    test    eax, eax
    jnz     .el_al0_rk_ok
    mov     eax, 16
.el_al0_rk_ok:
    cvtsi2ss xmm1, eax
    divss   xmm0, xmm1
    movss   [rdx + 0x19c], xmm0
    mov     eax, 1
    cmp     dword [rsp + 36], 2
    jne     .el_al0_fl_ok
    or      eax, 8
.el_al0_fl_ok:
    mov     [rdx + 0x1a0], eax
    mov     dword [rdx + 0x1a4], 80
    mov     dword [rdx + 0x1a8], 0xff
    mov     dword [rdx + 0x1ac], 0
    ; Target 0: q_proj -> ACT_BUFA_OFF [B, 6144]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r14 + LPL_G0_B0]
    mov     [rdx + 0x1b8], r8
    mov     r8, [r14 + LPL_G0_PD0]
    mov     [rdx + 0x1c0], r8
    mov     r8, [r14 + LPL_G0_RD0]
    mov     [rdx + 0x1c8], r8
    mov     dword [rdx + 0x1d0], 6144
    mov     dword [rdx + 0x1d4], 6144
    ; Target 1: k_proj -> ACT_BUFC_OFF [B, 512]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x1d8], r8
    mov     r8, [r14 + LPL_G0_B1]
    mov     [rdx + 0x1e0], r8
    mov     r8, [r14 + LPL_G0_PD1]
    mov     [rdx + 0x1e8], r8
    mov     r8, [r14 + LPL_G0_RD1]
    mov     [rdx + 0x1f0], r8
    mov     dword [rdx + 0x1f8], 512
    mov     dword [rdx + 0x1fc], 512
    ; Target 2: v_proj -> ACT_BUFY_OFF [B, 512]
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x200], r8
    mov     r8, [r14 + LPL_G0_B2]
    mov     [rdx + 0x208], r8
    mov     r8, [r14 + LPL_G0_PD2]
    mov     [rdx + 0x210], r8
    mov     r8, [r14 + LPL_G0_RD2]
    mov     [rdx + 0x218], r8
    mov     dword [rdx + 0x220], 512
    mov     dword [rdx + 0x224], 512
.el_att_no_lora0:

    ; 3. KV Cache Write + FlashDecoding (FP16 or Q8_0_64; Pass 0 -> G_KV*, Pass p>=1 -> G_LOOP_KV*!)
    cmp     dword [rel g_kv_q8], 0
    jne     .el_fa_q8

    ; --- FP16 KV path ---
    mov     eax, [rsp + 32]                     ; fa_vslot (0..15 base, 16..27 extra)
    cmp     eax, 16
    jae     .el_fa_f16_extra
    mov     r14, rax
    imul    r14, KV_LAYER_BYTES
    add     r14, [r12 + G_KV_VA]                ; kv_k_va
    lea     r15, [r14 + KV_V_OFF]               ; kv_v_va
    jmp     .el_fa_f16_ok
.el_fa_f16_extra:
    sub     eax, 16
    mov     ecx, eax
    shr     eax, 2                              ; extra_p = (v-16)/4
    and     ecx, 3                              ; fa_j = (v-16)%4
    imul    rax, LOOP_KV_PASS_STRIDE
    lea     r8, [rel g_loop_kv_va]
    add     rax, [r8 + r13*8]
    imul    rcx, KV_LAYER_BYTES
    lea     r14, [rax + rcx]                    ; kv_k_va
    lea     r15, [r14 + LOOP_KV_V_OFF]          ; kv_v_va
.el_fa_f16_ok:
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 14, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     [rdx + 0x180], r14
    mov     [rdx + 0x188], r15
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    EMIT_Q  k_attn_gate_256_splitk_b8_sm70, 12, 32, 128, 64, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     [rdx + 0x170], r14
    mov     [rdx + 0x178], r15
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8

    EMIT_Q  k_attn_gate_256_splitk_red_sm70, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    jmp     .el_fa_o_proj

    ; --- Q8_0_64 KV path (Diamond default!) ---
.el_fa_q8:
    mov     eax, [rsp + 32]
    cmp     eax, 16
    jae     .el_fa_q8_extra
    mov     r14, rax
    imul    r14, [rel g_kv_q8_layer_bytes]
    add     r14, [r12 + G_KV_Q8_VA]
    jmp     .el_fa_q8_ok
.el_fa_q8_extra:
    sub     eax, 16
    mov     r14, rax
    imul    r14, [rel g_kv_q8_layer_bytes]
    lea     r8, [rel g_loop_kv_q8_va]
    add     r14, [r8 + r13*8]
.el_fa_q8_ok:
    EMIT_Q  k_qk_norm_rope_kv_256_batch_q38, 12, 1, 32, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x170], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x178], r8
    mov     qword [rdx + 0x180], 0
    mov     qword [rdx + 0x188], 0
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_QNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x198], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x1a0], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1b0], r8
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    EMIT_Q  k_kv_write_q8_0_64_sm70, 2, 1, 128, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFC_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFY_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, r14
    mov     esi, 0x170
    call    lp_fill_kv_q8_ptrs
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_ATT_KNORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x190], r8
    mov     r8, [r12 + G_ROPE_VA]
    mov     [rdx + 0x198], r8
    add     r8, [rel g_rope_sin_off]
    mov     [rdx + 0x1a0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1a8], r8
    mov     dword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b4], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

    EMIT_Q  k_fa_verify_hmma_q8_0_64_sm70, 2, 40, 384, 96, 0xFB00
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x168], r8
    mov     r8, r14
    mov     esi, 0x170
    call    lp_fill_kv_q8_ptrs
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x190], r8
    mov     dword [rdx + 0x198], 40
    mov     dword [rdx + 0x19c], 0
    mov     dword [rdx + 0x1a0], 0

    EMIT_Q  k_flash_decode_q8_0_64_red_sm70, 12, 1, 32, 48, 0
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], 40
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     qword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

.el_fa_o_proj:
    ; 4. Base o_proj -> PEER_PART0_OFF (FP16)
    mov     rdi, [rsp + 8]
    add     rdi, SL_ATT_O * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART0_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, 5120
    mov     r8d, 3072
    mov     r9d, 2
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    ; 5. Optional o_proj LoRA (K3_v2 FP16->FP16 + QMD_DW11_SYSMEMBAR!)
    cmp     dword [rsp + 36], 0
    je      .el_after_seq
    mov     r14, [rsp + 40]
    mov     eax, [rsp + 20]
    mov     edx, 3
    cmp     dword [rsp + 36], 2
    jne     .el_a1_fl
    mov     eax, 1
    or      edx, 8
.el_a1_fl:
    push    qword 1
    push    rdx
    mov     ecx, [rsp + 24 + 16]
    push    rcx
    push    rax
    push    qword 5120
    push    qword 3072
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_XF16_OFF
    mov     rsi, [r14 + LPL_G1_A]
    mov     rdx, [r12 + G_PEER_VA]
    add     rdx, PEER_PART0_OFF
    mov     rcx, [r14 + LPL_G1_B]
    mov     r8,  [r14 + LPL_G1_PD]
    mov     r9,  [r14 + LPL_G1_RD]
    call    lp_emit_k3v2_1t
    add     rsp, 48

    ; ======================== AR #1 (Post-Attention + Post-Norm) ========================
.el_after_seq:
    inc     dword [rel g_loop_ar_seq]
    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART0_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART0_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 8]
    mov     r8, [r8 + SL_POST_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    mov     ecx, [rel g_loop_ar_seq]
    mov     [rdx + 0x1a8], ecx
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1bc], 0
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch

    ; ======================== DENSE SWIGLU MLP ========================
    cmp     dword [rsp + 36], 0
    jne     .el_mlp_unfused

    ; Non-LoRA layer: use fused Diamond VFP6 / I3G128 SwiGLU if available, else unfused
    mov     rdi, [rsp + 8]
    mov     ecx, [rdi + SL_FFN_GATE*GSLOT_SIZE + GSLOT_QTYPE]
    cmp     ecx, [rdi + SL_FFN_UP*GSLOT_SIZE   + GSLOT_QTYPE]
    jne     .el_mlp_unfused
    cmp     ecx, QT_VFP6_RD32
    je      .el_mlp_vfp6
    cmp     ecx, QT_I3G128_RD32
    jne     .el_mlp_unfused
%ifdef I3G128_V2_LEGACY
    EMIT_Q  k_gemv_bn8_ffn_swiglu_i3g128_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x2400
%else
    EMIT_Q  k_gemv_bn8_ffn_swiglu_i3g128_v2_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x2400
%endif
    jmp     .el_mlp_cbuf
.el_mlp_vfp6:
    EMIT_Q  k_gemv_bn8_ffn_swiglu_vfp6_sm70, (FFN_LOCAL / 16), 1, 256, 64, 0x2400
.el_mlp_cbuf:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x160], r8                   ; out_f16_va = ACT_BUFA_OFF (disjoint from ACT_XF16_OFF!)
    mov     r9, [rsp + 8]
    mov     r8, [r9 + SL_FFN_GATE*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x168], r8                   ; w0_va = SL_FFN_GATE
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8                   ; x_f16_va = ACT_XF16_OFF
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8                   ; state_va
    mov     dword [rdx + 0x180], FFN_LOCAL      ; M = 8704
    mov     dword [rdx + 0x184], DIM            ; K = 5120
    mov     dword [rdx + 0x188], 0              ; swap_gu = 0
    mov     dword [rdx + 0x198], 1              ; B_imm = 1
    mov     r8, [r9 + SL_FFN_UP*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x1a0], r8                   ; w1_va = SL_FFN_UP
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFA_OFF
    jmp     .el_mlp_down

.el_mlp_unfused:
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_GATE * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFA_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm

    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_UP * GSLOT_SIZE
    mov     rsi, [r12 + G_ACT_VA]
    add     rsi, ACT_BUFB_OFF
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF
    mov     ecx, FFN_LOCAL
    mov     r8d, DIM
    xor     r9d, r9d
    call    emit_bn8_gemm

    ; Optional up_proj LoRA -> ACT_BUFB_OFF (FP32)
    cmp     dword [rsp + 36], 0
    je      .el_mlp_sw
    mov     r14, [rsp + 40]
    mov     eax, [rsp + 20]
    mov     edx, 1                              ; x=FP16, y=FP32
    cmp     dword [rsp + 36], 2
    jne     .el_g2_fl
    mov     eax, 1
    or      edx, 8
.el_g2_fl:
    push    qword 0
    push    rdx
    mov     ecx, [rsp + 24 + 16]
    push    rcx
    push    rax
    push    qword FFN_LOCAL
    push    qword DIM
    mov     rdi, [r12 + G_ACT_VA]
    add     rdi, ACT_XF16_OFF
    mov     rsi, [r14 + LPL_G2_A]
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_BUFB_OFF
    mov     rcx, [r14 + LPL_G2_B]
    mov     r8,  [r14 + LPL_G2_PD]
    mov     r9,  [r14 + LPL_G2_RD]
    call    lp_emit_k3v2_1t
    add     rsp, 48

.el_mlp_sw:
    EMIT_Q  k_swiglu_batch_f16_q38, 17, 1, 128, 32, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    lea     r8, [rcx + ACT_BUFA_OFF]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], FFN_LOCAL
    mov     rdi, rax
    mov     esi, PT_GRID_X_SWIGLU
    call    add_patch
    mov     rdx, [r12 + G_ACT_VA]
    add     rdx, ACT_XF16_OFF

.el_mlp_down:
    ; Base FFN down -> PEER_PART1_OFF (FP16 for layers 0..62, FP32 for layer 63!)
    mov     r14, rdx                            ; save input x_va for down_proj LoRA
    mov     rdi, [rsp + 8]
    add     rdi, SL_FFN_DOWN * GSLOT_SIZE
    mov     rsi, [r12 + G_PEER_VA]
    add     rsi, PEER_PART1_OFF
    mov     ecx, DIM
    mov     r8d, FFN_LOCAL
    mov     r9d, 2
    cmp     dword [rsp + 16], 63
    jne     .el_dn_go
    xor     r9d, r9d
.el_dn_go:
    call    emit_bn8_gemm
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR

    ; Optional down_proj LoRA (K3_v2 FP16->FP16 + QMD_DW11_SYSMEMBAR; layer 63 has no LoRA!)
    cmp     dword [rsp + 36], 0
    je      .el_ar2
    mov     r15, [rsp + 40]
    mov     eax, [rsp + 20]
    mov     edx, 3                              ; x=FP16, y=FP16
    cmp     dword [rsp + 36], 2
    jne     .el_g3_fl
    mov     eax, 1
    or      edx, 8
.el_g3_fl:
    push    qword 1                             ; sysmembar = 1!
    push    rdx
    mov     ecx, [rsp + 24 + 16]
    push    rcx
    push    rax
    push    qword DIM
    push    qword FFN_LOCAL
    mov     rdi, r14                            ; ACT_XF16_OFF
    mov     rsi, [r15 + LPL_G3_A]
    mov     rdx, [r12 + G_PEER_VA]
    add     rdx, PEER_PART1_OFF
    mov     rcx, [r15 + LPL_G3_B]
    mov     r8,  [r15 + LPL_G3_PD]
    mov     r9,  [r15 + LPL_G3_RD]
    call    lp_emit_k3v2_1t
    add     rsp, 48

    ; ======================== AR #2 (Post-MLP + Next Norm + DFlash2 Tap) ========================
.el_ar2:
    inc     dword [rel g_loop_ar_seq]
    cmp     dword [rsp + 16], 63
    je      .el_ar2_last

    EMIT_Q  k_nvlink_ar_f16_res_rmsnorm_b8_sm70, 1, 1, 512, 48, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x170], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x178], r9
    mov     r8, [rsp + 8]
    add     r8, 256
    mov     r8, [r8 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x180], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x188], r8
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x190], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x198], r9
    mov     qword [rdx + 0x1a0], 0
    mov     ecx, [rel g_loop_ar_seq]
    mov     [rdx + 0x1a8], ecx

    ; DFlash2 Tap Guard: for core layer 33, emit tap ONLY on final pass (pass_idx == total_passes - 1)!
    xor     r8d, r8d
    xor     r9d, r9d
    mov     edi, [rsp + 16]
    cmp     edi, 33
    jne     .el_tap_query
    mov     ecx, [rsp + 24]
    dec     ecx
    cmp     [rsp + 20], ecx
    jne     .el_tap_store
.el_tap_query:
    push    rax
    push    rdx
    mov     esi, r13d
    call    df2_tap_info
    mov     r8, rax
    mov     r9d, edx
    pop     rdx
    pop     rax
.el_tap_store:
    mov     [rdx + 0x1b0], r8
    mov     [rdx + 0x1b8], r9d
    xor     ecx, ecx
    test    r9d, r9d
    jz      .el_tap_st0
    mov     ecx, 51200
.el_tap_st0:
    mov     [rdx + 0x1bc], ecx
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    jmp     .el_done

.el_ar2_last:
    EMIT_Q  k_nvlink_allreduce_batch_add_v2, 64, 1, 256, 40, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     r8, [r12 + G_PEER_VA]
    add     r8, PEER_PART1_OFF
    mov     [rdx + 0x168], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    add     r9, PEER_PART1_OFF
    mov     [rdx + 0x170], r9
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     r8, [r12 + G_PEER_VA]
    mov     [rdx + 0x188], r8
    mov     r9, [rsp + 0]
    mov     r9, [r9 + G_PEER_VA]
    mov     [rdx + 0x190], r9
    mov     ecx, [rel g_loop_ar_seq]
    mov     [rdx + 0x198], ecx
    mov     qword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a8], 0
    mov     dword [rdx + 0x1ac], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch

.el_done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; lp_write_pushbuf(r12 = dev, esi = pb_off, rdx = first_qmd)
lp_write_pushbuf:
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, rsi
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, rdx
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    ret

; lp_build_graphs_for_rank(r12 = dev, r13 = rank, rdi = peer_dev, esi = eff_t) -> eax = 0 or -1
lp_build_graphs_for_rank:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 40
    ; [rsp +  0] = peer_dev
    ; [rsp +  8] = eff_t (2..4)
    ; [rsp + 12] = is_spec (0=main, 1=spec_verify)
    ; [rsp + 16] = cur_pass (0..eff_t-1)
    ; [rsp + 20] = gdn_base_cnt / fa_base_cnt
    mov     [rsp + 0], rdi
    mov     [rsp + 8], esi

    mov     dword [g_loop_nqmd + r13*4], 0
    mov     dword [rsp + 12], 0                 ; start with Main graph (g_building_b8 = 6)

.lbg_mode_lp:
    mov     eax, [g_loop_nqmd + r13*4]
    mov     [g_loop_cur_gstart + r13*4], eax
    mov     dword [rel g_loop_ar_seq], 0
    mov     rax, [r12 + G_ACT_VA]
    add     rax, ACT_STATE_OFF
    mov     [rel g_cur_state_va], rax

    cmp     dword [rsp + 12], 0
    jne     .lbg_set_spec
    mov     dword [rel g_building_b8], 6
    mov     dword [g_loop_main_npatch + r13*4], 0
    jmp     .lbg_head
.lbg_set_spec:
    mov     dword [rel g_building_b8], 7
    mov     dword [g_loop_spec_npatch + r13*4], 0

.lbg_head:
    ; 1. Embedding + optional FP64 RoPE
    call    emit_embed_q38
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel q38_gpu_embd]
    mov     rcx, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x168], rcx
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_TOKS_OFF
    mov     [rdx + 0x170], rcx
    mov     rcx, [rel g_cur_state_va]
    mov     [rdx + 0x178], rcx
    mov     dword [rdx + 0x180], 1
    mov     dword [rdx + 0x184], 0
    mov     dword [rdx + 0x188], 0
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     rdi, rax
    mov     esi, PT_GRID_Y_B
    call    add_patch
    mov     rdi, [rel g_cur_state_va]
    call    emit_rope_fp64_if_enabled

    ; 2. Prelude: Layers 0..23 (18 GDN + 6 FA, Pass 0)
    xor     r14d, r14d                          ; phys_layer = 0..23
    xor     r15d, r15d                          ; gdn_cnt = 0..17
    xor     ebp, ebp                            ; fa_cnt  = 0..5
.lbg_pre_lp:
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .lbg_pre_fa
    mov     r9d, r15d
    inc     r15d
    jmp     .lbg_pre_call
.lbg_pre_fa:
    mov     r9d, ebp
    inc     ebp
.lbg_pre_call:
    mov     rdi, [rsp + 0]
    mov     esi, r14d
    xor     edx, edx                            ; pass = 0
    mov     ecx, [rsp + 8]                      ; total_passes
    mov     r8d, [rsp + 12]                     ; is_spec
    call    lp_emit_one_layer
    inc     r14d
    cmp     r14d, 24
    jl      .lbg_pre_lp

    ; Save Anchor a = h_23 -> LP_SCR_ANCHOR_OFF (bit-exact K4 identity copy!)
    lea     rax, [rel g_loop_scr_va]
    mov     rdi, [rax + r13*8]
    add     rdi, LP_SCR_ANCHOR_OFF
    mov     rsi, [r12 + G_ACT_VA]
    call    lp_emit_k4_copy

    ; 3. Core Pass 0: Layers 24..39 (base GDN slots 18..29, base FA slots 6..9)
    mov     r14d, 24
.lbg_c0_lp:
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .lbg_c0_fa
    mov     r9d, r15d
    inc     r15d
    jmp     .lbg_c0_call
.lbg_c0_fa:
    mov     r9d, ebp
    inc     ebp
.lbg_c0_call:
    mov     rdi, [rsp + 0]
    mov     esi, r14d
    xor     edx, edx
    mov     ecx, [rsp + 8]
    mov     r8d, [rsp + 12]
    call    lp_emit_one_layer
    inc     r14d
    cmp     r14d, 40
    jl      .lbg_c0_lp

    ; Save Pass-0 exit m_0 -> LP_SCR_FIRST_S_OFF AND LP_SCR_PREV_S_OFF!
    lea     rax, [rel g_loop_scr_va]
    mov     rdi, [rax + r13*8]
    add     rdi, LP_SCR_FIRST_S_OFF
    mov     rsi, [r12 + G_ACT_VA]
    call    lp_emit_k4_copy

    lea     rax, [rel g_loop_scr_va]
    mov     rdi, [rax + r13*8]
    add     rdi, LP_SCR_PREV_S_OFF
    mov     rsi, [r12 + G_ACT_VA]
    call    lp_emit_k4_copy

    ; 4. Recurrent Core Passes p = 1 .. eff_t - 1
    mov     dword [rsp + 16], 1
.lbg_pass_lp:
    mov     ebx, [rsp + 16]
    cmp     ebx, [rsp + 8]
    jge     .lbg_coda_entry

    ; 4a. K1_v2 WorkspaceEntry (80-SM persistent cooperative FP16!)
    EMIT_Q  k_loop_workspace_entry_v2_sm70, 80, 1, 256, 64, LOOP_K1V2_SMEM_BYTES
    mov     rax, r13
    imul    rax, LPWE_SIZE
    lea     r14, [rel g_lp_we]
    add     r14, rax
    lea     r9, [rel g_loop_scr_va]
    mov     r9, [r9 + r13*8]
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                  ; x_out_va = ACT_X_OFF
    lea     r8, [r9 + LP_SCR_ANCHOR_OFF]
    mov     [rdx + 0x168], r8                   ; a_va = anchor
    lea     r8, [r9 + LP_SCR_PREV_S_OFF]
    mov     [rdx + 0x170], r8                   ; s_va = prev exit s_{p-1}
    mov     r8, [r14 + LPWE_NORM_A]
    mov     [rdx + 0x178], r8
    mov     r8, [r14 + LPWE_NORM_S]
    mov     [rdx + 0x180], r8
    mov     r8, [r14 + LPWE_ENTRY_A]
    mov     [rdx + 0x188], r8
    mov     r8, [r14 + LPWE_ENTRY_B]
    mov     [rdx + 0x190], r8
    mov     r8, [r14 + LPWE_GS_BASE]
    mov     [rdx + 0x198], r8
    mov     r8, [r14 + LPWE_GS_PASS]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r14 + LPWE_GS_REM]
    mov     [rdx + 0x1a8], r8
    mov     r8, [r14 + LPWE_GM_BASE]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r14 + LPWE_GM_PASS]
    mov     [rdx + 0x1b8], r8
    mov     r8, [r14 + LPWE_GM_REM]
    mov     [rdx + 0x1c0], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1c8], r8
    lea     r8, [r9 + LP_SCR_COOP_OFF]
    mov     [rdx + 0x1d0], r8
    mov     dword [rdx + 0x1d8], DIM
    mov     eax, [rel g_loop_laf + LAF_ENTRY_RANK]
    test    eax, eax
    jnz     .lbg_k1_rk
    mov     eax, 128
.lbg_k1_rk:
    mov     [rdx + 0x1dc], eax
    mov     dword [rdx + 0x1e0], 1              ; B_imm
    mov     [rdx + 0x1e4], ebx                  ; pass_idx = p (1-based)
    mov     eax, [rsp + 8]
    mov     [rdx + 0x1e8], eax                  ; total_passes = T
    mov     eax, [rel g_loop_laf + LAF_T_MAX]
    mov     [rdx + 0x1ec], eax                  ; T_max
    mov     eax, [rel g_loop_laf + LAF_RMS_EPS]
    mov     [rdx + 0x1f0], eax                  ; rms_eps
    xor     eax, eax
    test    dword [rel g_loop_laf + LAF_FLAGS], DLOOP_FLAG_GATE_PER_CHANNEL
    jnz     .lbg_k1_pc
    or      eax, 1                              ; scalar gate
.lbg_k1_pc:
    cmp     dword [rel g_loop_laf + LAF_DELTA_RMS_MATCH], 0
    je      .lbg_k1_fl
    or      eax, 4                              ; v4/v4.1 delta_rms_match!
.lbg_k1_fl:
    mov     [rdx + 0x1f4], eax
    mov     dword [rdx + 0x1f8], 80             ; n_ctas = 80
    mov     dword [rdx + 0x1fc], 0xff           ; active_mask_imm

    ; 4b. Core layers j = 0..15 (phys_layer = 24 + j) on pass p
    mov     dword [rsp + 20], 0                 ; gdn_j = 0..11
    mov     dword [rsp + 24], 0                 ; fa_j  = 0..3
    xor     r14d, r14d                          ; j = 0..15
.lbg_cp_lp:
    ; Emit K2_v2 LayerMixer WITH FUSED DOWNSTREAM input_layernorm (flags |= 16)!
    EMIT_Q  k_loop_layer_mixer_v2_sm70, 80, 1, 256, 64, LOOP_K2V2_SMEM_BYTES
    mov     rax, r13
    shl     rax, 4
    add     rax, r14
    imul    rax, LPMX_SIZE
    lea     r10, [rel g_lp_mix]
    add     r10, rax
    lea     r9, [rel g_loop_scr_va]
    mov     r9, [r9 + r13*8]
    mov     rcx, [r12 + G_ACT_VA]
    mov     [rdx + 0x160], rcx                  ; x_out_va = ACT_X_OFF
    mov     [rdx + 0x168], rcx                  ; x_va     = ACT_X_OFF
    lea     r8, [r9 + LP_SCR_PREV_S_OFF]
    mov     [rdx + 0x170], r8                   ; m_va     = prev exit s_{p-1}
    mov     r8, [r10 + LPMX_NORM]
    mov     [rdx + 0x178], r8
    mov     r8, [r10 + LPMX_MIX_A]
    mov     [rdx + 0x180], r8
    mov     r8, [r10 + LPMX_MIX_B]
    mov     [rdx + 0x188], r8
    mov     r8, [r10 + LPMX_DK_BASE]
    mov     [rdx + 0x190], r8
    mov     r8, [r10 + LPMX_DK_PASS]
    mov     [rdx + 0x198], r8
    mov     r8, [r10 + LPMX_DK_REM]
    mov     [rdx + 0x1a0], r8
    mov     r8, [r10 + LPMX_G_BASE]
    mov     [rdx + 0x1a8], r8
    mov     r8, [r10 + LPMX_G_PASS]
    mov     [rdx + 0x1b0], r8
    mov     r8, [r10 + LPMX_G_REM]
    mov     [rdx + 0x1b8], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x1c0], r8
    lea     r8, [r9 + LP_SCR_COOP_OFF]
    mov     [rdx + 0x1c8], r8
    mov     dword [rdx + 0x1d0], DIM
    mov     eax, [rel g_loop_laf + LAF_MIXER_RANK]
    test    eax, eax
    jnz     .lbg_k2_rk
    mov     eax, 128
.lbg_k2_rk:
    mov     [rdx + 0x1d4], eax
    mov     dword [rdx + 0x1d8], 1              ; B_imm
    mov     [rdx + 0x1dc], ebx                  ; pass_idx = p (1-based)
    mov     eax, [rsp + 8]
    mov     [rdx + 0x1e0], eax                  ; total_passes = T
    mov     eax, [rel g_loop_laf + LAF_T_MAX]
    mov     [rdx + 0x1e4], eax                  ; T_max
    mov     eax, [rel g_loop_laf + LAF_RMS_EPS]
    mov     [rdx + 0x1e8], eax                  ; rms_eps
    mov     eax, 16                             ; bit4=fused downstream input_layernorm (baked 1+w, FP16 out!)
    test    dword [rel g_loop_laf + LAF_FLAGS], DLOOP_FLAG_GATE_PER_CHANNEL
    jnz     .lbg_k2_pc
    or      eax, 1
.lbg_k2_pc:
    cmp     dword [rel g_loop_laf + LAF_DELTA_RMS_MATCH], 0
    je      .lbg_k2_fl
    or      eax, 4
.lbg_k2_fl:
    mov     [rdx + 0x1ec], eax
    mov     dword [rdx + 0x1f0], 80             ; n_ctas
    mov     dword [rdx + 0x1f4], 0xff           ; active_mask_imm
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x1f8], r8                   ; ln_out_va = ACT_XF16_OFF!
    ; Downstream SL_ATTN_NORM for layer (24 + j)
    mov     rax, r13
    shl     rax, 6
    lea     r8d, [r14d + 24]
    add     rax, r8
    shl     rax, 8
    lea     r10, [rel q38_gpu_layers]
    mov     r8, [r10 + rax + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x200], r8                   ; ln_w_va
    mov     dword [rdx + 0x208], 0              ; ln_eps = 0 (1e-6f)
    mov     dword [rdx + 0x20c], 0

    ; Emit core layer (24 + j) with virtual GDN/FA slot for pass p >= 1!
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .lbg_cp_fa
    ; extra GDN vslot = 48 + (p - 1) * 12 + gdn_j
    lea     eax, [ebx - 1]
    imul    eax, 12
    add     eax, 48
    add     eax, [rsp + 20]
    inc     dword [rsp + 20]
    mov     r9d, eax
    jmp     .lbg_cp_call
.lbg_cp_fa:
    ; extra FA vslot = 16 + (p - 1) * 4 + fa_j
    lea     eax, [ebx - 1]
    shl     eax, 2
    add     eax, 16
    add     eax, [rsp + 24]
    inc     dword [rsp + 24]
    mov     r9d, eax
.lbg_cp_call:
    mov     rdi, [rsp + 0]
    lea     esi, [r14d + 24]
    mov     edx, ebx                            ; pass_idx = p
    mov     ecx, [rsp + 8]                      ; total_passes = T
    mov     r8d, [rsp + 12]                     ; is_spec
    call    lp_emit_one_layer

    inc     r14d
    cmp     r14d, 16
    jl      .lbg_cp_lp

    ; 4c. Optional K6 EchoLock / Riccati on L39 exit state m_p!
    mov     eax, [rel g_loop_echolock]
    or      eax, [rel g_loop_riccati]
    jz      .lbg_no_k6
    EMIT_Q  k_loop_echolock_riccati_sm70, 1, 1, 256, 64, 0x200
    mov     rcx, [r12 + G_ACT_VA]
    lea     r9, [rel g_loop_scr_va]
    mov     r9, [r9 + r13*8]
    mov     [rdx + 0x160], rcx                  ; cur_exit_va = ACT_X_OFF
    lea     r8, [r9 + LP_SCR_PREV_S_OFF]
    mov     [rdx + 0x168], r8                   ; prev_exit_va = m_{p-1}
    xor     r8d, r8d
    mov     ecx, [rel g_loop_riccati]
    cmp     ebx, 2
    jl      .lbg_k6_pd_ok
    lea     r8, [r9 + LP_SCR_PREVD_OFF]         ; m_{p-2} (for live Riccati prev_delta = m_{p-1} - m_{p-2}!)
    or      ecx, 4                              ; bit2: prev_delta_va holds m_{p-2}
.lbg_k6_pd_ok:
    mov     [rdx + 0x170], r8                   ; prev_delta_va (0 on p==1; m_{p-2} on p>=2)
    lea     r8, [r9 + LP_SCR_METRICS_OFF]
    mov     [rdx + 0x178], r8                   ; metrics_out_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     dword [rdx + 0x188], DIM
    mov     dword [rdx + 0x18c], 1
    mov     [rdx + 0x190], ebx                  ; pass_idx
    mov     dword [rdx + 0x194], 3              ; min_riccati_pass = 3
    mov     dword [rdx + 0x198], 0              ; outlier_thresh = 8.0f
    mov     dword [rdx + 0x19c], 0              ; rho_guard = 0.58f
    mov     [rdx + 0x1a0], ecx                  ; bit0=Riccati, bit2=m_{p-2} mode
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
.lbg_no_k6:

    ; If another pass follows (p + 1 < T): shift m_{p-1} -> LP_SCR_PREVD_OFF (for Riccati) & m_p -> LP_SCR_PREV_S_OFF!
    lea     eax, [ebx + 1]
    cmp     eax, [rsp + 8]
    jge     .lbg_pass_nxt
    mov     eax, [rel g_loop_echolock]
    or      eax, [rel g_loop_riccati]
    jz      .lbg_skip_prev2
    lea     rax, [rel g_loop_scr_va]
    mov     rdi, [rax + r13*8]
    lea     rsi, [rdi + LP_SCR_PREV_S_OFF]
    add     rdi, LP_SCR_PREVD_OFF
    call    lp_emit_k4_copy
.lbg_skip_prev2:
    lea     rax, [rel g_loop_scr_va]
    mov     rdi, [rax + r13*8]
    add     rdi, LP_SCR_PREV_S_OFF
    mov     rsi, [r12 + G_ACT_VA]
    call    lp_emit_k4_copy
.lbg_pass_nxt:
    inc     dword [rsp + 16]
    jmp     .lbg_pass_lp

    ; 5. LoopCD-Hidden (K4) right before Coda Layer 40 (runtime-patched omega!) + L40 RMSNorm
.lbg_coda_entry:
    EMIT_Q  k_loop_cd_hidden_sm70, 1, 1, 256, 48, 0x100
    cmp     dword [rsp + 12], 0
    jne     .lbg_save_spec_cd
    mov     [g_loop_cd_qmd + r13*8], rax
    jmp     .lbg_cd_fill
.lbg_save_spec_cd:
    mov     [g_loop_spec_cd_qmd + r13*8], rax
.lbg_cd_fill:
    mov     rcx, [r12 + G_ACT_VA]
    lea     r9, [rel g_loop_scr_va]
    mov     r9, [r9 + r13*8]
    mov     [rdx + 0x160], rcx                  ; h_out_va = ACT_X_OFF (in-place!)
    mov     [rdx + 0x168], rcx                  ; m_t_va   = ACT_X_OFF
    lea     r8, [r9 + LP_SCR_PREV_S_OFF]
    cmp     dword [rel g_loop_laf + LAF_LOOPCD_REF], LOOPCD_REF_FIRST
    jne     .lbg_cd_ref_ok
    lea     r8, [r9 + LP_SCR_FIRST_S_OFF]
.lbg_cd_ref_ok:
    mov     [rdx + 0x170], r8                   ; m_prev_va
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], 1
    mov     dword [rdx + 0x188], 0              ; omega patched dynamically per call!
    mov     dword [rdx + 0x18c], 0              ; 1e-12f
    mov     dword [rdx + 0x190], 0              ; 8.0f
    mov     dword [rdx + 0x194], 1              ; flags = 1 (outlier-guarded!)
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch

    ; Recompute L40 input_layernorm from LoopCD/Riccati-updated ACT_X_OFF!
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r11, r13
    shl     r11, 6
    add     r11, 40
    shl     r11, 8
    lea     r10, [rel q38_gpu_layers]
    mov     r8, [r10 + r11 + SL_ATTN_NORM*GSLOT_SIZE + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch

    ; 6. Coda (40..51, LoRA active) + Tail (52..63, stock) using Pass-0 GDN 30..47 & FA 10..15!
    mov     r14d, 40
.lbg_tail_lp:
    mov     eax, r14d
    and     eax, 3
    cmp     eax, 3
    je      .lbg_tail_fa
    mov     r9d, r15d
    inc     r15d
    jmp     .lbg_tail_call
.lbg_tail_fa:
    mov     r9d, ebp
    inc     ebp
.lbg_tail_call:
    mov     rdi, [rsp + 0]
    mov     esi, r14d
    mov     edx, [rsp + 8]
    dec     edx                                 ; pass = T - 1
    mov     ecx, [rsp + 8]
    mov     r8d, [rsp + 12]
    call    lp_emit_one_layer
    inc     r14d
    cmp     r14d, 64
    jl      .lbg_tail_lp

    ; 7. Final Output RMSNorm + LM-Head + Argmax + Optional Diamond perm_lut Remap + REL0!
    EMIT_Q  k_rmsnorm_batch_f16_q38, 1, 1, 256, 48, 0x400
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], rcx
    mov     r9, r13
    shl     r9, 4
    lea     r8, [rel q38_gpu_out_norm]
    mov     r8, [r8 + r9 + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x178], r8
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch

    cmp     dword [rel q38_gpu_lmhead + GSLOT_QTYPE], QT_I8G64_RD32
    je      .lbg_lmh_diamond
    cmp     dword [rel g_decode_compact], 0
    jne     .lbg_lmh_q22b
    EMIT_Q  k_lmhead_b8_hmma_planar_q6k_sm70, Q19_LM_VER_GRID, 1, 128, 64, 0x5500
    mov     ecx, [rax + 17*4]
    and     ecx, ~(0x7f << 18)
    or      ecx, (0x19 << 18)
    mov     [rax + 17*4], ecx
    mov     ecx, [rax + 20*4]
    and     ecx, ~(0x7f << 17)
    or      ecx, (0x19 << 17)
    mov     [rax + 20*4], ecx
    jmp     .lbg_lmh_q6_args
.lbg_lmh_q22b:
    EMIT_Q  k_lmhead_b8_hmma_q6k_rd32_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
.lbg_lmh_q6_args:
    cmp     dword [rsp + 12], 0
    jne     .lbg_rec_q6_spec
    mov     [g_loop_main_lmh_qmd + r13*8], rax
    jmp     .lbg_rec_q6_dn
.lbg_rec_q6_spec:
    mov     [g_loop_spec_lmh_qmd + r13*8], rax
.lbg_rec_q6_dn:
    mov     dword [rel g_lmh_t20_patched], -1
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    jmp     .lbg_argmax

.lbg_lmh_diamond:
    EMIT_Q  k_lmhead_b8_hmma_i8g64_8w_sm70, Q19_LM_VER_GRID, 1, 256, 64, 0x2a00
    cmp     dword [rsp + 12], 0
    jne     .lbg_rec_dia_spec
    mov     [g_loop_main_lmh_qmd + r13*8], rax
    jmp     .lbg_rec_dia_dn
.lbg_rec_dia_spec:
    mov     [g_loop_spec_lmh_qmd + r13*8], rax
.lbg_rec_dia_dn:
    mov     dword [rel g_lmh_t20_patched], -1
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     rax, r13
    shl     rax, 4
    lea     r8, [rel q38_gpu_lmhead]
    mov     r8, [r8 + rax + GSLOT_VA]
    mov     [rdx + 0x168], r8
    lea     r8, [rcx + ACT_XF16_OFF]
    mov     [rdx + 0x170], r8
    mov     qword [rdx + 0x178], 0
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x180], r8
    mov     qword [rdx + 0x188], 0
    mov     dword [rdx + 0x190], VOCAB_HALF
    mov     r8d, r13d
    imul    r8d, VOCAB_HALF
    mov     [rdx + 0x194], r8d
    mov     dword [rdx + 0x198], Q19_LM_VER_GRID
    mov     dword [rdx + 0x19c], 1
    mov     dword [rdx + 0x1a0], 1
    mov     qword [rdx + 0x1a8], 0
    mov     qword [rdx + 0x1b0], 0
    mov     dword [rdx + 0x1b8], 0

.lbg_argmax:
    EMIT_Q  k_argmax_b8_reduce_sm70, 1, 1, 256, 32, 0x400
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_ACT_VA]
    lea     r8, [rcx + ACT_SK_OFF]
    mov     [rdx + 0x160], r8
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x168], r8
    mov     r8, [rel g_cur_state_va]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], Q19_LM_VER_GRID
    mov     dword [rdx + 0x17c], 1
    push    rax
    mov     rdi, rax
    mov     esi, PT_GRID_X_B
    call    add_patch
    pop     rax

    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    cmp     qword [r8 + rcx + GSLOT_VA], 0
    je      .lbg_rel0
    EMIT_Q  k_frspec_remap_top16_sm70, 1, 1, 128, 32, 0
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     r8, [r12 + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    mov     [rdx + 0x160], r8
    mov     [rdx + 0x168], r8
    mov     rcx, r13
    shl     rcx, 4
    lea     r8, [rel st_gpu_perm_lut]
    mov     r8, [r8 + rcx + GSLOT_VA]
    mov     [rdx + 0x170], r8
    mov     dword [rdx + 0x178], 8
    mov     dword [rdx + 0x17c], 8
    mov     dword [rdx + 0x180], 4
    mov     dword [rdx + 0x184], VOCAB_SIZE

.lbg_rel0:
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    ; Write pushbuffer + WC fence
    cmp     dword [rsp + 12], 0
    jne     .lbg_pb_spec
    mov     esi, CTRL_PB_LOOP_MAIN_OFF
    mov     rdx, [g_loop_main_first + r13*8]
    call    lp_write_pushbuf
    mov     esi, CTRL_PB_LOOP_VIS_OFF
    mov     rdx, [g_loop_main_l0_norm + r13*8]
    call    lp_write_pushbuf
    mfence
    mov     rax, [g_loop_main_last + r13*8]
    mov     eax, [rax + QMD_REL0_PAYLOAD_OFF]
    lfence
    ; If DFlash2 enabled, build Spec-Verify graph next!
    cmp     dword [rel df2_enabled], 0
    je      .lbg_chk_qmd
    mov     dword [rsp + 12], 1
    jmp     .lbg_mode_lp

.lbg_pb_spec:
    mov     esi, CTRL_PB_LOOP_SPEC_OFF
    mov     rdx, [g_loop_spec_first + r13*8]
    call    lp_write_pushbuf
    mfence
    mov     rax, [g_loop_spec_last + r13*8]
    mov     eax, [rax + QMD_REL0_PAYLOAD_OFF]
    lfence

    ; --- 8. Build DFlash2 TreeWY In-Place Commit Graph (g_building_b8 = 8)! ---
    mov     eax, [g_loop_nqmd + r13*4]
    mov     [g_loop_cur_gstart + r13*4], eax
    mov     dword [rel g_building_b8], 8
    mov     dword [g_loop_commit_ntwy + r13*4], 0

    ; Total virtual GDN slots = 48 + (eff_t - 1) * 12
    mov     r15d, [rsp + 8]
    dec     r15d
    imul    r15d, 12
    add     r15d, 48                            ; total_gdn_vslots (60..84)

    xor     ebx, ebx                            ; vslot = 0..total_gdn_vslots-1
.lbg_cmt_lp:
    cmp     ebx, r15d
    jae     .lbg_cmt_fin
    ; Compute conv0_va (r8), ssm_va (r9), conv_w_va (r10), spec_slot_va (r14)
    mov     r14, rbx
    imul    r14, LP_SPEC_LAYER_STRIDE
    lea     rax, [rel g_loop_spec_va]
    add     r14, [rax + r13*8]

    cmp     ebx, 48
    jae     .lbg_cmt_extra
    ; Base GDN slot ebx (0..47) -> phys_layer = (ebx/3)*4 + (ebx%3)
    mov     eax, ebx
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    shl     eax, 2
    add     eax, edx                            ; phys_layer
    mov     rcx, r13
    shl     rcx, 6
    add     rcx, rax
    shl     rcx, 8
    lea     r10, [rel q38_gpu_layers]
    mov     r10, [r10 + rcx + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    mov     r8, rbx
    imul    r8, ST_CONV_LAYER
    add     r8, [r12 + G_ST_VA]
    mov     r9, rbx
    imul    r9, ST_SSM_LAYER
    add     r9, [r12 + G_ST_VA]
    add     r9, ST_SSM_OFF
    jmp     .lbg_cmt_emit
.lbg_cmt_extra:
    lea     eax, [ebx - 48]
    xor     edx, edx
    mov     ecx, 12
    div     ecx                                 ; eax=extra_p, edx=gdn_j (0..11)
    push    rax
    push    rdx
    mov     eax, edx
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    shl     eax, 2
    add     eax, edx
    add     eax, 24                             ; phys_layer in 24..39
    mov     rcx, r13
    shl     rcx, 6
    add     rcx, rax
    shl     rcx, 8
    lea     r10, [rel q38_gpu_layers]
    mov     r10, [r10 + rcx + SL_GDN_CONV*GSLOT_SIZE + GSLOT_VA]
    pop     rdx
    pop     rax
    imul    rax, LOOP_ST_PASS_STRIDE
    lea     rcx, [rel g_loop_st_va]
    add     rax, [rcx + r13*8]
    mov     r8, rdx
    imul    r8, ST_CONV_LAYER
    lea     r8, [rax + r8 + LOOP_ST_CONV0_OFF]
    mov     r9, rdx
    imul    r9, ST_SSM_LAYER
    lea     r9, [rax + r9 + LOOP_ST_SSM_OFF]

.lbg_cmt_emit:
    push    r8
    push    r9
    push    r10
    ; 1. Commit conv_hist[a..a+2] -> conv_st0[0..2] (reads CTRL_DF2_STATE_OFF[+16]=0, [+32]=a!)
    EMIT_Q  k_conv4_silu_spec_q38, 40, 1, 128, 48, 0x400
    pop     r10
    pop     r9
    pop     r8
    mov     rcx, [r12 + G_ACT_VA]
    lea     r11, [rcx + ACT_BUFB_OFF]
    mov     [rdx + 0x160], r11
    mov     [rdx + 0x168], r11
    mov     [rdx + 0x170], r10                  ; conv_w_va
    mov     [rdx + 0x178], r8                   ; conv_st0_va
    lea     r11, [r14 + LP_SPEC_CONVH_OFF]
    mov     [rdx + 0x180], r11                  ; conv_hist_va
    mov     r11, [r12 + G_CTRL_VA]
    add     r11, CTRL_DF2_STATE_OFF
    mov     [rdx + 0x188], r11                  ; host-mirrored state_va ([+16]=0, [+32]=a!)
    mov     dword [rdx + 0x190], 1

    ; 2. Commit winning path 0..a-1 into ssm_state_va via K10 TreeWY (y_out_va=0)!
    push    r9
    EMIT_Q  k_loop_treewy_gdn_verify_sm70, 24, 1, 128, 64, LOOP_TREEWY_SMEM_BYTES
    pop     r9
    ; Record QMD ptr so q38_loop_spec_commit(a) patches N_imm=a & win_node=a-1!
    mov     ecx, [g_loop_commit_ntwy + r13*4]
    inc     dword [g_loop_commit_ntwy + r13*4]
    mov     r11, r13
    imul    r11, LP_MAX_COMMIT_TWY
    add     r11, rcx
    lea     r10, [rel g_loop_commit_twy_qmds]
    mov     [r10 + r11*8], rax

    lea     r11, [r14 + LP_SPEC_KVPOST_OFF]
    mov     [rdx + 0x160], r11                  ; q_va (valid ptr, unused when y_out_va=0)
    mov     [rdx + 0x168], r11                  ; k_va [8, 4096]
    lea     r10, [r11 + 1024*4]
    mov     [rdx + 0x170], r10                  ; v_va (+1024 floats)
    lea     r10, [r14 + LP_SPEC_SA_OFF + 128]
    mov     [rdx + 0x178], r10                  ; g_va = log2(g)
    lea     r10, [r14 + LP_SPEC_SB_OFF]
    mov     [rdx + 0x180], r10                  ; beta_va
    mov     [rdx + 0x188], r9                   ; ssm_state_va
    mov     qword [rdx + 0x190], 0              ; y_out_va = 0 (commit only!)
    mov     qword [rdx + 0x198], 0              ; parent_va = 0 (linear chain)
    mov     qword [rdx + 0x1a0], 0              ; state_va = 0 (use patched N_imm!)
    mov     dword [rdx + 0x1a8], 1              ; N_imm (patched per commit!)
    mov     dword [rdx + 0x1ac], 0              ; win_node (patched per commit!)
    mov     dword [rdx + 0x1b0], 24
    mov     dword [rdx + 0x1b4], 8
    mov     dword [rdx + 0x1b8], 4096           ; q_stride
    mov     dword [rdx + 0x1bc], 4096           ; k_stride
    mov     dword [rdx + 0x1c0], 4096           ; v_stride
    mov     dword [rdx + 0x1c4], 3072
    mov     dword [rdx + 0x1c8], 64
    mov     dword [rdx + 0x1cc], 64
    mov     dword [rdx + 0x1d0], 2              ; flags = 2 (log2(g))

    inc     ebx
    jmp     .lbg_cmt_lp

.lbg_cmt_fin:
    mov     rax, [g_loop_commit_last + r13*8]
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    mov     esi, CTRL_PB_LOOP_COMMIT_OFF
    mov     rdx, [g_loop_commit_first + r13*8]
    call    lp_write_pushbuf
    mfence
    mov     rax, [g_loop_commit_last + r13*8]
    mov     eax, [rax + QMD_REL0_PAYLOAD_OFF]
    lfence

.lbg_chk_qmd:
    mov     dword [rel g_building_b8], 0
    cmp     dword [g_loop_nqmd + r13*4], MAX_LOOP_QMDS
    ja      .lbg_err
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret
.lbg_err:
    mov     dword [rel g_building_b8], 0
    lea     rdi, [rel msg_lp_qmd_err]
    call    sys_write_str
    mov     eax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 4. Public Lifecycle & Runtime Hooks (init / reset / shutdown / forward / spec)
; ============================================================================

; q38_loop_effective_t() -> eax = effective T (1..4) respecting --serve per-request override!
q38_loop_effective_t:
    cmp     dword [rel g_loop_active], 0
    je      .et_1
    mov     eax, [rel g_loop_req_t_override]
    test    eax, eax
    jnz     .et_clamp
    mov     eax, [rel g_loop_t]
.et_clamp:
    cmp     eax, 1
    jl      .et_1
    cmp     eax, [rel g_loop_eff_t]
    jle     .et_ret
    mov     eax, [rel g_loop_eff_t]
.et_ret:
    ret
.et_1:
    mov     eax, 1
    ret

; q38_loop_mix_ns_salt(rdi = base_salt) -> rax = mixed salt (UNCHANGED when g_loop_active == 0!)
q38_loop_mix_ns_salt:
    cmp     dword [rel g_loop_active], 0
    je      .mns_pass
    push    rbx
    mov     rbx, rdi
    call    q38_loop_effective_t                ; eax = eff_t (1..4)
    mov     rdi, [rel g_loop_adapter_hash]
    xor     rdi, rbx
    shl     rax, 56
    xor     rdi, rax
    mov     ecx, [rel g_loop_cd_mode]
    shl     rcx, 48
    xor     rdi, rcx
    mov     ecx, [rel g_loop_omega]
    xor     rdi, rcx
    mov     ecx, [rel g_loop_echolock]
    shl     rcx, 40
    xor     rdi, rcx
    mov     ecx, [rel g_loop_riccati]
    shl     rcx, 41
    xor     rdi, rcx
    mov     ecx, [rel g_loop_chase]
    shl     rcx, 42
    xor     rdi, rcx
    call    lp_splitmix64
    pop     rbx
    ret
.mns_pass:
    mov     rax, rdi
    ret


; lp_has_suffix(rdi = str, rsi = suffix) -> eax = 1 if str ends with suffix else 0
lp_has_suffix:
    push    rbx
    push    rbp
    mov     rbx, rdi
    mov     rbp, rsi
    xor     ecx, ecx
.hs_l1:
    cmp     byte [rbx + rcx], 0
    je      .hs_l2_init
    inc     ecx
    jmp     .hs_l1
.hs_l2_init:
    xor     edx, edx
.hs_l2:
    cmp     byte [rbp + rdx], 0
    je      .hs_cmp
    inc     edx
    jmp     .hs_l2
.hs_cmp:
    cmp     ecx, edx
    jb      .hs_no
    sub     ecx, edx
    lea     rdi, [rbx + rcx]
    xor     ecx, ecx
.hs_lp:
    cmp     ecx, edx
    jae     .hs_yes
    mov     al, [rdi + rcx]
    cmp     al, [rbp + rcx]
    jne     .hs_no
    inc     ecx
    jmp     .hs_lp
.hs_yes:
    mov     eax, 1
    pop     rbp
    pop     rbx
    ret
.hs_no:
    xor     eax, eax
    pop     rbp
    pop     rbx
    ret

; lp_strcmp(rdi = a, rsi = b) -> eax < 0 if a < b, 0 if eq, > 0 if a > b
lp_strcmp:
.sc_lp:
    movzx   eax, byte [rdi]
    movzx   edx, byte [rsi]
    cmp     eax, edx
    jne     .sc_diff
    test    eax, eax
    jz      .sc_eq
    inc     rdi
    inc     rsi
    jmp     .sc_lp
.sc_diff:
    sub     eax, edx
    ret
.sc_eq:
    xor     eax, eax
    ret

; lp_resolve_adapter_path(rdi = input_path) -> rax = resolved_path_ptr (or 0 if empty dir)
; If input_path is a directory, scans via SYS_getdents64 preferring *.dloop then *.safetensors
; (lexicographically first within the highest priority class) and writes "<dir>/<file>" into g_lp_path_buf.
lp_resolve_adapter_path:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 4368                           ; [rsp+0..4095]=dirents, [rsp+4096..4351]=best_name(256B), [rsp+4352]=dir_fd, [rsp+4360]=best_prio
    mov     r12, rdi                            ; orig input_path

    ; Try openat(AT_FDCWD=-100, path, O_RDONLY|O_DIRECTORY=0x10000, 0)
    mov     eax, 257                            ; SYS_openat
    mov     rdi, -100                           ; AT_FDCWD
    mov     rsi, r12
    mov     edx, 0x10000                        ; O_RDONLY | O_DIRECTORY
    xor     r10d, r10d
    syscall
    test    rax, rax
    js      .rap_is_file                        ; not a directory (or open fails -> let mmap report)

    mov     [rsp + 4352], rax                   ; dir_fd
    mov     dword [rsp + 4360], 0               ; best_prio (0=none, 1=.safetensors, 2=.dloop)
    mov     byte [rsp + 4096], 0                ; best_name[0] = 0

.rap_rd_lp:
    mov     eax, 217                            ; SYS_getdents64
    mov     rdi, [rsp + 4352]
    lea     rsi, [rsp + 0]
    mov     edx, 4096
    syscall
    test    rax, rax
    jle     .rap_rd_dn
    mov     r13, rax                            ; nread
    xor     ebx, ebx                            ; off = 0
.rap_ent_lp:
    cmp     rbx, r13
    jae     .rap_rd_lp
    movzx   ebp, word [rsp + rbx + 16]          ; d_reclen
    test    ebp, ebp
    jz      .rap_rd_dn
    movzx   eax, byte [rsp + rbx + 18]          ; d_type
    cmp     al, 4                               ; DT_DIR -> skip subdirectories
    je      .rap_ent_nx
    lea     r14, [rsp + rbx + 19]               ; d_name
    cmp     byte [r14], '.'
    je      .rap_ent_nx                         ; skip hidden / . / ..

    ; Check suffix priority: 2=.dloop, 1=.safetensors
    mov     rdi, r14
    lea     rsi, [rel lp_s_ext_dloop]
    call    lp_has_suffix
    test    eax, eax
    jnz     .rap_p2
    mov     rdi, r14
    lea     rsi, [rel lp_s_ext_st]
    call    lp_has_suffix
    test    eax, eax
    jz      .rap_ent_nx
    mov     r15d, 1
    jmp     .rap_chk_best
.rap_p2:
    mov     r15d, 2
.rap_chk_best:
    cmp     r15d, [rsp + 4360]
    jb      .rap_ent_nx
    ja      .rap_take
    ; Equal priority -> pick lexicographically smaller filename for determinism
    mov     rdi, r14
    lea     rsi, [rsp + 4096]
    call    lp_strcmp
    test    eax, eax
    jge     .rap_ent_nx
.rap_take:
    mov     [rsp + 4360], r15d
    lea     rdi, [rsp + 4096]
    mov     rsi, r14
    xor     ecx, ecx
.rap_cpy_bn:
    cmp     ecx, 255
    jae     .rap_cpy_bn_z
    mov     al, [rsi + rcx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .rap_ent_nx
    inc     ecx
    jmp     .rap_cpy_bn
.rap_cpy_bn_z:
    mov     byte [rdi + 255], 0
.rap_ent_nx:
    add     rbx, rbp
    jmp     .rap_ent_lp

.rap_rd_dn:
    mov     eax, 3                              ; SYS_close
    mov     rdi, [rsp + 4352]
    syscall
    cmp     dword [rsp + 4360], 0
    je      .rap_empty

    ; Assemble "<dir>/<best_name>" into g_lp_path_buf (< 1024 bytes)
    lea     rdi, [rel g_lp_path_buf]
    mov     rsi, r12
    xor     ecx, ecx
.rap_cd:
    mov     al, [rsi + rcx]
    test    al, al
    jz      .rap_cd_dn
    cmp     ecx, 760
    jae     .rap_empty
    mov     [rdi + rcx], al
    inc     ecx
    jmp     .rap_cd
.rap_cd_dn:
    test    ecx, ecx
    jz      .rap_add_fn
    cmp     byte [rdi + rcx - 1], '/'
    je      .rap_add_fn
    mov     byte [rdi + rcx], '/'
    inc     ecx
.rap_add_fn:
    lea     rsi, [rsp + 4096]
    xor     edx, edx
.rap_cf:
    mov     al, [rsi + rdx]
    mov     [rdi + rcx], al
    test    al, al
    jz      .rap_ok_dir
    inc     ecx
    inc     edx
    cmp     ecx, 1023
    jb      .rap_cf
    jmp     .rap_empty
.rap_ok_dir:
    lea     rax, [rel g_lp_path_buf]
    jmp     .rap_ret
.rap_empty:
    xor     eax, eax
    jmp     .rap_ret
.rap_is_file:
    mov     rax, r12
.rap_ret:
    add     rsp, 4368
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_loop_init() -> rax = 0 on success (or no-op if g_loop_path == 0), -1 on error
q38_loop_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     dword [rel g_loop_active], 0
    mov     dword [rel g_loop_eff_t], 1
    mov     dword [rel g_loop_compiled_t], 1
    mov     qword [rel g_loop_total_calls], 0
    mov     qword [rel g_loop_cd_think_steps], 0
    mov     qword [rel g_loop_cd_nonthink_steps], 0
    mov     dword [rel g_loop_last_main_B], 0
    mov     dword [rel g_loop_last_spec_B], 0

    mov     rdi, [rel g_loop_path]
    test    rdi, rdi
    jz      .li_noop

    ; 1. Resolve <path.dloop|dir> and open & mmap via loop_runtime.inc
    call    lp_resolve_adapter_path
    test    rax, rax
    jz      .li_open_err
    mov     rdi, rax
    lea     rsi, [rel g_loop_laf]
    call    loop_adapter_open_mmap
    test    eax, eax
    js      .li_open_err

    ; 2. Compute 64-bit fingerprint hash of adapter header + first 64 KiB payload
    mov     rdi, [rel g_loop_laf + LAF_FILE_SIZE]
    xor     rdi, [rel g_loop_laf + LAF_FLAGS]
    call    lp_splitmix64
    mov     r14, rax
    mov     rsi, [rel g_loop_laf + LAF_DATA_PTR]
    mov     rcx, [rel g_loop_laf + LAF_PAYLOAD_BYTES]
    cmp     rcx, 65536
    jbe     .li_h_len
    mov     rcx, 65536
.li_h_len:
    shr     rcx, 3
    xor     edx, edx
.li_h_lp:
    cmp     rdx, rcx
    jae     .li_h_dn
    mov     rdi, r14
    xor     rdi, [rsi + rdx*8]
    call    lp_splitmix64
    mov     r14, rax
    inc     rdx
    jmp     .li_h_lp
.li_h_dn:
    mov     [rel g_loop_adapter_hash], r14

    ; 3. Parse manifest (all 682 keys!)
    call    lp_parse_manifest
    test    eax, eax
    js      .li_man_err

    ; 3b. Untrained-sidecar zero-norm guard: skip injection (0 extra VRAM) if every
    ;     parsed tensor has zero magnitude (+0.0 / -0.0).
    mov     r12d, [rel g_loop_n_tensors]
    lea     r13, [rel g_loop_tensors]
    xor     ebx, ebx
.li_zn_lp:
    cmp     ebx, r12d
    jge     .li_zn_allzero
    mov     rdi, [r13 + LPT_DATA_PTR]
    mov     rsi, [r13 + LPT_NBYTES]
    mov     edx, [r13 + LPT_DTYPE]
    call    loop_tensor_is_zero
    test    eax, eax
    jz      .li_zn_trained
    add     r13, LPT_SIZE
    inc     ebx
    jmp     .li_zn_lp
.li_zn_allzero:
    cmp     dword [rel g_bench_loop], 0
    jne     .li_zn_bench
    lea     rdi, [rel msg_lp_zero_warn]
    call    sys_write_str
    lea     rdi, [rel g_loop_laf]
    call    loop_adapter_close
    mov     dword [rel g_loop_active], 0
    mov     qword [rel g_loop_weight_bytes], 0
    mov     qword [rel g_loop_state_bytes], 0
    jmp     .li_noop
.li_zn_bench:
    lea     rdi, [rel msg_lp_zero_bench]
    call    sys_write_str
.li_zn_trained:

    ; 4. Clamp requested g_loop_t to [1..4]
    mov     eax, [rel g_loop_t]
    cmp     eax, 1
    jge     .li_t_lo
    mov     eax, 1
.li_t_lo:
    cmp     eax, 4
    jle     .li_t_hi
    mov     eax, 4
.li_t_hi:
    mov     [rel g_loop_t], eax
    mov     [rel g_loop_eff_t], eax

    ; Initialize LoopCtrlCtx & EchoLock defaults
    lea     rdi, [rel g_loop_ctrl_ctx]
    xor     esi, esi
    call    loop_ctrl_init
    lea     rdi, [rel g_loop_echo_cfg]
    call    loop_echolock_default_cfg
    lea     rdi, [rel g_loop_echo_st]
    call    loop_echolock_reset

    ; If CLI T == 1 and not --serve and not --bench-loop: mark active (T=1 control bypass -> 0 extra VRAM!)
    cmp     dword [rel g_loop_eff_t], 1
    jg      .li_alloc_vram
    cmp     dword [rel g_serve_mode], 0
    jne     .li_bump_serve
    cmp     dword [rel g_bench_loop], 0
    jne     .li_bump_serve
    mov     dword [rel g_loop_active], 1
    mov     qword [rel g_loop_weight_bytes], 0
    mov     qword [rel g_loop_state_bytes], 0
    jmp     .li_banner
.li_bump_serve:
    mov     dword [rel g_loop_eff_t], 2

.li_alloc_vram:
    ; 5. Allocate Dual-V100 TP=2 Loop VRAM slabs (weights, extra GDN/KV, scratch, QMD, optional spec)
    xor     r13d, r13d
.li_dev_lp:
    mov     edi, r13d
    call    gpu_set_active
    xor     r14d, r14d                          ; state+QMD byte tally for rank

    ; 5a. QMD BAR1 WC slab (6 MiB)
    mov     rdi, LOOP_QMD_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_qmd_va + r13*8], rax
    cld
    mov     rdi, rax
    xor     eax, eax
    mov     rcx, (LOOP_QMD_SLAB_BYTES / 8)
    rep     stosq
    sfence
    add     r14, LOOP_QMD_SLAB_BYTES

    ; 5b. FP16 adapter weight slab (144 MiB)
    mov     rdi, LOOP_WEIGHT_SLAB_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_w_va + r13*8], rax
    mov     qword [g_loop_w_cursor + r13*8], 0

    ; 5c. Scratch slab (2 MiB, zeroed so L2 barrier epoch/arr_cnt start at 0!)
    mov     rdi, LOOP_SCR_TOTAL_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_scr_va + r13*8], rax
    add     r14, LOOP_SCR_TOTAL_BYTES

    ; Zero scratch slab & initialize [0.0f, 1.0f] constants at LP_SCR_CONST_OFF
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (LOOP_SCR_TOTAL_BYTES / 8)
    rep     stosq
    mov     rdi, [rel g_zero_stage]
    mov     dword [rdi + LP_SCR_CONST_OFF + 0], 0
    mov     dword [rdi + LP_SCR_CONST_OFF + 4], 0x3f800000
    sfence
    mov     rdi, [g_loop_scr_va + r13*8]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, LOOP_SCR_TOTAL_BYTES
    call    gpu_dma_copy

    ; 5d. Extra-pass GDN state slab: (eff_t - 1) * LOOP_ST_PASS_STRIDE
    mov     eax, [rel g_loop_eff_t]
    dec     eax
    imul    rdi, rax, LOOP_ST_PASS_STRIDE
    add     r14, rdi
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_st_va + r13*8], rax

    ; 5e. Extra-pass FA KV cache slab (FP16 or Q8_0_64)
    mov     eax, [rel g_loop_eff_t]
    dec     eax
    cmp     dword [rel g_kv_q8], 0
    jne     .li_kv_q8_alloc
    imul    rdi, rax, LOOP_KV_PASS_STRIDE
    add     r14, rdi
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_kv_va + r13*8], rax
    mov     qword [g_loop_kv_q8_va + r13*8], 0
    jmp     .li_kv_done
.li_kv_q8_alloc:
    shl     rax, 2                              ; (eff_t - 1) * 4 FA layers
    mov     rdi, rax
    imul    rdi, [rel g_kv_q8_layer_bytes]
    add     r14, rdi
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_kv_q8_va + r13*8], rax
    mov     qword [g_loop_kv_va + r13*8], 0
    push    r14
    push    r15
    mov     r14, rax
    mov     eax, [rel g_loop_eff_t]
    dec     eax
    shl     eax, 2
    mov     r15, rax
    imul    r15, [rel g_kv_q8_layer_bytes]
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (0x1000000 / 8)
    rep     stosq
    sfence
.li_zkv_lp:
    test    r15, r15
    jz      .li_zkv_dn
    mov     rdx, r15
    cmp     rdx, 0x1000000
    jbe     .li_zkv_go
    mov     rdx, 0x1000000
.li_zkv_go:
    push    rdx
    mov     rdi, r14
    mov     rsi, [rel g_zero_stage]
    call    gpu_dma_copy
    pop     rdx
    add     r14, rdx
    sub     r15, rdx
    jmp     .li_zkv_lp
.li_zkv_dn:
    pop     r15
    pop     r14
.li_kv_done:

    ; 5f. Optional DFlash2 TreeWY Spec Buffer: (48 + (eff_t - 1) * 12) * LP_SPEC_LAYER_STRIDE
    mov     qword [g_loop_spec_va + r13*8], 0
    cmp     dword [rel df2_enabled], 0
    je      .li_spec_done
    mov     eax, [rel g_loop_eff_t]
    dec     eax
    imul    eax, 12
    add     eax, 48
    imul    rdi, rax, LP_SPEC_LAYER_STRIDE
    add     r14, rdi
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .li_vram_err
    mov     [g_loop_spec_va + r13*8], rax
.li_spec_done:
    mov     [rel g_loop_state_bytes], r14

    ; 6. Upload all TP=2 FP16/FP32 weights for this GPU rank!
    mov     edi, r13d
    call    lp_upload_all_weights
    test    eax, eax
    js      .li_vram_err

    mov     rax, [g_loop_w_cursor + r13*8]
    mov     [rel g_loop_weight_bytes], rax

    inc     r13d
    cmp     r13d, 2
    jl      .li_dev_lp

    ; 7. Compile Looped B<=8 Main + optional DFlash2 TreeWY Spec-Verify & Commit Graphs!
    xor     r13d, r13d
.li_gr_lp:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rax, r13
    xor     rax, 1
    imul    rax, G_STRIDE
    lea     rdi, [rel g_dev]
    add     rdi, rax                            ; peer_dev
    mov     esi, [rel g_loop_eff_t]
    call    lp_build_graphs_for_rank
    test    eax, eax
    js      .li_err
    inc     r13d
    cmp     r13d, 2
    jl      .li_gr_lp

    mov     eax, [rel g_loop_eff_t]
    mov     [rel g_loop_compiled_t], eax
    mov     dword [rel g_loop_active], 1
    call    q38_loop_reset

.li_banner:
    lea     rdi, [rel msg_lp_ok_a]
    call    sys_write_str
    mov     edi, [rel g_loop_t]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_ok_b]
    call    sys_write_str
    mov     edi, [rel g_loop_laf + LAF_T_MAX]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_ok_c]
    call    sys_write_str
    mov     edi, [rel g_loop_n_tensors]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_ok_d]
    call    sys_write_str
    mov     edi, [rel g_loop_laf + LAF_DELTA_RMS_MATCH]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_ok_e]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_loop_weight_bytes]
    divsd   xmm0, [rel lp_d_1m]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_lp_ok_f]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel g_loop_state_bytes]
    divsd   xmm0, [rel lp_d_1m]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_lp_ok_g]
    call    sys_write_str
    mov     eax, [rel g_loop_cd_mode]
    cmp     eax, 1
    je      .li_b_hid
    cmp     eax, 2
    je      .li_b_log
    lea     rdi, [rel msg_lp_cd_off]
    jmp     .li_b_pr
.li_b_hid:
    lea     rdi, [rel msg_lp_cd_hid]
    jmp     .li_b_pr
.li_b_log:
    lea     rdi, [rel msg_lp_cd_log]
.li_b_pr:
    call    sys_write_str
    lea     rdi, [rel msg_lp_ok_end]
    call    sys_write_str

.li_noop:
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.li_open_err:
    lea     rdi, [rel msg_lp_open_err]
    call    sys_write_str
    jmp     .li_err
.li_man_err:
    lea     rdi, [rel msg_lp_man_err]
    call    sys_write_str
    jmp     .li_err
.li_vram_err:
    lea     rdi, [rel msg_lp_vram_err]
    call    sys_write_str
.li_err:
    mov     rax, -1
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_loop_reset() -- zeroes extra-pass GDN states (conv0, conv1, ssm) on both GPUs!
q38_loop_reset:
    cmp     dword [rel g_loop_active], 0
    je      .lr_ret
    cmp     dword [rel g_loop_eff_t], 2
    jl      .lr_ret
    push    rbx
    push    rbp
    push    r12
    push    r13

    ; Zero 16 MiB staging buffer on CPU (g_zero_stage)
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (16 << 20) / 8
    rep     stosq
    sfence

    xor     r12d, r12d                          ; rank = 0, 1
.lr_dev:
    mov     edi, r12d
    call    gpu_set_active
    mov     r13, [g_loop_st_va + r12*8]
    test    r13, r13
    jz      .lr_nxt
    mov     eax, [rel g_loop_eff_t]
    dec     eax
    imul    rbx, rax, LOOP_ST_PASS_STRIDE       ; remaining bytes to zero
.lr_zlp:
    test    rbx, rbx
    jz      .lr_nxt
    mov     rbp, (16 << 20)
    cmp     rbx, rbp
    jae     .lr_chk_ok
    mov     rbp, rbx
.lr_chk_ok:
    mov     rdi, r13
    mov     rsi, [rel g_zero_stage]
    mov     rdx, rbp
    call    gpu_dma_copy
    add     r13, rbp
    sub     rbx, rbp
    jmp     .lr_zlp
.lr_nxt:
    inc     r12d
    cmp     r12d, 2
    jl      .lr_dev

    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.lr_ret:
    ret

; q38_loop_sync_conv_for_spec() -- copies extra-pass conv_st1 -> conv_st0 when g_conv_parity != 0!
q38_loop_sync_conv_for_spec:
    cmp     dword [rel g_loop_active], 0
    je      .lscv_ret
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .lscv_ret
    cmp     dword [rel g_conv_parity], 0
    je      .lscv_ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    lea     ebp, [eax - 1]                      ; extra_passes (1..3)
    xor     r12d, r12d                          ; rank = 0, 1
.lscv_dev:
    mov     edi, r12d
    call    gpu_set_active
    mov     r13, [g_loop_st_va + r12*8]
    test    r13, r13
    jz      .lscv_dnxt
    xor     ebx, ebx
.lscv_plp:
    cmp     ebx, ebp
    jae     .lscv_dnxt
    mov     rax, rbx
    imul    rax, LOOP_ST_PASS_STRIDE
    lea     rdi, [r13 + rax + LOOP_ST_CONV0_OFF]
    lea     rsi, [r13 + rax + LOOP_ST_CONV1_OFF]
    mov     rdx, (12 * ST_CONV_LAYER)
    call    gpu_dma_copy
    inc     ebx
    jmp     .lscv_plp
.lscv_dnxt:
    inc     r12d
    cmp     r12d, 2
    jl      .lscv_dev
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.lscv_ret:
    ret

; q38_loop_shutdown() -- unmaps mmap'd loop adapter cleanly
q38_loop_shutdown:
    cmp     dword [rel g_loop_active], 0
    je      .ls_ret
    lea     rdi, [rel g_loop_laf]
    call    loop_adapter_close
    mov     dword [rel g_loop_active], 0
.ls_ret:
    ret


; q38_loop_ensure_compiled_t() -> eax = 0 or -1
; Ensures compiled looped graphs match q38_loop_effective_t() when --serve requests a different loop_t!
q38_loop_ensure_compiled_t:
    cmp     dword [rel g_loop_active], 0
    je      .ect_ok
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .ect_ok
    cmp     eax, [rel g_loop_compiled_t]
    je      .ect_ok
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     ebp, eax                            ; target_t (2..g_loop_eff_t)
    xor     r13d, r13d
.ect_rk:
    mov     edi, r13d
    call    gpu_set_active
    cld
    mov     rdi, [g_loop_qmd_va + r13*8]
    xor     eax, eax
    mov     rcx, (LOOP_QMD_SLAB_BYTES / 8)
    rep     stosq
    sfence
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    mov     rax, r13
    xor     rax, 1
    imul    rax, G_STRIDE
    lea     rdi, [rel g_dev]
    add     rdi, rax
    mov     esi, ebp
    call    lp_build_graphs_for_rank
    test    eax, eax
    js      .ect_err
    inc     r13d
    cmp     r13d, 2
    jl      .ect_rk
    mov     [rel g_loop_compiled_t], ebp
    mov     dword [rel g_loop_last_main_B], 0
    mov     dword [rel g_loop_last_spec_B], 0
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ect_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ect_ok:
    xor     eax, eax
    ret

; q38_loop_reset_seq_empty() -- resets token-ID <think> & EchoLock state to 0 without scanning future prompt tokens
q38_loop_reset_seq_empty:
    cmp     dword [rel g_loop_active], 0
    je      .lrse_ret
    lea     rdi, [rel g_loop_ctrl_ctx]
    xor     esi, esi
    call    loop_ctrl_reset_seq
    lea     rdi, [rel g_loop_echo_st]
    call    loop_echolock_reset
    mov     dword [rel g_loop_in_think], 0
.lrse_ret:
    ret

; q38_loop_feed_tokens(rdi = tok_ids_u32_ptr, esi = count) -- advances token-ID <think> state across prefix
q38_loop_feed_tokens:
    cmp     dword [rel g_loop_active], 0
    je      .lft_ret
    test    rdi, rdi
    jz      .lft_ret
    test    esi, esi
    jle     .lft_ret
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    xor     ebx, ebx
.lft_lp:
    cmp     ebx, r13d
    jae     .lft_dn
    mov     edi, [r12 + rbx*4]
    call    q38_loop_on_token
    inc     ebx
    jmp     .lft_lp
.lft_dn:
    pop     r13
    pop     r12
    pop     rbx
.lft_ret:
    ret

; q38_loop_clip_prefill_chunk(rdi = chunk_tok_ptr, esi = chunk_len) -> eax = clipped_len
; In looped mode (T >= 2):
;   1. Caps prefill chunk to <= 8 tokens so DFlash2 tap ingestion NEVER loses overwritten rows!
;   2. Tracks <think>/<\/think> causally right at token boundaries (zero premature LoopCD on pre-<think> prompt
;      tokens and zero contamination of <|im_end|> prefix-cache checkpoints!).
q38_loop_clip_prefill_chunk:
    cmp     dword [rel g_loop_active], 0
    je      .cpc_pass
    push    rbx
    push    r12
    mov     r12, rdi                            ; tok_ptr
    mov     ebx, esi                            ; orig_len
    call    q38_loop_effective_t
    cmp     eax, 2
    jl      .cpc_pass_pop
    cmp     ebx, 8
    jbe     .cpc_len_ok
    mov     ebx, 8
.cpc_len_ok:
    test    ebx, ebx
    jle     .cpc_pass_pop
    mov     r8d, [rel gg_tok_think_open]
    test    r8d, r8d
    jg      .cpc_to_ok
    mov     r8d, 248068
.cpc_to_ok:
    mov     r9d, [rel gg_tok_think_close]
    test    r9d, r9d
    jg      .cpc_tc_ok
    mov     r9d, 248069
.cpc_tc_ok:
    ; If tok[0] is <think> or </think>, flip state BEFORE forwarding tok[0] (causal parity with B=1 decode!)
    mov     edi, [r12]
    cmp     edi, r8d
    je      .cpc_flip0
    cmp     edi, r9d
    jne     .cpc_scan
.cpc_flip0:
    push    r8
    push    r9
    call    q38_loop_on_token
    pop     r9
    pop     r8
.cpc_scan:
    ; Truncate chunk immediately BEFORE any subsequent <think> or </think> token at j >= 1!
    mov     ecx, 1
.cpc_slp:
    cmp     ecx, ebx
    jae     .cpc_ret_b
    mov     edx, [r12 + rcx*4]
    cmp     edx, r8d
    je      .cpc_trunc
    cmp     edx, r9d
    je      .cpc_trunc
    inc     ecx
    jmp     .cpc_slp
.cpc_trunc:
    mov     ebx, ecx
.cpc_ret_b:
    mov     eax, ebx
    pop     r12
    pop     rbx
    ret
.cpc_pass_pop:
    mov     eax, ebx
    pop     r12
    pop     rbx
    ret
.cpc_pass:
    mov     eax, esi
    ret

; q38_loop_reset_seq(rdi = prompt_toks_u32_ptr, esi = n_prompt_toks)
; Resets token-ID <think> state and scans prompt tokens (so --prefill-think enters <think>!)
q38_loop_reset_seq:
    cmp     dword [rel g_loop_active], 0
    je      .lrs_ret
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13d, esi
    lea     rdi, [rel g_loop_ctrl_ctx]
    xor     esi, esi                            ; prefilled_think = 0; scan prompt tokens below!
    call    loop_ctrl_reset_seq
    lea     rdi, [rel g_loop_echo_st]
    call    loop_echolock_reset
    mov     dword [rel g_loop_in_think], 0
    test    r12, r12
    jz      .lrs_dn
    xor     ebx, ebx
.lrs_lp:
    cmp     ebx, r13d
    jae     .lrs_dn
    mov     edi, [r12 + rbx*4]
    call    q38_loop_on_token
    inc     ebx
    jmp     .lrs_lp
.lrs_dn:
    pop     r13
    pop     r12
    pop     rbx
.lrs_ret:
    ret

; q38_loop_on_token(edi = tok_id) -- token-ID-only <think>/<\/think> tracker (immune to quoted "</think>"!)
q38_loop_on_token:
    cmp     dword [rel g_loop_active], 0
    je      .lot_ret
    mov     esi, edi                            ; tok_id
    mov     edx, [rel gg_tok_think_open]
    test    edx, edx
    jg      .lot_to_ok
    mov     edx, 248068                         ; Qwen3.8 default <think>
.lot_to_ok:
    mov     ecx, [rel gg_tok_think_close]
    test    ecx, ecx
    jg      .lot_tc_ok
    mov     ecx, 248069                         ; Qwen3.8 default </think>
.lot_tc_ok:
    lea     rdi, [rel g_loop_ctrl_ctx]
    call    loop_ctrl_update_think_tok
    mov     [rel g_loop_in_think], eax
.lot_ret:
    ret

; lp_resolve_cur_omega() -> eax = IEEE-754 f32 bits of active LoopCD omega (0.0f if off or !in_think!)
lp_resolve_cur_omega:
    cmp     dword [rel g_loop_cd_mode], 0
    je      .rco_zero
    call    q38_loop_effective_t
    mov     edi, eax
    mov     esi, [rel g_loop_in_think]
    movss   xmm0, [rel g_loop_omega]
    call    loop_resolve_omega
    movd    eax, xmm0
    test    eax, 0x7fffffff
    jz      .rco_nt
    inc     qword [rel g_loop_cd_think_steps]
    ret
.rco_nt:
    inc     qword [rel g_loop_cd_nonthink_steps]
    ret
.rco_zero:
    xor     eax, eax
    ret

; lp_patch_batch_arr(rdi = patch_arr_base, ecx = npatch, r15d = B, r9d = ceil(B/4), r10d = swiglu_grid)
lp_patch_batch_arr:
    push    rbx
    mov     rbx, rdi
.lp_lp:
    test    ecx, ecx
    jz      .lp_dn
    mov     rdi, [rbx]
    mov     eax, [rbx + 8]
    cmp     eax, PT_GRID_X_B
    je      .lp_xb
    cmp     eax, PT_GRID_Y_B
    je      .lp_yb
    cmp     eax, PT_GRID_X_SWIGLU
    je      .lp_sw
    cmp     eax, PT_GRID_X_CEIL4
    je      .lp_x4
    cmp     eax, PT_FD_Q8_IDP4A
    je      .lp_pfd
    cmp     eax, PT_FD_Q8_RED
    je      .lp_pfdr
    mov     [rdi + 13*4], r9d                   ; PT_GRID_Y_CEIL4
    jmp     .lp_nx
.lp_xb:
    mov     [rdi + 12*4], r15d
    jmp     .lp_nx
.lp_yb:
    mov     [rdi + 13*4], r15d
    jmp     .lp_nx
.lp_sw:
    mov     [rdi + 12*4], r10d
    jmp     .lp_nx
.lp_x4:
    mov     [rdi + 12*4], r9d
    jmp     .lp_nx
.lp_pfd:
    lea     eax, [r15d + 1]
    shr     eax, 1
    cmp     eax, 4
    jbe     .lp_pfd_kc
    mov     eax, 4
.lp_pfd_kc:
    mov     [rdi + 12*4], eax
    mov     edx, 80
    cmp     eax, 1
    je      .lp_pfd_sk
    mov     edx, 60
    cmp     eax, 2
    je      .lp_pfd_sk
    mov     edx, 40
    cmp     eax, 3
    je      .lp_pfd_sk
    mov     edx, 30
.lp_pfd_sk:
    mov     [rdi + 14*4], edx
    mov     [rdi + QSLOT_CBUF_OFF + 0x198], edx
    jmp     .lp_nx
.lp_pfdr:
    mov     [rdi + 13*4], r15d
    mov     edx, 80
    cmp     r15d, 2
    jbe     .lp_pfdr_sk
    mov     edx, 60
    cmp     r15d, 4
    jbe     .lp_pfdr_sk
    mov     edx, 40
    cmp     r15d, 6
    jbe     .lp_pfdr_sk
    mov     edx, 30
.lp_pfdr_sk:
    mov     [rdi + QSLOT_CBUF_OFF + 0x180], edx
.lp_nx:
    add     rbx, 16
    dec     ecx
    jmp     .lp_lp
.lp_dn:
    pop     rbx
    ret

; q38_loop_forward_batch(rdi = tok_ids_u32_ptr, esi = B [1..8], edx = start_pos) -> eax = next_tok_id
; Executes compiled Looped B<=8 Main Graph on Dual-V100 TP=2 with g_call_seq += 2!
q38_loop_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r14, rdi                            ; tok_ids_ptr
    mov     r15d, esi                           ; B (1..8)
    mov     ebp, edx                            ; start_pos
    inc     qword [rel g_loop_total_calls]

    ; Ensure compiled graph depth matches q38_loop_effective_t() (no silent depth mismatch!)
    call    q38_loop_ensure_compiled_t
    test    eax, eax
    js      .lfb_err
    mov     edi, [rel g_sampling_active]
    call    q38_sync_lmh_t20_mode

    ; Vision Layer-0 splice for multimodal looped chunks (0.00 ns when text-only!)
    mov     dword [rel g_vis_chunk_spliced], 0
    cmp     dword [rel g_vis_active], 0
    je      .lfb_no_vis
    mov     edi, ebp
    mov     esi, r15d
    call    vis_chunk_has_imgs
    test    eax, eax
    jz      .lfb_no_vis
    mov     edi, r15d
    mov     esi, ebp
    mov     edx, [rel g_call_seq]
    mov     ecx, [rel g_conv_parity]
    xor     r8d, r8d
    mov     r9,  r14
    call    vis_splice_chunk_both
    test    eax, eax
    js      .lfb_err
    mov     dword [rel g_vis_chunk_spliced], 1
.lfb_no_vis:

    ; Resolve active LoopCD-Hidden omega (0.0f outside <think> or when --loop-cd off!)
    call    lp_resolve_cur_omega
    mov     [rsp + 0], eax                      ; omega_f32_bits

    lea     r9d, [r15d + 3]
    shr     r9d, 2                              ; ceil(B / 4)
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9                             ; swiglu_grid
    mov     [rsp + 4], r9d
    mov     [rsp + 8], r10d

    xor     r13d, r13d
.lfb_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    ; Copy B token IDs to CTRL_TOKS_OFF
    cld
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd

    ; Patch head QMD (k_embed) with B, start_pos, call_seq, conv_parity
    mov     rbx, [g_loop_main_first + r13*8]
    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp
    mov     eax, [rel g_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    mov     eax, [rel g_conv_parity]
    mov     [rbx + QSLOT_CBUF_OFF + 0x18c], eax
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    ; When Vision spliced Layer 0, head QMD is L0 norm (invalidate CBUF0 there too!)
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .lfb_no_vl0inv
    mov     rbx, [g_loop_main_l0_norm + r13*8]
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV
.lfb_no_vl0inv:

    ; Patch dynamic LoopCD-Hidden omega into K4 QMD + invalidate constant cache!
    mov     rbx, [g_loop_cd_qmd + r13*8]
    mov     eax, [rsp + 0]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    ; Patch B-dependent grids if B changed!
    cmp     r15d, [rel g_loop_last_main_B]
    je      .lfb_pt_done
    mov     rax, r13
    shl     rax, 15                             ; rank * 2048 * 16
    lea     rdi, [rel g_loop_main_patch_arr]
    add     rdi, rax
    mov     ecx, [g_loop_main_npatch + r13*4]
    mov     r9d, [rsp + 4]
    mov     r10d, [rsp + 8]
    call    lp_patch_batch_arr
.lfb_pt_done:

    ; Bump monotonic host semaphore in last QMD + WC flush
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rbx, [g_loop_main_last + r13*8]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .lfb_rank

    mov     [rel g_loop_last_main_B], r15d
    ; CRITICAL: looped graph has 160..224 AllReduces (> 128) -> advance g_call_seq by +2!
    add     dword [rel g_call_seq], 2
    xor     dword [rel g_conv_parity], 1
    sfence

    ; Submit Dual-V100 pushbuffers concurrently (CTRL_PB_LOOP_VIS_OFF when Vision spliced!)
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    mov     rax, CTRL_PB_LOOP_MAIN_OFF
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .lfb_pb0_ok
    mov     rax, CTRL_PB_LOOP_VIS_OFF
.lfb_pb0_ok:
    add     rdi, rax
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    mov     rax, CTRL_PB_LOOP_MAIN_OFF
    cmp     dword [rel g_vis_chunk_spliced], 0
    je      .lfb_pb1_ok
    mov     rax, CTRL_PB_LOOP_VIS_OFF
.lfb_pb1_ok:
    add     rdi, rax
    mov     esi, 8
    call    gpu_submit_compute

    ; Wait both GPUs
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lfb_err
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lfb_err

    lfence
    cmp     dword [rel g_sampling_active], 0
    je      .lfb_greedy
    mov     edi, r15d
    lea     esi, [r15d - 1]
    call    q38_sample_target_row
    jmp     .lfb_ret_eax
.lfb_greedy:
    mov     eax, r15d
    dec     eax
    shl     eax, 3
    mov     r8, [rel g_dev + G_CTRL_VA]
    mov     r9, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     r8, CTRL_OUT_OFF
    add     r9, CTRL_OUT_OFF
    movss   xmm0, [r8 + rax]
    movss   xmm1, [r9 + rax]
    mov     edx, [r8 + rax + 4]
    ucomiss xmm1, xmm0
    jbe     .lfb_g0
    mov     edx, [r9 + rax + 4]
.lfb_g0:
    mov     eax, edx
.lfb_ret_eax:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.lfb_err:
    mov     eax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_loop_spec_verify(rdi = tok_ids_ptr, esi = B [1..8], edx = start_pos) -> eax = 0 or -1
; Runs Looped Spec-Verify Graph (non-mutating K10 TreeWY win_node=-1!) -> writes CTRL_OUT_OFF[0..B-1]!
q38_loop_spec_verify:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r14, rdi
    mov     r15d, esi
    mov     ebp, edx
    inc     qword [rel g_loop_total_calls]
    mov     edi, [rel g_sampling_active]
    call    q38_sync_lmh_t20_mode

    call    lp_resolve_cur_omega
    mov     [rsp + 0], eax

    lea     r9d, [r15d + 3]
    shr     r9d, 2
    mov     r10d, r15d
    imul    r10d, FFN_LOCAL
    add     r10d, 511
    shr     r10d, 9
    mov     [rsp + 4], r9d
    mov     [rsp + 8], r10d

    xor     r13d, r13d
.lsv_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax

    cld
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_TOKS_OFF
    mov     rsi, r14
    mov     ecx, r15d
    rep     movsd

    mov     rbx, [g_loop_spec_first + r13*8]
    mov     [rbx + QSLOT_CBUF_OFF + 0x180], r15d
    mov     [rbx + QSLOT_CBUF_OFF + 0x184], ebp
    mov     eax, [rel g_call_seq]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    mov     dword [rbx + QSLOT_CBUF_OFF + 0x18c], 0 ; prev_a=0, conv_parity=0 (conv_st0!)
    mov     dword [rbx + QSLOT_CBUF_OFF + 0x190], 0 ; curr_slot=0!
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    mov     rbx, [g_loop_spec_cd_qmd + r13*8]
    mov     eax, [rsp + 0]
    mov     [rbx + QSLOT_CBUF_OFF + 0x188], eax
    or      dword [rbx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rbx + 33*4], QMD_DW33_CBUF0_INV

    cmp     r15d, [rel g_loop_last_spec_B]
    je      .lsv_pt_done
    mov     rax, r13
    shl     rax, 15
    lea     rdi, [rel g_loop_spec_patch_arr]
    add     rdi, rax
    mov     ecx, [g_loop_spec_npatch + r13*4]
    mov     r9d, [rsp + 4]
    mov     r10d, [rsp + 8]
    call    lp_patch_batch_arr
.lsv_pt_done:

    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rbx, [g_loop_spec_last + r13*8]
    mov     [rbx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rbx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .lsv_rank

    mov     [rel g_loop_last_spec_B], r15d
    add     dword [rel g_call_seq], 2
    sfence

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_SPEC_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_SPEC_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lsv_err
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lsv_err

    lfence
    xor     eax, eax
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.lsv_err:
    mov     eax, -1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_loop_spec_commit(edi = a [1..8]) -> eax = 0 or -1
; Immediately commits winning path 0..a-1 into ALL 60..84 virtual GDN slots via K10 TreeWY + conv4!
q38_loop_spec_commit:
    test    edi, edi
    jle     .lsc_noop
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     ebp, edi                            ; a (1..8)
    lea     r12d, [ebp - 1]                     ; win_node = a - 1

    xor     r13d, r13d
.lsc_rank:
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     rbx, [rel g_dev]
    add     rbx, rax

    ; Set CTRL_DF2_STATE_OFF[+16]=0 (B=0), [+32]=a (prev_a=a) for k_conv4_silu_spec_q38!
    mov     rdi, [rbx + G_CTRL_VA]
    add     rdi, CTRL_DF2_STATE_OFF
    mov     dword [rdi + 16], 0
    mov     [rdi + 32], ebp

    ; Patch N_imm = a and win_node = a - 1 on every K10 QMD in Commit graph!
    mov     ecx, [g_loop_commit_ntwy + r13*4]
    mov     rax, r13
    imul    rax, LP_MAX_COMMIT_TWY
    lea     rsi, [rel g_loop_commit_twy_qmds]
    lea     rsi, [rsi + rax*8]
.lsc_plp:
    test    ecx, ecx
    jz      .lsc_pdn
    mov     rdx, [rsi]
    mov     [rdx + QSLOT_CBUF_OFF + 0x1a8], ebp
    mov     [rdx + QSLOT_CBUF_OFF + 0x1ac], r12d
    or      dword [rdx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rdx + 33*4], QMD_DW33_CBUF0_INV
    add     rsi, 8
    dec     ecx
    jmp     .lsc_plp
.lsc_pdn:
    mov     rdx, [g_loop_commit_first + r13*8]
    mov     dword [rdx + 11*4], QMD_DW11_SYSMEMBAR
    or      dword [rdx + 5*4],  QMD_DW5_INV_CONST
    or      dword [rdx + 33*4], QMD_DW33_CBUF0_INV

    inc     qword [rbx + G_SEM_SEQ]
    mov     rax, [rbx + G_SEM_SEQ]
    mov     rdx, [g_loop_commit_last + r13*8]
    mov     [rdx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rdx + QMD_REL0_PAYLOAD_OFF]
    lfence

    inc     r13d
    cmp     r13d, 2
    jl      .lsc_rank
    sfence

    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_COMMIT_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_COMMIT_OFF
    mov     esi, 8
    call    gpu_submit_compute

    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lsc_err
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .lsc_err

    ; Notice conv_st0 is now authoritative -> keep g_conv_parity = 0!
    mov     dword [rel g_conv_parity], 0
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.lsc_err:
    mov     eax, -1
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.lsc_noop:
    xor     eax, eax
    ret

; q38_loop_print_stats() -- prints summary counters if loop adapter active
q38_loop_print_stats:
    cmp     dword [rel g_loop_active], 0
    je      .lps_ret
    lea     rdi, [rel msg_lp_stat_a]
    call    sys_write_str
    mov     rdi, [rel g_loop_total_calls]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_stat_b]
    call    sys_write_str
    mov     rdi, [rel g_loop_cd_think_steps]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_stat_c]
    call    sys_write_str
    mov     rdi, [rel g_loop_cd_nonthink_steps]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_stat_d]
    call    sys_write_str
    mov     edi, [rel g_loop_in_think]
    call    sys_print_u64
    lea     rdi, [rel msg_lp_nl]
    call    sys_write_str
.lps_ret:
    ret

; ============================================================================
; 5. Gate P5-1 Live Dual-V100 Silicon Suite (--bench-loop: q38_run_bench_loop)
;    Proves ALL 11 SM70 kernels live on Dual-V100 silicon:
;      [1] 10,000-launch 80-SM/160-SM cooperative barrier stress (GPU 0 & 1)
;      [2] Direct 80-SM FP16 (K1_v2/K2_v2/K3_v2, v3.1 & v4.1 + fused LN +
;          ResidualTapBridge) vs Legacy 1-SM FP32 (K1/K2/K3) A/B parity & speed
;      [3] Live K10 TreeWY Linear (win=-1 bit-exact untouched S_0!) & Binary
;          Tree (N=15, win=11) vs Exact FP64 Host GDN Reference
;      [4] Live K11 BallotCompact Mode 1 (B=16 w/ explicit NaN pruning!)
;      [5] Live K4 (LoopCD-Hidden), K5 (CHASE SSM+conv1d), K6 (EchoLock/Riccati)
; ============================================================================

%define BL_VRAM_BYTES       0x1800000           ; 24 MiB/GPU temp bench slab
%define BL_COOP_OFF         0x0000000           ; 16 KiB L2 coop barrier scratch
%define BL_A_OFF            0x0008000           ; [8, 5120] f32
%define BL_S_OFF            0x0030000           ; [8, 5120] f32
%define BL_X_OFF            0x0058000           ; [8, 5120] f32
%define BL_OUT_LEG_OFF      0x0080000           ; [8, 5120] f32
%define BL_OUT_V2_OFF       0x00A8000           ; [8, 5120] f32
%define BL_LN_OUT_OFF       0x00D0000           ; [8, 5120] f16
%define BL_WA_OFF           0x00E8000           ; [5120] f32
%define BL_WS_OFF           0x00F0000           ; [5120] f32
%define BL_GS_OFF           0x00F8000           ; [5120] f32
%define BL_GM_OFF           0x0100000           ; [5120] f32
%define BL_XF16_OFF         0x0108000           ; [8, 5120] f16
%define BL_EA_F32_OFF       0x0130000           ; [128, 10240] f32 (5 MiB)
%define BL_EA_F16_OFF       0x0630000           ; [128, 10240] f16 (2.5 MiB)
%define BL_EB_F32_OFF       0x08B0000           ; [5120, 128]  f32 (2.5 MiB)
%define BL_EB_F16_OFF       0x0B30000           ; [5120, 128]  f16 (1.25 MiB)
%define BL_LA_F32_OFF       0x0C70000           ; [48, 5120]   f32 (960 KiB)
%define BL_LA_F16_OFF       0x0D70000           ; [48, 5120]   f16 (480 KiB)
%define BL_LB_F32_OFF       0x0DF0000           ; [5120, 16]   f32 (320 KiB)
%define BL_LB_F16_OFF       0x0E70000           ; [5120, 16]   f16 (160 KiB)
%define BL_LY0_LEG_OFF      0x0EB0000           ; [8, 5120]    f32
%define BL_LY0_V2_OFF       0x0ED8000           ; [8, 5120]    f32
%define BL_LY1_LEG_OFF      0x0F00000           ; [8, 48]      f32
%define BL_LY1_V2_OFF       0x0F01000           ; [8, 48]      f32
%define BL_LY2_LEG_OFF      0x0F02000           ; [8, 48]      f32
%define BL_LY2_V2_OFF       0x0F03000           ; [8, 48]      f32
%define BL_TWY_SSM_OFF      0x1000000           ; [24, 128, 128] f32 (1.5 MiB)
%define BL_TWY_Q_OFF        0x1200000           ; [16, 1024]   f32 (64 KiB)
%define BL_TWY_K_OFF        0x1210000           ; [16, 1024]   f32 (64 KiB)
%define BL_TWY_V_OFF        0x1220000           ; [16, 3072]   f32 (192 KiB)
%define BL_TWY_Y_OFF        0x1250000           ; [16, 3072]   f32 (192 KiB)
%define BL_TWY_G_OFF        0x1280000           ; [16, 64]     f32 (4 KiB)
%define BL_TWY_B_OFF        0x1281000           ; [16, 64]     f32 (4 KiB)
%define BL_TWY_PAR_OFF      0x1282000           ; [16]         i32
%define BL_BAL_MET_OFF      0x1300000           ; [16, 4]      f32
%define BL_BAL_CNF_OFF      0x1301000           ; [16]         f32
%define BL_BAL_ST_OFF       0x1302000           ; [64]         u32
%define BL_K5_ALPHA_OFF     0x1310000           ; [64]         f32
%define BL_K5_CSRC_OFF      0x1320000           ; 61,440 B
%define BL_K5_CDST_OFF      0x1330000           ; 61,440 B
%define BL_SCALAR_OFF       0x1340000           ; [0.0f, 1.0f] scalar f32

section .rodata
align 8
bl_d_1e6:       dq 1000000.0
bl_d_1e3:       dq 1000.0
bl_d_100:       dq 100.0
bl_d_16:        dq 16.0
bl_d_64:        dq 64.0
bl_d_scale_u:   dq 0.00000000046566128730773926  ; 2^-31
bl_d_eps1e6:    dq 0.000001
bl_d_tol1e3:    dq 0.001
bl_d_tol1e4:    dq 0.0001
bl_d_tol1e5:    dq 0.00001
bl_d_half:      dq 0.5
bl_d_neg1:      dq -1.0
bl_d_zero:      dq 0.0
bl_d_one:       dq 1.0
bl_d_8:         dq 8.0
bl_d_128:       dq 128.0
bl_d_5120:      dq 5120.0
align 16
bl_abs_mask64:  dq 0x7fffffffffffffff, 0x7fffffffffffffff

bl_tree15_par:  dd -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 0
bl_bal_exp_lut: dd 0, 2, 5, 9, 13, 15

msg_bl_hdr:     db "=== Project Diamond-Loop Live Dual-V100 Silicon Suite (--bench-loop) ===", 10, 0
msg_bl_t1_a:    db "[P5-1a] 10,000x 80-SM Cooperative Barrier Stress (GPU 0 & GPU 1 = 160 SMs): ", 0
msg_bl_t1_b:    db " ms | GPU0_epoch=", 0
msg_bl_t1_c:    db " GPU1_epoch=", 0
msg_bl_t1_d:    db " arr_cnt=", 0
msg_bl_pass:    db " -> PASS", 10, 0
msg_bl_fail:    db " -> FAIL!", 10, 0
msg_bl_t2_hdr:  db "[P5-1b] Direct Silicon A/B (D=5120, rank=128): 80-SM FP16 vs Legacy 1-SM FP32", 10, 0
msg_bl_t2_par:  db "  Parity max_abs_err (x1e6): K1_v3.1=", 0
msg_bl_t2_p2:   db " K1_v4.1=", 0
msg_bl_t2_p3:   db " K2_v3.1=", 0
msg_bl_t2_p4:   db " K2_v4.1=", 0
msg_bl_t2_p5:   db " K2_LN=", 0
msg_bl_t2_p6:   db " K2_TapBridge=", 0
msg_bl_t2_p7:   db " K3_3t=", 0
msg_bl_t2_ab1:  db "  Timing B=1 (us/launch): Leg K1=", 0
msg_bl_t2_ab8:  db "  Timing B=8 (us/launch): Leg K1=", 0
msg_bl_t2_k2:   db " K2=", 0
msg_bl_t2_k3:   db " K3=", 0
msg_bl_t2_v2:   db " | 80-SM K1_v2=", 0
msg_bl_t2_tot:  db " | T=2 pass (1K1+16K2+64K3): ", 0
msg_bl_t2_vs:   db " ms -> ", 0
msg_bl_t2_spd:  db " ms (", 0
msg_bl_t2_x:    db "x speedup)", 10, 0
msg_bl_t3_a:    db "[P5-1c] K10 TreeWY Linear (N=8, win=-1 non-mutating): y_err(x1e6)=", 0
msg_bl_t3_s0:   db " S0_diff_bits=", 0
msg_bl_t3_b:    db "[P5-1c] K10 TreeWY BinaryTree (N=15, win=11 commit):  y_err(x1e6)=", 0
msg_bl_t3_sc:   db " S_err(x1e6)=", 0
msg_bl_t4_a:    db "[P5-1d] K11 BallotCompact (B=16, Mode1 + NaN prune): B_act=", 0
msg_bl_t4_b:    db " mask=0x", 0
msg_bl_t5_a:    db "[P5-1e] K4 LoopCD + K5 CHASE + K6 EchoLock/Riccati: K4_err(x1e6)=", 0
msg_bl_t5_b:    db " K5_err(x1e6)=", 0
msg_bl_t5_c:    db " K6_sr(x1e3)=", 0
msg_bl_all_ok:  db "=== ALL 11 SM70 KERNELS VERIFIED LIVE ON DUAL-V100 SILICON: PASS ===", 10, 0
msg_bl_all_bad: db "=== --bench-loop FAILED! ===", 10, 0

section .bss
alignb 64
bl_vram:        resq 2
bl_rng_st:      resq 1
bl_res_f64:     resq 32                         ; timing / parity scratch
bl_host_buf_a:  resb (8 * 5120 * 4)             ; 160 KiB CPU ref buffer A
bl_host_buf_b:  resb (8 * 5120 * 4)             ; 160 KiB CPU ref buffer B
bl_twy_s_ref:   resb (16 * 128 * 128 * 8)       ; 2 MiB FP64 tree state ref (16 nodes * 128x128 f64!)
bl_twy_y_ref:   resb (16 * 128 * 8)             ; 16 KiB FP64 head-0 y ref
bl_twy_s0_save: resb (128 * 128 * 4)            ; 64 KiB head-0 S_0 backup

section .text

; bl_rng_f32() -> xmm0 = deterministic bounded FP32 in [-scale, +scale] (edi = scale_shift, e.g. 3 -> +-0.125)
bl_rng_f32:
    mov     rax, [rel bl_rng_st]
    mov     rcx, 6364136223846793005
    imul    rax, rcx
    mov     rdx, 1442695040888963407
    add     rax, rdx
    mov     [rel bl_rng_st], rax
    sar     rax, 33                             ; signed 31-bit int in [-2^30, 2^30)
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rel bl_d_scale_u]            ; in [-0.5, +0.5)
    cvtsd2ss xmm0, xmm0
    ret

; bl_fill_f32_and_f16(rdi = dst_f32, rsi = dst_f16 [or 0], edx = count, xmm1 = amp_f32)
bl_fill_f32_and_f16:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    movss   [rsp + 0], xmm1
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, edx
.lp:
    test    ebx, ebx
    jz      .dn
    call    bl_rng_f32
    mulss   xmm0, [rsp + 0]
    movss   [r12], xmm0
    add     r12, 4
    test    r13, r13
    jz      .nx
    movd    edi, xmm0
    call    lp_f32_to_f16
    mov     [r13], ax
    add     r13, 2
.nx:
    dec     ebx
    jmp     .lp
.dn:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; bl_max_abs_diff_f32(rdi = a_f32, rsi = b_f32, edx = count) -> xmm0 = max_abs_diff f64, eax = n_nan
bl_max_abs_diff_f32:
    xorpd   xmm0, xmm0
    xor     eax, eax
    movapd  xmm3, [rel bl_abs_mask64]
.lp:
    test    edx, edx
    jz      .dn
    mov     ecx, [rdi]
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    jae     .nan
    mov     ecx, [rsi]
    and     ecx, 0x7fffffff
    cmp     ecx, 0x7f800000
    jae     .nan
    cvtss2sd xmm1, [rdi]
    cvtss2sd xmm2, [rsi]
    subsd   xmm1, xmm2
    andpd   xmm1, xmm3
    maxsd   xmm0, xmm1
    jmp     .nx
.nan:
    inc     eax
.nx:
    add     rdi, 4
    add     rsi, 4
    dec     edx
    jmp     .lp
.dn:
    ret

; bl_print_hex32(edi = val)
bl_print_hex32:
    push    rbx
    sub     rsp, 16
    mov     ebx, edi
    mov     ecx, 7
.lp:
    mov     eax, ebx
    and     eax, 15
    cmp     eax, 10
    jb      .d
    add     al, ('a' - 10)
    jmp     .st
.d:
    add     al, '0'
.st:
    mov     [rsp + rcx], al
    shr     ebx, 4
    dec     ecx
    jns     .lp
    mov     byte [rsp + 8], 0
    mov     rdi, rsp
    call    sys_write_str
    add     rsp, 16
    pop     rbx
    ret

; bl_reset_bench_graph(r13 = rank) -- resets QMD cursor in g_loop_qmd_va[rank] for fresh bench graph!
bl_reset_bench_graph:
    mov     dword [g_loop_nqmd + r13*4], 0
    mov     dword [g_loop_cur_gstart + r13*4], 0
    mov     dword [rel g_building_b8], 9
    ret

; bl_finish_and_run_single(r12 = dev, r13 = rank, edi = iters) -> rax = total_ns (or -1 on timeout)
bl_finish_and_run_single:
    push    rbx
    push    rbp
    push    r14
    mov     ebp, edi                            ; iters
    mov     rax, [g_loop_bench_last + r13*8]
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx

    mov     esi, CTRL_PB_LOOP_BENCH_OFF
    mov     rdx, [g_loop_bench_first + r13*8]
    call    lp_write_pushbuf

    mov     edi, r13d
    call    gpu_set_active
    call    sys_clock_ns
    mov     r14, rax                            ; t0

    xor     ebx, ebx
.lp:
    cmp     ebx, ebp
    jae     .dn
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [g_loop_bench_last + r13*8]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence
    sfence
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_BENCH_OFF
    mov     esi, 8
    call    gpu_submit_compute
    mov     rdi, [r12 + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [r12 + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .err
    inc     ebx
    jmp     .lp
.dn:
    call    sys_clock_ns
    sub     rax, r14
    mov     dword [rel g_building_b8], 0
    pop     r14
    pop     rbp
    pop     rbx
    ret
.err:
    mov     dword [rel g_building_b8], 0
    mov     rax, -1
    pop     r14
    pop     rbp
    pop     rbx
    ret

; bl_emit_k1_v2(r12, r13, r8=vram_base, edi=B, esi=flags)
bl_emit_k1_v2:
    push    r8
    push    rdi
    push    rsi
    EMIT_Q  k_loop_workspace_entry_v2_sm70, 80, 1, 256, 64, LOOP_K1V2_SMEM_BYTES
    pop     rsi
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_OUT_V2_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_A_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r8 + BL_S_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r8 + BL_WA_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r8 + BL_WS_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r8 + BL_EA_F16_OFF]
    mov     [rdx + 0x188], rcx
    lea     rcx, [r8 + BL_EB_F16_OFF]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_GS_OFF]
    mov     [rdx + 0x198], rcx
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1a8], 0
    lea     rcx, [r8 + BL_GM_OFF]
    mov     [rdx + 0x1b0], rcx
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    mov     qword [rdx + 0x1c8], 0
    lea     rcx, [r8 + BL_COOP_OFF]
    mov     [rdx + 0x1d0], rcx
    mov     dword [rdx + 0x1d8], DIM
    mov     dword [rdx + 0x1dc], 128
    mov     [rdx + 0x1e0], edi                  ; B_imm
    mov     dword [rdx + 0x1e4], 1              ; pass_idx = 1
    mov     dword [rdx + 0x1e8], 2              ; total_passes = 2
    mov     dword [rdx + 0x1ec], 4              ; T_max = 4
    mov     eax, [rel lp_f_1e5]
    mov     [rdx + 0x1f0], eax
    mov     [rdx + 0x1f4], esi                  ; flags
    mov     dword [rdx + 0x1f8], 80
    mov     dword [rdx + 0x1fc], 0xff
    ret

; bl_emit_k1_leg(r12, r13, r8=vram_base, edi=B, esi=flags)
bl_emit_k1_leg:
    push    r8
    push    rdi
    push    rsi
    mov     edx, edi
    push    qword 0xA400
    lea     rsi, [rel k_loop_workspace_entry_sm70]
    mov     ecx, 1
    mov     r8d, 512
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    pop     rsi
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_OUT_LEG_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_A_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r8 + BL_S_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r8 + BL_WA_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r8 + BL_WS_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r8 + BL_EA_F32_OFF]
    mov     [rdx + 0x188], rcx
    lea     rcx, [r8 + BL_EB_F32_OFF]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_GS_OFF]
    mov     [rdx + 0x198], rcx
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1a8], 0
    lea     rcx, [r8 + BL_GM_OFF]
    mov     [rdx + 0x1b0], rcx
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    mov     qword [rdx + 0x1c8], 0
    mov     dword [rdx + 0x1d0], DIM
    mov     dword [rdx + 0x1d4], 128
    mov     [rdx + 0x1d8], edi
    mov     dword [rdx + 0x1dc], 1
    mov     dword [rdx + 0x1e0], 2
    mov     dword [rdx + 0x1e4], 4
    mov     eax, [rel lp_f_1e5]
    mov     [rdx + 0x1e8], eax
    mov     [rdx + 0x1ec], esi
    ret

; bl_emit_k2_v2(r12, r13, r8=vram_base, edi=B, esi=flags, ecx=rank)
bl_emit_k2_v2:
    push    r8
    push    rdi
    push    rsi
    push    rcx
    EMIT_Q  k_loop_layer_mixer_v2_sm70, 80, 1, 256, 64, LOOP_K2V2_SMEM_BYTES
    pop     r9                                  ; rank
    pop     rsi
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_OUT_V2_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_X_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r8 + BL_S_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r8 + BL_WA_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r8 + BL_EA_F16_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r8 + BL_EB_F16_OFF]
    mov     [rdx + 0x188], rcx
    test    esi, 1
    jnz     .k2_scal
    lea     rcx, [r8 + BL_GS_OFF]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_GM_OFF]
    mov     [rdx + 0x1a8], rcx
    jmp     .k2_gok
.k2_scal:
    lea     rcx, [r8 + BL_SCALAR_OFF + 0]       ; kappa = 0.0f (TapBridge!)
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_SCALAR_OFF + 4]       ; gamma = 1.0f (TapBridge!)
    mov     [rdx + 0x1a8], rcx
.k2_gok:
    mov     qword [rdx + 0x198], 0
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    lea     rcx, [r8 + BL_COOP_OFF]
    mov     [rdx + 0x1c8], rcx
    mov     dword [rdx + 0x1d0], DIM
    mov     [rdx + 0x1d4], r9d                  ; rank (128 or 64)
    mov     [rdx + 0x1d8], edi                  ; B_imm
    mov     dword [rdx + 0x1dc], 1
    mov     dword [rdx + 0x1e0], 2
    mov     dword [rdx + 0x1e4], 4
    mov     eax, [rel lp_f_1e5]
    mov     [rdx + 0x1e8], eax
    mov     [rdx + 0x1ec], esi
    mov     dword [rdx + 0x1f0], 80
    mov     dword [rdx + 0x1f4], 0xff
    lea     rcx, [r8 + BL_LN_OUT_OFF]
    mov     [rdx + 0x1f8], rcx
    lea     rcx, [r8 + BL_WS_OFF]
    mov     [rdx + 0x200], rcx
    mov     dword [rdx + 0x208], 0
    mov     dword [rdx + 0x20c], 0
    ret

; bl_emit_k2_leg(r12, r13, r8=vram_base, edi=B, esi=flags, ecx=rank)
bl_emit_k2_leg:
    push    r8
    push    rdi
    push    rsi
    push    rcx
    mov     edx, edi
    push    qword 0x5400
    lea     rsi, [rel k_loop_layer_mixer_sm70]
    mov     ecx, 1
    mov     r8d, 512
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    pop     r9
    pop     rsi
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_OUT_LEG_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_X_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r8 + BL_S_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r8 + BL_WA_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r8 + BL_EA_F32_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r8 + BL_EB_F32_OFF]
    mov     [rdx + 0x188], rcx
    test    esi, 1
    jnz     .k2l_scal
    lea     rcx, [r8 + BL_GS_OFF]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_GM_OFF]
    mov     [rdx + 0x1a8], rcx
    jmp     .k2l_gok
.k2l_scal:
    lea     rcx, [r8 + BL_SCALAR_OFF + 0]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r8 + BL_SCALAR_OFF + 4]
    mov     [rdx + 0x1a8], rcx
.k2l_gok:
    mov     qword [rdx + 0x198], 0
    mov     qword [rdx + 0x1a0], 0
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     qword [rdx + 0x1c0], 0
    mov     dword [rdx + 0x1c8], DIM
    mov     [rdx + 0x1cc], r9d
    mov     [rdx + 0x1d0], edi
    mov     dword [rdx + 0x1d4], 1
    mov     dword [rdx + 0x1d8], 2
    mov     dword [rdx + 0x1dc], 4
    mov     eax, [rel lp_f_1e5]
    mov     [rdx + 0x1e0], eax
    mov     [rdx + 0x1e4], esi
    ret

; bl_emit_k3_v2(r12, r13, r8=vram_base, edi=B) -- 3-target GDN QKV+a+b FP16!
bl_emit_k3_v2:
    push    r8
    push    rdi
    EMIT_Q  k_loop_lora_shared_a_add_v2_sm70, 80, 1, 256, 64, LOOP_K3V2_SMEM_BYTES
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_XF16_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_LA_F16_OFF]
    mov     [rdx + 0x168], rcx
    mov     qword [rdx + 0x170], 0
    lea     rcx, [r8 + BL_COOP_OFF]
    mov     [rdx + 0x178], rcx
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], DIM
    mov     dword [rdx + 0x188], 3
    mov     [rdx + 0x18c], edi
    mov     dword [rdx + 0x190], 1
    mov     dword [rdx + 0x194], 2
    mov     dword [rdx + 0x198], 3
    mov     dword [rdx + 0x19c], 0x40000000     ; scale = 2.0f
    mov     dword [rdx + 0x1a0], 1              ; x=FP16, y=FP32
    mov     dword [rdx + 0x1a4], 80
    mov     dword [rdx + 0x1a8], 0xff
    mov     dword [rdx + 0x1ac], 0
    lea     rcx, [r8 + BL_LY0_V2_OFF]
    mov     [rdx + 0x1b0], rcx
    lea     rcx, [r8 + BL_LB_F16_OFF]
    mov     [rdx + 0x1b8], rcx
    mov     qword [rdx + 0x1c0], 0
    mov     qword [rdx + 0x1c8], 0
    mov     dword [rdx + 0x1d0], 5120
    mov     dword [rdx + 0x1d4], 5120
    lea     rcx, [r8 + BL_LY1_V2_OFF]
    mov     [rdx + 0x1d8], rcx
    lea     rcx, [r8 + BL_LB_F16_OFF]
    mov     [rdx + 0x1e0], rcx
    mov     qword [rdx + 0x1e8], 0
    mov     qword [rdx + 0x1f0], 0
    mov     dword [rdx + 0x1f8], 24
    mov     dword [rdx + 0x1fc], 48
    lea     rcx, [r8 + BL_LY2_V2_OFF]
    mov     [rdx + 0x200], rcx
    lea     rcx, [r8 + BL_LB_F16_OFF]
    mov     [rdx + 0x208], rcx
    mov     qword [rdx + 0x210], 0
    mov     qword [rdx + 0x218], 0
    mov     dword [rdx + 0x220], 24
    mov     dword [rdx + 0x224], 48
    ret

; bl_emit_k3_leg(r12, r13, r8=vram_base, edi=B)
bl_emit_k3_leg:
    push    r8
    push    rdi
    mov     edx, edi
    push    qword 0x1200
    lea     rsi, [rel k_loop_lora_shared_a_add_sm70]
    mov     ecx, 1
    mov     r8d, 512
    mov     r9d, 64
    call    emit_qmd
    add     rsp, 8
    pop     rdi
    pop     r8
    lea     rcx, [r8 + BL_XF16_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r8 + BL_LA_F32_OFF]
    mov     [rdx + 0x168], rcx
    mov     qword [rdx + 0x170], 0
    mov     dword [rdx + 0x178], DIM
    mov     dword [rdx + 0x17c], DIM
    mov     dword [rdx + 0x180], 3
    mov     [rdx + 0x184], edi
    mov     dword [rdx + 0x188], 1
    mov     dword [rdx + 0x18c], 2
    mov     dword [rdx + 0x190], 3
    mov     dword [rdx + 0x194], 0x40000000
    mov     dword [rdx + 0x198], 1
    mov     dword [rdx + 0x19c], 0
    lea     rcx, [r8 + BL_LY0_LEG_OFF]
    mov     [rdx + 0x1a0], rcx
    lea     rcx, [r8 + BL_LB_F32_OFF]
    mov     [rdx + 0x1a8], rcx
    mov     qword [rdx + 0x1b0], 0
    mov     qword [rdx + 0x1b8], 0
    mov     dword [rdx + 0x1c0], 5120
    mov     dword [rdx + 0x1c4], 5120
    lea     rcx, [r8 + BL_LY1_LEG_OFF]
    mov     [rdx + 0x1c8], rcx
    lea     rcx, [r8 + BL_LB_F32_OFF]
    mov     [rdx + 0x1d0], rcx
    mov     qword [rdx + 0x1d8], 0
    mov     qword [rdx + 0x1e0], 0
    mov     dword [rdx + 0x1e8], 24
    mov     dword [rdx + 0x1ec], 48
    lea     rcx, [r8 + BL_LY2_LEG_OFF]
    mov     [rdx + 0x1f0], rcx
    lea     rcx, [r8 + BL_LB_F32_OFF]
    mov     [rdx + 0x1f8], rcx
    mov     qword [rdx + 0x200], 0
    mov     qword [rdx + 0x208], 0
    mov     dword [rdx + 0x210], 24
    mov     dword [rdx + 0x214], 48
    ret

; bl_exp2_f64(xmm0 = x_f64) -> xmm0 = 2^x (exact x87 f2xm1+fscale!)
bl_exp2_f64:
    sub     rsp, 16
    movsd   [rsp], xmm0
    fld     qword [rsp]
    fld     st0
    frndint
    fsub    st1, st0
    fxch    st1
    f2xm1
    fld1
    faddp   st1, st0
    fscale
    fstp    st1
    fstp    qword [rsp]
    movsd   xmm0, [rsp]
    add     rsp, 16
    ret

; bl_twy_host_ref(edi = N, rsi = parent_i32_ptr [or 0 for linear], rdx = stage_base)
; Computes EXACT FP64 GDN head-0 tree recurrence into bl_twy_s_ref[0..N-1][128][128] & bl_twy_y_ref[0..N-1][128]!
; Stage base layout (matching BL_TWY_* relative to BL_TWY_Q_OFF):
;   +0x00000: Q[16, 1024] f32, +0x10000: K[16, 1024] f32, +0x20000: V[16, 3072] f32,
;   +0x80000: g_log2[16, 64] f32, +0x81000: beta[16, 64] f32
;   Initial S_0 is in bl_twy_s0_save[128][128] f32!
bl_twy_host_ref:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    mov     [rsp + 0], edi                      ; N
    mov     [rsp + 8], rsi                      ; parent_ptr (or 0)
    mov     [rsp + 16], rdx                     ; stage_base

    xor     r12d, r12d                          ; i = 0..N-1
.tr_node:
    cmp     r12d, [rsp + 0]
    jae     .tr_done
    ; Determine parent p (i-1 if parent_ptr==0 else parent_ptr[i])
    mov     rax, [rsp + 8]
    test    rax, rax
    jnz     .tr_has_par
    lea     ebx, [r12d - 1]
    jmp     .tr_par_ok
.tr_has_par:
    mov     ebx, [rax + r12*4]
.tr_par_ok:
    ; Compute g_lin = 2^(g_log2[i, 0]) in xmm6 and beta = beta[i, 0] in xmm7
    mov     r14, [rsp + 16]
    mov     eax, r12d
    shl     eax, 6                              ; i * 64
    cvtss2sd xmm0, [r14 + 0x80000 + rax*4]      ; g_log2[i, vh=0]
    call    bl_exp2_f64
    movsd   [rsp + 24], xmm0                    ; g_lin
    mov     eax, r12d
    shl     eax, 6
    cvtss2sd xmm0, [r14 + 0x81000 + rax*4]
    movsd   [rsp + 32], xmm0                    ; beta

    ; dst S[i] ptr in r13 = bl_twy_s_ref + i * (128*128*8)
    mov     rax, r12
    shl     rax, 17                             ; * 131072
    lea     r13, [rel bl_twy_s_ref]
    add     r13, rax

    ; For vc = 0..127:
    ;   S_dec[k] = g_lin * S_par[vc, k]
    ;   v_hat = sum_k S_dec[k] * k_i[k]
    ;   delta = beta * (v_i[vc] - v_hat)
    ;   S_new[vc, k] = S_dec[k] + delta * k_i[k]
    ;   y_i[vc] = sum_k S_new[vc, k] * q_i[k]
    xor     ebp, ebp                            ; vc = 0..127
.tr_vc:
    cmp     ebp, 128
    jae     .tr_node_nx
    ; Row ptr into dst S[i, vc, 0]
    mov     rax, rbp
    shl     rax, 10                             ; vc * 128 * 8
    lea     rdi, [r13 + rax]                    ; dst_row (128 f64)
    ; Source row ptr (either bl_twy_s0_save[vc] f32 if p < 0, or bl_twy_s_ref[p, vc] f64!)
    mov     eax, r12d
    shl     eax, 10                             ; i * 1024
    lea     r10, [r14 + 0x10000 + rax*4]        ; k_i[0..127] f32
    lea     r11, [r14 + 0x00000 + rax*4]        ; q_i[0..127] f32
    movsd   xmm4, [rsp + 24]                    ; g_lin

    ; Pass 1: S_dec[k] = g_lin * S_par[k] & accumulate v_hat (xmm5)
    xorpd   xmm5, xmm5
    test    ebx, ebx
    js      .tr_from_s0
    mov     rax, rbx
    shl     rax, 17
    lea     rsi, [rel bl_twy_s_ref]
    add     rsi, rax
    mov     rax, rbp
    shl     rax, 10
    add     rsi, rax                            ; src_row f64
    xor     ecx, ecx
.tr_p1_f64:
    movsd   xmm0, [rsi + rcx*8]
    mulsd   xmm0, xmm4
    movsd   [rdi + rcx*8], xmm0
    cvtss2sd xmm1, [r10 + rcx*4]
    mulsd   xmm0, xmm1
    addsd   xmm5, xmm0
    inc     ecx
    cmp     ecx, 128
    jl      .tr_p1_f64
    jmp     .tr_p2
.tr_from_s0:
    mov     rax, rbp
    shl     rax, 9                              ; vc * 128 * 4
    lea     rsi, [rel bl_twy_s0_save]
    add     rsi, rax                            ; src_row f32
    xor     ecx, ecx
.tr_p1_f32:
    cvtss2sd xmm0, [rsi + rcx*4]
    mulsd   xmm0, xmm4
    movsd   [rdi + rcx*8], xmm0
    cvtss2sd xmm1, [r10 + rcx*4]
    mulsd   xmm0, xmm1
    addsd   xmm5, xmm0
    inc     ecx
    cmp     ecx, 128
    jl      .tr_p1_f32

.tr_p2:
    ; delta (xmm6) = beta * (v_i[vc] - v_hat)
    imul    eax, r12d, 3072
    add     eax, ebp
    cvtss2sd xmm6, [r14 + 0x20000 + rax*4]      ; v_i[vc]
    subsd   xmm6, xmm5
    mulsd   xmm6, [rsp + 32]                    ; * beta

    ; Pass 2: S_new[k] = S_dec[k] + delta * k_i[k]; y += S_new[k] * q_i[k]
    xorpd   xmm7, xmm7
    xor     ecx, ecx
.tr_p2_lp:
    cvtss2sd xmm1, [r10 + rcx*4]                ; k_i[k]
    mulsd   xmm1, xmm6
    addsd   xmm1, [rdi + rcx*8]
    movsd   [rdi + rcx*8], xmm1
    cvtss2sd xmm2, [r11 + rcx*4]                ; q_i[k]
    mulsd   xmm1, xmm2
    addsd   xmm7, xmm1
    inc     ecx
    cmp     ecx, 128
    jl      .tr_p2_lp

    ; Store bl_twy_y_ref[i, vc] = xmm7
    mov     rax, r12
    shl     rax, 7
    add     rax, rbp
    lea     rcx, [rel bl_twy_y_ref]
    movsd   [rcx + rax*8], xmm7

    inc     ebp
    jmp     .tr_vc
.tr_node_nx:
    inc     r12d
    jmp     .tr_node
.tr_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; q38_run_bench_loop() -> rax = 0 if ALL 11 SM70 silicon tests PASS, -1 on ANY failure!
q38_run_bench_loop:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 88
    ; [rsp +  0] = fail_flag (u32)
    ; [rsp +  8] = epoch0 (u32), [rsp + 12] = epoch1 (u32), [rsp + 16] = arr0 (u32)
    ; [rsp + 24] = t_k1_leg, [rsp + 32] = t_k2_leg, [rsp + 40] = t_k3_leg
    ; [rsp + 48] = t_k1_v2,  [rsp + 56] = t_k2_v2,  [rsp + 64] = t_k3_v2
    ; [rsp + 72] = cur_B (1 or 8)
    mov     dword [rsp + 0], 0
    mov     rax, 0x123456789abcdef1
    mov     [rel bl_rng_st], rax

    lea     rdi, [rel msg_bl_hdr]
    call    sys_write_str

    ; 0. Allocate temp 24 MiB bench VRAM + ensure QMD BAR1 slab exists on BOTH GPUs!
    xor     r13d, r13d
.bl_alloc:
    mov     edi, r13d
    call    gpu_set_active
    cmp     qword [g_loop_qmd_va + r13*8], 0
    jne     .bl_has_qmd
    mov     rdi, LOOP_QMD_SLAB_BYTES
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .bl_fatal
    mov     [g_loop_qmd_va + r13*8], rax
.bl_has_qmd:
    mov     rdi, BL_VRAM_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .bl_fatal
    mov     [bl_vram + r13*8], rax
    ; Zero coop scratch + scalar constants [0.0f, 1.0f]
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (0x10000 / 8)
    rep     stosq
    sfence
    mov     rdi, [bl_vram + r13*8]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 0x10000
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    mov     dword [rdi + 0], 0
    mov     dword [rdi + 4], 0x3f800000
    sfence
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_SCALAR_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 16
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_alloc

    ; Populate deterministic FP32 + FP16 twin weights & inputs on GPU 0 and GPU 1!
    ; Vectors: A, S, X ([8,5120] f32), XF16 ([8,5120] f16), WA, WS, GS, GM ([5120] f32)
    mov     rdi, [rel g_zero_stage]
    xor     esi, esi
    mov     edx, (8 * 5120)
    mov     eax, 0x3f000000                     ; amp = 0.5f
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_a:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_A_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (8 * 5120 * 4)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_a

    mov     rdi, [rel g_zero_stage]
    xor     esi, esi
    mov     edx, (8 * 5120)
    mov     eax, 0x3f000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_s:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_S_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (8 * 5120 * 4)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_s

    ; X [8,5120] f32 + XF16 [8,5120] f16
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (8 * 5120)
    mov     eax, 0x3f000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_x:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_X_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (8 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_XF16_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x40000
    mov     rdx, (8 * 5120 * 2)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_x

    ; WA, WS, GS, GM (4 x 5120 f32 -> offset 0, 20480, 40960, 61440)
    mov     rdi, [rel g_zero_stage]
    xor     esi, esi
    mov     edx, (4 * 5120)
    mov     eax, 0x3e800000                     ; amp = 0.25f
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    ; Bias WA, WS near +1.0 so RMSNorm weights are realistic
    mov     rdi, [rel g_zero_stage]
    mov     ecx, (2 * 5120)
    mov     eax, 0x3f800000
    movd    xmm2, eax
.bl_wbias:
    movss   xmm0, [rdi]
    addss   xmm0, xmm2
    movss   [rdi], xmm0
    add     rdi, 4
    dec     ecx
    jnz     .bl_wbias
    sfence
    xor     r13d, r13d
.bl_up_w:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_WA_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_WS_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, (5120 * 4)
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_GS_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, (2 * 5120 * 4)
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_GM_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, (3 * 5120 * 4)
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_w

    ; Matrices: EA [128, 10240] (5 MiB f32 + 2.5 MiB f16), EB [5120, 128] (2.5 MiB f32 + 1.25 MiB f16)
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x500000]
    mov     edx, (128 * 10240)
    mov     eax, 0x3d000000                     ; amp = 0.03125f
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_ea:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_EA_F32_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (128 * 10240 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_EA_F16_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x500000
    mov     rdx, (128 * 10240 * 2)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_ea

    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x280000]
    mov     edx, (5120 * 128)
    mov     eax, 0x3d000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_eb:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_EB_F32_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (5120 * 128 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_EB_F16_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x280000
    mov     rdx, (5120 * 128 * 2)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_eb

    ; LoRA LA [48, 5120] + LB [5120, 16]
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x100000]
    mov     edx, (48 * 5120)
    mov     eax, 0x3d000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_la:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_LA_F32_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (48 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_LA_F16_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x100000
    mov     rdx, (48 * 5120 * 2)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_la

    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x80000]
    mov     edx, (5120 * 16)
    mov     eax, 0x3d000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    sfence
    xor     r13d, r13d
.bl_up_lb:
    mov     edi, r13d
    call    gpu_set_active
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_LB_F32_OFF
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (5120 * 16 * 4)
    call    gpu_dma_copy
    mov     rdi, [bl_vram + r13*8]
    add     rdi, BL_LB_F16_OFF
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x80000
    mov     rdx, (5120 * 16 * 2)
    call    gpu_dma_copy
    inc     r13d
    cmp     r13d, 2
    jl      .bl_up_lb

    ; ========================================================================
    ; [P5-1a] 10,000 Consecutive 80-SM Cooperative Launches on BOTH GPUs (160 SMs!)
    ;   100-QMD chain (33 K1_v2 + 33 K2_v2(LN) + 34 K3_v2) x 100 rounds = 10,000/GPU!
    ; ========================================================================
    xor     r13d, r13d
.bl_t1_bld:
    mov     edi, r13d
    call    gpu_set_active
    mov     rax, r13
    imul    rax, G_STRIDE
    lea     r12, [rel g_dev]
    add     r12, rax
    call    bl_reset_bench_graph
    mov     r14, [bl_vram + r13*8]
    xor     ebx, ebx
.bl_t1_100:
    cmp     ebx, 33
    jb      .bl_t1_k1
    cmp     ebx, 66
    jb      .bl_t1_k2
    mov     r8, r14
    mov     edi, 1
    call    bl_emit_k3_v2
    jmp     .bl_t1_nx
.bl_t1_k1:
    mov     r8, r14
    mov     edi, 1
    xor     esi, esi
    call    bl_emit_k1_v2
    jmp     .bl_t1_nx
.bl_t1_k2:
    mov     r8, r14
    mov     edi, 1
    mov     esi, 16                             ; fused LN!
    mov     ecx, 128
    call    bl_emit_k2_v2
.bl_t1_nx:
    inc     ebx
    cmp     ebx, 100
    jl      .bl_t1_100

    ; Wire REL0 + pushbuf
    mov     rax, [g_loop_bench_last + r13*8]
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rcx, [r12 + G_CTRL_VA]
    add     rcx, CTRL_SEM_OFF
    or      dword [rax + 4*4], QMD_DW4_REL0_EN
    mov     [rax + QMD_REL0_ADDR_LO_OFF], ecx
    shr     rcx, 32
    and     ecx, 0xff
%ifdef PROFILE_QMD
    or      ecx, QMD_REL0_STRUCT_4W
%else
    or      ecx, QMD_REL0_STRUCT_1W
%endif
    mov     [rax + QMD_REL0_ADDR_HI_OFF], ecx
    mov     esi, CTRL_PB_LOOP_BENCH_OFF
    mov     rdx, [g_loop_bench_first + r13*8]
    call    lp_write_pushbuf
    inc     r13d
    cmp     r13d, 2
    jl      .bl_t1_bld
    mov     dword [rel g_building_b8], 0

    ; Launch 100 rounds concurrently on GPU 0 & GPU 1 -> 10,000 launches/GPU!
    call    sys_clock_ns
    mov     r14, rax
    xor     ebx, ebx
.bl_t1_run:
    cmp     ebx, 100
    jae     .bl_t1_dn
    ; Bump both semaphores
    lea     r12, [rel g_dev]
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [rel g_loop_bench_last + 0]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence
    lea     r12, [rel g_dev + G_STRIDE]
    inc     qword [r12 + G_SEM_SEQ]
    mov     rax, [r12 + G_SEM_SEQ]
    mov     rcx, [rel g_loop_bench_last + 8]
    mov     [rcx + QMD_REL0_PAYLOAD_OFF], eax
    mfence
    mov     eax, [rcx + QMD_REL0_PAYLOAD_OFF]
    lfence
    sfence
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_BENCH_OFF
    mov     esi, 8
    call    gpu_submit_compute
    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_PB_LOOP_BENCH_OFF
    mov     esi, 8
    call    gpu_submit_compute
    mov     rdi, [rel g_dev + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .bl_fatal
    mov     rdi, [rel g_dev + G_STRIDE + G_CTRL_VA]
    add     rdi, CTRL_SEM_OFF
    mov     rsi, [rel g_dev + G_STRIDE + G_SEM_SEQ]
    call    gpu_wait_u64
    test    rax, rax
    js      .bl_fatal
    inc     ebx
    jmp     .bl_t1_run
.bl_t1_dn:
    call    sys_clock_ns
    sub     rax, r14
    mov     [rel bl_res_f64 + 0], rax

    ; Read back coop_scratch[0..15] from GPU 0 & GPU 1
    xor     edi, edi
    call    gpu_set_active
    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rel bl_vram + 0]
    mov     rdx, 64
    call    gpu_dma_copy
    mov     rax, [rel g_zero_stage]
    mov     ecx, [rax + 0]
    mov     [rsp + 16], ecx                     ; arr_cnt GPU0
    mov     ecx, [rax + 4]
    mov     [rsp + 8], ecx                      ; epoch GPU0

    mov     edi, 1
    call    gpu_set_active
    mov     rdi, [rel g_zero_stage]
    mov     rsi, [rel bl_vram + 8]
    mov     rdx, 64
    call    gpu_dma_copy
    mov     rax, [rel g_zero_stage]
    mov     ecx, [rax + 4]
    mov     [rsp + 12], ecx                     ; epoch GPU1

    lea     rdi, [rel msg_bl_t1_a]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rel bl_res_f64 + 0]
    divsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t1_b]
    call    sys_write_str
    mov     edi, [rsp + 8]
    call    sys_print_u64
    lea     rdi, [rel msg_bl_t1_c]
    call    sys_write_str
    mov     edi, [rsp + 12]
    call    sys_print_u64
    lea     rdi, [rel msg_bl_t1_d]
    call    sys_write_str
    mov     edi, [rsp + 16]
    call    sys_print_u64
    mov     eax, [rsp + 8]
    test    eax, eax
    jz      .bl_t1_bad
    cmp     eax, [rsp + 12]
    jne     .bl_t1_bad
    cmp     dword [rsp + 16], 0
    jne     .bl_t1_bad
    lea     rdi, [rel msg_bl_pass]
    call    sys_write_str
    jmp     .bl_t2
.bl_t1_bad:
    mov     dword [rsp + 0], 1
    lea     rdi, [rel msg_bl_fail]
    call    sys_write_str

    ; ========================================================================
    ; [P5-1b] Direct Silicon A/B: Parity (v3.1, v4.1, fused LN, TapBridge, K3)
    ;         + Timing at B=1 and B=8 on GPU 0!
    ; ========================================================================
.bl_t2:
    lea     rdi, [rel msg_bl_t2_hdr]
    call    sys_write_str
    xor     r13d, r13d
    lea     r12, [rel g_dev]
    mov     r14, [rel bl_vram + 0]
    xor     edi, edi
    call    gpu_set_active

    ; Helper macro pattern: run Legacy + V2 at B=4, D2H both, compute max_abs_diff!
    ; 2a. K1 v3.1 (flags=0)
    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    xor     esi, esi
    call    bl_emit_k1_leg
    mov     r8, r14
    mov     edi, 4
    xor     esi, esi
    call    bl_emit_k1_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_OUT_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 8], xmm0
    test    eax, eax
    jnz     .bl_p2_f1
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_k1v4
.bl_p2_f1:
    mov     dword [rsp + 0], 1

    ; 2b. K1 v4.1 Open-Channel (flags=4, delta_rms_match=1!)
.bl_p2_k1v4:
    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    mov     esi, 4
    call    bl_emit_k1_leg
    mov     r8, r14
    mov     edi, 4
    mov     esi, 4
    call    bl_emit_k1_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_OUT_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 16], xmm0
    test    eax, eax
    jnz     .bl_p2_f2
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_k2v3
.bl_p2_f2:
    mov     dword [rsp + 0], 1

    ; 2c. K2 v3.1 (flags=0 vs flags=16 fused LN!)
.bl_p2_k2v3:
    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    xor     esi, esi
    mov     ecx, 128
    call    bl_emit_k2_leg
    mov     r8, r14
    mov     edi, 4
    mov     esi, 16
    mov     ecx, 128
    call    bl_emit_k2_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_OUT_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 24], xmm0
    test    eax, eax
    jnz     .bl_p2_f3
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_ln
.bl_p2_f3:
    mov     dword [rsp + 0], 1

    ; Verify K2_v2 Fused Downstream RMSNorm (BL_LN_OUT_OFF FP16 vs CPU FP64 RMSNorm of BL_OUT_V2_OFF!)
.bl_p2_ln:
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x80000                        ; ln_out FP16
    lea     rsi, [r14 + BL_LN_OUT_OFF]
    mov     rdx, (4 * 5120 * 2)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0xA0000                        ; ln_w = BL_WS_OFF [5120] f32
    lea     rsi, [r14 + BL_WS_OFF]
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    ; Check token 0 (5120 channels) against FP64 RMSNorm(x_out, ln_w, 1e-6)
    mov     rsi, [rel g_zero_stage]
    add     rsi, 0x40000                        ; x_out[0, 0..5119]
    xorpd   xmm4, xmm4
    xor     ecx, ecx
.bl_ln_sum:
    cvtss2sd xmm0, [rsi + rcx*4]
    mulsd   xmm0, xmm0
    addsd   xmm4, xmm0
    inc     ecx
    cmp     ecx, DIM
    jl      .bl_ln_sum
    divsd   xmm4, [rel bl_d_5120]
    addsd   xmm4, [rel bl_d_eps1e6]
    sqrtsd  xmm4, xmm4
    movsd   xmm5, [rel bl_d_one]
    divsd   xmm5, xmm4                          ; inv_rms
    mov     r8, [rel g_zero_stage]
    lea     r9,  [r8 + 0x80000]                 ; gpu ln_out f16
    lea     r10, [r8 + 0xA0000]                 ; ln_w f32
    xorpd   xmm6, xmm6                          ; max_err
    movapd  xmm3, [rel bl_abs_mask64]
    xor     ebx, ebx
.bl_ln_chk:
    cvtss2sd xmm0, [rsi + rbx*4]
    mulsd   xmm0, xmm5
    cvtss2sd xmm1, [r10 + rbx*4]
    mulsd   xmm0, xmm1                          ; ref f64
    movzx   edi, word [r9 + rbx*2]
    call    lp_f16_to_f32
    movd    xmm2, eax
    cvtss2sd xmm2, xmm2
    subsd   xmm0, xmm2
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ebx
    cmp     ebx, DIM
    jl      .bl_ln_chk
    movsd   [rel bl_res_f64 + 40], xmm6
    ucomisd xmm6, [rel bl_d_tol1e3]
    jb      .bl_p2_k2v4
    mov     dword [rsp + 0], 1

    ; 2d. K2 v4.1 Open-Channel (flags=4)
.bl_p2_k2v4:
    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    mov     esi, 4
    mov     ecx, 128
    call    bl_emit_k2_leg
    mov     r8, r14
    mov     edi, 4
    mov     esi, 4
    mov     ecx, 128
    call    bl_emit_k2_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_OUT_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 32], xmm0
    test    eax, eax
    jnz     .bl_p2_f4
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_tap
.bl_p2_f4:
    mov     dword [rsp + 0], 1

    ; 2e. K2_v2 DFlash2 ResidualTapBridge Reuse (flags=0x09: scalar+prefolded, kappa=0, gamma=1, rank=64!)
.bl_p2_tap:
    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    mov     esi, 9
    mov     ecx, 64
    call    bl_emit_k2_leg
    mov     r8, r14
    mov     edi, 4
    mov     esi, 9
    mov     ecx, 64
    call    bl_emit_k2_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_OUT_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 48], xmm0
    test    eax, eax
    jnz     .bl_p2_f5
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_k3
.bl_p2_f5:
    mov     dword [rsp + 0], 1

    ; 2f. K3 vs K3_v2 (3-target fused FP16 LoRA) -- zero Y buffers first!
.bl_p2_k3:
    cld
    mov     rdi, [rel g_zero_stage]
    xor     eax, eax
    mov     rcx, (0x60000 / 8)
    rep     stosq
    sfence
    lea     rdi, [r14 + BL_LY0_LEG_OFF]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, 0x54000
    call    gpu_dma_copy

    call    bl_reset_bench_graph
    mov     r8, r14
    mov     edi, 4
    call    bl_emit_k3_leg
    mov     r8, r14
    mov     edi, 4
    call    bl_emit_k3_v2
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [r14 + BL_LY0_LEG_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    add     rdi, 0x40000
    lea     rsi, [r14 + BL_LY0_V2_OFF]
    mov     rdx, (4 * 5120 * 4)
    call    gpu_dma_copy
    mov     rdi, [rel g_zero_stage]
    lea     rsi, [rdi + 0x40000]
    mov     edx, (4 * 5120)
    call    bl_max_abs_diff_f32
    movsd   [rel bl_res_f64 + 56], xmm0
    test    eax, eax
    jnz     .bl_p2_f6
    ucomisd xmm0, [rel bl_d_tol1e3]
    jb      .bl_p2_print
.bl_p2_f6:
    mov     dword [rsp + 0], 1

.bl_p2_print:
    lea     rdi, [rel msg_bl_t2_par]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 8]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p2]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 16]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p3]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 24]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p4]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 32]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p5]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 40]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p6]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 48]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_p7]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 56]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_lp_nl]
    call    sys_write_str

    ; 2g. Direct Silicon A/B Timing Loop for B=1 and B=8 (100 chained launches each!)
    mov     dword [rsp + 72], 1
.bl_ab_blp:
    mov     r15d, [rsp + 72]                    ; B = 1 or 8

    ; Time K1 Legacy (50 chained)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk1l:
    mov     r8, r14
    mov     edi, r15d
    xor     esi, esi
    call    bl_emit_k1_leg
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk1l
    mov     edi, 1
    call    bl_finish_and_run_single            ; warmup
    mov     edi, 2
    call    bl_finish_and_run_single            ; 100 launches!
    mov     [rsp + 24], rax

    ; Time K2 Legacy (50 chained x 2 = 100)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk2l:
    mov     r8, r14
    mov     edi, r15d
    xor     esi, esi
    mov     ecx, 128
    call    bl_emit_k2_leg
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk2l
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     edi, 2
    call    bl_finish_and_run_single
    mov     [rsp + 32], rax

    ; Time K3 Legacy (50 chained x 2 = 100)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk3l:
    mov     r8, r14
    mov     edi, r15d
    call    bl_emit_k3_leg
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk3l
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     edi, 2
    call    bl_finish_and_run_single
    mov     [rsp + 40], rax

    ; Time K1_v2 80-SM FP16 (50 chained x 2 = 100)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk1v:
    mov     r8, r14
    mov     edi, r15d
    xor     esi, esi
    call    bl_emit_k1_v2
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk1v
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     edi, 2
    call    bl_finish_and_run_single
    mov     [rsp + 48], rax

    ; Time K2_v2 80-SM FP16 + Fused LN (50 chained x 2 = 100)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk2v:
    mov     r8, r14
    mov     edi, r15d
    mov     esi, 16
    mov     ecx, 128
    call    bl_emit_k2_v2
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk2v
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     edi, 2
    call    bl_finish_and_run_single
    mov     [rsp + 56], rax

    ; Time K3_v2 80-SM FP16 (50 chained x 2 = 100)
    call    bl_reset_bench_graph
    xor     ebx, ebx
.bl_tk3v:
    mov     r8, r14
    mov     edi, r15d
    call    bl_emit_k3_v2
    inc     ebx
    cmp     ebx, 50
    jl      .bl_tk3v
    mov     edi, 1
    call    bl_finish_and_run_single
    mov     edi, 2
    call    bl_finish_and_run_single
    mov     [rsp + 64], rax

    ; Print timing line (us/launch = total_ns / 100 / 1000 = total_ns / 1e5 -> use total_ns / 1e3 / 100)
    lea     rdi, [rel msg_bl_t2_ab1]
    cmp     r15d, 1
    je      .bl_ab_h
    lea     rdi, [rel msg_bl_t2_ab8]
.bl_ab_h:
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 24]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 64], xmm0         ; k1_leg us
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_k2]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 32]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 72], xmm0         ; k2_leg us
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_k3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 40]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 80], xmm0         ; k3_leg us
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_v2]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 48]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 88], xmm0         ; k1_v2 us
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_k2]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 56]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 96], xmm0         ; k2_v2 us
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_k3]
    call    sys_write_str
    cvtsi2sd xmm0, qword [rsp + 64]
    divsd   xmm0, [rel bl_d_1e3]
    divsd   xmm0, [rel bl_d_100]
    movsd   [rel bl_res_f64 + 104], xmm0        ; k3_v2 us
    mov     edi, 1
    call    write_f64_2dp

    ; Projected T=2 pass cost = (1*K1 + 16*K2 + 64*K3) / 1000 ms
    lea     rdi, [rel msg_bl_t2_tot]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 72]
    mulsd   xmm0, [rel bl_d_16]
    addsd   xmm0, [rel bl_res_f64 + 64]
    movsd   xmm1, [rel bl_res_f64 + 80]
    mulsd   xmm1, [rel bl_d_64]
    addsd   xmm0, xmm1
    divsd   xmm0, [rel bl_d_1e3]                ; leg_ms
    movsd   [rel bl_res_f64 + 112], xmm0
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_vs]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 96]
    mulsd   xmm0, [rel bl_d_16]
    addsd   xmm0, [rel bl_res_f64 + 88]
    movsd   xmm1, [rel bl_res_f64 + 104]
    mulsd   xmm1, [rel bl_d_64]
    addsd   xmm0, xmm1
    divsd   xmm0, [rel bl_d_1e3]                ; v2_ms
    movsd   [rel bl_res_f64 + 120], xmm0
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_spd]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 112]
    divsd   xmm0, [rel bl_res_f64 + 120]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t2_x]
    call    sys_write_str

    cmp     dword [rsp + 72], 1
    jne     .bl_t3
    mov     dword [rsp + 72], 8
    jmp     .bl_ab_blp

    ; ========================================================================
    ; [P5-1c] Live Silicon K10 TreeWY vs Exact FP64 Host Reference!
    ;   Case A: Linear N=8, win_node=-1 (verify non-mutating S_0 bit-exact!)
    ;   Case B: Binary Tree N=15, win_node=11 (verify all 15 Y + committed S!)
    ; ========================================================================
.bl_t3:
    ; Generate S_0 [24, 128, 128] f32 + Q, K, V, g_log2 in [-40, -0.1], beta in [0.05, 0.95]
    mov     rdi, [rel g_zero_stage]
    xor     esi, esi
    mov     edx, (24 * 128 * 128)
    mov     eax, 0x3e000000                     ; amp = 0.125f
    movd    xmm1, eax
    call    bl_fill_f32_and_f16
    ; Backup head-0 S_0 into bl_twy_s0_save (64 KiB)
    cld
    lea     rdi, [rel bl_twy_s0_save]
    mov     rsi, [rel g_zero_stage]
    mov     rcx, (128 * 128 * 4 / 8)
    rep     movsq
    sfence
    lea     rdi, [r14 + BL_TWY_SSM_OFF]
    mov     rsi, [rel g_zero_stage]
    mov     rdx, (24 * 128 * 128 * 4)
    call    gpu_dma_copy

    ; Prepare Q (+0), K (+0x10000), V (+0x20000), g_log2 (+0x80000), beta (+0x81000), par (+0x82000) in g_zero_stage!
    mov     r15, [rel g_zero_stage]
    mov     rdi, r15
    xor     esi, esi
    mov     edx, (16 * 1024)
    mov     eax, 0x3e000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16                 ; Q
    lea     rdi, [r15 + 0x10000]
    xor     esi, esi
    mov     edx, (16 * 1024)
    mov     eax, 0x3e000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16                 ; K
    lea     rdi, [r15 + 0x20000]
    xor     esi, esi
    mov     edx, (16 * 3072)
    mov     eax, 0x3f000000
    movd    xmm1, eax
    call    bl_fill_f32_and_f16                 ; V
    ; Steep negative log2(g) in [-20.0, -0.1] and beta in [0.1, 0.9]
    xor     ebx, ebx
.bl_tw_gb:
    cmp     ebx, (16 * 64)
    jae     .bl_tw_par
    call    bl_rng_f32                          ; [-0.5, 0.5)
    cvtss2sd xmm0, xmm0
    addsd   xmm0, [rel bl_d_half]               ; [0, 1)
    movsd   xmm1, xmm0
    mulsd   xmm0, [rel bl_d_8]                  ; [0, 8) -> steep decay per step!
    addsd   xmm0, [rel bl_d_eps1e6]
    mulsd   xmm0, [rel bl_d_neg1]               ; [-8.0, -1e-6]
    cvtsd2ss xmm0, xmm0
    movss   [r15 + 0x80000 + rbx*4], xmm0
    mulsd   xmm1, [rel bl_d_half]
    addsd   xmm1, [rel bl_d_half]               ; [0.5, 1.0)
    cvtsd2ss xmm1, xmm1
    movss   [r15 + 0x81000 + rbx*4], xmm1
    inc     ebx
    jmp     .bl_tw_gb
.bl_tw_par:
    cld
    lea     rdi, [r15 + 0x82000]
    lea     rsi, [rel bl_tree15_par]
    mov     ecx, 16
    rep     movsd
    sfence
    lea     rdi, [r14 + BL_TWY_Q_OFF]
    mov     rsi, r15
    mov     rdx, 0x83000
    call    gpu_dma_copy

    ; --- Case A: Linear N=8, win_node=-1 ---
    mov     edi, 8
    xor     esi, esi
    mov     rdx, r15
    call    bl_twy_host_ref

    call    bl_reset_bench_graph
    EMIT_Q  k_loop_treewy_gdn_verify_sm70, 24, 1, 128, 64, LOOP_TREEWY_SMEM_BYTES
    lea     rcx, [r14 + BL_TWY_Q_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r14 + BL_TWY_K_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r14 + BL_TWY_V_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r14 + BL_TWY_G_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r14 + BL_TWY_B_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r14 + BL_TWY_SSM_OFF]
    mov     [rdx + 0x188], rcx
    lea     rcx, [r14 + BL_TWY_Y_OFF]
    mov     [rdx + 0x190], rcx
    mov     qword [rdx + 0x198], 0
    mov     qword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a8], 8
    mov     dword [rdx + 0x1ac], -1             ; NON-MUTATING!
    mov     dword [rdx + 0x1b0], 24
    mov     dword [rdx + 0x1b4], 8
    mov     dword [rdx + 0x1b8], 1024
    mov     dword [rdx + 0x1bc], 1024
    mov     dword [rdx + 0x1c0], 3072
    mov     dword [rdx + 0x1c4], 3072
    mov     dword [rdx + 0x1c8], 64
    mov     dword [rdx + 0x1cc], 64
    mov     dword [rdx + 0x1d0], 2              ; log2(g)
    mov     edi, 1
    call    bl_finish_and_run_single

    ; Download GPU Y[0..7, 0..127] and GPU S_0[0] (head 0) into stage+0x100000 / stage+0x200000
    lea     rdi, [r15 + 0x100000]
    lea     rsi, [r14 + BL_TWY_Y_OFF]
    mov     rdx, (8 * 3072 * 4)
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x200000]
    lea     rsi, [r14 + BL_TWY_SSM_OFF]
    mov     rdx, (128 * 128 * 4)
    call    gpu_dma_copy

    ; Compare head-0 Y[0..7, 0..127] vs bl_twy_y_ref AND check bit-exact S_0 == bl_twy_s0_save!
    xorpd   xmm6, xmm6
    movapd  xmm3, [rel bl_abs_mask64]
    xor     ebx, ebx                            ; i = 0..7
.bl_t3a_y:
    xor     ecx, ecx                            ; vc = 0..127
.bl_t3a_vc:
    imul    eax, ebx, 3072
    add     eax, ecx
    cvtss2sd xmm0, [r15 + 0x100000 + rax*4]
    mov     eax, ebx
    shl     eax, 7
    add     eax, ecx
    lea     r8, [rel bl_twy_y_ref]
    subsd   xmm0, [r8 + rax*8]
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, 128
    jl      .bl_t3a_vc
    inc     ebx
    cmp     ebx, 8
    jl      .bl_t3a_y
    movsd   [rel bl_res_f64 + 128], xmm6

    ; Bit-exact S_0 diff count
    xor     r9d, r9d
    xor     ecx, ecx
    lea     r8, [rel bl_twy_s0_save]
.bl_t3a_s0:
    mov     eax, [r15 + 0x200000 + rcx*4]
    cmp     eax, [r8 + rcx*4]
    je      .bl_t3a_sok
    inc     r9d
.bl_t3a_sok:
    inc     ecx
    cmp     ecx, (128 * 128)
    jl      .bl_t3a_s0

    mov     [rsp + 80], r9d
    lea     rdi, [rel msg_bl_t3_a]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 128]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t3_s0]
    call    sys_write_str
    mov     edi, [rsp + 80]
    call    sys_print_u64
    mov     r9d, [rsp + 80]
    test    r9d, r9d
    jnz     .bl_t3a_bad
    movsd   xmm0, [rel bl_res_f64 + 128]
    ucomisd xmm0, [rel bl_d_tol1e5]
    jae     .bl_t3a_bad
    lea     rdi, [rel msg_bl_pass]
    call    sys_write_str
    jmp     .bl_t3b
.bl_t3a_bad:
    mov     dword [rsp + 0], 1
    lea     rdi, [rel msg_bl_fail]
    call    sys_write_str

    ; --- Case B: Binary Tree N=15, win_node=11 (commit!) ---
.bl_t3b:
    mov     edi, 15
    lea     rsi, [rel bl_tree15_par]
    mov     rdx, r15
    call    bl_twy_host_ref

    call    bl_reset_bench_graph
    EMIT_Q  k_loop_treewy_gdn_verify_sm70, 24, 1, 128, 64, LOOP_TREEWY_SMEM_BYTES
    lea     rcx, [r14 + BL_TWY_Q_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r14 + BL_TWY_K_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r14 + BL_TWY_V_OFF]
    mov     [rdx + 0x170], rcx
    lea     rcx, [r14 + BL_TWY_G_OFF]
    mov     [rdx + 0x178], rcx
    lea     rcx, [r14 + BL_TWY_B_OFF]
    mov     [rdx + 0x180], rcx
    lea     rcx, [r14 + BL_TWY_SSM_OFF]
    mov     [rdx + 0x188], rcx
    lea     rcx, [r14 + BL_TWY_Y_OFF]
    mov     [rdx + 0x190], rcx
    lea     rcx, [r14 + BL_TWY_PAR_OFF]
    mov     [rdx + 0x198], rcx                  ; binary tree parent[]!
    mov     qword [rdx + 0x1a0], 0
    mov     dword [rdx + 0x1a8], 15             ; N=15
    mov     dword [rdx + 0x1ac], 11             ; win_node=11 (path 0->2->5->11)
    mov     dword [rdx + 0x1b0], 24
    mov     dword [rdx + 0x1b4], 8
    mov     dword [rdx + 0x1b8], 1024
    mov     dword [rdx + 0x1bc], 1024
    mov     dword [rdx + 0x1c0], 3072
    mov     dword [rdx + 0x1c4], 3072
    mov     dword [rdx + 0x1c8], 64
    mov     dword [rdx + 0x1cc], 64
    mov     dword [rdx + 0x1d0], 2
    mov     edi, 1
    call    bl_finish_and_run_single

    lea     rdi, [r15 + 0x100000]
    lea     rsi, [r14 + BL_TWY_Y_OFF]
    mov     rdx, (15 * 3072 * 4)
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x200000]
    lea     rsi, [r14 + BL_TWY_SSM_OFF]
    mov     rdx, (128 * 128 * 4)
    call    gpu_dma_copy

    xorpd   xmm6, xmm6
    movapd  xmm3, [rel bl_abs_mask64]
    xor     ebx, ebx
.bl_t3b_y:
    xor     ecx, ecx
.bl_t3b_vc:
    imul    eax, ebx, 3072
    add     eax, ecx
    cvtss2sd xmm0, [r15 + 0x100000 + rax*4]
    mov     eax, ebx
    shl     eax, 7
    add     eax, ecx
    lea     r8, [rel bl_twy_y_ref]
    subsd   xmm0, [r8 + rax*8]
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, 128
    jl      .bl_t3b_vc
    inc     ebx
    cmp     ebx, 15
    jl      .bl_t3b_y
    movsd   [rel bl_res_f64 + 136], xmm6

    ; Compare committed S_final against bl_twy_s_ref[11]
    xorpd   xmm7, xmm7
    mov     rax, 11
    shl     rax, 17
    lea     r8, [rel bl_twy_s_ref]
    add     r8, rax
    xor     ecx, ecx
.bl_t3b_s:
    cvtss2sd xmm0, [r15 + 0x200000 + rcx*4]
    subsd   xmm0, [r8 + rcx*8]
    andpd   xmm0, xmm3
    maxsd   xmm7, xmm0
    inc     ecx
    cmp     ecx, (128 * 128)
    jl      .bl_t3b_s
    movsd   [rel bl_res_f64 + 144], xmm7

    lea     rdi, [rel msg_bl_t3_b]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 136]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t3_sc]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 144]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    movsd   xmm0, [rel bl_res_f64 + 136]
    ucomisd xmm0, [rel bl_d_tol1e5]
    jae     .bl_t3b_bad
    movsd   xmm0, [rel bl_res_f64 + 144]
    ucomisd xmm0, [rel bl_d_tol1e5]
    jae     .bl_t3b_bad
    lea     rdi, [rel msg_bl_pass]
    call    sys_write_str
    jmp     .bl_t4
.bl_t3b_bad:
    mov     dword [rsp + 0], 1
    lea     rdi, [rel msg_bl_fail]
    call    sys_write_str

    ; ========================================================================
    ; [P5-1d] Live Silicon K11 BallotCompact (B=16, Mode 1 + Explicit NaN Prune!)
    ; ========================================================================
.bl_t4:
    ; Fill metrics[16,4] at r15+0 and conf[16] at r15+0x1000
    ; Active slots: {0, 2, 5, 9, 13, 15} -> mask=0x0000A225, B_active=6!
    ; Halted (EchoLock sr=0.10, cos=0.95): {1, 4, 8}
    ; Pruned (DeepConf conf=0.80 < 1.50):  {3, 6, 10, 12}
    ; Pruned (NaN conf=0x7fc00000!):       {7, 11, 14}
    xor     ecx, ecx
.bl_t4_init:
    mov     eax, ecx
    shl     eax, 4
    mov     dword [r15 + rax + 0],  0x3ecccccd  ; sr_clean = 0.40f
    mov     dword [r15 + rax + 4],  0x3f000000  ; exit_cos = 0.50f
    mov     dword [r15 + rax + 8],  0
    mov     dword [r15 + rax + 12], 0
    mov     dword [r15 + 0x1000 + rcx*4], 0x40400000 ; conf = 3.0f
    inc     ecx
    cmp     ecx, 16
    jl      .bl_t4_init
    ; Set halted slots 1, 4, 8
    mov     dword [r15 + 1*16 + 0], 0x3dcccccd  ; 0.10f
    mov     dword [r15 + 1*16 + 4], 0x3f733333  ; 0.95f
    mov     dword [r15 + 4*16 + 0], 0x3dcccccd
    mov     dword [r15 + 4*16 + 4], 0x3f733333
    mov     dword [r15 + 8*16 + 0], 0x3dcccccd
    mov     dword [r15 + 8*16 + 4], 0x3f733333
    ; Set low-conf slots 3, 6, 10, 12
    mov     dword [r15 + 0x1000 + 3*4],  0x3f4ccccd ; 0.80f
    mov     dword [r15 + 0x1000 + 6*4],  0x3f4ccccd
    mov     dword [r15 + 0x1000 + 10*4], 0x3f4ccccd
    mov     dword [r15 + 0x1000 + 12*4], 0x3f4ccccd
    ; Set NaN conf slots 7, 11, 14
    mov     dword [r15 + 0x1000 + 7*4],  0x7fc00000
    mov     dword [r15 + 0x1000 + 11*4], 0x7fc00000
    mov     dword [r15 + 0x1000 + 14*4], 0x7fc00000
    ; Zero state_va buffer at r15+0x2000
    cld
    lea     rdi, [r15 + 0x2000]
    xor     eax, eax
    mov     ecx, 64
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_BAL_MET_OFF]
    mov     rsi, r15
    mov     rdx, 0x3000
    call    gpu_dma_copy

    call    bl_reset_bench_graph
    EMIT_Q  k_loop_ballot_compact_sm70, 1, 1, 32, 48, 0
    lea     rcx, [r14 + BL_BAL_MET_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r14 + BL_BAL_CNF_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r14 + BL_BAL_ST_OFF]
    mov     [rdx + 0x170], rcx
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], 16             ; B_imm = 16
    mov     dword [rdx + 0x184], 0x3e800000     ; sr_halt = 0.25f
    mov     dword [rdx + 0x188], 0x3f59999a     ; cos_halt = 0.85f
    mov     dword [rdx + 0x18c], 0x3fc00000     ; conf_min = 1.50f
    mov     dword [rdx + 0x190], 1              ; flags = 1 (K6 + DeepConf!)
    mov     edi, 1
    call    bl_finish_and_run_single

    mov     rdi, r15
    lea     rsi, [r14 + BL_BAL_ST_OFF]
    mov     rdx, 256
    call    gpu_dma_copy

    lea     rdi, [rel msg_bl_t4_a]
    call    sys_write_str
    mov     edi, [r15 + 64]
    call    sys_print_u64
    lea     rdi, [rel msg_bl_t4_b]
    call    sys_write_str
    mov     edi, [r15 + 68]
    call    bl_print_hex32

    cmp     dword [r15 + 16], 6
    jne     .bl_t4_bad
    cmp     dword [r15 + 64], 6
    jne     .bl_t4_bad
    cmp     dword [r15 + 68], 0x0000a225
    jne     .bl_t4_bad
    xor     ecx, ecx
    lea     r8, [rel bl_bal_exp_lut]
.bl_t4_lut:
    mov     eax, [r15 + 128 + rcx*4]
    cmp     eax, [r8 + rcx*4]
    jne     .bl_t4_bad
    inc     ecx
    cmp     ecx, 6
    jl      .bl_t4_lut
    lea     rdi, [rel msg_bl_pass]
    call    sys_write_str
    jmp     .bl_t5
.bl_t4_bad:
    mov     dword [rsp + 0], 1
    lea     rdi, [rel msg_bl_fail]
    call    sys_write_str

    ; ========================================================================
    ; [P5-1e] Live Silicon K4 (LoopCD-Hidden), K5 (CHASE), K6 (EchoLock/Riccati)
    ; ========================================================================
.bl_t5:
    ; K4: run LoopCD-Hidden on B=1 (m_t = BL_X_OFF, m_prev = BL_S_OFF, omega = 0.25f, flags = 1)
    call    bl_reset_bench_graph
    EMIT_Q  k_loop_cd_hidden_sm70, 1, 1, 256, 48, 0x100
    lea     rcx, [r14 + BL_OUT_V2_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r14 + BL_X_OFF]
    mov     [rdx + 0x168], rcx
    lea     rcx, [r14 + BL_S_OFF]
    mov     [rdx + 0x170], rcx
    mov     qword [rdx + 0x178], 0
    mov     dword [rdx + 0x180], DIM
    mov     dword [rdx + 0x184], 1
    mov     dword [rdx + 0x188], 0x3e800000     ; omega = 0.25f
    mov     dword [rdx + 0x18c], 0
    mov     dword [rdx + 0x190], 0
    mov     dword [rdx + 0x194], 1              ; outlier-guarded
    ; K5: CHASE decay (alpha=0.5f on SSM + conv1d 61440B mirror!)
    ; First upload alpha = 0.5f and conv_src = 0x3f800000 (1.0f), SSM = 2.0f
    mov     edi, 1
    call    bl_finish_and_run_single

    ; Verify K4 RMS-matched norm equals ||m_t|| within < 1e-4 (no NaN!)
    mov     rdi, r15
    lea     rsi, [r14 + BL_X_OFF]
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x10000]
    lea     rsi, [r14 + BL_OUT_V2_OFF]
    mov     rdx, (5120 * 4)
    call    gpu_dma_copy
    xorpd   xmm4, xmm4
    xorpd   xmm5, xmm5
    xor     ecx, ecx
.bl_k4_n:
    cvtss2sd xmm0, [r15 + rcx*4]
    mulsd   xmm0, xmm0
    addsd   xmm4, xmm0
    cvtss2sd xmm1, [r15 + 0x10000 + rcx*4]
    mulsd   xmm1, xmm1
    addsd   xmm5, xmm1
    inc     ecx
    cmp     ecx, DIM
    jl      .bl_k4_n
    sqrtsd  xmm4, xmm4
    sqrtsd  xmm5, xmm5
    subsd   xmm4, xmm5
    andpd   xmm4, [rel bl_abs_mask64]
    divsd   xmm4, [rel bl_d_5120]
    movsd   [rel bl_res_f64 + 152], xmm4

    ; K5 CHASE test: fill SSM head-0 with 2.0f, alpha=0.5f, conv_src=1.0f -> expect SSM=1.0f & conv_dst=1.0f!
    mov     eax, 0x40000000                     ; 2.0f
    mov     rdi, r15
    mov     ecx, (128 * 128)
    cld
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_TWY_SSM_OFF]
    mov     rsi, r15
    mov     rdx, (128 * 128 * 4)
    call    gpu_dma_copy
    mov     eax, 0x3f000000                     ; 0.5f
    mov     rdi, r15
    mov     ecx, 64
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_K5_ALPHA_OFF]
    mov     rsi, r15
    mov     rdx, (64 * 4)
    call    gpu_dma_copy
    mov     eax, 0x3f800000                     ; 1.0f
    mov     rdi, r15
    mov     ecx, (61440 / 4)
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_K5_CSRC_OFF]
    mov     rsi, r15
    mov     rdx, 61440
    call    gpu_dma_copy

    ; Upload K6 Riccati contraction test vectors: m1=0.0f (BL_OUT_LEG_OFF), m2=1.0f (BL_OUT_V2_OFF), m3=3.0f (BL_LN_OUT_OFF)
    ; -> ||m3-m2||=2*sqrt(D) > 0.58*||m2-m1|| -> damped in-place to 1.58f, metrics[3]=1.0f!
    mov     rdi, r15
    xor     eax, eax
    mov     ecx, DIM
    cld
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_OUT_LEG_OFF]
    mov     rsi, r15
    mov     rdx, (DIM * 4)
    call    gpu_dma_copy
    mov     rdi, r15
    mov     eax, 0x3f800000                     ; 1.0f
    mov     ecx, DIM
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_OUT_V2_OFF]
    mov     rsi, r15
    mov     rdx, (DIM * 4)
    call    gpu_dma_copy
    mov     rdi, r15
    mov     eax, 0x40400000                     ; 3.0f
    mov     ecx, DIM
    rep     stosd
    sfence
    lea     rdi, [r14 + BL_LN_OUT_OFF]
    mov     rsi, r15
    mov     rdx, (DIM * 4)
    call    gpu_dma_copy

    call    bl_reset_bench_graph
    EMIT_Q  k_loop_gdn_chase_decay_sm70, 96, 1, 256, 48, 0
    lea     rcx, [r14 + BL_TWY_SSM_OFF]
    mov     [rdx + 0x160], rcx
    lea     rcx, [r14 + BL_K5_ALPHA_OFF]
    mov     [rdx + 0x168], rcx
    mov     qword [rdx + 0x170], 0
    mov     dword [rdx + 0x178], LOOP_GDN_CORE_PASS_BYTES
    mov     dword [rdx + 0x17c], LOOP_GDN_SSM_LAYER_BYTES
    mov     dword [rdx + 0x180], 64
    mov     dword [rdx + 0x184], 64
    mov     dword [rdx + 0x188], 24
    mov     dword [rdx + 0x18c], 1              ; B_imm = 1
    mov     dword [rdx + 0x190], 1              ; n_skip = 1
    mov     dword [rdx + 0x194], 1
    mov     dword [rdx + 0x198], 0
    mov     dword [rdx + 0x19c], 61440
    lea     rcx, [r14 + BL_K5_CSRC_OFF]
    mov     [rdx + 0x1a0], rcx
    lea     rcx, [r14 + BL_K5_CDST_OFF]
    mov     [rdx + 0x1a8], rcx
    mov     dword [rdx + 0x1b0], LOOP_GDN_CONV_CORE_PASS_BYTES
    mov     dword [rdx + 0x1b4], 61440

    ; K6 EchoLock + live Riccati contraction damping (flags=5: Riccati + m_{p-2} mode, pass=3)
    EMIT_Q  k_loop_echolock_riccati_sm70, 1, 1, 256, 64, 0x200
    lea     rcx, [r14 + BL_LN_OUT_OFF]
    mov     [rdx + 0x160], rcx                  ; cur = m3 (3.0f -> damped in-place to 1.58f)
    lea     rcx, [r14 + BL_OUT_V2_OFF]
    mov     [rdx + 0x168], rcx                  ; prev = m2 (1.0f)
    lea     rcx, [r14 + BL_OUT_LEG_OFF]
    mov     [rdx + 0x170], rcx                  ; m_{p-2} = m1 (0.0f)
    lea     rcx, [r14 + BL_BAL_MET_OFF]
    mov     [rdx + 0x178], rcx
    mov     qword [rdx + 0x180], 0
    mov     dword [rdx + 0x188], DIM
    mov     dword [rdx + 0x18c], 1
    mov     dword [rdx + 0x190], 3              ; pass_idx = 3
    mov     dword [rdx + 0x194], 3              ; min_riccati_pass = 3
    mov     dword [rdx + 0x198], 0
    mov     dword [rdx + 0x19c], 0              ; default rho_guard = 0.58f
    mov     dword [rdx + 0x1a0], 5              ; bit0=Riccati, bit2=m_{p-2} mode
    mov     edi, 1
    call    bl_finish_and_run_single

    ; Read back K5 SSM head-0, K5 conv_dst, K6 metrics, and K6 damped m3 vector!
    mov     rdi, r15
    lea     rsi, [r14 + BL_TWY_SSM_OFF]
    mov     rdx, (128 * 128 * 4)
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x20000]
    lea     rsi, [r14 + BL_K5_CDST_OFF]
    mov     rdx, 61440
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x40000]
    lea     rsi, [r14 + BL_BAL_MET_OFF]
    mov     rdx, 16
    call    gpu_dma_copy
    lea     rdi, [r15 + 0x41000]
    lea     rsi, [r14 + BL_LN_OUT_OFF]
    mov     rdx, (DIM * 4)
    call    gpu_dma_copy

    xorpd   xmm6, xmm6
    movapd  xmm3, [rel bl_abs_mask64]
    xor     ecx, ecx
.bl_k5_chk:
    cvtss2sd xmm0, [r15 + rcx*4]
    subsd   xmm0, [rel bl_d_one]
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, (128 * 128)
    jl      .bl_k5_chk
    xor     ecx, ecx
.bl_k5_cchk:
    cvtss2sd xmm0, [r15 + 0x20000 + rcx*4]
    subsd   xmm0, [rel bl_d_one]
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, (61440 / 4)
    jl      .bl_k5_cchk
    movsd   [rel bl_res_f64 + 160], xmm6

    lea     rdi, [rel msg_bl_t5_a]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 152]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t5_b]
    call    sys_write_str
    movsd   xmm0, [rel bl_res_f64 + 160]
    mulsd   xmm0, [rel bl_d_1e6]
    mov     edi, 1
    call    write_f64_2dp
    lea     rdi, [rel msg_bl_t5_c]
    call    sys_write_str
    cvtss2sd xmm0, [r15 + 0x40000]
    mulsd   xmm0, [rel bl_d_1e3]
    mov     edi, 1
    call    write_f64_2dp

    movsd   xmm0, [rel bl_res_f64 + 152]
    ucomisd xmm0, [rel bl_d_tol1e4]
    jae     .bl_t5_bad
    movsd   xmm0, [rel bl_res_f64 + 160]
    ucomisd xmm0, [rel bl_d_tol1e5]
    jae     .bl_t5_bad
    ; Verify K6 sr_clean finite > 0, Riccati damped == 1.0f, and |m3_new[i] - 1.58f| < 1e-5!
    mov     eax, [r15 + 0x40000]
    and     eax, 0x7fffffff
    cmp     eax, 0x7f800000
    jae     .bl_t5_bad
    test    eax, eax
    jz      .bl_t5_bad
    cmp     dword [r15 + 0x40000 + 12], 0x3f800000 ; metrics[3] == 1.0f (damped!)
    jne     .bl_t5_bad
    mov     eax, 0x3fca3d71                     ; 1.58f
    movd    xmm5, eax
    cvtss2sd xmm5, xmm5
    xorpd   xmm6, xmm6
    movapd  xmm3, [rel bl_abs_mask64]
    xor     ecx, ecx
.bl_k6_dchk:
    cvtss2sd xmm0, [r15 + 0x41000 + rcx*4]
    subsd   xmm0, xmm5
    andpd   xmm0, xmm3
    maxsd   xmm6, xmm0
    inc     ecx
    cmp     ecx, DIM
    jl      .bl_k6_dchk
    ucomisd xmm6, [rel bl_d_tol1e5]
    jae     .bl_t5_bad
    lea     rdi, [rel msg_bl_pass]
    call    sys_write_str
    jmp     .bl_summary
.bl_t5_bad:
    mov     dword [rsp + 0], 1
    lea     rdi, [rel msg_bl_fail]
    call    sys_write_str

.bl_summary:
    cmp     dword [rsp + 0], 0
    jne     .bl_fail_ret
    lea     rdi, [rel msg_bl_all_ok]
    call    sys_write_str
    xor     eax, eax
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bl_fatal:
    mov     dword [rsp + 0], 1
.bl_fail_ret:
    lea     rdi, [rel msg_bl_all_bad]
    call    sys_write_str
    mov     rax, -1
    add     rsp, 88
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif ; LOOP_ENGINE_INC
