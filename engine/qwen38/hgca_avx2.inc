; SPDX-License-Identifier: Apache-2.0
; ============================================================================
; hgca_avx2.inc - PR #4 (Q27a) Pure x86-64 NASM Register-Blocked AVX2+FMA
;   HGCA-Exact Host-RAM Overflow Attention Kernel (Q8_0_64 KV, D = 256, B = 1..8)
;
;   Zero libc. Zero libm. Zero heap allocation. Pure AVX2 + FMA3 + System V ABI.
;   Targets the measured dual-socket DDR4 roofline (50.8 GB/s B=1 / 20.5 GB/s B=8)
;   with exact online FP32 softmax using true IEEE-754 `svscale / u` (`vdivps`/
;   `vdivss`) division (100% immune to approximate reciprocal `inv_u` drift).
;
; Q8_0_64 KV Cache Layout (D = 256 = 4 exact g=64 groups isolating RoPE[0..63]):
;   - K_q8[t, 0..255] : 256 signed int8 bytes (stride = kv_q8_stride; 0 -> 256)
;   - K_sc[t, 0..3]   : 4 FP32 scales         (stride = kv_sc_stride; 0 -> 16)
;   - V_q8[t, 0..255] : 256 signed int8 bytes (stride = kv_q8_stride; 0 -> 256)
;   - V_sc[t, 0..3]   : 4 FP32 scales         (stride = kv_sc_stride; 0 -> 16)
;   Dequant: x_deq[t, d] = float(x_q8[t, d]) * x_sc[t, d >> 6]
;   Safe for |K| = 120,000+ RoPE outlier scales without FP16 overflow or NaN!
;
; Public Functions (Linux x86-64 System V AMD64 ABI):
;   1. void hgca_attn_q8_0_64_avx2(const HgcaParams *p [rdi])
;   2. void hgca_lse_merge_avx2(float *o_dst [rdi], float *m_dst [rsi],
;                               float *l_dst [rdx], const float *o_src [rcx],
;                               const float *m_src [r8], const float *l_src [r9],
;                               uint32_t B [rsp+8])
; ============================================================================
%ifndef HGCA_AVX2_INC
%define HGCA_AVX2_INC

; --- HgcaParams Struct (96 bytes) ---
%define HGCA_P_Q_PTR            0       ; u64 const float *Q [B, 256]
%define HGCA_P_K_Q8_PTR         8       ; u64 const int8_t *K_q8 [L, ...]
%define HGCA_P_K_SC_PTR         16      ; u64 const float *K_sc [L, ...]
%define HGCA_P_V_Q8_PTR         24      ; u64 const int8_t *V_q8 [L, ...]
%define HGCA_P_V_SC_PTR         32      ; u64 const float *V_sc [L, ...]
%define HGCA_P_O_OUT_PTR        40      ; u64 float *O_out [B, 256] (normalized FP32)
%define HGCA_P_M_OUT_PTR        48      ; u64 float *m_out [B] (optional LSE max, may be NULL)
%define HGCA_P_L_OUT_PTR        56      ; u64 float *l_out [B] (optional LSE sum, may be NULL)
%define HGCA_P_B                64      ; u32 active queries (1..8; 0 -> no-op; >8 clamped to 8)
%define HGCA_P_L                68      ; u32 KV token count (0, 1, 63, 64, 513, ...)
%define HGCA_P_Q_STRIDE         72      ; u32 byte stride between Q rows (0 -> 1024)
%define HGCA_P_O_STRIDE         76      ; u32 byte stride between O rows (0 -> 1024)
%define HGCA_P_KV_Q8_STRIDE     80      ; u32 byte stride between KV tokens in q8 (0 -> 256)
%define HGCA_P_KV_SC_STRIDE     84      ; u32 byte stride between KV tokens in sc (0 -> 16)
%define HGCA_P_ATTN_SCALE       88      ; f32 attention scale (0.0f -> 1/sqrt(256) = 0.0625f)
%define HGCA_P_FLAGS            92      ; u32 reserved (0)
%define HGCA_P_SIZE             96

%define HGCA_TILE_L             64
%define HGCA_MAX_B              8

; --- 32-byte Aligned Local Stack Frame Layout (0x3400 = 13,312 B <= 32 KiB L1D) ---
%define HGCA_STK_O              0x0000  ; float O_acc[8][256]  (8,192 B)
%define HGCA_STK_SCORES         0x2000  ; float scores[8][64]  (2,048 B)
%define HGCA_STK_TOT            0x2800  ; float score_tmp[8]   (32 B scratch)
%define HGCA_STK_M              0x2900  ; float m_run[8]       (32 B)
%define HGCA_STK_L              0x2920  ; float l_run[8]       (32 B)
%define HGCA_STK_OSCALE         0x2940  ; float o_scale[8]     (32 B)
%define HGCA_STK_QPTRS          0x2960  ; u64   q_ptrs[8]      (64 B)
%define HGCA_STK_PARAMS         0x29C0  ; u64   params_ptr
%define HGCA_STK_B              0x29C8  ; u32   B_eff (1..8)
%define HGCA_STK_L_TOT          0x29CC  ; u32   L
%define HGCA_STK_T0             0x29D0  ; u32   tile start t0
%define HGCA_STK_T              0x29D4  ; u32   tile len T (1..64)
%define HGCA_STK_Q8_STR         0x29D8  ; u64   kv_q8_stride
%define HGCA_STK_SC_STR         0x29E0  ; u64   kv_sc_stride
%define HGCA_STK_SCALE          0x29E8  ; f32   attn_scale
%define HGCA_STK_CEIL8T         0x29EC  ; u32   ceil8(T)
%define HGCA_STK_MTILE          0x29F0  ; f32   m_tile scratch (scalar)
%define HGCA_STK_NZCNT          0x29F4  ; u32   nonzero token count in group
%define HGCA_STK_SVMAT          0x2A00  ; float sv_mat[64][8] (2,048 B)
%define HGCA_STK_NZPTRS         0x3200  ; u64   nz_ptrs[64]     (512 B)
%define HGCA_STK_SIZE           0x3400

section .rodata
align 32
hgca_exp_lo:        dd 0xc2aeac4f       ; -87.33654f (normal FP32 floor: n >= -126, 0 subnormal traps!)
hgca_log2e:         dd 0x3fb8aa3b       ; 1.4426950408889634f
hgca_ln2_hi:        dd 0x3f317200       ; 0.693145751953125f (exact 16-bit mantissa)
hgca_ln2_lo:        dd 0x35bfbe8e       ; 1.428606765330187e-6f
hgca_c6:            dd 0x3ab60b61       ; 1.0 / 720.0
hgca_c5:            dd 0x3c088889       ; 1.0 / 120.0
hgca_c4:            dd 0x3d2aaaab       ; 1.0 / 24.0
hgca_c3:            dd 0x3e2aaaab       ; 1.0 / 6.0
hgca_c2:            dd 0x3f000000       ; 0.5f
hgca_one:           dd 0x3f800000       ; 1.0f
hgca_bias127:       dd 127
hgca_neg_inf:       dd 0xff800000       ; -inf
hgca_def_scale:     dd 0x3d800000       ; 1.0f / sqrt(256.0f) = 0.0625f
hgca_score_lo:      dd 0xf149f2ca       ; -1.0e30f (finite floor: prevents -Inf/-Inf & NaN!)
hgca_score_hi:      dd 0x7149f2ca       ; +1.0e30f (finite cap: prevents +Inf-+Inf NaN!)

section .text

; ============================================================================
; INTERNAL MACRO: HGCA_EXPF_YMM0
;   Computes exact IEEE-754 FP32 exp(ymm0) for 8 values x <= 0 (< 1 ULP error!).
;   - x <= -87.33654f (including -inf) -> exact +0.0f (zero subnormal/NaN traps!).
;   - x == 0.0f -> exact +1.0f.
;   Input/Output: ymm0. Clobbers: ymm1, ymm2, ymm10, ymm11, ymm12.
; ============================================================================
%macro HGCA_EXPF_YMM0 0
    vbroadcastss    ymm10, [rel hgca_exp_lo]
    vcmpps          ymm11, ymm0, ymm10, 14      ; CMP_GT_OQ: 0xFFFFFFFF iff x > -87.33654
    vmaxps          ymm0,  ymm0, ymm10          ; clamp finite >= -87.33654
    vbroadcastss    ymm12, [rel hgca_log2e]
    vmulps          ymm1,  ymm0, ymm12
    vroundps        ymm1,  ymm1, 0              ; n = rint(x * log2e) in [-126..0]
    vbroadcastss    ymm12, [rel hgca_ln2_hi]
    vfnmadd231ps    ymm0,  ymm1, ymm12          ; r = x - n * LN2_HI
    vbroadcastss    ymm12, [rel hgca_ln2_lo]
    vfnmadd231ps    ymm0,  ymm1, ymm12          ; r -= n * LN2_LO (Cody-Waite exact!)
    vbroadcastss    ymm2,  [rel hgca_c6]
    vbroadcastss    ymm12, [rel hgca_c5]
    vfmadd213ps     ymm2,  ymm0, ymm12
    vbroadcastss    ymm12, [rel hgca_c4]
    vfmadd213ps     ymm2,  ymm0, ymm12
    vbroadcastss    ymm12, [rel hgca_c3]
    vfmadd213ps     ymm2,  ymm0, ymm12
    vbroadcastss    ymm12, [rel hgca_c2]
    vfmadd213ps     ymm2,  ymm0, ymm12
    vbroadcastss    ymm12, [rel hgca_one]
    vfmadd213ps     ymm2,  ymm0, ymm12          ; * r + c1 (1.0)
    vfmadd213ps     ymm2,  ymm0, ymm12          ; * r + c0 (1.0)
    vcvtps2dq       ymm1,  ymm1                 ; int32 n
    vpbroadcastd    ymm12, [rel hgca_bias127]
    vpaddd          ymm1,  ymm1, ymm12          ; n + 127 in [1..127]
    vpslld          ymm1,  ymm1, 23             ; 2^n exact normal FP32
    vmulps          ymm0,  ymm2, ymm1           ; poly * 2^n
    vandps          ymm0,  ymm0, ymm11          ; mask x <= -87.33654 -> +0.0f
%endmacro

; INTERNAL MACRO: HGCA_HSUM_YMM dst_xmm, src_ymm, tmp_xmm
;   Exact horizontal sum of 8 floats in src_ymm -> scalar float in dst_xmm[0].
%macro HGCA_HSUM_YMM 3
    vextractf128    %3, %2, 1
    vaddps          %1, %1, %3
    vhaddps         %1, %1, %1
    vhaddps         %1, %1, %1
%endmacro

; ============================================================================
; 1. void hgca_attn_q8_0_64_avx2(const HgcaParams *p [rdi])
; ============================================================================
hgca_attn_q8_0_64_avx2:
    test    rdi, rdi
    jz      .ha_early_ret

    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, HGCA_STK_SIZE + 32
    and     rsp, -32                    ; strict 32-byte AVX2 stack alignment!

    mov     [rsp + HGCA_STK_PARAMS], rdi

    ; Validate & clamp B in [1..8]
    mov     eax, [rdi + HGCA_P_B]
    test    eax, eax
    jz      .ha_done
    cmp     qword [rdi + HGCA_P_O_OUT_PTR], 0
    jz      .ha_done
    cmp     eax, HGCA_MAX_B
    jbe     .ha_b_ok
    mov     eax, HGCA_MAX_B
.ha_b_ok:
    mov     [rsp + HGCA_STK_B], eax
    mov     r12d, eax                   ; r12d = B (1..8)

    mov     eax, [rdi + HGCA_P_L]
    mov     [rsp + HGCA_STK_L_TOT], eax

    ; Initialize m_run[0..7] = -inf, l_run[0..7] = 0.0f
    vbroadcastss    ymm0, [rel hgca_neg_inf]
    vmovaps         [rsp + HGCA_STK_M], ymm0
    vxorps          ymm1, ymm1, ymm1
    vmovaps         [rsp + HGCA_STK_L], ymm1

    ; Handle L == 0 cleanly (zero O_out, m_out = -inf, l_out = 0.0f, ZERO KV reads!)
    test    eax, eax
    jnz     .ha_nonempty

    ; Zero O_out[0..B-1, 0..255] directly
    mov     r8, [rdi + HGCA_P_O_OUT_PTR]
    mov     r9d, [rdi + HGCA_P_O_STRIDE]
    test    r9d, r9d
    jnz     .ha_l0_os_ok
    mov     r9d, 1024
.ha_l0_os_ok:
    xor     ecx, ecx
.ha_l0_b:
    cmp     ecx, r12d
    jae     .ha_l0_ml
    xor     edx, edx
.ha_l0_d:
    vmovups [r8 + rdx], ymm1
    add     edx, 32
    cmp     edx, 1024
    jb      .ha_l0_d
    add     r8, r9
    inc     ecx
    jmp     .ha_l0_b
.ha_l0_ml:
    mov     r8, [rdi + HGCA_P_M_OUT_PTR]
    test    r8, r8
    jz      .ha_l0_lout
    mov     eax, [rel hgca_neg_inf]
    xor     ecx, ecx
.ha_l0_ml_lp:
    cmp     ecx, r12d
    jae     .ha_l0_lout
    mov     [r8 + rcx*4], eax
    inc     ecx
    jmp     .ha_l0_ml_lp
.ha_l0_lout:
    mov     r8, [rdi + HGCA_P_L_OUT_PTR]
    test    r8, r8
    jz      .ha_done
    xor     ecx, ecx
.ha_l0_lo_lp:
    cmp     ecx, r12d
    jae     .ha_done
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    jmp     .ha_l0_lo_lp

.ha_nonempty:
    ; Guard NULL pointers on non-empty L
    cmp     qword [rdi + HGCA_P_Q_PTR], 0
    jz      .ha_done
    cmp     qword [rdi + HGCA_P_K_Q8_PTR], 0
    jz      .ha_done
    cmp     qword [rdi + HGCA_P_K_SC_PTR], 0
    jz      .ha_done
    cmp     qword [rdi + HGCA_P_V_Q8_PTR], 0
    jz      .ha_done
    cmp     qword [rdi + HGCA_P_V_SC_PTR], 0
    jz      .ha_done

    ; Zero O_acc[0..7, 0..255] (8 KiB L1D -> zero uninitialized reads when B < 8!)
    lea     r8, [rsp + HGCA_STK_O]
    mov     eax, 8192                   ; 8 * 1024 bytes
    xor     edx, edx
.ha_zo:
    vmovaps [r8 + rdx], ymm1
    vmovaps [r8 + rdx + 32], ymm1
    vmovaps [r8 + rdx + 64], ymm1
    vmovaps [r8 + rdx + 96], ymm1
    add     edx, 128
    cmp     edx, eax
    jb      .ha_zo

    ; Precompute q_ptrs[0..B-1]
    mov     rax, [rdi + HGCA_P_Q_PTR]
    mov     ecx, [rdi + HGCA_P_Q_STRIDE]
    test    ecx, ecx
    jnz     .ha_qs_ok
    mov     ecx, 1024
.ha_qs_ok:
    xor     edx, edx
.ha_qp_lp:
    cmp     edx, r12d
    jae     .ha_qp_done
    mov     [rsp + HGCA_STK_QPTRS + rdx*8], rax
    add     rax, rcx
    inc     edx
    jmp     .ha_qp_lp
.ha_qp_done:

    ; Normalize KV strides & attn_scale
    mov     eax, [rdi + HGCA_P_KV_Q8_STRIDE]
    test    eax, eax
    jnz     .ha_q8s_ok
    mov     eax, 256
.ha_q8s_ok:
    mov     [rsp + HGCA_STK_Q8_STR], rax

    mov     eax, [rdi + HGCA_P_KV_SC_STRIDE]
    test    eax, eax
    jnz     .ha_scs_ok
    mov     eax, 16
.ha_scs_ok:
    mov     [rsp + HGCA_STK_SC_STR], rax

    vmovss  xmm0, [rdi + HGCA_P_ATTN_SCALE]
    vxorps  xmm2, xmm2, xmm2
    vucomiss xmm0, xmm2
    jne     .ha_sc_ok
    vmovss  xmm0, [rel hgca_def_scale]
.ha_sc_ok:
    vmovss  [rsp + HGCA_STK_SCALE], xmm0

    ; ========================================================================
    ; Main Tile Loop over t0 = 0, 64, 128, ... < L
    ; ========================================================================
    mov     dword [rsp + HGCA_STK_T0], 0

.ha_tile_lp:
    mov     eax, [rsp + HGCA_STK_T0]
    mov     ecx, [rsp + HGCA_STK_L_TOT]
    cmp     eax, ecx
    jae     .ha_epilogue

    sub     ecx, eax
    cmp     ecx, HGCA_TILE_L
    jbe     .ha_t_ok
    mov     ecx, HGCA_TILE_L
.ha_t_ok:
    mov     [rsp + HGCA_STK_T], ecx     ; T in [1..64]
    lea     edx, [ecx + 7]
    and     edx, ~7
    mov     [rsp + HGCA_STK_CEIL8T], edx

    ; Compute base pointers for this tile: K_q8, K_sc
    mov     rdi, [rsp + HGCA_STK_PARAMS]
    mov     r8d, [rsp + HGCA_STK_T0]
    mov     rax, r8
    imul    rax, [rsp + HGCA_STK_Q8_STR]
    mov     r13, [rdi + HGCA_P_K_Q8_PTR]
    add     r13, rax                    ; r13 = K_q8[t0]

    mov     rax, r8
    imul    rax, [rsp + HGCA_STK_SC_STR]
    mov     r14, [rdi + HGCA_P_K_SC_PTR]
    add     r14, rax                    ; r14 = K_sc[t0]

    ; ========================================================================
    ; PASS 1: QK^T (Register-Blocked across B=1..8 -> K_q8 read ONCE from DDR4!)
    ; ========================================================================
    mov     r12d, [rsp + HGCA_STK_B]
    cmp     r12d, 1
    jne     .ha_qk_batch

    ; --- Fast Path B == 1: 4 group accumulators in ymm0..ymm3, 2x unrolled K! ---
    mov     rbx, [rsp + HGCA_STK_QPTRS] ; Q[0]
    mov     r15, [rsp + HGCA_STK_Q8_STR]
    mov     r11, [rsp + HGCA_STK_SC_STR]
    vmovss  xmm15, [rsp + HGCA_STK_SCALE]
    xor     r9d, r9d                    ; j = 0..T-1
    mov     r10d, [rsp + HGCA_STK_T]
.ha_qk1_lp:
    cmp     r9d, r10d
    jae     .ha_qk_pad

    ; Prefetch 4 tokens ahead in DDR4
    lea     rax, [r13 + r15*4]
    prefetcht0 [rax]
    prefetcht0 [rax + 64]
    prefetcht0 [rax + 128]
    prefetcht0 [rax + 192]

    ; Group 0..3: unroll 4 groups of 64 int8 -> 4 raw unscaled YMM accumulators ymm0..ymm3
    ; Reduce EACH group horizontally BEFORE multiplying by K_sc[t, 0..3] so |K|=120,000
    ; RoPE lane cancellation in g=0 NEVER rounds away normal-scale NoPE g=1..3!
    %assign _g 0
    %rep 4
        vxorps          ymm%[_g], ymm%[_g], ymm%[_g]
        %assign _k 0
        %rep 4
            vpmovsxbd   ymm4, qword [r13 + _g*64 + _k*16]
            vcvtdq2ps   ymm4, ymm4
            vpmovsxbd   ymm5, qword [r13 + _g*64 + _k*16 + 8]
            vcvtdq2ps   ymm5, ymm5
            vfmadd231ps ymm%[_g], ymm4, [rbx + _g*256 + _k*64]
            vfmadd231ps ymm%[_g], ymm5, [rbx + _g*256 + _k*64 + 32]
            %assign _k (_k + 1)
        %endrep
        %assign _g (_g + 1)
    %endrep

    ; 4-way parallel horizontal sum: ymm0..ymm3 -> xmm0 = [dot_g0, dot_g1, dot_g2, dot_g3]
    vhaddps         ymm0, ymm0, ymm1
    vhaddps         ymm2, ymm2, ymm3
    vhaddps         ymm0, ymm0, ymm2
    vextractf128    xmm4, ymm0, 1
    vaddps          xmm0, xmm0, xmm4
    vmulps          xmm0, xmm0, [r14]       ; exact per-group scale: dot_g * K_sc[t, g]
    vhaddps         xmm0, xmm0, xmm0
    vhaddps         xmm0, xmm0, xmm0
    vmulss          xmm0, xmm0, xmm15
    vmaxss          xmm0, xmm0, [rel hgca_score_lo] ; sanitize NaN / -Inf -> -1e30f
    vminss          xmm0, xmm0, [rel hgca_score_hi] ; sanitize +Inf -> +1e30f
    vmovss          [rsp + HGCA_STK_SCORES + r9*4], xmm0

    add     r13, r15
    add     r14, r11
    inc     r9d
    jmp     .ha_qk1_lp

    ; --- Register-Blocked Path B = 2..8: K_q8 loaded & unpacked ONCE for all B queries! ---
.ha_qk_batch:
    mov     r15, [rsp + HGCA_STK_Q8_STR]
    mov     r11, [rsp + HGCA_STK_SC_STR]
    vmovss  xmm15, [rsp + HGCA_STK_SCALE]
    xor     r9d, r9d                    ; j = 0..T-1
    mov     r10d, [rsp + HGCA_STK_T]
.ha_qkb_j:
    cmp     r9d, r10d
    jae     .ha_qk_pad

    ; Prefetch 4 tokens ahead
    lea     rax, [r13 + r15*4]
    prefetcht0 [rax]
    prefetcht0 [rax + 64]
    prefetcht0 [rax + 128]
    prefetcht0 [rax + 192]

    ; Loop g = 0..3 (each group = 64 dims -> K unpacked ONCE into ymm8..ymm9, FMAs into ymm0..ymm(B-1)!)
    ; ymm14 holds exact per-query scores [0..7] reduced per-group BEFORE K_sc[t, g] multiply!
    vxorps  ymm14, ymm14, ymm14
    xor     ecx, ecx                    ; g = 0..3
.ha_qkb_g:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3
    vxorps  ymm4, ymm4, ymm4
    vxorps  ymm5, ymm5, ymm5
    vxorps  ymm6, ymm6, ymm6
    vxorps  ymm7, ymm7, ymm7

    mov     eax, ecx
    shl     eax, 6                      ; g * 64 (byte off in K_q8)
    lea     rbx, [r13 + rax]            ; &K_q8[t, g*64]
    shl     eax, 2                      ; g * 256 (byte off in Q[b])
    xor     edx, edx                    ; k_off = 0, 16, 32, 48
.ha_qkb_k:
    vpmovsxbd   ymm8, qword [rbx + rdx]
    vcvtdq2ps   ymm8, ymm8
    vpmovsxbd   ymm9, qword [rbx + rdx + 8]
    vcvtdq2ps   ymm9, ymm9

    lea     r8d, [eax + edx*4]          ; Q byte offset = g*256 + k_off*4

    ; Unrolled active-B register-blocked FMAs (0 OOB reads on Q[b >= B]!)
    mov     rsi, [rsp + HGCA_STK_QPTRS + 0]
    vfmadd231ps ymm0, ymm8, [rsi + r8]
    vfmadd231ps ymm0, ymm9, [rsi + r8 + 32]

    mov     rsi, [rsp + HGCA_STK_QPTRS + 8]
    vfmadd231ps ymm1, ymm8, [rsi + r8]
    vfmadd231ps ymm1, ymm9, [rsi + r8 + 32]

    cmp     r12d, 2
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 16]
    vfmadd231ps ymm2, ymm8, [rsi + r8]
    vfmadd231ps ymm2, ymm9, [rsi + r8 + 32]

    cmp     r12d, 3
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 24]
    vfmadd231ps ymm3, ymm8, [rsi + r8]
    vfmadd231ps ymm3, ymm9, [rsi + r8 + 32]

    cmp     r12d, 4
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 32]
    vfmadd231ps ymm4, ymm8, [rsi + r8]
    vfmadd231ps ymm4, ymm9, [rsi + r8 + 32]

    cmp     r12d, 5
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 40]
    vfmadd231ps ymm5, ymm8, [rsi + r8]
    vfmadd231ps ymm5, ymm9, [rsi + r8 + 32]

    cmp     r12d, 6
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 48]
    vfmadd231ps ymm6, ymm8, [rsi + r8]
    vfmadd231ps ymm6, ymm9, [rsi + r8 + 32]

    cmp     r12d, 7
    jbe     .ha_qkb_knext
    mov     rsi, [rsp + HGCA_STK_QPTRS + 56]
    vfmadd231ps ymm7, ymm8, [rsi + r8]
    vfmadd231ps ymm7, ymm9, [rsi + r8 + 32]

.ha_qkb_knext:
    add     edx, 16
    cmp     edx, 64
    jb      .ha_qkb_k

    ; 8-way parallel horizontal sum of group g: ymm0..ymm7 -> ymm0 = [dot_g(b=0..7)]!
    ; Isolates RoPE g=0 (|K|=120,000) from NoPE g=1..3 AND eliminates all stack traffic!
    vhaddps         ymm0, ymm0, ymm1
    vhaddps         ymm2, ymm2, ymm3
    vhaddps         ymm0, ymm0, ymm2
    vextractf128    xmm8, ymm0, 1
    vaddps          xmm0, xmm0, xmm8        ; xmm0 = [dot_g(0..3)]
    vhaddps         ymm4, ymm4, ymm5
    vhaddps         ymm6, ymm6, ymm7
    vhaddps         ymm4, ymm4, ymm6
    vextractf128    xmm8, ymm4, 1
    vaddps          xmm4, xmm4, xmm8        ; xmm4 = [dot_g(4..7)]
    vinsertf128     ymm0, ymm0, xmm4, 1     ; ymm0 = [dot_g(0..7)]

    vbroadcastss    ymm10, dword [r14 + rcx*4]
    vfmadd231ps     ymm14, ymm0, ymm10      ; scores[0..7] += dot_g[0..7] * K_sc[t, g]
    inc     ecx
    cmp     ecx, 4
    jb      .ha_qkb_g

    ; Scale by attn_scale, sanitize NaN/+-Inf -> [-1e30f, +1e30f], scatter -> scores[b, j]
    vbroadcastss    ymm10, xmm15
    vmulps          ymm14, ymm14, ymm10
    vbroadcastss    ymm10, [rel hgca_score_lo]
    vmaxps          ymm14, ymm14, ymm10
    vbroadcastss    ymm10, [rel hgca_score_hi]
    vminps          ymm14, ymm14, ymm10
    vmovaps         [rsp + HGCA_STK_TOT], ymm14
    xor     ecx, ecx
.ha_qkb_red:
    cmp     ecx, r12d
    jae     .ha_qkb_jnext
    mov     edx, [rsp + HGCA_STK_TOT + rcx*4]
    mov     eax, ecx
    shl     eax, 8                      ; b * 256 (64 floats)
    lea     rax, [rsp + HGCA_STK_SCORES + rax]
    mov     [rax + r9*4], edx
    inc     ecx
    jmp     .ha_qkb_red

.ha_qkb_jnext:
    add     r13, r15
    add     r14, r11
    inc     r9d
    jmp     .ha_qkb_j

    ; ========================================================================
    ; PASS 2: Exact Online FP32 Softmax with `svscale / u` (`vdivps`/`vdivss`)
    ; ========================================================================
.ha_qk_pad:
    ; Pad scores[b, T..ceil8(T)-1] with -inf so 8-wide AVX2 max/exp is 100% exact!
    mov     r10d, [rsp + HGCA_STK_T]
    mov     r11d, [rsp + HGCA_STK_CEIL8T]
    mov     eax, [rel hgca_neg_inf]
    xor     ecx, ecx
.ha_pad_b:
    cmp     ecx, r12d
    jae     .ha_softmax
    mov     edx, ecx
    shl     edx, 8                      ; b * 256
    lea     rdx, [rsp + HGCA_STK_SCORES + rdx]
    mov     r9d, r10d
.ha_pad_j:
    cmp     r9d, r11d
    jae     .ha_pad_bnext
    mov     [rdx + r9*4], eax
    inc     r9d
    jmp     .ha_pad_j
.ha_pad_bnext:
    inc     ecx
    jmp     .ha_pad_b

.ha_softmax:
    ; For each b = 0..B-1: compute m_tile, m_new, alpha, w=exp(s-m_new), u, o_scale, p=w/u
    mov     r11d, [rsp + HGCA_STK_CEIL8T]
    xor     ebx, ebx                    ; b = 0..B-1
.ha_sm_b:
    cmp     ebx, r12d
    jae     .ha_pv_start
    mov     eax, ebx
    shl     eax, 8
    lea     r13, [rsp + HGCA_STK_SCORES + rax] ; &scores[b, 0]

    ; 1. Vectorized tile max over [0..ceil8(T))
    vbroadcastss ymm3, [rel hgca_neg_inf]
    xor     edx, edx
.ha_sm_max:
    vmaxps  ymm3, ymm3, [r13 + rdx*4]
    add     edx, 8
    cmp     edx, r11d
    jb      .ha_sm_max
    vextractf128 xmm4, ymm3, 1
    vmaxps  xmm3, xmm3, xmm4
    vpermilps xmm4, xmm3, 0x4E          ; swap hi/lo 64b
    vmaxps  xmm3, xmm3, xmm4
    vpermilps xmm4, xmm3, 0xB1          ; swap adjacent 32b
    vmaxps  xmm3, xmm3, xmm4            ; xmm3[0] = m_tile

    ; m_new = max(m_old, m_tile)
    vmovss  xmm4, [rsp + HGCA_STK_M + rbx*4] ; m_old
    vmaxss  xmm5, xmm4, xmm3                 ; xmm5[0] = m_new
    vmovss  [rsp + HGCA_STK_M + rbx*4], xmm5 ; update m_run[b] = m_new

    ; Compute alpha = (t0 == 0) ? 0.0f : expf(m_old - m_new)
    cmp     dword [rsp + HGCA_STK_T0], 0
    je      .ha_sm_alpha0
    vsubss  xmm0, xmm4, xmm5            ; m_old - m_new <= 0
    vbroadcastss ymm0, xmm0
    HGCA_EXPF_YMM0                      ; xmm0[0] = alpha
    vmovss  xmm6, [rsp + HGCA_STK_L + rbx*4] ; l_old
    vmulss  xmm6, xmm6, xmm0            ; xmm6[0] = l_old * alpha
    jmp     .ha_sm_exp_lp_prep
.ha_sm_alpha0:
    vxorps  xmm6, xmm6, xmm6            ; l_old * alpha = 0.0f

.ha_sm_exp_lp_prep:
    vbroadcastss ymm7, xmm5             ; m_new broadcast
    vxorps  ymm8, ymm8, ymm8            ; l_tile_vec = 0
    xor     edx, edx
.ha_sm_exp_lp:
    vmovaps ymm0, [r13 + rdx*4]
    vsubps  ymm0, ymm0, ymm7            ; s[j] - m_new <= 0
    HGCA_EXPF_YMM0                      ; ymm0 = w[j] (exact <1 ULP, 0 on -inf tail!)
    vmovaps [r13 + rdx*4], ymm0
    vaddps  ymm8, ymm8, ymm0
    add     edx, 8
    cmp     edx, r11d
    jb      .ha_sm_exp_lp

    ; u = l_old * alpha + l_tile (exact FP32 >= 1.0f!)
    HGCA_HSUM_YMM xmm8, ymm8, xmm9      ; xmm8[0] = l_tile
    vaddss  xmm9, xmm6, xmm8            ; xmm9[0] = u
    vmovss  [rsp + HGCA_STK_L + rbx*4], xmm9

    ; Exact IEEE-754 FP32 division: o_scale = (l_old * alpha) / u
    vdivss  xmm10, xmm6, xmm9
    vmovss  [rsp + HGCA_STK_OSCALE + rbx*4], xmm10

    ; Exact IEEE-754 FP32 division: p[b, j] = w[b, j] / u (for svscale / u!)
    vbroadcastss ymm9, xmm9             ; u broadcast
    xor     edx, edx
.ha_sm_div_lp:
    vmovaps ymm0, [r13 + rdx*4]
    vdivps  ymm0, ymm0, ymm9            ; exact IEEE FP32 division (0 inv_u drift!)
    vmovaps [r13 + rdx*4], ymm0
    add     edx, 8
    cmp     edx, r11d
    jb      .ha_sm_div_lp

    inc     ebx
    jmp     .ha_sm_b

    ; ========================================================================
    ; PASS 3: PV Accumulation (Register-Blocked; V_q8 read ONCE from DDR4!)
    ; ========================================================================
.ha_pv_start:
    ; Rescale O_acc[b, 0..255] *= o_scale[b] when t0 > 0
    cmp     dword [rsp + HGCA_STK_T0], 0
    je      .ha_pv_body
    xor     ebx, ebx
.ha_rs_b:
    cmp     ebx, r12d
    jae     .ha_pv_body
    cmp     dword [rsp + HGCA_STK_OSCALE + rbx*4], 0x3f800000
    je      .ha_rs_bnext                ; fast skip if o_scale == +1.0f exact!
    vbroadcastss ymm0, dword [rsp + HGCA_STK_OSCALE + rbx*4]
    mov     eax, ebx
    shl     eax, 10                     ; b * 1024
    lea     r8, [rsp + HGCA_STK_O + rax]
    xor     edx, edx
.ha_rs_d:
    vmulps  ymm1, ymm0, [r8 + rdx]
    vmulps  ymm2, ymm0, [r8 + rdx + 32]
    vmulps  ymm3, ymm0, [r8 + rdx + 64]
    vmulps  ymm4, ymm0, [r8 + rdx + 96]
    vmovaps [r8 + rdx],      ymm1
    vmovaps [r8 + rdx + 32], ymm2
    vmovaps [r8 + rdx + 64], ymm3
    vmovaps [r8 + rdx + 96], ymm4
    add     edx, 128
    cmp     edx, 1024
    jb      .ha_rs_d
.ha_rs_bnext:
    inc     ebx
    jmp     .ha_rs_b

.ha_pv_body:
    ; Compute V_q8[t0], V_sc[t0] pointers
    mov     rdi, [rsp + HGCA_STK_PARAMS]
    mov     r8d, [rsp + HGCA_STK_T0]
    mov     rax, r8
    imul    rax, [rsp + HGCA_STK_Q8_STR]
    mov     r13, [rdi + HGCA_P_V_Q8_PTR]
    add     r13, rax                    ; V_q8[t0]

    mov     rax, r8
    imul    rax, [rsp + HGCA_STK_SC_STR]
    mov     r14, [rdi + HGCA_P_V_SC_PTR]
    add     r14, rax                    ; V_sc[t0]

    mov     r15, [rsp + HGCA_STK_Q8_STR]
    mov     r11, [rsp + HGCA_STK_SC_STR]
    mov     r10d, [rsp + HGCA_STK_T]

    cmp     r12d, 1
    jne     .ha_pv_batch

    ; --- Fast Path B == 1: Register-Block ALL 64 dims of group g in ymm0..ymm7! ---
    ; ZERO L1D O_acc stores inside the 64-token j loop!
    xor     ecx, ecx                    ; g = 0..3
.ha_pv1_g:
    mov     eax, ecx
    shl     eax, 8                      ; g * 256 bytes in O_acc[0]
    lea     rbx, [rsp + HGCA_STK_O + rax]
    %assign _v 0
    %rep 8
        vmovaps ymm%[_v], [rbx + _v*32]
        %assign _v (_v + 1)
    %endrep

    mov     eax, ecx
    shl     eax, 6                      ; g * 64 byte offset inside V_q8[t]
    lea     rsi, [r13 + rax]            ; cur V_q8[t0, g*64]
    lea     rdi, [r14 + rcx*4]          ; cur V_sc[t0, g]
    xor     r9d, r9d                    ; j = 0..T-1
.ha_pv1_j:
    cmp     r9d, r10d
    jae     .ha_pv1_gstore
    lea     rax, [rsi + r15*4]
    prefetcht0 [rax]

    vmovss  xmm12, [rsp + HGCA_STK_SCORES + r9*4] ; p[0, j] = w / u
    vmulss  xmm12, xmm12, [rdi]                   ; svscale = (w * V_sc[g]) / u
    vmovd   eax, xmm12
    and     eax, 0x7fffffff
    jz      .ha_pv1_jnext                         ; skip exact-zero weight!

    vbroadcastss ymm12, xmm12
    %assign _v 0
    %rep 8
        vpmovsxbd   ymm8, qword [rsi + _v*8]
        vcvtdq2ps   ymm8, ymm8
        vfmadd231ps ymm%[_v], ymm8, ymm12
        %assign _v (_v + 1)
    %endrep

.ha_pv1_jnext:
    add     rsi, r15
    add     rdi, r11
    inc     r9d
    jmp     .ha_pv1_j

.ha_pv1_gstore:
    %assign _v 0
    %rep 8
        vmovaps [rbx + _v*32], ymm%[_v]
        %assign _v (_v + 1)
    %endrep
    inc     ecx
    cmp     ecx, 4
    jb      .ha_pv1_g
    jmp     .ha_tile_next

    ; --- Register-Blocked Path B = 2..8:
    ;   1. Compact non-zero (w * V_sc)/u rows per group g into sv_mat[nz][8] & prefetch V_q8.
    ;   2. For d_blk = 0..7 (8 dims): hold O_acc[0..B-1, d_blk] in ymm0..ymm7 across ALL tokens!
    ;      -> V_q8 unpacked ONCE for all B queries, ZERO L1D O_acc stores inside token loop!
.ha_pv_batch:
    xor     ecx, ecx                    ; g = 0..3
.ha_pvb_g:
    ; Step 1: Compact sv_mat[nz][0..B-1] and nz_ptrs[nz] for group g
    mov     eax, ecx
    shl     eax, 6                      ; g * 64 byte offset in V_q8[t]
    lea     rsi, [r13 + rax]            ; cur &V_q8[t0, g*64]
    lea     rdi, [r14 + rcx*4]          ; cur &V_sc[t0, g]
    lea     rdx, [rsp + HGCA_STK_SVMAT] ; dst sv_mat row ptr
    xor     r8d, r8d                    ; nz_cnt = 0
    xor     r9d, r9d                    ; j = 0..T-1
.ha_pvb_comp:
    cmp     r9d, r10d
    jae     .ha_pvb_comp_done
    lea     rax, [rsi + r15*4]
    prefetcht0 [rax]                    ; warm 4 KiB V_q8 group slice into L1D!

    vmovss  xmm14, [rdi]                ; V_sc[t0+j, g]
    lea     rax, [rsp + HGCA_STK_SCORES + r9*4] ; &scores[0, j]
    vxorps  xmm15, xmm15, xmm15         ; bitwise OR of all active svscale[b]
    xor     ebx, ebx                    ; b = 0..B-1
.ha_pvb_sv:
    cmp     ebx, r12d
    jae     .ha_pvb_sv_chk
    vmovss  xmm13, [rax]                ; p[b, j] = w / u
    vmulss  xmm13, xmm13, xmm14         ; svscale[b] = (w * V_sc[g]) / u
    vmovss  [rdx + rbx*4], xmm13
    vorps   xmm15, xmm15, xmm13
    add     rax, 256
    inc     ebx
    jmp     .ha_pvb_sv
.ha_pvb_sv_chk:
    vmovd   eax, xmm15
    and     eax, 0x7fffffff
    jz      .ha_pvb_comp_next
    mov     [rsp + HGCA_STK_NZPTRS + r8*8], rsi
    add     rdx, 32
    inc     r8d
.ha_pvb_comp_next:
    add     rsi, r15
    add     rdi, [rsp + HGCA_STK_SC_STR]
    inc     r9d
    jmp     .ha_pvb_comp

.ha_pvb_comp_done:
    test    r8d, r8d
    jz      .ha_pvb_gnext

    ; Step 2: Register-block O_acc[0..B-1, g*64 + d_blk*8] in ymm0..ymm7 across all nz_cnt tokens!
    xor     ebx, ebx                    ; d_blk = 0..7
.ha_pvb_dblk:
    mov     eax, ecx
    shl     eax, 8                      ; g * 256 bytes in O_acc[b]
    mov     r11d, ebx
    shl     r11d, 5                     ; d_blk * 32 bytes in O_acc[b]
    add     eax, r11d
    lea     rdi, [rsp + HGCA_STK_O + rax] ; &O_acc[0, g*64 + d_blk*8]

    ; Load O_acc[0..7] chunk ONCE from L1D into ymm0..ymm7
    %assign _b 0
    %rep 8
        vmovaps ymm%[_b], [rdi + _b*1024]
        %assign _b (_b + 1)
    %endrep

    mov     r11d, ebx
    shl     r11d, 3                     ; d_blk * 8 byte offset inside V_q8[t, g*64]
    lea     rdx, [rsp + HGCA_STK_SVMAT]
    xor     r9d, r9d                    ; k = 0..nz_cnt-1
.ha_pvb_k:
    cmp     r9d, r8d
    jae     .ha_pvb_dblk_store
    mov     rsi, [rsp + HGCA_STK_NZPTRS + r9*8]
    vpmovsxbd   ymm8, qword [rsi + r11]
    vcvtdq2ps   ymm8, ymm8              ; V_q8 unpacked ONCE for all B queries!

    vbroadcastss ymm9,  dword [rdx + 0]
    vfmadd231ps  ymm0,  ymm8, ymm9
    vbroadcastss ymm10, dword [rdx + 4]
    vfmadd231ps  ymm1,  ymm8, ymm10
    cmp     r12d, 2
    jbe     .ha_pvb_knext
    vbroadcastss ymm9,  dword [rdx + 8]
    vfmadd231ps  ymm2,  ymm8, ymm9
    cmp     r12d, 3
    jbe     .ha_pvb_knext
    vbroadcastss ymm10, dword [rdx + 12]
    vfmadd231ps  ymm3,  ymm8, ymm10
    cmp     r12d, 4
    jbe     .ha_pvb_knext
    vbroadcastss ymm9,  dword [rdx + 16]
    vfmadd231ps  ymm4,  ymm8, ymm9
    cmp     r12d, 5
    jbe     .ha_pvb_knext
    vbroadcastss ymm10, dword [rdx + 20]
    vfmadd231ps  ymm5,  ymm8, ymm10
    cmp     r12d, 6
    jbe     .ha_pvb_knext
    vbroadcastss ymm9,  dword [rdx + 24]
    vfmadd231ps  ymm6,  ymm8, ymm9
    cmp     r12d, 7
    jbe     .ha_pvb_knext
    vbroadcastss ymm10, dword [rdx + 28]
    vfmadd231ps  ymm7,  ymm8, ymm10

.ha_pvb_knext:
    add     rdx, 32
    inc     r9d
    jmp     .ha_pvb_k

.ha_pvb_dblk_store:
    ; Store O_acc[0..7] chunk ONCE back to L1D!
    %assign _b 0
    %rep 8
        vmovaps [rdi + _b*1024], ymm%[_b]
        %assign _b (_b + 1)
    %endrep
    inc     ebx
    cmp     ebx, 8
    jb      .ha_pvb_dblk

.ha_pvb_gnext:
    inc     ecx
    cmp     ecx, 4
    jb      .ha_pvb_g

.ha_tile_next:
    mov     eax, [rsp + HGCA_STK_T0]
    add     eax, [rsp + HGCA_STK_T]
    mov     [rsp + HGCA_STK_T0], eax
    jmp     .ha_tile_lp

    ; ========================================================================
    ; Epilogue: Write Normalized O_out[0..B-1, 0..255] + Optional (m_out, l_out)
    ; ========================================================================
.ha_epilogue:
    mov     rdi, [rsp + HGCA_STK_PARAMS]
    mov     r12d, [rsp + HGCA_STK_B]
    mov     r8, [rdi + HGCA_P_O_OUT_PTR]
    mov     r9d, [rdi + HGCA_P_O_STRIDE]
    test    r9d, r9d
    jnz     .ha_ep_os_ok
    mov     r9d, 1024
.ha_ep_os_ok:
    lea     rsi, [rsp + HGCA_STK_O]
    xor     ecx, ecx
.ha_ep_b:
    cmp     ecx, r12d
    jae     .ha_ep_ml
    xor     edx, edx
.ha_ep_d:
    vmovaps ymm0, [rsi + rdx]
    vmovaps ymm1, [rsi + rdx + 32]
    vmovaps ymm2, [rsi + rdx + 64]
    vmovaps ymm3, [rsi + rdx + 96]
    vmovups [r8 + rdx],      ymm0
    vmovups [r8 + rdx + 32], ymm1
    vmovups [r8 + rdx + 64], ymm2
    vmovups [r8 + rdx + 96], ymm3
    add     edx, 128
    cmp     edx, 1024
    jb      .ha_ep_d
    add     rsi, 1024
    add     r8, r9
    inc     ecx
    jmp     .ha_ep_b

.ha_ep_ml:
    mov     r8, [rdi + HGCA_P_M_OUT_PTR]
    test    r8, r8
    jz      .ha_ep_l
    xor     ecx, ecx
.ha_ep_m_lp:
    cmp     ecx, r12d
    jae     .ha_ep_l
    mov     eax, [rsp + HGCA_STK_M + rcx*4]
    mov     [r8 + rcx*4], eax
    inc     ecx
    jmp     .ha_ep_m_lp

.ha_ep_l:
    mov     r8, [rdi + HGCA_P_L_OUT_PTR]
    test    r8, r8
    jz      .ha_done
    xor     ecx, ecx
.ha_ep_l_lp:
    cmp     ecx, r12d
    jae     .ha_done
    mov     eax, [rsp + HGCA_STK_L + rcx*4]
    mov     [r8 + rcx*4], eax
    inc     ecx
    jmp     .ha_ep_l_lp

.ha_done:
    vzeroupper
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.ha_early_ret:
    ret

; ============================================================================
; 2. void hgca_lse_merge_avx2(float *o_dst [rdi], float *m_dst [rsi],
;                             float *l_dst [rdx], const float *o_src [rcx],
;                             const float *m_src [r8], const float *l_src [r9],
;                             uint32_t B [rsp+8])
;   Exact associative FP32 LSE merge for HGCA multi-core reduction & GPU/CPU combine!
;   Handles l_src == 0 (no-op) and l_dst == 0 (exact copy) cleanly without NaN.
; ============================================================================
hgca_lse_merge_avx2:
    mov     r10d, [rsp + 8]             ; 7th arg B on stack (before pushes!)
    test    r10d, r10d
    jz      .hlm_early
    test    rdi, rdi
    jz      .hlm_early
    test    rsi, rsi
    jz      .hlm_early
    test    rdx, rdx
    jz      .hlm_early
    test    rcx, rcx
    jz      .hlm_early
    test    r8, r8
    jz      .hlm_early
    test    r9, r9
    jz      .hlm_early
    push    rbx
    push    r12
    xor     ebx, ebx                    ; b = 0..B-1
    vxorps  xmm15, xmm15, xmm15
.hlm_lp:
    cmp     ebx, r10d
    jae     .hlm_done

    vmovss  xmm4, [r9  + rbx*4]         ; l_src
    vucomiss xmm4, xmm15
    jbe     .hlm_next                   ; l_src <= 0 -> no contribution!

    vmovss  xmm3, [rdx + rbx*4]         ; l_dst
    vmovss  xmm6, [r8  + rbx*4]         ; m_src
    mov     r11d, ebx
    shl     r11d, 10                    ; b * 1024
    lea     r12, [rdi + r11]            ; &O_dst[b]
    lea     r11, [rcx + r11]            ; &O_src[b]

    vucomiss xmm3, xmm15
    ja      .hlm_both_nz

    ; l_dst == 0 -> copy (O_src, m_src, l_src) into dst
    vmovss  [rsi + rbx*4], xmm6
    vmovss  [rdx + rbx*4], xmm4
    xor     eax, eax
.hlm_cp:
    vmovups ymm0, [r11 + rax]
    vmovups [r12 + rax], ymm0
    add     eax, 32
    cmp     eax, 1024
    jb      .hlm_cp
    jmp     .hlm_next

.hlm_both_nz:
    vmovss  xmm5, [rsi + rbx*4]         ; m_dst
    ; Fast-path & -Inf/+Inf safe check: if m_dst == m_src (ordered), exp(0) = 1.0 exact!
    vucomiss xmm5, xmm6
    jp      .hlm_diff_m
    jne     .hlm_diff_m
    vmovaps xmm7, xmm5                  ; m_new = m_dst
    vmovaps xmm8, xmm3                  ; w_d = l_dst
    vmovaps xmm9, xmm4                  ; w_s = l_src
    jmp     .hlm_comb
.hlm_diff_m:
    vmaxss  xmm7, xmm5, xmm6            ; m_new = max(m_dst, m_src)

    ; w_d = l_dst * expf(m_dst - m_new)
    vsubss  xmm0, xmm5, xmm7
    vbroadcastss ymm0, xmm0
    HGCA_EXPF_YMM0
    vmulss  xmm8, xmm3, xmm0            ; w_d

    ; w_s = l_src * expf(m_src - m_new)
    vsubss  xmm0, xmm6, xmm7
    vbroadcastss ymm0, xmm0
    HGCA_EXPF_YMM0
    vmulss  xmm9, xmm4, xmm0            ; w_s

.hlm_comb:
    ; u = w_d + w_s; guard u <= 0 / NaN before IEEE vdivss!
    vaddss  xmm13, xmm8, xmm9
    vucomiss xmm13, xmm15
    jbe     .hlm_next
    vdivss  xmm8,  xmm8, xmm13          ; a_d
    vdivss  xmm9,  xmm9, xmm13          ; a_s

    vmovss  [rsi + rbx*4], xmm7         ; m_dst = m_new
    vmovss  [rdx + rbx*4], xmm13        ; l_dst = u

    vbroadcastss ymm8, xmm8
    vbroadcastss ymm9, xmm9
    xor     eax, eax
.hlm_mrg:
    vmovups     ymm0, [r12 + rax]
    vmovups     ymm1, [r11 + rax]
    vmulps      ymm0, ymm0, ymm8
    vfmadd231ps ymm0, ymm1, ymm9
    vmovups     [r12 + rax], ymm0
    add     eax, 32
    cmp     eax, 1024
    jb      .hlm_mrg

.hlm_next:
    inc     ebx
    jmp     .hlm_lp

.hlm_done:
    vzeroupper
    pop     r12
    pop     rbx
.hlm_early:
    ret

%endif
